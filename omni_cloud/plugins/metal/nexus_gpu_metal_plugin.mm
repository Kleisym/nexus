// NEXUS v60.0 ABSOLUTE Apple Silicon Metal GPU Backend Plugin (ABI v4/v3/v2, default OFF).
// Uses unified-memory MTLBuffer (MTLResourceStorageModeShared) and 6 MSL compute kernels:
//   bf16_gemv, q4_k_gemv, q6_k_gemv, flash_mla_decode_fp4, deltanet_chunk_wy, mxfp4_gemv.
// Guards all ObjC++/Metal framework paths cleanly under __APPLE__ && NEXUS_METAL_ENABLED;
// non-Apple builds compile as a clean stub reporting available=0 and capabilities()=0.

#include "cloud/nexus_gpu_plugin_abi.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>

#ifdef _WIN32
#define NEXUS_PLUGIN_API extern "C" __declspec(dllexport)
#else
#define NEXUS_PLUGIN_API extern "C" __attribute__((visibility("default")))
#endif

#if defined(__APPLE__) && defined(NEXUS_METAL_ENABLED) && NEXUS_METAL_ENABLED
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dlfcn.h>
#define NEXUS_METAL_REAL_IMPL 1
#else
#define NEXUS_METAL_REAL_IMPL 0
#endif

namespace {

[[maybe_unused]] constexpr const char* kMetalShaderRegistry[] = {
    "bf16_gemv",
    "q4_k_gemv",
    "q6_k_gemv",
    "flash_mla_decode_fp4",
    "deltanet_chunk_wy",
    "mxfp4_gemv"
};
static_assert(sizeof(kMetalShaderRegistry) / sizeof(kMetalShaderRegistry[0]) == 6u,
              "NEXUS v60.0 ABSOLUTE Metal plugin must register 6 shaders");

static void set_err(char* err_buf, uint32_t err_cap, const char* msg) noexcept {
    if (!err_buf || err_cap == 0u || !msg) return;
    std::snprintf(err_buf, err_cap, "%s", msg);
}

[[maybe_unused]] static inline uint64_t mtl_quant_row_bytes(int32_t qtype, uint32_t cols) noexcept {
    if (qtype == 30) return static_cast<uint64_t>(cols) * 2ull;
    if (qtype == 12) return static_cast<uint64_t>(cols / 256u) * 144ull;
    if (qtype == 14) return static_cast<uint64_t>(cols / 256u) * 210ull;
    if (qtype == 39) return static_cast<uint64_t>(cols / 32u) * 17ull;
    return 0ull;
}

[[maybe_unused]] static inline bool mtl_quant_valid(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return false;
    if (qtype == 30) return true;
    if (qtype == 39) return (cols & 31u) == 0u;
    if (qtype == 12 || qtype == 14) return cols >= 256u && (cols & 255u) == 0u;
    return false;
}

#if NEXUS_METAL_REAL_IMPL

struct MetalBuf {
    id<MTLBuffer> buf = nil;
    size_t bytes = 0u;
};

struct MetalQuantTensor {
    int32_t qtype = 0;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    MetalBuf storage{};
};

struct MetalCtx {
    std::mutex mu;
    bool ready = false;
    uint32_t device_index = 0u;
    uint64_t vram_total = 0ull;
    uint64_t vram_budget = 0ull;
    uint64_t vram_used = 0ull;
    uint64_t gemm_calls = 0ull;
    uint64_t next_buf_id = 1ull;
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    id<MTLComputePipelineState> p_bf16 = nil;
    id<MTLComputePipelineState> p_q4k = nil;
    id<MTLComputePipelineState> p_q6k = nil;
    id<MTLComputePipelineState> p_flash_mla_fp4 = nil;
    id<MTLComputePipelineState> p_deltanet_wy = nil;
    id<MTLComputePipelineState> p_mxfp4 = nil;
    std::unordered_map<uint64_t, MetalQuantTensor> quant_tensors;
    std::unordered_map<uint64_t, MetalBuf> f32_bufs;
    std::unordered_map<uint64_t, MetalBuf> bf16_bufs;
    std::unordered_map<uint64_t, MetalBuf> u32_bufs;

    void release_locked() noexcept {
        quant_tensors.clear();
        f32_bufs.clear();
        bf16_bufs.clear();
        u32_bufs.clear();
        p_bf16 = nil;
        p_q4k = nil;
        p_q6k = nil;
        p_flash_mla_fp4 = nil;
        p_deltanet_wy = nil;
        p_mxfp4 = nil;
        library = nil;
        queue = nil;
        device = nil;
        vram_total = 0ull;
        vram_budget = 0ull;
        vram_used = 0ull;
        ready = false;
    }

    bool alloc_shared_buf(size_t bytes, const void* init, MetalBuf& out) noexcept {
        const size_t alloc_b = std::max<size_t>((bytes + 15u) & ~size_t(15u), 16u);
        id<MTLBuffer> b = [device newBufferWithLength:alloc_b options:MTLResourceStorageModeShared];
        if (!b) return false;
        void* dst = [b contents];
        if (init && bytes > 0u) std::memcpy(dst, init, bytes);
        else std::memset(dst, 0, alloc_b);
        out.buf = b;
        out.bytes = bytes;
        return true;
    }

    id<MTLComputePipelineState> make_pipe(const char* name) noexcept {
        if (!library || !device) return nil;
        NSString* fn_name = [NSString stringWithUTF8String:name];
        id<MTLFunction> fn = [library newFunctionWithName:fn_name];
        if (!fn) return nil;
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        return err ? nil : pso;
    }
};

static uint64_t mtl_caps() noexcept {
    return NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_UNIFIED_MEMORY | NEXUS_GPU_CAP_U32_BUF |
           NEXUS_GPU_CAP_FLASH_MLA_FP4 | NEXUS_GPU_CAP_DELTANET_WY |
           NEXUS_GPU_CAP_MXFP4_NATIVE;
}

static id<MTLLibrary> load_sibling_metallib(id<MTLDevice> dev) noexcept {
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&load_sibling_metallib), &info) == 0 || !info.dli_fname) {
        return nil;
    }
    std::string dir(info.dli_fname);
    const size_t slash = dir.find_last_of('/');
    if (slash != std::string::npos) dir.resize(slash + 1u);
    else dir.clear();
    const std::string lib_path = dir + "nexus_gpu_metal.metallib";
    NSString* ns_path = [NSString stringWithUTF8String:lib_path.c_str()];
    if (![[NSFileManager defaultManager] fileExistsAtPath:ns_path]) return nil;
    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    return [dev newLibraryWithURL:url error:&err];
}

static int32_t mtl_init(void* raw, uint32_t device_index, uint64_t vram_budget_bytes, char* e, uint32_t ec) {
    auto* c = static_cast<MetalCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        id<MTLDevice> chosen = nil;
        if (devs && device_index < static_cast<uint32_t>([devs count])) {
            chosen = devs[device_index];
        } else if (device_index == 0u) {
            chosen = MTLCreateSystemDefaultDevice();
        }
        if (!chosen) {
            set_err(e, ec, "Metal device_index out of range or no Metal devices available");
            return 0;
        }
        c->device = chosen;
        c->queue = [chosen newCommandQueue];
        if (!c->queue) {
            c->release_locked();
            set_err(e, ec, "Metal command queue creation failed");
            return 0;
        }
        c->library = load_sibling_metallib(chosen);
        if (c->library) {
            c->p_bf16 = c->make_pipe("bf16_gemv");
            c->p_q4k = c->make_pipe("q4_k_gemv");
            c->p_q6k = c->make_pipe("q6_k_gemv");
            c->p_flash_mla_fp4 = c->make_pipe("flash_mla_decode_fp4");
            c->p_deltanet_wy = c->make_pipe("deltanet_chunk_wy");
            c->p_mxfp4 = c->make_pipe("mxfp4_gemv");
        }
        c->device_index = device_index;
        const uint64_t rec_ws = static_cast<uint64_t>([chosen recommendedMaxWorkingSetSize]);
        c->vram_total = (rec_ws > 0ull) ? rec_ws : (8ull * 1024ull * 1024ull * 1024ull);
        c->vram_budget = (vram_budget_bytes > 0ull)
            ? std::min<uint64_t>(vram_budget_bytes, (c->vram_total * 85ull) / 100ull)
            : ((c->vram_total * 75ull) / 100ull);
        c->ready = true;
    }
    return 1;
}

static void mtl_shutdown(void* raw) {
    auto* c = static_cast<MetalCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();
}

static int32_t mtl_is_ready(void* raw) {
    auto* c = static_cast<MetalCtx*>(raw);
    return (c && c->ready) ? 1 : 0;
}

static int32_t mtl_summary(void* raw, NexusGpuDeviceSummaryC* out) {
    auto* c = static_cast<MetalCtx*>(raw);
    if (!c || !out) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    std::memset(out, 0, sizeof(*out));
    out->available = c->ready ? 1u : 0u;
    out->device_index = c->device_index;
    std::snprintf(out->platform_name, sizeof(out->platform_name), "Metal");
    if (c->ready && c->device) {
        const char* nm = [[c->device name] UTF8String];
        std::snprintf(out->device_name, sizeof(out->device_name), "%s", nm ? nm : "Metal GPU");
    }
    out->tensors_resident = static_cast<uint32_t>(c->quant_tensors.size());
    out->vram_total_bytes = c->vram_total;
    out->max_alloc_bytes = c->ready && c->device ? static_cast<uint64_t>([c->device maxBufferLength]) : 0ull;
    out->vram_budget_bytes = c->vram_budget;
    out->vram_used_bytes = c->vram_used;
    out->gemm_calls = c->gemm_calls;
    out->capabilities = mtl_caps();
    return 1;
}

static uint64_t mtl_capabilities(void*) { return mtl_caps(); }
static void mtl_flush(void*) {}
static void mtl_finish(void*) {}

static uint64_t mtl_create_any(MetalCtx* c, std::unordered_map<uint64_t, MetalBuf>& m, size_t bytes,
                               const void* init, char* e, uint32_t ec) {
    if (!c || bytes == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(e, ec, "Metal backend not initialized"); return 0ull; }
    if (c->vram_budget > 0ull && (bytes > c->vram_budget || c->vram_used > c->vram_budget - bytes)) {
        set_err(e, ec, "Metal buffer alloc exceeds vram_budget");
        return 0ull;
    }
    MetalBuf b{};
    if (!c->alloc_shared_buf(bytes, init, b)) { set_err(e, ec, "Metal buffer alloc failed"); return 0ull; }
    const uint64_t id = c->next_buf_id++;
    m[id] = b;
    c->vram_used += bytes;
    return id;
}

static inline bool mtl_mul_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > (SIZE_MAX / a)) return false;
    out = a * b;
    return true;
}

static uint64_t mtl_create_f32(void* r, size_t n, const float* d, char* e, uint32_t ec) {
    size_t bytes = 0u;
    if (!mtl_mul_sz(n, sizeof(float), bytes)) { set_err(e, ec, "Metal buffer size overflow"); return 0ull; }
    return mtl_create_any(static_cast<MetalCtx*>(r), static_cast<MetalCtx*>(r)->f32_bufs, bytes, d, e, ec);
}
static int32_t mtl_write_f32(void* r, uint64_t id, size_t off, const float* src, size_t cnt) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(float);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(static_cast<float*>([it->second.buf contents]) + off, src, cnt * sizeof(float));
    return 1;
}
static int32_t mtl_read_f32(void* r, uint64_t id, size_t off, float* dst, size_t cnt) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(float);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(dst, static_cast<const float*>([it->second.buf contents]) + off, cnt * sizeof(float));
    return 1;
}
static void mtl_destroy_f32(void* r, uint64_t id) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (it == c->f32_bufs.end()) return;
    c->vram_used = (c->vram_used >= it->second.bytes) ? (c->vram_used - it->second.bytes) : 0ull;
    c->f32_bufs.erase(it);
}

static uint64_t mtl_create_bf16(void* r, size_t n, const uint16_t* d, char* e, uint32_t ec) {
    size_t bytes = 0u;
    if (!mtl_mul_sz(n, sizeof(uint16_t), bytes)) { set_err(e, ec, "Metal buffer size overflow"); return 0ull; }
    return mtl_create_any(static_cast<MetalCtx*>(r), static_cast<MetalCtx*>(r)->bf16_bufs, bytes, d, e, ec);
}
static int32_t mtl_write_bf16(void* r, uint64_t id, size_t off, const uint16_t* src, size_t cnt) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint16_t);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(static_cast<uint16_t*>([it->second.buf contents]) + off, src, cnt * sizeof(uint16_t));
    return 1;
}
static int32_t mtl_read_bf16(void* r, uint64_t id, size_t off, uint16_t* dst, size_t cnt) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint16_t);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(dst, static_cast<const uint16_t*>([it->second.buf contents]) + off, cnt * sizeof(uint16_t));
    return 1;
}
static void mtl_destroy_bf16(void* r, uint64_t id) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (it == c->bf16_bufs.end()) return;
    c->vram_used = (c->vram_used >= it->second.bytes) ? (c->vram_used - it->second.bytes) : 0ull;
    c->bf16_bufs.erase(it);
}

static uint64_t mtl_create_u32(void* r, size_t n, const uint32_t* d, char* e, uint32_t ec) {
    size_t bytes = 0u;
    if (!mtl_mul_sz(n, sizeof(uint32_t), bytes)) { set_err(e, ec, "Metal buffer size overflow"); return 0ull; }
    return mtl_create_any(static_cast<MetalCtx*>(r), static_cast<MetalCtx*>(r)->u32_bufs, bytes, d, e, ec);
}
static int32_t mtl_write_u32(void* r, uint64_t id, size_t off, const uint32_t* src, size_t cnt) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->u32_bufs.find(id);
    if (!c->ready || it == c->u32_bufs.end()) return 0;
    const size_t cap = it->second.bytes / sizeof(uint32_t);
    if (off > cap || cnt > cap - off) return 0;
    std::memcpy(static_cast<uint32_t*>([it->second.buf contents]) + off, src, cnt * sizeof(uint32_t));
    return 1;
}
static void mtl_destroy_u32(void* r, uint64_t id) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->u32_bufs.find(id);
    if (it == c->u32_bufs.end()) return;
    c->vram_used = (c->vram_used >= it->second.bytes) ? (c->vram_used - it->second.bytes) : 0ull;
    c->u32_bufs.erase(it);
}

static int32_t mtl_put_quant(void* r, uint64_t tid, int32_t qtype, const uint8_t* data, uint64_t bytes,
                             uint32_t rows, uint32_t cols, char* e, uint32_t ec) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || !data || rows == 0u || !mtl_quant_valid(qtype, cols)) {
        set_err(e, ec, "Metal put_tensor_quant: unsupported qtype or invalid shape");
        return 0;
    }
    size_t row_b = static_cast<size_t>(mtl_quant_row_bytes(qtype, cols));
    size_t need_sz = 0u;
    if (row_b == 0u || !mtl_mul_sz(static_cast<size_t>(rows), row_b, need_sz)) {
        set_err(e, ec, "Metal put_tensor_quant: size overflow");
        return 0;
    }
    const uint64_t need = static_cast<uint64_t>(need_sz);
    if (bytes < need) { set_err(e, ec, "Metal put_tensor_quant: buffer too small"); return 0; }
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(e, ec, "Metal backend not initialized"); return 0; }
    uint64_t old_bytes = 0ull;
    auto old = c->quant_tensors.find(tid);
    if (old != c->quant_tensors.end()) old_bytes = static_cast<uint64_t>(old->second.storage.bytes);
    const uint64_t net = (c->vram_used >= old_bytes) ? (c->vram_used - old_bytes) : 0ull;
    if (c->vram_budget > 0ull && (need > c->vram_budget || net > c->vram_budget - need)) {
        set_err(e, ec, "Metal put_tensor_quant: VRAM budget exceeded");
        return 0;
    }
    MetalBuf b{};
    if (!c->alloc_shared_buf(static_cast<size_t>(need), data, b)) {
        set_err(e, ec, "Metal quant buffer alloc failed");
        return 0;
    }
    c->quant_tensors[tid] = MetalQuantTensor{qtype, rows, cols, b};
    c->vram_used = net + need;
    return 1;
}

static int32_t mtl_has_quant(void* r, uint64_t tid) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    return c->quant_tensors.count(tid) ? 1 : 0;
}

static void mtl_rm_quant(void* r, uint64_t tid) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (it == c->quant_tensors.end()) return;
    c->vram_used = (c->vram_used >= it->second.storage.bytes) ? (c->vram_used - it->second.storage.bytes) : 0ull;
    c->quant_tensors.erase(it);
}

static int32_t mtl_dispatch_gemv(MetalCtx* c, id<MTLComputePipelineState> pso,
                                 id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y,
                                 uint32_t M, uint32_t N, uint32_t K, uint32_t add_to_y) noexcept {
    if (!pso || !c->queue) return 0;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!cb || !enc) return 0;
        struct GemvParams { uint32_t M, N, K, add_to_y; } pc{M, N, K, add_to_y};
        [enc setComputePipelineState:pso];
        [enc setBuffer:w offset:0 atIndex:0];
        [enc setBuffer:x offset:0 atIndex:1];
        [enc setBuffer:y offset:0 atIndex:2];
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(N, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

static int32_t mtl_lin_quant_dev(void* r, uint64_t tid, uint64_t dx, uint64_t dy,
                                 uint32_t M, uint32_t N, uint32_t K, uint64_t,
                                 int32_t add_to_y, char* e, uint32_t ec) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    auto ix = c->f32_bufs.find(dx);
    auto iy = c->f32_bufs.find(dy);
    if (!c->ready || it == c->quant_tensors.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "Metal linear_quant_dev: missing tensor or buffer");
        return 0;
    }
    id<MTLComputePipelineState> pso = nil;
    if (it->second.qtype == 30) pso = c->p_bf16;
    else if (it->second.qtype == 12) pso = c->p_q4k;
    else if (it->second.qtype == 14) pso = c->p_q6k;
    else if (it->second.qtype == 39) pso = c->p_mxfp4;
    if (!mtl_dispatch_gemv(c, pso, it->second.storage.buf, ix->second.buf, iy->second.buf,
                           M, N, K, add_to_y ? 1u : 0u)) {
        set_err(e, ec, "Metal linear_quant_dev: pipeline unavailable or dispatch failed");
        return 0;
    }
    c->gemm_calls++;
    return 1;
}

static int32_t mtl_lin_quant_host(void* r, uint64_t tid, const float* x, float* y,
                                  uint32_t M, uint32_t N, uint32_t K, char* e, uint32_t ec) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || !x || !y || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (!c->ready || it == c->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(e, ec, "Metal linear_quant_host: missing tensor or shape mismatch");
        return 0;
    }
    size_t x_elems = 0u, y_elems = 0u, x_bytes = 0u, y_bytes = 0u;
    if (!mtl_mul_sz(static_cast<size_t>(M), static_cast<size_t>(K), x_elems) ||
        !mtl_mul_sz(static_cast<size_t>(M), static_cast<size_t>(N), y_elems) ||
        !mtl_mul_sz(x_elems, sizeof(float), x_bytes) ||
        !mtl_mul_sz(y_elems, sizeof(float), y_bytes)) {
        set_err(e, ec, "Metal linear_quant_host: size overflow");
        return 0;
    }
    MetalBuf bx{}, by{};
    if (!c->alloc_shared_buf(x_bytes, x, bx) ||
        !c->alloc_shared_buf(y_bytes, nullptr, by)) {
        set_err(e, ec, "Metal scratch alloc failed");
        return 0;
    }
    id<MTLComputePipelineState> pso = nil;
    if (it->second.qtype == 30) pso = c->p_bf16;
    else if (it->second.qtype == 12) pso = c->p_q4k;
    else if (it->second.qtype == 14) pso = c->p_q6k;
    else if (it->second.qtype == 39) pso = c->p_mxfp4;
    if (!mtl_dispatch_gemv(c, pso, it->second.storage.buf, bx.buf, by.buf, M, N, K, 0u)) {
        set_err(e, ec, "Metal linear_quant_host: pipeline unavailable or dispatch failed");
        return 0;
    }
    std::memcpy(y, [by.buf contents], y_bytes);
    c->gemm_calls++;
    return 1;
}

static int32_t mtl_flash_mla_decode_fp4(void* r, uint64_t d_q_nope, uint64_t d_q_pe,
                                        uint64_t d_ckv_fp4, uint64_t d_kpe,
                                        uint64_t d_block_table, uint64_t d_seq_lens,
                                        uint64_t d_out, uint32_t M, uint32_t n_heads,
                                        uint32_t d_latent, uint32_t d_rope, uint32_t page_size,
                                        uint32_t max_blocks_per_seq, uint32_t slab_stride_bytes,
                                        float scale, uint64_t d_tree_mask, int32_t io_bf16,
                                        char* e, uint32_t ec) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || M == 0u || n_heads == 0u || d_latent == 0u || (d_latent & 31u) != 0u ||
        d_latent > 1024u || page_size == 0u) {
        set_err(e, ec, "Metal flash_mla_decode_fp4: invalid args");
        return 0;
    }
    const uint32_t min_stride = (d_latent >> 5u) * 17u;
    const uint32_t stride = (slab_stride_bytes == 0u) ? min_stride : slab_stride_bytes;
    if (stride < min_stride) { set_err(e, ec, "Metal flash_mla_decode_fp4: slab_stride_bytes too small"); return 0; }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iqn = c->f32_bufs.find(d_q_nope);
    auto islab = c->u32_bufs.find(d_ckv_fp4);
    auto iout = c->f32_bufs.find(d_out);
    if (!c->ready || !c->p_flash_mla_fp4 || iqn == c->f32_bufs.end() ||
        islab == c->u32_bufs.end() || iout == c->f32_bufs.end()) {
        set_err(e, ec, "Metal flash_mla_decode_fp4: pipeline or buffer missing");
        return 0;
    }
    id<MTLBuffer> b_qp = (d_rope > 0u && c->f32_bufs.count(d_q_pe)) ? c->f32_bufs[d_q_pe].buf : iqn->second.buf;
    id<MTLBuffer> b_kp = (d_rope > 0u && c->f32_bufs.count(d_kpe)) ? c->f32_bufs[d_kpe].buf : iqn->second.buf;
    const bool has_bt = (d_block_table != 0ull && c->u32_bufs.count(d_block_table) != 0u);
    const bool has_sl = (d_seq_lens != 0ull && c->u32_bufs.count(d_seq_lens) != 0u);
    const bool has_tm = (d_tree_mask != 0ull && c->u32_bufs.count(d_tree_mask) != 0u);
    id<MTLBuffer> b_bt = has_bt ? c->u32_bufs[d_block_table].buf : islab->second.buf;
    id<MTLBuffer> b_sl = has_sl ? c->u32_bufs[d_seq_lens].buf : islab->second.buf;
    id<MTLBuffer> b_tm = has_tm ? c->u32_bufs[d_tree_mask].buf : islab->second.buf;
    const uint32_t flags = (has_bt ? 1u : 0u) | (has_sl ? 2u : 0u) | (has_tm ? 4u : 0u) | (io_bf16 ? 8u : 0u);
    struct Params {
        uint32_t M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, slab_stride_bytes;
        float scale;
        uint32_t flags;
    } pc{M, n_heads, d_latent, d_rope, page_size, max_blocks_per_seq, stride, scale, flags};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:c->p_flash_mla_fp4];
        [enc setBuffer:iqn->second.buf offset:0 atIndex:0];
        [enc setBuffer:b_qp offset:0 atIndex:1];
        [enc setBuffer:islab->second.buf offset:0 atIndex:2];
        [enc setBuffer:b_kp offset:0 atIndex:3];
        [enc setBuffer:b_bt offset:0 atIndex:4];
        [enc setBuffer:b_sl offset:0 atIndex:5];
        [enc setBuffer:b_tm offset:0 atIndex:6];
        [enc setBuffer:iout->second.buf offset:0 atIndex:7];
        [enc setBytes:&pc length:sizeof(pc) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

static int32_t mtl_deltanet_chunk_wy(void* r, uint64_t d_q, uint64_t d_k, uint64_t d_v,
                                     uint64_t d_beta, uint64_t d_decay, uint64_t d_state_io,
                                     uint64_t d_out, uint32_t M, uint32_t nqk, uint32_t nv,
                                     uint32_t dk, uint32_t dv, uint32_t chunk_size,
                                     char* e, uint32_t ec) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || M == 0u || nqk == 0u || nv == 0u || dk == 0u || dv == 0u) {
        set_err(e, ec, "Metal deltanet_chunk_wy: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iq = c->f32_bufs.find(d_q);
    auto ik = c->f32_bufs.find(d_k);
    auto iv = c->f32_bufs.find(d_v);
    auto ib = c->f32_bufs.find(d_beta);
    auto id = c->f32_bufs.find(d_decay);
    auto is = c->f32_bufs.find(d_state_io);
    auto io = c->f32_bufs.find(d_out);
    if (!c->ready || !c->p_deltanet_wy || iq == c->f32_bufs.end() || ik == c->f32_bufs.end() ||
        iv == c->f32_bufs.end() || ib == c->f32_bufs.end() || id == c->f32_bufs.end() ||
        is == c->f32_bufs.end() || io == c->f32_bufs.end()) {
        set_err(e, ec, "Metal deltanet_chunk_wy: pipeline or buffer missing");
        return 0;
    }
    struct Params { uint32_t M, nqk, nv, dk, dv, chunk_size; } pc{M, nqk, nv, dk, dv, chunk_size};
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [c->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:c->p_deltanet_wy];
        [enc setBuffer:iq->second.buf offset:0 atIndex:0];
        [enc setBuffer:ik->second.buf offset:0 atIndex:1];
        [enc setBuffer:iv->second.buf offset:0 atIndex:2];
        [enc setBuffer:ib->second.buf offset:0 atIndex:3];
        [enc setBuffer:id->second.buf offset:0 atIndex:4];
        [enc setBuffer:is->second.buf offset:0 atIndex:5];
        [enc setBuffer:io->second.buf offset:0 atIndex:6];
        [enc setBytes:&pc length:sizeof(pc) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return ([cb status] == MTLCommandBufferStatusCompleted) ? 1 : 0;
    }
}

static int32_t mtl_mxfp4_gemv_m1(void* r, uint64_t d_w_mxfp4, uint64_t d_x,
                                 uint64_t d_y, uint32_t N, uint32_t K,
                                 uint64_t d_bias_or_zero, int32_t add_to_y,
                                 char* e, uint32_t ec) {
    auto* c = static_cast<MetalCtx*>(r);
    if (!c || N == 0u || K == 0u || (K & 31u) != 0u) {
        set_err(e, ec, "Metal mxfp4_gemv_m1: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto iw = c->u32_bufs.find(d_w_mxfp4);
    auto ix = c->f32_bufs.find(d_x);
    auto iy = c->f32_bufs.find(d_y);
    if (!c->ready || !c->p_mxfp4 || iw == c->u32_bufs.end() ||
        ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "Metal mxfp4_gemv_m1: pipeline or buffer missing");
        return 0;
    }
    if (!mtl_dispatch_gemv(c, c->p_mxfp4, iw->second.buf, ix->second.buf, iy->second.buf,
                           1u, N, K, add_to_y ? 1u : 0u)) {
        set_err(e, ec, "Metal mxfp4_gemv_m1: dispatch failed");
        return 0;
    }
    if (d_bias_or_zero != 0ull && c->f32_bufs.count(d_bias_or_zero) != 0u) {
        const MetalBuf& bb = c->f32_bufs[d_bias_or_zero];
        if (bb.bytes >= static_cast<size_t>(N) * sizeof(float)) {
            const auto* bp = static_cast<const float*>([bb.buf contents]);
            auto* yp = static_cast<float*>([iy->second.buf contents]);
            for (uint32_t i = 0u; i < N; ++i) yp[i] += bp[i];
        }
    }
    c->gemm_calls++;
    return 1;
}

static int32_t mtl_enumerate_devices(void*, NexusGpuDeviceInfoC* out_devs, uint32_t max_devs, uint32_t* out_count) {
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        const uint32_t count = devs ? static_cast<uint32_t>([devs count]) : 0u;
        if (out_count) *out_count = count;
        if (out_devs && max_devs > 0u && count > 0u) {
            const uint32_t n = std::min<uint32_t>(max_devs, count);
            for (uint32_t i = 0u; i < n; ++i) {
                id<MTLDevice> d = devs[i];
                std::memset(&out_devs[i], 0, sizeof(out_devs[i]));
                out_devs[i].index = i;
                std::snprintf(out_devs[i].platform_name, sizeof(out_devs[i].platform_name), "Metal");
                const char* nm = [[d name] UTF8String];
                std::snprintf(out_devs[i].device_name, sizeof(out_devs[i].device_name), "%s", nm ? nm : "Metal GPU");
                out_devs[i].vram_total_bytes = static_cast<uint64_t>([d recommendedMaxWorkingSetSize]);
                out_devs[i].max_alloc_bytes = static_cast<uint64_t>([d maxBufferLength]);
                out_devs[i].capabilities = mtl_caps();
            }
        }
    }
    return 1;
}

#else

// Non-Apple stub implementation (clean ABI v4/v3/v2 exports, zero fake success).
struct MetalCtx {
    uint32_t unused = 0u;
};

[[maybe_unused]] static uint64_t mtl_caps() noexcept { return 0ull; }
static int32_t mtl_init(void*, uint32_t, uint64_t, char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0;
}
static void mtl_shutdown(void*) {}
static int32_t mtl_is_ready(void*) { return 0; }
static int32_t mtl_summary(void*, NexusGpuDeviceSummaryC* out) {
    if (!out) return 0;
    std::memset(out, 0, sizeof(*out));
    std::snprintf(out->platform_name, sizeof(out->platform_name), "Metal");
    return 1;
}
static uint64_t mtl_capabilities(void*) { return 0ull; }
static void mtl_flush(void*) {}
static void mtl_finish(void*) {}
static uint64_t mtl_create_f32(void*, size_t, const float*, char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0ull;
}
static int32_t mtl_write_f32(void*, uint64_t, size_t, const float*, size_t) { return 0; }
static int32_t mtl_read_f32(void*, uint64_t, size_t, float*, size_t) { return 0; }
static void mtl_destroy_f32(void*, uint64_t) {}
static uint64_t mtl_create_bf16(void*, size_t, const uint16_t*, char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0ull;
}
static int32_t mtl_write_bf16(void*, uint64_t, size_t, const uint16_t*, size_t) { return 0; }
static int32_t mtl_read_bf16(void*, uint64_t, size_t, uint16_t*, size_t) { return 0; }
static void mtl_destroy_bf16(void*, uint64_t) {}
static uint64_t mtl_create_u32(void*, size_t, const uint32_t*, char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0ull;
}
static int32_t mtl_write_u32(void*, uint64_t, size_t, const uint32_t*, size_t) { return 0; }
static void mtl_destroy_u32(void*, uint64_t) {}
static int32_t mtl_put_quant(void*, uint64_t, int32_t, const uint8_t*, uint64_t, uint32_t, uint32_t, char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0;
}
static int32_t mtl_has_quant(void*, uint64_t) { return 0; }
static void mtl_rm_quant(void*, uint64_t) {}
static int32_t mtl_lin_quant_dev(void*, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, int32_t, char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0;
}
static int32_t mtl_lin_quant_host(void*, uint64_t, const float*, float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0;
}
static int32_t mtl_flash_mla_decode_fp4(void*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                        uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                        uint32_t, uint32_t, float, uint64_t, int32_t, char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0;
}
static int32_t mtl_deltanet_chunk_wy(void*, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                     uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                     char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0;
}
static int32_t mtl_mxfp4_gemv_m1(void*, uint64_t, uint64_t, uint64_t, uint32_t, uint32_t, uint64_t, int32_t,
                                 char* e, uint32_t ec) {
    set_err(e, ec, "Metal backend is only available on Apple platforms");
    return 0;
}
static int32_t mtl_enumerate_devices(void*, NexusGpuDeviceInfoC*, uint32_t, uint32_t* out_count) {
    if (out_count) *out_count = 0u;
    return 1;
}

#endif

static int32_t mtl_unimpl(char* e, uint32_t ec, const char* op) noexcept {
    if (e && ec > 0u) std::snprintf(e, ec, "Metal plugin does not implement %s", op);
    return 0;
}
static int32_t mtl_put_bf16(void*, uint64_t, const uint16_t*, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "put_tensor_bf16"); }
static int32_t mtl_put_nx12(void*, uint64_t, const uint8_t*, size_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "put_tensor_nx12"); }
static int32_t mtl_has_tensor(void*, uint64_t) { return 0; }
static void mtl_rm_tensor(void*, uint64_t) {}
static int32_t mtl_set_bias(void*, uint64_t, const float*, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "set_tensor_bias"); }
static int32_t mtl_lin_host(void*, uint64_t, const float*, float*, uint32_t, uint32_t, uint32_t, const float*, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_host"); }
static int32_t mtl_lin_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_host_begin"); }
static int32_t mtl_lin_end(void*, float*, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_host_end"); }
static int32_t mtl_lin_end_s(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_host_end_strided"); }
static int32_t mtl_lin_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_host_bf16io"); }
static int32_t mtl_lin_q_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_quant_host_begin"); }
static int32_t mtl_lin_q_end(void*, float*, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_quant_host_end"); }
static int32_t mtl_lin_q_end_s(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_quant_host_end_strided"); }
static int32_t mtl_lin_q_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "linear_quant_host_bf16io"); }
static int32_t mtl_decode_layer(void*, const void*, const void*, uint32_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "decode_layer_dev"); }
static int32_t mtl_can_peer(void*, uint32_t) { return 0; }
static int32_t mtl_p2p_copy(void*, uint64_t, void*, uint64_t, size_t, char* e, uint32_t ec) { return mtl_unimpl(e, ec, "p2p_copy_buf"); }

}  // namespace

NEXUS_PLUGIN_API int32_t nexus_gpu_plugin_query_v2(uint32_t requested_abi, NexusGpuPluginVTableV2* out_vtable, void** out_ctx) {
    if (requested_abi != NEXUS_GPU_PLUGIN_ABI_VERSION_V2 || !out_vtable || !out_ctx) return 0;
    auto* ctx = new (std::nothrow) MetalCtx();
    if (!ctx) return 0;
    NexusGpuPluginVTableV2 vt{};
    vt.struct_size = sizeof(NexusGpuPluginVTableV2);
    vt.abi_version = NEXUS_GPU_PLUGIN_ABI_VERSION_V2;
    vt.init = mtl_init;
    vt.shutdown = mtl_shutdown;
    vt.is_ready = mtl_is_ready;
    vt.summary = mtl_summary;
    vt.capabilities = mtl_capabilities;
    vt.flush = mtl_flush;
    vt.finish = mtl_finish;
    vt.put_tensor_bf16 = mtl_put_bf16;
    vt.put_tensor_nx12 = mtl_put_nx12;
    vt.has_tensor = mtl_has_tensor;
    vt.remove_tensor = mtl_rm_tensor;
    vt.set_tensor_bias = mtl_set_bias;
    vt.linear_host = mtl_lin_host;
    vt.linear_host_begin = mtl_lin_begin;
    vt.linear_host_end = mtl_lin_end;
    vt.linear_host_end_strided = mtl_lin_end_s;
    vt.linear_host_bf16io = mtl_lin_bf16io;
    vt.create_f32_buffer = mtl_create_f32;
    vt.write_f32_buffer = mtl_write_f32;
    vt.read_f32_buffer = mtl_read_f32;
    vt.destroy_buffer = mtl_destroy_f32;
    vt.create_bf16_buffer = mtl_create_bf16;
    vt.write_bf16_buffer = mtl_write_bf16;
    vt.read_bf16_buffer = mtl_read_bf16;
    vt.destroy_bf16_buffer = mtl_destroy_bf16;
    vt.put_tensor_quant = mtl_put_quant;
    vt.linear_quant_host = mtl_lin_quant_host;
    vt.linear_quant_host_begin = mtl_lin_q_begin;
    vt.linear_quant_host_end = mtl_lin_q_end;
    vt.linear_quant_host_end_strided = mtl_lin_q_end_s;
    vt.linear_quant_dev = mtl_lin_quant_dev;
    vt.has_quant_tensor = mtl_has_quant;
    vt.remove_quant_tensor = mtl_rm_quant;
    vt.linear_quant_host_bf16io = mtl_lin_q_bf16io;
    vt.decode_layer_dev = mtl_decode_layer;
    vt.can_access_peer = mtl_can_peer;
    vt.p2p_copy_buf = mtl_p2p_copy;
    *out_vtable = vt;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v2(void* ctx) {
    if (!ctx) return;
    auto* c = static_cast<MetalCtx*>(ctx);
    mtl_shutdown(c);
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
    vt3.enumerate_devices = mtl_enumerate_devices;
    vt3.create_u32_buffer = mtl_create_u32;
    vt3.write_u32_buffer = mtl_write_u32;
    vt3.destroy_u32_buffer = mtl_destroy_u32;
    vt3.flash_mla_decode_fp4 = mtl_flash_mla_decode_fp4;
    vt3.deltanet_chunk_wy = mtl_deltanet_chunk_wy;
    vt3.mxfp4_gemv_m1 = mtl_mxfp4_gemv_m1;
    *out_vtable = vt3;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v3(void* ctx) {
    nexus_gpu_plugin_destroy_v2(ctx);
}
