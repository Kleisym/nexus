// NEXUS v42.0 OMEGA SYCL / oneAPI GPU Backend Plugin (ABI v3 + v2, default OFF).
// Portable USM-based implementation supporting Intel Arc/iGPU and Level Zero/OpenCL SYCL devices.

#include "cloud/nexus_gpu_plugin_abi.h"
#include "kernels/nexus_iq_tables.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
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

static inline uint64_t sycl_quant_row_bytes(int32_t qtype, uint32_t cols) noexcept {
    if (qtype == 2) return static_cast<uint64_t>(cols / 32u) * 18ull;
    if (qtype == 8) return static_cast<uint64_t>(cols / 32u) * 34ull;
    if (qtype == 16) return static_cast<uint64_t>(cols / 256u) * 66ull;
    if (qtype == 21) return static_cast<uint64_t>(cols / 256u) * 110ull;
    return 0ull;
}

static inline bool sycl_quant_valid(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return false;
    if (qtype == 2 || qtype == 8) return (cols % 32u) == 0u;
    if (qtype == 16 || qtype == 21) return (cols % 256u) == 0u;
    return false;
}

static inline float sycl_f16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    uint32_t e = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    uint32_t m = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = s;
    if (e == 0u) {
        if (m != 0u) {
            e = 1u;
            while ((m & 0x0400u) == 0u) { m <<= 1u; --e; }
            m &= 0x03FFu;
            bits = s | ((e + 112u) << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

struct SyclBuf {
    void* ptr = nullptr;
    size_t bytes = 0u;
};

struct SyclQuantTensor {
    int32_t qtype = 0;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    SyclBuf storage{};
};

struct SyclCtx {
    std::mutex mu;
    bool ready = false;
    uint32_t device_index = 0u;
    uint64_t vram_total = 0ull;
    uint64_t vram_budget = 0ull;
    uint64_t vram_used = 0ull;
    uint64_t gemm_calls = 0ull;
    uint64_t next_buf_id = 1ull;
    std::string dev_name;
    sycl::queue* q = nullptr;
    uint64_t* d_iq2_grid = nullptr;
    uint8_t* d_iq2_signs = nullptr;
    uint32_t* d_iq3_grid = nullptr;
    std::unordered_map<uint64_t, SyclQuantTensor> quant_tensors;
    std::unordered_map<uint64_t, SyclBuf> f32_bufs;
    std::unordered_map<uint64_t, SyclBuf> bf16_bufs;
    std::unordered_map<uint64_t, SyclBuf> u32_bufs;

    void release_locked() noexcept {
        if (q) {
            q->wait();
            for (auto& kv : quant_tensors) if (kv.second.storage.ptr) sycl::free(kv.second.storage.ptr, *q);
            for (auto& kv : f32_bufs) if (kv.second.ptr) sycl::free(kv.second.ptr, *q);
            for (auto& kv : bf16_bufs) if (kv.second.ptr) sycl::free(kv.second.ptr, *q);
            for (auto& kv : u32_bufs) if (kv.second.ptr) sycl::free(kv.second.ptr, *q);
            if (d_iq2_grid) sycl::free(d_iq2_grid, *q);
            if (d_iq2_signs) sycl::free(d_iq2_signs, *q);
            if (d_iq3_grid) sycl::free(d_iq3_grid, *q);
            delete q;
            q = nullptr;
        }
        d_iq2_grid = nullptr; d_iq2_signs = nullptr; d_iq3_grid = nullptr;
        quant_tensors.clear(); f32_bufs.clear(); bf16_bufs.clear(); u32_bufs.clear();
        vram_used = 0ull;
        ready = false;
    }
};

static uint64_t sy_caps() noexcept {
    return NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_U32_BUF | NEXUS_GPU_CAP_IQ2_XXS |
           NEXUS_GPU_CAP_IQ3_S | NEXUS_GPU_CAP_SYCL_ONEAPI;
}

static int32_t sy_init(void* raw, uint32_t device_index, uint64_t vram_budget_bytes, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<SyclCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();
    try {
        auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (devs.empty() || device_index >= devs.size()) {
            set_err(err_buf, err_cap, "SYCL GPU device_index out of range or no GPU devices found");
            return 0;
        }
        const auto& dev = devs[device_index];
        c->q = new sycl::queue(dev, sycl::property::queue::in_order{});
        c->dev_name = dev.get_info<sycl::info::device::name>();
        c->device_index = device_index;
        c->vram_total = dev.get_info<sycl::info::device::global_mem_size>();
        c->vram_budget = (vram_budget_bytes > 0ull)
            ? std::min<uint64_t>(vram_budget_bytes, (c->vram_total * 85ull) / 100ull)
            : ((c->vram_total * 80ull) / 100ull);
        c->d_iq2_grid = sycl::malloc_device<uint64_t>(256u, *c->q);
        c->d_iq2_signs = sycl::malloc_device<uint8_t>(128u, *c->q);
        c->d_iq3_grid = sycl::malloc_device<uint32_t>(512u, *c->q);
        c->q->memcpy(c->d_iq2_grid, nexus::iq::kIq2XxsGrid, sizeof(nexus::iq::kIq2XxsGrid));
        c->q->memcpy(c->d_iq2_signs, nexus::iq::kSignsIq2Xs, sizeof(nexus::iq::kSignsIq2Xs));
        c->q->memcpy(c->d_iq3_grid, nexus::iq::kIq3SGrid, sizeof(nexus::iq::kIq3SGrid));
        c->q->wait();
        c->ready = true;
        return 1;
    } catch (const std::exception& ex) {
        c->release_locked();
        set_err(err_buf, err_cap, std::string("SYCL init failed: ") + ex.what());
        return 0;
    }
}

static void sy_shutdown(void* raw) {
    auto* c = static_cast<SyclCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    c->release_locked();
}
static int32_t sy_is_ready(void* raw) { auto* c = static_cast<SyclCtx*>(raw); return (c && c->ready) ? 1 : 0; }
static int32_t sy_summary(void* raw, NexusGpuDeviceSummaryC* out) {
    auto* c = static_cast<SyclCtx*>(raw);
    if (!c || !out) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    std::memset(out, 0, sizeof(*out));
    out->available = c->ready ? 1u : 0u;
    out->device_index = c->device_index;
    std::snprintf(out->platform_name, sizeof(out->platform_name), "SYCL");
    std::snprintf(out->device_name, sizeof(out->device_name), "%s", c->dev_name.c_str());
    out->tensors_resident = static_cast<uint32_t>(c->quant_tensors.size());
    out->vram_total_bytes = c->vram_total;
    out->max_alloc_bytes = c->vram_total;
    out->vram_budget_bytes = c->vram_budget;
    out->vram_used_bytes = c->vram_used;
    out->gemm_calls = c->gemm_calls;
    out->capabilities = sy_caps();
    return 1;
}
static uint64_t sy_capabilities(void*) { return sy_caps(); }
static void sy_flush(void*) {}
static void sy_finish(void* raw) {
    auto* c = static_cast<SyclCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    if (c->ready && c->q) c->q->wait();
}
static int32_t sy_unimpl(char* e, uint32_t ec, const char* op) noexcept {
    set_err(e, ec, std::string("SYCL plugin op not yet implemented: ") + op);
    return 0;
}

static uint64_t sy_alloc_buf(SyclCtx* c, std::unordered_map<uint64_t, SyclBuf>& m, size_t bytes, const void* init, char* e, uint32_t ec) {
    if (!c || bytes == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || !c->q) { set_err(e, ec, "SYCL backend not initialized"); return 0ull; }
    void* ptr = sycl::malloc_device(bytes, *c->q);
    if (!ptr) { set_err(e, ec, "SYCL malloc_device failed"); return 0ull; }
    if (init) { c->q->memcpy(ptr, init, bytes); c->q->wait(); }
    const uint64_t id = c->next_buf_id++;
    m[id] = SyclBuf{ptr, bytes};
    c->vram_used += bytes;
    return id;
}

static uint64_t sy_create_f32(void* r, size_t n, const float* d, char* e, uint32_t ec) { return sy_alloc_buf(static_cast<SyclCtx*>(r), static_cast<SyclCtx*>(r)->f32_bufs, n * sizeof(float), d, e, ec); }
static int32_t sy_write_f32(void* r, uint64_t id, size_t off, const float* src, size_t cnt) {
    auto* c = static_cast<SyclCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end() || (off + cnt) * sizeof(float) > it->second.bytes) return 0;
    c->q->memcpy(static_cast<float*>(it->second.ptr) + off, src, cnt * sizeof(float)); c->q->wait(); return 1;
}
static int32_t sy_read_f32(void* r, uint64_t id, size_t off, float* dst, size_t cnt) {
    auto* c = static_cast<SyclCtx*>(r); if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id);
    if (!c->ready || it == c->f32_bufs.end() || (off + cnt) * sizeof(float) > it->second.bytes) return 0;
    c->q->memcpy(dst, static_cast<const float*>(it->second.ptr) + off, cnt * sizeof(float)); c->q->wait(); return 1;
}
static void sy_destroy_f32(void* r, uint64_t id) {
    auto* c = static_cast<SyclCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->f32_bufs.find(id); if (it == c->f32_bufs.end()) return;
    if (c->q && it->second.ptr) sycl::free(it->second.ptr, *c->q);
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->f32_bufs.erase(it);
}

static uint64_t sy_create_bf16(void* r, size_t n, const uint16_t* d, char* e, uint32_t ec) { return sy_alloc_buf(static_cast<SyclCtx*>(r), static_cast<SyclCtx*>(r)->bf16_bufs, n * sizeof(uint16_t), d, e, ec); }
static int32_t sy_write_bf16(void* r, uint64_t id, size_t off, const uint16_t* src, size_t cnt) {
    auto* c = static_cast<SyclCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end() || (off + cnt) * sizeof(uint16_t) > it->second.bytes) return 0;
    c->q->memcpy(static_cast<uint16_t*>(it->second.ptr) + off, src, cnt * sizeof(uint16_t)); c->q->wait(); return 1;
}
static int32_t sy_read_bf16(void* r, uint64_t id, size_t off, uint16_t* dst, size_t cnt) {
    auto* c = static_cast<SyclCtx*>(r); if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id);
    if (!c->ready || it == c->bf16_bufs.end() || (off + cnt) * sizeof(uint16_t) > it->second.bytes) return 0;
    c->q->memcpy(dst, static_cast<const uint16_t*>(it->second.ptr) + off, cnt * sizeof(uint16_t)); c->q->wait(); return 1;
}
static void sy_destroy_bf16(void* r, uint64_t id) {
    auto* c = static_cast<SyclCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->bf16_bufs.find(id); if (it == c->bf16_bufs.end()) return;
    if (c->q && it->second.ptr) sycl::free(it->second.ptr, *c->q);
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->bf16_bufs.erase(it);
}

static uint64_t sy_create_u32(void* r, size_t n, const uint32_t* d, char* e, uint32_t ec) { return sy_alloc_buf(static_cast<SyclCtx*>(r), static_cast<SyclCtx*>(r)->u32_bufs, n * sizeof(uint32_t), d, e, ec); }
static int32_t sy_write_u32(void* r, uint64_t id, size_t off, const uint32_t* src, size_t cnt) {
    auto* c = static_cast<SyclCtx*>(r); if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->u32_bufs.find(id);
    if (!c->ready || it == c->u32_bufs.end() || (off + cnt) * sizeof(uint32_t) > it->second.bytes) return 0;
    c->q->memcpy(static_cast<uint32_t*>(it->second.ptr) + off, src, cnt * sizeof(uint32_t)); c->q->wait(); return 1;
}
static void sy_destroy_u32(void* r, uint64_t id) {
    auto* c = static_cast<SyclCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->u32_bufs.find(id); if (it == c->u32_bufs.end()) return;
    if (c->q && it->second.ptr) sycl::free(it->second.ptr, *c->q);
    if (c->vram_used >= it->second.bytes) c->vram_used -= it->second.bytes; else c->vram_used = 0ull;
    c->u32_bufs.erase(it);
}

static int32_t sy_put_quant(void* r, uint64_t tid, int32_t qtype, const uint8_t* data, uint64_t bytes, uint32_t rows, uint32_t cols, char* e, uint32_t ec) {
    auto* c = static_cast<SyclCtx*>(r);
    if (!c || !data || rows == 0u || !sycl_quant_valid(qtype, cols)) { set_err(e, ec, "SYCL put_tensor_quant: invalid args"); return 0; }
    const uint64_t need = static_cast<uint64_t>(rows) * sycl_quant_row_bytes(qtype, cols);
    if (bytes < need) { set_err(e, ec, "SYCL put_tensor_quant: buffer too small"); return 0; }
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || !c->q) return 0;
    void* ptr = sycl::malloc_device(static_cast<size_t>(need), *c->q);
    if (!ptr) { set_err(e, ec, "SYCL quant malloc_device failed"); return 0; }
    c->q->memcpy(ptr, data, static_cast<size_t>(need));
    c->q->wait();
    auto old = c->quant_tensors.find(tid);
    if (old != c->quant_tensors.end()) {
        if (old->second.storage.ptr) sycl::free(old->second.storage.ptr, *c->q);
        if (c->vram_used >= old->second.storage.bytes) c->vram_used -= old->second.storage.bytes;
    }
    c->quant_tensors[tid] = SyclQuantTensor{qtype, rows, cols, SyclBuf{ptr, static_cast<size_t>(need)}};
    c->vram_used += need;
    return 1;
}

static int32_t sy_lin_q_dev(void* r, uint64_t tid, uint64_t dx, uint64_t dy, uint32_t M, uint32_t N, uint32_t K, uint64_t db, int32_t add_to_y, char* e, uint32_t ec) {
    auto* c = static_cast<SyclCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    auto ix = c->f32_bufs.find(dx);
    auto iy = c->f32_bufs.find(dy);
    if (!c->ready || it == c->quant_tensors.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(e, ec, "SYCL linear_quant_dev: missing tensor or buffer"); return 0;
    }
    const auto qt = it->second.qtype;
    const auto* w_ptr = static_cast<const uint8_t*>(it->second.storage.ptr);
    const auto* x_ptr = static_cast<const float*>(ix->second.ptr);
    auto* y_ptr = static_cast<float*>(iy->second.ptr);
    const float* b_ptr = (db != 0ull && c->f32_bufs.count(db)) ? static_cast<const float*>(c->f32_bufs[db].ptr) : nullptr;
    const uint64_t* g2 = c->d_iq2_grid;
    const uint8_t* sg2 = c->d_iq2_signs;
    const uint32_t* g3 = c->d_iq3_grid;
    const size_t row_b = static_cast<size_t>(sycl_quant_row_bytes(qt, K));
    const bool addy = (add_to_y != 0);
    c->q->parallel_for(sycl::range<2>(M, N), [=](sycl::id<2> idx) {
        const uint32_t m = static_cast<uint32_t>(idx[0]);
        const uint32_t n = static_cast<uint32_t>(idx[1]);
        const uint8_t* rp = w_ptr + static_cast<size_t>(n) * row_b;
        const float* xr = x_ptr + static_cast<size_t>(m) * K;
        float acc = b_ptr ? b_ptr[n] : 0.0f;
        if (qt == 2) {
            const uint32_t nb = K / 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
                const float d = sycl_f16_to_f32(dh);
                const uint32_t col0 = b * 32u;
                float blk = 0.0f;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t q = bp[2u + j];
                    blk += static_cast<float>(static_cast<int>(q & 0x0Fu) - 8) * xr[col0 + j];
                    blk += static_cast<float>(static_cast<int>(q >> 4u) - 8) * xr[col0 + j + 16u];
                }
                acc += d * blk;
            }
        } else if (qt == 8) {
            const uint32_t nb = K / 32u;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* bp = rp + static_cast<size_t>(b) * 34u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
                const float d = sycl_f16_to_f32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
                const uint32_t col0 = b * 32u;
                float blk = 0.0f;
                for (uint32_t j = 0u; j < 32u; ++j) blk += static_cast<float>(qs[j]) * xr[col0 + j];
                acc += d * blk;
            }
        } else if (qt == 16) {
            const uint32_t nsb = K / 256u;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const uint8_t* bp = rp + static_cast<size_t>(sb) * 66u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
                const float d = sycl_f16_to_f32(dh);
                for (uint32_t ib = 0u; ib < 8u; ++ib) {
                    const uint8_t* ap = bp + 2u + ib * 8u;
                    const uint32_t aux0 = uint32_t(ap[0]) | (uint32_t(ap[1]) << 8u) | (uint32_t(ap[2]) << 16u) | (uint32_t(ap[3]) << 24u);
                    const uint32_t aux1 = uint32_t(ap[4]) | (uint32_t(ap[5]) << 8u) | (uint32_t(ap[6]) << 16u) | (uint32_t(ap[7]) << 24u);
                    const float db = d * (0.5f + static_cast<float>(aux1 >> 28u)) * 0.25f;
                    const uint32_t col0 = sb * 256u + ib * 32u;
                    float blk = 0.0f;
                    for (uint32_t l = 0u; l < 4u; ++l) {
                        const uint64_t g64 = g2[(aux0 >> (l * 8u)) & 0xFFu];
                        const uint8_t sgn = sg2[(aux1 >> (l * 7u)) & 127u];
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const float gv = static_cast<float>((g64 >> (j * 8u)) & 0xFFu);
                            blk += (((sgn >> j) & 1u) ? -gv : gv) * xr[col0 + l * 8u + j];
                        }
                    }
                    acc += db * blk;
                }
            }
        } else {
            const uint32_t nsb = K / 256u;
            for (uint32_t sb = 0u; sb < nsb; ++sb) {
                const uint8_t* bp = rp + static_cast<size_t>(sb) * 110u;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
                const float d = sycl_f16_to_f32(dh);
                const uint8_t* qs = bp + 2u;
                const uint8_t* qh = bp + 66u;
                const uint8_t* sg = bp + 74u;
                const uint8_t* sc = bp + 106u;
                for (uint32_t ib = 0u; ib < 8u; ++ib) {
                    const uint32_t sc4 = (ib & 1u) ? (sc[ib >> 1u] >> 4u) : (sc[ib >> 1u] & 0x0Fu);
                    const float db = d * static_cast<float>(1u + 2u * sc4);
                    const uint32_t col0 = sb * 256u + ib * 32u;
                    float blk = 0.0f;
                    for (uint32_t l = 0u; l < 4u; ++l) {
                        const uint32_t idx1 = uint32_t(qs[ib * 8u + 2u * l]) | ((uint32_t(qh[ib]) << (8u - 2u * l)) & 256u);
                        const uint32_t idx2 = uint32_t(qs[ib * 8u + 2u * l + 1u]) | ((uint32_t(qh[ib]) << (7u - 2u * l)) & 256u);
                        const uint32_t gw1 = g3[idx1], gw2 = g3[idx2];
                        const uint8_t sgn = sg[ib * 4u + l];
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            const float v1 = static_cast<float>((gw1 >> (j * 8u)) & 0xFFu);
                            const float v2 = static_cast<float>((gw2 >> (j * 8u)) & 0xFFu);
                            blk += (((sgn >> j) & 1u) ? -v1 : v1) * xr[col0 + l * 8u + j];
                            blk += (((sgn >> (j + 4u)) & 1u) ? -v2 : v2) * xr[col0 + l * 8u + j + 4u];
                        }
                    }
                    acc += db * blk;
                }
            }
        }
        const size_t yi = static_cast<size_t>(m) * N + n;
        y_ptr[yi] = addy ? (y_ptr[yi] + acc) : acc;
    });
    c->q->wait();
    c->gemm_calls++;
    return 1;
}

static int32_t sy_lin_quant(void* r, uint64_t tid, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, char* e, uint32_t ec) {
    const uint64_t dx = sy_create_f32(r, static_cast<size_t>(M) * K, x, e, ec);
    const uint64_t dy = sy_create_f32(r, static_cast<size_t>(M) * N, nullptr, e, ec);
    int32_t ok = (dx && dy) ? sy_lin_q_dev(r, tid, dx, dy, M, N, K, 0ull, 0, e, ec) : 0;
    if (ok) ok = sy_read_f32(r, dy, 0u, y, static_cast<size_t>(M) * N);
    if (dx) sy_destroy_f32(r, dx);
    if (dy) sy_destroy_f32(r, dy);
    return ok;
}

static int32_t sy_has_quant(void* r, uint64_t tid) { auto* c = static_cast<SyclCtx*>(r); if (!c) return 0; std::lock_guard<std::mutex> lk(c->mu); return c->quant_tensors.count(tid) ? 1 : 0; }
static void sy_rm_quant(void* r, uint64_t tid) {
    auto* c = static_cast<SyclCtx*>(r); if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu); auto it = c->quant_tensors.find(tid); if (it == c->quant_tensors.end()) return;
    if (c->q && it->second.storage.ptr) sycl::free(it->second.storage.ptr, *c->q);
    if (c->vram_used >= it->second.storage.bytes) c->vram_used -= it->second.storage.bytes; else c->vram_used = 0ull;
    c->quant_tensors.erase(it);
}

static int32_t sy_silu_mul_dev(void* r, uint64_t dg, uint64_t du, uint64_t dout, uint32_t total) {
    auto* c = static_cast<SyclCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || !c->f32_bufs.count(dg) || !c->f32_bufs.count(du) || !c->f32_bufs.count(dout)) return 0;
    const auto* gp = static_cast<const float*>(c->f32_bufs[dg].ptr);
    const auto* up = static_cast<const float*>(c->f32_bufs[du].ptr);
    auto* op = static_cast<float*>(c->f32_bufs[dout].ptr);
    c->q->parallel_for(sycl::range<1>(total), [=](sycl::id<1> i) {
        const float g = gp[i];
        const float ng = sycl::clamp(-g, -88.0f, 88.0f);
        op[i] = (g / (1.0f + sycl::exp(ng))) * up[i];
    });
    c->q->wait();
    return 1;
}

static int32_t sy_add_inplace_dev(void* r, uint64_t ddst, uint64_t dsrc, uint32_t total) {
    auto* c = static_cast<SyclCtx*>(r); if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready || !c->f32_bufs.count(ddst) || !c->f32_bufs.count(dsrc)) return 0;
    auto* dp = static_cast<float*>(c->f32_bufs[ddst].ptr);
    const auto* sp = static_cast<const float*>(c->f32_bufs[dsrc].ptr);
    c->q->parallel_for(sycl::range<1>(total), [=](sycl::id<1> i) { dp[i] += sp[i]; });
    c->q->wait();
    return 1;
}

static int32_t sy_enumerate_devices(void*, NexusGpuDeviceInfoC* out_devs, uint32_t max_devs, uint32_t* out_count) {
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (out_count) *out_count = static_cast<uint32_t>(devs.size());
    if (!out_devs || max_devs == 0u) return 1;
    const uint32_t n = std::min<uint32_t>(max_devs, static_cast<uint32_t>(devs.size()));
    for (uint32_t i = 0u; i < n; ++i) {
        std::memset(&out_devs[i], 0, sizeof(out_devs[i]));
        out_devs[i].index = i;
        std::snprintf(out_devs[i].platform_name, sizeof(out_devs[i].platform_name), "SYCL");
        std::snprintf(out_devs[i].device_name, sizeof(out_devs[i].device_name), "%s", devs[i].get_info<sycl::info::device::name>().c_str());
        out_devs[i].vram_total_bytes = devs[i].get_info<sycl::info::device::global_mem_size>();
        out_devs[i].max_alloc_bytes = out_devs[i].vram_total_bytes;
        out_devs[i].capabilities = sy_caps();
    }
    return 1;
}

static int32_t sy_put_bf16(void*, uint64_t, const uint16_t*, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "put_tensor_bf16"); }
static int32_t sy_put_nx12(void*, uint64_t, const uint8_t*, size_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "put_tensor_nx12"); }
static int32_t sy_has_tensor(void*, uint64_t) { return 0; }
static void sy_rm_tensor(void*, uint64_t) {}
static int32_t sy_set_bias(void*, uint64_t, const float*, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "set_tensor_bias"); }
static int32_t sy_lin_host(void*, uint64_t, const float*, float*, uint32_t, uint32_t, uint32_t, const float*, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_host"); }
static int32_t sy_lin_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_host_begin"); }
static int32_t sy_lin_end(void*, float*, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_host_end"); }
static int32_t sy_lin_end_s(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_host_end_strided"); }
static int32_t sy_lin_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_host_bf16io"); }
static int32_t sy_lin_q_begin(void*, uint64_t, const float*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_quant_host_begin"); }
static int32_t sy_lin_q_end(void*, float*, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_quant_host_end"); }
static int32_t sy_lin_q_end_s(void*, float*, uint32_t, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_quant_host_end_strided"); }
static int32_t sy_lin_q_bf16io(void*, uint64_t, const uint16_t*, uint16_t*, uint32_t, uint32_t, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "linear_quant_host_bf16io"); }
static int32_t sy_decode_layer(void*, const void*, const void*, uint32_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "decode_layer_dev"); }
static int32_t sy_can_peer(void*, uint32_t) { return 0; }
static int32_t sy_p2p_copy(void*, uint64_t, void*, uint64_t, size_t, char* e, uint32_t ec) { return sy_unimpl(e, ec, "p2p_copy_buf"); }

}  // namespace

NEXUS_PLUGIN_API int32_t nexus_gpu_plugin_query_v2(uint32_t requested_abi, NexusGpuPluginVTableV2* out_vtable, void** out_ctx) {
    if (requested_abi != NEXUS_GPU_PLUGIN_ABI_VERSION_V2 || !out_vtable || !out_ctx) return 0;
    auto* ctx = new (std::nothrow) SyclCtx();
    if (!ctx) return 0;
    NexusGpuPluginVTableV2 vt{};
    vt.struct_size = sizeof(NexusGpuPluginVTableV2);
    vt.abi_version = NEXUS_GPU_PLUGIN_ABI_VERSION_V2;
    vt.init = sy_init;
    vt.shutdown = sy_shutdown;
    vt.is_ready = sy_is_ready;
    vt.summary = sy_summary;
    vt.capabilities = sy_capabilities;
    vt.flush = sy_flush;
    vt.finish = sy_finish;
    vt.put_tensor_bf16 = sy_put_bf16;
    vt.put_tensor_nx12 = sy_put_nx12;
    vt.has_tensor = sy_has_tensor;
    vt.remove_tensor = sy_rm_tensor;
    vt.set_tensor_bias = sy_set_bias;
    vt.linear_host = sy_lin_host;
    vt.linear_host_begin = sy_lin_begin;
    vt.linear_host_end = sy_lin_end;
    vt.linear_host_end_strided = sy_lin_end_s;
    vt.linear_host_bf16io = sy_lin_bf16io;
    vt.create_f32_buffer = sy_create_f32;
    vt.write_f32_buffer = sy_write_f32;
    vt.read_f32_buffer = sy_read_f32;
    vt.destroy_buffer = sy_destroy_f32;
    vt.create_bf16_buffer = sy_create_bf16;
    vt.write_bf16_buffer = sy_write_bf16;
    vt.read_bf16_buffer = sy_read_bf16;
    vt.destroy_bf16_buffer = sy_destroy_bf16;
    vt.put_tensor_quant = sy_put_quant;
    vt.linear_quant_host = sy_lin_quant;
    vt.linear_quant_host_begin = sy_lin_q_begin;
    vt.linear_quant_host_end = sy_lin_q_end;
    vt.linear_quant_host_end_strided = sy_lin_q_end_s;
    vt.linear_quant_dev = sy_lin_q_dev;
    vt.has_quant_tensor = sy_has_quant;
    vt.remove_quant_tensor = sy_rm_quant;
    vt.linear_quant_host_bf16io = sy_lin_q_bf16io;
    vt.decode_layer_dev = sy_decode_layer;
    vt.can_access_peer = sy_can_peer;
    vt.p2p_copy_buf = sy_p2p_copy;
    *out_vtable = vt;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v2(void* ctx) {
    if (!ctx) return;
    auto* c = static_cast<SyclCtx*>(ctx);
    sy_shutdown(c);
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
    vt3.enumerate_devices = sy_enumerate_devices;
    vt3.create_u32_buffer = sy_create_u32;
    vt3.write_u32_buffer = sy_write_u32;
    vt3.destroy_u32_buffer = sy_destroy_u32;
    vt3.silu_mul_dev = sy_silu_mul_dev;
    vt3.add_inplace_dev = sy_add_inplace_dev;
    *out_vtable = vt3;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v3(void* ctx) {
    nexus_gpu_plugin_destroy_v2(ctx);
}
