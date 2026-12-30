// NEXUS v42.0 OMEGA Mock GPU Backend Plugin (ABI v3 + v2 test harness, default OFF).
// Zero external SDK deps. Provides real host-RAM reference compute for BF16, Q4_0, Q8_0,
// IQ2_XXS, IQ3_S, U32 bufs, BF16-IO, async split, device primitives, batched decode + tree mask,
// absorbed MLA, grouped MoE, ffn_block_*, ffn_chain_quant_f32, and P2P copy across 2 virtual devices.

#include "cloud/nexus_gpu_plugin_abi.h"
#include "kernels/nexus_iq_tables.hpp"
#include "kernels/nexus_nxq_tables.hpp"
#include "klt3/nexus_bf16_x12.hpp"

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

static constexpr uint32_t kMockDeviceCount = 2u;
static constexpr uint64_t kMockTotalVram = 4ull * 1024ull * 1024ull * 1024ull;

static void set_err(char* err_buf, uint32_t err_cap, const std::string& msg) noexcept {
    if (!err_buf || err_cap == 0u) return;
    std::snprintf(err_buf, err_cap, "%s", msg.c_str());
}

static inline float bf16_to_f32(uint16_t u) noexcept {
    const uint32_t b = static_cast<uint32_t>(u) << 16u;
    float v = 0.0f;
    std::memcpy(&v, &b, 4u);
    return v;
}

static inline uint16_t f32_to_bf16_rne(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static inline float f16_to_f32(uint16_t h) noexcept {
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
}

struct MockBf16Tensor {
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    std::vector<float> w_f32;
    std::vector<float> bias;
};

struct MockQuantTensor {
    int32_t qtype = 0;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    std::vector<uint8_t> raw;
};

struct MockCtx {
    std::mutex mu;
    bool ready = false;
    uint32_t device_index = 0u;
    uint64_t vram_budget = kMockTotalVram;
    uint64_t vram_used = 0ull;
    uint64_t gemm_calls = 0ull;
    uint64_t next_buf_id = 1ull;
    std::unordered_map<uint64_t, MockBf16Tensor> tensors;
    std::unordered_map<uint64_t, MockQuantTensor> quant_tensors;
    std::unordered_map<uint64_t, std::vector<float>> f32_bufs;
    std::unordered_map<uint64_t, std::vector<uint16_t>> bf16_bufs;
    std::unordered_map<uint64_t, std::vector<uint32_t>> u32_bufs;
    std::vector<float> pending_y;
    uint32_t pending_M = 0u;
    uint32_t pending_N = 0u;
    bool has_pending = false;
};

static int32_t mk_init(void* raw, uint32_t device_index, uint64_t vram_budget_bytes, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (device_index >= kMockDeviceCount) {
        set_err(err_buf, err_cap, "Mock device_index " + std::to_string(device_index) + " out of range (max 1)");
        return 0;
    }
    c->tensors.clear();
    c->quant_tensors.clear();
    c->f32_bufs.clear();
    c->bf16_bufs.clear();
    c->u32_bufs.clear();
    c->pending_y.clear();
    c->has_pending = false;
    c->device_index = device_index;
    c->vram_budget = (vram_budget_bytes > 0ull) ? std::min<uint64_t>(vram_budget_bytes, kMockTotalVram) : kMockTotalVram;
    c->vram_used = 0ull;
    c->gemm_calls = 0ull;
    c->ready = true;
    return 1;
}

static void mk_shutdown(void* raw) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    c->tensors.clear();
    c->quant_tensors.clear();
    c->f32_bufs.clear();
    c->bf16_bufs.clear();
    c->u32_bufs.clear();
    c->pending_y.clear();
    c->has_pending = false;
    c->vram_used = 0ull;
    c->ready = false;
}

static int32_t mk_is_ready(void* raw) {
    auto* c = static_cast<MockCtx*>(raw);
    return (c && c->ready) ? 1 : 0;
}

static inline uint64_t mk_caps_mask() noexcept {
    return NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_BF16_IO | NEXUS_GPU_CAP_FUSED_FFN |
           NEXUS_GPU_CAP_FFN_CHAIN | NEXUS_GPU_CAP_ASYNC_SPLIT | NEXUS_GPU_CAP_P2P_DIRECT |
           NEXUS_GPU_CAP_U32_BUF | NEXUS_GPU_CAP_BATCH_DECODE | NEXUS_GPU_CAP_TREE_MASK |
           NEXUS_GPU_CAP_MLA | NEXUS_GPU_CAP_GROUPED_MOE |
           NEXUS_GPU_CAP_IQ2_XXS | NEXUS_GPU_CAP_IQ3_S |
           NEXUS_GPU_CAP_NXQ4_H | NEXUS_GPU_CAP_NXQ2_H | NEXUS_GPU_CAP_NXQ2_E8 |
           NEXUS_GPU_CAP_NXQ_FUSED_SWIGLU;
}

static int32_t mk_summary(void* raw, NexusGpuDeviceSummaryC* out) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !out) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    std::memset(out, 0, sizeof(*out));
    out->available = c->ready ? 1u : 0u;
    out->device_index = c->device_index;
    std::snprintf(out->platform_name, sizeof(out->platform_name), "NEXUS Mock");
    std::snprintf(out->device_name, sizeof(out->device_name), "NEXUS Mock GPU #%u", c->device_index);
    out->compute_units = 4u;
    out->max_clock_mhz = 1000u;
    out->tensors_resident = static_cast<uint32_t>(c->tensors.size() + c->quant_tensors.size());
    out->vram_total_bytes = kMockTotalVram;
    out->max_alloc_bytes = kMockTotalVram;
    out->vram_budget_bytes = c->vram_budget;
    out->vram_used_bytes = c->vram_used;
    out->gemm_calls = c->gemm_calls;
    out->capabilities = mk_caps_mask();
    return 1;
}

static uint64_t mk_capabilities(void*) {
    return mk_caps_mask();
}
static void mk_flush(void*) {}
static void mk_finish(void*) {}

static int32_t mk_put_bf16(void* raw, uint64_t tid, const uint16_t* src, uint32_t rows, uint32_t cols, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !src || rows == 0u || cols == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(err_buf, err_cap, "Mock backend not initialized"); return 0; }
    const uint64_t need = static_cast<uint64_t>(rows) * cols * 2ull;
    uint64_t old = 0ull;
    auto it = c->tensors.find(tid);
    if (it != c->tensors.end()) old = static_cast<uint64_t>(it->second.rows) * it->second.cols * 2ull;
    const uint64_t net = (c->vram_used >= old) ? (c->vram_used - old) : 0ull;
    if (net + need > c->vram_budget) { set_err(err_buf, err_cap, "Mock VRAM budget exceeded"); return 0; }
    MockBf16Tensor t{};
    t.rows = rows;
    t.cols = cols;
    t.w_f32.resize(static_cast<size_t>(rows) * cols);
    for (size_t i = 0u; i < t.w_f32.size(); ++i) t.w_f32[i] = bf16_to_f32(src[i]);
    c->tensors[tid] = std::move(t);
    c->vram_used = net + need;
    return 1;
}

static int32_t mk_put_nx12(void* raw, uint64_t tid, const uint8_t* blob, size_t bytes, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !blob || bytes < sizeof(nexus::klt3::NexusX12MatHeader)) {
        set_err(err_buf, err_cap, "Mock put_tensor_nx12: invalid blob");
        return 0;
    }
    nexus::klt3::NexusX12MatHeader hdr{};
    std::memcpy(&hdr, blob, sizeof(hdr));
    if (hdr.rows == 0u || hdr.cols == 0u || (hdr.cols % 32u) != 0u) {
        set_err(err_buf, err_cap, "Mock put_tensor_nx12: invalid shape");
        return 0;
    }
    const size_t pa_b = static_cast<size_t>(hdr.rows) * hdr.cols;
    const size_t pb_b = static_cast<size_t>(hdr.rows) * (hdr.cols / 2u);
    if (static_cast<size_t>(hdr.plane_a_off) > bytes || pa_b > bytes - static_cast<size_t>(hdr.plane_a_off) ||
        static_cast<size_t>(hdr.plane_b_off) > bytes || pb_b > bytes - static_cast<size_t>(hdr.plane_b_off)) {
        set_err(err_buf, err_cap, "Mock put_tensor_nx12: truncated plane payload");
        return 0;
    }
    if (hdr.n_esc > 0u) {
        const size_t ero_b = (static_cast<size_t>(hdr.rows) + 1u) * 4u;
        if (static_cast<size_t>(hdr.esc_row_off_off) > bytes || ero_b > bytes - static_cast<size_t>(hdr.esc_row_off_off) ||
            static_cast<size_t>(hdr.esc_delta_off) > bytes || static_cast<size_t>(hdr.n_esc) > bytes - static_cast<size_t>(hdr.esc_delta_off)) {
            set_err(err_buf, err_cap, "Mock put_tensor_nx12: truncated escape payload");
            return 0;
        }
    }
    std::vector<uint16_t> decoded(static_cast<size_t>(hdr.rows) * hdr.cols, 0u);
    const uint8_t* src_pa = blob + hdr.plane_a_off;
    const uint8_t* src_pb = blob + hdr.plane_b_off;
    const uint8_t* ero_bytes = (hdr.n_esc > 0u) ? (blob + hdr.esc_row_off_off) : nullptr;
    const uint8_t* ed = (hdr.n_esc > 0u) ? (blob + hdr.esc_delta_off) : nullptr;
    const uint32_t n_blk = hdr.cols / 32u;
    for (uint32_t r = 0u; r < hdr.rows; ++r) {
        uint32_t es = 0u, ee = 0u;
        if (ero_bytes) {
            std::memcpy(&es, ero_bytes + static_cast<size_t>(r) * 4u, 4u);
            std::memcpy(&ee, ero_bytes + static_cast<size_t>(r + 1u) * 4u, 4u);
            if (ee > hdr.n_esc || es > ee) {
                set_err(err_buf, err_cap, "Mock put_tensor_nx12: invalid escape CSR offsets");
                return 0;
            }
        }
        uint32_t cur = es;
        const uint8_t* pa_row = src_pa + static_cast<size_t>(r) * hdr.cols;
        const uint8_t* pb_row = src_pb + static_cast<size_t>(r) * (hdr.cols / 2u);
        uint16_t* dst = decoded.data() + static_cast<size_t>(r) * hdr.cols;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const uint32_t cbase = b * 32u;
            const uint8_t* pab = pa_row + cbase;
            const uint8_t* pbb = pb_row + b * 16u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t a0 = pab[j];
                const uint8_t e4 = (a0 >> 3u) & 0x0Fu;
                const uint8_t exp8 = (e4 == 15u && cur < ee) ? ed[cur++] : hdr.exp_lut16[e4];
                const uint8_t mlo0 = pbb[j] & 0x0Fu;
                dst[cbase + j] = static_cast<uint16_t>(((a0 & 0x80u) << 8u) | (static_cast<uint16_t>(exp8) << 7u) | ((a0 & 0x07u) << 4u) | mlo0);
            }
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t a1 = pab[j + 16u];
                const uint8_t e4 = (a1 >> 3u) & 0x0Fu;
                const uint8_t exp8 = (e4 == 15u && cur < ee) ? ed[cur++] : hdr.exp_lut16[e4];
                const uint8_t mlo1 = (pbb[j] >> 4u) & 0x0Fu;
                dst[cbase + j + 16u] = static_cast<uint16_t>(((a1 & 0x80u) << 8u) | (static_cast<uint16_t>(exp8) << 7u) | ((a1 & 0x07u) << 4u) | mlo1);
            }
        }
    }
    return mk_put_bf16(raw, tid, decoded.data(), hdr.rows, hdr.cols, err_buf, err_cap);
}

static int32_t mk_has_tensor(void* raw, uint64_t tid) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    return c->tensors.count(tid) ? 1 : 0;
}

static void mk_rm_tensor(void* raw, uint64_t tid) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->tensors.find(tid);
    if (it == c->tensors.end()) return;
    const uint64_t b = static_cast<uint64_t>(it->second.rows) * it->second.cols * 2ull;
    if (c->vram_used >= b) c->vram_used -= b; else c->vram_used = 0ull;
    c->tensors.erase(it);
}

static int32_t mk_set_bias(void* raw, uint64_t tid, const float* bias, uint32_t rows, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !bias || rows == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->tensors.find(tid);
    if (it == c->tensors.end() || it->second.rows < rows) {
        set_err(err_buf, err_cap, "Mock set_tensor_bias: missing tensor or invalid rows");
        return 0;
    }
    it->second.bias.assign(bias, bias + rows);
    return 1;
}

static void run_gemm_f32(const MockBf16Tensor& t, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K,
                         const float* bias_override, bool add_to_y) noexcept {
    const float* b = bias_override ? bias_override : (t.bias.size() >= N ? t.bias.data() : nullptr);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * K;
        float* yr = y + static_cast<size_t>(m) * N;
        for (uint32_t r = 0u; r < N; ++r) {
            const float* wr = t.w_f32.data() + static_cast<size_t>(r) * K;
            double acc = b ? static_cast<double>(b[r]) : 0.0;
            for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(xr[k]) * static_cast<double>(wr[k]);
            yr[r] = add_to_y ? (yr[r] + static_cast<float>(acc)) : static_cast<float>(acc);
        }
    }
}

static int32_t mk_lin_host(void* raw, uint64_t tid, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K,
                           const float* bias, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !x || !y || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->tensors.find(tid);
    if (!c->ready || it == c->tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(err_buf, err_cap, "Mock linear_host: tensor missing or shape mismatch");
        return 0;
    }
    run_gemm_f32(it->second, x, y, M, N, K, bias, false);
    c->gemm_calls++;
    return 1;
}

static int32_t mk_lin_begin(void* raw, uint64_t tid, const float* x, uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !x || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->tensors.find(tid);
    if (!c->ready || it == c->tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(err_buf, err_cap, "Mock linear_host_begin: tensor missing or shape mismatch");
        return 0;
    }
    c->pending_y.assign(static_cast<size_t>(M) * N, 0.0f);
    run_gemm_f32(it->second, x, c->pending_y.data(), M, N, K, nullptr, false);
    c->pending_M = M;
    c->pending_N = N;
    c->has_pending = true;
    c->gemm_calls++;
    return 1;
}

static int32_t mk_lin_end(void* raw, float* y, uint32_t M, uint32_t N, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !y) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->has_pending || c->pending_M != M || c->pending_N != N) {
        set_err(err_buf, err_cap, "Mock linear_host_end: no matching pending op");
        return 0;
    }
    std::memcpy(y, c->pending_y.data(), static_cast<size_t>(M) * N * sizeof(float));
    c->has_pending = false;
    return 1;
}

static int32_t mk_lin_end_s(void* raw, float* y, uint32_t M, uint32_t N, uint32_t stride, uint32_t col_off, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !y) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->has_pending || c->pending_M != M || c->pending_N != N) {
        set_err(err_buf, err_cap, "Mock linear_host_end_strided: no matching pending op");
        return 0;
    }
    const uint32_t st = (stride == 0u) ? N : stride;
    for (uint32_t m = 0u; m < M; ++m) {
        std::memcpy(y + static_cast<size_t>(m) * st + col_off,
                    c->pending_y.data() + static_cast<size_t>(m) * N,
                    static_cast<size_t>(N) * sizeof(float));
    }
    c->has_pending = false;
    return 1;
}

static int32_t mk_lin_bf16io(void* raw, uint64_t tid, const uint16_t* xb, uint16_t* yb, uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !xb || !yb || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->tensors.find(tid);
    if (!c->ready || it == c->tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(err_buf, err_cap, "Mock linear_host_bf16io: tensor missing or shape mismatch");
        return 0;
    }
    std::vector<float> xf(static_cast<size_t>(M) * K), yf(static_cast<size_t>(M) * N);
    for (size_t i = 0u; i < xf.size(); ++i) xf[i] = bf16_to_f32(xb[i]);
    run_gemm_f32(it->second, xf.data(), yf.data(), M, N, K, nullptr, false);
    for (size_t i = 0u; i < yf.size(); ++i) yb[i] = f32_to_bf16_rne(yf[i]);
    c->gemm_calls++;
    return 1;
}

static uint64_t mk_create_f32(void* raw, size_t n, const float* init_data, char*, uint32_t) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !c->ready || n == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(c->mu);
    const uint64_t id = c->next_buf_id++;
    std::vector<float> v(n, 0.0f);
    if (init_data) std::memcpy(v.data(), init_data, n * sizeof(float));
    c->f32_bufs[id] = std::move(v);
    c->vram_used += n * sizeof(float);
    return id;
}
static int32_t mk_write_f32(void* raw, uint64_t id, size_t off, const float* src, size_t cnt) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (it == c->f32_bufs.end() || off + cnt > it->second.size()) return 0;
    std::memcpy(it->second.data() + off, src, cnt * sizeof(float));
    return 1;
}
static int32_t mk_read_f32(void* raw, uint64_t id, size_t off, float* dst, size_t cnt) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (it == c->f32_bufs.end() || off + cnt > it->second.size()) return 0;
    std::memcpy(dst, it->second.data() + off, cnt * sizeof(float));
    return 1;
}
static void mk_destroy_f32(void* raw, uint64_t id) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->f32_bufs.find(id);
    if (it == c->f32_bufs.end()) return;
    const uint64_t b = it->second.size() * sizeof(float);
    if (c->vram_used >= b) c->vram_used -= b; else c->vram_used = 0ull;
    c->f32_bufs.erase(it);
}

static uint64_t mk_create_bf16(void* raw, size_t n, const uint16_t* init_data, char*, uint32_t) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !c->ready || n == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(c->mu);
    const uint64_t id = c->next_buf_id++;
    std::vector<uint16_t> v(n, 0u);
    if (init_data) std::memcpy(v.data(), init_data, n * sizeof(uint16_t));
    c->bf16_bufs[id] = std::move(v);
    c->vram_used += n * sizeof(uint16_t);
    return id;
}
static int32_t mk_write_bf16(void* raw, uint64_t id, size_t off, const uint16_t* src, size_t cnt) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (it == c->bf16_bufs.end() || off + cnt > it->second.size()) return 0;
    std::memcpy(it->second.data() + off, src, cnt * sizeof(uint16_t));
    return 1;
}
static int32_t mk_read_bf16(void* raw, uint64_t id, size_t off, uint16_t* dst, size_t cnt) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !dst) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (it == c->bf16_bufs.end() || off + cnt > it->second.size()) return 0;
    std::memcpy(dst, it->second.data() + off, cnt * sizeof(uint16_t));
    return 1;
}
static void mk_destroy_bf16(void* raw, uint64_t id) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->bf16_bufs.find(id);
    if (it == c->bf16_bufs.end()) return;
    const uint64_t b = it->second.size() * sizeof(uint16_t);
    if (c->vram_used >= b) c->vram_used -= b; else c->vram_used = 0ull;
    c->bf16_bufs.erase(it);
}

static inline bool mk_is_nxq(int32_t qtype) noexcept {
    return qtype == 40 || qtype == 41 || qtype == 43;
}

static inline uint64_t mk_quant_row_bytes(int32_t qtype, uint32_t cols) noexcept {
    if (qtype == 2) return static_cast<uint64_t>(cols / 32u) * 18ull;
    if (qtype == 8) return static_cast<uint64_t>(cols / 32u) * 34ull;
    if (qtype == 16) return static_cast<uint64_t>(cols / 256u) * 66ull;
    if (qtype == 21) return static_cast<uint64_t>(cols / 256u) * 110ull;
    if (qtype == 40) return static_cast<uint64_t>(cols / 32u) * 18ull;
    if (qtype == 41 || qtype == 43) return static_cast<uint64_t>(cols / 32u) * 10ull;
    return 0ull;
}

static inline bool mk_quant_valid(int32_t qtype, uint32_t cols) noexcept {
    if (cols == 0u) return false;
    if (qtype == 2 || qtype == 8 || qtype == 40 || qtype == 41 || qtype == 43) return (cols % 32u) == 0u;
    if (qtype == 16 || qtype == 21) return (cols % 256u) == 0u;
    return false;
}

static double mk_dot_quant_row(int32_t qtype, const uint8_t* rp, const float* xr, uint32_t K) noexcept {
    double acc = 0.0;
    if (qtype == 2) {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
            const float d = f16_to_f32(dh);
            const uint32_t col0 = b * 32u;
            double blk = 0.0;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t q = bp[2u + j];
                blk += static_cast<double>(static_cast<int>(q & 0x0Fu) - 8) * xr[col0 + j];
                blk += static_cast<double>(static_cast<int>(q >> 4u) - 8) * xr[col0 + j + 16u];
            }
            acc += static_cast<double>(d) * blk;
        }
    } else if (qtype == 8) {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 34u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
            const float d = f16_to_f32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
            const uint32_t col0 = b * 32u;
            double blk = 0.0;
            for (uint32_t j = 0u; j < 32u; ++j) blk += static_cast<double>(qs[j]) * xr[col0 + j];
            acc += static_cast<double>(d) * blk;
        }
    } else if (qtype == 16) {
        const uint32_t nsb = K / 256u;
        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * 66u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
            const float d = f16_to_f32(dh);
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                uint32_t aux[2]{};
                std::memcpy(aux, bp + 2u + ib * 8u, 8u);
                const float db = d * (0.5f + static_cast<float>(aux[1] >> 28u)) * 0.25f;
                const uint32_t col0 = sb * 256u + ib * 32u;
                double blk = 0.0;
                for (uint32_t l = 0u; l < 4u; ++l) {
                    const uint64_t g64 = nexus::iq::kIq2XxsGrid[(aux[0] >> (l * 8u)) & 0xFFu];
                    const uint8_t sgn = nexus::iq::kSignsIq2Xs[(aux[1] >> (l * 7u)) & 127u];
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const double w = static_cast<double>((g64 >> (j * 8u)) & 0xFFu) *
                                         ((sgn & nexus::iq::kMaskIq2Xs[j]) ? -1.0 : 1.0);
                        blk += w * xr[col0 + l * 8u + j];
                    }
                }
                acc += static_cast<double>(db) * blk;
            }
        }
    } else if (qtype == 21) {
        const uint32_t nsb = K / 256u;
        for (uint32_t sb = 0u; sb < nsb; ++sb) {
            const uint8_t* bp = rp + static_cast<size_t>(sb) * 110u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
            const float d = f16_to_f32(dh);
            const uint8_t* qs = bp + 2u;
            const uint8_t* qh = bp + 66u;
            const uint8_t* sg = bp + 74u;
            const uint8_t* sc = bp + 106u;
            for (uint32_t ib = 0u; ib < 8u; ++ib) {
                const uint32_t sc4 = (ib & 1u) ? (sc[ib >> 1u] >> 4u) : (sc[ib >> 1u] & 0x0Fu);
                const float db = d * static_cast<float>(1u + 2u * sc4);
                const uint32_t col0 = sb * 256u + ib * 32u;
                double blk = 0.0;
                for (uint32_t l = 0u; l < 4u; ++l) {
                    const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 8u + 2u * l + 0u]) | ((static_cast<uint32_t>(qh[ib]) << (8u - 2u * l)) & 256u);
                    const uint32_t idx2 = static_cast<uint32_t>(qs[ib * 8u + 2u * l + 1u]) | ((static_cast<uint32_t>(qh[ib]) << (7u - 2u * l)) & 256u);
                    const uint32_t g1 = nexus::iq::kIq3SGrid[idx1];
                    const uint32_t g2 = nexus::iq::kIq3SGrid[idx2];
                    const uint8_t sgn = sg[ib * 4u + l];
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const double w1 = static_cast<double>((g1 >> (j * 8u)) & 0xFFu) * ((sgn & nexus::iq::kMaskIq2Xs[j]) ? -1.0 : 1.0);
                        const double w2 = static_cast<double>((g2 >> (j * 8u)) & 0xFFu) * ((sgn & nexus::iq::kMaskIq2Xs[j + 4u]) ? -1.0 : 1.0);
                        blk += w1 * xr[col0 + l * 8u + j] + w2 * xr[col0 + l * 8u + j + 4u];
                    }
                }
                acc += static_cast<double>(db) * blk;
            }
        }
    } else if (qtype == 40) {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 18u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
            const float d = f16_to_f32(dh) * nexus::nxq::kNxq4InvScale;
            const uint32_t col0 = b * 32u;
            double blk = 0.0;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t q = bp[2u + j];
                blk += static_cast<double>(nexus::nxq::kNxq4LutI8[q & 0x0Fu]) * xr[col0 + j];
                blk += static_cast<double>(nexus::nxq::kNxq4LutI8[q >> 4u]) * xr[col0 + j + 16u];
            }
            acc += static_cast<double>(d) * blk;
        }
    } else if (qtype == 41) {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 10u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
            const float d = f16_to_f32(dh) * nexus::nxq::kNxq2InvScale;
            const uint32_t col0 = b * 32u;
            double blk = 0.0;
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint8_t q = bp[2u + j];
                blk += static_cast<double>(nexus::nxq::kNxq2LutI8[(q >> 0u) & 3u]) * xr[col0 + j];
                blk += static_cast<double>(nexus::nxq::kNxq2LutI8[(q >> 2u) & 3u]) * xr[col0 + j + 8u];
                blk += static_cast<double>(nexus::nxq::kNxq2LutI8[(q >> 4u) & 3u]) * xr[col0 + j + 16u];
                blk += static_cast<double>(nexus::nxq::kNxq2LutI8[(q >> 6u) & 3u]) * xr[col0 + j + 24u];
            }
            acc += static_cast<double>(d) * blk;
        }
    } else if (qtype == 43) {
        const uint32_t nb = K / 32u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 10u;
            const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
            const float d = f16_to_f32(dh) * nexus::nxq::kNxq2E8InvScale;
            const uint32_t col0 = b * 32u;
            double blk = 0.0;
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint8_t idx1 = bp[2u + sub * 2u];
                const uint8_t idx2 = bp[3u + sub * 2u];
                const int8_t* c1 = nexus::nxq::kNxq2E8Lut512.e8[idx1];
                const int8_t* c2 = nexus::nxq::kNxq2E8Lut512.e8[256u + idx2];
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const int8_t w = static_cast<int8_t>(c1[j] + c2[j]);
                    blk += static_cast<double>(w) * xr[col0 + sub * 8u + j];
                }
            }
            acc += static_cast<double>(d) * blk;
        }
    }
    return acc;
}

static void run_quant_f32(const MockQuantTensor& t, const float* x, float* y,
                          uint32_t M, uint32_t N, uint32_t K, const float* bias, bool add_to_y,
                          const float* x_pre_rot = nullptr) noexcept {
    std::vector<float> x_rot_buf;
    const float* xp = x;
    if (mk_is_nxq(t.qtype)) {
        if (x_pre_rot) {
            xp = x_pre_rot;
        } else {
            x_rot_buf.resize(static_cast<size_t>(M) * K);
            nexus::nxq::fwht32_rows_f32(x, x_rot_buf.data(), M, K);
            xp = x_rot_buf.data();
        }
    }
    const size_t row_b = static_cast<size_t>(mk_quant_row_bytes(t.qtype, K));
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = xp + static_cast<size_t>(m) * K;
        float* yr = y + static_cast<size_t>(m) * N;
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* rp = t.raw.data() + static_cast<size_t>(r) * row_b;
            const double acc = (bias ? static_cast<double>(bias[r]) : 0.0) + mk_dot_quant_row(t.qtype, rp, xr, K);
            yr[r] = add_to_y ? (yr[r] + static_cast<float>(acc)) : static_cast<float>(acc);
        }
    }
}

static int32_t mk_put_quant(void* raw, uint64_t tid, int32_t qtype, const uint8_t* data, uint64_t bytes,
                            uint32_t rows, uint32_t cols, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !data || rows == 0u || !mk_quant_valid(qtype, cols)) {
        set_err(err_buf, err_cap, "Mock put_tensor_quant: invalid args");
        return 0;
    }
    const uint64_t need = static_cast<uint64_t>(rows) * mk_quant_row_bytes(qtype, cols);
    if (bytes < need) { set_err(err_buf, err_cap, "Mock put_tensor_quant: buffer too small"); return 0; }
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) return 0;
    uint64_t old = 0ull;
    auto it = c->quant_tensors.find(tid);
    if (it != c->quant_tensors.end()) old = it->second.raw.size();
    const uint64_t net = (c->vram_used >= old) ? (c->vram_used - old) : 0ull;
    if (net + need > c->vram_budget) { set_err(err_buf, err_cap, "Mock VRAM budget exceeded"); return 0; }
    MockQuantTensor qt{};
    qt.qtype = qtype;
    qt.rows = rows;
    qt.cols = cols;
    qt.raw.assign(data, data + need);
    c->quant_tensors[tid] = std::move(qt);
    c->vram_used = net + need;
    return 1;
}

static int32_t mk_lin_quant(void* raw, uint64_t tid, const float* x, float* y, uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !x || !y || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (!c->ready || it == c->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(err_buf, err_cap, "Mock linear_quant_host: missing tensor or shape mismatch");
        return 0;
    }
    run_quant_f32(it->second, x, y, M, N, K, nullptr, false);
    c->gemm_calls++;
    return 1;
}

static int32_t mk_lin_q_begin(void* raw, uint64_t tid, const float* x, uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !x || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (!c->ready || it == c->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(err_buf, err_cap, "Mock linear_quant_host_begin: missing tensor or shape mismatch");
        return 0;
    }
    c->pending_y.assign(static_cast<size_t>(M) * N, 0.0f);
    run_quant_f32(it->second, x, c->pending_y.data(), M, N, K, nullptr, false);
    c->pending_M = M;
    c->pending_N = N;
    c->has_pending = true;
    c->gemm_calls++;
    return 1;
}

static int32_t mk_lin_q_end(void* raw, float* y, uint32_t M, uint32_t N, char* e, uint32_t ec) {
    return mk_lin_end(raw, y, M, N, e, ec);
}
static int32_t mk_lin_q_end_s(void* raw, float* y, uint32_t M, uint32_t N, uint32_t st, uint32_t off, char* e, uint32_t ec) {
    return mk_lin_end_s(raw, y, M, N, st, off, e, ec);
}

static int32_t mk_lin_q_dev(void* raw, uint64_t tid, uint64_t dx, uint64_t dy, uint32_t M, uint32_t N, uint32_t K,
                            uint64_t db, int32_t add_to_y, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    auto ix = c->f32_bufs.find(dx);
    auto iy = c->f32_bufs.find(dy);
    if (!c->ready || it == c->quant_tensors.end() || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(err_buf, err_cap, "Mock linear_quant_dev: missing tensor or buffer");
        return 0;
    }
    const float* bias = nullptr;
    if (db != 0ull) {
        auto ib = c->f32_bufs.find(db);
        if (ib == c->f32_bufs.end() || ib->second.size() < N) return 0;
        bias = ib->second.data();
    }
    run_quant_f32(it->second, ix->second.data(), iy->second.data(), M, N, K, bias, add_to_y != 0);
    c->gemm_calls++;
    return 1;
}

static int32_t mk_has_quant(void* raw, uint64_t tid) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    return c->quant_tensors.count(tid) ? 1 : 0;
}

static void mk_rm_quant(void* raw, uint64_t tid) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (it == c->quant_tensors.end()) return;
    const uint64_t b = it->second.raw.size();
    if (c->vram_used >= b) c->vram_used -= b; else c->vram_used = 0ull;
    c->quant_tensors.erase(it);
}

static int32_t mk_lin_q_bf16io(void* raw, uint64_t tid, const uint16_t* xb, uint16_t* yb,
                               uint32_t M, uint32_t N, uint32_t K, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !xb || !yb || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->quant_tensors.find(tid);
    if (!c->ready || it == c->quant_tensors.end() || N > it->second.rows || it->second.cols != K) {
        set_err(err_buf, err_cap, "Mock linear_quant_host_bf16io: missing tensor or shape mismatch");
        return 0;
    }
    std::vector<float> xf(static_cast<size_t>(M) * K), yf(static_cast<size_t>(M) * N);
    for (size_t i = 0u; i < xf.size(); ++i) xf[i] = bf16_to_f32(xb[i]);
    run_quant_f32(it->second, xf.data(), yf.data(), M, N, K, nullptr, false);
    for (size_t i = 0u; i < yf.size(); ++i) yb[i] = f32_to_bf16_rne(yf[i]);
    c->gemm_calls++;
    return 1;
}

struct MockLayerDesc {
    uint64_t ln1_buf;
    uint64_t ln2_buf;
    uint64_t qkv_tid;
    uint64_t qkv_bias_buf;
    uint64_t q_tid;
    uint64_t k_tid;
    uint64_t v_tid;
    uint64_t o_tid;
    uint64_t qb_buf;
    uint64_t kb_buf;
    uint64_t vb_buf;
    uint64_t gate_up_tid;
    uint64_t gate_tid;
    uint64_t up_tid;
    uint64_t down_tid;
    uint64_t kc_buf;
    uint64_t vc_buf;
};

struct MockWorkDesc {
    uint64_t d_x;
    uint64_t d_norm;
    uint64_t d_q;
    uint64_t d_k;
    uint64_t d_v;
    uint64_t d_attn;
    uint64_t d_gate;
    uint64_t d_up;
    uint64_t d_logits;
    uint64_t final_norm_buf;
    uint64_t lm_head_tid;
    uint32_t H;
    uint32_t F;
    uint32_t V;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq;
    float eps;
    float rope_theta;
};

static bool mk_lin_any_locked(MockCtx* c, uint64_t tid, const float* x, float* y,
                              uint32_t M, uint32_t N, uint32_t K,
                              uint32_t row_off, const float* bias, bool add_to_y,
                              const float* x_pre_rot = nullptr) noexcept {
    auto it = c->tensors.find(tid);
    if (it != c->tensors.end()) {
        if (row_off + N > it->second.rows || it->second.cols != K) return false;
        const float* b = bias ? bias : (it->second.bias.size() >= row_off + N ? (it->second.bias.data() + row_off) : nullptr);
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xr = x + static_cast<size_t>(m) * K;
            float* yr = y + static_cast<size_t>(m) * N;
            for (uint32_t r = 0u; r < N; ++r) {
                const float* wr = it->second.w_f32.data() + static_cast<size_t>(row_off + r) * K;
                double acc = b ? static_cast<double>(b[r]) : 0.0;
                for (uint32_t k = 0u; k < K; ++k) acc += static_cast<double>(xr[k]) * wr[k];
                yr[r] = add_to_y ? (yr[r] + static_cast<float>(acc)) : static_cast<float>(acc);
            }
        }
        c->gemm_calls++;
        return true;
    }
    auto iq = c->quant_tensors.find(tid);
    if (iq != c->quant_tensors.end()) {
        const auto& qt = iq->second;
        if (row_off + N > qt.rows || qt.cols != K) return false;
        std::vector<float> x_rot_buf;
        const float* xp = x;
        if (mk_is_nxq(qt.qtype)) {
            if (x_pre_rot) {
                xp = x_pre_rot;
            } else {
                x_rot_buf.resize(static_cast<size_t>(M) * K);
                nexus::nxq::fwht32_rows_f32(x, x_rot_buf.data(), M, K);
                xp = x_rot_buf.data();
            }
        }
        const size_t row_b = static_cast<size_t>(mk_quant_row_bytes(qt.qtype, K));
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xr = xp + static_cast<size_t>(m) * K;
            float* yr = y + static_cast<size_t>(m) * N;
            for (uint32_t r = 0u; r < N; ++r) {
                const uint8_t* rp = qt.raw.data() + static_cast<size_t>(row_off + r) * row_b;
                const double acc = (bias ? static_cast<double>(bias[r]) : 0.0) + mk_dot_quant_row(qt.qtype, rp, xr, K);
                yr[r] = add_to_y ? (yr[r] + static_cast<float>(acc)) : static_cast<float>(acc);
            }
        }
        c->gemm_calls++;
        return true;
    }
    return false;
}

static void mk_rmsnorm_rows(const float* x, const float* w, float* out, uint32_t M, uint32_t H, float eps) noexcept {
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * H;
        float* yr = out + static_cast<size_t>(m) * H;
        double ss = 0.0;
        for (uint32_t i = 0u; i < H; ++i) ss += static_cast<double>(xr[i]) * xr[i];
        const float ir = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + eps);
        for (uint32_t i = 0u; i < H; ++i) yr[i] = xr[i] * ir * (w ? w[i] : 1.0f);
    }
}

static inline float mk_silu(float g) noexcept {
    const float ng = std::max(-88.0f, std::min(88.0f, -g));
    return g / (1.0f + std::exp(ng));
}

static int32_t mk_ffn_chain_impl(void* raw, const uint64_t* gate_tids, const uint64_t* up_tids, const uint64_t* down_tids,
                                 const uint64_t* d_norm_w_bufs, const float* const* norm_w_hosts,
                                 uint32_t num_layers, uint32_t M, uint32_t H, uint32_t F, float eps,
                                 const float* x_in, float* x_out, bool io_bf16, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !gate_tids || !down_tids || !x_in || !x_out || num_layers == 0u || M == 0u || H == 0u || F == 0u) {
        set_err(err_buf, err_cap, "Mock ffn_chain: invalid args");
        return -1;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(err_buf, err_cap, "Mock backend not initialized"); return -1; }
    std::vector<float> x(x_in, x_in + static_cast<size_t>(M) * H);
    if (io_bf16) for (float& v : x) v = bf16_to_f32(f32_to_bf16_rne(v));
    std::vector<float> xn(x.size()), g(static_cast<size_t>(M) * F), u(static_cast<size_t>(M) * F);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        const float* nw = nullptr;
        if (d_norm_w_bufs && d_norm_w_bufs[l] != 0ull) {
            auto iw = c->f32_bufs.find(d_norm_w_bufs[l]);
            if (iw == c->f32_bufs.end() || iw->second.size() < H) { set_err(err_buf, err_cap, "Mock ffn_chain: bad norm buf"); return -2; }
            nw = iw->second.data();
        } else if (norm_w_hosts && norm_w_hosts[l]) {
            nw = norm_w_hosts[l];
        }
        mk_rmsnorm_rows(x.data(), nw, xn.data(), M, H, eps);
        if (io_bf16) for (float& v : xn) v = bf16_to_f32(f32_to_bf16_rne(v));
        const uint64_t up_tid = up_tids ? up_tids[l] : 0ull;
        auto ig = c->quant_tensors.find(gate_tids[l]);
        auto iu = (up_tid != 0ull) ? c->quant_tensors.find(up_tid) : ig;
        const bool both_nxq = (ig != c->quant_tensors.end() && iu != c->quant_tensors.end() &&
                               mk_is_nxq(ig->second.qtype) && mk_is_nxq(iu->second.qtype));
        std::vector<float> xn_rot;
        const float* x_pre = nullptr;
        if (both_nxq) {
            xn_rot.resize(xn.size());
            nexus::nxq::fwht32_rows_f32(xn.data(), xn_rot.data(), M, H);
            x_pre = xn_rot.data();
        }
        const bool ok_gu = (up_tid == 0ull)
            ? (mk_lin_any_locked(c, gate_tids[l], xn.data(), g.data(), M, F, H, 0u, nullptr, false, x_pre) &&
               mk_lin_any_locked(c, gate_tids[l], xn.data(), u.data(), M, F, H, F, nullptr, false, x_pre))
            : (mk_lin_any_locked(c, gate_tids[l], xn.data(), g.data(), M, F, H, 0u, nullptr, false, x_pre) &&
               mk_lin_any_locked(c, up_tid, xn.data(), u.data(), M, F, H, 0u, nullptr, false, x_pre));
        if (!ok_gu) { set_err(err_buf, err_cap, "Mock ffn_chain: gate/up failed"); return -2; }
        for (size_t i = 0u; i < g.size(); ++i) {
            g[i] = mk_silu(g[i]) * u[i];
            if (io_bf16) g[i] = bf16_to_f32(f32_to_bf16_rne(g[i]));
        }
        if (!mk_lin_any_locked(c, down_tids[l], g.data(), x.data(), M, H, F, 0u, nullptr, true)) {
            set_err(err_buf, err_cap, "Mock ffn_chain: down failed");
            return -2;
        }
        if (io_bf16) for (float& v : x) v = bf16_to_f32(f32_to_bf16_rne(v));
    }
    std::memcpy(x_out, x.data(), x.size() * sizeof(float));
    return 0;
}

static int32_t mk_ffn_chain_x12_f32(void* r, const uint64_t* g, const uint64_t* u, const uint64_t* d,
                                    const uint64_t* dnw, const float* const* nw, uint32_t L, uint32_t M,
                                    uint32_t H, uint32_t F, float eps, const float* xi, float* xo,
                                    char* eb, uint32_t ec) {
    return mk_ffn_chain_impl(r, g, u, d, dnw, nw, L, M, H, F, eps, xi, xo, false, eb, ec);
}
static int32_t mk_ffn_chain_x12_bf16(void* r, const uint64_t* g, const uint64_t* u, const uint64_t* d,
                                     const uint64_t* dnw, const float* const* nw, uint32_t L, uint32_t M,
                                     uint32_t H, uint32_t F, float eps, const float* xi, float* xo,
                                     char* eb, uint32_t ec) {
    return mk_ffn_chain_impl(r, g, u, d, dnw, nw, L, M, H, F, eps, xi, xo, true, eb, ec);
}
static int32_t mk_ffn_chain_q_bf16(void* r, const uint64_t* g, const uint64_t* u, const uint64_t* d,
                                   const uint64_t* dnw, const float* const* nw, uint32_t L, uint32_t M,
                                   uint32_t H, uint32_t F, float eps, const float* xi, float* xo,
                                   char* eb, uint32_t ec) {
    return mk_ffn_chain_impl(r, g, u, d, dnw, nw, L, M, H, F, eps, xi, xo, true, eb, ec);
}

static int32_t mk_decode_layer_dev(void* raw, const void* layer_desc, const void* work_desc,
                                   uint32_t pos_start, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !layer_desc || !work_desc) {
        set_err(err_buf, err_cap, "Mock decode_layer_dev: null arg");
        return 0;
    }
    const auto* ld = static_cast<const MockLayerDesc*>(layer_desc);
    const auto* ws = static_cast<const MockWorkDesc*>(work_desc);
    if (ws->H == 0u || ws->F == 0u || ws->n_heads == 0u || ws->n_kv_heads == 0u ||
        ws->head_dim == 0u || (ws->head_dim & 1u) != 0u || (ws->n_heads % ws->n_kv_heads) != 0u ||
        ws->H != ws->n_heads * ws->head_dim || pos_start >= ws->max_seq) {
        set_err(err_buf, err_cap, "Mock decode_layer_dev: invalid layer dimensions or pos");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(err_buf, err_cap, "Mock backend not initialized"); return 0; }
    auto get_f = [&](uint64_t id, size_t need) -> std::vector<float>* {
        auto it = c->f32_bufs.find(id);
        return (it != c->f32_bufs.end() && it->second.size() >= need) ? &it->second : nullptr;
    };
    const uint32_t kv_dim = ws->n_kv_heads * ws->head_dim;
    const size_t kv_cache_n = static_cast<size_t>(ws->n_kv_heads) * ws->max_seq * ws->head_dim;
    auto* bx = get_f(ws->d_x, ws->H);
    auto* bnorm = get_f(ws->d_norm, ws->H);
    auto* bq = get_f(ws->d_q, ws->H);
    auto* bk = get_f(ws->d_k, kv_dim);
    auto* bv = get_f(ws->d_v, kv_dim);
    auto* battn = get_f(ws->d_attn, ws->H);
    auto* bg = get_f(ws->d_gate, ws->F);
    auto* bu = get_f(ws->d_up, ws->F);
    auto* ln1 = get_f(ld->ln1_buf, ws->H);
    auto* ln2 = get_f(ld->ln2_buf, ws->H);
    auto* kc = get_f(ld->kc_buf, kv_cache_n);
    auto* vc = get_f(ld->vc_buf, kv_cache_n);
    if (!bx || !bnorm || !bq || !bk || !bv || !battn || !bg || !bu || !ln1 || !ln2 || !kc || !vc) {
        set_err(err_buf, err_cap, "Mock decode_layer_dev: missing or undersized FP32 buffer");
        return 0;
    }

    mk_rmsnorm_rows(bx->data(), ln1->data(), bnorm->data(), 1u, ws->H, ws->eps);
    if (ld->qkv_tid != 0ull) {
        const float* qb = nullptr;
        const float* kb = nullptr;
        const float* vb = nullptr;
        if (ld->qkv_bias_buf != 0ull) {
            auto* bqkv = get_f(ld->qkv_bias_buf, ws->H + 2u * kv_dim);
            if (!bqkv) { set_err(err_buf, err_cap, "Mock decode_layer_dev: invalid qkv_bias_buf"); return 0; }
            qb = bqkv->data();
            kb = bqkv->data() + ws->H;
            vb = bqkv->data() + ws->H + kv_dim;
        }
        if (!mk_lin_any_locked(c, ld->qkv_tid, bnorm->data(), bq->data(), 1u, ws->H, ws->H, 0u, qb, false) ||
            !mk_lin_any_locked(c, ld->qkv_tid, bnorm->data(), bk->data(), 1u, kv_dim, ws->H, ws->H, kb, false) ||
            !mk_lin_any_locked(c, ld->qkv_tid, bnorm->data(), bv->data(), 1u, kv_dim, ws->H, ws->H + kv_dim, vb, false)) {
            set_err(err_buf, err_cap, "Mock decode_layer_dev: fused qkv projection failed");
            return 0;
        }
    } else {
        const float* qb = ld->qb_buf ? (get_f(ld->qb_buf, ws->H) ? get_f(ld->qb_buf, ws->H)->data() : nullptr) : nullptr;
        const float* kb = ld->kb_buf ? (get_f(ld->kb_buf, kv_dim) ? get_f(ld->kb_buf, kv_dim)->data() : nullptr) : nullptr;
        const float* vb = ld->vb_buf ? (get_f(ld->vb_buf, kv_dim) ? get_f(ld->vb_buf, kv_dim)->data() : nullptr) : nullptr;
        if (!mk_lin_any_locked(c, ld->q_tid, bnorm->data(), bq->data(), 1u, ws->H, ws->H, 0u, qb, false) ||
            !mk_lin_any_locked(c, ld->k_tid, bnorm->data(), bk->data(), 1u, kv_dim, ws->H, 0u, kb, false) ||
            !mk_lin_any_locked(c, ld->v_tid, bnorm->data(), bv->data(), 1u, kv_dim, ws->H, 0u, vb, false)) {
            set_err(err_buf, err_cap, "Mock decode_layer_dev: separate q/k/v projection failed");
            return 0;
        }
    }

    const uint32_t hd = ws->head_dim >> 1u;
    const float theta = (ws->rope_theta > 0.0f) ? ws->rope_theta : 10000.0f;
    for (uint32_t h = 0u; h < ws->n_heads; ++h) {
        float* qr = bq->data() + static_cast<size_t>(h) * ws->head_dim;
        for (uint32_t i = 0u; i < hd; ++i) {
            const float ang = static_cast<float>(pos_start) * std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(ws->head_dim));
            const float cs = std::cos(ang), sn = std::sin(ang);
            const float a = qr[i], b = qr[i + hd];
            qr[i] = a * cs - b * sn;
            qr[i + hd] = b * cs + a * sn;
        }
    }
    for (uint32_t kv = 0u; kv < ws->n_kv_heads; ++kv) {
        const float* kr = bk->data() + static_cast<size_t>(kv) * ws->head_dim;
        const float* vr = bv->data() + static_cast<size_t>(kv) * ws->head_dim;
        float* kd = kc->data() + (static_cast<size_t>(kv) * ws->max_seq + pos_start) * ws->head_dim;
        float* vd = vc->data() + (static_cast<size_t>(kv) * ws->max_seq + pos_start) * ws->head_dim;
        for (uint32_t i = 0u; i < hd; ++i) {
            const float ang = static_cast<float>(pos_start) * std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(ws->head_dim));
            const float cs = std::cos(ang), sn = std::sin(ang);
            const float a = kr[i], b = kr[i + hd];
            kd[i] = a * cs - b * sn;
            kd[i + hd] = b * cs + a * sn;
            vd[i] = vr[i];
            vd[i + hd] = vr[i + hd];
        }
    }

    const uint32_t n_rep = ws->n_heads / ws->n_kv_heads;
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(ws->head_dim));
    std::vector<float> scores(static_cast<size_t>(pos_start) + 1u, 0.0f);
    for (uint32_t h = 0u; h < ws->n_heads; ++h) {
        const uint32_t kv = h / n_rep;
        const float* qr = bq->data() + static_cast<size_t>(h) * ws->head_dim;
        float m_max = -1e30f;
        for (uint32_t t = 0u; t <= pos_start; ++t) {
            const float* kt = kc->data() + (static_cast<size_t>(kv) * ws->max_seq + t) * ws->head_dim;
            double dot = 0.0;
            for (uint32_t d = 0u; d < ws->head_dim; ++d) dot += static_cast<double>(qr[d]) * kt[d];
            scores[t] = static_cast<float>(dot) * inv_sd;
            if (scores[t] > m_max) m_max = scores[t];
        }
        double l_sum = 0.0;
        for (uint32_t t = 0u; t <= pos_start; ++t) {
            scores[t] = std::exp(scores[t] - m_max);
            l_sum += scores[t];
        }
        const float inv_l = (l_sum > 0.0) ? static_cast<float>(1.0 / l_sum) : 0.0f;
        float* ar = battn->data() + static_cast<size_t>(h) * ws->head_dim;
        for (uint32_t d = 0u; d < ws->head_dim; ++d) {
            double acc = 0.0;
            for (uint32_t t = 0u; t <= pos_start; ++t) {
                const float* vt = vc->data() + (static_cast<size_t>(kv) * ws->max_seq + t) * ws->head_dim;
                acc += static_cast<double>(scores[t]) * vt[d];
            }
            ar[d] = static_cast<float>(acc) * inv_l;
        }
    }

    if (!mk_lin_any_locked(c, ld->o_tid, battn->data(), bx->data(), 1u, ws->H, ws->H, 0u, nullptr, true)) {
        set_err(err_buf, err_cap, "Mock decode_layer_dev: o_proj failed");
        return 0;
    }

    mk_rmsnorm_rows(bx->data(), ln2->data(), bnorm->data(), 1u, ws->H, ws->eps);
    const bool ok_ffn = (ld->gate_up_tid != 0ull)
        ? (mk_lin_any_locked(c, ld->gate_up_tid, bnorm->data(), bg->data(), 1u, ws->F, ws->H, 0u, nullptr, false) &&
           mk_lin_any_locked(c, ld->gate_up_tid, bnorm->data(), bu->data(), 1u, ws->F, ws->H, ws->F, nullptr, false))
        : (mk_lin_any_locked(c, ld->gate_tid, bnorm->data(), bg->data(), 1u, ws->F, ws->H, 0u, nullptr, false) &&
           mk_lin_any_locked(c, ld->up_tid, bnorm->data(), bu->data(), 1u, ws->F, ws->H, 0u, nullptr, false));
    if (!ok_ffn) {
        set_err(err_buf, err_cap, "Mock decode_layer_dev: gate/up projection failed");
        return 0;
    }
    for (uint32_t i = 0u; i < ws->F; ++i) (*bg)[i] = mk_silu((*bg)[i]) * (*bu)[i];
    if (!mk_lin_any_locked(c, ld->down_tid, bg->data(), bx->data(), 1u, ws->H, ws->F, 0u, nullptr, true)) {
        set_err(err_buf, err_cap, "Mock decode_layer_dev: down projection failed");
        return 0;
    }
    return 1;
}

static int32_t mk_can_peer(void* raw, uint32_t peer_idx) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !c->ready || peer_idx >= kMockDeviceCount) return 0;
    return (peer_idx != c->device_index) ? 1 : 0;
}

static int32_t mk_p2p_copy(void* raw_dst, uint64_t dst_buf, void* raw_src, uint64_t src_buf,
                           size_t bytes, char* err_buf, uint32_t err_cap) {
    auto* d = static_cast<MockCtx*>(raw_dst);
    auto* s = static_cast<MockCtx*>(raw_src);
    if (!d || !s || !d->ready || !s->ready || bytes == 0u) {
        set_err(err_buf, err_cap, "Mock p2p_copy_buf: invalid args");
        return 0;
    }
    auto find_p = [](MockCtx* ctx, uint64_t id, size_t need) -> uint8_t* {
        auto i1 = ctx->f32_bufs.find(id);
        if (i1 != ctx->f32_bufs.end() && i1->second.size() * sizeof(float) >= need) {
            return reinterpret_cast<uint8_t*>(i1->second.data());
        }
        auto i2 = ctx->bf16_bufs.find(id);
        if (i2 != ctx->bf16_bufs.end() && i2->second.size() * sizeof(uint16_t) >= need) {
            return reinterpret_cast<uint8_t*>(i2->second.data());
        }
        return nullptr;
    };
    auto copy_locked = [&]() -> int32_t {
        uint8_t* dp = find_p(d, dst_buf, bytes);
        const uint8_t* sp = find_p(s, src_buf, bytes);
        if (!dp || !sp) {
            set_err(err_buf, err_cap, "Mock p2p_copy_buf: buffer not found or too small");
            return 0;
        }
        std::memmove(dp, sp, bytes);
        return 1;
    };
    if (d == s) {
        std::lock_guard<std::mutex> lk(d->mu);
        return copy_locked();
    }
    std::scoped_lock lk(d->mu, s->mu);
    return copy_locked();
}

/* ===== ABI v3 extensions ===== */

static int32_t mk_enumerate_devices(void*, NexusGpuDeviceInfoC* out_devs, uint32_t max_devs, uint32_t* out_count) {
    if (out_count) *out_count = kMockDeviceCount;
    if (!out_devs || max_devs == 0u) return 1;
    const uint32_t n = std::min<uint32_t>(max_devs, kMockDeviceCount);
    for (uint32_t i = 0u; i < n; ++i) {
        std::memset(&out_devs[i], 0, sizeof(out_devs[i]));
        out_devs[i].index = i;
        out_devs[i].compute_units = 4u;
        std::snprintf(out_devs[i].platform_name, sizeof(out_devs[i].platform_name), "NEXUS Mock");
        std::snprintf(out_devs[i].device_name, sizeof(out_devs[i].device_name), "NEXUS Mock GPU #%u", i);
        std::snprintf(out_devs[i].vendor, sizeof(out_devs[i].vendor), "NEXUS");
        out_devs[i].max_clock_mhz = 1000u;
        out_devs[i].pci_bus_id = i;
        out_devs[i].vram_total_bytes = kMockTotalVram;
        out_devs[i].max_alloc_bytes = kMockTotalVram;
        out_devs[i].capabilities = mk_capabilities(nullptr);
    }
    return 1;
}

static uint64_t mk_create_u32(void* raw, size_t count, const uint32_t* init_data, char*, uint32_t) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !c->ready || count == 0u) return 0ull;
    std::lock_guard<std::mutex> lk(c->mu);
    const uint64_t id = c->next_buf_id++;
    std::vector<uint32_t> v(count, 0u);
    if (init_data) std::memcpy(v.data(), init_data, count * sizeof(uint32_t));
    c->u32_bufs[id] = std::move(v);
    c->vram_used += count * sizeof(uint32_t);
    return id;
}
static int32_t mk_write_u32(void* raw, uint64_t id, size_t off, const uint32_t* src, size_t cnt) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !src) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->u32_bufs.find(id);
    if (it == c->u32_bufs.end() || off + cnt > it->second.size()) return 0;
    std::memcpy(it->second.data() + off, src, cnt * sizeof(uint32_t));
    return 1;
}
static void mk_destroy_u32(void* raw, uint64_t id) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->mu);
    auto it = c->u32_bufs.find(id);
    if (it == c->u32_bufs.end()) return;
    const uint64_t b = it->second.size() * sizeof(uint32_t);
    if (c->vram_used >= b) c->vram_used -= b; else c->vram_used = 0ull;
    c->u32_bufs.erase(it);
}

static int32_t mk_linear_dev(void* raw, uint64_t tid, uint64_t dx, uint64_t dy,
                             uint32_t M, uint32_t N, uint32_t K, uint64_t db, int32_t add_to_y,
                             char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || M == 0u || N == 0u || K == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto ix = c->f32_bufs.find(dx);
    auto iy = c->f32_bufs.find(dy);
    if (!c->ready || ix == c->f32_bufs.end() || iy == c->f32_bufs.end()) {
        set_err(err_buf, err_cap, "Mock linear_dev: missing buffer");
        return 0;
    }
    const float* bias = nullptr;
    if (db != 0ull) {
        auto ib = c->f32_bufs.find(db);
        if (ib == c->f32_bufs.end() || ib->second.size() < N) return 0;
        bias = ib->second.data();
    }
    if (!mk_lin_any_locked(c, tid, ix->second.data(), iy->second.data(), M, N, K, 0u, bias, add_to_y != 0)) {
        set_err(err_buf, err_cap, "Mock linear_dev: missing tensor or shape mismatch");
        return 0;
    }
    return 1;
}

static int32_t mk_rmsnorm_dev(void* raw, uint64_t dx, uint64_t dw, uint64_t dout, uint32_t M, uint32_t H, float eps) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || M == 0u || H == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto ix = c->f32_bufs.find(dx);
    auto io = c->f32_bufs.find(dout);
    if (!c->ready || ix == c->f32_bufs.end() || io == c->f32_bufs.end()) return 0;
    const float* w = nullptr;
    if (dw != 0ull) {
        auto iw = c->f32_bufs.find(dw);
        if (iw == c->f32_bufs.end() || iw->second.size() < H) return 0;
        w = iw->second.data();
    }
    mk_rmsnorm_rows(ix->second.data(), w, io->second.data(), M, H, eps);
    return 1;
}

static int32_t mk_rope_kv_dev(void* raw, uint64_t dq, uint64_t dk, uint64_t dv, uint64_t dkc, uint64_t dvc,
                              uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv, uint32_t hd,
                              uint32_t max_seq, float theta) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || M == 0u || hd == 0u || (hd & 1u) != 0u || pos_start + M > max_seq) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto bq = c->f32_bufs.find(dq);
    auto bk = c->f32_bufs.find(dk);
    auto bv = c->f32_bufs.find(dv);
    auto bkc = c->f32_bufs.find(dkc);
    auto bvc = c->f32_bufs.find(dvc);
    if (!c->ready || bq == c->f32_bufs.end() || bk == c->f32_bufs.end() || bv == c->f32_bufs.end() ||
        bkc == c->f32_bufs.end() || bvc == c->f32_bufs.end()) return 0;
    const uint32_t half = hd >> 1u;
    const float th = (theta > 0.0f) ? theta : 10000.0f;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t pos = pos_start + m;
        for (uint32_t h = 0u; h < nh; ++h) {
            float* qr = bq->second.data() + (static_cast<size_t>(m) * nh + h) * hd;
            for (uint32_t i = 0u; i < half; ++i) {
                const float ang = static_cast<float>(pos) * std::pow(th, -2.0f * static_cast<float>(i) / static_cast<float>(hd));
                const float cs = std::cos(ang), sn = std::sin(ang);
                const float a = qr[i], b = qr[i + half];
                qr[i] = a * cs - b * sn; qr[i + half] = b * cs + a * sn;
            }
        }
        for (uint32_t kv = 0u; kv < nkv; ++kv) {
            const float* kr = bk->second.data() + (static_cast<size_t>(m) * nkv + kv) * hd;
            const float* vr = bv->second.data() + (static_cast<size_t>(m) * nkv + kv) * hd;
            float* kd = bkc->second.data() + (static_cast<size_t>(kv) * max_seq + pos) * hd;
            float* vd = bvc->second.data() + (static_cast<size_t>(kv) * max_seq + pos) * hd;
            for (uint32_t i = 0u; i < half; ++i) {
                const float ang = static_cast<float>(pos) * std::pow(th, -2.0f * static_cast<float>(i) / static_cast<float>(hd));
                const float cs = std::cos(ang), sn = std::sin(ang);
                const float a = kr[i], b = kr[i + half];
                kd[i] = a * cs - b * sn; kd[i + half] = b * cs + a * sn;
                vd[i] = vr[i]; vd[i + half] = vr[i + half];
            }
        }
    }
    return 1;
}

static int32_t mk_gqa_attn_dev(void* raw, uint64_t dq, uint64_t dkc, uint64_t dvc, uint64_t dout,
                               uint32_t M, uint32_t pos_start, uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t max_seq) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || M == 0u || nh == 0u || nkv == 0u || (nh % nkv) != 0u || pos_start + M > max_seq) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto bq = c->f32_bufs.find(dq);
    auto bkc = c->f32_bufs.find(dkc);
    auto bvc = c->f32_bufs.find(dvc);
    auto bo = c->f32_bufs.find(dout);
    if (!c->ready || bq == c->f32_bufs.end() || bkc == c->f32_bufs.end() || bvc == c->f32_bufs.end() || bo == c->f32_bufs.end()) return 0;
    const uint32_t n_rep = nh / nkv;
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(hd));
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t t_end = pos_start + m;
        std::vector<float> scores(static_cast<size_t>(t_end) + 1u);
        for (uint32_t h = 0u; h < nh; ++h) {
            const uint32_t kv = h / n_rep;
            const float* qr = bq->second.data() + (static_cast<size_t>(m) * nh + h) * hd;
            float mx = -1e30f;
            for (uint32_t t = 0u; t <= t_end; ++t) {
                const float* kt = bkc->second.data() + (static_cast<size_t>(kv) * max_seq + t) * hd;
                double dot = 0.0;
                for (uint32_t d = 0u; d < hd; ++d) dot += static_cast<double>(qr[d]) * kt[d];
                scores[t] = static_cast<float>(dot) * inv_sd;
                mx = std::max(mx, scores[t]);
            }
            double ls = 0.0;
            for (uint32_t t = 0u; t <= t_end; ++t) { scores[t] = std::exp(scores[t] - mx); ls += scores[t]; }
            const float inv_l = (ls > 0.0) ? static_cast<float>(1.0 / ls) : 0.0f;
            float* ar = bo->second.data() + (static_cast<size_t>(m) * nh + h) * hd;
            for (uint32_t d = 0u; d < hd; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0u; t <= t_end; ++t) acc += static_cast<double>(scores[t]) * bvc->second[(static_cast<size_t>(kv) * max_seq + t) * hd + d];
                ar[d] = static_cast<float>(acc) * inv_l;
            }
        }
    }
    return 1;
}

static int32_t mk_silu_mul_dev(void* raw, uint64_t dg, uint64_t du, uint64_t dout, uint32_t n) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto bg = c->f32_bufs.find(dg);
    auto bu = c->f32_bufs.find(du);
    auto bo = c->f32_bufs.find(dout);
    if (!c->ready || bg == c->f32_bufs.end() || bu == c->f32_bufs.end() || bo == c->f32_bufs.end()) return 0;
    if (bg->second.size() < n || bu->second.size() < n || bo->second.size() < n) return 0;
    for (uint32_t i = 0u; i < n; ++i) bo->second[i] = mk_silu(bg->second[i]) * bu->second[i];
    return 1;
}

static int32_t mk_add_inplace_dev(void* raw, uint64_t ddst, uint64_t dsrc, uint32_t n) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto bd = c->f32_bufs.find(ddst);
    auto bs = c->f32_bufs.find(dsrc);
    if (!c->ready || bd == c->f32_bufs.end() || bs == c->f32_bufs.end()) return 0;
    if (bd->second.size() < n || bs->second.size() < n) return 0;
    for (uint32_t i = 0u; i < n; ++i) bd->second[i] += bs->second[i];
    return 1;
}

static int32_t mk_argmax_rows_dev(void* raw, uint64_t dlogits, uint32_t M, uint32_t V, int32_t* out_ids) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !out_ids || M == 0u || V == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto bl = c->f32_bufs.find(dlogits);
    if (!c->ready || bl == c->f32_bufs.end() || bl->second.size() < static_cast<size_t>(M) * V) return 0;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* row = bl->second.data() + static_cast<size_t>(m) * V;
        int32_t best_i = 0;
        float best_v = row[0];
        for (uint32_t v = 1u; v < V; ++v) {
            if (row[v] > best_v) { best_v = row[v]; best_i = static_cast<int32_t>(v); }
        }
        out_ids[m] = best_i;
    }
    return 1;
}

static int32_t mk_ffn_block_quant_f32(void* r, uint64_t dnw, const float* nw, uint64_t gt, uint64_t ut, uint64_t dt,
                                      const float* x, float* y, uint32_t M, uint32_t H, uint32_t F, float eps, char* eb, uint32_t ec) {
    return mk_ffn_chain_impl(r, &gt, &ut, &dt, dnw ? &dnw : nullptr, nw ? &nw : nullptr, 1u, M, H, F, eps, x, y, false, eb, ec);
}
static int32_t mk_ffn_block_x12_f32(void* r, uint64_t dnw, const float* nw, uint64_t gt, uint64_t ut, uint64_t dt,
                                    const float* x, float* y, uint32_t M, uint32_t H, uint32_t F, float eps, char* eb, uint32_t ec) {
    return mk_ffn_chain_impl(r, &gt, &ut, &dt, dnw ? &dnw : nullptr, nw ? &nw : nullptr, 1u, M, H, F, eps, x, y, false, eb, ec);
}
static int32_t mk_ffn_block_x12_bf16io(void* r, uint64_t dnw, const float* nw, uint64_t gt, uint64_t ut, uint64_t dt,
                                       const uint16_t* xb, uint16_t* yb, uint32_t M, uint32_t H, uint32_t F, float eps, char* eb, uint32_t ec) {
    if (!xb || !yb) return -1;
    std::vector<float> xf(static_cast<size_t>(M) * H), yf(xf.size());
    for (size_t i = 0u; i < xf.size(); ++i) xf[i] = bf16_to_f32(xb[i]);
    const int32_t rc = mk_ffn_chain_impl(r, &gt, &ut, &dt, dnw ? &dnw : nullptr, nw ? &nw : nullptr, 1u, M, H, F, eps, xf.data(), yf.data(), true, eb, ec);
    if (rc == 0) for (size_t i = 0u; i < yf.size(); ++i) yb[i] = f32_to_bf16_rne(yf[i]);
    return rc;
}
static int32_t mk_ffn_block_quant_dev(void* raw, uint64_t dnw, uint64_t gt, uint64_t ut, uint64_t dt,
                                      uint64_t dx, uint64_t dy, uint32_t M, uint32_t H, uint32_t F, float eps, char* eb, uint32_t ec) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return -1;
    std::vector<float> x, y(static_cast<size_t>(M) * H);
    {
        std::lock_guard<std::mutex> lk(c->mu);
        auto ix = c->f32_bufs.find(dx);
        if (ix == c->f32_bufs.end() || ix->second.size() < y.size()) return -2;
        x = ix->second;
    }
    const int32_t rc = mk_ffn_chain_impl(raw, &gt, &ut, &dt, dnw ? &dnw : nullptr, nullptr, 1u, M, H, F, eps, x.data(), y.data(), false, eb, ec);
    if (rc == 0) {
        std::lock_guard<std::mutex> lk(c->mu);
        auto iy = c->f32_bufs.find(dy);
        if (iy == c->f32_bufs.end() || iy->second.size() < y.size()) return -2;
        std::memcpy(iy->second.data(), y.data(), y.size() * sizeof(float));
    }
    return rc;
}
static int32_t mk_ffn_block_x12_dev_bf16(void* raw, uint64_t dnw, uint64_t gt, uint64_t ut, uint64_t dt,
                                         uint64_t dx, uint64_t dy, uint32_t M, uint32_t H, uint32_t F, float eps, char* eb, uint32_t ec) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c) return -1;
    std::vector<float> x(static_cast<size_t>(M) * H), y(static_cast<size_t>(M) * H);
    {
        std::lock_guard<std::mutex> lk(c->mu);
        auto ix = c->bf16_bufs.find(dx);
        if (ix == c->bf16_bufs.end() || ix->second.size() < x.size()) return -2;
        for (size_t i = 0u; i < x.size(); ++i) x[i] = bf16_to_f32(ix->second[i]);
    }
    const int32_t rc = mk_ffn_chain_impl(raw, &gt, &ut, &dt, dnw ? &dnw : nullptr, nullptr, 1u, M, H, F, eps, x.data(), y.data(), true, eb, ec);
    if (rc == 0) {
        std::lock_guard<std::mutex> lk(c->mu);
        auto iy = c->bf16_bufs.find(dy);
        if (iy == c->bf16_bufs.end() || iy->second.size() < y.size()) return -2;
        for (size_t i = 0u; i < y.size(); ++i) iy->second[i] = f32_to_bf16_rne(y[i]);
    }
    return rc;
}
static int32_t mk_ffn_chain_q_f32(void* r, uint32_t L, const uint64_t* dnw, const float* const* nw,
                                  const uint64_t* g, const uint64_t* u, const uint64_t* d,
                                  const float* xi, float* xo, uint32_t M, uint32_t H, uint32_t F,
                                  float eps, char* eb, uint32_t ec) {
    return mk_ffn_chain_impl(r, g, u, d, dnw, nw, L, M, H, F, eps, xi, xo, false, eb, ec);
}

static int32_t mk_decode_layers_batch_dev(void* raw, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                          const NexusGpuTransformerWorkDescC* ws, const NexusGpuSpecBatchDescC* batch,
                                          char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !layers || !ws || !batch || n_layers == 0u || batch->M_tokens == 0u) {
        set_err(err_buf, err_cap, "Mock decode_layers_batch_dev: invalid args");
        return 0;
    }
    const uint32_t M = batch->M_tokens;
    const bool io_bf16 = (batch->flags & 1u) != 0u;
    std::lock_guard<std::mutex> lk(c->mu);
    if (!c->ready) { set_err(err_buf, err_cap, "Mock backend not initialized"); return 0; }
    auto get_f = [&](uint64_t id, size_t need) -> std::vector<float>* {
        auto it = c->f32_bufs.find(id);
        return (it != c->f32_bufs.end() && it->second.size() >= need) ? &it->second : nullptr;
    };
    const uint32_t kv_dim = ws->n_kv_heads * ws->head_dim;
    const size_t kv_n = static_cast<size_t>(ws->n_kv_heads) * ws->max_seq * ws->head_dim;
    auto* bx = get_f(ws->d_x, static_cast<size_t>(M) * ws->H);
    auto* bnorm = get_f(ws->d_norm, static_cast<size_t>(M) * ws->H);
    auto* bq = get_f(ws->d_q, static_cast<size_t>(M) * ws->H);
    auto* bk = get_f(ws->d_k, static_cast<size_t>(M) * kv_dim);
    auto* bv = get_f(ws->d_v, static_cast<size_t>(M) * kv_dim);
    auto* battn = get_f(ws->d_attn, static_cast<size_t>(M) * ws->H);
    auto* bg = get_f(ws->d_gate, static_cast<size_t>(M) * ws->F);
    auto* bu = get_f(ws->d_up, static_cast<size_t>(M) * ws->F);
    if (!bx || !bnorm || !bq || !bk || !bv || !battn || !bg || !bu) {
        set_err(err_buf, err_cap, "Mock decode_layers_batch_dev: missing work buffers");
        return 0;
    }
    const std::vector<uint32_t>* pos_ids = nullptr;
    if (batch->d_pos_ids_u32 != 0ull) {
        auto ip = c->u32_bufs.find(batch->d_pos_ids_u32);
        if (ip == c->u32_bufs.end() || ip->second.size() < M) return 0;
        pos_ids = &ip->second;
    }
    const std::vector<uint32_t>* tree_mask = nullptr;
    if (batch->d_tree_mask_u32 != 0ull) {
        auto im = c->u32_bufs.find(batch->d_tree_mask_u32);
        if (im == c->u32_bufs.end() || im->second.size() < M) return 0;
        tree_mask = &im->second;
    }
    const uint32_t hd = ws->head_dim >> 1u;
    const uint32_t n_rep = ws->n_heads / ws->n_kv_heads;
    const float theta = (ws->rope_theta > 0.0f) ? ws->rope_theta : 10000.0f;
    const float inv_sd = 1.0f / std::sqrt(static_cast<float>(ws->head_dim));
    for (uint32_t l = 0u; l < n_layers; ++l) {
        const auto& ld = layers[l];
        auto* ln1 = get_f(ld.ln1_buf, ws->H);
        auto* ln2 = get_f(ld.ln2_buf, ws->H);
        auto* kc = get_f(ld.kc_buf, kv_n);
        auto* vc = get_f(ld.vc_buf, kv_n);
        if (!ln1 || !ln2 || !kc || !vc) { set_err(err_buf, err_cap, "Mock decode_layers_batch_dev: bad layer bufs"); return 0; }
        mk_rmsnorm_rows(bx->data(), ln1->data(), bnorm->data(), M, ws->H, ws->eps);
        if (io_bf16) for (size_t i = 0u; i < static_cast<size_t>(M) * ws->H; ++i) (*bnorm)[i] = bf16_to_f32(f32_to_bf16_rne((*bnorm)[i]));
        if (ld.qkv_tid != 0ull) {
            if (!mk_lin_any_locked(c, ld.qkv_tid, bnorm->data(), bq->data(), M, ws->H, ws->H, 0u, nullptr, false) ||
                !mk_lin_any_locked(c, ld.qkv_tid, bnorm->data(), bk->data(), M, kv_dim, ws->H, ws->H, nullptr, false) ||
                !mk_lin_any_locked(c, ld.qkv_tid, bnorm->data(), bv->data(), M, kv_dim, ws->H, ws->H + kv_dim, nullptr, false)) return 0;
        } else {
            if (!mk_lin_any_locked(c, ld.q_tid, bnorm->data(), bq->data(), M, ws->H, ws->H, 0u, nullptr, false) ||
                !mk_lin_any_locked(c, ld.k_tid, bnorm->data(), bk->data(), M, kv_dim, ws->H, 0u, nullptr, false) ||
                !mk_lin_any_locked(c, ld.v_tid, bnorm->data(), bv->data(), M, kv_dim, ws->H, 0u, nullptr, false)) return 0;
        }
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t pos = pos_ids ? (*pos_ids)[m] : (batch->pos_start + m);
            const uint32_t slot = batch->pos_start + m;
            if (slot >= ws->max_seq) return 0;
            for (uint32_t h = 0u; h < ws->n_heads; ++h) {
                float* qr = bq->data() + (static_cast<size_t>(m) * ws->n_heads + h) * ws->head_dim;
                for (uint32_t i = 0u; i < hd; ++i) {
                    const float ang = static_cast<float>(pos) * std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(ws->head_dim));
                    const float cs = std::cos(ang), sn = std::sin(ang);
                    const float a = qr[i], b = qr[i + hd];
                    qr[i] = a * cs - b * sn; qr[i + hd] = b * cs + a * sn;
                }
            }
            for (uint32_t kv = 0u; kv < ws->n_kv_heads; ++kv) {
                const float* kr = bk->data() + (static_cast<size_t>(m) * ws->n_kv_heads + kv) * ws->head_dim;
                const float* vr = bv->data() + (static_cast<size_t>(m) * ws->n_kv_heads + kv) * ws->head_dim;
                float* kd = kc->data() + (static_cast<size_t>(kv) * ws->max_seq + slot) * ws->head_dim;
                float* vd = vc->data() + (static_cast<size_t>(kv) * ws->max_seq + slot) * ws->head_dim;
                for (uint32_t i = 0u; i < hd; ++i) {
                    const float ang = static_cast<float>(pos) * std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(ws->head_dim));
                    const float cs = std::cos(ang), sn = std::sin(ang);
                    const float a = kr[i], b = kr[i + hd];
                    kd[i] = a * cs - b * sn; kd[i + hd] = b * cs + a * sn;
                    vd[i] = vr[i]; vd[i + hd] = vr[i + hd];
                }
            }
        }
        const uint32_t total_kv = batch->pos_start + M;
        for (uint32_t m = 0u; m < M; ++m) {
            const uint32_t mask = tree_mask ? (*tree_mask)[m] : 0u;
            for (uint32_t h = 0u; h < ws->n_heads; ++h) {
                const uint32_t kv = h / n_rep;
                const float* qr = bq->data() + (static_cast<size_t>(m) * ws->n_heads + h) * ws->head_dim;
                std::vector<float> scores(total_kv, -1e30f);
                float mx = -1e30f;
                for (uint32_t t = 0u; t < total_kv; ++t) {
                    const bool ok = (t < batch->pos_start) || (tree_mask ? (((mask >> (t - batch->pos_start)) & 1u) != 0u) : (t <= batch->pos_start + m));
                    if (!ok) continue;
                    const float* kt = kc->data() + (static_cast<size_t>(kv) * ws->max_seq + t) * ws->head_dim;
                    double dot = 0.0;
                    for (uint32_t d = 0u; d < ws->head_dim; ++d) dot += static_cast<double>(qr[d]) * kt[d];
                    scores[t] = static_cast<float>(dot) * inv_sd;
                    mx = std::max(mx, scores[t]);
                }
                double ls = 0.0;
                for (uint32_t t = 0u; t < total_kv; ++t) {
                    if (scores[t] > -1e29f) { scores[t] = std::exp(scores[t] - mx); ls += scores[t]; }
                    else scores[t] = 0.0f;
                }
                const float inv_l = (ls > 0.0) ? static_cast<float>(1.0 / ls) : 0.0f;
                float* ar = battn->data() + (static_cast<size_t>(m) * ws->n_heads + h) * ws->head_dim;
                for (uint32_t d = 0u; d < ws->head_dim; ++d) {
                    double acc = 0.0;
                    for (uint32_t t = 0u; t < total_kv; ++t) acc += static_cast<double>(scores[t]) * (*vc)[(static_cast<size_t>(kv) * ws->max_seq + t) * ws->head_dim + d];
                    ar[d] = static_cast<float>(acc) * inv_l;
                }
            }
        }
        if (!mk_lin_any_locked(c, ld.o_tid, battn->data(), bx->data(), M, ws->H, ws->H, 0u, nullptr, true)) return 0;
        mk_rmsnorm_rows(bx->data(), ln2->data(), bnorm->data(), M, ws->H, ws->eps);
        const bool ok_ffn = (ld.gate_up_tid != 0ull)
            ? (mk_lin_any_locked(c, ld.gate_up_tid, bnorm->data(), bg->data(), M, ws->F, ws->H, 0u, nullptr, false) &&
               mk_lin_any_locked(c, ld.gate_up_tid, bnorm->data(), bu->data(), M, ws->F, ws->H, ws->F, nullptr, false))
            : (mk_lin_any_locked(c, ld.gate_tid, bnorm->data(), bg->data(), M, ws->F, ws->H, 0u, nullptr, false) &&
               mk_lin_any_locked(c, ld.up_tid, bnorm->data(), bu->data(), M, ws->F, ws->H, 0u, nullptr, false));
        if (!ok_ffn) return 0;
        for (size_t i = 0u; i < static_cast<size_t>(M) * ws->F; ++i) (*bg)[i] = mk_silu((*bg)[i]) * (*bu)[i];
        if (!mk_lin_any_locked(c, ld.down_tid, bg->data(), bx->data(), M, ws->H, ws->F, 0u, nullptr, true)) return 0;
    }
    return 1;
}

static int32_t mk_decode_layers_dev(void* raw, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                    const NexusGpuTransformerWorkDescC* ws, uint32_t M, uint32_t pos_start,
                                    int32_t io_bf16, char* err_buf, uint32_t err_cap) {
    NexusGpuSpecBatchDescC bd{};
    bd.M_tokens = M;
    bd.pos_start = pos_start;
    bd.flags = io_bf16 ? 1u : 0u;
    return mk_decode_layers_batch_dev(raw, layers, n_layers, ws, &bd, err_buf, err_cap);
}

static int32_t mk_transformer_fwd_argmax(void* raw, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                         const NexusGpuTransformerWorkDescC* ws, const float* x_host_f32,
                                         uint32_t M, uint32_t pos_start, int32_t only_last_logits,
                                         int32_t* out_ids, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !layers || !ws || !x_host_f32 || !out_ids || M == 0u) return 0;
    if (!mk_write_f32(raw, ws->d_x, 0u, x_host_f32, static_cast<size_t>(M) * ws->H)) return 0;
    if (!mk_decode_layers_dev(raw, layers, n_layers, ws, M, pos_start, 0, err_buf, err_cap)) return 0;
    if (!mk_rmsnorm_dev(raw, ws->d_x, ws->final_norm_buf, ws->d_norm, M, ws->H, ws->eps)) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto bn = c->f32_bufs.find(ws->d_norm);
    auto bl = c->f32_bufs.find(ws->d_logits);
    if (bn == c->f32_bufs.end() || bl == c->f32_bufs.end()) return 0;
    const uint32_t m_rows = only_last_logits ? 1u : M;
    const float* np = bn->second.data() + (only_last_logits ? static_cast<size_t>(M - 1u) * ws->H : 0u);
    if (!mk_lin_any_locked(c, ws->lm_head_tid, np, bl->second.data(), m_rows, ws->V, ws->H, 0u, nullptr, false)) return 0;
    for (uint32_t m = 0u; m < m_rows; ++m) {
        const float* row = bl->second.data() + static_cast<size_t>(m) * ws->V;
        int32_t bi = 0; float bv = row[0];
        for (uint32_t v = 1u; v < ws->V; ++v) if (row[v] > bv) { bv = row[v]; bi = static_cast<int32_t>(v); }
        out_ids[m] = bi;
    }
    return 1;
}

static int32_t mk_spec_verify_fwd(void* raw, const NexusGpuTransformerLayerDescC* layers, uint32_t n_layers,
                                  const NexusGpuTransformerWorkDescC* ws, const NexusGpuSpecBatchDescC* batch,
                                  const float* x_host_f32, const uint32_t* pos_ids, const uint32_t* tree_mask,
                                  float* out_logits, int32_t* out_ids, char* err_buf, uint32_t err_cap) {
    if (!raw || !ws || !batch || !x_host_f32) return 0;
    const uint32_t M = batch->M_tokens;
    NexusGpuSpecBatchDescC bd = *batch;
    uint64_t tmp_pos = 0ull, tmp_mask = 0ull;
    if (pos_ids && bd.d_pos_ids_u32 == 0ull) {
        tmp_pos = mk_create_u32(raw, M, pos_ids, err_buf, err_cap);
        bd.d_pos_ids_u32 = tmp_pos;
    }
    if (tree_mask && bd.d_tree_mask_u32 == 0ull) {
        tmp_mask = mk_create_u32(raw, M, tree_mask, err_buf, err_cap);
        bd.d_tree_mask_u32 = tmp_mask;
    }
    int32_t ok = mk_write_f32(raw, ws->d_x, 0u, x_host_f32, static_cast<size_t>(M) * ws->H);
    if (ok) ok = mk_decode_layers_batch_dev(raw, layers, n_layers, ws, &bd, err_buf, err_cap);
    if (ok) ok = mk_rmsnorm_dev(raw, ws->d_x, ws->final_norm_buf, ws->d_norm, M, ws->H, ws->eps);
    const bool only_last = (bd.flags & 2u) != 0u;
    const uint32_t m_rows = only_last ? 1u : M;
    if (ok) {
        auto* c = static_cast<MockCtx*>(raw);
        std::lock_guard<std::mutex> lk(c->mu);
        auto bn = c->f32_bufs.find(ws->d_norm);
        auto bl = c->f32_bufs.find(ws->d_logits);
        if (bn != c->f32_bufs.end() && bl != c->f32_bufs.end()) {
            const float* np = bn->second.data() + (only_last ? static_cast<size_t>(M - 1u) * ws->H : 0u);
            ok = mk_lin_any_locked(c, ws->lm_head_tid, np, bl->second.data(), m_rows, ws->V, ws->H, 0u, nullptr, false) ? 1 : 0;
            if (ok && out_logits) std::memcpy(out_logits, bl->second.data(), static_cast<size_t>(m_rows) * ws->V * sizeof(float));
            if (ok && out_ids) {
                for (uint32_t m = 0u; m < m_rows; ++m) {
                    const float* row = bl->second.data() + static_cast<size_t>(m) * ws->V;
                    int32_t bi = 0; float bv = row[0];
                    for (uint32_t v = 1u; v < ws->V; ++v) if (row[v] > bv) { bv = row[v]; bi = static_cast<int32_t>(v); }
                    out_ids[m] = bi;
                }
            }
        } else { ok = 0; }
    }
    if (tmp_pos) mk_destroy_u32(raw, tmp_pos);
    if (tmp_mask) mk_destroy_u32(raw, tmp_mask);
    return ok;
}

static int32_t mk_mla_attend_dev(void* raw, uint64_t dq_nope, uint64_t dq_pe, uint64_t dckv, uint64_t dkpe,
                                 uint64_t dout, uint32_t M, uint32_t pos_start, uint32_t nh,
                                 uint32_t d_latent, uint32_t d_rope, uint32_t max_seq, float scale,
                                 uint64_t d_tree_mask_u32, int32_t io_bf16, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || M == 0u || nh == 0u || d_latent == 0u || pos_start + M > max_seq) {
        set_err(err_buf, err_cap, "Mock mla_attend_dev: invalid args");
        return 0;
    }
    std::lock_guard<std::mutex> lk(c->mu);
    auto bqn = c->f32_bufs.find(dq_nope);
    auto bqp = c->f32_bufs.find(dq_pe);
    auto bck = c->f32_bufs.find(dckv);
    auto bkp = c->f32_bufs.find(dkpe);
    auto bo = c->f32_bufs.find(dout);
    if (!c->ready || bqn == c->f32_bufs.end() || bqp == c->f32_bufs.end() ||
        bck == c->f32_bufs.end() || bkp == c->f32_bufs.end() || bo == c->f32_bufs.end()) return 0;
    const std::vector<uint32_t>* tm = nullptr;
    if (d_tree_mask_u32 != 0ull) {
        auto im = c->u32_bufs.find(d_tree_mask_u32);
        if (im != c->u32_bufs.end() && im->second.size() >= M) tm = &im->second;
    }
    const uint32_t total_kv = pos_start + M;
    for (uint32_t m = 0u; m < M; ++m) {
        const uint32_t mask = tm ? (*tm)[m] : 0u;
        for (uint32_t h = 0u; h < nh; ++h) {
            const float* qn = bqn->second.data() + (static_cast<size_t>(m) * nh + h) * d_latent;
            const float* qp = bqp->second.data() + (static_cast<size_t>(m) * nh + h) * d_rope;
            std::vector<float> scores(total_kv, -1e30f);
            float mx = -1e30f;
            for (uint32_t t = 0u; t < total_kv; ++t) {
                const bool ok = (t < pos_start) || (tm ? (((mask >> (t - pos_start)) & 1u) != 0u) : (t <= pos_start + m));
                if (!ok) continue;
                const float* ck = bck->second.data() + static_cast<size_t>(t) * d_latent;
                const float* kp = bkp->second.data() + static_cast<size_t>(t) * d_rope;
                double dot = 0.0;
                for (uint32_t d = 0u; d < d_latent; ++d) dot += static_cast<double>(qn[d]) * ck[d];
                for (uint32_t d = 0u; d < d_rope; ++d) dot += static_cast<double>(qp[d]) * kp[d];
                scores[t] = static_cast<float>(dot) * scale;
                mx = std::max(mx, scores[t]);
            }
            double ls = 0.0;
            for (uint32_t t = 0u; t < total_kv; ++t) {
                if (scores[t] > -1e29f) { scores[t] = std::exp(scores[t] - mx); ls += scores[t]; }
                else scores[t] = 0.0f;
            }
            const float inv_l = (ls > 0.0) ? static_cast<float>(1.0 / ls) : 0.0f;
            float* ar = bo->second.data() + (static_cast<size_t>(m) * nh + h) * d_latent;
            for (uint32_t d = 0u; d < d_latent; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0u; t < total_kv; ++t) acc += static_cast<double>(scores[t]) * bck->second[static_cast<size_t>(t) * d_latent + d];
                float v = static_cast<float>(acc) * inv_l;
                if (io_bf16) v = bf16_to_f32(f32_to_bf16_rne(v));
                ar[d] = v;
            }
        }
    }
    return 1;
}

static int32_t mk_moe_grouped_ffn_dev(void* raw, uint64_t gt, uint64_t ut, uint64_t dt, uint64_t dx, uint64_t dy,
                                      uint64_t d_eids, uint64_t d_eoff, uint64_t d_tidx, uint64_t d_tass, uint64_t d_rw,
                                      uint32_t M, uint32_t H, uint32_t F, uint32_t n_act, uint32_t top_k,
                                      uint32_t, int32_t add_to_y, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || M == 0u || H == 0u || F == 0u || top_k == 0u) return 0;
    std::lock_guard<std::mutex> lk(c->mu);
    auto bx = c->f32_bufs.find(dx);
    auto by = c->f32_bufs.find(dy);
    auto brw = c->f32_bufs.find(d_rw);
    auto bei = c->u32_bufs.find(d_eids);
    auto beo = c->u32_bufs.find(d_eoff);
    auto bti = c->u32_bufs.find(d_tidx);
    auto bta = c->u32_bufs.find(d_tass);
    if (!c->ready || bx == c->f32_bufs.end() || by == c->f32_bufs.end() || brw == c->f32_bufs.end() ||
        bei == c->u32_bufs.end() || beo == c->u32_bufs.end() || bti == c->u32_bufs.end() || bta == c->u32_bufs.end()) {
        set_err(err_buf, err_cap, "Mock moe_grouped_ffn_dev: missing buffer");
        return 0;
    }
    if (!add_to_y) std::fill_n(by->second.begin(), static_cast<size_t>(M) * H, 0.0f);
    std::vector<float> g(F), u(F), d_out(H);
    for (uint32_t grp = 0u; grp < n_act; ++grp) {
        const uint32_t eid = bei->second[grp];
        const uint32_t s0 = beo->second[grp], s1 = beo->second[grp + 1u];
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t tm = bti->second[s];
            float wt = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) if (bta->second[tm * top_k + k] == s) wt = brw->second[tm * top_k + k];
            const float* xr = bx->second.data() + static_cast<size_t>(tm) * H;
            if (!mk_lin_any_locked(c, gt, xr, g.data(), 1u, F, H, eid * F, nullptr, false) ||
                !mk_lin_any_locked(c, ut, xr, u.data(), 1u, F, H, eid * F, nullptr, false)) return 0;
            for (uint32_t f = 0u; f < F; ++f) g[f] = mk_silu(g[f]) * u[f];
            if (!mk_lin_any_locked(c, dt, g.data(), d_out.data(), 1u, H, F, eid * H, nullptr, false)) return 0;
            float* yr = by->second.data() + static_cast<size_t>(tm) * H;
            for (uint32_t h = 0u; h < H; ++h) yr[h] += wt * d_out[h];
        }
    }
    return 1;
}

}  // namespace

NEXUS_PLUGIN_API int32_t nexus_gpu_plugin_query_v2(uint32_t requested_abi, NexusGpuPluginVTableV2* out_vtable, void** out_ctx) {
    if (requested_abi != NEXUS_GPU_PLUGIN_ABI_VERSION_V2 || !out_vtable || !out_ctx) return 0;
    auto* ctx = new (std::nothrow) MockCtx();
    if (!ctx) return 0;

    NexusGpuPluginVTableV2 vt{};
    vt.struct_size = sizeof(NexusGpuPluginVTableV2);
    vt.abi_version = NEXUS_GPU_PLUGIN_ABI_VERSION_V2;
    vt.init = mk_init;
    vt.shutdown = mk_shutdown;
    vt.is_ready = mk_is_ready;
    vt.summary = mk_summary;
    vt.capabilities = mk_capabilities;
    vt.flush = mk_flush;
    vt.finish = mk_finish;
    vt.put_tensor_bf16 = mk_put_bf16;
    vt.put_tensor_nx12 = mk_put_nx12;
    vt.has_tensor = mk_has_tensor;
    vt.remove_tensor = mk_rm_tensor;
    vt.set_tensor_bias = mk_set_bias;
    vt.linear_host = mk_lin_host;
    vt.linear_host_begin = mk_lin_begin;
    vt.linear_host_end = mk_lin_end;
    vt.linear_host_end_strided = mk_lin_end_s;
    vt.linear_host_bf16io = mk_lin_bf16io;
    vt.create_f32_buffer = mk_create_f32;
    vt.write_f32_buffer = mk_write_f32;
    vt.read_f32_buffer = mk_read_f32;
    vt.destroy_buffer = mk_destroy_f32;
    vt.create_bf16_buffer = mk_create_bf16;
    vt.write_bf16_buffer = mk_write_bf16;
    vt.read_bf16_buffer = mk_read_bf16;
    vt.destroy_bf16_buffer = mk_destroy_bf16;
    vt.put_tensor_quant = mk_put_quant;
    vt.linear_quant_host = mk_lin_quant;
    vt.linear_quant_host_begin = mk_lin_q_begin;
    vt.linear_quant_host_end = mk_lin_q_end;
    vt.linear_quant_host_end_strided = mk_lin_q_end_s;
    vt.linear_quant_dev = mk_lin_q_dev;
    vt.has_quant_tensor = mk_has_quant;
    vt.remove_quant_tensor = mk_rm_quant;
    vt.ffn_chain_bf16_x12_f32_u64 = mk_ffn_chain_x12_f32;
    vt.ffn_chain_bf16_x12_bf16io = mk_ffn_chain_x12_bf16;
    vt.ffn_chain_quant_bf16io = mk_ffn_chain_q_bf16;
    vt.linear_quant_host_bf16io = mk_lin_q_bf16io;
    vt.decode_layer_dev = mk_decode_layer_dev;
    vt.can_access_peer = mk_can_peer;
    vt.p2p_copy_buf = mk_p2p_copy;

    *out_vtable = vt;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v2(void* ctx) {
    if (!ctx) return;
    auto* c = static_cast<MockCtx*>(ctx);
    mk_shutdown(c);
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
    vt3.enumerate_devices = mk_enumerate_devices;
    vt3.create_u32_buffer = mk_create_u32;
    vt3.write_u32_buffer = mk_write_u32;
    vt3.destroy_u32_buffer = mk_destroy_u32;
    vt3.linear_dev = mk_linear_dev;
    vt3.rmsnorm_dev = mk_rmsnorm_dev;
    vt3.rope_and_kv_write_dev = mk_rope_kv_dev;
    vt3.gqa_attention_dev = mk_gqa_attn_dev;
    vt3.silu_mul_dev = mk_silu_mul_dev;
    vt3.add_inplace_dev = mk_add_inplace_dev;
    vt3.argmax_rows_dev = mk_argmax_rows_dev;
    vt3.ffn_block_quant_f32 = mk_ffn_block_quant_f32;
    vt3.ffn_block_bf16_x12_f32 = mk_ffn_block_x12_f32;
    vt3.ffn_block_bf16_x12_bf16io = mk_ffn_block_x12_bf16io;
    vt3.ffn_block_quant_dev = mk_ffn_block_quant_dev;
    vt3.ffn_block_bf16_x12_dev_bf16 = mk_ffn_block_x12_dev_bf16;
    vt3.ffn_chain_quant_f32 = mk_ffn_chain_q_f32;
    vt3.decode_layers_dev = mk_decode_layers_dev;
    vt3.transformer_forward_argmax = mk_transformer_fwd_argmax;
    vt3.decode_layers_batch_dev = mk_decode_layers_batch_dev;
    vt3.spec_verify_forward_dev = mk_spec_verify_fwd;
    vt3.mla_attend_dev = mk_mla_attend_dev;
    vt3.moe_grouped_ffn_dev = mk_moe_grouped_ffn_dev;

    *out_vtable = vt3;
    *out_ctx = ctx;
    return 1;
}

NEXUS_PLUGIN_API void nexus_gpu_plugin_destroy_v3(void* ctx) {
    nexus_gpu_plugin_destroy_v2(ctx);
}
