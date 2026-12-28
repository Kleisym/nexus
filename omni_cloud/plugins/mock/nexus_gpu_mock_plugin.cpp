// NEXUS v39.0 ECLIPSE Mock GPU Backend Plugin (ABI v2.1 test harness, default OFF).
// Zero external SDK deps. Provides real host-RAM reference compute for BF16, Q4_0, Q8_0,
// BF16-IO, async split, device buffers, and peer-to-peer copy across 2 virtual devices.

#include "cloud/nexus_gpu_plugin_abi.h"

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
    c->pending_y.clear();
    c->has_pending = false;
    c->vram_used = 0ull;
    c->ready = false;
}

static int32_t mk_is_ready(void* raw) {
    auto* c = static_cast<MockCtx*>(raw);
    return (c && c->ready) ? 1 : 0;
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
    out->capabilities = NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_BF16_IO | NEXUS_GPU_CAP_ASYNC_SPLIT | NEXUS_GPU_CAP_P2P_DIRECT;
    return 1;
}

static uint64_t mk_capabilities(void*) {
    return NEXUS_GPU_CAP_QUANT | NEXUS_GPU_CAP_BF16_IO | NEXUS_GPU_CAP_ASYNC_SPLIT | NEXUS_GPU_CAP_P2P_DIRECT;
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

static int32_t mk_put_nx12(void*, uint64_t, const uint8_t*, size_t, char* err_buf, uint32_t err_cap) {
    set_err(err_buf, err_cap, "Mock plugin put_tensor_nx12 not supported (use put_tensor_bf16)");
    return 0;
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

static void run_quant_f32(const MockQuantTensor& t, const float* x, float* y,
                          uint32_t M, uint32_t N, uint32_t K, const float* bias, bool add_to_y) noexcept {
    const uint32_t nb = K / 32u;
    const size_t blk_b = (t.qtype == 2) ? 18u : 34u;
    const size_t row_b = static_cast<size_t>(nb) * blk_b;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m) * K;
        float* yr = y + static_cast<size_t>(m) * N;
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* rp = t.raw.data() + static_cast<size_t>(r) * row_b;
            double acc = bias ? static_cast<double>(bias[r]) : 0.0;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t* bp = rp + static_cast<size_t>(b) * blk_b;
                const uint16_t dh = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8u);
                const float d = f16_to_f32(dh);
                const uint32_t col0 = b * 32u;
                double blk = 0.0;
                if (t.qtype == 2) {
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t q = bp[2u + j];
                        blk += static_cast<double>(static_cast<int>(q & 0x0Fu) - 8) * xr[col0 + j];
                        blk += static_cast<double>(static_cast<int>(q >> 4u) - 8) * xr[col0 + j + 16u];
                    }
                } else {
                    const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2u);
                    for (uint32_t j = 0u; j < 32u; ++j) blk += static_cast<double>(qs[j]) * xr[col0 + j];
                }
                acc += static_cast<double>(d) * blk;
            }
            yr[r] = add_to_y ? (yr[r] + static_cast<float>(acc)) : static_cast<float>(acc);
        }
    }
}

static int32_t mk_put_quant(void* raw, uint64_t tid, int32_t qtype, const uint8_t* data, uint64_t bytes,
                            uint32_t rows, uint32_t cols, char* err_buf, uint32_t err_cap) {
    auto* c = static_cast<MockCtx*>(raw);
    if (!c || !data || rows == 0u || cols == 0u || (cols % 32u) != 0u || (qtype != 2 && qtype != 8)) {
        set_err(err_buf, err_cap, "Mock put_tensor_quant: invalid args");
        return 0;
    }
    const uint64_t need = static_cast<uint64_t>(rows) * (cols / 32u) * (qtype == 2 ? 18ull : 34ull);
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
    vt.ffn_chain_bf16_x12_f32_u64 = nullptr;
    vt.ffn_chain_bf16_x12_bf16io = nullptr;
    vt.ffn_chain_quant_bf16io = nullptr;
    vt.linear_quant_host_bf16io = mk_lin_q_bf16io;
    vt.decode_layer_dev = nullptr;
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
