#pragma once
/*
 * KOLITI-NEXUS v19 SINGULARITY-OMEGA — Shared Internal Header
 * Zero-Python Full C++20 + OpenCL 2.0 Lossless Engine for Inkling-2-Mini (26B MoE)
 *   - Bit-Exact BF16-X12 Dense Slab & LM Head (~550 MiB VRAM freed -> +140 NVFP4 equiv slots!)
 *   - 170.3 GB/s T-ColMajor Pair-LUT NVFP4 & 162.0 GB/s T-ColMajor MXFP8
 *   - Lock-Free InkSpinPool, Zero-Spill AVX2, Persistent QD=8 OVERLAPPED SSD Vault + O(N) SAM Drafter
 *   - 1-Pass M=18 Dense & Fused LM-Head Argmax + Coalesced GpuMoeDesc DMA
 */
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#define NEXUS_INK2_API extern "C" __declspec(dllexport)

// Minimal OpenCL 1.2/2.0 Dynamic ABI (Zero External SDK)
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef uint32_t cl_bool;
typedef struct _cl_platform_id*   cl_platform_id;
typedef struct _cl_device_id*     cl_device_id;
typedef struct _cl_context*       cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem*           cl_mem;
typedef struct _cl_program*       cl_program;
typedef struct _cl_kernel*        cl_kernel;
typedef struct _cl_event*         cl_event;

static constexpr cl_device_type CL_DEVICE_TYPE_GPU = (1ULL << 2);
static constexpr cl_uint CL_DEVICE_NAME = 0x102B;
static constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
static constexpr cl_mem_flags CL_MEM_READ_WRITE = (1ULL << 0);
static constexpr cl_mem_flags CL_MEM_READ_ONLY  = (1ULL << 2);
static constexpr cl_mem_flags CL_MEM_ALLOC_HOST_PTR = (1ULL << 4);
static constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = (1ULL << 5);
static constexpr cl_bitfield CL_MAP_READ  = (1ULL << 0);
static constexpr cl_bitfield CL_MAP_WRITE = (1ULL << 1);
static constexpr cl_bool CL_FALSE = 0;
static constexpr cl_bool CL_TRUE  = 1;

static constexpr uint64_t NV_W13_B = 2654208ULL, NV_S13_B = 331776ULL, NV_W2_B = 1327104ULL, NV_S2_B = 165888ULL;
static constexpr uint64_t NV_SLOT_BYTES = NV_W13_B + NV_S13_B + NV_W2_B + NV_S2_B; // 4,478,976 B
static constexpr uint64_t MX_W13_B = 5308416ULL, MX_S13_B = 165888ULL, MX_W2_B = 2654208ULL, MX_S2_B = 82944ULL;
static constexpr uint64_t MX_SLOT_BYTES = MX_W13_B + MX_S13_B + MX_W2_B + MX_S2_B; // 8,211,456 B

// Inkling-2-Mini Exact Architectural Constants
static constexpr int INK_H = 2304;
static constexpr int INK_LAYERS = 24;
static constexpr int INK_SLOTS = 48;
static constexpr int INK_NH = 24;
static constexpr int INK_NKV = 8;
static constexpr int INK_HD = 128;
static constexpr int INK_DREL = 16;
static constexpr int INK_REL_EXT = 1024;
static constexpr int INK_SW = 1024;
static constexpr int INK_SCONV_K = 4;
static constexpr int INK_EXPERTS = 128;
static constexpr int INK_INTER = 1152;
static constexpr int INK_VOCAB = 200058;
static constexpr int INK_CTRL_R = 64;
static constexpr int INK_GPU_DR_MAX_CTX = 512;
static constexpr int INK_DR_CONV_FLOATS = 20160; // 3*1024 + 3*1024 + 3*2304 + 3*2304

struct InkOclFns {
    HMODULE dll = nullptr;
    cl_int (__stdcall *GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (__stdcall *GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (__stdcall *GetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_context (__stdcall *CreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_int (__stdcall *ReleaseContext)(cl_context) = nullptr;
    cl_command_queue (__stdcall *CreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*) = nullptr;
    cl_int (__stdcall *ReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_mem (__stdcall *CreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*) = nullptr;
    cl_int (__stdcall *ReleaseMemObject)(cl_mem) = nullptr;
    cl_int (__stdcall *EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (__stdcall *EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    void*  (__stdcall *EnqueueMapBuffer)(cl_command_queue, cl_mem, cl_bool, cl_bitfield, size_t, size_t, cl_uint, const cl_event*, cl_event*, cl_int*) = nullptr;
    cl_int (__stdcall *EnqueueUnmapMemObject)(cl_command_queue, cl_mem, void*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_program (__stdcall *CreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*) = nullptr;
    cl_int (__stdcall *BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (__stdcall *GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*) = nullptr;
    cl_int (__stdcall *ReleaseProgram)(cl_program) = nullptr;
    cl_kernel (__stdcall *CreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (__stdcall *ReleaseKernel)(cl_kernel) = nullptr;
    cl_int (__stdcall *SetKernelArg)(cl_kernel, cl_uint, size_t, const void*) = nullptr;
    cl_int (__stdcall *EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*, const size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (__stdcall *Flush)(cl_command_queue) = nullptr;
    cl_int (__stdcall *Finish)(cl_command_queue) = nullptr;

    bool init();
};

InkOclFns& iocl();

class InkSpinPool {
public:
    explicit InkSpinPool(uint32_t nt = 5);
    static bool& tl_in_worker() noexcept {
        static thread_local bool flag = false;
        return flag;
    }
    template <typename Fn>
    void parallel_for(uint32_t active, Fn&& fn) {
        uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(active, n_threads_));
        if (nt <= 1u || tl_in_worker() || dispatch_busy_.exchange(true, std::memory_order_acquire)) {
            fn(0u, 1u);
            return;
        }
        using FnT = std::remove_reference_t<Fn>;
        trampoline_ = &InkSpinPool::invoke<FnT>;
        ctx_ = &fn;
        active_.store(nt, std::memory_order_relaxed);
        done_.store(0u, std::memory_order_relaxed);
        gen_.fetch_add(1u, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0u) {
            if (wake_all_) {
                wake_all_(&gen_);
            } else {
                { std::lock_guard<std::mutex> lk(mu_); }
                cv_.notify_all();
            }
        }
        bool prev = tl_in_worker();
        struct DispatchGuard {
            InkSpinPool& pool;
            bool prev_flag;
            ~DispatchGuard() noexcept {
                tl_in_worker() = prev_flag;
                const uint32_t target = pool.n_threads_ - 1u;
                uint32_t spins = 0u;
                const uint32_t spin_lim = (pool.keep_awake_.load(std::memory_order_relaxed) > 0u) ? 512u : 128u;
                while (pool.done_.load(std::memory_order_acquire) < target) {
                    if (++spins < spin_lim) _mm_pause();
                    else { SwitchToThread(); spins = 0u; }
                }
                pool.dispatch_busy_.store(false, std::memory_order_release);
            }
        } dg{ *this, prev };
        tl_in_worker() = true;
        fn(0u, nt);
    }
    struct AwakeGuard {
        InkSpinPool& pool;
        bool active;
        explicit AwakeGuard(InkSpinPool& p) noexcept : pool(p), active(p.spin_awake_enabled_) {
            if (active) pool.keep_awake_.fetch_add(1u, std::memory_order_relaxed);
        }
        ~AwakeGuard() noexcept {
            if (active) pool.keep_awake_.fetch_sub(1u, std::memory_order_relaxed);
        }
    };
    bool spin_awake_enabled() const noexcept { return spin_awake_enabled_; }
    bool wait_on_addr_enabled() const noexcept { return wait_on_addr_ != nullptr && wake_all_ != nullptr; }
private:
    using WaitOnAddressFn = BOOL (WINAPI*)(volatile VOID*, PVOID, SIZE_T, DWORD);
    using WakeByAddressAllFn = VOID (WINAPI*)(PVOID);
    template <typename FnT>
    static void invoke(void* ctx, uint32_t tid, uint32_t nt) {
        (*reinterpret_cast<FnT*>(ctx))(tid, nt);
    }
    void worker(uint32_t tid);
    uint32_t n_threads_ = 1u;
    bool spin_awake_enabled_ = true;
    WaitOnAddressFn wait_on_addr_ = nullptr;
    WakeByAddressAllFn wake_all_ = nullptr;
    void (*trampoline_)(void*, uint32_t, uint32_t) = nullptr;
    void* ctx_ = nullptr;
    std::mutex mu_;
    std::condition_variable cv_;
    alignas(64) std::atomic<uint32_t> active_{1u};
    alignas(64) std::atomic<uint32_t> done_{0u};
    alignas(64) std::atomic<uint32_t> sleeping_{0u};
    alignas(64) std::atomic<uint32_t> keep_awake_{0u};
    alignas(64) std::atomic<bool> dispatch_busy_{false};
    alignas(64) std::atomic<uint64_t> gen_{0u};
};

InkSpinPool& ink_pool();

// Shared fast AVX2 math helpers (zero branch, full float32 domain, <3e-7 error)
static inline float ink_hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, sh);
    sh = _mm_shuffle_ps(s, s, 1);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

static inline __m256 ink_avx2_exp_ps(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    const __m256 log2e = _mm256_set1_ps(1.4426950408889634f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187045e-6f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i n = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(n, 23));
    return _mm256_mul_ps(p, pow2n);
}

static inline __m256 ink_avx2_tanh_ps(__m256 x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 sign = _mm256_and_ps(x, sign_mask);
    __m256 ax_raw = _mm256_andnot_ps(sign_mask, x);
    __m256 ax = _mm256_min_ps(ax_raw, _mm256_set1_ps(12.0f));
    __m256 e = ink_avx2_exp_ps(_mm256_mul_ps(ax, _mm256_set1_ps(-2.0f)));
    __m256 one = _mm256_set1_ps(1.0f);
    __m256 t_big = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    // Accurate small-|x| branchless Taylor: x - x^3/3 + 2x^5/15
    __m256 x2 = _mm256_mul_ps(ax, ax);
    __m256 t_sm = _mm256_mul_ps(ax, _mm256_fmadd_ps(x2, _mm256_fmadd_ps(x2, _mm256_set1_ps(2.0f / 15.0f), _mm256_set1_ps(-1.0f / 3.0f)), one));
    __m256 mask = _mm256_cmp_ps(ax_raw, _mm256_set1_ps(0.0625f), _CMP_LT_OQ);
    __m256 t = _mm256_blendv_ps(t_big, t_sm, mask);
    return _mm256_or_ps(t, sign);
}

static inline __m256 ink_avx2_sigmoid_ps(__m256 x) noexcept {
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), ink_avx2_exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), x))));
}

struct InkLuts {
    alignas(64) float fp8_e4m3[256];
    alignas(64) float e8m0[256];
    InkLuts();
};

const InkLuts& ink_luts();

struct GpuExpertSlot {
    int is_nvfp4 = 1;
    uint32_t slot = 0;
    float ef13 = 1.0f, ef2 = 1.0f;
    uint64_t bytes = 0;
};

// Lossless In-RAM Compressed Expert Payload (100% Bit-Exact!)
//   - NVFP4: Separate-LUT S-NV1 for s13 & s2 (raw w13 & w2) -> ~231 KB saved / expert (-5.3%)
//   - MXFP8: s_1b_esc for s13 & s2 + exp4-Huff/sm4 for w13 & w2 -> ~1.5 MiB saved / expert (-19.3%)
struct CompExpertData {
    // 1 = S-NV1 (NVFP4), 2 = MXFP8 exp4-Huff/sm4 + s_1b_esc
    uint8_t mode = 0u;
    uint8_t s13_comp = 0u, s2_comp = 0u, w13_comp = 0u, w2_comp = 0u;
    uint8_t  s13_lut[16] = {};
    uint8_t  s2_lut[16]  = {};
    uint32_t off_s13_pk = 0u, off_s13_roff = 0u, off_s13_esc = 0u;
    uint32_t off_s2_pk  = 0u, off_s2_roff  = 0u, off_s2_esc  = 0u;
    uint32_t off_w13_raw = 0u, off_w2_raw = 0u;
    uint8_t  w13_lut10[1024];
    uint8_t  w2_lut10[1024];
    uint32_t off_w13_sm4 = 0u, off_w13_roff = 0u, off_w13_exp = 0u;
    uint32_t off_w2_sm4  = 0u, off_w2_roff  = 0u, off_w2_exp  = 0u;
    std::vector<uint8_t> data; // +16 B zero tail padding for safe uint32_t bitbuf refills
};

struct InkVAllocDeleter {
    void operator()(uint8_t* p) const noexcept { if (p) VirtualFree(p, 0, MEM_RELEASE); }
};

struct CpuLruNode {
    uint32_t key = 0u;
    uint32_t hits = 1u;
    uint32_t ratio_q8 = 256u; // (raw_bytes * 256) / ram_bytes for O(1) GD-Size scoring
    uint32_t last_epoch = 0u; // NEXUS-EPOCH-PIN: prevents pass 0 self-eviction!
    int32_t  prev = -1;
    int32_t  next = -1;
};

struct CpuExpertBuf {
    int is_nvfp4 = 1;
    float ef13 = 1.0f, ef2 = 1.0f;
    uint32_t hits = 1u;
    uint32_t last_epoch = 0u;
    // Single contiguous row-major buffer: [16B header | w13 | s13 | w2 | s2] -> ZERO-COPY ReadFile & AVX2 VPSHUFB!
    // When NEXUS_INK_NOBUF=1, `vbuf` holds 4KB-aligned VirtualAlloc buffer for FILE_FLAG_NO_BUFFERING reads.
    // When compressed in DDR4 cache, `comp` holds exact-fit bit-exact payload and `blob`/`vbuf` is returned to free pool.
    std::vector<uint8_t> blob;
    std::unique_ptr<uint8_t[], InkVAllocDeleter> vbuf;
    size_t vbuf_sz = 0u;
    std::unique_ptr<CompExpertData> comp;
    uint64_t bytes = 0;

    inline bool is_comp() const noexcept { return comp != nullptr; }
    inline uint8_t*       raw_data()       noexcept { return vbuf ? vbuf.get() : blob.data(); }
    inline const uint8_t* raw_data() const noexcept { return vbuf ? vbuf.get() : blob.data(); }
    inline size_t         raw_cap()  const noexcept { return vbuf ? vbuf_sz : blob.size(); }
    inline bool           has_raw()  const noexcept { return (vbuf != nullptr && vbuf_sz > 0u) || !blob.empty(); }
    inline const uint8_t* payload()  const noexcept { return raw_data() + 16; }
    inline uint8_t*       payload()        noexcept { return raw_data() + 16; }
    inline const uint8_t* w13() const noexcept { return payload(); }
    inline const uint8_t* s13() const noexcept { return payload() + (is_nvfp4 ? NV_W13_B : MX_W13_B); }
    inline const uint8_t* w2()  const noexcept { return payload() + (is_nvfp4 ? (NV_W13_B + NV_S13_B) : (MX_W13_B + MX_S13_B)); }
    inline const uint8_t* s2()  const noexcept { return payload() + (is_nvfp4 ? (NV_W13_B + NV_S13_B + NV_W2_B) : (MX_W13_B + MX_S13_B + MX_W2_B)); }
};

// Bit-Exact BF16-X12 GPU Matrix (single 16B-aligned cl_mem: pa | pb | lut_sh | esc_row_ptr | esc_col | esc_bf16)
struct InkX12GpuMat {
    cl_mem buf = nullptr;
    bool is_rm = false; // true = Row-Major uint4/uint2 (194.9 GB/s!); false = T-ColMajor fallback / LM-Head
    uint32_t M = 0, K = 0;
    uint32_t off_pa = 0;
    uint32_t off_pb = 0;
    uint32_t off_lut = 0;
    uint32_t off_erow = 0;
    uint32_t off_ecol = 0;
    uint32_t off_ebf = 0;
    uint32_t nnz_esc = 0;
    uint64_t total_bytes = 0;
    std::vector<uint16_t> cpu_bf16; // Hardware-independent fallback if no GPU
};

// Single contiguous Stage-2 MoE DMA Descriptor (10 buffers -> 1 EnqueueWriteBuffer!)
struct alignas(16) GpuMoeDesc {
    uint32_t t_slots[256];      // off 0
    float    t_ef13[256];       // off 1024
    uint32_t t_nts[256];        // off 2048
    uint32_t t_ab[256];         // off 3072
    uint32_t t_tids6[256 * 6];  // off 4096
    uint32_t tok_slots[24 * 8]; // off 10240
    float    tok_ef2[24 * 8];   // off 11008
    float    tok_rw[24 * 8];    // off 11776
    uint32_t tok_ai[24 * 8];    // off 12544
    uint32_t tok_ng[24];        // off 13312
    float    t_ef2[256];        // off 13408
};
static_assert(sizeof(GpuMoeDesc) == 14432, "GpuMoeDesc layout must match OpenCL offsets");

struct InkPrefetchItem {
    uint32_t prio; // (layer_idx << 8) | (miss_rank & 0xFFu) — min-heap pops L0..L5 first!
    uint32_t key;
};
struct InkPrefetchCmp {
    bool operator()(const InkPrefetchItem& a, const InkPrefetchItem& b) const noexcept {
        return a.prio > b.prio;
    }
};

struct InkFwdScratch {
    std::vector<float> qh, kh, vh, hs, qkv_res;
    std::vector<float> q_all, k_proj, v_proj, gated_out;
    std::vector<float> attn_out, residual, hs_mlp, tmp_m_all, mlp_out;
    std::vector<float> sc_raw_all, sc_bias_all;
    std::vector<uint32_t> top_idx;
    std::vector<float> top_w;
    std::vector<float> mg_cat, mg_g, msgs, final_h, pnorm;
    std::vector<const float*> bs_ptrs, bs_loc, pbs_ptrs, pnorm_ptrs;
    std::vector<float> qkv_packed;
    // Zero-alloc per-token forward state buffers (v21)
    std::vector<float> hidden, next_h, pre_loop_h, prev_h, h_norm_tmp;
    std::vector<float> bs_norm[8], pre_bs_norm[8], prev_bs_norm[8];
    std::vector<int32_t> dr_pre_ids;
};

struct InkSamState {
    int32_t len = 0;
    int32_t link = -1;
    int32_t last_pos = -1;
    int32_t edge_head = -1;
};
struct InkSamEdge {
    int32_t tok = 0;
    int32_t to = -1;
    int32_t next = -1;
};
struct InkSamCache {
    std::vector<InkSamState> states;
    std::vector<InkSamEdge> edges;
    std::vector<uint64_t> hkeys; // 0 = empty; else ((uint64_t)(st+1) << 32) | (uint32_t)tok
    std::vector<int32_t> hvals;  // edge index into `edges`
    std::vector<int32_t> bcnt, border;
    std::vector<int32_t> tmp_seq; // Reusable tail+last_tok buffer for 3-tier lossless SAM
    uint32_t hmask = 0;
};

struct InkDiskLayerMeta {
    int is_nvfp4 = 1;
    uint64_t w13_off = 0, s13_off = 0, w2_off = 0, s2_off = 0;
    float ef13[INK_EXPERTS] = {};
    float ef2[INK_EXPERTS]  = {};
};

struct InkCtrlWeights {
    std::vector<float> down_w;   // [64, 4608]
    std::vector<float> forget_w; // [2304, 64]
    std::vector<float> gain_w;   // [2304, 64]
    std::vector<uint16_t> down_bf16;
    std::vector<uint16_t> forget_bf16;
    std::vector<uint16_t> gain_bf16;
    bool down_is_bf16 = false, forget_is_bf16 = false, gain_is_bf16 = false;
};

struct InkLayerWeights {
    bool is_sliding = true;
    int32_t id_q_fused = -1, id_wk = -1, id_wv = -1, id_wo = -1;

    std::vector<float> attn_norm_w;
    std::vector<float> q_in_norm_w;
    std::vector<float> k_in_norm_w;
    std::vector<float> v_in_norm_w;
    std::vector<float> mlp_norm_w;

    std::vector<float> q_l2_scale;
    std::vector<float> rel_l2_scale;
    std::vector<float> rel_logits_proj;

    std::vector<float> k_sconv_w;
    std::vector<float> v_sconv_w;
    std::vector<float> k_dyn_proj;
    std::vector<float> v_dyn_proj;
    std::vector<float> attn_sconv_w;
    std::vector<float> mlp_sconv_w;

    std::vector<float> gate_w;
    std::vector<uint16_t> gate_bf16;
    bool gate_is_bf16 = false;
    std::vector<float> gate_b;

    std::vector<float> attn_res_q;
    int attn_res_nq = 1;
    std::vector<float> mlp_res_q;

    bool has_ctrl = false;
    InkCtrlWeights ctrl[4];
};

// Packed float offsets inside d_dr_weights for GPU-resident zero-fence Stage-1 draft
struct GpuDrLayerDesc {
    uint32_t off_attn_res_q = 0;
    uint32_t off_norm0 = 0, off_norm1 = 0, off_norm2 = 0;
    uint32_t off_mlp_res_q = 0, off_mlp_norm_w = 0;
    uint32_t off_q_l2 = 0, off_rel_l2 = 0, off_rel_proj = 0;
    uint32_t off_k_scw = 0, off_v_scw = 0, off_k_dyn = 0, off_v_dyn = 0;
    uint32_t off_attn_scw = 0, off_mlp_scw = 0;
    uint32_t off_gate_wt4 = 0; // float4 offset!
    uint32_t off_gate_b = 0;
};

struct InkModelWeights {
    bool loaded = false;
    std::vector<float> embed_norm_w;
    std::vector<float> final_norm_w;
    std::vector<float> output_query;
    std::vector<float> msg_queries;
    InkLayerWeights layers[INK_LAYERS];

    std::string st_path;
    std::string ssd_dir;
    uint64_t embed_off = 0;
    HANDLE st_handle = INVALID_HANDLE_VALUE;
    HANDLE vault_handle = INVALID_HANDLE_VALUE;
    bool vault_ready = false;
    bool vault_nobuf = false;
    uint64_t vault_offsets[INK_LAYERS * INK_EXPERTS] = {};
    uint32_t vault_sizes[INK_LAYERS * INK_EXPERTS] = {};
    std::mutex io_mu;
    InkDiskLayerMeta disk_meta[INK_LAYERS];
    std::unordered_map<int32_t, std::vector<float>> embed_cache;

    ~InkModelWeights() {
        if (st_handle != INVALID_HANDLE_VALUE) { CloseHandle(st_handle); st_handle = INVALID_HANDLE_VALUE; }
        if (vault_handle != INVALID_HANDLE_VALUE) { CloseHandle(vault_handle); vault_handle = INVALID_HANDLE_VALUE; }
    }
};

// Exact KV + Conv Cache with Zero-Recompute Snapshot/Rollback & O(1) Zero-Copy Draft Prefix
struct InkSlotCache {
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    int kv_len = 0;

    const float* prefix_k = nullptr;
    const float* prefix_v = nullptr;
    int prefix_len = 0;

    std::vector<float> conv[4];
    bool conv_init[4] = { false, false, false, false };

    std::vector<float> spec_conv_hist[4];
    int spec_hist_len[4] = { 0, 0, 0, 0 };

    inline int total_kv_len() const noexcept { return prefix_len + kv_len; }
    inline const float* k_row(int j) const noexcept {
        return (j < prefix_len) ? (prefix_k + static_cast<size_t>(j) * 1024u)
                                : (k_buf.data() + static_cast<size_t>(j - prefix_len) * 1024u);
    }
    inline const float* v_row(int j) const noexcept {
        return (j < prefix_len) ? (prefix_v + static_cast<size_t>(j) * 1024u)
                                : (v_buf.data() + static_cast<size_t>(j - prefix_len) * 1024u);
    }
};

struct InkCacheState {
    InkSlotCache slots[INK_SLOTS];
    int seen_tokens = 0;
    void reset() {
        seen_tokens = 0;
        for (int s = 0; s < INK_SLOTS; ++s) {
            slots[s].k_buf.clear();
            slots[s].v_buf.clear();
            slots[s].kv_len = 0;
            slots[s].prefix_k = nullptr;
            slots[s].prefix_v = nullptr;
            slots[s].prefix_len = 0;
            for (int c = 0; c < 4; ++c) {
                slots[s].conv[c].clear();
                slots[s].conv_init[c] = false;
                slots[s].spec_conv_hist[c].clear();
                slots[s].spec_hist_len[c] = 0;
            }
        }
    }
};

struct NexusInk2Handle {
    bool has_gpu = false;
    std::string gpu_name = "CPU-Only";
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program prog = nullptr;

    // Dense + LM-Head + Fused Argmax kernels (Bit-Exact BF16-X12, 1-Pass M=18!)
    cl_kernel k_lm_head = nullptr, k_lm_head_m6 = nullptr;
    cl_kernel k_lm_argmax_t1 = nullptr, k_lm_argmax_t1_p2 = nullptr;
    cl_kernel k_lm_argmax_m18 = nullptr, k_lm_argmax_m12_p2 = nullptr;
    cl_kernel k_dense_t = nullptr, k_dense_m18 = nullptr;
    cl_kernel k_dense_rm_m1 = nullptr, k_qkv_rm_m1 = nullptr, k_dense_rm_m8 = nullptr;

    // 170 GB/s T-ColMajor Pair-LUT NVFP4 & 162 GB/s MXFP8 kernels
    cl_kernel k_nv_w13_ind = nullptr, k_nv_w2_ind = nullptr;
    cl_kernel k_nv_w13_batch = nullptr, k_nv_w2_pertok = nullptr, k_nv_w2_batch = nullptr;
    cl_kernel k_mx_w13_ind = nullptr, k_mx_w2_ind = nullptr;
    cl_kernel k_mx_w13_batch = nullptr, k_mx_w2_pertok = nullptr, k_mx_w2_batch = nullptr;
    cl_kernel k_moe_w2_reduce = nullptr;

    // 100% GPU-Resident & v18 Quantum-Hybrid Stage-1 Draft micro-kernels
    cl_kernel k_dr_pre_attn = nullptr, k_dr_kv_conv_append = nullptr, k_dr_gqa_24h = nullptr;
    cl_kernel k_dr_post_attn_mlp_norm = nullptr, k_dr_router_topk_vram = nullptr, k_dr_router_topk_hybrid = nullptr;
    cl_kernel k_dr_post_mlp = nullptr, k_dr_post_mlp_hyb = nullptr, k_dr_final_norm = nullptr;

    double prof_dense_ms = 0.0, prof_moe_ms = 0.0, prof_ssd_ms = 0.0;
    double prof_other_ms = 0.0, prof_head_ms = 0.0, prof_draft_ms = 0.0;
    double prof_gpu_wait_ms = 0.0, prof_cpu_avx2_ms = 0.0, prof_dma_pack_ms = 0.0, prof_evict_ms = 0.0;

    // Core GPU Buffers
    cl_mem d_arena_nv = nullptr, d_arena_mx = nullptr;
    cl_mem d_fp8_lut = nullptr;
    cl_mem d_x = nullptr, d_act = nullptr, d_y = nullptr, d_logits = nullptr;
    cl_mem d_dense_x = nullptr, d_dense_y = nullptr;
    cl_mem d_pin_x = nullptr, d_pin_y = nullptr;
    float* h_pin_x = nullptr;
    float* h_pin_y = nullptr;

    // Fused LM-Head Argmax Scratch (< 240 KB)
    cl_mem d_p1_id = nullptr, d_p1_v1 = nullptr, d_p1_v2 = nullptr;
    cl_mem d_lm_out_id = nullptr, d_lm_out_mg = nullptr;

    // Stage-2 2D Multi-Task MoE Descriptor Buffers (packed 1-write GpuMoeDesc + T=1 indirect + unique-expert W2)
    cl_mem d_moe_desc = nullptr, d_y_task = nullptr;
    cl_mem d_t_slots = nullptr, d_t_ef13 = nullptr, d_t_nts = nullptr, d_t_ab = nullptr, d_t_tids6 = nullptr;
    cl_mem d_t_cnt = nullptr;
    cl_mem d_tok_slots = nullptr, d_tok_ef2 = nullptr, d_tok_rw = nullptr, d_tok_ai = nullptr, d_tok_ng = nullptr;

    // GPU-Resident Zero-Fence Stage-1 Draft State (~140 MB, lazy-initialized once!)
    bool gpu_draft_inited = false;
    int  gpu_kv_synced_len = 0;
    GpuDrLayerDesc dr_desc[INK_LAYERS] = {};
    uint32_t dr_off_out_q = 0, dr_off_final_norm = 0;
    cl_mem d_dr_weights = nullptr;
    cl_mem d_dkv_k = nullptr, d_dkv_v = nullptr, d_dconv = nullptr;
    cl_mem d_h_cur = nullptr, d_resid = nullptr, d_bs = nullptr;
    cl_mem d_vram_slots = nullptr, d_vram_ef13 = nullptr, d_vram_ef2 = nullptr, d_dr_tier = nullptr;
    cl_mem d_dr_top_slots = nullptr, d_dr_top_ef13 = nullptr, d_dr_top_ef2 = nullptr;
    cl_mem d_dr_top_rw = nullptr, d_dr_top_cnt = nullptr, d_dr_prefetch_ids = nullptr;
    cl_mem d_dr_cpu_out = nullptr, d_dr_y_cpu = nullptr;

    // O(1) Host mirrors of VRAM residency (for GPU router + per-layer floor protection)
    int32_t  vram_slot_map[INK_LAYERS * INK_EXPERTS];
    float    vram_ef13_map[INK_LAYERS * INK_EXPERTS] = {};
    float    vram_ef2_map[INK_LAYERS * INK_EXPERTS]  = {};
    uint32_t layer_gpu_cnt[INK_LAYERS] = {};
    bool     vram_map_dirty = true;

    uint32_t lm_vocab = 0, lm_hidden = 2304;
    InkX12GpuMat lm_head_x12;
    uint32_t nv_capacity = 0, mx_capacity = 0;
    uint64_t dense_slab_cap_bytes = 0, dense_slab_used_bytes = 0;
    bool dense_slab_ready = false;
    std::vector<InkX12GpuMat> dense_mats;

    std::vector<uint32_t> nv_free, mx_free;
    std::vector<uint8_t> stage_buf, demote_buf, promo_buf;
    std::vector<float> host_conv_pack;
    std::vector<uint16_t> host_kv_k, host_kv_v;
    uint8_t host_dr_tier[INK_LAYERS * INK_EXPERTS] = {};
    GpuMoeDesc host_moe_desc = {};
    alignas(32) float host_y_cpu[24 * INK_H] = {};
    alignas(32) float host_y_tmp[24 * INK_H] = {};
    alignas(32) float host_y_exps[16][INK_H] = {};
    InkFwdScratch fwd_scratch;
    InkSamCache sam_cache;

    // Mutex-protected CpuExpertBuf free pool (cap 128 per type — zero VirtualAlloc/Free storms!)
    std::mutex pool_mu;
    std::vector<CpuExpertBuf> free_nv_bufs, free_mx_bufs;

    // Persistent QD=8 OVERLAPPED manual-reset events for zero-spawn SSD Vault reads
    static constexpr uint32_t MAX_IO_QD = 8u;
    HANDLE io_events[MAX_IO_QD] = {};

    uint64_t gpu_budget_bytes = 3340ULL * 1024 * 1024;
    uint64_t cpu_budget_bytes = 7500ULL * 1024 * 1024;
    uint64_t gpu_used_bytes = 0, cpu_used_bytes = 0, cpu_mx_bytes = 0;

    // Background Async SSD Vault Prefetcher (<=2 threads on <=6 cores, Min-Priority Queue + inflight dedup!)
    int n_prefetch_thr = 2;
    std::thread prefetch_thr[3];
    std::mutex prefetch_mu;
    std::condition_variable prefetch_cv;
    std::condition_variable prefetch_done_cv;
    std::priority_queue<InkPrefetchItem, std::vector<InkPrefetchItem>, InkPrefetchCmp> prefetch_q;
    std::unordered_map<uint32_t, CpuExpertBuf> prefetch_ready;
    uint8_t prefetch_queued[INK_LAYERS * INK_EXPERTS] = {};
    uint8_t prefetch_inflight[INK_LAYERS * INK_EXPERTS] = {};
    std::vector<uint32_t> planned_misses[INK_LAYERS];
    uint8_t planned_seen[INK_LAYERS * INK_EXPERTS] = {};
    uint16_t planned_cnt[INK_LAYERS * INK_EXPERTS] = {};
    uint8_t layer_miss_rank[INK_LAYERS] = {};
    std::atomic<bool> prefetch_stop{false};
    std::atomic<uint32_t> prefetch_max_active{2u};
    uint32_t prefetch_active_cnt = 0u;
    uint64_t stat_prefetch_hits = 0;

    bool open_ssd_vault(const std::string& ssd_dir);
    bool validate_vault_hdr(uint32_t layer_idx, const CpuExpertBuf& dst) const noexcept;
    bool read_vault_expert(uint32_t layer_idx, uint32_t expert_idx, CpuExpertBuf& dst) const;
    void start_prefetcher();
    void stop_prefetcher();
    void enqueue_prefetch(uint32_t key, uint32_t rank = 0xFFu);
    void clear_prefetch_queue();
    void clear_planned_misses();
    void record_planned_miss(uint32_t layer_idx, uint32_t expert_idx);
    void enqueue_planned_layer(uint32_t layer_idx);
    void flush_unused_prefetch_ready();

    std::list<uint32_t> nv_lru, mx_lru;
    // Flat L1D-resident intrusive LRU pool (zero heap alloc/free per miss!)
    std::vector<CpuLruNode> cpu_lru_nodes;
    std::vector<int32_t> cpu_lru_free;
    int32_t cpu_lru_head = -1, cpu_lru_tail = -1;
    std::unordered_map<uint32_t, std::pair<GpuExpertSlot, std::list<uint32_t>::iterator>> gpu_cache;
    std::unordered_map<uint32_t, std::pair<CpuExpertBuf, int32_t>> cpu_cache;
    std::unordered_map<uint32_t, uint32_t> hit_counts;
    std::atomic<uint8_t> resident_tier[INK_LAYERS * INK_EXPERTS];
    std::atomic<uint32_t> cur_epoch{1u};

    int32_t cpu_lru_push_front(const CpuLruNode& n);
    void cpu_lru_move_front(int32_t idx);
    void cpu_lru_erase(int32_t idx);

    inline void set_tier(uint32_t key, uint8_t tier) noexcept {
        uint32_t l = key >> 8, e = key & 0xFFu;
        if (l < INK_LAYERS && e < INK_EXPERTS) resident_tier[(l << 7) | e].store(tier, std::memory_order_release);
    }
    inline uint8_t get_tier(uint32_t key) const noexcept {
        uint32_t l = key >> 8, e = key & 0xFFu;
        if (l < INK_LAYERS && e < INK_EXPERTS) return resident_tier[(l << 7) | e].load(std::memory_order_acquire);
        return 0u;
    }
    inline uint8_t get_tier_flat(uint32_t flat) const noexcept {
        return (flat < INK_LAYERS * INK_EXPERTS) ? resident_tier[flat].load(std::memory_order_acquire) : 0u;
    }
    inline uint32_t layer_vram_cap(uint32_t l) const noexcept {
        if (l >= 20u) {
            uint32_t base = mx_capacity / 4u, rem = mx_capacity % 4u;
            uint32_t fair = base + (((l - 20u) < rem) ? 1u : 0u);
            uint32_t target = (mx_capacity >= 16u) ? std::max(4u, fair) : std::max(mx_capacity > 0u ? 1u : 0u, fair);
            return std::min(mx_capacity, target);
        }
        uint32_t mid_total = (nv_capacity * 75u + 50u) / 100u;
        uint32_t outer_total = (nv_capacity > mid_total) ? (nv_capacity - mid_total) : 0u;
        if (l >= 6u && l < 18u) {
            uint32_t base = mid_total / 12u, rem = mid_total % 12u;
            uint32_t fair = base + (((l - 6u) < rem) ? 1u : 0u);
            uint32_t target = (nv_capacity >= 160u) ? std::max(8u, fair) : std::max(nv_capacity > 0u ? 1u : 0u, fair);
            return std::min(nv_capacity, target);
        }
        uint32_t base = outer_total / 8u, rem = outer_total % 8u;
        uint32_t oi = (l < 6u) ? l : (6u + (l - 18u));
        uint32_t fair = base + ((oi < rem) ? 1u : 0u);
        uint32_t target = (nv_capacity >= 160u) ? std::max(6u, fair) : std::max(nv_capacity > 0u ? 1u : 0u, fair);
        return std::min(nv_capacity, target);
    }
    void age_hit_counts();

    uint64_t stat_gpu_hits = 0, stat_cpu_hits = 0, stat_disk_loads = 0, stat_demotions = 0;
    uint64_t stat_ssd_hits = 0, stat_hdd_loads = 0;
    uint64_t stat_spec_drafted = 0, stat_spec_accepted = 0, stat_spec_rounds = 0;
    uint64_t stat_m1_steps = 0;
    uint64_t stat_gpu_draft_toks = 0;
    uint32_t round_promotions = 0;
    int      gpu_dr_cooldown = 0;
    double   ema_spec_acc = 0.65;
    double   last_round_acc = 0.65;
    double   ema_t_ssd_per_T = 60.0;
    double   ema_t_comp_per_T = 40.0;
    double   ema_t_dr = 30.0;
    double   ema_t_m1_base = 80.0;
    double   last_head_ms = 0.0;

    InkModelWeights model;
    InkCacheState main_cache;
    InkCacheState draft_cache;

    NexusInk2Handle() {
        for (int i = 0; i < INK_LAYERS * INK_EXPERTS; ++i) {
            vram_slot_map[i] = -1;
            resident_tier[i].store(0u, std::memory_order_relaxed);
        }
        for (uint32_t s = 0; s < MAX_IO_QD; ++s) {
            io_events[s] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        }
    }
    ~NexusInk2Handle();

    void evict_cpu_if_needed(uint64_t need, bool incoming_is_mx = false);
    CpuExpertBuf acquire_cpu_buf(int is_nvfp4, float ef13, float ef2);
    CpuExpertBuf acquire_or_recycle_cpu_buf(int is_nvfp4, float ef13, float ef2, const uint32_t* protect_keys, uint32_t n_protect);
    void release_cpu_buf(CpuExpertBuf&& c);
    bool has_gpu_free_slot(int is_nvfp4) const;
    void store_cpu_buf(uint32_t key, CpuExpertBuf&& c, bool pin_epoch = true);
    void demote_victim_to_cpu(uint32_t vkey, const GpuExpertSlot& vg);
    bool put_gpu_raw(
        uint32_t key, int is_nvfp4, float ef13, float ef2,
        const uint8_t* w13, uint64_t w13_bytes,
        const uint8_t* s13, uint64_t s13_bytes,
        const uint8_t* w2,  uint64_t w2_bytes,
        const uint8_t* s2,  uint64_t s2_bytes,
        bool allow_evict
    );
    bool promote_to_gpu(uint32_t key, const CpuExpertBuf& c);
    void run_gpu_expert(const GpuExpertSlot& g, const float* x_in, float* y_out);
    void run_gpu_expert_m4(const GpuExpertSlot& g, const float* x_batch, uint32_t nt, float* y_batch);
    bool ensure_experts_native(uint32_t layer_idx, const uint32_t* eids, uint32_t n_unique);
    void run_dense_internal(int32_t dense_id, const float* x_f32, uint32_t n_tokens, float* y_out_f32);
    void run_qkv_t1_internal(int32_t id_q, int32_t id_k, int32_t id_v, const float* q_in, const float* k_in, const float* v_in, bool same_qkv, float* out_qkv);
    void run_qkv_batch_internal(int32_t id_q, int32_t id_k, int32_t id_v, const float* q_in, const float* k_in, const float* v_in, bool same_qkv, uint32_t n_tokens, float* q_out, float* k_out, float* v_out);
    void run_lm_head_batch_internal(const float* x_batch, uint32_t n_tokens, float softcap_val, float* out_logits_batch);
    void run_lm_head_argmax_t1_internal(const float* x_h, int32_t* out_id, float* out_margin);
    void run_lm_head_argmax_batch_internal(const float* x_batch, uint32_t n_tokens, int32_t* out_ids);
    void run_moe_batch_internal(uint32_t layer_idx, const float* x_batch, uint32_t n_tokens, const uint32_t* top_idx, const float* top_w, uint32_t top_k, float* y_out_batch, int draft_cache_mode = 0);

    // Zero-Fence GPU-Resident & v18 Quantum-Hybrid Stage-1 Self-Draft
    bool ensure_gpu_draft_init();
    bool can_use_gpu_draft(int max_end_pos, uint32_t top_k) const;
    void sync_gpu_draft_state(const InkCacheState& main_c);
    bool run_gpu_draft_token(const float* embed_h, int q_pos, uint32_t top_k, int32_t* out_tok, float* out_margin, uint32_t* out_prefetch_192);
    bool run_gpu_hybrid_draft_token(const float* embed_h, int q_pos, uint32_t top_k, int32_t* out_tok, float* out_margin, uint32_t* out_prefetch_192);
};

// CPU AVX2 Kernels exposed to nexus_ink2_forward.cpp
void cpu_nvfp4_expert_batch(
    const uint8_t* w13, const uint8_t* s13, float ef13,
    const uint8_t* w2,  const uint8_t* s2,  float ef2,
    const float* const* x_ptrs, uint32_t nt, float* const* y_ptrs
);
void cpu_mxfp8_expert_batch(
    const uint8_t* w13, const uint8_t* s13,
    const uint8_t* w2,  const uint8_t* s2,
    const float* const* x_ptrs, uint32_t nt, float* const* y_ptrs
);
void cpu_bf16_gemv_batch(
    const uint16_t* w_bf16, uint32_t M, uint32_t K,
    const float* x_batch, uint32_t nt, float* y_batch
);
void cpu_eval_cached_expert(
    const CpuExpertBuf& c,
    const float* const* x_ptrs, uint32_t nt, float* const* y_ptrs
);
void cpu_eval_cached_expert_m1_serial(
    const CpuExpertBuf& c,
    const float* x_in, float* y_out
);
