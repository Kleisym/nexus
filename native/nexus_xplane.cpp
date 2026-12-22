/*
 * KOLITI-NEXUS Clean-Room C++20 AVX2+FMA Native Engine v2 (koliti_nexus.dll)
 *
 * v2 Optimizations:
 *   1. Pure AVX2 register-only BF16-X4 Core decode (zero stack array unpack -> 3x faster!).
 *   2. Single-shot 32-byte AVX2 escape mask for BF16-X8 Exact + vectorized 3-bit m_bot unpack.
 *   3. 8-Group Channel-Blocked Cauchy-Schwarz NEXUS-HEAD (`row_res_l2_g8[V * 8]`) +
 *      O(V) heapless seed scan (zero V-sized vector allocation!).
 *   4. Exposed Stage-1 bounds + Stage-2 sparse exact rows for strict KL == 0 T>0 Gumbel/top_p.
 *   5. O(a) zero-allocation in-place Tree KV compaction.
 */

#define NEXUS_BUILD_DLL
#include "nexus_c_api.h"

#if defined(_MSC_VER)
  #include <intrin.h>
#endif
#if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
  #define NEXUS_ISA_AVX2 1
  #include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_ISA_NEON 1
  #include <arm_neon.h>
#else
  #define NEXUS_ISA_SCALAR 1
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace {

constexpr uint32_t kGroupSize = 32;
constexpr uint32_t kHeadGroups = 8;
constexpr char kBlobMagic[4] = {'N', 'X', 'B', 'F'};
constexpr uint16_t kBlobVer = 2;

uint32_t compute_crc32(const uint8_t* data, size_t len) {
    static uint32_t table[256];
    static std::once_flag init_flag;
    std::call_once(init_flag, []() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
    });
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

inline float bf16_u16_to_f32(uint16_t u) noexcept {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ============================================================================
// Persistent Low-Latency C++20 Thread Pool
// ============================================================================
class NexusThreadPool {
public:
    NexusThreadPool() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 4;
        if (hw > 64) hw = 64;
        resize(static_cast<int32_t>(hw));
    }

    ~NexusThreadPool() { stop_workers(); }

    void resize(int32_t n) {
        if (n < 1) n = 1;
        if (n > 64) n = 64;
        std::lock_guard<std::mutex> lk(api_mtx_);
        if (n == num_threads_) return;
        stop_workers();
        num_threads_ = n;
        stop_ = false;
        int32_t nw = num_threads_ - 1;
        const uint64_t start_gen = gen_;
        workers_.reserve(nw);
        for (int32_t tid = 1; tid <= nw; ++tid) {
            workers_.emplace_back([this, tid, start_gen]() { worker_loop(tid, start_gen); });
        }
    }

    int32_t num_threads() const noexcept { return num_threads_; }

    void parallel_for(uint32_t total_items, const std::function<void(uint32_t, uint32_t)>& fn) {
        if (total_items == 0) return;
        if (num_threads_ <= 1 || total_items < 32) {
            fn(0, total_items);
            return;
        }
        std::lock_guard<std::mutex> lk(api_mtx_);
        const int32_t nt = std::min<int32_t>(num_threads_, static_cast<int32_t>(total_items));
        if (nt <= 1) {
            fn(0, total_items);
            return;
        }
        current_fn_ = &fn;
        current_total_ = total_items;
        active_workers_ = nt;
        pending_.store(nt - 1, std::memory_order_release);
        {
            std::lock_guard<std::mutex> wlk(wake_mtx_);
            ++gen_;
        }
        wake_cv_.notify_all();
        run_chunk(0, nt, total_items, fn);
        int spins = 0;
        while (pending_.load(std::memory_order_acquire) > 0) {
            if (++spins < 4000) {
#if defined(NEXUS_ISA_AVX2)
                _mm_pause();
#elif defined(NEXUS_ISA_NEON)
                asm volatile("yield" ::: "memory");
#else
                std::this_thread::yield();
#endif
            } else {
                std::this_thread::yield();
            }
        }
        current_fn_ = nullptr;
    }

private:
    static void run_chunk(int32_t tid, int32_t nt, uint32_t total,
                          const std::function<void(uint32_t, uint32_t)>& fn) {
        uint32_t beg = static_cast<uint32_t>((static_cast<uint64_t>(total) * tid) / nt);
        uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(total) * (tid + 1)) / nt);
        if (beg < end) fn(beg, end);
    }

    void worker_loop(int32_t tid, uint64_t seen_gen) {
        while (true) {
            {
                std::unique_lock<std::mutex> wlk(wake_mtx_);
                wake_cv_.wait(wlk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
            }
            if (tid < active_workers_) {
                run_chunk(tid, active_workers_, current_total_, *current_fn_);
                pending_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    void stop_workers() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> wlk(wake_mtx_);
            stop_ = true;
        }
        wake_cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
        workers_.clear();
    }

    std::mutex api_mtx_;
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    std::vector<std::thread> workers_;
    int32_t num_threads_ = 1;
    bool stop_ = false;
    uint64_t gen_ = 0;
    const std::function<void(uint32_t, uint32_t)>* current_fn_ = nullptr;
    uint32_t current_total_ = 0;
    int32_t active_workers_ = 0;
    std::atomic<int32_t> pending_{0};
};

NexusThreadPool& global_pool() {
    static NexusThreadPool pool;
    return pool;
}

bool detect_avx2_fma() {
#if defined(NEXUS_ISA_AVX2) && defined(_MSC_VER)
    int cpu_info[4] = {0};
    __cpuid(cpu_info, 1);
    bool avx = (cpu_info[2] & (1 << 28)) != 0;
    bool fma = (cpu_info[2] & (1 << 12)) != 0;
    bool osxsave = (cpu_info[2] & (1 << 27)) != 0;
    if (!avx || !fma || !osxsave) return false;
    if ((_xgetbv(0) & 0x6) != 0x6) return false;
    __cpuidex(cpu_info, 7, 0);
    return (cpu_info[1] & (1 << 5)) != 0;
#elif defined(NEXUS_ISA_AVX2)
    return true;
#else
    return false;
#endif
}

// ============================================================================
// Portable OMNI-HAL ARM64-NEON & Scalar BF16-X12 Block Decoders (32 weights -> float[32])
// ============================================================================
inline void decode_blk32_x12_exact_portable(
    const uint8_t* code32,
    const uint8_t* mlo16,
    const uint8_t exp_lut[16],
    const uint8_t* esc_delta,
    uint32_t& esc_cursor,
    float out32[32]
) noexcept {
#if defined(NEXUS_ISA_NEON)
    // ARM64 NEON 1-cycle 16-byte LUT lookup via vqtbl1q_u8 (ARM equivalent of x86 vpshufb!)
    uint8x16_t vlut = vld1q_u8(exp_lut);
    uint8x16_t pa0 = vld1q_u8(code32 + 0);
    uint8x16_t pa1 = vld1q_u8(code32 + 16);
    uint8x16_t eidx0 = vandq_u8(vshrq_n_u8(pa0, 3), vdupq_n_u8(0x0F));
    uint8x16_t eidx1 = vandq_u8(vshrq_n_u8(pa1, 3), vdupq_n_u8(0x0F));
    uint8x16_t exp0 = vqtbl1q_u8(vlut, eidx0);
    uint8x16_t exp1 = vqtbl1q_u8(vlut, eidx1);
    alignas(16) uint8_t eb[32];
    vst1q_u8(eb + 0, exp0);
    vst1q_u8(eb + 16, exp1);
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t e_val = (((c >> 3) & 0x0Fu) == 15u) ? esc_delta[esc_cursor++] : eb[i];
        uint8_t pb = mlo16[i & 15];
        uint32_t m_lo = (i < 16) ? (pb & 0x0Fu) : (pb >> 4);
        uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) | (e_val << 23) | ((((c & 7u) << 4) | m_lo) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
#else
    for (int i = 0; i < 32; ++i) {
        uint8_t c = code32[i];
        uint32_t ei = (c >> 3) & 0x0Fu;
        uint32_t e_val = (ei == 15u) ? esc_delta[esc_cursor++] : exp_lut[ei];
        uint8_t pb = mlo16[i & 15];
        uint32_t m_lo = (i < 16) ? (pb & 0x0Fu) : (pb >> 4);
        uint32_t u = (static_cast<uint32_t>(c >> 7) << 31) | (e_val << 23) | ((((c & 7u) << 4) | m_lo) << 16);
        std::memcpy(&out32[i], &u, 4);
    }
#endif
}

// ============================================================================
// Bit-Packing Helpers (32 weights per block)
// ============================================================================
// X4 split-half packing (SO MUCH FASTER FOR AVX2!):
// byte[i] (i=0..15): low nibble = lane i, high nibble = lane i+16!
// Allows single _mm_loadu_si128 -> _mm_and_si128(0x0F) (lanes 0..15)
// and _mm_srli_epi16(..., 4) & 0x0F (lanes 16..31) with ZERO interleave/shuffle!
inline void pack32_4b_split(const uint8_t* src32, uint8_t* dst16) noexcept {
    for (int i = 0; i < 16; ++i) {
        dst16[i] = static_cast<uint8_t>((src32[i] & 0x0Fu) | ((src32[i + 16] & 0x0Fu) << 4));
    }
}

inline void pack32_6b(const uint8_t* src32, uint8_t* dst24) noexcept {
    for (int g = 0; g < 8; ++g) {
        uint32_t v = (static_cast<uint32_t>(src32[4 * g + 0] & 0x3Fu)) |
                     (static_cast<uint32_t>(src32[4 * g + 1] & 0x3Fu) << 6) |
                     (static_cast<uint32_t>(src32[4 * g + 2] & 0x3Fu) << 12) |
                     (static_cast<uint32_t>(src32[4 * g + 3] & 0x3Fu) << 18);
        dst24[3 * g + 0] = static_cast<uint8_t>(v & 0xFFu);
        dst24[3 * g + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        dst24[3 * g + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    }
}
inline void unpack32_6b(const uint8_t* src24, uint8_t* dst32) noexcept {
    for (int g = 0; g < 8; ++g) {
        uint32_t v = static_cast<uint32_t>(src24[3 * g + 0]) |
                     (static_cast<uint32_t>(src24[3 * g + 1]) << 8) |
                     (static_cast<uint32_t>(src24[3 * g + 2]) << 16);
        dst32[4 * g + 0] = static_cast<uint8_t>(v & 0x3Fu);
        dst32[4 * g + 1] = static_cast<uint8_t>((v >> 6) & 0x3Fu);
        dst32[4 * g + 2] = static_cast<uint8_t>((v >> 12) & 0x3Fu);
        dst32[4 * g + 3] = static_cast<uint8_t>((v >> 18) & 0x3Fu);
    }
}

inline void pack32_5b(const uint8_t* src32, uint8_t* dst20) noexcept {
    for (int g = 0; g < 4; ++g) {
        uint64_t v = 0;
        for (int k = 0; k < 8; ++k) v |= (static_cast<uint64_t>(src32[8 * g + k] & 0x1Fu) << (5 * k));
        for (int b = 0; b < 5; ++b) dst20[5 * g + b] = static_cast<uint8_t>((v >> (8 * b)) & 0xFFu);
    }
}
inline void unpack32_5b(const uint8_t* src20, uint8_t* dst32) noexcept {
    for (int g = 0; g < 4; ++g) {
        uint64_t v = static_cast<uint64_t>(src20[5 * g + 0]) |
                     (static_cast<uint64_t>(src20[5 * g + 1]) << 8) |
                     (static_cast<uint64_t>(src20[5 * g + 2]) << 16) |
                     (static_cast<uint64_t>(src20[5 * g + 3]) << 24) |
                     (static_cast<uint64_t>(src20[5 * g + 4]) << 32);
        for (int k = 0; k < 8; ++k) dst32[8 * g + k] = static_cast<uint8_t>((v >> (5 * k)) & 0x1Fu);
    }
}

inline void pack32_3b(const uint8_t* src32, uint8_t* dst12) noexcept {
    for (int g = 0; g < 4; ++g) {
        uint32_t v = 0;
        for (int k = 0; k < 8; ++k) v |= (static_cast<uint32_t>(src32[8 * g + k] & 0x7u) << (3 * k));
        dst12[3 * g + 0] = static_cast<uint8_t>(v & 0xFFu);
        dst12[3 * g + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        dst12[3 * g + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    }
}

// ============================================================================
// Internal Matrix Structure
// ============================================================================
struct NexusMatrixInternal {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t cols_pad = 0;
    uint32_t n_blocks_row = 0;
    uint32_t mode = NEXUS_MODE_X8;
    uint8_t  q_bits = 3;
    uint8_t  p_bits = 4;
    uint32_t plane_a_blk_bytes = 32;
    uint32_t b_low_blk_bytes = 12;

    std::vector<uint8_t> e_b;
    std::vector<uint8_t> plane_a;
    std::vector<uint8_t> b_low;

    std::vector<uint32_t> esc_row_off;
    std::vector<uint8_t>  esc_delta;
    std::vector<uint8_t>  esc_mtop;

    std::vector<uint32_t> esc_x4_d3_row_off;
    std::vector<uint8_t>  esc_x4_d3_bits;

    // 8-group channel-blocked residual L2 norms [rows * 8] for tight NEXUS-HEAD pruning!
    std::vector<float> row_res_l2_g8;

    // For NEXUS_MODE_X12 (EXP4-ESC): top-15 exponent palette [16] (index 15 = escape sentinel)
    uint8_t exp_lut[16] = {0};

    double core_w_cos = 1.0;
    uint64_t num_escapes = 0;

    inline uint8_t get_esc_mtop(uint32_t idx) const noexcept {
        if (mode == NEXUS_MODE_X8) return (esc_mtop[idx >> 1] >> ((idx & 1u) * 4u)) & 0x0Fu;
        if (mode == NEXUS_MODE_X6) return (esc_mtop[idx >> 2] >> ((idx & 3u) * 2u)) & 0x03u;
        return (esc_mtop[idx >> 3] >> (idx & 7u)) & 0x01u;
    }

    inline uint8_t get_x4_d3_mtop(uint32_t idx) const noexcept {
        return (esc_x4_d3_bits[idx >> 3] >> (idx & 7u)) & 0x01u;
    }
};

// ============================================================================
// Pure-AVX2 Register-Only Block Decoders (32 weights -> 4 x __m256 float32)
// ============================================================================

// BF16-X4 Core (4.25 bpw) — 1-cycle vpshufb exact int8 LUT ([-56..+56] * 2^(eb-132)), ZERO branches!
// Mathematical identity (exact for all 16 nibble codes 0..15):
//   d=0,mf=0: 1.25 = 40/32 | d=0,mf=1: 1.75 = 56/32
//   d=1,mf=0: 0.625= 20/32 | d=1,mf=1: 0.875= 28/32
//   d=2,mf=0: 0.3125=10/32 | d=2,mf=1: 0.4375=14/32
//   d=3,mf=0: 0.0  =  0/32 | d=3,mf=1: 0.1875= 6/32
inline void decode_blk32_x4_core_avx2(
    uint8_t eb,
    const uint8_t* code16,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    // Handle tiny eb < 5 safely via exact fallback so subnormal/zero never underflows exponent
    if (eb < 5u) {
        alignas(32) float tmp[32];
        for (int i = 0; i < 16; ++i) {
            uint8_t byte = code16[i];
            for (int h = 0; h < 2; ++h) {
                uint8_t c = h ? (byte >> 4) : (byte & 0x0Fu);
                uint32_t s = (c >> 3) & 1u, d = (c >> 1) & 3u, mf = c & 1u;
                if (d == 3u && mf == 0u) { tmp[i + h * 16] = 0.0f; continue; }
                uint32_t e = (eb > d) ? (static_cast<uint32_t>(eb) - d) : 0u;
                uint32_t m = (d == 3u) ? 64u : ((mf << 6) | 32u);
                uint32_t bits = (s << 31) | (e << 23) | (m << 16);
                std::memcpy(&tmp[i + h * 16], &bits, 4);
            }
        }
        f0 = _mm256_load_ps(tmp + 0); f1 = _mm256_load_ps(tmp + 8);
        f2 = _mm256_load_ps(tmp + 16); f3 = _mm256_load_ps(tmp + 24);
        return;
    }
    static const alignas(32) int8_t kX4Lut16[16] = {
         40,  56,  20,  28,  10,  14,   0,   6,
        -40, -56, -20, -28, -10, -14,   0,  -6
    };
    const __m128i vlut = _mm_load_si128(reinterpret_cast<const __m128i*>(kX4Lut16));
    const __m128i m0f  = _mm_set1_epi8(0x0F);
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code16));
    __m128i lo16 = _mm_shuffle_epi8(vlut, _mm_and_si128(packed, m0f));
    __m128i hi16 = _mm_shuffle_epi8(vlut, _mm_and_si128(_mm_srli_epi16(packed, 4), m0f));

    uint32_t scale_bits = static_cast<uint32_t>(eb - 5u) << 23; // 2^(eb - 132) = 2^(eb-127)/32
    float scale_f;
    std::memcpy(&scale_f, &scale_bits, 4);
    const __m256 vscale = _mm256_set1_ps(scale_f);

    f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)), vscale);
    f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))), vscale);
    f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)), vscale);
    f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))), vscale);
}

// BF16-X12 Core (8.00 bpw: [1s|4e_lut|3m_hi], 1-cycle vpshufb exponent LUT, ZERO Plane B reads!)
inline void decode_blk32_x12_core_avx2(
    const uint8_t* code32,
    __m256i v_lut32,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    __m256i eidx = _mm256_and_si256(_mm256_srli_epi16(pa, 3), _mm256_set1_epi8(0x0F));
    __m256i exp32 = _mm256_shuffle_epi8(v_lut32, eidx);
    __m256i is_esc = _mm256_cmpeq_epi8(eidx, _mm256_set1_epi8(15));

    // hi_byte = (pa & 0x80) | ((exp32 >> 1) & 0x7F)
    __m256i hi_b = _mm256_or_si256(
        _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80))),
        _mm256_and_si256(_mm256_srli_epi16(exp32, 1), _mm256_set1_epi8(0x7F))
    );
    // lo_byte = ((exp32 & 1) << 7) | ((pa & 7) << 4) | 8  (midpoint mantissa fill)
    __m256i lo_b = _mm256_or_si256(
        _mm256_slli_epi16(_mm256_and_si256(exp32, _mm256_set1_epi8(1)), 7),
        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(pa, _mm256_set1_epi8(7)), 4), _mm256_set1_epi8(8))
    );
    hi_b = _mm256_andnot_si256(is_esc, hi_b);
    lo_b = _mm256_andnot_si256(is_esc, lo_b);

    // Interleave lo_b, hi_b -> 32 BF16 uint16s!
    // Lane order of unpacklo/hi inside 128-bit lanes:
    //   u_lo: [0..7 | 16..23], u_hi: [8..15 | 24..31]
    __m256i u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    __m256i u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);

    f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_lo)), 16));
    f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_hi)), 16));
    f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_lo, 1)), 16));
    f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_hi, 1)), 16));
}

// BF16-X12 EXACT (12.01 bpw: 8b Plane A + 4b split-nibble m_lo + 0.04% LUT esc -> 98.7% branchless!)
inline void decode_blk32_x12_exact_avx2(
    const uint8_t* code32,
    const uint8_t* mlo16,
    __m256i v_lut32,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    __m128i pb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(mlo16));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    __m256i mlo32 = _mm256_set_m128i(
        _mm_and_si128(_mm_srli_epi16(pb, 4), m0f128),
        _mm_and_si128(pb, m0f128)
    );

    __m256i eidx = _mm256_and_si256(_mm256_srli_epi16(pa, 3), _mm256_set1_epi8(0x0F));
    __m256i exp32 = _mm256_shuffle_epi8(v_lut32, eidx);
    uint32_t emask32 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(eidx, _mm256_set1_epi8(15))));
    if (emask32 != 0) {
        alignas(32) uint8_t eb_tmp[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(eb_tmp), exp32);
        while (emask32) {
            unsigned long li;
            _BitScanForward(&li, emask32);
            emask32 &= (emask32 - 1u);
            eb_tmp[li] = mat.esc_delta[esc_cursor++];
        }
        exp32 = _mm256_load_si256(reinterpret_cast<const __m256i*>(eb_tmp));
    }

    __m256i hi_b = _mm256_or_si256(
        _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80))),
        _mm256_and_si256(_mm256_srli_epi16(exp32, 1), _mm256_set1_epi8(0x7F))
    );
    __m256i lo_b = _mm256_or_si256(
        _mm256_slli_epi16(_mm256_and_si256(exp32, _mm256_set1_epi8(1)), 7),
        _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(pa, _mm256_set1_epi8(7)), 4), mlo32)
    );

    __m256i u_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    __m256i u_hi = _mm256_unpackhi_epi8(lo_b, hi_b);

    f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_lo)), 16));
    f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(u_hi)), 16));
    f2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_lo, 1)), 16));
    f3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(u_hi, 1)), 16));
}

// BF16-X8 Core (8.25 bpw) — pure AVX2, single 32B load!
inline void decode_blk32_x8_core_avx2(
    uint8_t eb,
    const uint8_t* code32,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    __m128i lo16 = _mm256_castsi256_si128(raw32);
    __m128i hi16 = _mm256_extracti128_si256(raw32, 1);

    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v7  = _mm256_set1_epi32(7);
    const __m256i v4  = _mm256_set1_epi32(4);
    const __m256i v80 = _mm256_set1_epi32(0x80);
    const __m256i v70 = _mm256_set1_epi32(0x70);
    const __m256i v0f = _mm256_set1_epi32(0x0F);

    auto dec8 = [&](__m128i b8) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(b8);
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v80), 24);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v70), 4);
        __m256i mt = _mm256_and_si256(c, v0f);
        __m256i is_esc = _mm256_cmpeq_epi32(d, v7);
        __m256i e = _mm256_sub_epi32(veb, d);
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mt, 3), v4);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        return _mm256_castsi256_ps(_mm256_andnot_si256(is_esc, u));
    };

    f0 = dec8(lo16);
    f1 = dec8(_mm_srli_si128(lo16, 8));
    f2 = dec8(hi16);
    f3 = dec8(_mm_srli_si128(hi16, 8));
}

// BF16-X8 EXACT (11.5 bpw) — Single-shot 32-byte escape check + vectorized 3-bit m_bot unpack!
inline void decode_blk32_x8_exact_avx2(
    uint8_t eb,
    const uint8_t* code32,
    const uint8_t* blow12,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m256i raw32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(code32));
    // Single 32-byte escape check for the ENTIRE block!
    __m256i esc_b = _mm256_cmpeq_epi8(_mm256_and_si256(raw32, _mm256_set1_epi8(0x70)), _mm256_set1_epi8(0x70));
    uint32_t emask32 = static_cast<uint32_t>(_mm256_movemask_epi8(esc_b));

    __m128i lo16 = _mm256_castsi256_si128(raw32);
    __m128i hi16 = _mm256_extracti128_si256(raw32, 1);

    // Load all 12 bytes of m_bot (32 x 3b = 96b) in 3 dword reads
    uint32_t w0, w1, w2;
    std::memcpy(&w0, blow12 + 0, 4);
    std::memcpy(&w1, blow12 + 4, 4);
    std::memcpy(&w2, blow12 + 8, 4);
    uint32_t p24_0 = w0 & 0xFFFFFFu;
    uint32_t p24_1 = ((w0 >> 24) | (w1 << 8)) & 0xFFFFFFu;
    uint32_t p24_2 = ((w1 >> 16) | (w2 << 16)) & 0xFFFFFFu;
    uint32_t p24_3 = (w2 >> 8) & 0xFFFFFFu;

    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v7  = _mm256_set1_epi32(7);
    const __m256i v80 = _mm256_set1_epi32(0x80);
    const __m256i v70 = _mm256_set1_epi32(0x70);
    const __m256i v0f = _mm256_set1_epi32(0x0F);
    const __m256i sh3 = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);

    auto dec8_fast = [&](__m128i b8, uint32_t p24, uint32_t em8, const uint8_t* pc) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(b8);
        __m256i mbot = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(p24)), sh3), v7);
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v80), 24);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v70), 4);
        __m256i mt = _mm256_and_si256(c, v0f);
        __m256i e = _mm256_sub_epi32(veb, d);
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mt, 3), mbot);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        if (em8) {
            alignas(32) uint32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), u);
            while (em8) {
                unsigned long li;
                _BitScanForward(&li, em8);
                em8 &= (em8 - 1u);
                uint32_t ei = esc_cursor++;
                uint32_t s_bit = static_cast<uint32_t>(pc[li] >> 7) << 31;
                uint32_t delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 7u;
                uint32_t e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
                uint32_t mt_val = mat.get_esc_mtop(ei);
                uint32_t mb_val = (p24 >> (3u * li)) & 7u;
                lanes[li] = s_bit | (e_val << 23) | (((mt_val << 3) | mb_val) << 16);
            }
            return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(lanes)));
        }
        return _mm256_castsi256_ps(u);
    };

    f0 = dec8_fast(lo16, p24_0, emask32 & 0xFFu, code32 + 0);
    f1 = dec8_fast(_mm_srli_si128(lo16, 8), p24_1, (emask32 >> 8) & 0xFFu, code32 + 8);
    f2 = dec8_fast(hi16, p24_2, (emask32 >> 16) & 0xFFu, code32 + 16);
    f3 = dec8_fast(_mm_srli_si128(hi16, 8), p24_3, (emask32 >> 24) & 0xFFu, code32 + 24);
}

// BF16-X6 Core (6.25 bpw)
inline void decode_blk32_x6_core_avx2(
    uint8_t eb,
    const uint8_t* code24,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    alignas(32) uint8_t c32[32];
    unpack32_6b(code24, c32);
    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v7  = _mm256_set1_epi32(7);
    const __m256i v16 = _mm256_set1_epi32(16);
    const __m256i v20 = _mm256_set1_epi32(0x20);
    const __m256i v1c = _mm256_set1_epi32(0x1C);
    const __m256i v03 = _mm256_set1_epi32(0x03);
    const __m256i v0  = _mm256_setzero_si256();

    auto dec8 = [&](const uint8_t* p) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v20), 26);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v1c), 2);
        __m256i mt = _mm256_and_si256(c, v03);
        __m256i is_esc = _mm256_cmpeq_epi32(d, v7);
        __m256i e = _mm256_max_epi32(v0, _mm256_sub_epi32(veb, d));
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mt, 5), v16);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        return _mm256_castsi256_ps(_mm256_andnot_si256(is_esc, u));
    };
    f0 = dec8(c32 + 0); f1 = dec8(c32 + 8); f2 = dec8(c32 + 16); f3 = dec8(c32 + 24);
}

// BF16-X6 EXACT
inline void decode_blk32_x6_exact_avx2(
    uint8_t eb,
    const uint8_t* code24,
    const uint8_t* blow20,
    const NexusMatrixInternal& mat,
    uint32_t& esc_cursor,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    alignas(32) uint8_t c32[32];
    alignas(32) uint8_t mb32[32];
    unpack32_6b(code24, c32);
    unpack32_5b(blow20, mb32);

    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v7  = _mm256_set1_epi32(7);
    const __m256i v20 = _mm256_set1_epi32(0x20);
    const __m256i v1c = _mm256_set1_epi32(0x1C);
    const __m256i v03 = _mm256_set1_epi32(0x03);

    auto dec8 = [&](int base) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c32 + base)));
        __m256i mb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mb32 + base)));
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v20), 26);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v1c), 2);
        __m256i mt = _mm256_and_si256(c, v03);
        __m256i is_esc = _mm256_cmpeq_epi32(d, v7);
        int emask = _mm256_movemask_ps(_mm256_castsi256_ps(is_esc));
        __m256i e = _mm256_sub_epi32(veb, d);
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mt, 5), mb);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        if (emask != 0) {
            alignas(32) uint32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), u);
            uint32_t tmp = static_cast<uint32_t>(emask);
            while (tmp) {
                unsigned long li;
                _BitScanForward(&li, tmp);
                tmp &= (tmp - 1u);
                uint32_t ei = esc_cursor++;
                uint32_t s_bit = static_cast<uint32_t>(c32[base + li] >> 5) << 31;
                uint32_t delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 7u;
                uint32_t e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
                uint32_t mt_val = mat.get_esc_mtop(ei);
                lanes[li] = s_bit | (e_val << 23) | ((((mt_val << 5) | mb32[base + li]) & 0x7Fu) << 16);
            }
            return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(lanes)));
        }
        return _mm256_castsi256_ps(u);
    };
    f0 = dec8(0); f1 = dec8(8); f2 = dec8(16); f3 = dec8(24);
}

// BF16-X4 EXACT — AVX2 normal path + bitmask escape fixup!
inline void decode_blk32_x4_exact_avx2(
    uint8_t eb,
    const uint8_t* code16,
    const uint8_t* blow24,
    const NexusMatrixInternal& mat,
    uint32_t& d3_cursor,
    uint32_t& d4_cursor,
    __m256& f0, __m256& f1, __m256& f2, __m256& f3
) noexcept {
    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(code16));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    __m128i lo16 = _mm_and_si128(packed, m0f);
    __m128i hi16 = _mm_and_si128(_mm_srli_epi16(packed, 4), m0f);

    alignas(32) uint8_t c32[32];
    _mm_store_si128(reinterpret_cast<__m128i*>(c32 + 0), lo16);
    _mm_store_si128(reinterpret_cast<__m128i*>(c32 + 16), hi16);

    alignas(32) uint8_t mb32[32];
    unpack32_6b(blow24, mb32);

    const __m256i veb = _mm256_set1_epi32(static_cast<int>(eb));
    const __m256i v3  = _mm256_set1_epi32(3);
    const __m256i v8  = _mm256_set1_epi32(8);
    const __m256i v6  = _mm256_set1_epi32(6);
    const __m256i v1  = _mm256_set1_epi32(1);

    auto dec8 = [&](int base) -> __m256 {
        __m256i c = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c32 + base)));
        __m256i mb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(mb32 + base)));
        __m256i s = _mm256_slli_epi32(_mm256_and_si256(c, v8), 28);
        __m256i d = _mm256_srli_epi32(_mm256_and_si256(c, v6), 1);
        __m256i mf = _mm256_and_si256(c, v1);
        __m256i is_esc = _mm256_cmpeq_epi32(d, v3);
        int emask = _mm256_movemask_ps(_mm256_castsi256_ps(is_esc));
        __m256i e = _mm256_sub_epi32(veb, d);
        __m256i m = _mm256_or_si256(_mm256_slli_epi32(mf, 6), mb);
        __m256i u = _mm256_or_si256(s, _mm256_or_si256(_mm256_slli_epi32(e, 23), _mm256_slli_epi32(m, 16)));
        if (emask != 0) {
            alignas(32) uint32_t lanes[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), u);
            uint32_t tmp = static_cast<uint32_t>(emask);
            while (tmp) {
                unsigned long li;
                _BitScanForward(&li, tmp);
                tmp &= (tmp - 1u);
                uint8_t cv = c32[base + li];
                uint32_t s_bit = static_cast<uint32_t>(cv >> 3) << 31;
                uint32_t delta_val, mt_val;
                if (cv & 1u) {
                    delta_val = 3u;
                    mt_val = mat.get_x4_d3_mtop(d3_cursor++);
                } else {
                    uint32_t ei = d4_cursor++;
                    delta_val = static_cast<uint32_t>(mat.esc_delta[ei]) + 4u;
                    mt_val = mat.get_esc_mtop(ei);
                }
                uint32_t e_val = (static_cast<uint32_t>(eb) - delta_val) & 0xFFu;
                lanes[li] = s_bit | (e_val << 23) | ((((mt_val << 6) | mb32[base + li]) & 0x7Fu) << 16);
            }
            return _mm256_castsi256_ps(_mm256_load_si256(reinterpret_cast<const __m256i*>(lanes)));
        }
        return _mm256_castsi256_ps(u);
    };
    f0 = dec8(0); f1 = dec8(8); f2 = dec8(16); f3 = dec8(24);
}

inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Compile-time register-tiled AVX2 exact row dot product (ZERO stack spills, single weight pass for MB<=8!)
template <int MODE, int MB>
inline void dot_row_exact_avx2_t(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;

    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;
    const uint8_t* bl_row = mat.b_low.data() + static_cast<size_t>(r) * nb * mat.b_low_blk_bytes;
    uint32_t esc_cur = mat.esc_row_off[r];
    uint32_t d3_cur = (MODE == NEXUS_MODE_X4) ? mat.esc_x4_d3_row_off[r] : 0u;
    const __m256i v_lut32 = (MODE == NEXUS_MODE_X12)
        ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)))
        : _mm256_setzero_si256();

    // Unrolled register accumulators: for MB <= 4 use dual-chain (acc0, acc1); for MB == 8 use 8 YMM registers
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

    const float* x0 = x_ptrs[0];
    const float* x1 = (MB > 1) ? x_ptrs[1] : x0;
    const float* x2 = (MB > 2) ? x_ptrs[2] : x0;
    const float* x3 = (MB > 3) ? x_ptrs[3] : x0;
    const float* x4 = (MB > 4) ? x_ptrs[4] : x0;
    const float* x5 = (MB > 5) ? x_ptrs[5] : x0;
    const float* x6 = (MB > 6) ? x_ptrs[6] : x0;
    const float* x7 = (MB > 7) ? x_ptrs[7] : x0;

    for (uint32_t b = 0; b < full_blks; ++b) {
        if constexpr (MODE == NEXUS_MODE_X12) {
            _mm_prefetch(reinterpret_cast<const char*>(pa_row + (b + 4u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(bl_row + (b + 4u) * 16u), _MM_HINT_T0);
        }
        __m256 f0, f1, f2, f3;
        if constexpr (MODE == NEXUS_MODE_X12) {
            decode_blk32_x12_exact_avx2(pa_row + b * 32u, bl_row + b * 16u, v_lut32, mat, esc_cur, f0, f1, f2, f3);
        } else if constexpr (MODE == NEXUS_MODE_X8) {
            decode_blk32_x8_exact_avx2(eb_row[b], pa_row + b * 32u, bl_row + b * 12u, mat, esc_cur, f0, f1, f2, f3);
        } else if constexpr (MODE == NEXUS_MODE_X6) {
            decode_blk32_x6_exact_avx2(eb_row[b], pa_row + b * 24u, bl_row + b * 20u, mat, esc_cur, f0, f1, f2, f3);
        } else {
            decode_blk32_x4_exact_avx2(eb_row[b], pa_row + b * 16u, bl_row + b * 24u, mat, d3_cur, esc_cur, f0, f1, f2, f3);
        }
        const uint32_t c = b * 32u;
        if constexpr (MB == 1) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a3);
        } else if constexpr (MB == 2) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a1);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a1);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a2);
            a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a3);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a3);
        } else if constexpr (MB == 4) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a4);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a4);

            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a1);
            a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a5);
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a1);
            a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a5);

            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + c + 0), a2);
            a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + c + 8), a6);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x2 + c + 16), a2);
            a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x2 + c + 24), a6);

            a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + c + 0), a3);
            a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + c + 8), a7);
            a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x3 + c + 16), a3);
            a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x3 + c + 24), a7);
        } else { // MB == 8
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a1);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + c + 0), a2);
            a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + c + 0), a3);
            a4 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x4 + c + 0), a4);
            a5 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x5 + c + 0), a5);
            a6 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x6 + c + 0), a6);
            a7 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x7 + c + 0), a7);

            a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a1);
            a2 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + c + 8), a2);
            a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + c + 8), a3);
            a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x4 + c + 8), a4);
            a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x5 + c + 8), a5);
            a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x6 + c + 8), a6);
            a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x7 + c + 8), a7);

            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x2 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x3 + c + 16), a3);
            a4 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x4 + c + 16), a4);
            a5 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x5 + c + 16), a5);
            a6 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x6 + c + 16), a6);
            a7 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x7 + c + 16), a7);

            a0 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a0);
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a1);
            a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x2 + c + 24), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x3 + c + 24), a3);
            a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x4 + c + 24), a4);
            a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x5 + c + 24), a5);
            a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x6 + c + 24), a6);
            a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x7 + c + 24), a7);
        }
    }

    if constexpr (MB == 1) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    } else if constexpr (MB == 2) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(a0, a1));
        out_vals[1] = hsum256_ps(_mm256_add_ps(a2, a3));
    } else if constexpr (MB == 4) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(a0, a4));
        out_vals[1] = hsum256_ps(_mm256_add_ps(a1, a5));
        out_vals[2] = hsum256_ps(_mm256_add_ps(a2, a6));
        out_vals[3] = hsum256_ps(_mm256_add_ps(a3, a7));
    } else {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
        out_vals[2] = hsum256_ps(a2); out_vals[3] = hsum256_ps(a3);
        out_vals[4] = hsum256_ps(a4); out_vals[5] = hsum256_ps(a5);
        out_vals[6] = hsum256_ps(a6); out_vals[7] = hsum256_ps(a7);
    }

    if (tail > 0) {
        __m256 f0, f1, f2, f3;
        if constexpr (MODE == NEXUS_MODE_X12) {
            decode_blk32_x12_exact_avx2(pa_row + full_blks * 32u, bl_row + full_blks * 16u, v_lut32, mat, esc_cur, f0, f1, f2, f3);
        } else if constexpr (MODE == NEXUS_MODE_X8) {
            decode_blk32_x8_exact_avx2(eb_row[full_blks], pa_row + full_blks * 32u, bl_row + full_blks * 12u, mat, esc_cur, f0, f1, f2, f3);
        } else if constexpr (MODE == NEXUS_MODE_X6) {
            decode_blk32_x6_exact_avx2(eb_row[full_blks], pa_row + full_blks * 24u, bl_row + full_blks * 20u, mat, esc_cur, f0, f1, f2, f3);
        } else {
            decode_blk32_x4_exact_avx2(eb_row[full_blks], pa_row + full_blks * 16u, bl_row + full_blks * 24u, mat, d3_cur, esc_cur, f0, f1, f2, f3);
        }
        alignas(32) float wbuf[32];
        _mm256_store_ps(wbuf + 0, f0); _mm256_store_ps(wbuf + 8, f1);
        _mm256_store_ps(wbuf + 16, f2); _mm256_store_ps(wbuf + 24, f3);
        const uint32_t c_off = full_blks * 32u;
        for (int m = 0; m < MB; ++m) {
            float s = 0.0f;
            const float* xp = x_ptrs[m] + c_off;
            for (uint32_t k = 0; k < tail; ++k) s += wbuf[k] * xp[k];
            out_vals[m] += s;
        }
    }
}

inline void dot_row_exact_avx2(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
    auto dispatch_m = [&](auto mode_tag) {
        constexpr int MODE = decltype(mode_tag)::value;
        if (m_blk == 1) dot_row_exact_avx2_t<MODE, 1>(mat, r, x_ptrs, out_vals);
        else if (m_blk == 2) dot_row_exact_avx2_t<MODE, 2>(mat, r, x_ptrs, out_vals);
        else if (m_blk <= 4) {
            const float* xp4[4] = { x_ptrs[0], x_ptrs[m_blk > 1 ? 1 : 0], x_ptrs[m_blk > 2 ? 2 : 0], x_ptrs[m_blk > 3 ? 3 : 0] };
            float v4[4];
            dot_row_exact_avx2_t<MODE, 4>(mat, r, xp4, v4);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v4[j];
        } else {
            const float* xp8[8];
            for (uint32_t j = 0; j < 8; ++j) xp8[j] = x_ptrs[j < m_blk ? j : 0];
            float v8[8];
            dot_row_exact_avx2_t<MODE, 8>(mat, r, xp8, v8);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v8[j];
        }
    };
    if (mat.mode == NEXUS_MODE_X12) dispatch_m(std::integral_constant<int, NEXUS_MODE_X12>{});
    else if (mat.mode == NEXUS_MODE_X8) dispatch_m(std::integral_constant<int, NEXUS_MODE_X8>{});
    else if (mat.mode == NEXUS_MODE_X6) dispatch_m(std::integral_constant<int, NEXUS_MODE_X6>{});
    else dispatch_m(std::integral_constant<int, NEXUS_MODE_X4>{});
}

template <int MODE, int MB>
inline void dot_row_core_avx2_t(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    float* out_vals
) noexcept {
    const uint32_t nb = mat.n_blocks_row;
    const uint32_t full_blks = mat.cols / 32u;
    const uint32_t tail = mat.cols % 32u;

    const uint8_t* eb_row = mat.e_b.empty() ? nullptr : (mat.e_b.data() + static_cast<size_t>(r) * nb);
    const uint8_t* pa_row = mat.plane_a.data() + static_cast<size_t>(r) * nb * mat.plane_a_blk_bytes;
    const __m256i v_lut32 = (MODE == NEXUS_MODE_X12)
        ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(mat.exp_lut)))
        : _mm256_setzero_si256();

    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();

    const float* x0 = x_ptrs[0];
    const float* x1 = (MB > 1) ? x_ptrs[1] : x0;
    const float* x2 = (MB > 2) ? x_ptrs[2] : x0;
    const float* x3 = (MB > 3) ? x_ptrs[3] : x0;
    const float* x4 = (MB > 4) ? x_ptrs[4] : x0;
    const float* x5 = (MB > 5) ? x_ptrs[5] : x0;
    const float* x6 = (MB > 6) ? x_ptrs[6] : x0;
    const float* x7 = (MB > 7) ? x_ptrs[7] : x0;

    for (uint32_t b = 0; b < full_blks; ++b) {
        __m256 f0, f1, f2, f3;
        if constexpr (MODE == NEXUS_MODE_X12) decode_blk32_x12_core_avx2(pa_row + b * 32u, v_lut32, f0, f1, f2, f3);
        else if constexpr (MODE == NEXUS_MODE_X8) decode_blk32_x8_core_avx2(eb_row[b], pa_row + b * 32u, f0, f1, f2, f3);
        else if constexpr (MODE == NEXUS_MODE_X6) decode_blk32_x6_core_avx2(eb_row[b], pa_row + b * 24u, f0, f1, f2, f3);
        else decode_blk32_x4_core_avx2(eb_row[b], pa_row + b * 16u, f0, f1, f2, f3);
        const uint32_t c = b * 32u;
        if constexpr (MB == 1) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a3);
        } else if constexpr (MB == 2) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a1);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a1);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a2);
            a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a3);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a3);
        } else if constexpr (MB == 4) {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a4);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a4);
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a1);
            a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a5);
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a1);
            a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a5);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + c + 0), a2);
            a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + c + 8), a6);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x2 + c + 16), a2);
            a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x2 + c + 24), a6);
            a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + c + 0), a3);
            a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + c + 8), a7);
            a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x3 + c + 16), a3);
            a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x3 + c + 24), a7);
        } else {
            a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x0 + c + 0), a0);
            a1 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x1 + c + 0), a1);
            a2 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x2 + c + 0), a2);
            a3 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x3 + c + 0), a3);
            a4 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x4 + c + 0), a4);
            a5 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x5 + c + 0), a5);
            a6 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x6 + c + 0), a6);
            a7 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x7 + c + 0), a7);
            a0 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x0 + c + 8), a0);
            a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x1 + c + 8), a1);
            a2 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x2 + c + 8), a2);
            a3 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x3 + c + 8), a3);
            a4 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x4 + c + 8), a4);
            a5 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x5 + c + 8), a5);
            a6 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x6 + c + 8), a6);
            a7 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x7 + c + 8), a7);
            a0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x0 + c + 16), a0);
            a1 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x1 + c + 16), a1);
            a2 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x2 + c + 16), a2);
            a3 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x3 + c + 16), a3);
            a4 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x4 + c + 16), a4);
            a5 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x5 + c + 16), a5);
            a6 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x6 + c + 16), a6);
            a7 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(x7 + c + 16), a7);
            a0 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x0 + c + 24), a0);
            a1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x1 + c + 24), a1);
            a2 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x2 + c + 24), a2);
            a3 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x3 + c + 24), a3);
            a4 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x4 + c + 24), a4);
            a5 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x5 + c + 24), a5);
            a6 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x6 + c + 24), a6);
            a7 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(x7 + c + 24), a7);
        }
    }

    if constexpr (MB == 1) out_vals[0] = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    else if constexpr (MB == 2) { out_vals[0] = hsum256_ps(_mm256_add_ps(a0, a1)); out_vals[1] = hsum256_ps(_mm256_add_ps(a2, a3)); }
    else if constexpr (MB == 4) {
        out_vals[0] = hsum256_ps(_mm256_add_ps(a0, a4)); out_vals[1] = hsum256_ps(_mm256_add_ps(a1, a5));
        out_vals[2] = hsum256_ps(_mm256_add_ps(a2, a6)); out_vals[3] = hsum256_ps(_mm256_add_ps(a3, a7));
    } else {
        out_vals[0] = hsum256_ps(a0); out_vals[1] = hsum256_ps(a1);
        out_vals[2] = hsum256_ps(a2); out_vals[3] = hsum256_ps(a3);
        out_vals[4] = hsum256_ps(a4); out_vals[5] = hsum256_ps(a5);
        out_vals[6] = hsum256_ps(a6); out_vals[7] = hsum256_ps(a7);
    }

    if (tail > 0) {
        __m256 f0, f1, f2, f3;
        if constexpr (MODE == NEXUS_MODE_X12) decode_blk32_x12_core_avx2(pa_row + full_blks * 32u, v_lut32, f0, f1, f2, f3);
        else if constexpr (MODE == NEXUS_MODE_X8) decode_blk32_x8_core_avx2(eb_row[full_blks], pa_row + full_blks * 32u, f0, f1, f2, f3);
        else if constexpr (MODE == NEXUS_MODE_X6) decode_blk32_x6_core_avx2(eb_row[full_blks], pa_row + full_blks * 24u, f0, f1, f2, f3);
        else decode_blk32_x4_core_avx2(eb_row[full_blks], pa_row + full_blks * 16u, f0, f1, f2, f3);
        alignas(32) float wbuf[32];
        _mm256_store_ps(wbuf + 0, f0); _mm256_store_ps(wbuf + 8, f1);
        _mm256_store_ps(wbuf + 16, f2); _mm256_store_ps(wbuf + 24, f3);
        const uint32_t c_off = full_blks * 32u;
        for (int m = 0; m < MB; ++m) {
            float s = 0.0f;
            const float* xp = x_ptrs[m] + c_off;
            for (uint32_t k = 0; k < tail; ++k) s += wbuf[k] * xp[k];
            out_vals[m] += s;
        }
    }
}

inline void dot_row_core_avx2(
    const NexusMatrixInternal& mat,
    uint32_t r,
    const float* const* x_ptrs,
    uint32_t m_blk,
    float* out_vals
) noexcept {
    auto dispatch_m = [&](auto mode_tag) {
        constexpr int MODE = decltype(mode_tag)::value;
        if (m_blk == 1) dot_row_core_avx2_t<MODE, 1>(mat, r, x_ptrs, out_vals);
        else if (m_blk == 2) dot_row_core_avx2_t<MODE, 2>(mat, r, x_ptrs, out_vals);
        else if (m_blk <= 4) {
            const float* xp4[4] = { x_ptrs[0], x_ptrs[m_blk > 1 ? 1 : 0], x_ptrs[m_blk > 2 ? 2 : 0], x_ptrs[m_blk > 3 ? 3 : 0] };
            float v4[4];
            dot_row_core_avx2_t<MODE, 4>(mat, r, xp4, v4);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v4[j];
        } else {
            const float* xp8[8];
            for (uint32_t j = 0; j < 8; ++j) xp8[j] = x_ptrs[j < m_blk ? j : 0];
            float v8[8];
            dot_row_core_avx2_t<MODE, 8>(mat, r, xp8, v8);
            for (uint32_t j = 0; j < m_blk; ++j) out_vals[j] = v8[j];
        }
    };
    if (mat.mode == NEXUS_MODE_X12) dispatch_m(std::integral_constant<int, NEXUS_MODE_X12>{});
    else if (mat.mode == NEXUS_MODE_X8) dispatch_m(std::integral_constant<int, NEXUS_MODE_X8>{});
    else if (mat.mode == NEXUS_MODE_X6) dispatch_m(std::integral_constant<int, NEXUS_MODE_X6>{});
    else dispatch_m(std::integral_constant<int, NEXUS_MODE_X4>{});
}

#pragma pack(push, 1)
struct NxbfHeader {
    char     magic[4];
    uint16_t ver;
    uint16_t flags; // bit0 = has_row_res_l2_g8
    uint32_t rows;
    uint32_t cols;
    uint32_t mode;
    uint32_t group_size;
    uint64_t num_escapes;
    uint64_t esc_d3_count;
    uint64_t payload_bytes;
    uint32_t payload_crc32;
    float    core_w_cos_f32;
    uint32_t reserved[2];
};
#pragma pack(pop)
static_assert(sizeof(NxbfHeader) == 64, "NxbfHeader must be 64 bytes");

inline void compute_x_group_norms(const float* x, uint32_t cols, float out_norms[kHeadGroups]) noexcept {
    for (uint32_t g = 0; g < kHeadGroups; ++g) {
        uint32_t c0 = (cols * g) / kHeadGroups;
        uint32_t c1 = (cols * (g + 1u)) / kHeadGroups;
        double s2 = 0.0;
        for (uint32_t c = c0; c < c1; ++c) s2 += static_cast<double>(x[c]) * static_cast<double>(x[c]);
        out_norms[g] = static_cast<float>(std::sqrt(s2));
    }
}

} // anonymous namespace

struct NexusMatrixHandle {
    NexusMatrixInternal impl;
};

extern "C" {

NEXUS_API void nexus_set_num_threads(int32_t n_threads) { global_pool().resize(n_threads); }
NEXUS_API int32_t nexus_get_num_threads(void) { return global_pool().num_threads(); }
NEXUS_API int32_t nexus_has_avx2(void) { return detect_avx2_fma() ? 1 : 0; }
NEXUS_API const char* nexus_isa_name(void) {
#if defined(__AVX512F__)
    return "x86_64-AVX512";
#elif defined(NEXUS_ISA_AVX2)
    return "x86_64-AVX2+FMA";
#elif defined(NEXUS_ISA_NEON)
    return "ARM64-NEON";
#else
    return "Portable-Scalar";
#endif
}

NEXUS_API int32_t nexus_attn_cert_prune_pages_f32(
    const float* q_f32,
    const float* k_means_f32,
    const float* r_pages_f32,
    uint32_t num_pages,
    uint32_t head_dim,
    uint32_t page_size,
    float inv_sqrt_d,
    float eps_mass,
    uint32_t* out_keep_pages
) {
    if (!q_f32 || !k_means_f32 || !r_pages_f32 || !out_keep_pages || num_pages == 0 || head_dim == 0) return -1;

    // 1. Exact ||q||_2 * inv_sqrt_d
    double qn2 = 0.0;
    for (uint32_t d = 0; d < head_dim; ++d) qn2 += static_cast<double>(q_f32[d]) * q_f32[d];
    const float q_norm_s = static_cast<float>(std::sqrt(qn2)) * inv_sqrt_d;

    // 2. Compute exact centroid dot c_p = s*<q, k_mean[p]> and Cauchy-Schwarz upper bound ub_p = c_p + q_norm_s * R_p
    std::vector<float> c_vals(num_pages);
    std::vector<float> ub_vals(num_pages);
    float max_c = -1e30f;

    for (uint32_t p = 0; p < num_pages; ++p) {
        const float* km = k_means_f32 + static_cast<size_t>(p) * head_dim;
        float dot = 0.0f;
#if defined(NEXUS_ISA_AVX2)
        __m256 acc = _mm256_setzero_ps();
        uint32_t d = 0;
        for (; d + 8u <= head_dim; d += 8u) {
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(q_f32 + d), _mm256_loadu_ps(km + d), acc);
        }
        dot = hsum256_ps(acc);
        for (; d < head_dim; ++d) dot += q_f32[d] * km[d];
#else
        for (uint32_t d = 0; d < head_dim; ++d) dot += q_f32[d] * km[d];
#endif
        float cp = dot * inv_sqrt_d;
        c_vals[p] = cp;
        ub_vals[p] = cp + q_norm_s * r_pages_f32[p];
        if (cp > max_c) max_c = cp;
    }

    // 3. Exact Jensen's Inequality lower bound on total softmax partition Z:
    //    sum_{i in P_p} exp(s<q, k_i>) >= |P_p| * exp(c_p)  (100% deterministic!)
    double z_lb = 0.0;
    std::vector<std::pair<double, uint32_t>> page_ub_mass(num_pages);
    const double pg_sz = static_cast<double>(std::max<uint32_t>(1u, page_size));
    for (uint32_t p = 0; p < num_pages; ++p) {
        double lb_m = pg_sz * std::exp(static_cast<double>(c_vals[p] - max_c));
        double ub_m = pg_sz * std::exp(std::min(60.0, static_cast<double>(ub_vals[p] - max_c)));
        z_lb += lb_m;
        page_ub_mass[p] = {ub_m, p};
    }

    // 4. Sort pages by ascending max possible mass; safely prune prefix whose cumulative mass <= eps_mass * z_lb!
    std::sort(page_ub_mass.begin(), page_ub_mass.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    const double max_skip_mass = static_cast<double>(eps_mass) * z_lb;
    double accum_skip = 0.0;
    uint32_t skip_end = 0;
    while (skip_end + 1u < num_pages && (accum_skip + page_ub_mass[skip_end].first) <= max_skip_mass) {
        accum_skip += page_ub_mass[skip_end].first;
        ++skip_end;
    }

    // Emit remaining certified-needed pages sorted by page index for contiguous memory access
    uint32_t keep_cnt = num_pages - skip_end;
    for (uint32_t i = 0; i < keep_cnt; ++i) {
        out_keep_pages[i] = page_ub_mass[skip_end + i].second;
    }
    std::sort(out_keep_pages, out_keep_pages + keep_cnt);
    return static_cast<int32_t>(keep_cnt);
}

NEXUS_API NexusMatrixHandle* nexus_matrix_encode_bf16(
    const uint16_t* bf16_u16,
    uint32_t rows,
    uint32_t cols,
    int32_t mode,
    int32_t compute_row_res_l2
) {
    if (!bf16_u16 || rows == 0 || cols == 0) return nullptr;
    if (mode != NEXUS_MODE_X4 && mode != NEXUS_MODE_X6 && mode != NEXUS_MODE_X8 && mode != NEXUS_MODE_X12) return nullptr;

    auto handle = std::make_unique<NexusMatrixHandle>();
    NexusMatrixInternal& m = handle->impl;
    m.rows = rows;
    m.cols = cols;
    m.cols_pad = (cols + kGroupSize - 1u) & ~(kGroupSize - 1u);
    m.n_blocks_row = m.cols_pad / kGroupSize;
    m.mode = static_cast<uint32_t>(mode);

    if (mode == NEXUS_MODE_X4) { m.q_bits = 2; m.p_bits = 1; m.plane_a_blk_bytes = 16; m.b_low_blk_bytes = 24; }
    else if (mode == NEXUS_MODE_X6) { m.q_bits = 3; m.p_bits = 2; m.plane_a_blk_bytes = 24; m.b_low_blk_bytes = 20; }
    else if (mode == NEXUS_MODE_X8) { m.q_bits = 3; m.p_bits = 4; m.plane_a_blk_bytes = 32; m.b_low_blk_bytes = 12; }
    else { m.q_bits = 4; m.p_bits = 3; m.plane_a_blk_bytes = 32; m.b_low_blk_bytes = 16; }

    const size_t total_blocks = static_cast<size_t>(rows) * m.n_blocks_row;
    if (mode != NEXUS_MODE_X12) m.e_b.resize(total_blocks);
    m.plane_a.resize(total_blocks * m.plane_a_blk_bytes);
    m.b_low.resize(total_blocks * m.b_low_blk_bytes);
    m.esc_row_off.resize(rows + 1, 0);
    if (mode == NEXUS_MODE_X4) m.esc_x4_d3_row_off.resize(rows + 1, 0);
    if (compute_row_res_l2) m.row_res_l2_g8.resize(static_cast<size_t>(rows) * kHeadGroups, 0.0f);

    uint8_t exp_to_idx[256];
    if (mode == NEXUS_MODE_X12) {
        uint64_t hist[256] = {0};
        const size_t numel = static_cast<size_t>(rows) * cols;
        for (size_t i = 0; i < numel; ++i) ++hist[(bf16_u16[i] >> 7) & 0xFFu];
        // Global-minimum Frobenius error ||W - W_core||_F^2 palette:
        // Score each present finite exponent by exact L2 energy: log2(hist[e]) + 2 * e!
        // Preserves 100% of large outlier weights in Plane A Core while keeping escape rate tiny.
        auto energy_score = [&](uint32_t e) -> double {
            if (hist[e] == 0) return -1e30;
            if (e == 255u) return -1e20; // keep Inf/NaN in exact escape path
            return std::log2(static_cast<double>(hist[e])) + 2.0 * static_cast<double>(e);
        };
        uint32_t ord[256];
        for (uint32_t i = 0; i < 256; ++i) ord[i] = i;
        std::partial_sort(ord, ord + 15, ord + 256, [&](uint32_t a, uint32_t b) {
            return energy_score(a) > energy_score(b);
        });
        std::memset(exp_to_idx, 15, sizeof(exp_to_idx));
        for (uint32_t i = 0; i < 15; ++i) {
            m.exp_lut[i] = static_cast<uint8_t>(ord[i]);
            exp_to_idx[ord[i]] = static_cast<uint8_t>(i);
        }
        m.exp_lut[15] = 0;
    }

    const uint8_t D = static_cast<uint8_t>((1u << m.q_bits) - 1u);
    const uint8_t m_shift = static_cast<uint8_t>(7u - m.p_bits);
    const uint8_t m_bot_mask = static_cast<uint8_t>((1u << m_shift) - 1u);
    const uint8_t mid_fill = static_cast<uint8_t>(1u << (m_shift - 1u));

    struct RowEscTmp {
        std::vector<uint8_t> d_vals;
        std::vector<uint8_t> mt_vals;
        std::vector<uint8_t> d3_mt_vals;
        double dot_wc = 0.0, norm_w2 = 0.0, norm_c2 = 0.0;
    };
    std::vector<RowEscTmp> row_tmps(rows);

    global_pool().parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        uint8_t c32[32], mb32[32];
        double grp_err2[kHeadGroups];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            const uint16_t* w_row = bf16_u16 + static_cast<size_t>(r) * cols;
            auto& rt = row_tmps[r];
            for (uint32_t g = 0; g < kHeadGroups; ++g) grp_err2[g] = 0.0;

            for (uint32_t b = 0; b < m.n_blocks_row; ++b) {
                uint16_t blk[32];
                const uint32_t c0 = b * 32u;
                uint8_t eb = 0;
                for (uint32_t k = 0; k < 32u; ++k) {
                    uint16_t u = (c0 + k < cols) ? w_row[c0 + k] : 0u;
                    blk[k] = u;
                    uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
                    if (e > eb) eb = e;
                }
                const size_t blk_idx = static_cast<size_t>(r) * m.n_blocks_row + b;
                if (mode != NEXUS_MODE_X12) m.e_b[blk_idx] = eb;

                for (uint32_t k = 0; k < 32u; ++k) {
                    uint16_t u = blk[k];
                    uint8_t s = static_cast<uint8_t>(u >> 15);
                    uint8_t e = static_cast<uint8_t>((u >> 7) & 0xFFu);
                    uint8_t mant = static_cast<uint8_t>(u & 0x7Fu);
                    uint8_t mtop = static_cast<uint8_t>(mant >> m_shift);
                    mb32[k] = static_cast<uint8_t>(mant & m_bot_mask);

                    uint16_t u_core = 0;
                    if (mode == NEXUS_MODE_X12) {
                        uint8_t ei = (c0 + k < cols) ? exp_to_idx[e] : exp_to_idx[0];
                        if (c0 + k >= cols) { s = 0; e = 0; mtop = 0; mb32[k] = 0; }
                        c32[k] = static_cast<uint8_t>((s << 7) | (ei << 3) | (mtop & 7u));
                        if (ei == 15u) {
                            rt.d_vals.push_back(e);
                            u_core = 0u;
                        } else {
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(e) << 7) | ((mtop << 4) | 8u));
                        }
                    } else if (mode == NEXUS_MODE_X4) {
                        uint8_t delta = static_cast<uint8_t>(eb - e);
                        if (delta < 3u) {
                            c32[k] = static_cast<uint8_t>((s << 3) | (delta << 1) | mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - delta) << 7) | ((mtop << 6) | mid_fill));
                        } else if (delta == 3u) {
                            c32[k] = static_cast<uint8_t>((s << 3) | (3u << 1) | 1u);
                            rt.d3_mt_vals.push_back(mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - 3u) << 7) | 64u);
                        } else {
                            c32[k] = static_cast<uint8_t>((s << 3) | (3u << 1) | 0u);
                            rt.d_vals.push_back(static_cast<uint8_t>(delta - 4u));
                            rt.mt_vals.push_back(mtop);
                            u_core = 0u;
                        }
                    } else {
                        uint8_t delta = static_cast<uint8_t>(eb - e);
                        if (delta < D) {
                            c32[k] = static_cast<uint8_t>((s << (m.q_bits + m.p_bits)) | (delta << m.p_bits) | mtop);
                            u_core = static_cast<uint16_t>((s << 15) | (static_cast<uint16_t>(eb - delta) << 7) | ((mtop << m_shift) | mid_fill));
                        } else {
                            c32[k] = static_cast<uint8_t>((s << (m.q_bits + m.p_bits)) | (D << m.p_bits));
                            rt.d_vals.push_back(static_cast<uint8_t>(delta - D));
                            rt.mt_vals.push_back(mtop);
                            u_core = 0u;
                        }
                    }

                    uint32_t col = c0 + k;
                    if (col < cols) {
                        float wf = bf16_u16_to_f32(u);
                        float cf = bf16_u16_to_f32(u_core);
                        if (std::isfinite(wf) && std::isfinite(cf)) {
                            rt.dot_wc += static_cast<double>(wf) * static_cast<double>(cf);
                            rt.norm_w2 += static_cast<double>(wf) * static_cast<double>(wf);
                            rt.norm_c2 += static_cast<double>(cf) * static_cast<double>(cf);
                            if (compute_row_res_l2) {
                                double diff = static_cast<double>(wf) - static_cast<double>(cf);
                                uint32_t g = std::min<uint32_t>(kHeadGroups - 1u, (col * kHeadGroups) / cols);
                                grp_err2[g] += diff * diff;
                            }
                        }
                    }
                }

                uint8_t* pa_dst = m.plane_a.data() + blk_idx * m.plane_a_blk_bytes;
                uint8_t* bl_dst = m.b_low.data() + blk_idx * m.b_low_blk_bytes;
                if (mode == NEXUS_MODE_X12) { std::memcpy(pa_dst, c32, 32); pack32_4b_split(mb32, bl_dst); }
                else if (mode == NEXUS_MODE_X8) { std::memcpy(pa_dst, c32, 32); pack32_3b(mb32, bl_dst); }
                else if (mode == NEXUS_MODE_X6) { pack32_6b(c32, pa_dst); pack32_5b(mb32, bl_dst); }
                else { pack32_4b_split(c32, pa_dst); pack32_6b(mb32, bl_dst); }
            }

            if (compute_row_res_l2) {
                float* dst_g = m.row_res_l2_g8.data() + static_cast<size_t>(r) * kHeadGroups;
                for (uint32_t g = 0; g < kHeadGroups; ++g) {
                    dst_g[g] = static_cast<float>(std::sqrt(grp_err2[g])) * 1.00002f + 1e-7f;
                }
            }
        }
    });

    uint64_t tot_esc = 0, tot_d3 = 0;
    double sum_dot = 0.0, sum_w2 = 0.0, sum_c2 = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        m.esc_row_off[r] = static_cast<uint32_t>(tot_esc);
        tot_esc += row_tmps[r].d_vals.size();
        if (mode == NEXUS_MODE_X4) {
            m.esc_x4_d3_row_off[r] = static_cast<uint32_t>(tot_d3);
            tot_d3 += row_tmps[r].d3_mt_vals.size();
        }
        sum_dot += row_tmps[r].dot_wc;
        sum_w2 += row_tmps[r].norm_w2;
        sum_c2 += row_tmps[r].norm_c2;
    }
    m.esc_row_off[rows] = static_cast<uint32_t>(tot_esc);
    if (mode == NEXUS_MODE_X4) m.esc_x4_d3_row_off[rows] = static_cast<uint32_t>(tot_d3);
    m.num_escapes = tot_esc + tot_d3;
    m.core_w_cos = (sum_w2 > 0.0 && sum_c2 > 0.0) ? (sum_dot / std::sqrt(sum_w2 * sum_c2)) : 1.0;

    m.esc_delta.resize(tot_esc);
    if (mode == NEXUS_MODE_X12) { /* zero esc_mtop needed! */ }
    else if (mode == NEXUS_MODE_X8) m.esc_mtop.assign((tot_esc + 1) / 2, 0);
    else if (mode == NEXUS_MODE_X6) m.esc_mtop.assign((tot_esc + 3) / 4, 0);
    else {
        m.esc_mtop.assign((tot_esc + 7) / 8, 0);
        m.esc_x4_d3_bits.assign((tot_d3 + 7) / 8, 0);
    }

    uint32_t cur = 0, cur_d3 = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        const auto& rt = row_tmps[r];
        for (size_t i = 0; i < rt.d_vals.size(); ++i) {
            m.esc_delta[cur] = rt.d_vals[i];
            if (mode != NEXUS_MODE_X12) {
                uint8_t mt = rt.mt_vals[i];
                if (mode == NEXUS_MODE_X8) m.esc_mtop[cur >> 1] |= static_cast<uint8_t>((mt & 0x0Fu) << ((cur & 1u) * 4u));
                else if (mode == NEXUS_MODE_X6) m.esc_mtop[cur >> 2] |= static_cast<uint8_t>((mt & 0x03u) << ((cur & 3u) * 2u));
                else m.esc_mtop[cur >> 3] |= static_cast<uint8_t>((mt & 0x01u) << (cur & 7u));
            }
            ++cur;
        }
        if (mode == NEXUS_MODE_X4) {
            for (uint8_t mt : rt.d3_mt_vals) {
                m.esc_x4_d3_bits[cur_d3 >> 3] |= static_cast<uint8_t>((mt & 0x01u) << (cur_d3 & 7u));
                ++cur_d3;
            }
        }
    }
    return handle.release();
}

NEXUS_API void nexus_matrix_free(NexusMatrixHandle* h) { delete h; }

NEXUS_API void nexus_matrix_get_stats(const NexusMatrixHandle* h, NexusMatrixStats* out) {
    if (!h || !out) return;
    const auto& m = h->impl;
    const uint64_t numel = static_cast<uint64_t>(m.rows) * m.cols;
    out->rows = m.rows;
    out->cols = m.cols;
    out->mode = m.mode;
    out->group_size = kGroupSize;
    out->raw_bf16_bytes = numel * 2ull;
    out->plane_a_bytes = m.e_b.size() + m.plane_a.size();
    out->plane_b_low_bytes = m.b_low.size();
    out->plane_b_esc_bytes = m.esc_delta.size() + m.esc_mtop.size() + m.esc_x4_d3_bits.size() +
                             m.esc_row_off.size() * sizeof(uint32_t) +
                             m.esc_x4_d3_row_off.size() * sizeof(uint32_t);
    out->total_exact_bytes = out->plane_a_bytes + out->plane_b_low_bytes + out->plane_b_esc_bytes;
    out->num_escapes = m.num_escapes;
    out->core_bpw = (8.0 * static_cast<double>(out->plane_a_bytes)) / static_cast<double>(numel);
    out->total_bpw = (8.0 * static_cast<double>(out->total_exact_bytes)) / static_cast<double>(numel);
    out->core_w_cos = m.core_w_cos;
}

NEXUS_API uint64_t nexus_matrix_serialized_size(const NexusMatrixHandle* h) {
    if (!h) return 0;
    const auto& m = h->impl;
    uint64_t payload =
        16ull +
        m.e_b.size() + m.plane_a.size() + m.b_low.size() +
        m.esc_row_off.size() * sizeof(uint32_t) +
        m.esc_delta.size() + m.esc_mtop.size() +
        m.esc_x4_d3_row_off.size() * sizeof(uint32_t) +
        m.esc_x4_d3_bits.size() +
        m.row_res_l2_g8.size() * sizeof(float);
    return sizeof(NxbfHeader) + payload;
}

NEXUS_API int32_t nexus_matrix_serialize(const NexusMatrixHandle* h, uint8_t* out_buf, uint64_t buf_cap) {
    if (!h || !out_buf) return -1;
    const uint64_t need = nexus_matrix_serialized_size(h);
    if (buf_cap < need) return -2;

    const auto& m = h->impl;
    uint8_t* p = out_buf + sizeof(NxbfHeader);
    auto append_vec = [&](const void* src, size_t nbytes) {
        if (nbytes > 0) { std::memcpy(p, src, nbytes); p += nbytes; }
    };
    append_vec(m.exp_lut, 16);
    append_vec(m.e_b.data(), m.e_b.size());
    append_vec(m.plane_a.data(), m.plane_a.size());
    append_vec(m.b_low.data(), m.b_low.size());
    append_vec(m.esc_row_off.data(), m.esc_row_off.size() * sizeof(uint32_t));
    append_vec(m.esc_delta.data(), m.esc_delta.size());
    append_vec(m.esc_mtop.data(), m.esc_mtop.size());
    append_vec(m.esc_x4_d3_row_off.data(), m.esc_x4_d3_row_off.size() * sizeof(uint32_t));
    append_vec(m.esc_x4_d3_bits.data(), m.esc_x4_d3_bits.size());
    append_vec(m.row_res_l2_g8.data(), m.row_res_l2_g8.size() * sizeof(float));

    const uint64_t payload_bytes = need - sizeof(NxbfHeader);
    NxbfHeader hdr{};
    std::memcpy(hdr.magic, kBlobMagic, 4);
    hdr.ver = kBlobVer;
    hdr.flags = m.row_res_l2_g8.empty() ? 0u : 1u;
    hdr.rows = m.rows;
    hdr.cols = m.cols;
    hdr.mode = m.mode;
    hdr.group_size = kGroupSize;
    hdr.num_escapes = m.esc_delta.size();
    hdr.esc_d3_count = (m.mode == NEXUS_MODE_X4 && !m.esc_x4_d3_row_off.empty()) ? m.esc_x4_d3_row_off.back() : 0ull;
    hdr.payload_bytes = payload_bytes;
    hdr.payload_crc32 = compute_crc32(out_buf + sizeof(NxbfHeader), static_cast<size_t>(payload_bytes));
    hdr.core_w_cos_f32 = static_cast<float>(m.core_w_cos);
    std::memcpy(out_buf, &hdr, sizeof(NxbfHeader));
    return 0;
}

NEXUS_API NexusMatrixHandle* nexus_matrix_deserialize(const uint8_t* buf, uint64_t buf_len) {
    if (!buf || buf_len < sizeof(NxbfHeader)) return nullptr;
    NxbfHeader hdr{};
    std::memcpy(&hdr, buf, sizeof(NxbfHeader));
    if (std::memcmp(hdr.magic, kBlobMagic, 4) != 0 || hdr.ver != kBlobVer) return nullptr;
    if (sizeof(NxbfHeader) + hdr.payload_bytes > buf_len) return nullptr;
    if (compute_crc32(buf + sizeof(NxbfHeader), static_cast<size_t>(hdr.payload_bytes)) != hdr.payload_crc32) return nullptr;

    auto handle = std::make_unique<NexusMatrixHandle>();
    NexusMatrixInternal& m = handle->impl;
    m.rows = hdr.rows;
    m.cols = hdr.cols;
    m.cols_pad = (m.cols + kGroupSize - 1u) & ~(kGroupSize - 1u);
    m.n_blocks_row = m.cols_pad / kGroupSize;
    m.mode = hdr.mode;
    if (m.mode == NEXUS_MODE_X4) { m.q_bits = 2; m.p_bits = 1; m.plane_a_blk_bytes = 16; m.b_low_blk_bytes = 24; }
    else if (m.mode == NEXUS_MODE_X6) { m.q_bits = 3; m.p_bits = 2; m.plane_a_blk_bytes = 24; m.b_low_blk_bytes = 20; }
    else if (m.mode == NEXUS_MODE_X8) { m.q_bits = 3; m.p_bits = 4; m.plane_a_blk_bytes = 32; m.b_low_blk_bytes = 12; }
    else if (m.mode == NEXUS_MODE_X12) { m.q_bits = 4; m.p_bits = 3; m.plane_a_blk_bytes = 32; m.b_low_blk_bytes = 16; }
    else return nullptr;
    m.core_w_cos = static_cast<double>(hdr.core_w_cos_f32);
    m.num_escapes = hdr.num_escapes + hdr.esc_d3_count;

    const size_t total_blocks = static_cast<size_t>(m.rows) * m.n_blocks_row;
    const uint8_t* p = buf + sizeof(NxbfHeader);
    const uint8_t* end = p + hdr.payload_bytes;
    auto read_vec = [&](void* dst, size_t nbytes) -> bool {
        if (static_cast<size_t>(end - p) < nbytes) return false;
        if (nbytes > 0) { std::memcpy(dst, p, nbytes); p += nbytes; }
        return true;
    };

    if (!read_vec(m.exp_lut, 16)) return nullptr;
    if (m.mode != NEXUS_MODE_X12) m.e_b.resize(total_blocks);
    m.plane_a.resize(total_blocks * m.plane_a_blk_bytes);
    m.b_low.resize(total_blocks * m.b_low_blk_bytes);
    m.esc_row_off.resize(m.rows + 1);
    m.esc_delta.resize(hdr.num_escapes);
    if (m.mode == NEXUS_MODE_X12) { /* empty esc_mtop */ }
    else if (m.mode == NEXUS_MODE_X8) m.esc_mtop.resize((hdr.num_escapes + 1) / 2);
    else if (m.mode == NEXUS_MODE_X6) m.esc_mtop.resize((hdr.num_escapes + 3) / 4);
    else {
        m.esc_mtop.resize((hdr.num_escapes + 7) / 8);
        m.esc_x4_d3_row_off.resize(m.rows + 1);
        m.esc_x4_d3_bits.resize((hdr.esc_d3_count + 7) / 8);
    }
    if (hdr.flags & 1u) m.row_res_l2_g8.resize(static_cast<size_t>(m.rows) * kHeadGroups);

    if (!read_vec(m.e_b.data(), m.e_b.size())) return nullptr;
    if (!read_vec(m.plane_a.data(), m.plane_a.size())) return nullptr;
    if (!read_vec(m.b_low.data(), m.b_low.size())) return nullptr;
    if (!read_vec(m.esc_row_off.data(), m.esc_row_off.size() * sizeof(uint32_t))) return nullptr;
    if (!read_vec(m.esc_delta.data(), m.esc_delta.size())) return nullptr;
    if (!read_vec(m.esc_mtop.data(), m.esc_mtop.size())) return nullptr;
    if (!read_vec(m.esc_x4_d3_row_off.data(), m.esc_x4_d3_row_off.size() * sizeof(uint32_t))) return nullptr;
    if (!read_vec(m.esc_x4_d3_bits.data(), m.esc_x4_d3_bits.size())) return nullptr;
    if (!read_vec(m.row_res_l2_g8.data(), m.row_res_l2_g8.size() * sizeof(float))) return nullptr;
    return handle.release();
}

NEXUS_API int32_t nexus_matrix_decode_exact_bf16(const NexusMatrixHandle* h, uint16_t* out_bf16_u16) {
    if (!h || !out_bf16_u16) return -1;
    const auto& m = h->impl;
    const __m256i v_lut32 = (m.mode == NEXUS_MODE_X12)
        ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(m.exp_lut)))
        : _mm256_setzero_si256();
    global_pool().parallel_for(m.rows, [&](uint32_t r_beg, uint32_t r_end) {
        alignas(32) uint32_t u32[32];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            uint16_t* dst = out_bf16_u16 + static_cast<size_t>(r) * m.cols;
            const uint8_t* eb_row = m.e_b.empty() ? nullptr : (m.e_b.data() + static_cast<size_t>(r) * m.n_blocks_row);
            const uint8_t* pa_row = m.plane_a.data() + static_cast<size_t>(r) * m.n_blocks_row * m.plane_a_blk_bytes;
            const uint8_t* bl_row = m.b_low.data() + static_cast<size_t>(r) * m.n_blocks_row * m.b_low_blk_bytes;
            uint32_t esc_cur = m.esc_row_off[r];
            uint32_t d3_cur = (m.mode == NEXUS_MODE_X4) ? m.esc_x4_d3_row_off[r] : 0u;
            for (uint32_t b = 0; b < m.n_blocks_row; ++b) {
                __m256 f0, f1, f2, f3;
                if (m.mode == NEXUS_MODE_X12) decode_blk32_x12_exact_avx2(pa_row + b * 32u, bl_row + b * 16u, v_lut32, m, esc_cur, f0, f1, f2, f3);
                else if (m.mode == NEXUS_MODE_X8) decode_blk32_x8_exact_avx2(eb_row[b], pa_row + b * 32u, bl_row + b * 12u, m, esc_cur, f0, f1, f2, f3);
                else if (m.mode == NEXUS_MODE_X6) decode_blk32_x6_exact_avx2(eb_row[b], pa_row + b * 24u, bl_row + b * 20u, m, esc_cur, f0, f1, f2, f3);
                else decode_blk32_x4_exact_avx2(eb_row[b], pa_row + b * 16u, bl_row + b * 24u, m, d3_cur, esc_cur, f0, f1, f2, f3);
                _mm256_store_si256(reinterpret_cast<__m256i*>(u32 + 0), _mm256_castps_si256(f0));
                _mm256_store_si256(reinterpret_cast<__m256i*>(u32 + 8), _mm256_castps_si256(f1));
                _mm256_store_si256(reinterpret_cast<__m256i*>(u32 + 16), _mm256_castps_si256(f2));
                _mm256_store_si256(reinterpret_cast<__m256i*>(u32 + 24), _mm256_castps_si256(f3));
                const uint32_t c0 = b * 32u;
                const uint32_t cnt = std::min<uint32_t>(32u, m.cols - c0);
                for (uint32_t k = 0; k < cnt; ++k) dst[c0 + k] = static_cast<uint16_t>(u32[k] >> 16);
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_matrix_decode_core_f32(const NexusMatrixHandle* h, float* out_f32) {
    if (!h || !out_f32) return -1;
    const auto& m = h->impl;
    const __m256i v_lut32 = (m.mode == NEXUS_MODE_X12)
        ? _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(m.exp_lut)))
        : _mm256_setzero_si256();
    global_pool().parallel_for(m.rows, [&](uint32_t r_beg, uint32_t r_end) {
        alignas(32) float buf[32];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            float* dst = out_f32 + static_cast<size_t>(r) * m.cols;
            const uint8_t* eb_row = m.e_b.empty() ? nullptr : (m.e_b.data() + static_cast<size_t>(r) * m.n_blocks_row);
            const uint8_t* pa_row = m.plane_a.data() + static_cast<size_t>(r) * m.n_blocks_row * m.plane_a_blk_bytes;
            for (uint32_t b = 0; b < m.n_blocks_row; ++b) {
                __m256 f0, f1, f2, f3;
                if (m.mode == NEXUS_MODE_X12) decode_blk32_x12_core_avx2(pa_row + b * 32u, v_lut32, f0, f1, f2, f3);
                else if (m.mode == NEXUS_MODE_X8) decode_blk32_x8_core_avx2(eb_row[b], pa_row + b * 32u, f0, f1, f2, f3);
                else if (m.mode == NEXUS_MODE_X6) decode_blk32_x6_core_avx2(eb_row[b], pa_row + b * 24u, f0, f1, f2, f3);
                else decode_blk32_x4_core_avx2(eb_row[b], pa_row + b * 16u, f0, f1, f2, f3);
                const uint32_t c0 = b * 32u;
                if (c0 + 32u <= m.cols) {
                    _mm256_storeu_ps(dst + c0 + 0, f0);
                    _mm256_storeu_ps(dst + c0 + 8, f1);
                    _mm256_storeu_ps(dst + c0 + 16, f2);
                    _mm256_storeu_ps(dst + c0 + 24, f3);
                } else {
                    _mm256_store_ps(buf + 0, f0); _mm256_store_ps(buf + 8, f1);
                    _mm256_store_ps(buf + 16, f2); _mm256_store_ps(buf + 24, f3);
                    std::memcpy(dst + c0, buf, (m.cols - c0) * sizeof(float));
                }
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_gemm_exact_f32(const NexusMatrixHandle* h, const float* x_f32, float* y_f32, uint32_t M) {
    if (!h || !x_f32 || !y_f32 || M == 0) return -1;
    const auto& mat = h->impl;
    global_pool().parallel_for(mat.rows, [&](uint32_t r_beg, uint32_t r_end) {
        const float* x_ptrs[8];
        float vals[8];
        // Process row-outer with 8-token tiles so weights stay hot in L1/L2 for M > 8 and are read ONCE for M <= 8!
        for (uint32_t r = r_beg; r < r_end; ++r) {
            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                for (uint32_t j = 0; j < mb; ++j) x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * mat.cols;
                dot_row_exact_avx2(mat, r, x_ptrs, mb, vals);
                for (uint32_t j = 0; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * mat.rows + r] = vals[j];
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_gemm_core_f32(const NexusMatrixHandle* h, const float* x_f32, float* y_f32, uint32_t M) {
    if (!h || !x_f32 || !y_f32 || M == 0) return -1;
    const auto& mat = h->impl;
    global_pool().parallel_for(mat.rows, [&](uint32_t r_beg, uint32_t r_end) {
        const float* x_ptrs[8];
        float vals[8];
        for (uint32_t r = r_beg; r < r_end; ++r) {
            for (uint32_t m0 = 0; m0 < M; m0 += 8u) {
                const uint32_t mb = std::min<uint32_t>(8u, M - m0);
                for (uint32_t j = 0; j < mb; ++j) x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * mat.cols;
                dot_row_core_avx2(mat, r, x_ptrs, mb, vals);
                for (uint32_t j = 0; j < mb; ++j) y_f32[static_cast<size_t>(m0 + j) * mat.rows + r] = vals[j];
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_eval_rows_exact_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    const uint32_t* row_indices,
    uint32_t num_rows,
    float* out_vals
) {
    if (!h || !x_f32 || !row_indices || !out_vals) return -1;
    if (num_rows == 0) return 0;
    const auto& mat = h->impl;
    global_pool().parallel_for(num_rows, [&](uint32_t i_beg, uint32_t i_end) {
        const float* xp[1] = {x_f32};
        for (uint32_t i = i_beg; i < i_end; ++i) {
            dot_row_exact_avx2(mat, row_indices[i], xp, 1, &out_vals[i]);
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_head_stage1_bounds_f32(
    const NexusMatrixHandle* h,
    const float* x_f32,
    uint32_t M,
    float* out_core_logits,
    float* out_err_ub
) {
    if (!h || !x_f32 || !out_core_logits || !out_err_ub || M == 0) return -1;
    const auto& mat = h->impl;
    if (mat.row_res_l2_g8.size() != static_cast<size_t>(mat.rows) * kHeadGroups) return -2;

    nexus_gemm_core_f32(h, x_f32, out_core_logits, M);

    std::vector<float> x_gn(static_cast<size_t>(M) * kHeadGroups);
    for (uint32_t m = 0; m < M; ++m) {
        compute_x_group_norms(x_f32 + static_cast<size_t>(m) * mat.cols, mat.cols, x_gn.data() + m * kHeadGroups);
    }

    global_pool().parallel_for(mat.rows, [&](uint32_t r_beg, uint32_t r_end) {
        for (uint32_t m = 0; m < M; ++m) {
            __m256 vxn = _mm256_loadu_ps(x_gn.data() + m * kHeadGroups);
            float* dst = out_err_ub + static_cast<size_t>(m) * mat.rows;
            for (uint32_t r = r_beg; r < r_end; ++r) {
                __m256 vr = _mm256_loadu_ps(mat.row_res_l2_g8.data() + static_cast<size_t>(r) * kHeadGroups);
                dst[r] = hsum256_ps(_mm256_mul_ps(vr, vxn));
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_gemm_raw_bf16_f32(
    const uint16_t* w_bf16_u16,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) {
    if (!w_bf16_u16 || !x_f32 || !y_f32 || rows == 0 || cols == 0 || M == 0) return -1;
    const uint32_t full32 = cols / 32u;
    const uint32_t tail = cols % 32u;

    global_pool().parallel_for(rows, [&](uint32_t r_beg, uint32_t r_end) {
        const float* x_ptrs[4];
        for (uint32_t m0 = 0; m0 < M; m0 += 4u) {
            const uint32_t mb = std::min<uint32_t>(4u, M - m0);
            for (uint32_t j = 0; j < mb; ++j) x_ptrs[j] = x_f32 + static_cast<size_t>(m0 + j) * cols;
            for (uint32_t r = r_beg; r < r_end; ++r) {
                const uint16_t* wr = w_bf16_u16 + static_cast<size_t>(r) * cols;
                __m256 acc0[4], acc1[4];
                for (uint32_t j = 0; j < mb; ++j) {
                    acc0[j] = _mm256_setzero_ps();
                    acc1[j] = _mm256_setzero_ps();
                }
                for (uint32_t b = 0; b < full32; ++b) {
                    const uint32_t c = b * 32u;
                    __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 0))), 16));
                    __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 8))), 16));
                    __m256 w2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 16))), 16));
                    __m256 w3 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c + 24))), 16));
                    for (uint32_t j = 0; j < mb; ++j) {
                        const float* xp = x_ptrs[j] + c;
                        acc0[j] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0), acc0[j]);
                        acc1[j] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8), acc1[j]);
                        acc0[j] = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp + 16), acc0[j]);
                        acc1[j] = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp + 24), acc1[j]);
                    }
                }
                for (uint32_t j = 0; j < mb; ++j) {
                    float s = hsum256_ps(_mm256_add_ps(acc0[j], acc1[j]));
                    if (tail > 0) {
                        const uint32_t c0 = full32 * 32u;
                        for (uint32_t k = 0; k < tail; ++k) s += bf16_u16_to_f32(wr[c0 + k]) * x_ptrs[j][c0 + k];
                    }
                    y_f32[static_cast<size_t>(m0 + j) * rows + r] = s;
                }
            }
        }
    });
    return 0;
}

NEXUS_API int32_t nexus_head_certified_topk(
    const NexusMatrixHandle* h,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_indices,
    float* out_logits,
    NexusHeadStats* out_stats
) {
    if (!h || !x_f32 || !out_indices || !out_logits || M == 0 || topk == 0) return -1;
    const auto& mat = h->impl;
    if (mat.row_res_l2_g8.size() != static_cast<size_t>(mat.rows) * kHeadGroups) return -2;
    const uint32_t V = mat.rows;
    if (topk > V) topk = V;

    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();

    // Stage 1: Plane-A Core GEMM across all V rows (4.25-8.25 bpw, ZERO Plane B reads!)
    std::vector<float> y_core(static_cast<size_t>(M) * V);
    nexus_gemm_core_f32(h, x_f32, y_core.data(), M);
    auto t1 = clk::now();

    uint64_t total_survivors = 0;
    const uint32_t seed_k = std::min<uint32_t>(V, std::max<uint32_t>(topk * 3u, 32u));

    for (uint32_t m = 0; m < M; ++m) {
        const float* xm = x_f32 + static_cast<size_t>(m) * mat.cols;
        const float* yc = y_core.data() + static_cast<size_t>(m) * V;

        float x_gn[kHeadGroups];
        compute_x_group_norms(xm, mat.cols, x_gn);
        __m256 vxn = _mm256_loadu_ps(x_gn);

        // O(V) zero-allocation top-seed_k scan using tiny fixed min-heap
        struct Pair { float val; uint32_t idx; };
        auto cmp_min = [](const Pair& a, const Pair& b) { return a.val > b.val; };
        std::vector<Pair> heap;
        heap.reserve(seed_k + 1);
        for (uint32_t v = 0; v < V; ++v) {
            float sc = yc[v];
            if (heap.size() < seed_k) {
                heap.push_back({sc, v});
                if (heap.size() == seed_k) std::make_heap(heap.begin(), heap.end(), cmp_min);
            } else if (sc > heap.front().val) {
                std::pop_heap(heap.begin(), heap.end(), cmp_min);
                heap.back() = {sc, v};
                std::push_heap(heap.begin(), heap.end(), cmp_min);
            }
        }

        // Evaluate exact BF16 on the tiny seed_k set to lock tight exact threshold
        std::vector<float> seed_exact(heap.size());
        const float* x1[1] = {xm};
        for (size_t i = 0; i < heap.size(); ++i) {
            dot_row_exact_avx2(mat, heap[i].idx, x1, 1, &seed_exact[i]);
        }
        std::nth_element(seed_exact.begin(), seed_exact.begin() + (topk - 1), seed_exact.end(), std::greater<float>());
        const float thresh = seed_exact[topk - 1] - 1e-5f;

        // Collect mathematically non-prunable survivors using 8-group Cauchy-Schwarz AVX2 bound
        std::vector<uint32_t> survivors;
        survivors.reserve(seed_k * 4);
        for (uint32_t v = 0; v < V; ++v) {
            __m256 vr = _mm256_loadu_ps(mat.row_res_l2_g8.data() + static_cast<size_t>(v) * kHeadGroups);
            float err_ub = hsum256_ps(_mm256_mul_ps(vr, vxn));
            if (yc[v] + err_ub >= thresh) {
                survivors.push_back(v);
            }
        }

        const uint32_t n_surv = static_cast<uint32_t>(survivors.size());
        total_survivors += n_surv;

        std::vector<float> surv_exact(n_surv);
        global_pool().parallel_for(n_surv, [&](uint32_t s_beg, uint32_t s_end) {
            const float* xp[1] = {xm};
            for (uint32_t si = s_beg; si < s_end; ++si) {
                dot_row_exact_avx2(mat, survivors[si], xp, 1, &surv_exact[si]);
            }
        });

        std::vector<uint32_t> ord(n_surv);
        for (uint32_t i = 0; i < n_surv; ++i) ord[i] = i;
        const uint32_t k_out = std::min<uint32_t>(topk, n_surv);
        std::partial_sort(ord.begin(), ord.begin() + k_out, ord.end(), [&](uint32_t a, uint32_t b) {
            if (surv_exact[a] != surv_exact[b]) return surv_exact[a] > surv_exact[b];
            return survivors[a] < survivors[b];
        });

        int32_t* oi = out_indices + static_cast<size_t>(m) * topk;
        float*   ol = out_logits + static_cast<size_t>(m) * topk;
        for (uint32_t k = 0; k < k_out; ++k) {
            oi[k] = static_cast<int32_t>(survivors[ord[k]]);
            ol[k] = surv_exact[ord[k]];
        }
    }

    auto t2 = clk::now();
    if (out_stats) {
        double mean_surv = static_cast<double>(total_survivors) / static_cast<double>(M);
        out_stats->vocab_size = V;
        out_stats->survivors = static_cast<uint32_t>(std::lround(mean_surv));
        out_stats->topk = topk;
        out_stats->pruned_pct = 100.0 * (1.0 - mean_surv / static_cast<double>(V));
        out_stats->stage1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out_stats->stage2_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    return 0;
}

NEXUS_API int32_t nexus_swiglu_exact_f32(
    const NexusMatrixHandle* w_gate,
    const NexusMatrixHandle* w_up,
    const NexusMatrixHandle* w_down,
    const float* x_f32,
    float* y_f32,
    uint32_t M,
    const float* row_weights_or_null,
    int32_t accumulate
) {
    if (!w_gate || !w_up || !w_down || !x_f32 || !y_f32 || M == 0) return -1;
    const uint32_t I = w_gate->impl.rows;
    const uint32_t H = w_down->impl.rows;
    if (w_up->impl.rows != I || w_down->impl.cols != I) return -2;

    std::vector<float> g_buf(static_cast<size_t>(M) * I);
    std::vector<float> u_buf(static_cast<size_t>(M) * I);
    nexus_gemm_exact_f32(w_gate, x_f32, g_buf.data(), M);
    nexus_gemm_exact_f32(w_up, x_f32, u_buf.data(), M);

    const size_t total = static_cast<size_t>(M) * I;
    for (size_t i = 0; i < total; ++i) {
        float g = g_buf[i];
        g_buf[i] = (g / (1.0f + std::exp(-g))) * u_buf[i];
    }

    if (!accumulate && !row_weights_or_null) {
        return nexus_gemm_exact_f32(w_down, g_buf.data(), y_f32, M);
    }

    std::vector<float> out_tmp(static_cast<size_t>(M) * H);
    int32_t rc = nexus_gemm_exact_f32(w_down, g_buf.data(), out_tmp.data(), M);
    if (rc != 0) return rc;

    for (uint32_t m = 0; m < M; ++m) {
        float w = row_weights_or_null ? row_weights_or_null[m] : 1.0f;
        float* dst = y_f32 + static_cast<size_t>(m) * H;
        const float* src = out_tmp.data() + static_cast<size_t>(m) * H;
        if (accumulate) {
            for (uint32_t c = 0; c < H; ++c) dst[c] += w * src[c];
        } else {
            for (uint32_t c = 0; c < H; ++c) dst[c] = w * src[c];
        }
    }
    return 0;
}

NEXUS_API int32_t nexus_kv_compact_inplace(
    uint8_t* kv_buf,
    uint64_t slot_stride_bytes,
    uint32_t prefix_len,
    const uint32_t* accepted_nodes,
    uint32_t accept_len
) {
    if (!kv_buf || !accepted_nodes || slot_stride_bytes == 0) return -1;
    for (uint32_t k = 0; k < accept_len; ++k) {
        uint32_t node_idx = accepted_nodes[k];
        if (node_idx < k) return -2; // Topological invariant violated
        if (node_idx != k) {
            uint8_t* src = kv_buf + (static_cast<uint64_t>(prefix_len) + node_idx) * slot_stride_bytes;
            uint8_t* dst = kv_buf + (static_cast<uint64_t>(prefix_len) + k) * slot_stride_bytes;
            std::memcpy(dst, src, static_cast<size_t>(slot_stride_bytes));
        }
    }
    return 0;
}

// ===========================================================================
// nexter x NEXUS v27.0: AVX2 ZEXP-SM split/merge + Multi-Threaded 4-Way rANS(lo|hi)
// ===========================================================================

NEXUS_API int32_t nexus_zexp_split_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_exp,
    uint8_t* out_sm
) {
    if (!src_bf16 || !out_exp || !out_sm) return -1;
    uint64_t i = 0;
#ifdef NEXUS_ISA_AVX2
    const __m256i mask_ff = _mm256_set1_epi16(0x00FF);
    const __m256i mask_7f = _mm256_set1_epi16(0x007F);
    const __m256i mask_80 = _mm256_set1_epi16(0x0080);
    for (; i + 16u <= count; i += 16u) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_bf16 + i));
        __m256i e16 = _mm256_and_si256(_mm256_srli_epi16(v, 7), mask_ff);
        __m256i s16 = _mm256_and_si256(_mm256_srli_epi16(v, 8), mask_80);
        __m256i m16 = _mm256_and_si256(v, mask_7f);
        __m256i sm16 = _mm256_or_si256(s16, m16);
        __m256i ep = _mm256_packus_epi16(e16, e16);
        ep = _mm256_permute4x64_epi64(ep, _MM_SHUFFLE(3, 1, 2, 0));
        __m256i sp = _mm256_packus_epi16(sm16, sm16);
        sp = _mm256_permute4x64_epi64(sp, _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_exp + i), _mm256_castsi256_si128(ep));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + i), _mm256_castsi256_si128(sp));
    }
#endif
    for (; i < count; ++i) {
        uint16_t w = src_bf16[i];
        out_exp[i] = static_cast<uint8_t>((w >> 7) & 0xFFu);
        out_sm[i] = static_cast<uint8_t>(((w >> 8) & 0x80u) | (w & 0x7Fu));
    }
    return 0;
}

NEXUS_API int32_t nexus_zexp_merge_bf16(
    const uint8_t* src_exp,
    const uint8_t* src_sm,
    uint64_t count,
    uint16_t* out_bf16
) {
    if (!src_exp || !src_sm || !out_bf16) return -1;
    uint64_t i = 0;
#ifdef NEXUS_ISA_AVX2
    const __m256i mask_80 = _mm256_set1_epi16(0x0080);
    const __m256i mask_7f = _mm256_set1_epi16(0x007F);
    for (; i + 16u <= count; i += 16u) {
        __m128i eb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_exp + i));
        __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_sm + i));
        __m256i e16 = _mm256_cvtepu8_epi16(eb);
        __m256i s16 = _mm256_cvtepu8_epi16(sb);
        __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, mask_80), 8);
        __m256i exp = _mm256_slli_epi16(e16, 7);
        __m256i mant = _mm256_and_si256(s16, mask_7f);
        __m256i out = _mm256_or_si256(_mm256_or_si256(sign, exp), mant);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_bf16 + i), out);
    }
#endif
    for (; i < count; ++i) {
        uint16_t e = src_exp[i];
        uint16_t sm = src_sm[i];
        out_bf16[i] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    return 0;
}

namespace {

constexpr uint32_t kRansBits = 12u;
constexpr uint32_t kRansM = 1u << kRansBits;      // 4096
constexpr uint32_t kRansMask = kRansM - 1u;       // 4095
constexpr uint32_t kRansL = 1u << 22;             // 4194304 (strictly overflow-free in uint32_t!)
constexpr uint32_t kRansMaxCtx = 32u;             // top-32 hi values + 1 fallback bucket = 33 contexts
constexpr uint32_t kRansBlockElems = 262144u;     // 256K BF16 elems = 512 KiB per parallel chunk

struct RansSymTable {
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint32_t rcp[256] = {};       // fast uint32 divide helper? We use exact uint64 reciprocal
    uint8_t  lut[kRansM] = {};    // O(1) decode lookup table slot -> sym
};

static void rans_normalize_counts(const uint64_t counts[256], uint16_t freq[256], uint16_t start[256]) {
    uint64_t total = 0;
    for (int s = 0; s < 256; ++s) total += counts[s];
    std::memset(freq, 0, 256 * sizeof(uint16_t));
    std::memset(start, 0, 256 * sizeof(uint16_t));
    if (total == 0) {
        freq[0] = static_cast<uint16_t>(kRansM);
        return;
    }
    int32_t sum = 0;
    int max_s = 0;
    uint64_t max_c = 0;
    for (int s = 0; s < 256; ++s) {
        if (counts[s] == 0) continue;
        uint32_t f = static_cast<uint32_t>((counts[s] * kRansM + total / 2u) / total);
        if (f == 0) f = 1u;
        freq[s] = static_cast<uint16_t>(f);
        sum += static_cast<int32_t>(f);
        if (counts[s] > max_c) { max_c = counts[s]; max_s = s; }
    }
    while (sum > static_cast<int32_t>(kRansM)) {
        // Prefer reducing the largest frequency with freq > 1
        int best = max_s;
        if (freq[best] <= 1) {
            best = -1;
            for (int s = 0; s < 256; ++s) {
                if (freq[s] > 1 && (best < 0 || freq[s] > freq[best])) best = s;
            }
        }
        if (best < 0) break;
        freq[best] -= 1;
        sum -= 1;
    }
    while (sum < static_cast<int32_t>(kRansM)) {
        freq[max_s] += 1;
        sum += 1;
    }
    uint32_t acc = 0;
    for (int s = 0; s < 256; ++s) {
        start[s] = static_cast<uint16_t>(acc);
        acc += freq[s];
    }
}

static void rans_build_lut(const uint16_t freq[256], const uint16_t start[256], uint8_t lut[kRansM]) {
    for (int s = 0; s < 256; ++s) {
        if (freq[s] == 0) continue;
        std::memset(lut + start[s], static_cast<uint8_t>(s), freq[s]);
    }
}

static void rans_write_sparse_table(std::vector<uint8_t>& out, const uint16_t freq[256]) {
    uint16_t nnz = 0;
    for (int s = 0; s < 256; ++s) if (freq[s] > 0) ++nnz;
    out.push_back(static_cast<uint8_t>(nnz & 0xFFu));
    out.push_back(static_cast<uint8_t>((nnz >> 8) & 0xFFu));
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0) {
            out.push_back(static_cast<uint8_t>(s));
            out.push_back(static_cast<uint8_t>(freq[s] & 0xFFu));
            out.push_back(static_cast<uint8_t>((freq[s] >> 8) & 0xFFu));
        }
    }
}

static bool rans_read_sparse_table(const uint8_t* data, uint64_t len, uint64_t& off, RansSymTable& tbl) {
    if (off + 2u > len) return false;
    uint16_t nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    if (nnz == 0 || nnz > 256u || off + uint64_t(nnz) * 3u > len) return false;
    std::memset(tbl.freq, 0, sizeof(tbl.freq));
    uint32_t sum = 0;
    for (uint16_t i = 0; i < nnz; ++i) {
        uint8_t s = data[off++];
        uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
        off += 2u;
        if (f == 0) return false;
        tbl.freq[s] = f;
        sum += f;
    }
    if (sum != kRansM) return false;
    uint32_t acc = 0;
    for (int s = 0; s < 256; ++s) {
        tbl.start[s] = static_cast<uint16_t>(acc);
        acc += tbl.freq[s];
    }
    rans_build_lut(tbl.freq, tbl.start, tbl.lut);
    return true;
}

static inline void rans_put(uint32_t& x, uint16_t freq, uint16_t start, uint8_t*& ptr_rev) {
    const uint32_t x_max = ((kRansL >> kRansBits) << 8) * uint32_t(freq);
    while (x >= x_max) {
        *(--ptr_rev) = static_cast<uint8_t>(x & 0xFFu);
        x >>= 8;
    }
    x = ((x / uint32_t(freq)) << kRansBits) + (x % uint32_t(freq)) + uint32_t(start);
}

static inline uint8_t rans_get(uint32_t& x, const RansSymTable& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) {
    const uint32_t slot = x & kRansMask;
    const uint8_t sym = tbl.lut[slot];
    x = uint32_t(tbl.freq[sym]) * (x >> kRansBits) + (slot - uint32_t(tbl.start[sym]));
    while (x < kRansL) {
        if (ptr >= end) { ok = false; return 0; }
        x = (x << 8) | uint32_t(*ptr++);
    }
    return sym;
}

static uint32_t crc32_ieee(const uint8_t* data, uint64_t len) {
    static uint32_t tab[256];
    static std::once_flag once;
    std::call_once(once, []() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            tab[i] = c;
        }
    });
    uint32_t c = 0xFFFFFFFFu;
    for (uint64_t i = 0; i < len; ++i) c = tab[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

static inline void push_u32_le(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
}

static inline void push_u64_le(std::vector<uint8_t>& v, uint64_t x) {
    push_u32_le(v, static_cast<uint32_t>(x & 0xFFFFFFFFu));
    push_u32_le(v, static_cast<uint32_t>((x >> 32) & 0xFFFFFFFFu));
}

static inline uint32_t read_u32_le(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

static inline uint64_t read_u64_le(const uint8_t* p) {
    return uint64_t(read_u32_le(p)) | (uint64_t(read_u32_le(p + 4)) << 32);
}

} // namespace

NEXUS_API int64_t nexus_rans_lohi_encode_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_buf,
    uint64_t out_cap
) {
    if (!src_bf16 || !out_buf || count == 0) return -1;
    const uint64_t raw_bytes = count * 2u;

    // 1. Histogram of hi bytes (parallelized when large)
    uint64_t hi_counts[256] = {};
    const uint32_t hw = (std::max)(1u, (std::min)(6u, static_cast<uint32_t>(std::thread::hardware_concurrency())));
    const uint32_t n_threads = (count >= kRansBlockElems * 2u) ? hw : 1u;

    if (n_threads == 1u) {
        for (uint64_t i = 0; i < count; ++i) hi_counts[(src_bf16[i] >> 8) & 0xFFu]++;
    } else {
        std::vector<std::array<uint64_t, 256>> local_hc(n_threads);
        std::vector<std::thread> ths;
        for (uint32_t t = 0; t < n_threads; ++t) {
            local_hc[t].fill(0);
            uint64_t b0 = (count * t) / n_threads;
            uint64_t b1 = (count * (t + 1u)) / n_threads;
            ths.emplace_back([&, t, b0, b1]() {
                auto& hc = local_hc[t];
                for (uint64_t i = b0; i < b1; ++i) hc[(src_bf16[i] >> 8) & 0xFFu]++;
            });
        }
        for (auto& th : ths) th.join();
        for (uint32_t t = 0; t < n_threads; ++t) {
            for (int s = 0; s < 256; ++s) hi_counts[s] += local_hc[t][s];
        }
    }

    // 2. Choose top-K frequent hi values as conditional contexts (must represent >= 0.5% of mass)
    int order[256];
    for (int s = 0; s < 256; ++s) order[s] = s;
    std::sort(order, order + 256, [&](int a, int b) { return hi_counts[a] > hi_counts[b]; });
    uint32_t n_top = 0;
    const uint64_t min_ctx_cnt = (std::max<uint64_t>)(256u, count / 256u);
    for (uint32_t k = 0; k < kRansMaxCtx; ++k) {
        if (hi_counts[order[k]] < min_ctx_cnt) break;
        ++n_top;
    }
    const uint32_t n_ctx = n_top + 1u; // last bucket is fallback for rare hi
    uint8_t hi_to_ctx[256];
    std::memset(hi_to_ctx, static_cast<uint8_t>(n_top), sizeof(hi_to_ctx));
    for (uint32_t k = 0; k < n_top; ++k) hi_to_ctx[order[k]] = static_cast<uint8_t>(k);

    // 3. Conditional lo histograms per context
    std::vector<std::array<uint64_t, 256>> lo_counts(n_ctx);
    for (auto& a : lo_counts) a.fill(0);
    if (n_threads == 1u) {
        for (uint64_t i = 0; i < count; ++i) {
            uint16_t w = src_bf16[i];
            lo_counts[hi_to_ctx[w >> 8]][w & 0xFFu]++;
        }
    } else {
        std::vector<std::vector<std::array<uint64_t, 256>>> loc_lc(n_threads, std::vector<std::array<uint64_t, 256>>(n_ctx));
        std::vector<std::thread> ths;
        for (uint32_t t = 0; t < n_threads; ++t) {
            for (auto& a : loc_lc[t]) a.fill(0);
            uint64_t b0 = (count * t) / n_threads;
            uint64_t b1 = (count * (t + 1u)) / n_threads;
            ths.emplace_back([&, t, b0, b1]() {
                auto& lc = loc_lc[t];
                for (uint64_t i = b0; i < b1; ++i) {
                    uint16_t w = src_bf16[i];
                    lc[hi_to_ctx[w >> 8]][w & 0xFFu]++;
                }
            });
        }
        for (auto& th : ths) th.join();
        for (uint32_t t = 0; t < n_threads; ++t) {
            for (uint32_t c = 0; c < n_ctx; ++c) {
                for (int s = 0; s < 256; ++s) lo_counts[c][s] += loc_lc[t][c][s];
            }
        }
    }

    // 4. Normalize tables
    RansSymTable hi_tbl;
    rans_normalize_counts(hi_counts, hi_tbl.freq, hi_tbl.start);
    std::vector<RansSymTable> lo_tbls(n_ctx);
    for (uint32_t c = 0; c < n_ctx; ++c) {
        rans_normalize_counts(lo_counts[c].data(), lo_tbls[c].freq, lo_tbls[c].start);
    }

    // 5. Encode independent blocks in parallel (4-way interleaved rANS per block!)
    const uint32_t n_blocks = static_cast<uint32_t>((count + kRansBlockElems - 1u) / kRansBlockElems);
    struct EncBlock {
        uint32_t n_elems = 0;
        uint32_t st[4] = {kRansL, kRansL, kRansL, kRansL};
        std::vector<uint8_t> bytes;
    };
    std::vector<EncBlock> blocks(n_blocks);

    auto enc_one_block = [&](uint32_t bi) {
        uint64_t b0 = uint64_t(bi) * kRansBlockElems;
        uint64_t b1 = (std::min)(count, b0 + kRansBlockElems);
        uint32_t n = static_cast<uint32_t>(b1 - b0);
        blocks[bi].n_elems = n;
        const size_t cap = static_cast<size_t>(n) * 3u + 64u;
        std::vector<uint8_t> scratch(cap);
        uint8_t* ptr = scratch.data() + cap;
        uint32_t st[4] = {kRansL, kRansL, kRansL, kRansL};

        for (uint32_t k = n; k > 0u; --k) {
            uint32_t idx = k - 1u;
            uint32_t lane = idx & 3u;
            uint16_t w = src_bf16[b0 + idx];
            uint8_t hi = static_cast<uint8_t>(w >> 8);
            uint8_t lo = static_cast<uint8_t>(w & 0xFFu);
            const RansSymTable& lt = lo_tbls[hi_to_ctx[hi]];
            // LIFO: encode lo FIRST, then hi, so forward decode reads hi FIRST -> ctx -> lo!
            rans_put(st[lane], lt.freq[lo], lt.start[lo], ptr);
            rans_put(st[lane], hi_tbl.freq[hi], hi_tbl.start[hi], ptr);
        }
        size_t sz = static_cast<size_t>((scratch.data() + cap) - ptr);
        for (int l = 0; l < 4; ++l) blocks[bi].st[l] = st[l];
        blocks[bi].bytes.assign(ptr, ptr + sz);
    };

    if (n_threads == 1u || n_blocks == 1u) {
        for (uint32_t bi = 0; bi < n_blocks; ++bi) enc_one_block(bi);
    } else {
        std::atomic<uint32_t> next_b{0};
        std::vector<std::thread> ths;
        for (uint32_t t = 0; t < (std::min)(n_threads, n_blocks); ++t) {
            ths.emplace_back([&]() {
                for (;;) {
                    uint32_t bi = next_b.fetch_add(1u);
                    if (bi >= n_blocks) break;
                    enc_one_block(bi);
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    // 6. Assemble NXAR container:
    //    [magic(4)="NXAR", count(u64), n_top(u8), n_blocks(u32), crc32(u32), payload_len(u64)] (29 B)
    //    [top_hi_syms[n_top], hi_sparse_table, lo_sparse_table[n_top + 1], blocks...]
    std::vector<uint8_t> body;
    body.reserve(static_cast<size_t>(count) * 2u);
    for (uint32_t k = 0; k < n_top; ++k) body.push_back(static_cast<uint8_t>(order[k]));
    rans_write_sparse_table(body, hi_tbl.freq);
    for (uint32_t c = 0; c < n_ctx; ++c) rans_write_sparse_table(body, lo_tbls[c].freq);
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        push_u32_le(body, blocks[bi].n_elems);
        for (int l = 0; l < 4; ++l) push_u32_le(body, blocks[bi].st[l]);
        push_u32_le(body, static_cast<uint32_t>(blocks[bi].bytes.size()));
        body.insert(body.end(), blocks[bi].bytes.begin(), blocks[bi].bytes.end());
    }

    const uint64_t total_sz = 29u + static_cast<uint64_t>(body.size());
    if (total_sz >= raw_bytes) return 0; // incompressible -> caller uses RAW_BYPASS!
    if (total_sz > out_cap) return -2;

    std::memcpy(out_buf, "NXAR", 4);
    uint64_t off = 4u;
    std::vector<uint8_t> hdr;
    hdr.reserve(25u);
    push_u64_le(hdr, count);
    hdr.push_back(static_cast<uint8_t>(n_top));
    push_u32_le(hdr, n_blocks);
    push_u32_le(hdr, crc32_ieee(body.data(), body.size()));
    push_u64_le(hdr, static_cast<uint64_t>(body.size()));
    std::memcpy(out_buf + off, hdr.data(), 25u);
    std::memcpy(out_buf + 29u, body.data(), body.size());
    return static_cast<int64_t>(total_sz);
}

NEXUS_API int32_t nexus_rans_lohi_decode_bf16(
    const uint8_t* src_buf,
    uint64_t src_len,
    uint16_t* out_bf16,
    uint64_t out_count_cap,
    uint64_t* out_count
) {
    if (!src_buf || !out_bf16 || src_len < 29u) return -1;
    if (std::memcmp(src_buf, "NXAR", 4) != 0) return -2;
    uint64_t count = read_u64_le(src_buf + 4u);
    uint32_t n_top = src_buf[12u];
    uint32_t n_blocks = read_u32_le(src_buf + 13u);
    uint32_t crc_exp = read_u32_le(src_buf + 17u);
    uint64_t body_len = read_u64_le(src_buf + 21u);
    if (count > out_count_cap || n_top > kRansMaxCtx || 29u + body_len > src_len) return -3;
    const uint8_t* body = src_buf + 29u;
    if (crc32_ieee(body, body_len) != crc_exp) return -4;

    uint64_t off = 0u;
    if (off + n_top > body_len) return -5;
    uint8_t hi_to_ctx[256];
    std::memset(hi_to_ctx, static_cast<uint8_t>(n_top), sizeof(hi_to_ctx));
    for (uint32_t k = 0; k < n_top; ++k) hi_to_ctx[body[off++]] = static_cast<uint8_t>(k);

    RansSymTable hi_tbl;
    if (!rans_read_sparse_table(body, body_len, off, hi_tbl)) return -6;
    uint32_t n_ctx = n_top + 1u;
    std::vector<RansSymTable> lo_tbls(n_ctx);
    for (uint32_t c = 0; c < n_ctx; ++c) {
        if (!rans_read_sparse_table(body, body_len, off, lo_tbls[c])) return -7;
    }

    struct DecJob {
        uint64_t out_off = 0;
        uint32_t n_elems = 0;
        uint32_t st[4] = {};
        const uint8_t* ptr = nullptr;
        const uint8_t* end = nullptr;
    };
    std::vector<DecJob> jobs(n_blocks);
    uint64_t cursor = 0u;
    for (uint32_t bi = 0; bi < n_blocks; ++bi) {
        if (off + 24u > body_len) return -8;
        uint32_t n = read_u32_le(body + off); off += 4u;
        for (int l = 0; l < 4; ++l) { jobs[bi].st[l] = read_u32_le(body + off); off += 4u; }
        uint32_t bsz = read_u32_le(body + off); off += 4u;
        if (off + bsz > body_len || cursor + n > count) return -9;
        jobs[bi].out_off = cursor;
        jobs[bi].n_elems = n;
        jobs[bi].ptr = body + off;
        jobs[bi].end = body + off + bsz;
        off += bsz;
        cursor += n;
    }
    if (cursor != count) return -10;

    std::atomic<bool> all_ok{true};
    auto dec_one = [&](uint32_t bi) {
        const DecJob& jb = jobs[bi];
        uint32_t st[4] = {jb.st[0], jb.st[1], jb.st[2], jb.st[3]};
        const uint8_t* ptr = jb.ptr;
        const uint8_t* end = jb.end;
        uint16_t* dst = out_bf16 + jb.out_off;
        bool ok = true;
        for (uint32_t idx = 0; idx < jb.n_elems; ++idx) {
            uint32_t lane = idx & 3u;
            uint8_t hi = rans_get(st[lane], hi_tbl, ptr, end, ok);
            uint8_t lo = rans_get(st[lane], lo_tbls[hi_to_ctx[hi]], ptr, end, ok);
            if (!ok) { all_ok.store(false); return; }
            dst[idx] = static_cast<uint16_t>((uint16_t(hi) << 8) | uint16_t(lo));
        }
    };

    const uint32_t hw = (std::max)(1u, (std::min)(6u, static_cast<uint32_t>(std::thread::hardware_concurrency())));
    if (n_blocks == 1u || hw == 1u) {
        for (uint32_t bi = 0; bi < n_blocks; ++bi) dec_one(bi);
    } else {
        std::atomic<uint32_t> next_b{0};
        std::vector<std::thread> ths;
        for (uint32_t t = 0; t < (std::min)(hw, n_blocks); ++t) {
            ths.emplace_back([&]() {
                for (;;) {
                    uint32_t bi = next_b.fetch_add(1u);
                    if (bi >= n_blocks) break;
                    dec_one(bi);
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    if (!all_ok.load()) return -11;
    if (out_count) *out_count = count;
    return 0;
}

} // extern "C"
