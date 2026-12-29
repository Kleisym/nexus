// Isolated /arch:AVX2 TU for runtime-dispatched NEXUS BF16-X12 (NX12) & Swizzled v3 (NX13) CPU kernels.
// v32.0 AETHER:
//   - Supports BOTH linear NX12 (GPU/wire/MoE) and single-stream 48B swizzled NX13 (CPU-tier st.cpu_part).
//   - Zero-escape compile-time template fast path + __declspec(noinline) cold escape handler (zero register bloat!).
//   - Zero-spill vfmadd231ps inner loops (peak <= 13 YMMs for MB=8).
//   - Caller-pre-packed linear X buffers shared read-only across all worker threads (zero redundant packing!).
// Runtime CPUID checks live in the baseline non-AVX2 TU (`nexus_bf16_x12.cpp`).

#include "kernels/nexus_bf16_x12_moe_sm89.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifdef _MSC_VER
#include <malloc.h>
#define NEXUS_NOINLINE __declspec(noinline)
#else
#define NEXUS_NOINLINE __attribute__((noinline))
#endif

namespace nexus::kernels {

namespace {

using namespace nexus::klt3;

static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

struct AlignedPackBuf {
    float* ptr = nullptr;
    size_t cap = 0u;
    ~AlignedPackBuf() {
        if (ptr) {
#ifdef _MSC_VER
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    }
    float* ensure(size_t need_floats) noexcept {
        const size_t aligned_floats = (need_floats + 15u) & ~size_t(15u);
        if (ptr && cap >= aligned_floats) return ptr;
        if (ptr) {
#ifdef _MSC_VER
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0u;
        }
        const size_t bytes = std::max<size_t>(aligned_floats, 16u) * sizeof(float);
#ifdef _MSC_VER
        ptr = static_cast<float*>(_aligned_malloc(bytes, 64u));
#else
        void* mem = nullptr;
        if (posix_memalign(&mem, 64u, (bytes + 63u) & ~size_t(63u)) == 0) {
            ptr = static_cast<float*>(mem);
        }
#endif
        if (ptr) cap = std::max<size_t>(aligned_floats, 16u);
        return ptr;
    }
};

static inline void build_exp_lut_hilo(const uint8_t exp_lut16[16],
                                      __m256i& vlut_hi,
                                      __m256i& vlut_lo) noexcept {
    alignas(16) uint8_t lut_hi[16];
    alignas(16) uint8_t lut_lo[16];
    for (int i = 0; i < 16; ++i) {
        const uint8_t e = exp_lut16[i];
        lut_hi[i] = static_cast<uint8_t>(e >> 1);
        lut_lo[i] = static_cast<uint8_t>(e << 7);
    }
    vlut_hi = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(lut_hi)));
    vlut_lo = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(lut_lo)));
}

// Cold out-of-line escape handler keeps stack buffers & bit-scan loop out of hot vfmadd231ps blocks!
static NEXUS_NOINLINE void patch_x12_escapes_cold(__m256i& exp_hi,
                                                  __m256i& exp_lo,
                                                  uint32_t emask,
                                                  const uint8_t* esc_delta,
                                                  uint32_t& esc_cur) noexcept {
    alignas(32) uint8_t eb_hi[32];
    alignas(32) uint8_t eb_lo[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(eb_hi), exp_hi);
    _mm256_store_si256(reinterpret_cast<__m256i*>(eb_lo), exp_lo);
    uint32_t m = emask;
    while (m != 0u) {
        unsigned long idx = 0;
#ifdef _MSC_VER
        _BitScanForward(&idx, m);
#else
        idx = static_cast<unsigned long>(__builtin_ctz(m));
#endif
        const uint8_t ev = esc_delta[esc_cur++];
        eb_hi[idx] = static_cast<uint8_t>(ev >> 1);
        eb_lo[idx] = static_cast<uint8_t>(ev << 7);
        m &= (m - 1u);
    }
    exp_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(eb_hi));
    exp_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(eb_lo));
}

template <bool kZeroEsc>
static inline void decode_blk32_x12_bf_avx2(
    const uint8_t* pa32,
    const uint8_t* pb16,
    __m256i vlut_hi,
    __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t& esc_cur,
    __m256i& bf_a,
    __m256i& bf_b) noexcept {
    const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa32));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i eidx = _mm256_and_si256(_mm256_srli_epi16(pa, 3), mask0f);
    __m256i exp_hi = _mm256_shuffle_epi8(vlut_hi, eidx);
    __m256i exp_lo = _mm256_shuffle_epi8(vlut_lo, eidx);

    if constexpr (!kZeroEsc) {
        const uint32_t emask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(eidx, mask0f)));
        if (emask != 0u) {
            patch_x12_escapes_cold(exp_hi, exp_lo, emask, esc_delta, esc_cur);
        }
    }

    const __m128i pb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb16));
    const __m128i mask0f_128 = _mm256_castsi256_si128(mask0f);
    const __m128i mlo0 = _mm_and_si128(pb, mask0f_128);
    const __m128i mlo1 = _mm_and_si128(_mm_srli_epi16(pb, 4), mask0f_128);
    const __m256i mlo = _mm256_inserti128_si256(_mm256_castsi128_si256(mlo0), mlo1, 1);

    const __m256i sign_b = _mm256_and_si256(pa, _mm256_set1_epi8(static_cast<char>(0x80)));
    const __m256i hi_b = _mm256_or_si256(sign_b, exp_hi);
    const __m256i mhi_b = _mm256_and_si256(_mm256_slli_epi16(pa, 4), _mm256_set1_epi8(0x70));
    const __m256i lo_b = _mm256_or_si256(_mm256_or_si256(exp_lo, mhi_b), mlo);

    bf_a = _mm256_unpacklo_epi8(lo_b, hi_b);
    bf_b = _mm256_unpackhi_epi8(lo_b, hi_b);
}

static inline __m256 bf16_lo8_to_f32(__m256i bf) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(bf)), 16));
}

static inline __m256 bf16_hi8_to_f32(__m256i bf) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(bf, 1)), 16));
}

// Pack tc (2..8) activation rows into L1D-friendly q-order layout [n_blk][4][tc][8] matching linear NX12.
static inline void pack_x_qorder_avx2(const float* const* x_ptrs,
                                      int tc,
                                      uint32_t n_blk,
                                      float* dst) noexcept {
    static constexpr uint32_t kQOff[4] = {0u, 16u, 8u, 24u};
    float* out = dst;
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const size_t boff = static_cast<size_t>(b) * 32u;
        for (int qi = 0; qi < 4; ++qi) {
            const size_t qoff = boff + kQOff[qi];
            for (int k = 0; k < tc; ++k) {
                _mm256_storeu_ps(out, _mm256_loadu_ps(x_ptrs[k] + qoff));
                out += 8;
            }
        }
    }
}

// ---- Linear NX12 dot kernels (used for GPU/wire/MoE blobs) ----
template <bool kZeroEsc>
static inline void dot_row_x12_m1_avx2(
    const uint8_t* pa_row,
    const uint8_t* pb_row,
    __m256i vlut_hi,
    __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t esc_start,
    uint32_t n_blk,
    const float* x0,
    float* out_dot) noexcept {
    uint32_t ec = esc_start;
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        if (b + 8u < n_blk) {
            _mm_prefetch(reinterpret_cast<const char*>(pa_row + static_cast<size_t>(b + 8u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pb_row + static_cast<size_t>(b + 8u) * 16u), _MM_HINT_T0);
        }
        __m256i bf_a, bf_b;
        decode_blk32_x12_bf_avx2<kZeroEsc>(pa_row + static_cast<size_t>(b) * 32u,
                                           pb_row + static_cast<size_t>(b) * 16u,
                                           vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
        const float* xp = x0 + static_cast<size_t>(b) * 32u;
        a0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_a), _mm256_loadu_ps(xp + 0), a0);
        a2 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_a), _mm256_loadu_ps(xp + 16), a2);
        a1 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_b), _mm256_loadu_ps(xp + 8), a1);
        a3 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_b), _mm256_loadu_ps(xp + 24), a3);
    }
    *out_dot = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

template <bool kZeroEsc>
static inline void dot_row2_x12_m1_avx2(
    const uint8_t* pa_r0,
    const uint8_t* pb_r0,
    uint32_t esc_start0,
    const uint8_t* pa_r1,
    const uint8_t* pb_r1,
    uint32_t esc_start1,
    __m256i vlut_hi,
    __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t n_blk,
    const float* x0,
    float* out0,
    float* out1) noexcept {
    uint32_t ec0 = esc_start0;
    uint32_t ec1 = esc_start1;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        if (b + 8u < n_blk) {
            const size_t pf_pa = static_cast<size_t>(b + 8u) * 32u;
            const size_t pf_pb = static_cast<size_t>(b + 8u) * 16u;
            _mm_prefetch(reinterpret_cast<const char*>(pa_r0 + pf_pa), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pb_r0 + pf_pb), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pa_r1 + pf_pa), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(pb_r1 + pf_pb), _MM_HINT_T0);
        }
        const size_t pa_off = static_cast<size_t>(b) * 32u;
        const size_t pb_off = static_cast<size_t>(b) * 16u;
        const float* xp = x0 + pa_off;
        const __m256 xq0 = _mm256_loadu_ps(xp + 0);
        const __m256 xq1 = _mm256_loadu_ps(xp + 8);
        const __m256 xq2 = _mm256_loadu_ps(xp + 16);
        const __m256 xq3 = _mm256_loadu_ps(xp + 24);
        __m256i bf_a, bf_b;
        decode_blk32_x12_bf_avx2<kZeroEsc>(pa_r0 + pa_off, pb_r0 + pb_off, vlut_hi, vlut_lo, esc_delta, ec0, bf_a, bf_b);
        a0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_a), xq0, a0);
        a1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_a), xq2, a1);
        a0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_b), xq1, a0);
        a1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_b), xq3, a1);
        decode_blk32_x12_bf_avx2<kZeroEsc>(pa_r1 + pa_off, pb_r1 + pb_off, vlut_hi, vlut_lo, esc_delta, ec1, bf_a, bf_b);
        b0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_a), xq0, b0);
        b1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_a), xq2, b1);
        b0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_b), xq1, b0);
        b1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_b), xq3, b1);
    }
    *out0 = hsum256_ps(_mm256_add_ps(a0, a1));
    *out1 = hsum256_ps(_mm256_add_ps(b0, b1));
}

template <bool kZeroEsc, bool kInterleaved48>
static inline void dot_row_x12_packed_impl_avx2(
    const uint8_t* pa_row,
    const uint8_t* pb_row,
    __m256i vlut_hi,
    __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t esc_start,
    uint32_t n_blk,
    const float* x_pack,
    int t_cnt,
    float* out_dots) noexcept {
    uint32_t ec = esc_start;
    const float* xp = x_pack;

    auto step_ptrs = [&](uint32_t b, const uint8_t*& p_a, const uint8_t*& p_b) noexcept {
        if constexpr (kInterleaved48) {
            if (b + 8u < n_blk) {
                _mm_prefetch(reinterpret_cast<const char*>(pa_row + static_cast<size_t>(b + 8u) * 48u), _MM_HINT_T0);
            }
            p_a = pa_row + static_cast<size_t>(b) * 48u;
            p_b = p_a + 32u;
        } else {
            if (b + 8u < n_blk) {
                _mm_prefetch(reinterpret_cast<const char*>(pa_row + static_cast<size_t>(b + 8u) * 32u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pb_row + static_cast<size_t>(b + 8u) * 16u), _MM_HINT_T0);
            }
            p_a = pa_row + static_cast<size_t>(b) * 32u;
            p_b = pb_row + static_cast<size_t>(b) * 16u;
        }
    };

    if (t_cnt == 2) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < n_blk; ++b, xp += 64u) {
            const uint8_t *p_a, *p_b;
            step_ptrs(b, p_a, p_b);
            __m256i bf_a, bf_b;
            decode_blk32_x12_bf_avx2<kZeroEsc>(p_a, p_b, vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
            __m256 w = bf16_lo8_to_f32(bf_a);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 0), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 8), a1);
            w = bf16_hi8_to_f32(bf_a);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 16), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 24), a1);
            w = bf16_lo8_to_f32(bf_b);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 32), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 40), a1);
            w = bf16_hi8_to_f32(bf_b);
            a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 48), a0);
            a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(xp + 56), a1);
        }
        out_dots[0] = hsum256_ps(a0);
        out_dots[1] = hsum256_ps(a1);
        return;
    }

    if (t_cnt <= 4) {
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        const int stride_q = t_cnt * 8;
        const int stride_b = stride_q * 4;
        for (uint32_t b = 0u; b < n_blk; ++b, xp += stride_b) {
            const uint8_t *p_a, *p_b;
            step_ptrs(b, p_a, p_b);
            __m256i bf_a, bf_b;
            decode_blk32_x12_bf_avx2<kZeroEsc>(p_a, p_b, vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
            #define X12_FM4(w_expr, q_off) do { \
                const __m256 w = (w_expr); \
                const float* qp = xp + (q_off); \
                a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 0), a0); \
                a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 8), a1); \
                a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 16), a2); \
                if (t_cnt >= 4) a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 24), a3); \
            } while (0)
            X12_FM4(bf16_lo8_to_f32(bf_a), 0);
            X12_FM4(bf16_hi8_to_f32(bf_a), stride_q);
            X12_FM4(bf16_lo8_to_f32(bf_b), stride_q * 2);
            X12_FM4(bf16_hi8_to_f32(bf_b), stride_q * 3);
            #undef X12_FM4
        }
        out_dots[0] = hsum256_ps(a0);
        out_dots[1] = hsum256_ps(a1);
        out_dots[2] = hsum256_ps(a2);
        if (t_cnt >= 4) out_dots[3] = hsum256_ps(a3);
        return;
    }

    // MB=8 register tile: peak live YMMs <= 13 (a0..a7 + bf_a + bf_b + w + vlut_hi/lo -> zero spills!).
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps(), a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps(), a7 = _mm256_setzero_ps();
    if (t_cnt == 8) {
        for (uint32_t b = 0u; b < n_blk; ++b, xp += 256u) {
            const uint8_t *p_a, *p_b;
            step_ptrs(b, p_a, p_b);
            __m256i bf_a, bf_b;
            decode_blk32_x12_bf_avx2<kZeroEsc>(p_a, p_b, vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
            #define X12_FM8(w_expr, q_off) do { \
                const __m256 w = (w_expr); \
                const float* qp = xp + (q_off); \
                a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp +  0), a0); \
                a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp +  8), a1); \
                a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 16), a2); \
                a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 24), a3); \
                a4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 32), a4); \
                a5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 40), a5); \
                a6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 48), a6); \
                a7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 56), a7); \
            } while (0)
            X12_FM8(bf16_lo8_to_f32(bf_a),   0);
            X12_FM8(bf16_hi8_to_f32(bf_a),  64);
            X12_FM8(bf16_lo8_to_f32(bf_b), 128);
            X12_FM8(bf16_hi8_to_f32(bf_b), 192);
            #undef X12_FM8
        }
    } else {
        const int stride_q = t_cnt * 8;
        const int stride_b = stride_q * 4;
        for (uint32_t b = 0u; b < n_blk; ++b, xp += stride_b) {
            const uint8_t *p_a, *p_b;
            step_ptrs(b, p_a, p_b);
            __m256i bf_a, bf_b;
            decode_blk32_x12_bf_avx2<kZeroEsc>(p_a, p_b, vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
            #define X12_FMC(w_expr, q_off) do { \
                const __m256 w = (w_expr); \
                const float* qp = xp + (q_off); \
                a0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp +  0), a0); \
                a1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp +  8), a1); \
                a2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 16), a2); \
                a3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 24), a3); \
                a4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 32), a4); \
                if (t_cnt >= 6) a5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 40), a5); \
                if (t_cnt >= 7) a6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(qp + 48), a6); \
            } while (0)
            X12_FMC(bf16_lo8_to_f32(bf_a), 0);
            X12_FMC(bf16_hi8_to_f32(bf_a), stride_q);
            X12_FMC(bf16_lo8_to_f32(bf_b), stride_q * 2);
            X12_FMC(bf16_hi8_to_f32(bf_b), stride_q * 3);
            #undef X12_FMC
        }
    }

    out_dots[0] = hsum256_ps(a0);
    out_dots[1] = hsum256_ps(a1);
    out_dots[2] = hsum256_ps(a2);
    out_dots[3] = hsum256_ps(a3);
    out_dots[4] = hsum256_ps(a4);
    if (t_cnt >= 6) out_dots[5] = hsum256_ps(a5);
    if (t_cnt >= 7) out_dots[6] = hsum256_ps(a6);
    if (t_cnt >= 8) out_dots[7] = hsum256_ps(a7);
}

// ---- Swizzled X12 v3 (NX13) single-stream 48B M=1 kernels (linear X order 0,8,16,24!) ----
template <bool kZeroEsc>
static inline void dot_row_x12_v3_m1_avx2(
    const uint8_t* blk_row,
    __m256i vlut_hi,
    __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t esc_start,
    uint32_t n_blk,
    const float* x0,
    float* out_dot) noexcept {
    uint32_t ec = esc_start;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        if (b + 8u < n_blk) {
            _mm_prefetch(reinterpret_cast<const char*>(blk_row + static_cast<size_t>(b + 8u) * 48u), _MM_HINT_T0);
        }
        const uint8_t* p = blk_row + static_cast<size_t>(b) * 48u;
        __m256i bf_a, bf_b;
        decode_blk32_x12_bf_avx2<kZeroEsc>(p, p + 32u, vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
        const float* xp = x0 + static_cast<size_t>(b) * 32u;
        a0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_a), _mm256_loadu_ps(xp + 0), a0);
        a1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_a), _mm256_loadu_ps(xp + 8), a1);
        a2 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_b), _mm256_loadu_ps(xp + 16), a2);
        a3 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_b), _mm256_loadu_ps(xp + 24), a3);
    }
    *out_dot = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

template <bool kZeroEsc>
static inline void dot_row2_x12_v3_m1_avx2(
    const uint8_t* r0, uint32_t esc0,
    const uint8_t* r1, uint32_t esc1,
    __m256i vlut_hi, __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t n_blk,
    const float* x0,
    float* out0, float* out1) noexcept {
    uint32_t ec0 = esc0, ec1 = esc1;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        if (b + 8u < n_blk) {
            const size_t pfo = static_cast<size_t>(b + 8u) * 48u;
            _mm_prefetch(reinterpret_cast<const char*>(r0 + pfo), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + pfo), _MM_HINT_T0);
        }
        const size_t off = static_cast<size_t>(b) * 48u;
        const float* xp = x0 + static_cast<size_t>(b) * 32u;
        const __m256 xq0 = _mm256_loadu_ps(xp + 0);
        const __m256 xq1 = _mm256_loadu_ps(xp + 8);
        const __m256 xq2 = _mm256_loadu_ps(xp + 16);
        const __m256 xq3 = _mm256_loadu_ps(xp + 24);
        __m256i bf_a, bf_b;
        decode_blk32_x12_bf_avx2<kZeroEsc>(r0 + off, r0 + off + 32u, vlut_hi, vlut_lo, esc_delta, ec0, bf_a, bf_b);
        a0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_a), xq0, a0);
        a1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_a), xq1, a1);
        a0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_b), xq2, a0);
        a1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_b), xq3, a1);
        decode_blk32_x12_bf_avx2<kZeroEsc>(r1 + off, r1 + off + 32u, vlut_hi, vlut_lo, esc_delta, ec1, bf_a, bf_b);
        b0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_a), xq0, b0);
        b1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_a), xq1, b1);
        b0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_b), xq2, b0);
        b1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_b), xq3, b1);
    }
    *out0 = hsum256_ps(_mm256_add_ps(a0, a1));
    *out1 = hsum256_ps(_mm256_add_ps(b0, b1));
}

template <bool kZeroEsc>
static inline void dot_row4_x12_v3_m1_shiftmask_avx2(
    const uint8_t* r0, uint32_t esc0,
    const uint8_t* r1, uint32_t esc1,
    const uint8_t* r2, uint32_t esc2,
    const uint8_t* r3, uint32_t esc3,
    __m256i vlut_hi, __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t n_blk,
    const float* x0,
    float* out0, float* out1, float* out2, float* out3) noexcept {
    uint32_t ec0 = esc0, ec1 = esc1, ec2 = esc2, ec3 = esc3;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const __m256i mask_hi16 = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    for (uint32_t b = 0u; b < n_blk; ++b) {
        if ((b & 1u) == 0u && b + 8u < n_blk) {
            const size_t pfo = static_cast<size_t>(b + 8u) * 48u;
            _mm_prefetch(reinterpret_cast<const char*>(r0 + pfo), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r1 + pfo), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r2 + pfo), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r3 + pfo), _MM_HINT_T0);
        }
        const float* xp = x0 + static_cast<size_t>(b) * 32u;
        const __m256 q0 = _mm256_loadu_ps(xp + 0);
        const __m256 q1 = _mm256_loadu_ps(xp + 8);
        const __m256 lo01 = _mm256_permute2f128_ps(q0, q1, 0x20);
        const __m256 hi01 = _mm256_permute2f128_ps(q0, q1, 0x31);
        const __m256 xev0 = _mm256_shuffle_ps(lo01, hi01, 0x88);
        const __m256 xod0 = _mm256_shuffle_ps(lo01, hi01, 0xDD);
        const __m256 q2 = _mm256_loadu_ps(xp + 16);
        const __m256 q3 = _mm256_loadu_ps(xp + 24);
        const __m256 lo23 = _mm256_permute2f128_ps(q2, q3, 0x20);
        const __m256 hi23 = _mm256_permute2f128_ps(q2, q3, 0x31);
        const __m256 xev1 = _mm256_shuffle_ps(lo23, hi23, 0x88);
        const __m256 xod1 = _mm256_shuffle_ps(lo23, hi23, 0xDD);
        const size_t off = static_cast<size_t>(b) * 48u;
        __m256i bf_a, bf_b;
#define NX_X12_SM_ROW(rptr, ec_v, acc_v) do { \
    decode_blk32_x12_bf_avx2<kZeroEsc>((rptr) + off, (rptr) + off + 32u, vlut_hi, vlut_lo, esc_delta, (ec_v), bf_a, bf_b); \
    (acc_v) = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(bf_a, 16)), xev0, (acc_v)); \
    (acc_v) = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(bf_a, mask_hi16)), xod0, (acc_v)); \
    (acc_v) = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(bf_b, 16)), xev1, (acc_v)); \
    (acc_v) = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_and_si256(bf_b, mask_hi16)), xod1, (acc_v)); \
} while (0)
        NX_X12_SM_ROW(r0, ec0, a0);
        NX_X12_SM_ROW(r1, ec1, a1);
        NX_X12_SM_ROW(r2, ec2, a2);
        NX_X12_SM_ROW(r3, ec3, a3);
#undef NX_X12_SM_ROW
    }
    *out0 = hsum256_ps(a0);
    *out1 = hsum256_ps(a1);
    *out2 = hsum256_ps(a2);
    *out3 = hsum256_ps(a3);
}

template <bool kZeroEsc>
static inline void decode_k_tile_u16_v3_avx2(
    const uint8_t* blk_row,
    __m256i vlut_hi,
    __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t& ec,
    uint32_t b0,
    uint32_t bc,
    uint16_t* dst) noexcept {
    for (uint32_t j = 0u; j < bc; ++j) {
        const uint8_t* p = blk_row + static_cast<size_t>(b0 + j) * 48u;
        __m256i bf_a, bf_b;
        decode_blk32_x12_bf_avx2<kZeroEsc>(p, p + 32u, vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
        uint16_t* out = dst + static_cast<size_t>(j) * 32u;
        _mm_store_si128(reinterpret_cast<__m128i*>(out +  0), _mm256_castsi256_si128(bf_a));
        _mm_store_si128(reinterpret_cast<__m128i*>(out +  8), _mm256_extracti128_si256(bf_a, 1));
        _mm_store_si128(reinterpret_cast<__m128i*>(out + 16), _mm256_castsi256_si128(bf_b));
        _mm_store_si128(reinterpret_cast<__m128i*>(out + 24), _mm256_extracti128_si256(bf_b, 1));
    }
}

static inline __m256 bf16_u16_8_to_f32_avx2(const uint16_t* p) noexcept {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(p))), 16));
}

template <bool kZeroEsc, bool kInterleaved48>
static inline void decode_k_tile_linear_avx2(
    const uint8_t* row_a,
    const uint8_t* row_b,
    __m256i vlut_hi,
    __m256i vlut_lo,
    const uint8_t* esc_delta,
    uint32_t& ec,
    uint32_t b0,
    uint32_t bc,
    float* dst) noexcept {
    for (uint32_t j = 0u; j < bc; ++j) {
        const uint32_t b = b0 + j;
        const uint8_t* p_a;
        const uint8_t* p_b;
        if constexpr (kInterleaved48) {
            p_a = row_a + static_cast<size_t>(b) * 48u;
            p_b = p_a + 32u;
        } else {
            p_a = row_a + static_cast<size_t>(b) * 32u;
            p_b = row_b + static_cast<size_t>(b) * 16u;
        }
        __m256i bf_a, bf_b;
        decode_blk32_x12_bf_avx2<kZeroEsc>(p_a, p_b, vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
        float* out = dst + static_cast<size_t>(j) * 32u;
        if constexpr (kInterleaved48) {
            _mm256_store_ps(out +  0, bf16_lo8_to_f32(bf_a));
            _mm256_store_ps(out +  8, bf16_hi8_to_f32(bf_a));
            _mm256_store_ps(out + 16, bf16_lo8_to_f32(bf_b));
            _mm256_store_ps(out + 24, bf16_hi8_to_f32(bf_b));
        } else {
            _mm256_store_ps(out +  0, bf16_lo8_to_f32(bf_a));
            _mm256_store_ps(out + 16, bf16_hi8_to_f32(bf_a));
            _mm256_store_ps(out +  8, bf16_lo8_to_f32(bf_b));
            _mm256_store_ps(out + 24, bf16_hi8_to_f32(bf_b));
        }
    }
}

template <bool kZeroEsc>
static void exec_x12_v3_prepacked_impl(const NexusX12V3Header* vh,
                                       const uint8_t* v3_blob,
                                       const float* x_pack_base,
                                       const float* const* x_ptrs,
                                       float* const* y_ptrs,
                                       int n_toks,
                                       int cols,
                                       int row_begin,
                                       int row_end,
                                       size_t chunk_stride_floats,
                                       bool overwrite) noexcept {
    const uint32_t n_blk = static_cast<uint32_t>(cols) / 32u;
    const uint8_t* blk_base = v3_blob + vh->blk_data_off;
    const uint32_t* ero = reinterpret_cast<const uint32_t*>(v3_blob + vh->esc_row_off_off);
    const uint8_t* ed = v3_blob + vh->esc_delta_off;
    const size_t row_stride = static_cast<size_t>(n_blk) * 48u;

    __m256i lut_hi, lut_lo;
    build_exp_lut_hilo(vh->exp_lut16, lut_hi, lut_lo);

    if (n_toks == 1) {
        const float* x0 = x_ptrs[0];
        float* y0 = y_ptrs[0];
        int r = row_begin;
        // NR=4 shift+mask M=1 loop (zero vextracti128/vpmovzxwd, 4x X reuse!).
        for (; r + 3 < row_end; r += 4) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            dot_row4_x12_v3_m1_shiftmask_avx2<kZeroEsc>(
                blk_base + static_cast<size_t>(r + 0) * row_stride, ero[r + 0],
                blk_base + static_cast<size_t>(r + 1) * row_stride, ero[r + 1],
                blk_base + static_cast<size_t>(r + 2) * row_stride, ero[r + 2],
                blk_base + static_cast<size_t>(r + 3) * row_stride, ero[r + 3],
                lut_hi, lut_lo, ed, n_blk, x0, &d0, &d1, &d2, &d3);
            if (overwrite) { y0[r] = d0; y0[r + 1] = d1; y0[r + 2] = d2; y0[r + 3] = d3; }
            else { y0[r] += d0; y0[r + 1] += d1; y0[r + 2] += d2; y0[r + 3] += d3; }
        }
        for (; r + 1 < row_end; r += 2) {
            float d0 = 0.0f, d1 = 0.0f;
            dot_row2_x12_v3_m1_avx2<kZeroEsc>(
                blk_base + static_cast<size_t>(r) * row_stride, ero[r],
                blk_base + static_cast<size_t>(r + 1) * row_stride, ero[r + 1],
                lut_hi, lut_lo, ed, n_blk, x0, &d0, &d1);
            if (overwrite) { y0[r] = d0; y0[r + 1] = d1; }
            else { y0[r] += d0; y0[r + 1] += d1; }
        }
        if (r < row_end) {
            float d0 = 0.0f;
            dot_row_x12_v3_m1_avx2<kZeroEsc>(
                blk_base + static_cast<size_t>(r) * row_stride,
                lut_hi, lut_lo, ed, ero[r], n_blk, x0, &d0);
            if (overwrite) y0[r] = d0; else y0[r] += d0;
        }
        return;
    }

    constexpr int kMB = 8;
    constexpr uint32_t kBkTile = 16u;
    const int n_chunks = (n_toks + kMB - 1) / kMB;
    alignas(64) uint16_t u_tile[2][kBkTile * 32u];
    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * kMB;
        const int tc = std::min(kMB, n_toks - t0);
        const float* xp_c = x_pack_base ? (x_pack_base + static_cast<size_t>(c) * chunk_stride_floats) : nullptr;
        int r = row_begin;
        if (tc >= 4) {
            // kBkTile=16 uint16_t u_tile[2][512] with outer-K YMM accum (2 KiB L1d, 0 spills, single hsum!).
            for (; r + 1 < row_end; r += 2) {
                const uint8_t* rp0 = blk_base + static_cast<size_t>(r + 0) * row_stride;
                const uint8_t* rp1 = blk_base + static_cast<size_t>(r + 1) * row_stride;
                uint32_t ec0 = ero[r + 0], ec1 = ero[r + 1];
                alignas(32) float acc_y[2][kMB][8]{};
                if (tc == 4) {
                    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                    __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
                    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                    __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
                    for (uint32_t b0 = 0u; b0 < n_blk; b0 += kBkTile) {
                        const uint32_t bc = std::min<uint32_t>(kBkTile, n_blk - b0);
                        const uint32_t bk = bc * 32u;
                        const size_t k0 = static_cast<size_t>(b0) * 32u;
                        if (b0 + kBkTile < n_blk) {
                            const size_t pfo = static_cast<size_t>(b0 + kBkTile) * 48u;
                            _mm_prefetch(reinterpret_cast<const char*>(rp0 + pfo), _MM_HINT_T0);
                            _mm_prefetch(reinterpret_cast<const char*>(rp1 + pfo), _MM_HINT_T0);
                        }
                        decode_k_tile_u16_v3_avx2<kZeroEsc>(rp0, lut_hi, lut_lo, ed, ec0, b0, bc, u_tile[0]);
                        decode_k_tile_u16_v3_avx2<kZeroEsc>(rp1, lut_hi, lut_lo, ed, ec1, b0, bc, u_tile[1]);
                        const float* x0 = x_ptrs[t0 + 0] + k0;
                        const float* x1 = x_ptrs[t0 + 1] + k0;
                        const float* x2 = x_ptrs[t0 + 2] + k0;
                        const float* x3 = x_ptrs[t0 + 3] + k0;
                        for (uint32_t kk = 0u; kk < bk; kk += 8u) {
                            const __m256 w0 = bf16_u16_8_to_f32_avx2(u_tile[0] + kk);
                            const __m256 w1 = bf16_u16_8_to_f32_avx2(u_tile[1] + kk);
                            __m256 xv = _mm256_loadu_ps(x0 + kk);
                            a00 = _mm256_fmadd_ps(w0, xv, a00); a10 = _mm256_fmadd_ps(w1, xv, a10);
                            xv = _mm256_loadu_ps(x1 + kk);
                            a01 = _mm256_fmadd_ps(w0, xv, a01); a11 = _mm256_fmadd_ps(w1, xv, a11);
                            xv = _mm256_loadu_ps(x2 + kk);
                            a02 = _mm256_fmadd_ps(w0, xv, a02); a12 = _mm256_fmadd_ps(w1, xv, a12);
                            xv = _mm256_loadu_ps(x3 + kk);
                            a03 = _mm256_fmadd_ps(w0, xv, a03); a13 = _mm256_fmadd_ps(w1, xv, a13);
                        }
                    }
                    const float d00 = hsum256_ps(a00), d10 = hsum256_ps(a10);
                    const float d01 = hsum256_ps(a01), d11 = hsum256_ps(a11);
                    const float d02 = hsum256_ps(a02), d12 = hsum256_ps(a12);
                    const float d03 = hsum256_ps(a03), d13 = hsum256_ps(a13);
                    if (overwrite) {
                        y_ptrs[t0 + 0][r + 0] = d00; y_ptrs[t0 + 0][r + 1] = d10;
                        y_ptrs[t0 + 1][r + 0] = d01; y_ptrs[t0 + 1][r + 1] = d11;
                        y_ptrs[t0 + 2][r + 0] = d02; y_ptrs[t0 + 2][r + 1] = d12;
                        y_ptrs[t0 + 3][r + 0] = d03; y_ptrs[t0 + 3][r + 1] = d13;
                    } else {
                        y_ptrs[t0 + 0][r + 0] += d00; y_ptrs[t0 + 0][r + 1] += d10;
                        y_ptrs[t0 + 1][r + 0] += d01; y_ptrs[t0 + 1][r + 1] += d11;
                        y_ptrs[t0 + 2][r + 0] += d02; y_ptrs[t0 + 2][r + 1] += d12;
                        y_ptrs[t0 + 3][r + 0] += d03; y_ptrs[t0 + 3][r + 1] += d13;
                    }
                    continue;
                }
                for (uint32_t b0 = 0u; b0 < n_blk; b0 += kBkTile) {
                    const uint32_t bc = std::min<uint32_t>(kBkTile, n_blk - b0);
                    const uint32_t bk = bc * 32u;
                    const size_t k0 = static_cast<size_t>(b0) * 32u;
                    if (b0 + kBkTile < n_blk) {
                        const size_t pfo = static_cast<size_t>(b0 + kBkTile) * 48u;
                        _mm_prefetch(reinterpret_cast<const char*>(rp0 + pfo), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(rp1 + pfo), _MM_HINT_T0);
                    }
                    decode_k_tile_u16_v3_avx2<kZeroEsc>(rp0, lut_hi, lut_lo, ed, ec0, b0, bc, u_tile[0]);
                    decode_k_tile_u16_v3_avx2<kZeroEsc>(rp1, lut_hi, lut_lo, ed, ec1, b0, bc, u_tile[1]);
                    int m0 = 0;
                    for (; m0 + 4 <= tc; m0 += 4) {
                        const float* x0 = x_ptrs[t0 + m0 + 0] + k0;
                        const float* x1 = x_ptrs[t0 + m0 + 1] + k0;
                        const float* x2 = x_ptrs[t0 + m0 + 2] + k0;
                        const float* x3 = x_ptrs[t0 + m0 + 3] + k0;
                        __m256 a00 = _mm256_load_ps(acc_y[0][m0 + 0]), a01 = _mm256_load_ps(acc_y[0][m0 + 1]);
                        __m256 a02 = _mm256_load_ps(acc_y[0][m0 + 2]), a03 = _mm256_load_ps(acc_y[0][m0 + 3]);
                        __m256 a10 = _mm256_load_ps(acc_y[1][m0 + 0]), a11 = _mm256_load_ps(acc_y[1][m0 + 1]);
                        __m256 a12 = _mm256_load_ps(acc_y[1][m0 + 2]), a13 = _mm256_load_ps(acc_y[1][m0 + 3]);
                        for (uint32_t kk = 0u; kk < bk; kk += 8u) {
                            const __m256 w0 = bf16_u16_8_to_f32_avx2(u_tile[0] + kk);
                            const __m256 w1 = bf16_u16_8_to_f32_avx2(u_tile[1] + kk);
                            __m256 xv = _mm256_loadu_ps(x0 + kk);
                            a00 = _mm256_fmadd_ps(w0, xv, a00); a10 = _mm256_fmadd_ps(w1, xv, a10);
                            xv = _mm256_loadu_ps(x1 + kk);
                            a01 = _mm256_fmadd_ps(w0, xv, a01); a11 = _mm256_fmadd_ps(w1, xv, a11);
                            xv = _mm256_loadu_ps(x2 + kk);
                            a02 = _mm256_fmadd_ps(w0, xv, a02); a12 = _mm256_fmadd_ps(w1, xv, a12);
                            xv = _mm256_loadu_ps(x3 + kk);
                            a03 = _mm256_fmadd_ps(w0, xv, a03); a13 = _mm256_fmadd_ps(w1, xv, a13);
                        }
                        _mm256_store_ps(acc_y[0][m0 + 0], a00); _mm256_store_ps(acc_y[0][m0 + 1], a01);
                        _mm256_store_ps(acc_y[0][m0 + 2], a02); _mm256_store_ps(acc_y[0][m0 + 3], a03);
                        _mm256_store_ps(acc_y[1][m0 + 0], a10); _mm256_store_ps(acc_y[1][m0 + 1], a11);
                        _mm256_store_ps(acc_y[1][m0 + 2], a12); _mm256_store_ps(acc_y[1][m0 + 3], a13);
                    }
                    for (; m0 < tc; ++m0) {
                        const float* xm = x_ptrs[t0 + m0] + k0;
                        __m256 a0 = _mm256_load_ps(acc_y[0][m0]), a1 = _mm256_load_ps(acc_y[1][m0]);
                        for (uint32_t kk = 0u; kk < bk; kk += 8u) {
                            const __m256 xv = _mm256_loadu_ps(xm + kk);
                            a0 = _mm256_fmadd_ps(bf16_u16_8_to_f32_avx2(u_tile[0] + kk), xv, a0);
                            a1 = _mm256_fmadd_ps(bf16_u16_8_to_f32_avx2(u_tile[1] + kk), xv, a1);
                        }
                        _mm256_store_ps(acc_y[0][m0], a0);
                        _mm256_store_ps(acc_y[1][m0], a1);
                    }
                }
                if (overwrite) {
                    for (int k = 0; k < tc; ++k) {
                        y_ptrs[t0 + k][r + 0] = hsum256_ps(_mm256_load_ps(acc_y[0][k]));
                        y_ptrs[t0 + k][r + 1] = hsum256_ps(_mm256_load_ps(acc_y[1][k]));
                    }
                } else {
                    for (int k = 0; k < tc; ++k) {
                        y_ptrs[t0 + k][r + 0] += hsum256_ps(_mm256_load_ps(acc_y[0][k]));
                        y_ptrs[t0 + k][r + 1] += hsum256_ps(_mm256_load_ps(acc_y[1][k]));
                    }
                }
            }
        }
        for (; r < row_end; ++r) {
            const uint8_t* row_ptr = blk_base + static_cast<size_t>(r) * row_stride;
            const uint32_t es = ero[r];
            float dd[kMB]{};
            if (tc == 1) {
                dot_row_x12_v3_m1_avx2<kZeroEsc>(row_ptr, lut_hi, lut_lo, ed, es, n_blk, x_ptrs[t0], dd);
            } else if (tc >= 4 && !xp_c) {
                uint32_t ec0 = es;
                alignas(32) float acc_y1[kMB][8]{};
                for (uint32_t b0 = 0u; b0 < n_blk; b0 += kBkTile) {
                    const uint32_t bc = std::min<uint32_t>(kBkTile, n_blk - b0);
                    const uint32_t bk = bc * 32u;
                    const size_t k0 = static_cast<size_t>(b0) * 32u;
                    decode_k_tile_u16_v3_avx2<kZeroEsc>(row_ptr, lut_hi, lut_lo, ed, ec0, b0, bc, u_tile[0]);
                    for (int k = 0; k < tc; ++k) {
                        const float* xm = x_ptrs[t0 + k] + k0;
                        __m256 a0 = _mm256_load_ps(acc_y1[k]);
                        for (uint32_t kk = 0u; kk < bk; kk += 8u) {
                            a0 = _mm256_fmadd_ps(bf16_u16_8_to_f32_avx2(u_tile[0] + kk), _mm256_loadu_ps(xm + kk), a0);
                        }
                        _mm256_store_ps(acc_y1[k], a0);
                    }
                }
                for (int k = 0; k < tc; ++k) dd[k] = hsum256_ps(_mm256_load_ps(acc_y1[k]));
            } else {
                dot_row_x12_packed_impl_avx2<kZeroEsc, true>(row_ptr, nullptr, lut_hi, lut_lo, ed, es, n_blk, xp_c, tc, dd);
            }
            if (overwrite) {
                for (int k = 0; k < tc; ++k) y_ptrs[t0 + k][r] = dd[k];
            } else {
                for (int k = 0; k < tc; ++k) y_ptrs[t0 + k][r] += dd[k];
            }
        }
    }
}

}  // namespace

void nexus_x12_pack_x_linear_avx2(const float* const* x_ptrs,
                                  int n_toks,
                                  uint32_t cols,
                                  float* dst,
                                  size_t chunk_stride_floats) noexcept {
    if (!x_ptrs || !dst || n_toks <= 0 || cols == 0u) return;
    constexpr int kMB = 8;
    const uint32_t n_blk = cols / 32u;
    const int n_chunks = (n_toks + kMB - 1) / kMB;
    for (int c = 0; c < n_chunks; ++c) {
        const int t0 = c * kMB;
        const int tc = std::min(kMB, n_toks - t0);
        if (tc <= 1) continue;
        float* out = dst + static_cast<size_t>(c) * chunk_stride_floats;
        for (uint32_t b = 0u; b < n_blk; ++b) {
            const size_t boff = static_cast<size_t>(b) * 32u;
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const size_t qoff = boff + static_cast<size_t>(qi) * 8u;
                for (int k = 0; k < tc; ++k) {
                    _mm256_storeu_ps(out, _mm256_loadu_ps(x_ptrs[t0 + k] + qoff));
                    out += 8;
                }
            }
        }
    }
}

void nexus_x12_gemm_v3_prepacked_avx2(const uint8_t* v3_blob,
                                      const float* x_pack_base,
                                      const float* const* x_ptrs,
                                      float* const* y_ptrs,
                                      int n_toks,
                                      int cols,
                                      int row_begin,
                                      int row_end,
                                      size_t chunk_stride_floats,
                                      bool overwrite) noexcept {
    if (!v3_blob || !x_ptrs || !y_ptrs || n_toks <= 0 || cols <= 0 || row_begin >= row_end) return;
    const auto* vh = reinterpret_cast<const NexusX12V3Header*>(v3_blob);
    if (vh->n_esc == 0u) {
        exec_x12_v3_prepacked_impl<true>(vh, v3_blob, x_pack_base, x_ptrs, y_ptrs,
                                         n_toks, cols, row_begin, row_end, chunk_stride_floats, overwrite);
    } else {
        exec_x12_v3_prepacked_impl<false>(vh, v3_blob, x_pack_base, x_ptrs, y_ptrs,
                                          n_toks, cols, row_begin, row_end, chunk_stride_floats, overwrite);
    }
}

void nexus_x12_expert_gate_up_swiglu_batch_avx2(const uint8_t* gate_nx12,
                                                const uint8_t* up_nx12,
                                                const float* const* x_ptrs,
                                                float* const* inter_ptrs,
                                                int n_toks,
                                                int hidden_dim,
                                                int ffn_begin,
                                                int ffn_end) noexcept {
    if (!gate_nx12 || !up_nx12 || !x_ptrs || !inter_ptrs || n_toks <= 0 || hidden_dim <= 0 || ffn_begin >= ffn_end) {
        return;
    }
    if ((hidden_dim % 32) != 0) {
        nexus_x12_expert_gate_up_swiglu_batch_scalar(
            gate_nx12, up_nx12, x_ptrs, inter_ptrs, n_toks, hidden_dim, ffn_begin, ffn_end);
        return;
    }

    const auto* gh = reinterpret_cast<const NexusX12MatHeader*>(gate_nx12);
    const auto* uh = reinterpret_cast<const NexusX12MatHeader*>(up_nx12);
    const uint32_t n_blk = static_cast<uint32_t>(hidden_dim) / 32u;
    const bool g_zero = (gh->n_esc == 0u);
    const bool u_zero = (uh->n_esc == 0u);

    const uint8_t* g_pa = gate_nx12 + gh->plane_a_off;
    const uint8_t* g_pb = gate_nx12 + gh->plane_b_off;
    const uint32_t* g_ero = reinterpret_cast<const uint32_t*>(gate_nx12 + gh->esc_row_off_off);
    const uint8_t* g_ed = gate_nx12 + gh->esc_delta_off;

    const uint8_t* u_pa = up_nx12 + uh->plane_a_off;
    const uint8_t* u_pb = up_nx12 + uh->plane_b_off;
    const uint32_t* u_ero = reinterpret_cast<const uint32_t*>(up_nx12 + uh->esc_row_off_off);
    const uint8_t* u_ed = up_nx12 + uh->esc_delta_off;

    __m256i glut_hi, glut_lo, ulut_hi, ulut_lo;
    build_exp_lut_hilo(gh->exp_lut16, glut_hi, glut_lo);
    build_exp_lut_hilo(uh->exp_lut16, ulut_hi, ulut_lo);

    const size_t pa_stride = static_cast<size_t>(hidden_dim);
    const size_t pb_stride = static_cast<size_t>(hidden_dim / 2);

    if (n_toks == 1) {
        const float* x0 = x_ptrs[0];
        float* y0 = inter_ptrs[0];
        int r = ffn_begin;
        for (; r + 1 < ffn_end; r += 2) {
            float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            if (g_zero) {
                dot_row2_x12_m1_avx2<true>(g_pa + static_cast<size_t>(r) * pa_stride, g_pb + static_cast<size_t>(r) * pb_stride, 0u,
                                           g_pa + static_cast<size_t>(r + 1) * pa_stride, g_pb + static_cast<size_t>(r + 1) * pb_stride, 0u,
                                           glut_hi, glut_lo, g_ed, n_blk, x0, &g0, &g1);
            } else {
                dot_row2_x12_m1_avx2<false>(g_pa + static_cast<size_t>(r) * pa_stride, g_pb + static_cast<size_t>(r) * pb_stride, g_ero[r],
                                            g_pa + static_cast<size_t>(r + 1) * pa_stride, g_pb + static_cast<size_t>(r + 1) * pb_stride, g_ero[r + 1],
                                            glut_hi, glut_lo, g_ed, n_blk, x0, &g0, &g1);
            }
            if (u_zero) {
                dot_row2_x12_m1_avx2<true>(u_pa + static_cast<size_t>(r) * pa_stride, u_pb + static_cast<size_t>(r) * pb_stride, 0u,
                                           u_pa + static_cast<size_t>(r + 1) * pa_stride, u_pb + static_cast<size_t>(r + 1) * pb_stride, 0u,
                                           ulut_hi, ulut_lo, u_ed, n_blk, x0, &u0, &u1);
            } else {
                dot_row2_x12_m1_avx2<false>(u_pa + static_cast<size_t>(r) * pa_stride, u_pb + static_cast<size_t>(r) * pb_stride, u_ero[r],
                                            u_pa + static_cast<size_t>(r + 1) * pa_stride, u_pb + static_cast<size_t>(r + 1) * pb_stride, u_ero[r + 1],
                                            ulut_hi, ulut_lo, u_ed, n_blk, x0, &u0, &u1);
            }
            y0[r]     = (g0 / (1.0f + std::exp(-g0))) * u0;
            y0[r + 1] = (g1 / (1.0f + std::exp(-g1))) * u1;
        }
        if (r < ffn_end) {
            float g0 = 0.0f, u0 = 0.0f;
            if (g_zero) dot_row_x12_m1_avx2<true>(g_pa + static_cast<size_t>(r) * pa_stride, g_pb + static_cast<size_t>(r) * pb_stride, glut_hi, glut_lo, g_ed, 0u, n_blk, x0, &g0);
            else dot_row_x12_m1_avx2<false>(g_pa + static_cast<size_t>(r) * pa_stride, g_pb + static_cast<size_t>(r) * pb_stride, glut_hi, glut_lo, g_ed, g_ero[r], n_blk, x0, &g0);
            if (u_zero) dot_row_x12_m1_avx2<true>(u_pa + static_cast<size_t>(r) * pa_stride, u_pb + static_cast<size_t>(r) * pb_stride, ulut_hi, ulut_lo, u_ed, 0u, n_blk, x0, &u0);
            else dot_row_x12_m1_avx2<false>(u_pa + static_cast<size_t>(r) * pa_stride, u_pb + static_cast<size_t>(r) * pb_stride, ulut_hi, ulut_lo, u_ed, u_ero[r], n_blk, x0, &u0);
            y0[r] = (g0 / (1.0f + std::exp(-g0))) * u0;
        }
        return;
    }

    constexpr int kRB = 4;
    constexpr int kMB = 8;
    constexpr int kPackBatch = 32;
    thread_local AlignedPackBuf tl_xpack;
    for (int t_base = 0; t_base < n_toks; t_base += kPackBatch) {
        const int bt = std::min(kPackBatch, n_toks - t_base);
        const int n_chunks = (bt + kMB - 1) / kMB;
        const size_t chunk_stride = static_cast<size_t>(n_blk) * 32u * kMB + 16u;
        float* x_pack_base = tl_xpack.ensure(static_cast<size_t>(n_chunks) * chunk_stride);
        if (!x_pack_base) return;
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = t_base + c * kMB;
            const int tc = std::min(kMB, n_toks - t0);
            pack_x_qorder_avx2(x_ptrs + t0, tc, n_blk, x_pack_base + static_cast<size_t>(c) * chunk_stride);
        }
        for (int r0 = ffn_begin; r0 < ffn_end; r0 += kRB) {
            const int r_end = std::min(r0 + kRB, ffn_end);
            for (int r = r0; r < r_end; ++r) {
                const uint8_t* g_pa_r = g_pa + static_cast<size_t>(r) * pa_stride;
                const uint8_t* g_pb_r = g_pb + static_cast<size_t>(r) * pb_stride;
                const uint8_t* u_pa_r = u_pa + static_cast<size_t>(r) * pa_stride;
                const uint8_t* u_pb_r = u_pb + static_cast<size_t>(r) * pb_stride;
                const uint32_t g_es = g_ero[r];
                const uint32_t u_es = u_ero[r];
                for (int c = 0; c < n_chunks; ++c) {
                    const int t0 = t_base + c * kMB;
                    const int tc = std::min(kMB, n_toks - t0);
                    const float* xp_c = x_pack_base + static_cast<size_t>(c) * chunk_stride;
                    float gd[kMB]{};
                    float ud[kMB]{};
                    if (tc == 1) {
                        if (g_zero) dot_row_x12_m1_avx2<true>(g_pa_r, g_pb_r, glut_hi, glut_lo, g_ed, 0u, n_blk, x_ptrs[t0], gd);
                        else dot_row_x12_m1_avx2<false>(g_pa_r, g_pb_r, glut_hi, glut_lo, g_ed, g_es, n_blk, x_ptrs[t0], gd);
                        if (u_zero) dot_row_x12_m1_avx2<true>(u_pa_r, u_pb_r, ulut_hi, ulut_lo, u_ed, 0u, n_blk, x_ptrs[t0], ud);
                        else dot_row_x12_m1_avx2<false>(u_pa_r, u_pb_r, ulut_hi, ulut_lo, u_ed, u_es, n_blk, x_ptrs[t0], ud);
                    } else {
                        if (g_zero) dot_row_x12_packed_impl_avx2<true, false>(g_pa_r, g_pb_r, glut_hi, glut_lo, g_ed, 0u, n_blk, xp_c, tc, gd);
                        else dot_row_x12_packed_impl_avx2<false, false>(g_pa_r, g_pb_r, glut_hi, glut_lo, g_ed, g_es, n_blk, xp_c, tc, gd);
                        if (u_zero) dot_row_x12_packed_impl_avx2<true, false>(u_pa_r, u_pb_r, ulut_hi, ulut_lo, u_ed, 0u, n_blk, xp_c, tc, ud);
                        else dot_row_x12_packed_impl_avx2<false, false>(u_pa_r, u_pb_r, ulut_hi, ulut_lo, u_ed, u_es, n_blk, xp_c, tc, ud);
                    }
                    for (int k = 0; k < tc; ++k) {
                        const float g = gd[k];
                        const float silu_g = g / (1.0f + std::exp(-g));
                        inter_ptrs[t0 + k][r] = silu_g * ud[k];
                    }
                }
            }
        }
    }
}

void nexus_x12_expert_down_batch_avx2(const uint8_t* down_nx12,
                                      const float* const* inter_ptrs,
                                      const float* weights,
                                      float* const* y_ptrs,
                                      int n_toks,
                                      int ffn_dim,
                                      int h_begin,
                                      int h_end,
                                      bool overwrite) noexcept {
    if (!down_nx12 || !inter_ptrs || !weights || !y_ptrs || n_toks <= 0 || ffn_dim <= 0 || h_begin >= h_end) {
        return;
    }
    if ((ffn_dim % 32) != 0) {
        nexus_x12_expert_down_batch_scalar(
            down_nx12, inter_ptrs, weights, y_ptrs, n_toks, ffn_dim, h_begin, h_end, overwrite);
        return;
    }

    const auto* dh = reinterpret_cast<const NexusX12MatHeader*>(down_nx12);
    const uint32_t n_blk = static_cast<uint32_t>(ffn_dim) / 32u;
    const bool is_v3 = nexus_x12_is_v3_blob(down_nx12);
    const bool d_zero = is_v3
        ? (reinterpret_cast<const NexusX12V3Header*>(down_nx12)->n_esc == 0u)
        : (dh->n_esc == 0u);

    if (is_v3) {
        constexpr int kMB = 8;
        constexpr int kPackBatch = 32;
        const size_t chunk_stride = static_cast<size_t>(n_blk) * 32u * kMB + 16u;
        thread_local AlignedPackBuf tl_xpack;
        for (int t_base = 0; t_base < n_toks; t_base += kPackBatch) {
            const int bt = std::min(kPackBatch, n_toks - t_base);
            float* xp_base = nullptr;
            if (bt > 1) {
                const int n_chunks = (bt + kMB - 1) / kMB;
                xp_base = tl_xpack.ensure(static_cast<size_t>(n_chunks) * chunk_stride);
                if (!xp_base) return;
                nexus_x12_pack_x_linear_avx2(inter_ptrs + t_base, bt, static_cast<uint32_t>(ffn_dim), xp_base, chunk_stride);
            }
            const auto* vh = reinterpret_cast<const NexusX12V3Header*>(down_nx12);
            if (d_zero) {
                exec_x12_v3_prepacked_impl<true>(vh, down_nx12, xp_base, inter_ptrs + t_base, y_ptrs + t_base,
                                                 bt, ffn_dim, h_begin, h_end, chunk_stride, overwrite);
            } else {
                exec_x12_v3_prepacked_impl<false>(vh, down_nx12, xp_base, inter_ptrs + t_base, y_ptrs + t_base,
                                                  bt, ffn_dim, h_begin, h_end, chunk_stride, overwrite);
            }
            if (overwrite) {
                for (int k = 0; k < bt; ++k) {
                    if (weights[t_base + k] != 1.0f) {
                        const float wk = weights[t_base + k];
                        float* yp = y_ptrs[t_base + k];
                        for (int r = h_begin; r < h_end; ++r) yp[r] *= wk;
                    }
                }
            }
        }
        return;
    }

    const uint8_t* d_pa = down_nx12 + dh->plane_a_off;
    const uint8_t* d_pb = down_nx12 + dh->plane_b_off;
    const uint32_t* d_ero = reinterpret_cast<const uint32_t*>(down_nx12 + dh->esc_row_off_off);
    const uint8_t* d_ed = down_nx12 + dh->esc_delta_off;

    __m256i dlut_hi, dlut_lo;
    build_exp_lut_hilo(dh->exp_lut16, dlut_hi, dlut_lo);

    const size_t pa_stride = static_cast<size_t>(ffn_dim);
    const size_t pb_stride = static_cast<size_t>(ffn_dim / 2);

    if (n_toks == 1) {
        const float* x0 = inter_ptrs[0];
        const float w0 = weights[0];
        float* y0 = y_ptrs[0];
        int r = h_begin;
        for (; r + 1 < h_end; r += 2) {
            float d0 = 0.0f, d1 = 0.0f;
            if (d_zero) {
                dot_row2_x12_m1_avx2<true>(d_pa + static_cast<size_t>(r) * pa_stride, d_pb + static_cast<size_t>(r) * pb_stride, 0u,
                                           d_pa + static_cast<size_t>(r + 1) * pa_stride, d_pb + static_cast<size_t>(r + 1) * pb_stride, 0u,
                                           dlut_hi, dlut_lo, d_ed, n_blk, x0, &d0, &d1);
            } else {
                dot_row2_x12_m1_avx2<false>(d_pa + static_cast<size_t>(r) * pa_stride, d_pb + static_cast<size_t>(r) * pb_stride, d_ero[r],
                                            d_pa + static_cast<size_t>(r + 1) * pa_stride, d_pb + static_cast<size_t>(r + 1) * pb_stride, d_ero[r + 1],
                                            dlut_hi, dlut_lo, d_ed, n_blk, x0, &d0, &d1);
            }
            if (overwrite) { y0[r] = w0 * d0; y0[r + 1] = w0 * d1; }
            else { y0[r] += w0 * d0; y0[r + 1] += w0 * d1; }
        }
        if (r < h_end) {
            float d0 = 0.0f;
            if (d_zero) dot_row_x12_m1_avx2<true>(d_pa + static_cast<size_t>(r) * pa_stride, d_pb + static_cast<size_t>(r) * pb_stride, dlut_hi, dlut_lo, d_ed, 0u, n_blk, x0, &d0);
            else dot_row_x12_m1_avx2<false>(d_pa + static_cast<size_t>(r) * pa_stride, d_pb + static_cast<size_t>(r) * pb_stride, dlut_hi, dlut_lo, d_ed, d_ero[r], n_blk, x0, &d0);
            if (overwrite) y0[r] = w0 * d0; else y0[r] += w0 * d0;
        }
        return;
    }

    constexpr int kRB = 4;
    constexpr int kMB = 8;
    constexpr int kPackBatch = 32;
    thread_local AlignedPackBuf tl_xpack;
    for (int t_base = 0; t_base < n_toks; t_base += kPackBatch) {
        const int bt = std::min(kPackBatch, n_toks - t_base);
        const int n_chunks = (bt + kMB - 1) / kMB;
        const size_t chunk_stride = static_cast<size_t>(n_blk) * 32u * kMB + 16u;
        float* x_pack_base = tl_xpack.ensure(static_cast<size_t>(n_chunks) * chunk_stride);
        if (!x_pack_base) return;
        for (int c = 0; c < n_chunks; ++c) {
            const int t0 = t_base + c * kMB;
            const int tc = std::min(kMB, n_toks - t0);
            pack_x_qorder_avx2(inter_ptrs + t0, tc, n_blk, x_pack_base + static_cast<size_t>(c) * chunk_stride);
        }
        for (int r0 = h_begin; r0 < h_end; r0 += kRB) {
            const int r_end = std::min(r0 + kRB, h_end);
            for (int r = r0; r < r_end; ++r) {
                const uint8_t* d_pa_r = d_pa + static_cast<size_t>(r) * pa_stride;
                const uint8_t* d_pb_r = d_pb + static_cast<size_t>(r) * pb_stride;
                const uint32_t d_es = d_ero[r];
                for (int c = 0; c < n_chunks; ++c) {
                    const int t0 = t_base + c * kMB;
                    const int tc = std::min(kMB, n_toks - t0);
                    const float* xp_c = x_pack_base + static_cast<size_t>(c) * chunk_stride;
                    float dd[kMB]{};
                    if (tc == 1) {
                        if (d_zero) dot_row_x12_m1_avx2<true>(d_pa_r, d_pb_r, dlut_hi, dlut_lo, d_ed, 0u, n_blk, inter_ptrs[t0], dd);
                        else dot_row_x12_m1_avx2<false>(d_pa_r, d_pb_r, dlut_hi, dlut_lo, d_ed, d_es, n_blk, inter_ptrs[t0], dd);
                    } else {
                        if (d_zero) dot_row_x12_packed_impl_avx2<true, false>(d_pa_r, d_pb_r, dlut_hi, dlut_lo, d_ed, 0u, n_blk, xp_c, tc, dd);
                        else dot_row_x12_packed_impl_avx2<false, false>(d_pa_r, d_pb_r, dlut_hi, dlut_lo, d_ed, d_es, n_blk, xp_c, tc, dd);
                    }
                    if (overwrite) {
                        for (int k = 0; k < tc; ++k) y_ptrs[t0 + k][r] = weights[t0 + k] * dd[k];
                    } else {
                        for (int k = 0; k < tc; ++k) y_ptrs[t0 + k][r] += weights[t0 + k] * dd[k];
                    }
                }
            }
        }
    }
}

}  // namespace nexus::kernels
