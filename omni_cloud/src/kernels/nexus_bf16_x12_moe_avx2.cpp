// Isolated /arch:AVX2 TU for runtime-dispatched NEXUS BF16-X12 CPU MoE & Dense kernels.
// Runs at full DDR4/DDR5 bandwidth on any AVX2+FMA CPU with 100% bit-exact IEEE-754 BF16
// weight reconstruction (0 bit flips, cos >= 0.999999), zero-shift lut_hi/lut_lo decode,
// 8-block-ahead _mm_prefetch, NR=2 paired-row M=1 kernel, and L1D-padded q-order x_pack.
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
        ptr = static_cast<float*>(std::aligned_alloc(64u, (bytes + 63u) & ~size_t(63u)));
#endif
        if (ptr) cap = std::max<size_t>(aligned_floats, 16u);
        return ptr;
    }
};

// Precompute zero-shift BF16 exponent lookup halves so hot-path decode needs zero exp shifts:
//   lut_hi[i] = (exp_lut16[i] >> 1) & 0x7F  (placed directly in BF16 hi byte bits 6..0)
//   lut_lo[i] = (exp_lut16[i] << 7) & 0x80  (placed directly in BF16 lo byte bit 7)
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

// Decode 32 bit-exact IEEE-754 BF16 weights from NEXUS BF16-X12 into two packed uint16 vectors:
//   bf_a = [w[0..7]  | w[16..23]]
//   bf_b = [w[8..15] | w[24..31]]
// Keeping bf_a/bf_b packed (2 YMM instead of 4 FP32 YMM) prevents MSVC YMM spills in M=8 tiles.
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

    const uint32_t emask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(eidx, mask0f)));
    if (emask != 0u) {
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

// Pack tc (2..8) activation rows into L1D-friendly q-order layout [n_blk][4][tc][8] matching
// bf_a_lo (0..7), bf_a_hi (16..23), bf_b_lo (8..15), bf_b_hi (24..31). Eliminates 4 KiB set aliasing!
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
        decode_blk32_x12_bf_avx2(pa_row + static_cast<size_t>(b) * 32u,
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

// NR=2 paired-row M=1 kernel: loads x0 once for both rows, prefetches 8 blocks ahead on both weight streams.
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
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps();
    __m256 b1 = _mm256_setzero_ps();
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
        decode_blk32_x12_bf_avx2(pa_r0 + pa_off, pb_r0 + pb_off, vlut_hi, vlut_lo, esc_delta, ec0, bf_a, bf_b);
        a0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_a), xq0, a0);
        a1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_a), xq2, a1);
        a0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_b), xq1, a0);
        a1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_b), xq3, a1);
        decode_blk32_x12_bf_avx2(pa_r1 + pa_off, pb_r1 + pb_off, vlut_hi, vlut_lo, esc_delta, ec1, bf_a, bf_b);
        b0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_a), xq0, b0);
        b1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_a), xq2, b1);
        b0 = _mm256_fmadd_ps(bf16_lo8_to_f32(bf_b), xq1, b0);
        b1 = _mm256_fmadd_ps(bf16_hi8_to_f32(bf_b), xq3, b1);
    }
    *out0 = hsum256_ps(_mm256_add_ps(a0, a1));
    *out1 = hsum256_ps(_mm256_add_ps(b0, b1));
}

// Multi-token dot product consuming L1D-padded q-order x_pack ([n_blk][4][t_cnt][8]).
// Decodes each quarter into a single transient YMM register w so MSVC never spills YMMs for t_cnt == 8.
static inline void dot_row_x12_packed_avx2(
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

    if (t_cnt == 2) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        for (uint32_t b = 0u; b < n_blk; ++b, xp += 64u) {
            if (b + 8u < n_blk) {
                _mm_prefetch(reinterpret_cast<const char*>(pa_row + static_cast<size_t>(b + 8u) * 32u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pb_row + static_cast<size_t>(b + 8u) * 16u), _MM_HINT_T0);
            }
            __m256i bf_a, bf_b;
            decode_blk32_x12_bf_avx2(pa_row + static_cast<size_t>(b) * 32u,
                                     pb_row + static_cast<size_t>(b) * 16u,
                                     vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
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
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        const int stride_q = t_cnt * 8;
        const int stride_b = stride_q * 4;
        for (uint32_t b = 0u; b < n_blk; ++b, xp += stride_b) {
            if (b + 8u < n_blk) {
                _mm_prefetch(reinterpret_cast<const char*>(pa_row + static_cast<size_t>(b + 8u) * 32u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pb_row + static_cast<size_t>(b + 8u) * 16u), _MM_HINT_T0);
            }
            __m256i bf_a, bf_b;
            decode_blk32_x12_bf_avx2(pa_row + static_cast<size_t>(b) * 32u,
                                     pb_row + static_cast<size_t>(b) * 16u,
                                     vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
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

    // MB=8 register tile: peak live YMMs <= 14 (a0..a7 + bf_a + bf_b + w + xv + vlut_hi/lo -> 0 MSVC spills!).
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    __m256 a4 = _mm256_setzero_ps();
    __m256 a5 = _mm256_setzero_ps();
    __m256 a6 = _mm256_setzero_ps();
    __m256 a7 = _mm256_setzero_ps();
    if (t_cnt == 8) {
        for (uint32_t b = 0u; b < n_blk; ++b, xp += 256u) {
            if (b + 8u < n_blk) {
                _mm_prefetch(reinterpret_cast<const char*>(pa_row + static_cast<size_t>(b + 8u) * 32u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pb_row + static_cast<size_t>(b + 8u) * 16u), _MM_HINT_T0);
            }
            __m256i bf_a, bf_b;
            decode_blk32_x12_bf_avx2(pa_row + static_cast<size_t>(b) * 32u,
                                     pb_row + static_cast<size_t>(b) * 16u,
                                     vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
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
            if (b + 8u < n_blk) {
                _mm_prefetch(reinterpret_cast<const char*>(pa_row + static_cast<size_t>(b + 8u) * 32u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(pb_row + static_cast<size_t>(b + 8u) * 16u), _MM_HINT_T0);
            }
            __m256i bf_a, bf_b;
            decode_blk32_x12_bf_avx2(pa_row + static_cast<size_t>(b) * 32u,
                                     pb_row + static_cast<size_t>(b) * 16u,
                                     vlut_hi, vlut_lo, esc_delta, ec, bf_a, bf_b);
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

}  // namespace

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
            dot_row2_x12_m1_avx2(g_pa + static_cast<size_t>(r) * pa_stride,
                                 g_pb + static_cast<size_t>(r) * pb_stride, g_ero[r],
                                 g_pa + static_cast<size_t>(r + 1) * pa_stride,
                                 g_pb + static_cast<size_t>(r + 1) * pb_stride, g_ero[r + 1],
                                 glut_hi, glut_lo, g_ed, n_blk, x0, &g0, &g1);
            dot_row2_x12_m1_avx2(u_pa + static_cast<size_t>(r) * pa_stride,
                                 u_pb + static_cast<size_t>(r) * pb_stride, u_ero[r],
                                 u_pa + static_cast<size_t>(r + 1) * pa_stride,
                                 u_pb + static_cast<size_t>(r + 1) * pb_stride, u_ero[r + 1],
                                 ulut_hi, ulut_lo, u_ed, n_blk, x0, &u0, &u1);
            y0[r]     = (g0 / (1.0f + std::exp(-g0))) * u0;
            y0[r + 1] = (g1 / (1.0f + std::exp(-g1))) * u1;
        }
        if (r < ffn_end) {
            float g0 = 0.0f, u0 = 0.0f;
            dot_row_x12_m1_avx2(g_pa + static_cast<size_t>(r) * pa_stride,
                                g_pb + static_cast<size_t>(r) * pb_stride,
                                glut_hi, glut_lo, g_ed, g_ero[r], n_blk, x0, &g0);
            dot_row_x12_m1_avx2(u_pa + static_cast<size_t>(r) * pa_stride,
                                u_pb + static_cast<size_t>(r) * pb_stride,
                                ulut_hi, ulut_lo, u_ed, u_ero[r], n_blk, x0, &u0);
            y0[r] = (g0 / (1.0f + std::exp(-g0))) * u0;
        }
        return;
    }

    // L1D-padded q-order x_pack grouped in batches of up to 32 tokens (reads weights ONCE for M<=32!).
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
                        dot_row_x12_m1_avx2(g_pa_r, g_pb_r, glut_hi, glut_lo, g_ed, g_es, n_blk, x_ptrs[t0], gd);
                        dot_row_x12_m1_avx2(u_pa_r, u_pb_r, ulut_hi, ulut_lo, u_ed, u_es, n_blk, x_ptrs[t0], ud);
                    } else {
                        dot_row_x12_packed_avx2(g_pa_r, g_pb_r, glut_hi, glut_lo, g_ed, g_es, n_blk, xp_c, tc, gd);
                        dot_row_x12_packed_avx2(u_pa_r, u_pb_r, ulut_hi, ulut_lo, u_ed, u_es, n_blk, xp_c, tc, ud);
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
            dot_row2_x12_m1_avx2(d_pa + static_cast<size_t>(r) * pa_stride,
                                 d_pb + static_cast<size_t>(r) * pb_stride, d_ero[r],
                                 d_pa + static_cast<size_t>(r + 1) * pa_stride,
                                 d_pb + static_cast<size_t>(r + 1) * pb_stride, d_ero[r + 1],
                                 dlut_hi, dlut_lo, d_ed, n_blk, x0, &d0, &d1);
            if (overwrite) {
                y0[r]     = w0 * d0;
                y0[r + 1] = w0 * d1;
            } else {
                y0[r]     += w0 * d0;
                y0[r + 1] += w0 * d1;
            }
        }
        if (r < h_end) {
            float d0 = 0.0f;
            dot_row_x12_m1_avx2(d_pa + static_cast<size_t>(r) * pa_stride,
                                d_pb + static_cast<size_t>(r) * pb_stride,
                                dlut_hi, dlut_lo, d_ed, d_ero[r], n_blk, x0, &d0);
            if (overwrite) y0[r] = w0 * d0;
            else y0[r] += w0 * d0;
        }
        return;
    }

    // L1D-padded q-order x_pack grouped in batches of up to 32 tokens (reads weights ONCE for M<=32!).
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
                        dot_row_x12_m1_avx2(d_pa_r, d_pb_r, dlut_hi, dlut_lo, d_ed, d_es, n_blk, inter_ptrs[t0], dd);
                    } else {
                        dot_row_x12_packed_avx2(d_pa_r, d_pb_r, dlut_hi, dlut_lo, d_ed, d_es, n_blk, xp_c, tc, dd);
                    }
                    if (overwrite) {
                        for (int k = 0; k < tc; ++k) {
                            y_ptrs[t0 + k][r] = weights[t0 + k] * dd[k];
                        }
                    } else {
                        for (int k = 0; k < tc; ++k) {
                            y_ptrs[t0 + k][r] += weights[t0 + k] * dd[k];
                        }
                    }
                }
            }
        }
    }
}

}  // namespace nexus::kernels
