// Isolated /arch:AVX512 TU for runtime-dispatched NEXUS BF16-X12 CPU MoE kernels.
// Breakthrough zero-cross-lane-shuffle 256-bit byte assembly:
//   hi_byte = (pa & 0x80) | (exp >> 1)
//   lo_byte = ((exp & 1) << 7) | ((pa & 7) << 4) | mlo
//   vpunpcklbw/vpunpckhbw -> exact [0..7, 16..23, 8..15, 24..31] packed IEEE-754 BF16!
// On AVX512_BF16 CPUs (checked via baseline `cpu_supports_avx512_bf16()`), feeds
// directly into native hardware `_mm512_dpbf16_ps` (vdpbf16ps) with ZERO 512-bit shuffles,
// ZERO ZMM stack spills, and 1 instruction per 32 weights!
// Falls back cleanly to zero-spill 1-row FP32 AVX-512 FMA when AVX512_BF16 is absent.
// Zero static initializers so non-AVX512 hosts never execute AVX-512 opcodes.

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

struct AlignedBf16Scratch {
    uint16_t* ptr = nullptr;
    size_t cap = 0u;
    ~AlignedBf16Scratch() {
        if (!ptr) return;
#ifdef _MSC_VER
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    }
    uint16_t* ensure(size_t need_elems) noexcept {
        const size_t aligned = (std::max<size_t>(need_elems, 64u) + 63u) & ~size_t(63u);
        if (ptr && cap >= aligned) return ptr;
        if (ptr) {
#ifdef _MSC_VER
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
            ptr = nullptr;
            cap = 0u;
        }
        const size_t bytes = aligned * sizeof(uint16_t);
#ifdef _MSC_VER
        ptr = static_cast<uint16_t*>(_aligned_malloc(bytes, 64u));
#else
        void* mem = nullptr;
        if (posix_memalign(&mem, 64u, bytes) == 0) ptr = static_cast<uint16_t*>(mem);
#endif
        if (ptr) cap = aligned;
        return ptr;
    }
};

static inline bool cpu_has_avx512_bf16() noexcept {
    return cpu_supports_avx512_bf16();
}

// Pack 32 FP32 elements [0..31] into 32 BF16 elements in exact vpunpcklbw/vpunpckhbw order:
//   [0..7, 16..23, 8..15, 24..31]
// so zero cross-lane shuffles are ever needed inside the hot weight decode loop!
static inline void pack_f32_to_perm_bf16_avx512(const float* src,
                                                uint16_t* dst_bf16,
                                                uint32_t n_blk) noexcept {
    for (uint32_t b = 0; b < n_blk; ++b) {
        const float* sp = src + static_cast<size_t>(b) * 32u;
        const __m256 x0 = _mm256_loadu_ps(sp + 0);   // 0..7
        const __m256 x1 = _mm256_loadu_ps(sp + 8);   // 8..15
        const __m256 x2 = _mm256_loadu_ps(sp + 16);  // 16..23
        const __m256 x3 = _mm256_loadu_ps(sp + 24);  // 24..31
        const __m512 lo_f = _mm512_insertf32x8(_mm512_castps256_ps512(x0), x2, 1);  // [0..7, 16..23]
        const __m512 hi_f = _mm512_insertf32x8(_mm512_castps256_ps512(x1), x3, 1);  // [8..15, 24..31]
        // _mm512_cvtne2ps_pbh(a, b) puts b in low 16 lanes and a in high 16 lanes!
        const __m512bh packed = _mm512_cvtne2ps_pbh(hi_f, lo_f);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst_bf16 + static_cast<size_t>(b) * 32u),
                            reinterpret_cast<const __m512i&>(packed));
    }
}

// Zero-cross-lane-shuffle 256-bit byte decoder:
// Outputs bf_lo = [0..7, 16..23] and bf_hi = [8..15, 24..31] as exact IEEE-754 BF16 uint16 lanes!
static inline void decode_blk32_x12_perm_bf16(
    const uint8_t* pa32,
    const uint8_t* pb16,
    __m256i vlut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cur,
    __m256i& bf_lo,
    __m256i& bf_hi) noexcept {
    const __m256i pa = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa32));
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i eidx = _mm256_and_si256(_mm256_srli_epi16(pa, 3), mask0f);

    __m256i exp = _mm256_shuffle_epi8(vlut32, eidx);

    const uint32_t emask = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(eidx, mask0f)));
    if (emask != 0u) {
        alignas(32) uint8_t eb[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(eb), exp);
        uint32_t m = emask;
        while (m != 0u) {
            unsigned long idx = 0;
#ifdef _MSC_VER
            _BitScanForward(&idx, m);
#else
            idx = static_cast<unsigned long>(__builtin_ctz(m));
#endif
            eb[idx] = esc_delta[esc_cur++];
            m &= (m - 1u);
        }
        exp = _mm256_load_si256(reinterpret_cast<const __m256i*>(eb));
    }

    // Plane-B: 16 bytes -> mlo [0..15 | 16..31]
    const __m128i pb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pb16));
    const __m128i mask0f_128 = _mm256_castsi256_si128(mask0f);
    const __m128i mlo0 = _mm_and_si128(pb, mask0f_128);
    const __m128i mlo1 = _mm_and_si128(_mm_srli_epi16(pb, 4), mask0f_128);
    const __m256i mlo = _mm256_inserti128_si256(_mm256_castsi128_si256(mlo0), mlo1, 1);

    // Pure 256-bit byte assembly (ZERO 512-bit shuffles!):
    //   hi_byte = (pa & 0x80) | ((exp >> 1) & 0x7F)
    //   lo_byte = ((exp << 7) & 0x80) | ((pa << 4) & 0x70) | mlo
    const __m256i mask80 = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i hi_b = _mm256_or_si256(
        _mm256_and_si256(pa, mask80),
        _mm256_and_si256(_mm256_srli_epi16(exp, 1), _mm256_set1_epi8(0x7F)));
    const __m256i lo_b = _mm256_or_si256(
        _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16(exp, 7), mask80),
            _mm256_and_si256(_mm256_slli_epi16(pa, 4), _mm256_set1_epi8(0x70))),
        mlo);

    // 1-cycle in-lane interleave -> packed IEEE-754 BF16 [0..7, 16..23] and [8..15, 24..31]
    bf_lo = _mm256_unpacklo_epi8(lo_b, hi_b);
    bf_hi = _mm256_unpackhi_epi8(lo_b, hi_b);
}

static inline __m512bh decode_blk32_x12_zmm_bf16(
    const uint8_t* pa32,
    const uint8_t* pb16,
    __m256i vlut32,
    const uint8_t* esc_delta,
    uint32_t& esc_cur) noexcept {
    __m256i bf_lo, bf_hi;
    decode_blk32_x12_perm_bf16(pa32, pb16, vlut32, esc_delta, esc_cur, bf_lo, bf_hi);
    const __m512i z = _mm512_inserti64x4(_mm512_castsi256_si512(bf_lo), bf_hi, 1);
    return reinterpret_cast<const __m512bh&>(z);
}

static inline __m512 perm_bf16_to_f32_zmm(__m256i bf16_16) noexcept {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bf16_16), 16));
}

}  // namespace

void nexus_x12_expert_gate_up_swiglu_batch_avx512(const uint8_t* gate_nx12,
                                                  const uint8_t* up_nx12,
                                                  const float* const* x_ptrs,
                                                  float* const* inter_ptrs,
                                                  int n_toks,
                                                  int hidden_dim,
                                                  int ffn_begin,
                                                  int ffn_end) noexcept {
    if (!gate_nx12 || !up_nx12 || n_toks <= 0 || ffn_begin >= ffn_end) return;
    NexusX12MatHeader ghdr{}, uhdr{};
    std::memcpy(&ghdr, gate_nx12, sizeof(ghdr));
    std::memcpy(&uhdr, up_nx12, sizeof(uhdr));
    const __m128i lut_g128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ghdr.exp_lut16));
    const __m128i lut_u128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(uhdr.exp_lut16));
    const __m256i vlut_g = _mm256_broadcastsi128_si256(lut_g128);
    const __m256i vlut_u = _mm256_broadcastsi128_si256(lut_u128);
    const uint32_t n_blk = static_cast<uint32_t>(hidden_dim) / kNexusX12BlockElems;
    const auto* g_ero = reinterpret_cast<const uint32_t*>(gate_nx12 + ghdr.esc_row_off_off);
    const uint8_t* g_ed = gate_nx12 + ghdr.esc_delta_off;
    const auto* u_ero = reinterpret_cast<const uint32_t*>(up_nx12 + uhdr.esc_row_off_off);
    const uint8_t* u_ed = up_nx12 + uhdr.esc_delta_off;

    const uint8_t* g_pa_base = gate_nx12 + ghdr.plane_a_off;
    const uint8_t* g_pb_base = gate_nx12 + ghdr.plane_b_off;
    const uint8_t* u_pa_base = up_nx12 + uhdr.plane_a_off;
    const uint8_t* u_pb_base = up_nx12 + uhdr.plane_b_off;

    if (cpu_has_avx512_bf16() && hidden_dim > 0) {
        // Native AVX512_BF16 single-pass path: grow-only TLS aligned buffer supports arbitrary H
        // (5120/8192/...) and r-outer/t0-inner reads each weight row ONCE even at M=32!
        constexpr int kBatchToks = 32;
        thread_local AlignedBf16Scratch tl_x_bf16;
        const size_t row_stride = static_cast<size_t>(hidden_dim);
        for (int t_base = 0; t_base < n_toks; t_base += kBatchToks) {
            const int bt = std::min(kBatchToks, n_toks - t_base);
            uint16_t* x_bf16_base = tl_x_bf16.ensure(static_cast<size_t>(bt) * row_stride);
            if (!x_bf16_base) break;
            for (int k = 0; k < bt; ++k) {
                pack_f32_to_perm_bf16_avx512(x_ptrs[t_base + k], x_bf16_base + static_cast<size_t>(k) * row_stride, n_blk);
            }
            if (bt == 1) {
                const uint16_t* xb0 = x_bf16_base;
                float* ip0 = inter_ptrs[t_base];
                for (int r = ffn_begin; r < ffn_end; ++r) {
                    const uint8_t* gpa = g_pa_base + static_cast<size_t>(r) * hidden_dim;
                    const uint8_t* gpb = g_pb_base + static_cast<size_t>(r) * (hidden_dim >> 1);
                    const uint8_t* upa = u_pa_base + static_cast<size_t>(r) * hidden_dim;
                    const uint8_t* upb = u_pb_base + static_cast<size_t>(r) * (hidden_dim >> 1);
                    uint32_t ge = g_ero[r], ue = u_ero[r];
                    __m512 ga0 = _mm512_setzero_ps();
                    __m512 ua0 = _mm512_setzero_ps();
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        const size_t c0 = static_cast<size_t>(b) * 32u;
                        const size_t pbo = static_cast<size_t>(b) * 16u;
                        const __m512i xv_i = _mm512_load_si512(reinterpret_cast<const __m512i*>(xb0 + c0));
                        const __m512bh xv = reinterpret_cast<const __m512bh&>(xv_i);
                        const __m512bh wg = decode_blk32_x12_zmm_bf16(gpa + c0, gpb + pbo, vlut_g, g_ed, ge);
                        const __m512bh wu = decode_blk32_x12_zmm_bf16(upa + c0, upb + pbo, vlut_u, u_ed, ue);
                        ga0 = _mm512_dpbf16_ps(ga0, wg, xv);
                        ua0 = _mm512_dpbf16_ps(ua0, wu, xv);
                    }
                    const float gs = _mm512_reduce_add_ps(ga0);
                    const float us = _mm512_reduce_add_ps(ua0);
                    ip0[r] = (gs / (1.0f + std::exp(-gs))) * us;
                }
            } else {
                for (int r = ffn_begin; r < ffn_end; ++r) {
                    const uint8_t* gpa = g_pa_base + static_cast<size_t>(r) * hidden_dim;
                    const uint8_t* gpb = g_pb_base + static_cast<size_t>(r) * (hidden_dim >> 1);
                    const uint8_t* upa = u_pa_base + static_cast<size_t>(r) * hidden_dim;
                    const uint8_t* upb = u_pb_base + static_cast<size_t>(r) * (hidden_dim >> 1);
                    for (int t0 = 0; t0 < bt; t0 += 4) {
                        const int cnt = std::min(4, bt - t0);
                        uint32_t ge = g_ero[r], ue = u_ero[r];
                        __m512 ga0 = _mm512_setzero_ps(), ga1 = _mm512_setzero_ps(), ga2 = _mm512_setzero_ps(), ga3 = _mm512_setzero_ps();
                        __m512 ua0 = _mm512_setzero_ps(), ua1 = _mm512_setzero_ps(), ua2 = _mm512_setzero_ps(), ua3 = _mm512_setzero_ps();
                        const uint16_t* xb0 = x_bf16_base + static_cast<size_t>(t0 + 0) * row_stride;
                        const uint16_t* xb1 = (cnt > 1) ? (x_bf16_base + static_cast<size_t>(t0 + 1) * row_stride) : nullptr;
                        const uint16_t* xb2 = (cnt > 2) ? (x_bf16_base + static_cast<size_t>(t0 + 2) * row_stride) : nullptr;
                        const uint16_t* xb3 = (cnt > 3) ? (x_bf16_base + static_cast<size_t>(t0 + 3) * row_stride) : nullptr;
                        for (uint32_t b = 0; b < n_blk; ++b) {
                            const size_t c0 = static_cast<size_t>(b) * 32u;
                            const size_t pbo = static_cast<size_t>(b) * 16u;
                            const __m512bh wg = decode_blk32_x12_zmm_bf16(gpa + c0, gpb + pbo, vlut_g, g_ed, ge);
                            const __m512bh wu = decode_blk32_x12_zmm_bf16(upa + c0, upb + pbo, vlut_u, u_ed, ue);
                            {
                                const __m512i xi = _mm512_load_si512(reinterpret_cast<const __m512i*>(xb0 + c0));
                                const __m512bh xv = reinterpret_cast<const __m512bh&>(xi);
                                ga0 = _mm512_dpbf16_ps(ga0, wg, xv);
                                ua0 = _mm512_dpbf16_ps(ua0, wu, xv);
                            }
                            if (cnt > 1) {
                                const __m512i xi = _mm512_load_si512(reinterpret_cast<const __m512i*>(xb1 + c0));
                                const __m512bh xv = reinterpret_cast<const __m512bh&>(xi);
                                ga1 = _mm512_dpbf16_ps(ga1, wg, xv);
                                ua1 = _mm512_dpbf16_ps(ua1, wu, xv);
                            }
                            if (cnt > 2) {
                                const __m512i xi = _mm512_load_si512(reinterpret_cast<const __m512i*>(xb2 + c0));
                                const __m512bh xv = reinterpret_cast<const __m512bh&>(xi);
                                ga2 = _mm512_dpbf16_ps(ga2, wg, xv);
                                ua2 = _mm512_dpbf16_ps(ua2, wu, xv);
                            }
                            if (cnt > 3) {
                                const __m512i xi = _mm512_load_si512(reinterpret_cast<const __m512i*>(xb3 + c0));
                                const __m512bh xv = reinterpret_cast<const __m512bh&>(xi);
                                ga3 = _mm512_dpbf16_ps(ga3, wg, xv);
                                ua3 = _mm512_dpbf16_ps(ua3, wu, xv);
                            }
                        }
                        const float gs[4] = {
                            _mm512_reduce_add_ps(ga0),
                            cnt > 1 ? _mm512_reduce_add_ps(ga1) : 0.0f,
                            cnt > 2 ? _mm512_reduce_add_ps(ga2) : 0.0f,
                            cnt > 3 ? _mm512_reduce_add_ps(ga3) : 0.0f
                        };
                        const float us[4] = {
                            _mm512_reduce_add_ps(ua0),
                            cnt > 1 ? _mm512_reduce_add_ps(ua1) : 0.0f,
                            cnt > 2 ? _mm512_reduce_add_ps(ua2) : 0.0f,
                            cnt > 3 ? _mm512_reduce_add_ps(ua3) : 0.0f
                        };
                        for (int k = 0; k < cnt; ++k) {
                            inter_ptrs[t_base + t0 + k][r] = (gs[k] / (1.0f + std::exp(-gs[k]))) * us[k];
                        }
                    }
                }
            }
        }
        return;
    }

    // Fallback: zero-spill FP32 AVX-512 FMA (uses exact same [0..7, 16..23] / [8..15, 24..31] layout)
    for (int r = ffn_begin; r < ffn_end; ++r) {
        const uint8_t* gpa = g_pa_base + static_cast<size_t>(r) * hidden_dim;
        const uint8_t* gpb = g_pb_base + static_cast<size_t>(r) * (hidden_dim >> 1);
        const uint8_t* upa = u_pa_base + static_cast<size_t>(r) * hidden_dim;
        const uint8_t* upb = u_pb_base + static_cast<size_t>(r) * (hidden_dim >> 1);

        for (int t0 = 0; t0 < n_toks; t0 += 4) {
            const int cnt = std::min(4, n_toks - t0);
            __m512 ga0 = _mm512_setzero_ps(), ga1 = _mm512_setzero_ps(), ga2 = _mm512_setzero_ps(), ga3 = _mm512_setzero_ps();
            __m512 ua0 = _mm512_setzero_ps(), ua1 = _mm512_setzero_ps(), ua2 = _mm512_setzero_ps(), ua3 = _mm512_setzero_ps();
            uint32_t ge = g_ero[r], ue = u_ero[r];

            for (uint32_t b = 0; b < n_blk; ++b) {
                const size_t c0 = static_cast<size_t>(b) * 32u;
                const size_t pbo = static_cast<size_t>(b) * 16u;
                __m256i g_lo, g_hi, u_lo, u_hi;
                decode_blk32_x12_perm_bf16(gpa + c0, gpb + pbo, vlut_g, g_ed, ge, g_lo, g_hi);
                decode_blk32_x12_perm_bf16(upa + c0, upb + pbo, vlut_u, u_ed, ue, u_lo, u_hi);
                const __m512 wg_lo = perm_bf16_to_f32_zmm(g_lo);
                const __m512 wg_hi = perm_bf16_to_f32_zmm(g_hi);
                const __m512 wu_lo = perm_bf16_to_f32_zmm(u_lo);
                const __m512 wu_hi = perm_bf16_to_f32_zmm(u_hi);
                auto load_perm_x = [&](const float* xp, __m512& xlo, __m512& xhi) {
                    const __m256 a0 = _mm256_loadu_ps(xp + 0);
                    const __m256 a1 = _mm256_loadu_ps(xp + 8);
                    const __m256 a2 = _mm256_loadu_ps(xp + 16);
                    const __m256 a3 = _mm256_loadu_ps(xp + 24);
                    xlo = _mm512_insertf32x8(_mm512_castps256_ps512(a0), a2, 1);
                    xhi = _mm512_insertf32x8(_mm512_castps256_ps512(a1), a3, 1);
                };
                __m512 xlo, xhi;
                load_perm_x(x_ptrs[t0] + c0, xlo, xhi);
                ga0 = _mm512_fmadd_ps(wg_lo, xlo, _mm512_fmadd_ps(wg_hi, xhi, ga0));
                ua0 = _mm512_fmadd_ps(wu_lo, xlo, _mm512_fmadd_ps(wu_hi, xhi, ua0));
                if (cnt > 1) {
                    load_perm_x(x_ptrs[t0 + 1] + c0, xlo, xhi);
                    ga1 = _mm512_fmadd_ps(wg_lo, xlo, _mm512_fmadd_ps(wg_hi, xhi, ga1));
                    ua1 = _mm512_fmadd_ps(wu_lo, xlo, _mm512_fmadd_ps(wu_hi, xhi, ua1));
                }
                if (cnt > 2) {
                    load_perm_x(x_ptrs[t0 + 2] + c0, xlo, xhi);
                    ga2 = _mm512_fmadd_ps(wg_lo, xlo, _mm512_fmadd_ps(wg_hi, xhi, ga2));
                    ua2 = _mm512_fmadd_ps(wu_lo, xlo, _mm512_fmadd_ps(wu_hi, xhi, ua2));
                }
                if (cnt > 3) {
                    load_perm_x(x_ptrs[t0 + 3] + c0, xlo, xhi);
                    ga3 = _mm512_fmadd_ps(wg_lo, xlo, _mm512_fmadd_ps(wg_hi, xhi, ga3));
                    ua3 = _mm512_fmadd_ps(wu_lo, xlo, _mm512_fmadd_ps(wu_hi, xhi, ua3));
                }
            }
            const float gs[4] = {
                _mm512_reduce_add_ps(ga0),
                cnt > 1 ? _mm512_reduce_add_ps(ga1) : 0.0f,
                cnt > 2 ? _mm512_reduce_add_ps(ga2) : 0.0f,
                cnt > 3 ? _mm512_reduce_add_ps(ga3) : 0.0f
            };
            const float us[4] = {
                _mm512_reduce_add_ps(ua0),
                cnt > 1 ? _mm512_reduce_add_ps(ua1) : 0.0f,
                cnt > 2 ? _mm512_reduce_add_ps(ua2) : 0.0f,
                cnt > 3 ? _mm512_reduce_add_ps(ua3) : 0.0f
            };
            for (int k = 0; k < cnt; ++k) {
                inter_ptrs[t0 + k][r] = (gs[k] / (1.0f + std::exp(-gs[k]))) * us[k];
            }
        }
    }
}

void nexus_x12_expert_down_batch_avx512(const uint8_t* down_nx12,
                                        const float* const* inter_ptrs,
                                        const float* weights,
                                        float* const* y_ptrs,
                                        int n_toks,
                                        int ffn_dim,
                                        int h_begin,
                                        int h_end,
                                        bool overwrite) noexcept {
    if (!down_nx12 || n_toks <= 0 || h_begin >= h_end) return;
    NexusX12MatHeader dhdr{};
    std::memcpy(&dhdr, down_nx12, sizeof(dhdr));
    const __m128i lut_d128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(dhdr.exp_lut16));
    const __m256i vlut_d = _mm256_broadcastsi128_si256(lut_d128);
    const uint32_t n_blk = static_cast<uint32_t>(ffn_dim) / kNexusX12BlockElems;
    const auto* d_ero = reinterpret_cast<const uint32_t*>(down_nx12 + dhdr.esc_row_off_off);
    const uint8_t* d_ed = down_nx12 + dhdr.esc_delta_off;
    const uint8_t* d_pa_base = down_nx12 + dhdr.plane_a_off;
    const uint8_t* d_pb_base = down_nx12 + dhdr.plane_b_off;

    if (cpu_has_avx512_bf16() && ffn_dim > 0) {
        // Native AVX512_BF16 single-pass path: grow-only TLS aligned buffer supports arbitrary F
        // (4096/11008/14336/28672) and r-outer/t0-inner reads each weight row ONCE even at M=32!
        constexpr int kBatchToks = 32;
        thread_local AlignedBf16Scratch tl_i_bf16;
        const size_t row_stride = static_cast<size_t>(ffn_dim);
        for (int t_base = 0; t_base < n_toks; t_base += kBatchToks) {
            const int bt = std::min(kBatchToks, n_toks - t_base);
            uint16_t* i_bf16_base = tl_i_bf16.ensure(static_cast<size_t>(bt) * row_stride);
            if (!i_bf16_base) break;
            for (int k = 0; k < bt; ++k) {
                pack_f32_to_perm_bf16_avx512(inter_ptrs[t_base + k], i_bf16_base + static_cast<size_t>(k) * row_stride, n_blk);
            }
            if (bt == 1) {
                const uint16_t* ib0 = i_bf16_base;
                const float wt0 = weights[t_base];
                float* yp0 = y_ptrs[t_base];
                int r = h_begin;
                // Clean 2-row down unroll for M=1: only 2 ZMM accumulators (zero spills!), 2x inter reuse!
                for (; r + 1 < h_end; r += 2) {
                    const uint8_t* pa0 = d_pa_base + static_cast<size_t>(r) * ffn_dim;
                    const uint8_t* pb0 = d_pb_base + static_cast<size_t>(r) * (ffn_dim >> 1);
                    const uint8_t* pa1 = pa0 + ffn_dim;
                    const uint8_t* pb1 = pb0 + (ffn_dim >> 1);
                    uint32_t de0 = d_ero[r], de1 = d_ero[r + 1];
                    __m512 a0 = _mm512_setzero_ps();
                    __m512 a1 = _mm512_setzero_ps();
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        const size_t c0 = static_cast<size_t>(b) * 32u;
                        const size_t pbo = static_cast<size_t>(b) * 16u;
                        const __m512i ii = _mm512_load_si512(reinterpret_cast<const __m512i*>(ib0 + c0));
                        const __m512bh iv = reinterpret_cast<const __m512bh&>(ii);
                        const __m512bh w0 = decode_blk32_x12_zmm_bf16(pa0 + c0, pb0 + pbo, vlut_d, d_ed, de0);
                        const __m512bh w1 = decode_blk32_x12_zmm_bf16(pa1 + c0, pb1 + pbo, vlut_d, d_ed, de1);
                        a0 = _mm512_dpbf16_ps(a0, w0, iv);
                        a1 = _mm512_dpbf16_ps(a1, w1, iv);
                    }
                    const float v0 = wt0 * _mm512_reduce_add_ps(a0);
                    const float v1 = wt0 * _mm512_reduce_add_ps(a1);
                    if (overwrite) {
                        yp0[r] = v0;
                        yp0[r + 1] = v1;
                    } else {
                        yp0[r] += v0;
                        yp0[r + 1] += v1;
                    }
                }
                for (; r < h_end; ++r) {
                    const uint8_t* dpa = d_pa_base + static_cast<size_t>(r) * ffn_dim;
                    const uint8_t* dpb = d_pb_base + static_cast<size_t>(r) * (ffn_dim >> 1);
                    uint32_t de = d_ero[r];
                    __m512 a0 = _mm512_setzero_ps();
                    for (uint32_t b = 0; b < n_blk; ++b) {
                        const size_t c0 = static_cast<size_t>(b) * 32u;
                        const __m512i ii = _mm512_load_si512(reinterpret_cast<const __m512i*>(ib0 + c0));
                        const __m512bh iv = reinterpret_cast<const __m512bh&>(ii);
                        const __m512bh wd = decode_blk32_x12_zmm_bf16(dpa + c0, dpb + static_cast<size_t>(b) * 16u, vlut_d, d_ed, de);
                        a0 = _mm512_dpbf16_ps(a0, wd, iv);
                    }
                    const float v0 = wt0 * _mm512_reduce_add_ps(a0);
                    if (overwrite) yp0[r] = v0; else yp0[r] += v0;
                }
            } else {
                for (int r = h_begin; r < h_end; ++r) {
                    const uint8_t* dpa = d_pa_base + static_cast<size_t>(r) * ffn_dim;
                    const uint8_t* dpb = d_pb_base + static_cast<size_t>(r) * (ffn_dim >> 1);
                    for (int t0 = 0; t0 < bt; t0 += 4) {
                        const int cnt = std::min(4, bt - t0);
                        uint32_t de = d_ero[r];
                        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                        const uint16_t* ib0 = i_bf16_base + static_cast<size_t>(t0 + 0) * row_stride;
                        const uint16_t* ib1 = (cnt > 1) ? (i_bf16_base + static_cast<size_t>(t0 + 1) * row_stride) : nullptr;
                        const uint16_t* ib2 = (cnt > 2) ? (i_bf16_base + static_cast<size_t>(t0 + 2) * row_stride) : nullptr;
                        const uint16_t* ib3 = (cnt > 3) ? (i_bf16_base + static_cast<size_t>(t0 + 3) * row_stride) : nullptr;
                        for (uint32_t b = 0; b < n_blk; ++b) {
                            const size_t c0 = static_cast<size_t>(b) * 32u;
                            const __m512bh wd = decode_blk32_x12_zmm_bf16(dpa + c0, dpb + static_cast<size_t>(b) * 16u, vlut_d, d_ed, de);
                            {
                                const __m512i ii = _mm512_load_si512(reinterpret_cast<const __m512i*>(ib0 + c0));
                                a0 = _mm512_dpbf16_ps(a0, wd, reinterpret_cast<const __m512bh&>(ii));
                            }
                            if (cnt > 1) {
                                const __m512i ii = _mm512_load_si512(reinterpret_cast<const __m512i*>(ib1 + c0));
                                a1 = _mm512_dpbf16_ps(a1, wd, reinterpret_cast<const __m512bh&>(ii));
                            }
                            if (cnt > 2) {
                                const __m512i ii = _mm512_load_si512(reinterpret_cast<const __m512i*>(ib2 + c0));
                                a2 = _mm512_dpbf16_ps(a2, wd, reinterpret_cast<const __m512bh&>(ii));
                            }
                            if (cnt > 3) {
                                const __m512i ii = _mm512_load_si512(reinterpret_cast<const __m512i*>(ib3 + c0));
                                a3 = _mm512_dpbf16_ps(a3, wd, reinterpret_cast<const __m512bh&>(ii));
                            }
                        }
                        const float ds[4] = {
                            _mm512_reduce_add_ps(a0),
                            cnt > 1 ? _mm512_reduce_add_ps(a1) : 0.0f,
                            cnt > 2 ? _mm512_reduce_add_ps(a2) : 0.0f,
                            cnt > 3 ? _mm512_reduce_add_ps(a3) : 0.0f
                        };
                        for (int k = 0; k < cnt; ++k) {
                            const float val = weights[t_base + t0 + k] * ds[k];
                            if (overwrite) {
                                y_ptrs[t_base + t0 + k][r] = val;
                            } else {
                                y_ptrs[t_base + t0 + k][r] += val;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // Fallback: zero-spill FP32 AVX-512 FMA
    for (int r = h_begin; r < h_end; ++r) {
        const uint8_t* dpa = d_pa_base + static_cast<size_t>(r) * ffn_dim;
        const uint8_t* dpb = d_pb_base + static_cast<size_t>(r) * (ffn_dim >> 1);

        for (int t0 = 0; t0 < n_toks; t0 += 4) {
            const int cnt = std::min(4, n_toks - t0);
            __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
            uint32_t de = d_ero[r];

            for (uint32_t b = 0; b < n_blk; ++b) {
                const size_t c0 = static_cast<size_t>(b) * 32u;
                __m256i d_lo, d_hi;
                decode_blk32_x12_perm_bf16(dpa + c0, dpb + static_cast<size_t>(b) * 16u, vlut_d, d_ed, de, d_lo, d_hi);
                const __m512 wd_lo = perm_bf16_to_f32_zmm(d_lo);
                const __m512 wd_hi = perm_bf16_to_f32_zmm(d_hi);
                auto load_perm_i = [&](const float* ip, __m512& ilo, __m512& ihi) {
                    const __m256 v0 = _mm256_loadu_ps(ip + 0);
                    const __m256 v1 = _mm256_loadu_ps(ip + 8);
                    const __m256 v2 = _mm256_loadu_ps(ip + 16);
                    const __m256 v3 = _mm256_loadu_ps(ip + 24);
                    ilo = _mm512_insertf32x8(_mm512_castps256_ps512(v0), v2, 1);
                    ihi = _mm512_insertf32x8(_mm512_castps256_ps512(v1), v3, 1);
                };
                __m512 ilo, ihi;
                load_perm_i(inter_ptrs[t0] + c0, ilo, ihi);
                a0 = _mm512_fmadd_ps(wd_lo, ilo, _mm512_fmadd_ps(wd_hi, ihi, a0));
                if (cnt > 1) {
                    load_perm_i(inter_ptrs[t0 + 1] + c0, ilo, ihi);
                    a1 = _mm512_fmadd_ps(wd_lo, ilo, _mm512_fmadd_ps(wd_hi, ihi, a1));
                }
                if (cnt > 2) {
                    load_perm_i(inter_ptrs[t0 + 2] + c0, ilo, ihi);
                    a2 = _mm512_fmadd_ps(wd_lo, ilo, _mm512_fmadd_ps(wd_hi, ihi, a2));
                }
                if (cnt > 3) {
                    load_perm_i(inter_ptrs[t0 + 3] + c0, ilo, ihi);
                    a3 = _mm512_fmadd_ps(wd_lo, ilo, _mm512_fmadd_ps(wd_hi, ihi, a3));
                }
            }
            const float ds[4] = {
                _mm512_reduce_add_ps(a0),
                cnt > 1 ? _mm512_reduce_add_ps(a1) : 0.0f,
                cnt > 2 ? _mm512_reduce_add_ps(a2) : 0.0f,
                cnt > 3 ? _mm512_reduce_add_ps(a3) : 0.0f
            };
            for (int k = 0; k < cnt; ++k) {
                const float val = weights[t0 + k] * ds[k];
                if (overwrite) {
                    y_ptrs[t0 + k][r] = val;
                } else {
                    y_ptrs[t0 + k][r] += val;
                }
            }
        }
    }
}

}  // namespace nexus::kernels
