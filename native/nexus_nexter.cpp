/*
 * NEXUS v28.0 OMNI-SINGULARITY Portable C++20 Nexter v5.0 Core
 *
 * Implements:
 *   - ZEXP-SM BF16 <-> (exp8, sm8) split/merge (AVX2, 5-instr ARM64 NEON, Scalar)
 *   - NXAR v2 4-way interleaved conditional rANS(lo | hi):
 *       * Branchless Giesen/Barrett reciprocal multiply (0 divisions in rans_put!)
 *       * 4-lane register unroll in encode and decode
 *       * Single-pass 256 KiB joint hist16[65536] via NexusSpinPool
 *       * Slicing-by-8 IEEE CRC32
 *       * Strict overflow-proof decode bounds validation & trailing-byte rejection
 *   - Single-pass multi-stride Shannon entropy probe (strides 1, 2, 4, 8, 16)
 *   - Single-read fused-histogram 8-bit LSD radix sort with constant-byte skipping
 *   - C++20 std::popcount & bounds-checked 512-bit bitmap rank/select
 *   - Bounds-checked monotone u64 Elias-Fano next_geq batch query
 */

#ifndef NEXUS_BUILD_DLL
#define NEXUS_BUILD_DLL
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(__AVX2__)
  #define NEXUS_NX_AVX2 1
  #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_NX_NEON 1
  #include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace {

constexpr uint64_t kZexpParThreshold = 262144u;

constexpr uint32_t kRansBits = 12u;
constexpr uint32_t kRansM = 1u << kRansBits;      // 4096
constexpr uint32_t kRansMask = kRansM - 1u;       // 4095
constexpr uint32_t kRansL = 1u << 22;             // 4194304 (strictly overflow-free in uint32_t)
constexpr uint32_t kRansMaxCtx = 32u;             // top-32 hi contexts + 1 fallback bucket
constexpr uint32_t kRansBlockElems = 262144u;     // 256K BF16 elems = 512 KiB per parallel block

// ============================================================================
// Slicing-by-8 IEEE CRC32 (exact match to standard polynomial 0xEDB88320)
// ============================================================================
uint32_t crc32_ieee_fast(const uint8_t* data, uint64_t len) noexcept {
    static uint32_t tbl[8][256];
    static std::once_flag once;
    std::call_once(once, []() {
        for (uint32_t i = 0u; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            tbl[0][i] = c;
        }
        for (uint32_t t = 1u; t < 8u; ++t) {
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t prev = tbl[t - 1u][i];
                tbl[t][i] = (prev >> 8) ^ tbl[0][prev & 0xFFu];
            }
        }
    });

    uint32_t crc = 0xFFFFFFFFu;
    uint64_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint32_t lo = 0u, hi = 0u;
        std::memcpy(&lo, data + i, 4u);
        std::memcpy(&hi, data + i + 4u, 4u);
        crc ^= lo;
        crc = tbl[7][crc & 0xFFu] ^
              tbl[6][(crc >> 8) & 0xFFu] ^
              tbl[5][(crc >> 16) & 0xFFu] ^
              tbl[4][(crc >> 24) & 0xFFu] ^
              tbl[3][hi & 0xFFu] ^
              tbl[2][(hi >> 8) & 0xFFu] ^
              tbl[1][(hi >> 16) & 0xFFu] ^
              tbl[0][(hi >> 24) & 0xFFu];
    }
    for (; i < len; ++i) {
        crc = tbl[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

inline void push_u32_le(std::vector<uint8_t>& v, uint32_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 16) & 0xFFu));
    v.push_back(static_cast<uint8_t>((x >> 24) & 0xFFu));
}

inline void push_u64_le(std::vector<uint8_t>& v, uint64_t x) {
    push_u32_le(v, static_cast<uint32_t>(x & 0xFFFFFFFFu));
    push_u32_le(v, static_cast<uint32_t>((x >> 32) & 0xFFFFFFFFu));
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    return uint64_t(read_u32_le(p)) | (uint64_t(read_u32_le(p + 4u)) << 32);
}

// ============================================================================
// ZEXP-SM Slice Workers (AVX2, 5-instruction ARM64 NEON, Scalar)
// ============================================================================
inline void zexp_split_slice(const uint16_t* src, uint64_t n, uint8_t* out_exp, uint8_t* out_sm) noexcept {
    uint64_t i = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i mask_ff = _mm256_set1_epi16(0x00FF);
    const __m256i mask_7f = _mm256_set1_epi16(0x007F);
    const __m256i mask_80 = _mm256_set1_epi16(0x0080);
    for (; i + 16u <= n; i += 16u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i e16 = _mm256_and_si256(_mm256_srli_epi16(v, 7), mask_ff);
        const __m256i s16 = _mm256_and_si256(_mm256_srli_epi16(v, 8), mask_80);
        const __m256i m16 = _mm256_and_si256(v, mask_7f);
        const __m256i sm16 = _mm256_or_si256(s16, m16);
        __m256i ep = _mm256_packus_epi16(e16, e16);
        ep = _mm256_permute4x64_epi64(ep, _MM_SHUFFLE(3, 1, 2, 0));
        __m256i sp = _mm256_packus_epi16(sm16, sm16);
        sp = _mm256_permute4x64_epi64(sp, _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_exp + i), _mm256_castsi256_si128(ep));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + i), _mm256_castsi256_si128(sp));
    }
#elif defined(NEXUS_NX_NEON)
    const uint8x16_t mask_80 = vdupq_n_u8(0x80);
    for (; i + 16u <= n; i += 16u) {
        const uint16x8_t v0 = vld1q_u16(src + i);
        const uint16x8_t v1 = vld1q_u16(src + i + 8u);
        const uint8x16_t e16  = vcombine_u8(vshrn_n_u16(v0, 7), vshrn_n_u16(v1, 7));
        const uint8x16_t hi16 = vcombine_u8(vshrn_n_u16(v0, 8), vshrn_n_u16(v1, 8));
        const uint8x16_t lo16 = vcombine_u8(vmovn_u16(v0), vmovn_u16(v1));
        const uint8x16_t sm16 = vbslq_u8(mask_80, hi16, lo16);
        vst1q_u8(out_exp + i, e16);
        vst1q_u8(out_sm + i, sm16);
    }
#endif
    for (; i < n; ++i) {
        const uint16_t w = src[i];
        out_exp[i] = static_cast<uint8_t>((w >> 7) & 0xFFu);
        out_sm[i]  = static_cast<uint8_t>(((w >> 8) & 0x80u) | (w & 0x7Fu));
    }
}

inline void zexp_merge_slice(const uint8_t* src_exp, const uint8_t* src_sm, uint64_t n, uint16_t* out_bf16) noexcept {
    uint64_t i = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i mask_80 = _mm256_set1_epi16(0x0080);
    const __m256i mask_7f = _mm256_set1_epi16(0x007F);
    for (; i + 16u <= n; i += 16u) {
        const __m128i eb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_exp + i));
        const __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_sm + i));
        const __m256i e16 = _mm256_cvtepu8_epi16(eb);
        const __m256i s16 = _mm256_cvtepu8_epi16(sb);
        const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, mask_80), 8);
        const __m256i exp  = _mm256_slli_epi16(e16, 7);
        const __m256i mant = _mm256_and_si256(s16, mask_7f);
        const __m256i out  = _mm256_or_si256(_mm256_or_si256(sign, exp), mant);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_bf16 + i), out);
    }
#elif defined(NEXUS_NX_NEON)
    const uint8x16_t mask_80 = vdupq_n_u8(0x80);
    for (; i + 16u <= n; i += 16u) {
        const uint8x16_t e = vld1q_u8(src_exp + i);
        const uint8x16_t sm = vld1q_u8(src_sm + i);
        uint8x16x2_t paired;
        paired.val[0] = vbslq_u8(mask_80, vshlq_n_u8(e, 7), sm);
        paired.val[1] = vbslq_u8(mask_80, sm, vshrq_n_u8(e, 1));
        vst2q_u8(reinterpret_cast<uint8_t*>(out_bf16 + i), paired);
    }
#endif
    for (; i < n; ++i) {
        const uint16_t e = src_exp[i];
        const uint16_t sm = src_sm[i];
        out_bf16[i] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
}

// ============================================================================
// NXAR v2 Conditional rANS(lo | hi) Tables & Branchless Barrett Reciprocal
// ============================================================================
struct RansEncTable {
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint32_t x_max[256] = {};
    uint32_t rcp[256] = {};
    uint8_t  rcp_shift[256] = {};
};

struct RansDecTable {
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint8_t  lut[kRansM] = {};
};

void rans_build_enc_rcp(RansEncTable& tbl) noexcept {
    constexpr uint32_t kMaxScale = (kRansL >> kRansBits) << 8; // 1 << 18
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = tbl.freq[s];
        if (f == 0u) {
            tbl.x_max[s] = 0u;
            tbl.rcp[s] = 0u;
            tbl.rcp_shift[s] = 31u;
            continue;
        }
        tbl.x_max[s] = kMaxScale * f;
        if (f == 1u) {
            tbl.rcp[s] = 0x80000000u;
            tbl.rcp_shift[s] = 31u;
        } else {
            const uint32_t l = static_cast<uint32_t>(std::bit_width(f - 1u));
            const uint32_t sh = 31u + l;
            tbl.rcp[s] = static_cast<uint32_t>(((1ull << sh) + static_cast<uint64_t>(f) - 1ull) / static_cast<uint64_t>(f));
            tbl.rcp_shift[s] = static_cast<uint8_t>(sh);
        }
    }
}

void rans_normalize_counts(const uint64_t counts[256], uint16_t freq[256], uint16_t start[256]) noexcept {
    uint64_t total = 0u;
    for (int s = 0; s < 256; ++s) total += counts[s];
    std::memset(freq, 0, 256u * sizeof(uint16_t));
    std::memset(start, 0, 256u * sizeof(uint16_t));
    if (total == 0u) {
        freq[0] = static_cast<uint16_t>(kRansM);
        return;
    }
    int32_t sum = 0;
    int max_s = 0;
    uint64_t max_c = 0u;
    for (int s = 0; s < 256; ++s) {
        if (counts[s] == 0u) continue;
        uint32_t f = static_cast<uint32_t>((counts[s] * kRansM + total / 2u) / total);
        if (f == 0u) f = 1u;
        freq[s] = static_cast<uint16_t>(f);
        sum += static_cast<int32_t>(f);
        if (counts[s] > max_c) { max_c = counts[s]; max_s = s; }
    }
    while (sum > static_cast<int32_t>(kRansM)) {
        int best = max_s;
        if (freq[best] <= 1u) {
            best = -1;
            for (int s = 0; s < 256; ++s) {
                if (freq[s] > 1u && (best < 0 || freq[s] > freq[best])) best = s;
            }
        }
        if (best < 0) break;
        freq[best] -= 1u;
        sum -= 1;
    }
    while (sum < static_cast<int32_t>(kRansM)) {
        freq[max_s] += 1u;
        sum += 1;
    }
    uint32_t acc = 0u;
    for (int s = 0; s < 256; ++s) {
        start[s] = static_cast<uint16_t>(acc);
        acc += freq[s];
    }
}

void rans_write_sparse_table(std::vector<uint8_t>& out, const uint16_t freq[256]) {
    uint16_t nnz = 0u;
    for (int s = 0; s < 256; ++s) if (freq[s] > 0u) ++nnz;
    out.push_back(static_cast<uint8_t>(nnz & 0xFFu));
    out.push_back(static_cast<uint8_t>((nnz >> 8) & 0xFFu));
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0u) {
            out.push_back(static_cast<uint8_t>(s));
            out.push_back(static_cast<uint8_t>(freq[s] & 0xFFu));
            out.push_back(static_cast<uint8_t>((freq[s] >> 8) & 0xFFu));
        }
    }
}

bool rans_read_sparse_table(const uint8_t* data, uint64_t len, uint64_t& off, RansDecTable& tbl) noexcept {
    if (off > len || len - off < 2u) return false;
    const uint16_t nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    if (nnz == 0u || nnz > 256u || len - off < uint64_t(nnz) * 3u) return false;
    std::memset(tbl.freq, 0, sizeof(tbl.freq));
    uint32_t sum = 0u;
    for (uint16_t i = 0u; i < nnz; ++i) {
        const uint8_t s = data[off++];
        const uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
        off += 2u;
        if (f == 0u || tbl.freq[s] != 0u) return false;
        tbl.freq[s] = f;
        sum += f;
    }
    if (sum != kRansM) return false;
    uint32_t acc = 0u;
    for (int s = 0; s < 256; ++s) {
        tbl.start[s] = static_cast<uint16_t>(acc);
        if (tbl.freq[s] > 0u) {
            std::memset(tbl.lut + acc, static_cast<uint8_t>(s), tbl.freq[s]);
        }
        acc += tbl.freq[s];
    }
    return true;
}

inline bool rans_put_fast(uint32_t& x, const RansEncTable& tbl, uint8_t sym, uint8_t*& ptr_rev, const uint8_t* guard) noexcept {
    const uint32_t x_max = tbl.x_max[sym];
    while (x >= x_max) {
        if (ptr_rev <= guard) return false;
        *(--ptr_rev) = static_cast<uint8_t>(x & 0xFFu);
        x >>= 8;
    }
    const uint32_t f = tbl.freq[sym];
    const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(x) * static_cast<uint64_t>(tbl.rcp[sym])) >> tbl.rcp_shift[sym]);
    const uint32_t r = x - q * f;
    x = (q << kRansBits) + r + static_cast<uint32_t>(tbl.start[sym]);
    return true;
}

inline uint8_t rans_get_fast(uint32_t& x, const RansDecTable& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t sym = tbl.lut[slot];
    x = uint32_t(tbl.freq[sym]) * (x >> kRansBits) + (slot - uint32_t(tbl.start[sym]));
    while (x < kRansL) {
        if (ptr >= end) { ok = false; return 0u; }
        x = (x << 8) | uint32_t(*ptr++);
    }
    return sym;
}

// ============================================================================
// Bitmap Rank/Select Helper (512-bit = 8-word superblocks)
// ============================================================================
inline uint64_t select_in_word(uint64_t w, uint64_t k) noexcept {
    while (k-- > 0u) w &= (w - 1ull);
    return static_cast<uint64_t>(std::countr_zero(w));
}

inline uint64_t select1_dir(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* dir,
    uint64_t dir_len,
    uint64_t total_ones,
    uint64_t rank0_based
) noexcept {
    if (rank0_based >= total_ones || dir_len == 0u) return std::numeric_limits<uint64_t>::max();
    uint64_t lo = 0u, hi = dir_len;
    while (lo + 1u < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1);
        if (dir[mid] <= rank0_based) lo = mid;
        else hi = mid;
    }
    uint64_t rem = rank0_based - dir[lo];
    const uint64_t w_beg = lo * 8u;
    const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
    for (uint64_t wi = w_beg; wi < w_end; ++wi) {
        const uint64_t w = words[wi];
        const uint64_t pc = static_cast<uint64_t>(std::popcount(w));
        if (rem < pc) return (wi << 6) + select_in_word(w, rem);
        rem -= pc;
    }
    return std::numeric_limits<uint64_t>::max();
}

inline uint64_t select0_dir(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* dir1,
    uint64_t dir_len,
    uint64_t zero_rank0_based
) noexcept {
    if (num_words == 0u || dir_len == 0u) return std::numeric_limits<uint64_t>::max();
    const uint64_t total_zeros = num_words * 64u - (dir1[dir_len - 1u] + [&]() {
        uint64_t last_pc = 0u;
        for (uint64_t wi = (dir_len - 1u) * 8u; wi < num_words; ++wi) last_pc += static_cast<uint64_t>(std::popcount(words[wi]));
        return last_pc;
    }());
    if (zero_rank0_based >= total_zeros) return std::numeric_limits<uint64_t>::max();

    uint64_t lo = 0u, hi = dir_len;
    while (lo + 1u < hi) {
        const uint64_t mid = lo + ((hi - lo) >> 1);
        const uint64_t z_before_mid = mid * 512u - dir1[mid];
        if (z_before_mid <= zero_rank0_based) lo = mid;
        else hi = mid;
    }
    uint64_t rem = zero_rank0_based - (lo * 512u - dir1[lo]);
    const uint64_t w_beg = lo * 8u;
    const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
    for (uint64_t wi = w_beg; wi < w_end; ++wi) {
        const uint64_t inv = ~words[wi];
        const uint64_t zc = static_cast<uint64_t>(std::popcount(inv));
        if (rem < zc) return (wi << 6) + select_in_word(inv, rem);
        rem -= zc;
    }
    return std::numeric_limits<uint64_t>::max();
}

inline uint64_t read_packed_low(const uint64_t* low_bits, uint64_t idx, uint32_t low_width) noexcept {
    if (low_width == 0u) return 0u;
    const uint64_t bit_pos = idx * static_cast<uint64_t>(low_width);
    const uint64_t wi = bit_pos >> 6;
    const uint32_t bo = static_cast<uint32_t>(bit_pos & 63u);
    if (low_width == 64u) {
        if (bo == 0u) return low_bits[wi];
        return (low_bits[wi] >> bo) | (low_bits[wi + 1u] << (64u - bo));
    }
    const uint64_t mask = (1ull << low_width) - 1ull;
    uint64_t val = low_bits[wi] >> bo;
    if (bo + low_width > 64u) {
        val |= low_bits[wi + 1u] << (64u - bo);
    }
    return val & mask;
}

}  // anonymous namespace

extern "C" {

// ============================================================================
// ZEXP-SM Split / Merge
// ============================================================================
NEXUS_API int32_t nexus_zexp_split_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_exp,
    uint8_t* out_sm
) {
    if (!src_bf16 || !out_exp || !out_sm) return -1;
    if (count == 0u) return 0;
    if (count >= kZexpParThreshold && count <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t n_chunks = static_cast<uint32_t>((count + 65535u) / 65536u);
        nexus::io::nexus_global_spin_pool().parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t b = static_cast<uint64_t>(cb) * 65536u;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * 65536u);
            if (b < e) zexp_split_slice(src_bf16 + b, e - b, out_exp + b, out_sm + b);
        });
    } else {
        zexp_split_slice(src_bf16, count, out_exp, out_sm);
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
    if (count == 0u) return 0;
    if (count >= kZexpParThreshold && count <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t n_chunks = static_cast<uint32_t>((count + 65535u) / 65536u);
        nexus::io::nexus_global_spin_pool().parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t b = static_cast<uint64_t>(cb) * 65536u;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * 65536u);
            if (b < e) zexp_merge_slice(src_exp + b, src_sm + b, e - b, out_bf16 + b);
        });
    } else {
        zexp_merge_slice(src_exp, src_sm, count, out_bf16);
    }
    return 0;
}

// ============================================================================
// NXAR v2 4-Way Interleaved Conditional rANS(lo | hi)
// ============================================================================
NEXUS_API int64_t nexus_rans_lohi_encode_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_buf,
    uint64_t out_cap
) {
    if (!src_bf16 || !out_buf || count == 0u) return -1;
    const uint64_t raw_bytes = count * 2u;
    auto& pool = nexus::io::nexus_global_spin_pool();

    // 1. Single-pass joint 256 KiB uint32 histogram (uint64 overflow-safe only if count > 2^31)
    std::vector<uint64_t> hist16(65536u, 0u);
    if (count >= kRansBlockElems * 2u && pool.num_threads() > 1 && count <= 0x7FFFFFFFull) {
        const uint32_t n_chunks = static_cast<uint32_t>((count + kRansBlockElems - 1u) / kRansBlockElems);
        const int32_t max_nt = pool.num_threads();
        std::vector<uint32_t> loc(static_cast<size_t>(max_nt) * 65536u, 0u);
        int32_t used_nt = 1;
        pool.parallel_for_tid(n_chunks, [&](int32_t tid, int32_t nt, uint32_t cb, uint32_t ce) {
            if (tid == 0) used_nt = nt;
            uint32_t* lh = loc.data() + static_cast<size_t>(tid) * 65536u;
            const uint64_t b = static_cast<uint64_t>(cb) * kRansBlockElems;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * kRansBlockElems);
            for (uint64_t i = b; i < e; ++i) lh[src_bf16[i]] += 1u;
        });
        for (int32_t t = 0; t < used_nt; ++t) {
            const uint32_t* lh = loc.data() + static_cast<size_t>(t) * 65536u;
            for (uint32_t s = 0u; s < 65536u; ++s) hist16[s] += lh[s];
        }
    } else {
        for (uint64_t i = 0u; i < count; ++i) hist16[src_bf16[i]] += 1u;
    }

    // 2. Derive hi_counts and choose top-K frequent hi bytes purely from hist16 (zero 2nd read!)
    uint64_t hi_counts[256] = {};
    for (uint32_t hi = 0u; hi < 256u; ++hi) {
        uint64_t s = 0u;
        const uint64_t* row = hist16.data() + (hi << 8);
        for (uint32_t lo = 0u; lo < 256u; ++lo) s += row[lo];
        hi_counts[hi] = s;
    }

    int order[256];
    for (int s = 0; s < 256; ++s) order[s] = s;
    std::sort(order, order + 256, [&](int a, int b) { return hi_counts[a] > hi_counts[b]; });
    uint32_t n_top = 0u;
    const uint64_t min_ctx_cnt = std::max<uint64_t>(256u, count / 256u);
    for (uint32_t k = 0u; k < kRansMaxCtx; ++k) {
        if (hi_counts[order[k]] < min_ctx_cnt) break;
        ++n_top;
    }
    const uint32_t n_ctx = n_top + 1u;
    uint8_t hi_to_ctx[256];
    std::memset(hi_to_ctx, static_cast<uint8_t>(n_top), sizeof(hi_to_ctx));
    for (uint32_t k = 0u; k < n_top; ++k) hi_to_ctx[order[k]] = static_cast<uint8_t>(k);

    // 3. Derive conditional lo_counts purely from hist16 (zero 2nd read!)
    std::vector<std::array<uint64_t, 256>> lo_counts(n_ctx);
    for (auto& a : lo_counts) a.fill(0u);
    for (uint32_t hi = 0u; hi < 256u; ++hi) {
        if (hi_counts[hi] == 0u) continue;
        auto& dst_lo = lo_counts[hi_to_ctx[hi]];
        const uint64_t* row = hist16.data() + (hi << 8);
        for (uint32_t lo = 0u; lo < 256u; ++lo) dst_lo[lo] += row[lo];
    }

    // 4. Normalize tables + precompute branchless Barrett reciprocals
    RansEncTable hi_tbl;
    rans_normalize_counts(hi_counts, hi_tbl.freq, hi_tbl.start);
    rans_build_enc_rcp(hi_tbl);

    std::vector<RansEncTable> lo_tbls(n_ctx);
    for (uint32_t c = 0u; c < n_ctx; ++c) {
        rans_normalize_counts(lo_counts[c].data(), lo_tbls[c].freq, lo_tbls[c].start);
        rans_build_enc_rcp(lo_tbls[c]);
    }

    // 5. Encode independent blocks using NexusSpinPool + 4-lane register unroll
    const uint64_t n_blocks64 = (count + kRansBlockElems - 1u) / kRansBlockElems;
    if (n_blocks64 == 0u || n_blocks64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return -3;
    const uint32_t n_blocks = static_cast<uint32_t>(n_blocks64);

    struct EncBlock {
        uint32_t n_elems = 0u;
        uint32_t st[4] = {kRansL, kRansL, kRansL, kRansL};
        std::vector<uint8_t> bytes;
    };
    std::vector<EncBlock> blocks(n_blocks);
    std::atomic<bool> enc_ok{true};

    auto enc_one = [&](uint32_t bi) {
        const uint64_t b0 = static_cast<uint64_t>(bi) * kRansBlockElems;
        const uint64_t b1 = std::min<uint64_t>(count, b0 + kRansBlockElems);
        const uint32_t n = static_cast<uint32_t>(b1 - b0);
        blocks[bi].n_elems = n;
        const size_t cap = static_cast<size_t>(n) * 4u + 256u;
        std::vector<uint8_t> scratch(cap);
        uint8_t* const guard = scratch.data() + 16u;
        uint8_t* ptr = scratch.data() + cap;
        uint32_t s0 = kRansL, s1 = kRansL, s2 = kRansL, s3 = kRansL;
        uint32_t* lanes[4] = {&s0, &s1, &s2, &s3};

        const uint16_t* blk_src = src_bf16 + b0;
        uint32_t k = n;
        while (k > 0u && (k & 3u) != 0u) {
            const uint32_t idx = --k;
            const uint16_t w = blk_src[idx];
            const uint8_t hi = static_cast<uint8_t>(w >> 8);
            const uint8_t lo = static_cast<uint8_t>(w & 0xFFu);
            uint32_t& st = *lanes[idx & 3u];
            if (!rans_put_fast(st, lo_tbls[hi_to_ctx[hi]], lo, ptr, guard) ||
                !rans_put_fast(st, hi_tbl, hi, ptr, guard)) {
                enc_ok.store(false, std::memory_order_relaxed);
                return;
            }
        }
        for (; k >= 4u; k -= 4u) {
            const uint16_t w3 = blk_src[k - 1u];
            const uint16_t w2 = blk_src[k - 2u];
            const uint16_t w1 = blk_src[k - 3u];
            const uint16_t w0 = blk_src[k - 4u];
            const uint8_t hi3 = static_cast<uint8_t>(w3 >> 8), lo3 = static_cast<uint8_t>(w3 & 0xFFu);
            const uint8_t hi2 = static_cast<uint8_t>(w2 >> 8), lo2 = static_cast<uint8_t>(w2 & 0xFFu);
            const uint8_t hi1 = static_cast<uint8_t>(w1 >> 8), lo1 = static_cast<uint8_t>(w1 & 0xFFu);
            const uint8_t hi0 = static_cast<uint8_t>(w0 >> 8), lo0 = static_cast<uint8_t>(w0 & 0xFFu);
            if (!rans_put_fast(s3, lo_tbls[hi_to_ctx[hi3]], lo3, ptr, guard) ||
                !rans_put_fast(s3, hi_tbl, hi3, ptr, guard) ||
                !rans_put_fast(s2, lo_tbls[hi_to_ctx[hi2]], lo2, ptr, guard) ||
                !rans_put_fast(s2, hi_tbl, hi2, ptr, guard) ||
                !rans_put_fast(s1, lo_tbls[hi_to_ctx[hi1]], lo1, ptr, guard) ||
                !rans_put_fast(s1, hi_tbl, hi1, ptr, guard) ||
                !rans_put_fast(s0, lo_tbls[hi_to_ctx[hi0]], lo0, ptr, guard) ||
                !rans_put_fast(s0, hi_tbl, hi0, ptr, guard)) {
                enc_ok.store(false, std::memory_order_relaxed);
                return;
            }
        }
        blocks[bi].st[0] = s0; blocks[bi].st[1] = s1;
        blocks[bi].st[2] = s2; blocks[bi].st[3] = s3;
        blocks[bi].bytes.assign(ptr, scratch.data() + cap);
    };

    if (n_blocks == 1u || pool.num_threads() <= 1) {
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) enc_one(bi);
    } else {
        std::atomic<uint32_t> next_b{0u};
        const uint32_t nt_dispatch = std::min<uint32_t>(n_blocks, static_cast<uint32_t>(pool.num_threads()));
        pool.parallel_for(std::max<uint32_t>(32u, nt_dispatch), [&](uint32_t, uint32_t) {
            for (;;) {
                const uint32_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                if (bi >= n_blocks) break;
                enc_one(bi);
            }
        });
    }
    if (!enc_ok.load(std::memory_order_relaxed)) return -4;

    // 6. Assemble NXAR v2 container (29 B header + sparse tables + blocks)
    std::vector<uint8_t> body;
    body.reserve(static_cast<size_t>(std::min<uint64_t>(raw_bytes + 4096u, raw_bytes)));
    for (uint32_t k = 0u; k < n_top; ++k) body.push_back(static_cast<uint8_t>(order[k]));
    rans_write_sparse_table(body, hi_tbl.freq);
    for (uint32_t c = 0u; c < n_ctx; ++c) rans_write_sparse_table(body, lo_tbls[c].freq);
    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        push_u32_le(body, blocks[bi].n_elems);
        for (int l = 0; l < 4; ++l) push_u32_le(body, blocks[bi].st[l]);
        push_u32_le(body, static_cast<uint32_t>(blocks[bi].bytes.size()));
        body.insert(body.end(), blocks[bi].bytes.begin(), blocks[bi].bytes.end());
    }

    const uint64_t total_sz = 29u + static_cast<uint64_t>(body.size());
    if (total_sz >= raw_bytes) return 0; // incompressible -> caller uses RAW_BYPASS
    if (total_sz > out_cap) return -2;

    std::memcpy(out_buf, "NXAR", 4u);
    std::vector<uint8_t> hdr;
    hdr.reserve(25u);
    push_u64_le(hdr, count);
    hdr.push_back(static_cast<uint8_t>(n_top));
    push_u32_le(hdr, n_blocks);
    push_u32_le(hdr, crc32_ieee_fast(body.data(), static_cast<uint64_t>(body.size())));
    push_u64_le(hdr, static_cast<uint64_t>(body.size()));
    std::memcpy(out_buf + 4u, hdr.data(), 25u);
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
    if (std::memcmp(src_buf, "NXAR", 4u) != 0) return -2;

    const uint64_t count = read_u64_le(src_buf + 4u);
    const uint32_t n_top = src_buf[12u];
    const uint32_t n_blocks = read_u32_le(src_buf + 13u);
    const uint32_t crc_exp = read_u32_le(src_buf + 17u);
    const uint64_t body_len = read_u64_le(src_buf + 21u);

    if (count == 0u || count > out_count_cap || n_top > kRansMaxCtx ||
        n_blocks == 0u || body_len > src_len - 29u) {
        return -3;
    }

    const uint8_t* body = src_buf + 29u;
    if (crc32_ieee_fast(body, body_len) != crc_exp) return -4;

    uint64_t off = 0u;
    if (n_top > body_len) return -5;
    uint8_t hi_to_ctx[256];
    std::memset(hi_to_ctx, static_cast<uint8_t>(n_top), sizeof(hi_to_ctx));
    for (uint32_t k = 0u; k < n_top; ++k) hi_to_ctx[body[off++]] = static_cast<uint8_t>(k);

    RansDecTable hi_tbl;
    if (!rans_read_sparse_table(body, body_len, off, hi_tbl)) return -6;
    const uint32_t n_ctx = n_top + 1u;
    std::vector<RansDecTable> lo_tbls(n_ctx);
    for (uint32_t c = 0u; c < n_ctx; ++c) {
        if (!rans_read_sparse_table(body, body_len, off, lo_tbls[c])) return -7;
    }

    // Strict DoS guard BEFORE allocating jobs[n_blocks]
    if (off > body_len || static_cast<uint64_t>(n_blocks) * 24ull > body_len - off) return -8;

    struct DecJob {
        uint64_t out_off = 0u;
        uint32_t n_elems = 0u;
        uint32_t st[4] = {};
        const uint8_t* ptr = nullptr;
        const uint8_t* end = nullptr;
    };
    std::vector<DecJob> jobs(n_blocks);
    uint64_t cursor = 0u;
    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        if (body_len - off < 24u) return -8;
        const uint32_t n = read_u32_le(body + off); off += 4u;
        for (int l = 0; l < 4; ++l) { jobs[bi].st[l] = read_u32_le(body + off); off += 4u; }
        const uint32_t bsz = read_u32_le(body + off); off += 4u;
        if (bsz > body_len - off || n > count - cursor) return -9;
        jobs[bi].out_off = cursor;
        jobs[bi].n_elems = n;
        jobs[bi].ptr = body + off;
        jobs[bi].end = body + off + bsz;
        off += bsz;
        cursor += n;
    }
    if (cursor != count || off != body_len) return -10;

    std::atomic<bool> all_ok{true};
    auto dec_one = [&](uint32_t bi) {
        const DecJob& jb = jobs[bi];
        uint32_t s0 = jb.st[0], s1 = jb.st[1], s2 = jb.st[2], s3 = jb.st[3];
        uint32_t* lanes[4] = {&s0, &s1, &s2, &s3};
        const uint8_t* ptr = jb.ptr;
        const uint8_t* end = jb.end;
        uint16_t* dst = out_bf16 + jb.out_off;
        bool ok = true;
        uint32_t idx = 0u;
        for (; idx + 4u <= jb.n_elems; idx += 4u) {
            const uint8_t h0 = rans_get_fast(s0, hi_tbl, ptr, end, ok);
            const uint8_t l0 = rans_get_fast(s0, lo_tbls[hi_to_ctx[h0]], ptr, end, ok);
            const uint8_t h1 = rans_get_fast(s1, hi_tbl, ptr, end, ok);
            const uint8_t l1 = rans_get_fast(s1, lo_tbls[hi_to_ctx[h1]], ptr, end, ok);
            const uint8_t h2 = rans_get_fast(s2, hi_tbl, ptr, end, ok);
            const uint8_t l2 = rans_get_fast(s2, lo_tbls[hi_to_ctx[h2]], ptr, end, ok);
            const uint8_t h3 = rans_get_fast(s3, hi_tbl, ptr, end, ok);
            const uint8_t l3 = rans_get_fast(s3, lo_tbls[hi_to_ctx[h3]], ptr, end, ok);
            if (!ok) { all_ok.store(false, std::memory_order_relaxed); return; }
            dst[idx + 0u] = static_cast<uint16_t>((uint16_t(h0) << 8) | uint16_t(l0));
            dst[idx + 1u] = static_cast<uint16_t>((uint16_t(h1) << 8) | uint16_t(l1));
            dst[idx + 2u] = static_cast<uint16_t>((uint16_t(h2) << 8) | uint16_t(l2));
            dst[idx + 3u] = static_cast<uint16_t>((uint16_t(h3) << 8) | uint16_t(l3));
        }
        for (; idx < jb.n_elems; ++idx) {
            uint32_t& st = *lanes[idx & 3u];
            const uint8_t hi = rans_get_fast(st, hi_tbl, ptr, end, ok);
            const uint8_t lo = rans_get_fast(st, lo_tbls[hi_to_ctx[hi]], ptr, end, ok);
            if (!ok) { all_ok.store(false, std::memory_order_relaxed); return; }
            dst[idx] = static_cast<uint16_t>((uint16_t(hi) << 8) | uint16_t(lo));
        }
        if (ptr != end) {
            all_ok.store(false, std::memory_order_relaxed);
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (n_blocks == 1u || pool.num_threads() <= 1) {
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) dec_one(bi);
    } else {
        std::atomic<uint32_t> next_b{0u};
        const uint32_t nt_dispatch = std::min<uint32_t>(n_blocks, static_cast<uint32_t>(pool.num_threads()));
        pool.parallel_for(std::max<uint32_t>(32u, nt_dispatch), [&](uint32_t, uint32_t) {
            for (;;) {
                const uint32_t bi = next_b.fetch_add(1u, std::memory_order_relaxed);
                if (bi >= n_blocks) break;
                dec_one(bi);
            }
        });
    }
    if (!all_ok.load(std::memory_order_relaxed)) return -11;
    if (out_count) *out_count = count;
    return 0;
}

// ============================================================================
// Single-Pass Multi-Stride Shannon Entropy Probe (strides 1, 2, 4, 8, 16)
// ============================================================================
NEXUS_API int32_t nexus_entropy_probe_bytes(
    const uint8_t* src,
    uint64_t len,
    float* out_h_raw,
    float* out_h_best_delta,
    int32_t* out_best_stride
) {
    if (!src || !out_h_raw || !out_h_best_delta || !out_best_stride) return -1;
    if (len == 0u) {
        *out_h_raw = 0.0f;
        *out_h_best_delta = 0.0f;
        *out_best_stride = 1;
        return 0;
    }

    constexpr uint32_t kStrides[5] = {1u, 2u, 4u, 8u, 16u};
    constexpr uint64_t kMaxSamples = 65536u;
    uint32_t hist_raw[256] = {};
    uint32_t hist_d[5][256] = {};
    uint64_t cnt_raw = 0u;
    uint64_t cnt_d[5] = {};

    const uint64_t step = (len > kMaxSamples) ? (len / kMaxSamples) : 1u;
    for (uint64_t i = 0u; i < len; i += step) {
        const uint8_t b = src[i];
        hist_raw[b] += 1u;
        ++cnt_raw;
        for (int s = 0; s < 5; ++s) {
            if (i >= kStrides[s]) {
                hist_d[s][static_cast<uint8_t>(b - src[i - kStrides[s]])] += 1u;
                ++cnt_d[s];
            }
        }
    }

    auto shannon = [](const uint32_t h[256], uint64_t total) -> float {
        if (total == 0u) return 0.0f;
        const double inv_t = 1.0 / static_cast<double>(total);
        double ent = 0.0;
        for (int c = 0; c < 256; ++c) {
            if (h[c] == 0u) continue;
            const double p = static_cast<double>(h[c]) * inv_t;
            ent -= p * std::log2(p);
        }
        return static_cast<float>(std::max(0.0, ent));
    };

    const float h_raw = shannon(hist_raw, cnt_raw);
    float best_hd = h_raw;
    int32_t best_stride = 1;
    bool found_delta = false;
    for (int s = 0; s < 5; ++s) {
        if (cnt_d[s] == 0u) continue;
        const float hd = shannon(hist_d[s], cnt_d[s]);
        if (!found_delta || hd < best_hd) {
            best_hd = hd;
            best_stride = static_cast<int32_t>(kStrides[s]);
            found_delta = true;
        }
    }
    *out_h_raw = h_raw;
    *out_h_best_delta = found_delta ? best_hd : h_raw;
    *out_best_stride = best_stride;
    return 0;
}

// ============================================================================
// Single-Read Fused-Histogram 8-Bit LSD Radix Sort (with constant-byte skip)
// ============================================================================
NEXUS_API int32_t nexus_lsd_radix_sort_u64(
    const uint64_t* src,
    uint64_t* dst,
    uint64_t n
) {
    if ((!src || !dst) && n > 0u) return -1;
    if (n == 0u) return 0;
    if (n <= 64u) {
        if (src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        std::sort(dst, dst + n);
        return 0;
    }

    uint64_t hist[8][256] = {};
    for (uint64_t i = 0u; i < n; ++i) {
        const uint64_t v = src[i];
        hist[0][ v        & 0xFFu] += 1u;
        hist[1][(v >>  8) & 0xFFu] += 1u;
        hist[2][(v >> 16) & 0xFFu] += 1u;
        hist[3][(v >> 24) & 0xFFu] += 1u;
        hist[4][(v >> 32) & 0xFFu] += 1u;
        hist[5][(v >> 40) & 0xFFu] += 1u;
        hist[6][(v >> 48) & 0xFFu] += 1u;
        hist[7][(v >> 56) & 0xFFu] += 1u;
    }

    int active_passes[8];
    int num_active = 0;
    for (int p = 0; p < 8; ++p) {
        bool constant = false;
        for (int b = 0; b < 256; ++b) {
            if (hist[p][b] == n) { constant = true; break; }
        }
        if (!constant) active_passes[num_active++] = p;
    }

    if (num_active == 0) {
        if (src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        return 0;
    }

    std::vector<uint64_t> tmp(static_cast<size_t>(n));
    const uint64_t* cur_src = src;
    uint64_t* cur_dst = (num_active & 1) ? dst : tmp.data();

    // If in-place (src == dst) and odd number of passes, pass 0 cannot overwrite src while reading.
    std::vector<uint64_t> src_copy;
    if (src == dst && (num_active & 1) != 0) {
        src_copy.assign(src, src + n);
        cur_src = src_copy.data();
    }

    for (int ai = 0; ai < num_active; ++ai) {
        const int pass = active_passes[ai];
        const uint32_t shift = static_cast<uint32_t>(pass * 8);
        uint64_t off[256];
        uint64_t sum = 0u;
        for (int b = 0; b < 256; ++b) {
            off[b] = sum;
            sum += hist[pass][b];
        }
        for (uint64_t i = 0u; i < n; ++i) {
            const uint64_t v = cur_src[i];
            cur_dst[off[(v >> shift) & 0xFFu]++] = v;
        }
        cur_src = cur_dst;
        cur_dst = (cur_dst == dst) ? tmp.data() : dst;
    }
    return 0;
}

// ============================================================================
// Bitmap Popcount & Bounds-Checked 512-bit Rank/Select Batch
// ============================================================================
NEXUS_API uint64_t nexus_bitmap_popcount(const uint64_t* words, uint64_t num_words) {
    if (!words || num_words == 0u) return 0u;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < num_words; ++i) {
        total += static_cast<uint64_t>(std::popcount(words[i]));
    }
    return total;
}

NEXUS_API int32_t nexus_bitmap_rank_select_batch(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* rank_dir,
    const uint64_t* queries,
    uint64_t num_q,
    int32_t is_select,
    uint64_t* out_res
) {
    if (!words || (num_q > 0u && (!queries || !out_res))) return -1;
    if (num_q == 0u) return 0;

    const uint64_t total_bits = num_words * 64u;
    if (num_words == 0u) {
        const uint64_t fill_v = (is_select != 0) ? std::numeric_limits<uint64_t>::max() : 0u;
        for (uint64_t i = 0u; i < num_q; ++i) out_res[i] = fill_v;
        return 0;
    }

    const uint64_t dir_len = (num_words + 7u) / 8u;
    std::vector<uint64_t> local_dir;
    const uint64_t* dir = rank_dir;
    if (!dir) {
        local_dir.resize(static_cast<size_t>(dir_len));
        uint64_t acc = 0u;
        for (uint64_t sb = 0u; sb < dir_len; ++sb) {
            local_dir[static_cast<size_t>(sb)] = acc;
            const uint64_t w_beg = sb * 8u;
            const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
            for (uint64_t wi = w_beg; wi < w_end; ++wi) {
                acc += static_cast<uint64_t>(std::popcount(words[wi]));
            }
        }
        dir = local_dir.data();
    }

    uint64_t total_ones = dir[dir_len - 1u];
    for (uint64_t wi = (dir_len - 1u) * 8u; wi < num_words; ++wi) {
        total_ones += static_cast<uint64_t>(std::popcount(words[wi]));
    }

    if (is_select == 0) {
        for (uint64_t qi = 0u; qi < num_q; ++qi) {
            const uint64_t q = queries[qi];
            if (q >= total_bits) {
                out_res[qi] = total_ones;
                continue;
            }
            const uint64_t wi = q >> 6;
            const uint32_t bo = static_cast<uint32_t>(q & 63u);
            const uint64_t sb = wi >> 3;
            uint64_t r = dir[sb];
            for (uint64_t k = sb * 8u; k < wi; ++k) {
                r += static_cast<uint64_t>(std::popcount(words[k]));
            }
            if (bo > 0u) {
                const uint64_t mask = (1ull << bo) - 1ull;
                r += static_cast<uint64_t>(std::popcount(words[wi] & mask));
            }
            out_res[qi] = r;
        }
    } else {
        for (uint64_t qi = 0u; qi < num_q; ++qi) {
            out_res[qi] = select1_dir(words, num_words, dir, dir_len, total_ones, queries[qi]);
        }
    }
    return 0;
}

// ============================================================================
// Bounds-Checked Monotone u64 Elias-Fano next_geq Batch Query
// ============================================================================
NEXUS_API int32_t nexus_elias_fano_next_geq_batch(
    const uint64_t* high_bits,
    uint64_t hb_words,
    const uint64_t* low_bits,
    uint64_t n,
    uint32_t low_width,
    uint64_t base,
    const uint64_t* queries,
    uint64_t num_q,
    uint64_t* out_vals,
    uint64_t* out_idxs
) {
    if (!high_bits || (low_width > 0u && n > 0u && !low_bits) ||
        low_width > 64u || (num_q > 0u && (!queries || !out_vals || !out_idxs))) {
        return -1;
    }
    if (num_q == 0u) return 0;

    const uint64_t hb_total_bits = hb_words * 64u;
    if (n == 0u || hb_words == 0u || n > hb_total_bits) {
        for (uint64_t qi = 0u; qi < num_q; ++qi) {
            out_vals[qi] = std::numeric_limits<uint64_t>::max();
            out_idxs[qi] = n;
        }
        return (n == 0u) ? 0 : -2;
    }

    // Build 512-bit rank1 superblock directory over high_bits for O(log hb_words) select0.
    const uint64_t dir_len = (hb_words + 7u) / 8u;
    std::vector<uint64_t> dir1(static_cast<size_t>(dir_len));
    uint64_t acc1 = 0u;
    for (uint64_t sb = 0u; sb < dir_len; ++sb) {
        dir1[static_cast<size_t>(sb)] = acc1;
        const uint64_t w_beg = sb * 8u;
        const uint64_t w_end = std::min<uint64_t>(hb_words, w_beg + 8u);
        for (uint64_t wi = w_beg; wi < w_end; ++wi) {
            acc1 += static_cast<uint64_t>(std::popcount(high_bits[wi]));
        }
    }
    if (acc1 < n) return -3; // malformed Elias-Fano: fewer than n one-bits

    auto compose_val = [&](uint64_t idx, uint64_t h) -> uint64_t {
        const uint64_t l = read_packed_low(low_bits, idx, low_width);
        const uint64_t delta = (low_width == 64u) ? l : ((h << low_width) | l);
        return base + delta;
    };

    const uint64_t max_h = hb_total_bits - n;
    for (uint64_t qi = 0u; qi < num_q; ++qi) {
        const uint64_t q = queries[qi];
        uint64_t pos = 0u;
        uint64_t idx = 0u;

        if (q > base && low_width < 64u) {
            const uint64_t qh = (q - base) >> low_width;
            if (qh > max_h) {
                out_vals[qi] = std::numeric_limits<uint64_t>::max();
                out_idxs[qi] = n;
                continue;
            }
            if (qh > 0u) {
                const uint64_t zpos = select0_dir(high_bits, hb_words, dir1.data(), dir_len, qh - 1u);
                if (zpos == std::numeric_limits<uint64_t>::max() || zpos + 1u >= hb_total_bits) {
                    out_vals[qi] = std::numeric_limits<uint64_t>::max();
                    out_idxs[qi] = n;
                    continue;
                }
                pos = zpos + 1u;
                idx = pos - qh; // exact number of 1-bits strictly before pos
            }
        }

        bool found = false;
        while (idx < n && pos < hb_total_bits) {
            uint64_t wi = pos >> 6;
            uint32_t bo = static_cast<uint32_t>(pos & 63u);
            uint64_t w = high_bits[wi] >> bo;
            if (w == 0u) {
                bo = 0u;
                do {
                    ++wi;
                    if (wi >= hb_words) { pos = hb_total_bits; break; }
                    w = high_bits[wi];
                } while (w == 0u);
            }
            if (pos >= hb_total_bits) break;
            pos = (wi << 6) + static_cast<uint64_t>(bo) + static_cast<uint64_t>(std::countr_zero(w));
            if (pos >= hb_total_bits || idx > pos) break;
            const uint64_t h = pos - idx;
            const uint64_t v = compose_val(idx, h);
            if (v >= q) {
                out_vals[qi] = v;
                out_idxs[qi] = idx;
                found = true;
                break;
            }
            ++pos;
            ++idx;
        }
        if (!found) {
            out_vals[qi] = std::numeric_limits<uint64_t>::max();
            out_idxs[qi] = n;
        }
    }
    return 0;
}

}  // extern "C"
