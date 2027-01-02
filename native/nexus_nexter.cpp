/*
 * NEXUS v30.0 HYPERION Portable C++20 Nexter v6.0 Core
 *
 * Implements:
 *   - Runtime CPUID-checked PCLMULQDQ IEEE CRC32 (Slicing-by-8 fallback on non-PCLMUL/ARM64)
 *   - ZEXP-SM BF16 <-> (exp8, sm8) split/merge (AVX2, 5-instr ARM64 NEON, Scalar)
 *   - ZEXP-COMPACT lossless single-table BF16 codec ("NXZC3001", 32B header, 0 bit flips):
 *       * exp_codec/sm_codec: 0=RAW, 1=COMPACT_RANS8_12B
 *       * flags bit0: RAW_BYPASS (body is raw count*2 LE bytes)
 *   - NXAR v4 8-substream 16-bit conditional rANS(lo | hi) (tag byte 12 = 0xC0 | n_top):
 *       * 8 independent sub-streams (ptr[0..7]) per block + per-block CRC32
 *       * Single-pass encode histogram (16K sample -> top contexts -> 1 parallel pass)
 *       * Direct write into out_buf + hdr (zero per-block vector copy)
 *       * thread_local compact split decode LUT (sym[4096] + freq_start[256], 0 heap alloc)
 *       * Full backward-compatible decode for v1/v2/v3/v4 + _ex(verify_crc, single_thread)
 *   - Single-pass multi-stride Shannon entropy probe (strides 1, 2, 4, 8, 16)
 *   - Fused single-pass 8-histogram parallel radix sort + direct out-of-place scatter
 *     + sorting networks (n<=8) / insertion sort (0 memcpy, 0 cycle-chasing)
 *   - Rank9 2-level bitmap directory + fused parallel contains+inclusive_rank
 *     + runtime CPUID-guarded BMI2 PDEP/TZCNT select (SWAR fallback on non-BMI2/ARM64)
 *   - Bounds-checked monotone u64 Elias-Fano next_geq batch query
 */

#ifndef NEXUS_BUILD_DLL
#define NEXUS_BUILD_DLL
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(__x86_64__) || defined(_M_X64)
  #define NEXUS_NX_X64 1
  #include <immintrin.h>
  #include <wmmintrin.h>
  #if defined(_MSC_VER)
    #include <intrin.h>
  #else
    #include <cpuid.h>
  #endif
#endif

#if defined(__AVX2__)
  #define NEXUS_NX_AVX2 1
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_NX_NEON 1
  #include <arm_neon.h>
#endif

#if defined(_MSC_VER)
  #define NEXUS_TARGET_PCLMUL
  #define NEXUS_TARGET_BMI2
  #define NEXUS_TARGET_PCLMUL_AVX2
  #define NEXUS_TARGET_BMI2_AVX2
  #define NEXUS_TARGET_BMI2_PCLMUL_AVX2
#elif defined(NEXUS_NX_X64)
  #define NEXUS_TARGET_PCLMUL __attribute__((target("pclmul,sse4.1")))
  #define NEXUS_TARGET_BMI2   __attribute__((target("bmi2,bmi")))
  #if defined(NEXUS_NX_AVX2)
    #define NEXUS_TARGET_PCLMUL_AVX2      __attribute__((target("pclmul,sse4.1,avx2")))
    #define NEXUS_TARGET_BMI2_AVX2        __attribute__((target("bmi2,bmi,avx2")))
    #define NEXUS_TARGET_BMI2_PCLMUL_AVX2 __attribute__((target("bmi2,bmi,pclmul,sse4.1,avx2")))
  #else
    #define NEXUS_TARGET_PCLMUL_AVX2      NEXUS_TARGET_PCLMUL
    #define NEXUS_TARGET_BMI2_AVX2        NEXUS_TARGET_BMI2
    #define NEXUS_TARGET_BMI2_PCLMUL_AVX2 __attribute__((target("bmi2,bmi,pclmul,sse4.1")))
  #endif
#else
  #define NEXUS_TARGET_PCLMUL
  #define NEXUS_TARGET_BMI2
  #define NEXUS_TARGET_PCLMUL_AVX2
  #define NEXUS_TARGET_BMI2_AVX2
  #define NEXUS_TARGET_BMI2_PCLMUL_AVX2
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

// ============================================================================
// Grow-Only 64-Byte Aligned Scratch Buffer (bind raw pointer before parallel!)
// ============================================================================
template <typename T>
class AlignedScratch {
public:
    AlignedScratch() = default;
    ~AlignedScratch() { release(); }
    AlignedScratch(const AlignedScratch&) = delete;
    AlignedScratch& operator=(const AlignedScratch&) = delete;

    T* ensure(size_t count) {
        if (count > cap_) {
            release();
            const size_t bytes = ((count * sizeof(T)) + 63u) & ~static_cast<size_t>(63u);
            ptr_ = static_cast<T*>(nexus::io::aligned_alloc_page(bytes, 64u));
            cap_ = ptr_ ? count : 0u;
        }
        return ptr_;
    }

    void release() noexcept {
        if (ptr_) {
            nexus::io::aligned_free_page(ptr_);
            ptr_ = nullptr;
            cap_ = 0u;
        }
    }

private:
    T* ptr_ = nullptr;
    size_t cap_ = 0u;
};

struct NexterTlsScratch {
    AlignedScratch<uint8_t>  exp;
    AlignedScratch<uint8_t>  sm;
    AlignedScratch<uint32_t> ec;
    AlignedScratch<uint32_t> sc;
    AlignedScratch<uint16_t> v5_blk_u16;
    AlignedScratch<uint8_t>  exp_enc;
    AlignedScratch<uint8_t>  sm_enc;
    AlignedScratch<uint8_t>  dec_exp;
    AlignedScratch<uint8_t>  dec_sm;
    AlignedScratch<uint16_t> r16_scr;
    AlignedScratch<uint8_t>  p0;
    AlignedScratch<uint8_t>  hi;
    AlignedScratch<uint8_t>  lo;
    AlignedScratch<uint8_t>  c0;
    AlignedScratch<uint8_t>  c1;
    AlignedScratch<uint8_t>  c2;
    AlignedScratch<uint8_t>  c3;
    AlignedScratch<uint8_t>  dp0;
    AlignedScratch<uint8_t>  dhi;
    AlignedScratch<uint8_t>  dlo;
    AlignedScratch<uint8_t>  d3;
    AlignedScratch<uint8_t>  p4_p0;
    AlignedScratch<uint8_t>  p4_p1;
    AlignedScratch<uint8_t>  p4_p2;
    AlignedScratch<uint8_t>  p4_p3;
    AlignedScratch<uint16_t> p4_codes;
    AlignedScratch<uint16_t> dt_buf;
    AlignedScratch<uint16_t> p5_small;
    AlignedScratch<uint16_t> p5_esc;
    AlignedScratch<uint8_t>  p5_rem;
    AlignedScratch<uint16_t> p5_anc;
    AlignedScratch<uint8_t>  p5_qcomp;
    AlignedScratch<uint16_t> p5_inv_lut;
    AlignedScratch<uint8_t>  p5_arena;
    AlignedScratch<uint8_t>  ps_cand1;
    AlignedScratch<uint8_t>  ps_cand2;
    AlignedScratch<uint8_t>  compact_copy;
    AlignedScratch<uint8_t>  v8_lane_tmp;
    AlignedScratch<uint8_t>  v9_sm_tmp;
    AlignedScratch<uint8_t>  v9_exp_tmp;
    AlignedScratch<uint8_t>  st_tile;
    AlignedScratch<uint64_t> rad_off;
    AlignedScratch<uint64_t> rad_tmp;
    AlignedScratch<uint64_t> rad_sub_tmp;
    AlignedScratch<uint64_t> r9;

    struct NxaqTileScratch {
        std::vector<uint8_t>  d_hi, d_lo, d_delta, sign_bytes;
        std::vector<uint8_t>  q_raw, q_sym, q2_raw;
        std::vector<uint8_t>  tmp_t, tmp_r, lane_b;
        std::vector<uint8_t>  d_dir_enc, d_del_enc, q_enc, q2_enc;
        std::vector<uint16_t> r16_s;
        std::vector<uint8_t>  dec_d_hi, dec_q, dec_q2;

        void release_all() noexcept {
            std::vector<uint8_t>().swap(d_hi);      std::vector<uint8_t>().swap(d_lo);
            std::vector<uint8_t>().swap(d_delta);   std::vector<uint8_t>().swap(sign_bytes);
            std::vector<uint8_t>().swap(q_raw);     std::vector<uint8_t>().swap(q_sym);
            std::vector<uint8_t>().swap(q2_raw);    std::vector<uint8_t>().swap(tmp_t);
            std::vector<uint8_t>().swap(tmp_r);     std::vector<uint8_t>().swap(lane_b);
            std::vector<uint8_t>().swap(d_dir_enc); std::vector<uint8_t>().swap(d_del_enc);
            std::vector<uint8_t>().swap(q_enc);     std::vector<uint8_t>().swap(q2_enc);
            std::vector<uint16_t>().swap(r16_s);
            std::vector<uint8_t>().swap(dec_d_hi);  std::vector<uint8_t>().swap(dec_q);
            std::vector<uint8_t>().swap(dec_q2);
        }
    } nxaq;

    struct NxacWireScratch {
        std::vector<uint8_t> payload;
        std::vector<float>   signed_all;
        std::vector<uint8_t> mask;
        std::vector<float>   active_signed;
        std::vector<float>   unpack_tmp;

        void release_all() noexcept {
            std::vector<uint8_t>().swap(payload);
            std::vector<float>().swap(signed_all);
            std::vector<uint8_t>().swap(mask);
            std::vector<float>().swap(active_signed);
            std::vector<float>().swap(unpack_tmp);
        }
    } nxac;

    void release_all() noexcept {
        exp.release(); sm.release(); ec.release(); sc.release();
        v5_blk_u16.release(); exp_enc.release(); sm_enc.release();
        dec_exp.release(); dec_sm.release(); r16_scr.release();
        p0.release(); hi.release(); lo.release();
        c0.release(); c1.release(); c2.release(); c3.release();
        dp0.release(); dhi.release(); dlo.release(); d3.release();
        p4_p0.release(); p4_p1.release(); p4_p2.release(); p4_p3.release();
        p4_codes.release(); dt_buf.release();
        p5_small.release(); p5_esc.release(); p5_rem.release();
        p5_anc.release(); p5_qcomp.release(); p5_inv_lut.release();
        p5_arena.release(); ps_cand1.release(); ps_cand2.release(); compact_copy.release();
        v8_lane_tmp.release();
        v9_sm_tmp.release(); v9_exp_tmp.release(); st_tile.release();
        rad_off.release(); rad_tmp.release(); rad_sub_tmp.release(); r9.release();
        nxaq.release_all();
        nxac.release_all();
    }
};

thread_local NexterTlsScratch g_tls_scratch;

constexpr uint64_t kZexpParThreshold = 262144u;

constexpr uint32_t kRansBits = 12u;
constexpr uint32_t kRansM = 1u << kRansBits;      // 4096
constexpr uint32_t kRansMask = kRansM - 1u;       // 4095
constexpr uint32_t kRansL = 1u << 22;             // v2 8-bit rANS lower bound
constexpr uint32_t kRansL_v3 = 1u << 16;          // v3 16-bit rANS lower bound
constexpr uint32_t kRansMaxCtx = 32u;             // top-32 hi contexts + 1 fallback bucket
constexpr uint32_t kRansBlockElems = 262144u;     // v2 legacy block size
constexpr uint8_t  kNxarV3Flag = 0x80u;           // header byte 12 bit 7 -> NXAR v3
constexpr uint8_t  kNxarV4Tag  = 0xC0u;           // header byte 12 bits 7:6 == 11 -> NXAR v4
constexpr uint8_t  kNxarV5Tag  = 0xF0u;           // header byte 12 bits 7:4 == 1111 -> NXAR v5/v6
constexpr uint8_t  kNxarV6Bit  = 0x04u;           // header byte 12 bit 2 == 1 -> NXAR v6 (0xF4..0xF7 dual 16-lane)
constexpr uint8_t  kNxarV7Bit  = 0x08u;           // header byte 12 bit 3 == 1 -> NXAR v7 (0xF9: 4-stream tANS-10b exp8 + raw sm8)
constexpr uint8_t  kNxarV8Tag  = 0xFCu;           // header byte 12 bits 7:2 == 111111 -> NXAR v8 (0xFD: 8-lane backward-LE tANS-10b exp8 + raw sm8)
constexpr uint8_t  kNxarV9Tag  = 0xFEu;           // header byte 12 == 0xFE -> NXAR v9 (single-pass block-fused: sm_raw first + 8-lane tANS-10b exp8)
constexpr uint8_t  kNxarV5FlagRawSm  = 0x01u;     // v5/v6/v7/v8: sm8 plane stored raw (entropy-gated bypass)
constexpr uint8_t  kNxarV5FlagRawExp = 0x02u;     // v5/v6: exp8 plane stored raw
constexpr uint32_t kTansBits       = 10u;
constexpr uint32_t kTansL          = 1u << kTansBits; // 1024
constexpr uint32_t kTansMask       = kTansL - 1u;     // 1023
constexpr uint32_t kTansSpreadStep = (kTansL >> 1) + (kTansL >> 3) + 3u; // 643 (coprime to 1024)
constexpr uint32_t kTansMaxNnz     = 64u;
constexpr uint32_t kNxarV7BlkHdrBytes = 20u;     // n_elems(4) + st[4](8) + pay_len(4) + blk_crc(4)
constexpr uint32_t kNxarV8BlkHdrBytes = 56u;     // n_elems(4) + init_st[8](16) + lane_len[8](32) + blk_crc(4)
constexpr uint32_t kNxarV4BlockHdrBytes = 72u;    // n_elems(4) + st[8](32) + stream_len[8](32) + blk_crc32(4)

// Mobile state codec header ("NXST3301", 24 bytes):
//   magic(8B) + flags(1B: 0=RAW, 1=TILED_ZEXP) + rsv[3](3B) + orig_bytes(8B u64 LE) + body_crc32(4B u32 LE)
constexpr uint64_t kStHeaderBytes = 24u;
constexpr uint8_t  kStFlagRaw = 0u;
constexpr uint8_t  kStFlagTiledZexp = 1u;
constexpr uint64_t kStTileBytes = 1024ull * 1024ull;

// ZEXP-COMPACT locked header format (32 bytes):
//   magic "NXZC3001" (8B) + flags(1B) + exp_codec(1B) + sm_codec(1B) + rsv(1B)
//   + count(8B u64 LE) + exp_bytes(4B u32 LE) + sm_bytes(4B u32 LE) + body_crc32(4B u32 LE)
// Codec byte IDs:
//   0 = RAW (uncompressed raw bytes, length == count)
//   1 = COMPACT_RANS8_12B (legacy 8-lane 8-bit rANS stream with M=4096, L=2^22)
//   2 = ZLIB (handled by Python fallback; native decoder returns -9 / -12)
//   3 = COMPACT_RANS16_12B (16-lane AVX2 16-bit rANS stream with M=4096, L=2^16)
// flags bit 0 (0x01) = RAW_BYPASS (body is raw count*2 little-endian uint16 bytes)
constexpr uint64_t kZxcHeaderBytes = 32u;
constexpr uint8_t  kZxcFlagRawBypass = 0x01u;
constexpr uint8_t  kZxcCodecRaw = 0u;
constexpr uint8_t  kZxcCodecRans8 = 1u;
constexpr uint8_t  kZxcCodecZlib = 2u;
constexpr uint8_t  kZxcCodecRans16 = 3u;
constexpr uint8_t  kZxcCodecTans10 = 4u;

// NXDB3001 DELTA_BP locked header format (32 bytes):
//   magic "NXDB3001" (8B) + pred_id(1B) + elem_bytes(1B) + num_planes(1B) + flags(1B)
//   + plane_codecs[4](4B) + H(4B u32 LE) + T(4B u32 LE) + D(4B u32 LE) + body_crc32(4B u32 LE)
constexpr uint64_t kDbHeaderBytes = 32u;
constexpr uint8_t  kDbPredCompactMonoDelta = 3u;
constexpr uint8_t  kDbPredZeroCollapseRice = 4u;
constexpr uint8_t  kDbPredHeadPartP5 = 5u;
constexpr uint8_t  kDbPlaneRaw = 0u;
constexpr uint8_t  kDbPlaneZlib = 1u;
constexpr uint8_t  kDbPlaneLzma = 2u;
constexpr uint8_t  kDbPlaneRans16 = 3u;
constexpr uint8_t  kDbPlaneRans16_4L = 4u;
constexpr uint8_t  kDbPlaneTans10_8L = 5u;

// ============================================================================
// Runtime x86_64 Feature Detection (PCLMULQDQ, BMI2)
// ============================================================================
struct CpuFeatures {
    bool has_pclmul = false;
    bool has_bmi2 = false;
};

const CpuFeatures& get_cpu_features() noexcept {
    static const CpuFeatures feat = []() noexcept {
        CpuFeatures f{};
#if defined(NEXUS_NX_X64)
        int r1[4] = {};
        int r7[4] = {};
  #if defined(_MSC_VER)
        __cpuid(r1, 0);
        const int max_leaf = r1[0];
        if (max_leaf >= 1) {
            __cpuid(r1, 1);
            // PCLMULQDQ = ECX bit 1, SSE4.1 = ECX bit 19
            f.has_pclmul = ((r1[2] & (1 << 1)) != 0) && ((r1[2] & (1 << 19)) != 0);
        }
        if (max_leaf >= 7) {
            __cpuidex(r7, 7, 0);
            // BMI1 = EBX bit 3, BMI2 = EBX bit 8
            f.has_bmi2 = ((r7[1] & (1 << 3)) != 0) && ((r7[1] & (1 << 8)) != 0);
        }
  #else
        unsigned int max_leaf = __get_cpuid_max(0, nullptr);
        if (max_leaf >= 1u) {
            unsigned int a = 0, b = 0, c = 0, d = 0;
            __cpuid(1, a, b, c, d);
            f.has_pclmul = ((c & (1u << 1)) != 0u) && ((c & (1u << 19)) != 0u);
        }
        if (max_leaf >= 7u) {
            unsigned int a = 0, b = 0, c = 0, d = 0;
            __cpuid_count(7, 0, a, b, c, d);
            f.has_bmi2 = ((b & (1u << 3)) != 0u) && ((b & (1u << 8)) != 0u);
        }
  #endif
#endif
        return f;
    }();
    return feat;
}

// ============================================================================
// IEEE CRC32: Slicing-by-8 + Runtime CPUID-Checked PCLMULQDQ Folding
// (Exact match to zlib.crc32 / IEEE polynomial 0xEDB88320)
// ============================================================================
const uint32_t (*get_crc32_table() noexcept)[256] {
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
    return tbl;
}

uint32_t crc32_ieee_slicing8_update(uint32_t crc_init, const uint8_t* data, uint64_t len) noexcept {
    const auto tbl = get_crc32_table();
    uint32_t crc = ~crc_init;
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

#if defined(NEXUS_NX_X64)
NEXUS_TARGET_PCLMUL
uint32_t crc32_ieee_pclmul_update(uint32_t crc_init, const uint8_t* data, uint64_t len) noexcept {
    if (len < 64u) return crc32_ieee_slicing8_update(crc_init, data, len);
    const auto tbl = get_crc32_table();

    // Intel reflected carry-less folding constants for IEEE 0x104C11DB7 (verified 0xdf68476a)
    const __m128i k1k2 = _mm_set_epi64x(0x00000001c6e41596ll, 0x0000000154442bd4ll);
    const __m128i k3k4 = _mm_set_epi64x(0x00000000ccaa009ell, 0x00000001751997d0ll);
    const __m128i k5   = _mm_set_epi64x(0x0000000000000000ll, 0x0000000163cd6124ll);
    const __m128i pmu  = _mm_set_epi64x(0x00000001f7011641ll, 0x00000001db710641ll);
    const __m128i mask32 = _mm_set_epi64x(0ll, 0x00000000FFFFFFFFll);

    __m128i x0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 0));
    __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16));
    __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32));
    __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48));
    x0 = _mm_xor_si128(x0, _mm_set_epi32(0, 0, 0, static_cast<int>(~crc_init)));

    uint64_t i = 64u;
    for (; i + 64u <= len; i += 64u) {
        const __m128i y0 = _mm_clmulepi64_si128(x0, k1k2, 0x11);
        const __m128i y1 = _mm_clmulepi64_si128(x1, k1k2, 0x11);
        const __m128i y2 = _mm_clmulepi64_si128(x2, k1k2, 0x11);
        const __m128i y3 = _mm_clmulepi64_si128(x3, k1k2, 0x11);
        x0 = _mm_clmulepi64_si128(x0, k1k2, 0x00);
        x1 = _mm_clmulepi64_si128(x1, k1k2, 0x00);
        x2 = _mm_clmulepi64_si128(x2, k1k2, 0x00);
        x3 = _mm_clmulepi64_si128(x3, k1k2, 0x00);
        x0 = _mm_xor_si128(_mm_xor_si128(x0, y0), _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 0)));
        x1 = _mm_xor_si128(_mm_xor_si128(x1, y1), _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 16)));
        x2 = _mm_xor_si128(_mm_xor_si128(x2, y2), _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 32)));
        x3 = _mm_xor_si128(_mm_xor_si128(x3, y3), _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i + 48)));
    }

    // Fold 4x128 -> 1x128
    __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x11), _mm_clmulepi64_si128(x0, k3k4, 0x00));
    x1 = _mm_xor_si128(x1, t);
    t = _mm_xor_si128(_mm_clmulepi64_si128(x1, k3k4, 0x11), _mm_clmulepi64_si128(x1, k3k4, 0x00));
    x2 = _mm_xor_si128(x2, t);
    t = _mm_xor_si128(_mm_clmulepi64_si128(x2, k3k4, 0x11), _mm_clmulepi64_si128(x2, k3k4, 0x00));
    x0 = _mm_xor_si128(x3, t);

    for (; i + 16u <= len; i += 16u) {
        t = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x11), _mm_clmulepi64_si128(x0, k3k4, 0x00));
        x0 = _mm_xor_si128(t, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + i)));
    }

    // Reduce 128b -> 96b -> 64b
    __m128i r = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x10), _mm_srli_si128(x0, 8));
    r = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(r, mask32), k5, 0x00), _mm_srli_si128(r, 4));

    // Barrett reduction 64b -> 32b
    __m128i q = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(r, mask32), pmu, 0x10), mask32);
    __m128i p = _mm_clmulepi64_si128(q, pmu, 0x00);
    uint32_t crc = static_cast<uint32_t>(_mm_extract_epi32(_mm_xor_si128(r, p), 1));

    for (; i < len; ++i) {
        crc = tbl[0][(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}
#endif

inline uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    if (len == 0u) return crc;
#if defined(NEXUS_NX_X64)
    if (len >= 64u && get_cpu_features().has_pclmul) {
        return crc32_ieee_pclmul_update(crc, data, static_cast<uint64_t>(len));
    }
#endif
    return crc32_ieee_slicing8_update(crc, data, static_cast<uint64_t>(len));
}

inline uint32_t crc32_ieee_fast(const uint8_t* data, uint64_t len) noexcept {
    return crc32_ieee_update(0u, data, static_cast<size_t>(len));
}

inline uint32_t gf2_matrix_times(const uint32_t mat[32], uint32_t vec) noexcept {
    uint32_t sum = 0u;
    while (vec) {
        if (vec & 1u) sum ^= *mat;
        vec >>= 1;
        ++mat;
    }
    return sum;
}

inline void gf2_matrix_square(uint32_t square[32], const uint32_t mat[32]) noexcept {
    for (int n = 0; n < 32; ++n) square[n] = gf2_matrix_times(mat, mat[n]);
}

// Precomputed GF(2) byte-shift matrices (pow2[k] shifts CRC by 2^k zero bytes) for O(popcount(len2)) combine.
const uint32_t (*get_crc32_pow2_mats() noexcept)[32] {
    static uint32_t mats[64][32];
    static std::once_flag once;
    std::call_once(once, []() {
        uint32_t odd[32], even[32];
        odd[0] = 0xEDB88320u;
        uint32_t row = 1u;
        for (int n = 1; n < 32; ++n) {
            odd[n] = row;
            row <<= 1;
        }
        gf2_matrix_square(even, odd);   // 2 bits
        gf2_matrix_square(odd, even);   // 4 bits
        gf2_matrix_square(mats[0], odd); // 8 bits = 1 byte
        for (int k = 1; k < 64; ++k) {
            gf2_matrix_square(mats[k], mats[k - 1]);
        }
    });
    return mats;
}

// Standard zlib-exact GF(2) CRC32 combine for IEEE polynomial 0xEDB88320.
uint32_t crc32_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) noexcept {
    if (len2 == 0u) return crc1;
    const auto mats = get_crc32_pow2_mats();
    for (uint32_t k = 0u; len2 != 0ull; ++k, len2 >>= 1) {
        if (len2 & 1ull) crc1 = gf2_matrix_times(mats[k], crc1);
    }
    return crc1 ^ crc2;
}

uint32_t crc32_ieee_parallel(const uint8_t* data, uint64_t len) {
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (len < 65536ull || pool.num_threads() <= 1) {
        return crc32_ieee_fast(data, len);
    }
    const uint32_t nt_max = static_cast<uint32_t>(std::min<int32_t>(pool.num_threads(), 32));
    uint32_t part_crc[32] = {};
    uint64_t part_len[32] = {};
    int32_t used_nt = 1;
    pool.parallel_for_tid(std::max<uint32_t>(32u, nt_max), [&](int32_t tid, int32_t nt, uint32_t, uint32_t) {
        const int32_t eff_nt = std::min<int32_t>(nt, static_cast<int32_t>(nt_max));
        if (tid == 0) used_nt = eff_nt;
        if (tid >= eff_nt) return;
        const uint64_t b = (len * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff_nt);
        const uint64_t e = (len * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff_nt);
        part_len[tid] = e - b;
        part_crc[tid] = (e > b) ? crc32_ieee_fast(data + b, e - b) : 0u;
    });
    uint32_t crc = part_crc[0];
    for (int32_t t = 1; t < used_nt; ++t) {
        crc = crc32_combine(crc, part_crc[t], part_len[t]);
    }
    return crc;
}

#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
NEXUS_TARGET_PCLMUL_AVX2
inline void pclmul_fold4_128(
    __m128i& x0, __m128i& x1, __m128i& x2, __m128i& x3,
    __m128i d0, __m128i d1, __m128i d2, __m128i d3,
    __m128i k1k2
) noexcept {
    const __m128i y0 = _mm_clmulepi64_si128(x0, k1k2, 0x11);
    const __m128i y1 = _mm_clmulepi64_si128(x1, k1k2, 0x11);
    const __m128i y2 = _mm_clmulepi64_si128(x2, k1k2, 0x11);
    const __m128i y3 = _mm_clmulepi64_si128(x3, k1k2, 0x11);
    x0 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x0, k1k2, 0x00), y0), d0);
    x1 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x1, k1k2, 0x00), y1), d1);
    x2 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x2, k1k2, 0x00), y2), d2);
    x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x3, k1k2, 0x00), y3), d3);
}

NEXUS_TARGET_PCLMUL_AVX2
inline uint32_t pclmul_finalize4_128(__m128i x0, __m128i x1, __m128i x2, __m128i x3) noexcept {
    const __m128i k3k4   = _mm_set_epi64x(0x00000000ccaa009ell, 0x00000001751997d0ll);
    const __m128i k5     = _mm_set_epi64x(0x0000000000000000ll, 0x0000000163cd6124ll);
    const __m128i pmu    = _mm_set_epi64x(0x00000001f7011641ll, 0x00000001db710641ll);
    const __m128i mask32 = _mm_set_epi64x(0ll, 0x00000000FFFFFFFFll);
    __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x11), _mm_clmulepi64_si128(x0, k3k4, 0x00));
    x1 = _mm_xor_si128(x1, t);
    t = _mm_xor_si128(_mm_clmulepi64_si128(x1, k3k4, 0x11), _mm_clmulepi64_si128(x1, k3k4, 0x00));
    x2 = _mm_xor_si128(x2, t);
    t = _mm_xor_si128(_mm_clmulepi64_si128(x2, k3k4, 0x11), _mm_clmulepi64_si128(x2, k3k4, 0x00));
    x0 = _mm_xor_si128(x3, t);
    __m128i r = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x10), _mm_srli_si128(x0, 8));
    r = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(r, mask32), k5, 0x00), _mm_srli_si128(r, 4));
    __m128i q = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(r, mask32), pmu, 0x10), mask32);
    __m128i p = _mm_clmulepi64_si128(q, pmu, 0x00);
    return ~static_cast<uint32_t>(_mm_extract_epi32(_mm_xor_si128(r, p), 1));
}

NEXUS_TARGET_PCLMUL_AVX2
uint32_t memcpy_crc32_pclmul_nt_chunk(
    uint32_t crc_init, uint8_t* dst, const uint8_t* src, uint64_t len
) noexcept {
    const auto tbl = get_crc32_table();
    uint32_t crc = crc_init;
    uint64_t i = 0u;
    const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 31u;
    if (mis != 0u) {
        const uint64_t head = std::min<uint64_t>(len, 32u - mis);
        std::memcpy(dst, src, static_cast<size_t>(head));
        crc = crc32_ieee_slicing8_update(crc, src, head);
        dst += head;
        src += head;
        len -= head;
    }
    if (len < 64u) {
        if (len > 0u) {
            std::memcpy(dst, src, static_cast<size_t>(len));
            crc = crc32_ieee_slicing8_update(crc, src, len);
        }
        return crc;
    }

    const __m128i k1k2 = _mm_set_epi64x(0x00000001c6e41596ll, 0x0000000154442bd4ll);
    const __m128i k3k4 = _mm_set_epi64x(0x00000000ccaa009ell, 0x00000001751997d0ll);
    const __m128i k5   = _mm_set_epi64x(0x0000000000000000ll, 0x0000000163cd6124ll);
    const __m128i pmu  = _mm_set_epi64x(0x00000001f7011641ll, 0x00000001db710641ll);
    const __m128i mask32 = _mm_set_epi64x(0ll, 0x00000000FFFFFFFFll);

    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 0));
    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 0), v0);
    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32), v1);

    __m128i x0 = _mm256_castsi256_si128(v0);
    __m128i x1 = _mm256_extracti128_si256(v0, 1);
    __m128i x2 = _mm256_castsi256_si128(v1);
    __m128i x3 = _mm256_extracti128_si256(v1, 1);
    x0 = _mm_xor_si128(x0, _mm_set_epi32(0, 0, 0, static_cast<int>(~crc)));

    i = 64u;
    for (; i + 128u <= len; i += 128u) {
        _mm_prefetch(reinterpret_cast<const char*>(src + i + 512u), _MM_HINT_NTA);
        _mm_prefetch(reinterpret_cast<const char*>(src + i + 576u), _MM_HINT_NTA);
        v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
        pclmul_fold4_128(x0, x1, x2, x3,
                         _mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1),
                         _mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1), k1k2);
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 64));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 64), v2);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 96), v3);
        pclmul_fold4_128(x0, x1, x2, x3,
                         _mm256_castsi256_si128(v2), _mm256_extracti128_si256(v2, 1),
                         _mm256_castsi256_si128(v3), _mm256_extracti128_si256(v3, 1), k1k2);
    }
    for (; i + 64u <= len; i += 64u) {
        v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 0));
        v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 32));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 0), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + i + 32), v1);
        pclmul_fold4_128(x0, x1, x2, x3,
                         _mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1),
                         _mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1), k1k2);
    }

    __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x11), _mm_clmulepi64_si128(x0, k3k4, 0x00));
    x1 = _mm_xor_si128(x1, t);
    t = _mm_xor_si128(_mm_clmulepi64_si128(x1, k3k4, 0x11), _mm_clmulepi64_si128(x1, k3k4, 0x00));
    x2 = _mm_xor_si128(x2, t);
    t = _mm_xor_si128(_mm_clmulepi64_si128(x2, k3k4, 0x11), _mm_clmulepi64_si128(x2, k3k4, 0x00));
    x0 = _mm_xor_si128(x3, t);

    for (; i + 16u <= len; i += 16u) {
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm_stream_si128(reinterpret_cast<__m128i*>(dst + i), d);
        t = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x11), _mm_clmulepi64_si128(x0, k3k4, 0x00));
        x0 = _mm_xor_si128(t, d);
    }

    __m128i r = _mm_xor_si128(_mm_clmulepi64_si128(x0, k3k4, 0x10), _mm_srli_si128(x0, 8));
    r = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(r, mask32), k5, 0x00), _mm_srli_si128(r, 4));
    __m128i q = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(r, mask32), pmu, 0x10), mask32);
    __m128i p = _mm_clmulepi64_si128(q, pmu, 0x00);
    uint32_t out_crc = static_cast<uint32_t>(_mm_extract_epi32(_mm_xor_si128(r, p), 1));

    if (i < len) {
        std::memcpy(dst + i, src + i, static_cast<size_t>(len - i));
        for (; i < len; ++i) {
            out_crc = tbl[0][(out_crc ^ src[i]) & 0xFFu] ^ (out_crc >> 8);
        }
    }
    return ~out_crc;
}
#endif

uint32_t memcpy_crc32_ieee_parallel(uint8_t* dst, const uint8_t* src, uint64_t len) noexcept {
    if (len == 0u) return 0u;
    const bool non_overlap = (reinterpret_cast<uintptr_t>(dst) + len <= reinterpret_cast<uintptr_t>(src)) ||
                             (reinterpret_cast<uintptr_t>(src) + len <= reinterpret_cast<uintptr_t>(dst));
#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
    const bool use_nt_fused = non_overlap && get_cpu_features().has_pclmul && len >= 65536ull;
#else
    (void)non_overlap;
#endif
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (len < 262144ull || pool.num_threads() <= 1) {
#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
        if (use_nt_fused) {
            const uint32_t c = memcpy_crc32_pclmul_nt_chunk(0u, dst, src, len);
            _mm_sfence();
            return c;
        }
#endif
        std::memcpy(dst, src, static_cast<size_t>(len));
        return crc32_ieee_fast(dst, len);
    }
    const uint32_t nt_max = static_cast<uint32_t>(std::min<int32_t>(pool.num_threads(), 32));
    uint32_t part_crc[32] = {};
    uint64_t part_len[32] = {};
    int32_t used_nt = 1;
    // Align chunk boundaries to 64B cache lines; use single-pass AVX2+PCLMULQDQ NT stream when available.
    constexpr uint64_t kAlign = 64ull;
    const uint64_t n_lines = (len + kAlign - 1ull) / kAlign;
    pool.parallel_for_tid(std::max<uint32_t>(32u, nt_max), [&](int32_t tid, int32_t nt, uint32_t, uint32_t) {
        const int32_t eff_nt = std::min<int32_t>(nt, static_cast<int32_t>(nt_max));
        if (tid == 0) used_nt = eff_nt;
        if (tid >= eff_nt) return;
        const uint64_t l0 = (n_lines * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff_nt);
        const uint64_t l1 = (n_lines * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff_nt);
        const uint64_t b = std::min<uint64_t>(len, l0 * kAlign);
        const uint64_t e = std::min<uint64_t>(len, l1 * kAlign);
        const uint64_t sz = e - b;
        part_len[tid] = sz;
        if (sz == 0u) {
            part_crc[tid] = 0u;
            return;
        }
#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
        if (use_nt_fused) {
            part_crc[tid] = memcpy_crc32_pclmul_nt_chunk(0u, dst + b, src + b, sz);
            _mm_sfence();
            return;
        }
#endif
        constexpr uint64_t kStrip = 16384ull;
        uint32_t c = 0u;
        for (uint64_t off = 0u; off < sz; off += kStrip) {
            const uint64_t clen = std::min<uint64_t>(kStrip, sz - off);
            std::memcpy(dst + b + off, src + b + off, static_cast<size_t>(clen));
            c = crc32_ieee_update(c, dst + b + off, static_cast<size_t>(clen));
        }
        part_crc[tid] = c;
    });
    uint32_t crc = part_crc[0];
    for (int32_t t = 1; t < used_nt; ++t) {
        if (part_len[t] > 0u) crc = crc32_combine(crc, part_crc[t], part_len[t]);
    }
    return crc;
}

inline uint64_t hash_bytes_u64(const uint8_t* data, uint64_t len) noexcept {
    uint64_t h = 14695981039346656037ull ^ (len * 0x9E3779B97F4A7C15ull);
    uint64_t i = 0u;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0ull;
        std::memcpy(&w, data + i, 8u);
        h ^= w;
        h *= 1099511628211ull;
    }
    if (i < len) {
        uint64_t tail = 0ull;
        std::memcpy(&tail, data + i, static_cast<size_t>(len - i));
        h ^= tail;
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t bswap64_portable(uint64_t w) noexcept {
#if defined(_MSC_VER)
    return _byteswap_uint64(w);
#else
    return __builtin_bswap64(w);
#endif
}

inline uint64_t load_be64_safe(const uint8_t* pay, uint64_t pay_len, uint64_t byte_off) noexcept {
    if (byte_off + 8u <= pay_len) {
        uint64_t w = 0ull;
        std::memcpy(&w, pay + byte_off, 8u);
        return bswap64_portable(w);
    }
    uint64_t w = 0ull;
    const uint64_t avail = (byte_off < pay_len) ? (pay_len - byte_off) : 0ull;
    for (uint64_t k = 0u; k < avail; ++k) {
        w |= static_cast<uint64_t>(pay[byte_off + k]) << (56u - k * 8u);
    }
    return w;
}

// ============================================================================
// NaN-Preserving RNE FP32 -> BF16 uint16 Slice Worker (AVX2 / NEON / Scalar)
// Exact parity with disk_context/codecs.py f32_to_bf16_u16().
// ============================================================================
inline void f32_to_bf16_u16_slice(const float* src, uint64_t n, uint16_t* dst) noexcept {
    uint64_t i = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i v_abs  = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_inf  = _mm256_set1_epi32(0x7F800000);
    const __m256i v_7fff = _mm256_set1_epi32(0x7FFF);
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_qnan = _mm256_set1_epi32(0x0040);
    const __m256i v_s32  = _mm256_set1_epi32(-32768);
    const __m256i v_s16  = _mm256_set1_epi16(static_cast<short>(0x8000u));
    auto conv8 = [&](const float* p) noexcept -> __m256i {
        const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const __m256i abs_u = _mm256_and_si256(u, v_abs);
        const __m256i is_nan = _mm256_cmpgt_epi32(abs_u, v_inf);
        const __m256i hi16 = _mm256_srli_epi32(u, 16);
        const __m256i bias = _mm256_add_epi32(v_7fff, _mm256_and_si256(hi16, v_one));
        const __m256i rnd = _mm256_srli_epi32(_mm256_add_epi32(u, bias), 16);
        const __m256i nanv = _mm256_or_si256(hi16, v_qnan);
        return _mm256_add_epi32(_mm256_blendv_epi8(rnd, nanv, is_nan), v_s32);
    };
    for (; i + 16u <= n; i += 16u) {
        const __m256i a = conv8(src + i);
        const __m256i b = conv8(src + i + 8u);
        const __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), _MM_SHUFFLE(3, 1, 2, 0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_xor_si256(p, v_s16));
    }
#elif defined(NEXUS_NX_NEON)
    const uint32x4_t v_abs  = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t v_inf  = vdupq_n_u32(0x7F800000u);
    const uint32x4_t v_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one  = vdupq_n_u32(1u);
    const uint32x4_t v_qnan = vdupq_n_u32(0x0040u);
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src);
    auto conv4 = [&](const uint32_t* p) noexcept -> uint16x4_t {
        const uint32x4_t u = vld1q_u32(p);
        const uint32x4_t abs_u = vandq_u32(u, v_abs);
        const uint32x4_t is_nan = vcgtq_u32(abs_u, v_inf);
        const uint32x4_t hi16 = vshrq_n_u32(u, 16);
        const uint32x4_t bias = vaddq_u32(v_7fff, vandq_u32(hi16, v_one));
        const uint32x4_t rnd = vshrq_n_u32(vaddq_u32(u, bias), 16);
        const uint32x4_t nanv = vorrq_u32(hi16, v_qnan);
        return vmovn_u32(vbslq_u32(is_nan, nanv, rnd));
    };
    for (; i + 8u <= n; i += 8u) {
        const uint16x4_t lo = conv4(src_u32 + i);
        const uint16x4_t hi = conv4(src_u32 + i + 4u);
        vst1q_u16(dst + i, vcombine_u16(lo, hi));
    }
#endif
    for (; i < n; ++i) {
        uint32_t u = 0u;
        std::memcpy(&u, src + i, 4u);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            dst[i] = static_cast<uint16_t>((u >> 16) | 0x0040u);
        } else {
            const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = static_cast<uint16_t>((u + bias) >> 16);
        }
    }
}

// ============================================================================
// NXAR v7 Gather-Free 4-Stream Interleaved tANS-10b (L=1024, 4 KiB L1D LUT)
// ============================================================================
struct TansEncTableV7 {
    struct SymEnc {
        uint32_t d_nb;
        int32_t  d_fs;
    };
    uint16_t freq[256] = {};
    uint16_t state_table[kTansL] = {};
    uint32_t delta_nb_bits[256] = {};
    int32_t  delta_find_state[256] = {};
    SymEnc   sym_enc[256] = {};
    uint8_t  is_const = 0u;
    uint8_t  const_sym = 0u;
};

struct TansDecTableV7 {
    uint32_t lut[kTansL] = {}; // [7:0]=sym, [11:8]=nb, [15:12]=(10-nb), [31:16]=new_state_base
    uint64_t lut2[kTansL] = {}; // 2-symbol packed fast LUT when exp_nnz <= 16 (L1D-hot 8 KiB)
    uint8_t  has_lut2 = 0u;
    uint8_t  is_const = 0u;
    uint8_t  const_sym = 0u;
};

inline void tans_normalize_counts_10b(const uint64_t counts[256], uint16_t freq[256]) noexcept {
    uint64_t total = 0u;
    for (int s = 0; s < 256; ++s) total += counts[s];
    std::memset(freq, 0, 256u * sizeof(uint16_t));
    if (total == 0u) {
        freq[0] = static_cast<uint16_t>(kTansL);
        return;
    }
    int32_t sum = 0;
    int max_s = 0;
    uint64_t max_c = 0u;
    for (int s = 0; s < 256; ++s) {
        if (counts[s] == 0u) continue;
        uint32_t f = static_cast<uint32_t>((counts[s] * kTansL + total / 2u) / total);
        if (f == 0u) f = 1u;
        freq[s] = static_cast<uint16_t>(f);
        sum += static_cast<int32_t>(f);
        if (counts[s] > max_c) { max_c = counts[s]; max_s = s; }
    }
    while (sum > static_cast<int32_t>(kTansL)) {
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
    while (sum < static_cast<int32_t>(kTansL)) {
        freq[max_s] += 1u;
        sum += 1;
    }
}

inline void tans_build_enc_v7(TansEncTableV7& tbl) noexcept {
    uint32_t sym_start[256] = {};
    uint32_t sym_occ[256] = {};
    uint32_t total = 0u;
    uint32_t nnz = 0u;
    uint8_t last_sym = 0u;
    for (int s = 0; s < 256; ++s) {
        sym_start[s] = total;
        const uint32_t f = tbl.freq[s];
        if (f > 0u) {
            ++nnz;
            last_sym = static_cast<uint8_t>(s);
            const uint32_t max_bits_out = kTansBits - (static_cast<uint32_t>(std::bit_width(f)) - 1u);
            const uint32_t min_state_plus = f << max_bits_out;
            tbl.delta_nb_bits[s] = (max_bits_out << 16) - min_state_plus;
            tbl.delta_find_state[s] = static_cast<int32_t>(sym_start[s]) - static_cast<int32_t>(f);
            tbl.sym_enc[s] = {tbl.delta_nb_bits[s], tbl.delta_find_state[s]};
        } else {
            tbl.delta_nb_bits[s] = 0u;
            tbl.delta_find_state[s] = 0;
            tbl.sym_enc[s] = {0u, 0};
        }
        total += f;
    }
    tbl.is_const = (nnz == 1u) ? 1u : 0u;
    tbl.const_sym = last_sym;

    uint8_t table_sym[kTansL];
    uint32_t pos = 0u;
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = tbl.freq[s];
        for (uint32_t k = 0u; k < f; ++k) {
            table_sym[pos] = static_cast<uint8_t>(s);
            pos = (pos + kTansSpreadStep) & kTansMask;
        }
    }
    for (uint32_t u = 0u; u < kTansL; ++u) {
        const uint8_t s = table_sym[u];
        tbl.state_table[sym_start[s] + sym_occ[s]] = static_cast<uint16_t>(kTansL + u);
        ++sym_occ[s];
    }
}

inline bool tans_read_sparse_table_v7(
    const uint8_t* data, uint64_t len, uint64_t& off, TansDecTableV7& tbl
) noexcept {
    if (off > len || len - off < 2u) return false;
    const uint16_t nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    if (nnz == 0u || nnz > 256u || len - off < uint64_t(nnz) * 3u) return false;
    uint16_t freq[256] = {};
    uint32_t sum = 0u;
    uint8_t last_sym = 0u;
    for (uint16_t i = 0u; i < nnz; ++i) {
        const uint8_t s = data[off++];
        const uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
        off += 2u;
        if (f == 0u || f > kTansL || freq[s] != 0u) return false;
        freq[s] = f;
        last_sym = s;
        sum += f;
    }
    if (sum != kTansL) return false;
    tbl.is_const = (nnz == 1u) ? 1u : 0u;
    tbl.const_sym = last_sym;

    uint8_t table_sym[kTansL];
    uint32_t pos = 0u;
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = freq[s];
        for (uint32_t k = 0u; k < f; ++k) {
            table_sym[pos] = static_cast<uint8_t>(s);
            pos = (pos + kTansSpreadStep) & kTansMask;
        }
    }
    uint32_t sym_occ[256] = {};
    for (uint32_t u = 0u; u < kTansL; ++u) {
        const uint8_t s = table_sym[u];
        const uint32_t y = static_cast<uint32_t>(freq[s]) + sym_occ[s]++;
        const uint32_t nb = kTansBits - (static_cast<uint32_t>(std::bit_width(y)) - 1u);
        const uint32_t new_state_base = (y << nb) - kTansL;
        tbl.lut[u] = static_cast<uint32_t>(s) | (nb << 8) | ((kTansBits - nb) << 12) | (new_state_base << 16);
    }
    tbl.has_lut2 = 0u;
    if (nnz > 1u && nnz <= 16u) {
        bool any_2 = false;
        for (uint32_t u = 0u; u < kTansL; ++u) {
            const uint32_t e0 = tbl.lut[u];
            const uint32_t nb0 = (e0 >> 8) & 0xFu;
            if (nb0 == 0u) {
                const uint32_t u1 = e0 >> 16;
                const uint32_t e1 = tbl.lut[u1];
                const uint32_t nb1 = (e1 >> 8) & 0xFu;
                tbl.lut2[u] = static_cast<uint64_t>(e0 & 0xFFu) |
                              (static_cast<uint64_t>(e1 & 0xFFu) << 8) |
                              (static_cast<uint64_t>(nb1) << 16) |
                              (static_cast<uint64_t>(kTansBits - nb1) << 20) |
                              (1ull << 24) |
                              (static_cast<uint64_t>(e1 >> 16) << 32);
                any_2 = true;
            } else {
                tbl.lut2[u] = static_cast<uint64_t>(e0 & 0xFFu) |
                              (static_cast<uint64_t>(nb0) << 16) |
                              (static_cast<uint64_t>((e0 >> 12) & 0xFu) << 20) |
                              (static_cast<uint64_t>(e0 >> 16) << 32);
            }
        }
        tbl.has_lut2 = any_2 ? 1u : 0u;
    }
    return true;
}

inline uint64_t tans10_encode_raw_payload(
    const uint8_t* src,
    uint64_t n,
    const TansEncTableV7& tbl,
    uint8_t* scratch_u8,
    uint64_t scratch_cap_bytes,
    uint16_t out_st[4],
    uint8_t** out_ptr
) noexcept {
    if (!scratch_u8 || !out_ptr) return 0u;
    if (tbl.is_const != 0u) {
        for (int l = 0; l < 4; ++l) out_st[l] = 0u;
        *out_ptr = scratch_u8 + scratch_cap_bytes;
        return 0u;
    }
    uint8_t* const end_ptr = scratch_u8 + scratch_cap_bytes;
    uint8_t* ptr_rev = end_ptr;
    uint32_t st[4] = {kTansL, kTansL, kTansL, kTansL};
    uint64_t acc = 0ull;
    uint32_t cnt = 0u;

    auto enc_sym = [&](uint32_t l, uint8_t sym) noexcept {
        const uint32_t x = st[l];
        const uint32_t nb = (x + tbl.delta_nb_bits[sym]) >> 16;
        const uint32_t bits = x & ((1u << nb) - 1u);
        st[l] = tbl.state_table[tbl.delta_find_state[sym] + static_cast<int32_t>(x >> nb)];
        acc |= static_cast<uint64_t>(bits) << cnt;
        cnt += nb;
    };

    uint64_t i = n;
    while (i > 0u && (i & 3u) != 0u) {
        --i;
        enc_sym(static_cast<uint32_t>(i & 3u), src[i]);
        while (cnt >= 8u) {
            if (ptr_rev <= scratch_u8) { *out_ptr = nullptr; return 0u; }
            *(--ptr_rev) = static_cast<uint8_t>(acc & 0xFFu);
            acc >>= 8;
            cnt -= 8u;
        }
    }
    for (; i >= 4u; i -= 4u) {
        const uint8_t* const p = src + (i - 4u);
        enc_sym(3u, p[3]);
        enc_sym(2u, p[2]);
        enc_sym(1u, p[1]);
        enc_sym(0u, p[0]);
        while (cnt >= 8u) {
            if (ptr_rev <= scratch_u8) { *out_ptr = nullptr; return 0u; }
            *(--ptr_rev) = static_cast<uint8_t>(acc & 0xFFu);
            acc >>= 8;
            cnt -= 8u;
        }
    }
    // 1-bit sentinel immediately above the last encoded bits (first bits read by decoder)
    acc |= 1ull << cnt;
    cnt += 1u;
    while (cnt > 0u) {
        if (ptr_rev <= scratch_u8) { *out_ptr = nullptr; return 0u; }
        *(--ptr_rev) = static_cast<uint8_t>(acc & 0xFFu);
        acc >>= 8;
        cnt = (cnt >= 8u) ? (cnt - 8u) : 0u;
    }
    for (int l = 0; l < 4; ++l) out_st[l] = static_cast<uint16_t>(st[l] - kTansL);
    *out_ptr = ptr_rev;
    return static_cast<uint64_t>(end_ptr - ptr_rev);
}

inline bool tans10_fused_zexp_decode_raw_sm(
    const TansDecTableV7& tbl,
    const uint16_t init_st[4],
    const uint8_t* pay,
    uint64_t pay_len,
    const uint8_t* sm_raw,
    uint16_t* dst_bf16,
    uint64_t count
) noexcept {
    if (tbl.is_const != 0u) {
        if (pay_len != 0u || init_st[0] != 0u || init_st[1] != 0u || init_st[2] != 0u || init_st[3] != 0u) {
            return false;
        }
        const uint16_t e16_s = static_cast<uint16_t>(tbl.const_sym) << 7;
        uint64_t idx = 0u;
#if defined(NEXUS_NX_AVX2)
        const __m256i v_e  = _mm256_set1_epi16(static_cast<short>(e16_s));
        const __m256i v_80 = _mm256_set1_epi16(0x0080);
        const __m256i v_7f = _mm256_set1_epi16(0x007F);
        for (; idx + 16u <= count; idx += 16u) {
            const __m256i s16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx)));
            const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, v_80), 8);
            const __m256i mant = _mm256_and_si256(s16, v_7f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx),
                _mm256_or_si256(_mm256_or_si256(sign, v_e), mant));
        }
#elif defined(NEXUS_NX_NEON)
        const uint8x16_t v_e8 = vdupq_n_u8(tbl.const_sym);
        const uint8x16_t mask_80 = vdupq_n_u8(0x80);
        for (; idx + 16u <= count; idx += 16u) {
            const uint8x16_t sm = vld1q_u8(sm_raw + idx);
            uint8x16x2_t paired;
            paired.val[0] = vbslq_u8(mask_80, vshlq_n_u8(v_e8, 7), sm);
            paired.val[1] = vbslq_u8(mask_80, sm, vshrq_n_u8(v_e8, 1));
            vst2q_u8(reinterpret_cast<uint8_t*>(dst_bf16 + idx), paired);
        }
#endif
        for (; idx < count; ++idx) {
            const uint16_t sm = sm_raw[idx];
            dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | e16_s | (sm & 0x7Fu));
        }
        return true;
    }

    if (pay_len == 0u || pay[0] == 0u) return false;
    uint32_t s0 = init_st[0], s1 = init_st[1], s2 = init_st[2], s3 = init_st[3];
    if (s0 >= kTansL || s1 >= kTansL || s2 >= kTansL || s3 >= kTansL) return false;

    const uint32_t* const lut = tbl.lut;
    const uint64_t total_bits = pay_len << 3;
    uint64_t bit_pos = static_cast<uint64_t>(std::countl_zero(static_cast<uint32_t>(pay[0])) - 24) + 1ull;
    uint64_t idx = 0u;

    auto dec_group4 = [&](uint8_t out4[4]) noexcept {
        uint64_t raw = 0ull;
        std::memcpy(&raw, pay + (bit_pos >> 3), 8u);
        uint64_t acc = bswap64_portable(raw) << (bit_pos & 7u);
        uint32_t e0 = lut[s0]; uint32_t nb0 = (e0 >> 8) & 0xFu; out4[0] = static_cast<uint8_t>(e0);
        s0 = (e0 >> 16) + static_cast<uint32_t>((acc >> 54) >> ((e0 >> 12) & 0xFu)); acc <<= nb0; bit_pos += nb0;
        uint32_t e1 = lut[s1]; uint32_t nb1 = (e1 >> 8) & 0xFu; out4[1] = static_cast<uint8_t>(e1);
        s1 = (e1 >> 16) + static_cast<uint32_t>((acc >> 54) >> ((e1 >> 12) & 0xFu)); acc <<= nb1; bit_pos += nb1;
        uint32_t e2 = lut[s2]; uint32_t nb2 = (e2 >> 8) & 0xFu; out4[2] = static_cast<uint8_t>(e2);
        s2 = (e2 >> 16) + static_cast<uint32_t>((acc >> 54) >> ((e2 >> 12) & 0xFu)); acc <<= nb2; bit_pos += nb2;
        uint32_t e3 = lut[s3]; uint32_t nb3 = (e3 >> 8) & 0xFu; out4[3] = static_cast<uint8_t>(e3);
        s3 = (e3 >> 16) + static_cast<uint32_t>((acc >> 54) >> ((e3 >> 12) & 0xFu)); bit_pos += nb3;
    };

#if defined(NEXUS_NX_AVX2)
    const __m256i v_80 = _mm256_set1_epi16(0x0080);
    const __m256i v_7f = _mm256_set1_epi16(0x007F);
    while (idx + 16u <= count && (bit_pos >> 3) + 24u <= pay_len) {
        alignas(16) uint8_t eb[16];
        dec_group4(eb + 0);
        dec_group4(eb + 4);
        dec_group4(eb + 8);
        dec_group4(eb + 12);
        const __m256i e16 = _mm256_cvtepu8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(eb)));
        const __m256i s16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx)));
        const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, v_80), 8);
        const __m256i exp  = _mm256_slli_epi16(e16, 7);
        const __m256i mant = _mm256_and_si256(s16, v_7f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx),
            _mm256_or_si256(_mm256_or_si256(sign, exp), mant));
        idx += 16u;
    }
#elif defined(NEXUS_NX_NEON)
    const uint8x16_t mask_80 = vdupq_n_u8(0x80);
    while (idx + 16u <= count && (bit_pos >> 3) + 24u <= pay_len) {
        alignas(16) uint8_t eb[16];
        dec_group4(eb + 0);
        dec_group4(eb + 4);
        dec_group4(eb + 8);
        dec_group4(eb + 12);
        const uint8x16_t e = vld1q_u8(eb);
        const uint8x16_t sm = vld1q_u8(sm_raw + idx);
        uint8x16x2_t paired;
        paired.val[0] = vbslq_u8(mask_80, vshlq_n_u8(e, 7), sm);
        paired.val[1] = vbslq_u8(mask_80, sm, vshrq_n_u8(e, 1));
        vst2q_u8(reinterpret_cast<uint8_t*>(dst_bf16 + idx), paired);
        idx += 16u;
    }
#endif
    while (idx + 4u <= count && (bit_pos >> 3) + 8u <= pay_len) {
        uint8_t eb[4];
        dec_group4(eb);
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint16_t e = eb[k];
            const uint16_t sm = sm_raw[idx + k];
            dst_bf16[idx + k] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
        }
        idx += 4u;
    }
    uint32_t* const lanes[4] = {&s0, &s1, &s2, &s3};
    for (; idx < count; ++idx) {
        uint32_t& st = *lanes[idx & 3u];
        const uint32_t entry = lut[st];
        const uint32_t nb = (entry >> 8) & 0xFu;
        if (bit_pos + nb > total_bits) return false;
        const uint64_t acc = load_be64_safe(pay, pay_len, bit_pos >> 3) << (bit_pos & 7u);
        const uint32_t bits = static_cast<uint32_t>((acc >> 54) >> ((entry >> 12) & 0xFu));
        bit_pos += nb;
        st = (entry >> 16) + bits;
        const uint16_t e = static_cast<uint16_t>(entry & 0xFFu);
        const uint16_t sm = sm_raw[idx];
        dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    return (bit_pos == total_bits) && (s0 == 0u) && (s1 == 0u) && (s2 == 0u) && (s3 == 0u);
}

// ============================================================================
// NXAR v8: 8-Lane Independent Backward-LE Byte-Aligned tANS-10b (Zero bswap64!)
// ============================================================================
inline uint64_t load_le64_unaligned(const uint8_t* p) noexcept {
    uint64_t v = 0ull;
    std::memcpy(&v, p, 8u);
    return v;
}

inline void write_u32_le_raw(uint8_t* p, uint32_t x) noexcept {
    p[0] = static_cast<uint8_t>(x & 0xFFu);
    p[1] = static_cast<uint8_t>((x >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((x >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((x >> 24) & 0xFFu);
}

constexpr uint32_t kMask10[11] = {
    0u, 1u, 3u, 7u, 15u, 31u, 63u, 127u, 255u, 511u, 1023u
};

inline bool tans10_v8_encode_8lanes_nobmi2(
    const uint8_t* src,
    uint64_t n,
    const TansEncTableV7& tbl,
    uint8_t* scratch_u8,
    uint64_t lane_cap,
    uint16_t out_st[8],
    uint32_t out_len[8],
    uint8_t* out_ptr[8]
) noexcept {
    if (!scratch_u8 || lane_cap == 0u) return false;
    if (tbl.is_const != 0u) {
        for (int l = 0; l < 8; ++l) {
            out_st[l] = 0u;
            out_len[l] = 0u;
            out_ptr[l] = scratch_u8;
        }
        return true;
    }

    const TansEncTableV7::SymEnc* const sym_enc = tbl.sym_enc;
    const uint16_t* const state_tbl = tbl.state_table;

    uint8_t* out_start[8];
    uint8_t* out_p[8];
    uint32_t st[8];
    uint64_t acc[8] = {};
    uint32_t cnt[8] = {};
    for (uint32_t l = 0u; l < 8u; ++l) {
        out_start[l] = scratch_u8 + static_cast<uint64_t>(l) * lane_cap;
        out_p[l] = out_start[l];
        out_ptr[l] = out_start[l];
        st[l] = kTansL;
    }

    auto enc_tail = [&](uint32_t l, uint8_t sym) noexcept -> bool {
        const auto se = sym_enc[sym];
        const uint32_t x = st[l];
        const uint32_t nb = (x + se.d_nb) >> 16;
        const uint32_t bits = x & kMask10[nb];
        st[l] = state_tbl[se.d_fs + static_cast<int32_t>(x >> nb)];
        acc[l] |= static_cast<uint64_t>(bits) << cnt[l];
        cnt[l] += nb;
        while (cnt[l] >= 8u) {
            if (static_cast<uint64_t>(out_p[l] - out_start[l]) >= lane_cap) return false;
            *(out_p[l]++) = static_cast<uint8_t>(acc[l] & 0xFFu);
            acc[l] >>= 8;
            cnt[l] -= 8u;
        }
        return true;
    };

    uint64_t t_end = n;
    while (t_end > 0u && (t_end & 7u) != 0u) {
        --t_end;
        if (!enc_tail(static_cast<uint32_t>(t_end & 7u), src[t_end])) return false;
    }
    while (t_end >= 8u && (t_end & 31u) != 0u) {
        t_end -= 8u;
        const uint8_t* const p = src + t_end;
        for (int l = 7; l >= 0; --l) {
            if (!enc_tail(static_cast<uint32_t>(l), p[l])) return false;
        }
    }

    constexpr uint64_t kTileElems = 4096ull;
    while (t_end > 0u) {
        const uint64_t t_beg = (t_end > kTileElems) ? (t_end - kTileElems) : 0ull;
        const uint64_t n_groups = (t_end - t_beg) >> 5;
        for (int half = 1; half >= 0; --half) {
            const uint32_t l0 = static_cast<uint32_t>(half * 4);
            const uint32_t l1 = l0 + 1u;
            const uint32_t l2 = l0 + 2u;
            const uint32_t l3 = l0 + 3u;
            uint32_t s0 = st[l0], s1 = st[l1], s2 = st[l2], s3 = st[l3];
            uint64_t a0 = acc[l0], a1 = acc[l1], a2 = acc[l2], a3 = acc[l3];
            uint32_t c0 = cnt[l0], c1 = cnt[l1], c2 = cnt[l2], c3 = cnt[l3];
            uint8_t* p0 = out_p[l0], *p1 = out_p[l1], *p2 = out_p[l2], *p3 = out_p[l3];
            uint8_t* const end0 = out_start[l0] + lane_cap;
            uint8_t* const end1 = out_start[l1] + lane_cap;
            uint8_t* const end2 = out_start[l2] + lane_cap;
            uint8_t* const end3 = out_start[l3] + lane_cap;
            uint8_t* const lim0 = (lane_cap >= 8u) ? (end0 - 8u) : out_start[l0];
            uint8_t* const lim1 = (lane_cap >= 8u) ? (end1 - 8u) : out_start[l1];
            uint8_t* const lim2 = (lane_cap >= 8u) ? (end2 - 8u) : out_start[l2];
            uint8_t* const lim3 = (lane_cap >= 8u) ? (end3 - 8u) : out_start[l3];
            const uint8_t* sp = src + t_end;
            uint64_t g_rem = n_groups;
            if (lane_cap >= 8u) {
                while (g_rem > 0u && p0 <= lim0 && p1 <= lim1 && p2 <= lim2 && p3 <= lim3) {
                    const uint64_t cap0 = (static_cast<uint64_t>(lim0 - p0) >> 3) + 1u;
                    const uint64_t cap1 = (static_cast<uint64_t>(lim1 - p1) >> 3) + 1u;
                    const uint64_t cap2 = (static_cast<uint64_t>(lim2 - p2) >> 3) + 1u;
                    const uint64_t cap3 = (static_cast<uint64_t>(lim3 - p3) >> 3) + 1u;
                    const uint64_t safe_it = std::min<uint64_t>(
                        g_rem, std::min<uint64_t>(std::min(cap0, cap1), std::min(cap2, cap3)));
                    for (uint64_t it = 0u; it < safe_it; ++it) {
                        sp -= 32u;
#define NEXUS_V8_ENC_STEP_NB(SV, AV, CV, SYM) do { \
    const TansEncTableV7::SymEnc _se = sym_enc[(SYM)]; \
    const uint32_t _nb = ((SV) + _se.d_nb) >> 16; \
    const uint32_t _bt = (SV) & kMask10[_nb]; \
    (SV) = state_tbl[_se.d_fs + static_cast<int32_t>((SV) >> _nb)]; \
    (AV) |= static_cast<uint64_t>(_bt) << (CV); \
    (CV) += _nb; \
} while (0)
                        NEXUS_V8_ENC_STEP_NB(s0, a0, c0, sp[24u + l0]);
                        NEXUS_V8_ENC_STEP_NB(s1, a1, c1, sp[24u + l1]);
                        NEXUS_V8_ENC_STEP_NB(s2, a2, c2, sp[24u + l2]);
                        NEXUS_V8_ENC_STEP_NB(s3, a3, c3, sp[24u + l3]);
                        NEXUS_V8_ENC_STEP_NB(s0, a0, c0, sp[16u + l0]);
                        NEXUS_V8_ENC_STEP_NB(s1, a1, c1, sp[16u + l1]);
                        NEXUS_V8_ENC_STEP_NB(s2, a2, c2, sp[16u + l2]);
                        NEXUS_V8_ENC_STEP_NB(s3, a3, c3, sp[16u + l3]);
                        NEXUS_V8_ENC_STEP_NB(s0, a0, c0, sp[ 8u + l0]);
                        NEXUS_V8_ENC_STEP_NB(s1, a1, c1, sp[ 8u + l1]);
                        NEXUS_V8_ENC_STEP_NB(s2, a2, c2, sp[ 8u + l2]);
                        NEXUS_V8_ENC_STEP_NB(s3, a3, c3, sp[ 8u + l3]);
                        NEXUS_V8_ENC_STEP_NB(s0, a0, c0, sp[ 0u + l0]);
                        NEXUS_V8_ENC_STEP_NB(s1, a1, c1, sp[ 0u + l1]);
                        NEXUS_V8_ENC_STEP_NB(s2, a2, c2, sp[ 0u + l2]);
                        NEXUS_V8_ENC_STEP_NB(s3, a3, c3, sp[ 0u + l3]);
#undef NEXUS_V8_ENC_STEP_NB
                        std::memcpy(p0, &a0, 8u); const uint32_t b0 = c0 >> 3; p0 += b0; a0 >>= (b0 << 3); c0 &= 7u;
                        std::memcpy(p1, &a1, 8u); const uint32_t b1 = c1 >> 3; p1 += b1; a1 >>= (b1 << 3); c1 &= 7u;
                        std::memcpy(p2, &a2, 8u); const uint32_t b2 = c2 >> 3; p2 += b2; a2 >>= (b2 << 3); c2 &= 7u;
                        std::memcpy(p3, &a3, 8u); const uint32_t b3 = c3 >> 3; p3 += b3; a3 >>= (b3 << 3); c3 &= 7u;
                    }
                    g_rem -= safe_it;
                }
            }
            for (; g_rem > 0u; --g_rem) {
                sp -= 32u;
                uint32_t* sv[4] = {&s0, &s1, &s2, &s3};
                uint64_t* av[4] = {&a0, &a1, &a2, &a3};
                uint32_t* cv[4] = {&c0, &c1, &c2, &c3};
                uint8_t** pv[4] = {&p0, &p1, &p2, &p3};
                uint8_t* const ev[4] = {end0, end1, end2, end3};
                const uint32_t lv[4] = {l0, l1, l2, l3};
                for (int k = 3; k >= 0; --k) {
                    for (int qi = 0; qi < 4; ++qi) {
                        const TansEncTableV7::SymEnc se = sym_enc[sp[static_cast<uint32_t>(k) * 8u + lv[qi]]];
                        const uint32_t nb = (*sv[qi] + se.d_nb) >> 16;
                        const uint32_t bt = *sv[qi] & kMask10[nb];
                        *sv[qi] = state_tbl[se.d_fs + static_cast<int32_t>(*sv[qi] >> nb)];
                        *av[qi] |= static_cast<uint64_t>(bt) << *cv[qi];
                        *cv[qi] += nb;
                        while (*cv[qi] >= 8u) {
                            if (*pv[qi] >= ev[qi]) return false;
                            *((*pv[qi])++) = static_cast<uint8_t>(*av[qi] & 0xFFu);
                            *av[qi] >>= 8;
                            *cv[qi] -= 8u;
                        }
                    }
                }
            }
            st[l0] = s0; st[l1] = s1; st[l2] = s2; st[l3] = s3;
            acc[l0] = a0; acc[l1] = a1; acc[l2] = a2; acc[l3] = a3;
            cnt[l0] = c0; cnt[l1] = c1; cnt[l2] = c2; cnt[l3] = c3;
            out_p[l0] = p0; out_p[l1] = p1; out_p[l2] = p2; out_p[l3] = p3;
        }
        t_end = t_beg;
    }

    for (uint32_t l = 0u; l < 8u; ++l) {
        acc[l] |= 1ull << cnt[l];
        cnt[l] += 1u;
        while (cnt[l] > 0u) {
            if (static_cast<uint64_t>(out_p[l] - out_start[l]) >= lane_cap) return false;
            *(out_p[l]++) = static_cast<uint8_t>(acc[l] & 0xFFu);
            acc[l] >>= 8;
            cnt[l] = (cnt[l] >= 8u) ? (cnt[l] - 8u) : 0u;
        }
        out_st[l] = static_cast<uint16_t>(st[l] - kTansL);
        out_len[l] = static_cast<uint32_t>(out_p[l] - out_start[l]);
    }
    return true;
}

static inline uint32_t nx_bzhi_u32(uint32_t x, uint32_t nb) noexcept {
#if defined(NEXUS_NX_X64) && (defined(__BMI2__) || (defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__)))
    return _bzhi_u32(x, nb);
#else
    return (nb >= 32u) ? x : (x & ((1u << nb) - 1u));
#endif
}

#if defined(NEXUS_NX_X64) && (defined(_MSC_VER) || defined(__clang__) || defined(__GNUC__))
NEXUS_TARGET_BMI2
inline bool tans10_v8_encode_8lanes_bmi2(
    const uint8_t* src,
    uint64_t n,
    const TansEncTableV7& tbl,
    uint8_t* scratch_u8,
    uint64_t lane_cap,
    uint16_t out_st[8],
    uint32_t out_len[8],
    uint8_t* out_ptr[8]
) noexcept {
    if (!scratch_u8 || lane_cap == 0u) return false;
    if (tbl.is_const != 0u) {
        for (int l = 0; l < 8; ++l) {
            out_st[l] = 0u;
            out_len[l] = 0u;
            out_ptr[l] = scratch_u8;
        }
        return true;
    }

    const TansEncTableV7::SymEnc* const sym_enc = tbl.sym_enc;
    const uint16_t* const state_tbl = tbl.state_table;

    uint8_t* out_start[8];
    uint8_t* out_p[8];
    uint32_t st[8];
    uint64_t acc[8] = {};
    uint32_t cnt[8] = {};
    for (uint32_t l = 0u; l < 8u; ++l) {
        out_start[l] = scratch_u8 + static_cast<uint64_t>(l) * lane_cap;
        out_p[l] = out_start[l];
        out_ptr[l] = out_start[l];
        st[l] = kTansL;
    }

    auto enc_tail = [&](uint32_t l, uint8_t sym) noexcept -> bool {
        const auto se = sym_enc[sym];
        const uint32_t x = st[l];
        const uint32_t nb = (x + se.d_nb) >> 16;
        const uint32_t bits = nx_bzhi_u32(x, nb);
        st[l] = state_tbl[se.d_fs + static_cast<int32_t>(x >> nb)];
        acc[l] |= static_cast<uint64_t>(bits) << cnt[l];
        cnt[l] += nb;
        while (cnt[l] >= 8u) {
            if (static_cast<uint64_t>(out_p[l] - out_start[l]) >= lane_cap) return false;
            *(out_p[l]++) = static_cast<uint8_t>(acc[l] & 0xFFu);
            acc[l] >>= 8;
            cnt[l] -= 8u;
        }
        return true;
    };

    uint64_t t_end = n;
    while (t_end > 0u && (t_end & 7u) != 0u) {
        --t_end;
        if (!enc_tail(static_cast<uint32_t>(t_end & 7u), src[t_end])) return false;
    }
    while (t_end >= 8u && (t_end & 31u) != 0u) {
        t_end -= 8u;
        const uint8_t* const p = src + t_end;
        for (int l = 7; l >= 0; --l) {
            if (!enc_tail(static_cast<uint32_t>(l), p[l])) return false;
        }
    }

    constexpr uint64_t kTileElems = 4096ull;
    while (t_end > 0u) {
        const uint64_t t_beg = (t_end > kTileElems) ? (t_end - kTileElems) : 0ull;
        const uint64_t n_groups = (t_end - t_beg) >> 5;
        for (int half = 1; half >= 0; --half) {
            const uint32_t l0 = static_cast<uint32_t>(half * 4);
            const uint32_t l1 = l0 + 1u;
            const uint32_t l2 = l0 + 2u;
            const uint32_t l3 = l0 + 3u;
            uint32_t s0 = st[l0], s1 = st[l1], s2 = st[l2], s3 = st[l3];
            uint64_t a0 = acc[l0], a1 = acc[l1], a2 = acc[l2], a3 = acc[l3];
            uint32_t c0 = cnt[l0], c1 = cnt[l1], c2 = cnt[l2], c3 = cnt[l3];
            uint8_t* p0 = out_p[l0], *p1 = out_p[l1], *p2 = out_p[l2], *p3 = out_p[l3];
            uint8_t* const end0 = out_start[l0] + lane_cap;
            uint8_t* const end1 = out_start[l1] + lane_cap;
            uint8_t* const end2 = out_start[l2] + lane_cap;
            uint8_t* const end3 = out_start[l3] + lane_cap;
            uint8_t* const lim0 = (lane_cap >= 8u) ? (end0 - 8u) : out_start[l0];
            uint8_t* const lim1 = (lane_cap >= 8u) ? (end1 - 8u) : out_start[l1];
            uint8_t* const lim2 = (lane_cap >= 8u) ? (end2 - 8u) : out_start[l2];
            uint8_t* const lim3 = (lane_cap >= 8u) ? (end3 - 8u) : out_start[l3];
            const uint8_t* sp = src + t_end;
            uint64_t g_rem = n_groups;
            if (lane_cap >= 8u) {
                while (g_rem > 0u && p0 <= lim0 && p1 <= lim1 && p2 <= lim2 && p3 <= lim3) {
                    const uint64_t cap0 = (static_cast<uint64_t>(lim0 - p0) >> 3) + 1u;
                    const uint64_t cap1 = (static_cast<uint64_t>(lim1 - p1) >> 3) + 1u;
                    const uint64_t cap2 = (static_cast<uint64_t>(lim2 - p2) >> 3) + 1u;
                    const uint64_t cap3 = (static_cast<uint64_t>(lim3 - p3) >> 3) + 1u;
                    const uint64_t safe_it = std::min<uint64_t>(
                        g_rem, std::min<uint64_t>(std::min(cap0, cap1), std::min(cap2, cap3)));
                    for (uint64_t it = 0u; it < safe_it; ++it) {
                        sp -= 32u;
#define NEXUS_V8_ENC_STEP_B2(SV, AV, CV, SYM) do { \
    const TansEncTableV7::SymEnc _se = sym_enc[(SYM)]; \
    const uint32_t _nb = ((SV) + _se.d_nb) >> 16; \
    const uint32_t _bt = nx_bzhi_u32((SV), _nb); \
    (SV) = state_tbl[_se.d_fs + static_cast<int32_t>((SV) >> _nb)]; \
    (AV) |= static_cast<uint64_t>(_bt) << (CV); \
    (CV) += _nb; \
} while (0)
                        NEXUS_V8_ENC_STEP_B2(s0, a0, c0, sp[24u + l0]);
                        NEXUS_V8_ENC_STEP_B2(s1, a1, c1, sp[24u + l1]);
                        NEXUS_V8_ENC_STEP_B2(s2, a2, c2, sp[24u + l2]);
                        NEXUS_V8_ENC_STEP_B2(s3, a3, c3, sp[24u + l3]);
                        NEXUS_V8_ENC_STEP_B2(s0, a0, c0, sp[16u + l0]);
                        NEXUS_V8_ENC_STEP_B2(s1, a1, c1, sp[16u + l1]);
                        NEXUS_V8_ENC_STEP_B2(s2, a2, c2, sp[16u + l2]);
                        NEXUS_V8_ENC_STEP_B2(s3, a3, c3, sp[16u + l3]);
                        NEXUS_V8_ENC_STEP_B2(s0, a0, c0, sp[ 8u + l0]);
                        NEXUS_V8_ENC_STEP_B2(s1, a1, c1, sp[ 8u + l1]);
                        NEXUS_V8_ENC_STEP_B2(s2, a2, c2, sp[ 8u + l2]);
                        NEXUS_V8_ENC_STEP_B2(s3, a3, c3, sp[ 8u + l3]);
                        NEXUS_V8_ENC_STEP_B2(s0, a0, c0, sp[ 0u + l0]);
                        NEXUS_V8_ENC_STEP_B2(s1, a1, c1, sp[ 0u + l1]);
                        NEXUS_V8_ENC_STEP_B2(s2, a2, c2, sp[ 0u + l2]);
                        NEXUS_V8_ENC_STEP_B2(s3, a3, c3, sp[ 0u + l3]);
#undef NEXUS_V8_ENC_STEP_B2
                        std::memcpy(p0, &a0, 8u); const uint32_t b0 = c0 >> 3; p0 += b0; a0 >>= (b0 << 3); c0 &= 7u;
                        std::memcpy(p1, &a1, 8u); const uint32_t b1 = c1 >> 3; p1 += b1; a1 >>= (b1 << 3); c1 &= 7u;
                        std::memcpy(p2, &a2, 8u); const uint32_t b2 = c2 >> 3; p2 += b2; a2 >>= (b2 << 3); c2 &= 7u;
                        std::memcpy(p3, &a3, 8u); const uint32_t b3 = c3 >> 3; p3 += b3; a3 >>= (b3 << 3); c3 &= 7u;
                    }
                    g_rem -= safe_it;
                }
            }
            for (; g_rem > 0u; --g_rem) {
                sp -= 32u;
                uint32_t* sv[4] = {&s0, &s1, &s2, &s3};
                uint64_t* av[4] = {&a0, &a1, &a2, &a3};
                uint32_t* cv[4] = {&c0, &c1, &c2, &c3};
                uint8_t** pv[4] = {&p0, &p1, &p2, &p3};
                uint8_t* const ev[4] = {end0, end1, end2, end3};
                const uint32_t lv[4] = {l0, l1, l2, l3};
                for (int k = 3; k >= 0; --k) {
                    for (int qi = 0; qi < 4; ++qi) {
                        const TansEncTableV7::SymEnc se = sym_enc[sp[static_cast<uint32_t>(k) * 8u + lv[qi]]];
                        const uint32_t nb = (*sv[qi] + se.d_nb) >> 16;
                        const uint32_t bt = nx_bzhi_u32(*sv[qi], nb);
                        *sv[qi] = state_tbl[se.d_fs + static_cast<int32_t>(*sv[qi] >> nb)];
                        *av[qi] |= static_cast<uint64_t>(bt) << *cv[qi];
                        *cv[qi] += nb;
                        while (*cv[qi] >= 8u) {
                            if (*pv[qi] >= ev[qi]) return false;
                            *((*pv[qi])++) = static_cast<uint8_t>(*av[qi] & 0xFFu);
                            *av[qi] >>= 8;
                            *cv[qi] -= 8u;
                        }
                    }
                }
            }
            st[l0] = s0; st[l1] = s1; st[l2] = s2; st[l3] = s3;
            acc[l0] = a0; acc[l1] = a1; acc[l2] = a2; acc[l3] = a3;
            cnt[l0] = c0; cnt[l1] = c1; cnt[l2] = c2; cnt[l3] = c3;
            out_p[l0] = p0; out_p[l1] = p1; out_p[l2] = p2; out_p[l3] = p3;
        }
        t_end = t_beg;
    }

    for (uint32_t l = 0u; l < 8u; ++l) {
        acc[l] |= 1ull << cnt[l];
        cnt[l] += 1u;
        while (cnt[l] > 0u) {
            if (static_cast<uint64_t>(out_p[l] - out_start[l]) >= lane_cap) return false;
            *(out_p[l]++) = static_cast<uint8_t>(acc[l] & 0xFFu);
            acc[l] >>= 8;
            cnt[l] = (cnt[l] >= 8u) ? (cnt[l] - 8u) : 0u;
        }
        out_st[l] = static_cast<uint16_t>(st[l] - kTansL);
        out_len[l] = static_cast<uint32_t>(out_p[l] - out_start[l]);
    }
    return true;
}
#endif

inline bool tans10_v8_encode_8lanes(
    const uint8_t* src,
    uint64_t n,
    const TansEncTableV7& tbl,
    uint8_t* scratch_u8,
    uint64_t lane_cap,
    uint16_t out_st[8],
    uint32_t out_len[8],
    uint8_t* out_ptr[8]
) noexcept {
#if defined(NEXUS_NX_X64) && (defined(_MSC_VER) || defined(__clang__) || defined(__GNUC__))
    if (get_cpu_features().has_bmi2) {
        return tans10_v8_encode_8lanes_bmi2(src, n, tbl, scratch_u8, lane_cap, out_st, out_len, out_ptr);
    }
#endif
    return tans10_v8_encode_8lanes_nobmi2(src, n, tbl, scratch_u8, lane_cap, out_st, out_len, out_ptr);
}

#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
#if defined(_MSC_VER) && !defined(__clang__)
  #define NEXUS_V8_SHRX64(v, s) _shrx_u64((v), (s))
#else
  #define NEXUS_V8_SHRX64(v, s) (static_cast<uint64_t>(v) >> (static_cast<uint32_t>(s) & 63u))
#endif
template <bool UseBmi2, bool DoCrcSm>
NEXUS_TARGET_BMI2_PCLMUL_AVX2
void tans10_v8_decode_all_ge9_avx2(
    const uint32_t* lut,
    const uint8_t* start[8],
    const uint8_t* lane_p[8],
    uint32_t lane_c[8],
    uint32_t st[8],
    const uint8_t* sm_raw,
    uint16_t* dst_bf16,
    uint64_t count,
    uint64_t& idx,
    uint32_t& out_sm_crc,
    bool& out_sm_crc_valid
) noexcept {
    const __m256i v_80 = _mm256_set1_epi16(0x0080);
    const __m256i v_7f = _mm256_set1_epi16(0x007F);
    const __m128i k1k2 = _mm_set_epi64x(0x00000001c6e41596ll, 0x0000000154442bd4ll);
    __m128i x0 = _mm_setzero_si128(), x1 = _mm_setzero_si128();
    __m128i x2 = _mm_setzero_si128(), x3 = _mm_setzero_si128();
    uint64_t crc_pos = 0ull;
    // 1-block 64-elem-per-iter L1D cache-line scratch (32B + 32B = 1 cache line, zero STLF stalls!)
    alignas(32) uint32_t eb_lo[8];
    alignas(32) uint32_t eb_hi[8];

    auto merge16 = [&](__m128i ev, __m128i sv, uint64_t o) noexcept {
        const __m256i e16 = _mm256_cvtepu8_epi16(ev);
        const __m256i s16 = _mm256_cvtepu8_epi16(sv);
        const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, v_80), 8);
        const __m256i exp  = _mm256_slli_epi16(e16, 7);
        const __m256i mant = _mm256_and_si256(s16, v_7f);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + o),
            _mm256_or_si256(_mm256_or_si256(sign, exp), mant));
    };

#define NEXUS_V8_DEC_QUAD(DST_W, STEP) do { \
    const uint32_t _e0 = lut[s0]; const uint32_t _nb0 = (_e0 >> 8) & 0xFu; \
    const uint32_t _e1 = lut[s1]; const uint32_t _nb1 = (_e1 >> 8) & 0xFu; \
    const uint32_t _e2 = lut[s2]; const uint32_t _nb2 = (_e2 >> 8) & 0xFu; \
    const uint32_t _e3 = lut[s3]; const uint32_t _nb3 = (_e3 >> 8) & 0xFu; \
    (DST_W)[(STEP)] = (_e0 & 0xFFu) | ((_e1 & 0xFFu) << 8) | ((_e2 & 0xFFu) << 16) | ((_e3 & 0xFFu) << 24); \
    uint32_t _b0, _b1, _b2, _b3; \
    if constexpr (UseBmi2) { \
        _b0 = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc0 >> 54, (_e0 >> 12) & 0xFu)); \
        _b1 = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc1 >> 54, (_e1 >> 12) & 0xFu)); \
        _b2 = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc2 >> 54, (_e2 >> 12) & 0xFu)); \
        _b3 = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc3 >> 54, (_e3 >> 12) & 0xFu)); \
    } else { \
        _b0 = static_cast<uint32_t>((bc0 >> 54) >> ((_e0 >> 12) & 0xFu)); \
        _b1 = static_cast<uint32_t>((bc1 >> 54) >> ((_e1 >> 12) & 0xFu)); \
        _b2 = static_cast<uint32_t>((bc2 >> 54) >> ((_e2 >> 12) & 0xFu)); \
        _b3 = static_cast<uint32_t>((bc3 >> 54) >> ((_e3 >> 12) & 0xFu)); \
    } \
    s0 = (_e0 >> 16) + _b0; bc0 <<= _nb0; c0 += _nb0; \
    s1 = (_e1 >> 16) + _b1; bc1 <<= _nb1; c1 += _nb1; \
    s2 = (_e2 >> 16) + _b2; bc2 <<= _nb2; c2 += _nb2; \
    s3 = (_e3 >> 16) + _b3; bc3 <<= _nb3; c3 += _nb3; \
} while (0)

    // Fast path: 64 elems/iter (8 lanes x 8 symbols) fused with L1D merge + 4x128 PCLMUL CRC32
    for (;;) {
        const uint64_t rem_it64 = (count - idx) >> 6;
        if (rem_it64 == 0u) break;
        size_t min_b = static_cast<size_t>(lane_p[0] - start[0]);
        for (int l = 1; l < 8; ++l) {
            min_b = std::min(min_b, static_cast<size_t>(lane_p[l] - start[l]));
        }
        const uint64_t safe_it64 = std::min<uint64_t>(rem_it64, static_cast<uint64_t>(min_b / 10u));
        if (safe_it64 == 0u) break;

        for (uint64_t it = 0u; it < safe_it64; ++it) {
            if (idx + 256ull < count) {
                _mm_prefetch(reinterpret_cast<const char*>(sm_raw + idx + 256ull), _MM_HINT_T0);
            }
            for (uint32_t half = 0u; half < 2u; ++half) {
                const uint32_t l = half * 4u;
                uint32_t c0 = lane_c[l + 0u], c1 = lane_c[l + 1u], c2 = lane_c[l + 2u], c3 = lane_c[l + 3u];
                uint32_t s0 = st[l + 0u], s1 = st[l + 1u], s2 = st[l + 2u], s3 = st[l + 3u];
                const uint8_t* p0 = lane_p[l + 0u], *p1 = lane_p[l + 1u], *p2 = lane_p[l + 2u], *p3 = lane_p[l + 3u];
                uint32_t* const dst_w = (half == 0u) ? eb_lo : eb_hi;
                uint64_t bc0 = load_le64_unaligned(p0) << c0;
                uint64_t bc1 = load_le64_unaligned(p1) << c1;
                uint64_t bc2 = load_le64_unaligned(p2) << c2;
                uint64_t bc3 = load_le64_unaligned(p3) << c3;
                NEXUS_V8_DEC_QUAD(dst_w, 0);
                NEXUS_V8_DEC_QUAD(dst_w, 1);
                NEXUS_V8_DEC_QUAD(dst_w, 2);
                NEXUS_V8_DEC_QUAD(dst_w, 3);
                p0 -= (c0 >> 3); c0 &= 7u;
                p1 -= (c1 >> 3); c1 &= 7u;
                p2 -= (c2 >> 3); c2 &= 7u;
                p3 -= (c3 >> 3); c3 &= 7u;
                bc0 = load_le64_unaligned(p0) << c0;
                bc1 = load_le64_unaligned(p1) << c1;
                bc2 = load_le64_unaligned(p2) << c2;
                bc3 = load_le64_unaligned(p3) << c3;
                NEXUS_V8_DEC_QUAD(dst_w, 4);
                NEXUS_V8_DEC_QUAD(dst_w, 5);
                NEXUS_V8_DEC_QUAD(dst_w, 6);
                NEXUS_V8_DEC_QUAD(dst_w, 7);
                p0 -= (c0 >> 3); c0 &= 7u;
                p1 -= (c1 >> 3); c1 &= 7u;
                p2 -= (c2 >> 3); c2 &= 7u;
                p3 -= (c3 >> 3); c3 &= 7u;
                lane_p[l + 0u] = p0; lane_p[l + 1u] = p1; lane_p[l + 2u] = p2; lane_p[l + 3u] = p3;
                lane_c[l + 0u] = c0; lane_c[l + 1u] = c1; lane_c[l + 2u] = c2; lane_c[l + 3u] = c3;
                st[l + 0u] = s0; st[l + 1u] = s1; st[l + 2u] = s2; st[l + 3u] = s3;
            }
            const __m128i lo0 = _mm_load_si128(reinterpret_cast<const __m128i*>(eb_lo + 0u));
            const __m128i hi0 = _mm_load_si128(reinterpret_cast<const __m128i*>(eb_hi + 0u));
            const __m128i lo1 = _mm_load_si128(reinterpret_cast<const __m128i*>(eb_lo + 4u));
            const __m128i hi1 = _mm_load_si128(reinterpret_cast<const __m128i*>(eb_hi + 4u));
            const __m128i sm0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx +  0u));
            const __m128i sm1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + 16u));
            const __m128i sm2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + 32u));
            const __m128i sm3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + 48u));
            if constexpr (DoCrcSm) {
                if (crc_pos == idx) {
                    if (crc_pos == 0ull) {
                        x0 = _mm_xor_si128(sm0, _mm_set_epi32(0, 0, 0, -1));
                        x1 = sm1; x2 = sm2; x3 = sm3;
                    } else {
                        pclmul_fold4_128(x0, x1, x2, x3, sm0, sm1, sm2, sm3, k1k2);
                    }
                    crc_pos += 64ull;
                }
            }
            merge16(_mm_unpacklo_epi32(lo0, hi0), sm0, idx +  0u);
            merge16(_mm_unpackhi_epi32(lo0, hi0), sm1, idx + 16u);
            merge16(_mm_unpacklo_epi32(lo1, hi1), sm2, idx + 32u);
            merge16(_mm_unpackhi_epi32(lo1, hi1), sm3, idx + 48u);
            idx += 64ull;
        }
    }

    // Tail: 32 elems/iter when remaining bytes are in [5..9] or 32..63 elems left
    for (;;) {
        const uint64_t rem_it = (count - idx) >> 5;
        if (rem_it == 0u) break;
        size_t min_b = static_cast<size_t>(lane_p[0] - start[0]);
        for (int l = 1; l < 8; ++l) {
            min_b = std::min(min_b, static_cast<size_t>(lane_p[l] - start[l]));
        }
        if (min_b < 5u) break;
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t l = half * 4u;
            uint32_t c0 = lane_c[l + 0u], c1 = lane_c[l + 1u], c2 = lane_c[l + 2u], c3 = lane_c[l + 3u];
            uint32_t s0 = st[l + 0u], s1 = st[l + 1u], s2 = st[l + 2u], s3 = st[l + 3u];
            const uint8_t* p0 = lane_p[l + 0u], *p1 = lane_p[l + 1u], *p2 = lane_p[l + 2u], *p3 = lane_p[l + 3u];
            uint32_t* const dst_w = (half == 0u) ? eb_lo : eb_hi;
            uint64_t bc0 = load_le64_unaligned(p0) << c0;
            uint64_t bc1 = load_le64_unaligned(p1) << c1;
            uint64_t bc2 = load_le64_unaligned(p2) << c2;
            uint64_t bc3 = load_le64_unaligned(p3) << c3;
            NEXUS_V8_DEC_QUAD(dst_w, 0);
            NEXUS_V8_DEC_QUAD(dst_w, 1);
            NEXUS_V8_DEC_QUAD(dst_w, 2);
            NEXUS_V8_DEC_QUAD(dst_w, 3);
            p0 -= (c0 >> 3); c0 &= 7u;
            p1 -= (c1 >> 3); c1 &= 7u;
            p2 -= (c2 >> 3); c2 &= 7u;
            p3 -= (c3 >> 3); c3 &= 7u;
            lane_p[l + 0u] = p0; lane_p[l + 1u] = p1; lane_p[l + 2u] = p2; lane_p[l + 3u] = p3;
            lane_c[l + 0u] = c0; lane_c[l + 1u] = c1; lane_c[l + 2u] = c2; lane_c[l + 3u] = c3;
            st[l + 0u] = s0; st[l + 1u] = s1; st[l + 2u] = s2; st[l + 3u] = s3;
        }
        const __m128i lo0 = _mm_load_si128(reinterpret_cast<const __m128i*>(eb_lo));
        const __m128i hi0 = _mm_load_si128(reinterpret_cast<const __m128i*>(eb_hi));
        merge16(_mm_unpacklo_epi32(lo0, hi0),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx +  0u)),
                idx +  0u);
        merge16(_mm_unpackhi_epi32(lo0, hi0),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + 16u)),
                idx + 16u);
        idx += 32ull;
    }
#undef NEXUS_V8_DEC_QUAD

    if constexpr (DoCrcSm) {
        if (crc_pos >= 64ull) {
            uint32_t c_sm = pclmul_finalize4_128(x0, x1, x2, x3);
            if (crc_pos < count) {
                c_sm = crc32_ieee_update(c_sm, sm_raw + crc_pos, static_cast<size_t>(count - crc_pos));
            }
            out_sm_crc = c_sm;
            out_sm_crc_valid = true;
        }
    }
}

// True 16-lane interleaved dual-block v8 decode (overlaps A/B chains in ONE loop,
// persistent 64-bit bit-reservoir refilling every ~5-16 syms, plus 2-symbol lut2 path when exp_nnz<=16).
template <bool UseBmi2, bool DoCrcSm>
NEXUS_TARGET_BMI2_PCLMUL_AVX2
void tans10_v8_decode_pair_all_ge9_avx2(
    const uint32_t* lut,
    const uint8_t* startA[8], const uint8_t* lane_pA[8], uint32_t lane_cA[8], uint32_t stA[8],
    const uint8_t* smA, uint16_t* dstA, uint64_t& idxA, uint32_t& crcA, bool& crcOkA,
    const uint8_t* startB[8], const uint8_t* lane_pB[8], uint32_t lane_cB[8], uint32_t stB[8],
    const uint8_t* smB, uint16_t* dstB, uint64_t& idxB, uint32_t& crcB, bool& crcOkB,
    uint64_t count
) noexcept {
    const __m256i v_80 = _mm256_set1_epi16(0x0080);
    const __m256i v_7f = _mm256_set1_epi16(0x007F);
    const __m128i k1k2 = _mm_set_epi64x(0x00000001c6e41596ll, 0x0000000154442bd4ll);
    __m128i xA0 = _mm_setzero_si128(), xA1 = _mm_setzero_si128(), xA2 = _mm_setzero_si128(), xA3 = _mm_setzero_si128();
    __m128i xB0 = _mm_setzero_si128(), xB1 = _mm_setzero_si128(), xB2 = _mm_setzero_si128(), xB3 = _mm_setzero_si128();
    uint64_t crcPosA = 0ull, crcPosB = 0ull;
    alignas(32) uint32_t ebA_lo[256], ebA_hi[256], ebB_lo[256], ebB_hi[256];

    auto run_half_ab = [&](const uint8_t* lpA[8], uint32_t lcA[8], uint32_t sA[8], uint32_t* dwA,
                           const uint8_t* lpB[8], uint32_t lcB[8], uint32_t sB[8], uint32_t* dwB,
                           uint32_t half, uint64_t chunk_it) noexcept {
        const uint32_t l = half * 4u;
        uint32_t cA0 = lcA[l+0u], cA1 = lcA[l+1u], cA2 = lcA[l+2u], cA3 = lcA[l+3u];
        uint32_t sA0 = sA[l+0u],  sA1 = sA[l+1u],  sA2 = sA[l+2u],  sA3 = sA[l+3u];
        const uint8_t* pA0 = lpA[l+0u], *pA1 = lpA[l+1u], *pA2 = lpA[l+2u], *pA3 = lpA[l+3u];
        uint32_t cB0 = lcB[l+0u], cB1 = lcB[l+1u], cB2 = lcB[l+2u], cB3 = lcB[l+3u];
        uint32_t sB0 = sB[l+0u],  sB1 = sB[l+1u],  sB2 = sB[l+2u],  sB3 = sB[l+3u];
        const uint8_t* pB0 = lpB[l+0u], *pB1 = lpB[l+1u], *pB2 = lpB[l+2u], *pB3 = lpB[l+3u];

        // 4-lane concurrent decode without GPR spilling (loads 4 reservoirs per iter; fits x86-64 16 GPRs cleanly).
        auto run_half_4 = [&](const uint8_t* lp[8], uint32_t lc[8], uint32_t stv[8], uint32_t* dw) noexcept {
            uint32_t c0 = lc[l+0u], c1 = lc[l+1u], c2 = lc[l+2u], c3 = lc[l+3u];
            uint32_t s0 = stv[l+0u], s1 = stv[l+1u], s2 = stv[l+2u], s3 = stv[l+3u];
            const uint8_t* p0 = lp[l+0u], *p1 = lp[l+1u], *p2 = lp[l+2u], *p3 = lp[l+3u];
            for (uint64_t it = 0u; it < chunk_it; ++it) {
                uint64_t bc0 = load_le64_unaligned(p0) << c0;
                uint64_t bc1 = load_le64_unaligned(p1) << c1;
                uint64_t bc2 = load_le64_unaligned(p2) << c2;
                uint64_t bc3 = load_le64_unaligned(p3) << c3;
                for (uint32_t step = 0u; step < 4u; ++step) {
                    const uint32_t e0 = lut[s0]; const uint32_t n0 = (e0 >> 8) & 0xFu;
                    const uint32_t e1 = lut[s1]; const uint32_t n1 = (e1 >> 8) & 0xFu;
                    const uint32_t e2 = lut[s2]; const uint32_t n2 = (e2 >> 8) & 0xFu;
                    const uint32_t e3 = lut[s3]; const uint32_t n3 = (e3 >> 8) & 0xFu;
                    dw[step] = (e0 & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
                    uint32_t b0, b1, b2, b3;
                    if constexpr (UseBmi2) {
                        b0 = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc0 >> 54, (e0 >> 12) & 0xFu));
                        b1 = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc1 >> 54, (e1 >> 12) & 0xFu));
                        b2 = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc2 >> 54, (e2 >> 12) & 0xFu));
                        b3 = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc3 >> 54, (e3 >> 12) & 0xFu));
                    } else {
                        b0 = static_cast<uint32_t>((bc0 >> 54) >> ((e0 >> 12) & 0xFu));
                        b1 = static_cast<uint32_t>((bc1 >> 54) >> ((e1 >> 12) & 0xFu));
                        b2 = static_cast<uint32_t>((bc2 >> 54) >> ((e2 >> 12) & 0xFu));
                        b3 = static_cast<uint32_t>((bc3 >> 54) >> ((e3 >> 12) & 0xFu));
                    }
                    s0 = (e0 >> 16) + b0; bc0 <<= n0; c0 += n0;
                    s1 = (e1 >> 16) + b1; bc1 <<= n1; c1 += n1;
                    s2 = (e2 >> 16) + b2; bc2 <<= n2; c2 += n2;
                    s3 = (e3 >> 16) + b3; bc3 <<= n3; c3 += n3;
                }
                p0 -= (c0 >> 3); c0 &= 7u;
                p1 -= (c1 >> 3); c1 &= 7u;
                p2 -= (c2 >> 3); c2 &= 7u;
                p3 -= (c3 >> 3); c3 &= 7u;
                dw += 4u;
            }
            lp[l+0u] = p0; lp[l+1u] = p1; lp[l+2u] = p2; lp[l+3u] = p3;
            lc[l+0u] = c0; lc[l+1u] = c1; lc[l+2u] = c2; lc[l+3u] = c3;
            stv[l+0u] = s0; stv[l+1u] = s1; stv[l+2u] = s2; stv[l+3u] = s3;
        };
        run_half_4(lpA, lcA, sA, dwA);
        run_half_4(lpB, lcB, sB, dwB);
    };

    auto merge_block = [&](const uint32_t* elo, const uint32_t* ehi, const uint8_t* sm_raw,
                           uint16_t* dst, uint64_t& idx, uint64_t chunk_elems,
                           __m128i& x0, __m128i& x1, __m128i& x2, __m128i& x3, uint64_t& crc_pos) noexcept {
        uint64_t off_e = 0ull;
        auto merge16 = [&](__m128i ev, __m128i sv, uint64_t o) noexcept {
            const __m256i e16 = _mm256_cvtepu8_epi16(ev);
            const __m256i s16 = _mm256_cvtepu8_epi16(sv);
            const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, v_80), 8);
            const __m256i exp  = _mm256_slli_epi16(e16, 7);
            const __m256i mant = _mm256_and_si256(s16, v_7f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + o),
                _mm256_or_si256(_mm256_or_si256(sign, exp), mant));
        };
        if constexpr (DoCrcSm) {
            for (; off_e + 64ull <= chunk_elems; off_e += 64ull) {
                const uint64_t woff = off_e >> 3;
                const __m128i lo0 = _mm_load_si128(reinterpret_cast<const __m128i*>(elo + woff));
                const __m128i hi0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ehi + woff));
                const __m128i lo1 = _mm_load_si128(reinterpret_cast<const __m128i*>(elo + woff + 4u));
                const __m128i hi1 = _mm_load_si128(reinterpret_cast<const __m128i*>(ehi + woff + 4u));
                const __m128i sm0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e +  0u));
                const __m128i sm1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e + 16u));
                const __m128i sm2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e + 32u));
                const __m128i sm3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e + 48u));
                if (crc_pos == idx + off_e) {
                    if (crc_pos == 0ull) {
                        x0 = _mm_xor_si128(sm0, _mm_set_epi32(0, 0, 0, -1));
                        x1 = sm1; x2 = sm2; x3 = sm3;
                    } else {
                        pclmul_fold4_128(x0, x1, x2, x3, sm0, sm1, sm2, sm3, k1k2);
                    }
                    crc_pos += 64ull;
                }
                merge16(_mm_unpacklo_epi32(lo0, hi0), sm0, idx + off_e +  0u);
                merge16(_mm_unpackhi_epi32(lo0, hi0), sm1, idx + off_e + 16u);
                merge16(_mm_unpacklo_epi32(lo1, hi1), sm2, idx + off_e + 32u);
                merge16(_mm_unpackhi_epi32(lo1, hi1), sm3, idx + off_e + 48u);
            }
        }
        for (; off_e + 32ull <= chunk_elems; off_e += 32ull) {
            const uint64_t woff = off_e >> 3;
            const __m128i lo0 = _mm_load_si128(reinterpret_cast<const __m128i*>(elo + woff));
            const __m128i hi0 = _mm_load_si128(reinterpret_cast<const __m128i*>(ehi + woff));
            merge16(_mm_unpacklo_epi32(lo0, hi0),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e +  0u)),
                    idx + off_e +  0u);
            merge16(_mm_unpackhi_epi32(lo0, hi0),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e + 16u)),
                    idx + off_e + 16u);
        }
        idx += chunk_elems;
    };

    for (;;) {
        const uint64_t rem_it = (count - idxA) >> 5;
        size_t min_b = static_cast<size_t>(lane_pA[0] - startA[0]);
        for (int l = 1; l < 8; ++l) min_b = std::min(min_b, static_cast<size_t>(lane_pA[l] - startA[l]));
        for (int l = 0; l < 8; ++l) min_b = std::min(min_b, static_cast<size_t>(lane_pB[l] - startB[l]));
        // Safe for up to 40 bits (5B) consumed per iter + up to 24b refill margin (3B).
        const uint64_t safe_iters = std::min<uint64_t>(rem_it, static_cast<uint64_t>(min_b > 3u ? (min_b - 3u) / 5u : 0u));
        if (safe_iters == 0u) break;
        uint64_t chunk_it = std::min<uint64_t>(safe_iters, 64ull);
        if constexpr (DoCrcSm) {
            if (chunk_it >= 2ull) chunk_it &= ~1ull;
        }
        run_half_ab(lane_pA, lane_cA, stA, ebA_lo, lane_pB, lane_cB, stB, ebB_lo, 0u, chunk_it);
        run_half_ab(lane_pA, lane_cA, stA, ebA_hi, lane_pB, lane_cB, stB, ebB_hi, 1u, chunk_it);
        const uint64_t chunk_elems = chunk_it * 32ull;
        merge_block(ebA_lo, ebA_hi, smA, dstA, idxA, chunk_elems, xA0, xA1, xA2, xA3, crcPosA);
        merge_block(ebB_lo, ebB_hi, smB, dstB, idxB, chunk_elems, xB0, xB1, xB2, xB3, crcPosB);
    }

    if constexpr (DoCrcSm) {
        if (crcPosA >= 64ull) {
            uint32_t c_sm = pclmul_finalize4_128(xA0, xA1, xA2, xA3);
            if (crcPosA < count) c_sm = crc32_ieee_update(c_sm, smA + crcPosA, static_cast<size_t>(count - crcPosA));
            crcA = c_sm; crcOkA = true;
        }
        if (crcPosB >= 64ull) {
            uint32_t c_sm = pclmul_finalize4_128(xB0, xB1, xB2, xB3);
            if (crcPosB < count) c_sm = crc32_ieee_update(c_sm, smB + crcPosB, static_cast<size_t>(count - crcPosB));
            crcB = c_sm; crcOkB = true;
        }
    }
}

// Persistent-reservoir 2-symbol-LUT v8 decode (when exp_nnz <= 16, emits 2 symbols per nb==0 lookup).
template <bool UseBmi2, bool DoCrcSm>
NEXUS_TARGET_BMI2_PCLMUL_AVX2
void tans10_v8_decode_all_ge9_lut2_avx2(
    const uint32_t* lut,
    const uint64_t* lut2,
    const uint8_t* start[8],
    const uint8_t* lane_p[8],
    uint32_t lane_c[8],
    uint32_t st[8],
    const uint8_t* sm_raw,
    uint16_t* dst_bf16,
    uint64_t count,
    uint64_t& idx,
    uint32_t& out_sm_crc,
    bool& out_sm_crc_valid
) noexcept {
    const __m256i v_80 = _mm256_set1_epi16(0x0080);
    const __m256i v_7f = _mm256_set1_epi16(0x007F);
    const __m128i k1k2 = _mm_set_epi64x(0x00000001c6e41596ll, 0x0000000154442bd4ll);
    __m128i x0 = _mm_setzero_si128(), x1 = _mm_setzero_si128();
    __m128i x2 = _mm_setzero_si128(), x3 = _mm_setzero_si128();
    uint64_t crc_pos = 0ull;
    alignas(32) uint8_t eb_l[8][256];
    alignas(32) uint8_t eb_ao[2048];

    for (;;) {
        const uint64_t rem_it = (count - idx) >> 5;
        size_t min_b = static_cast<size_t>(lane_p[0] - start[0]);
        for (int l = 1; l < 8; ++l) min_b = std::min(min_b, static_cast<size_t>(lane_p[l] - start[l]));
        const uint64_t safe_iters = std::min<uint64_t>(rem_it, static_cast<uint64_t>(min_b > 3u ? (min_b - 3u) / 5u : 0u));
        if (safe_iters == 0u) break;
        uint64_t chunk_it = std::min<uint64_t>(safe_iters, 64ull);
        if constexpr (DoCrcSm) {
            if (chunk_it >= 2ull) chunk_it &= ~1ull;
        }
        const uint64_t chunk_elems = chunk_it * 32ull;
        const uint64_t syms_per_lane = chunk_it * 4ull;

        for (uint32_t l = 0u; l < 8u; ++l) {
            const uint8_t* p = lane_p[l];
            uint32_t c = lane_c[l];
            uint32_t s = st[l];
            uint64_t bc = load_le64_unaligned(p) << c;
            uint8_t* out_l = eb_l[l];
            uint64_t k = 0ull;
            while (k + 1ull < syms_per_lane) {
                const uint64_t e = lut2[s];
                const uint32_t nb = static_cast<uint32_t>((e >> 16) & 0xFu);
                uint32_t b;
                if constexpr (UseBmi2) {
                    b = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc >> 54, (e >> 20) & 0xFu));
                } else {
                    b = static_cast<uint32_t>((bc >> 54) >> ((e >> 20) & 0xFu));
                }
                s = static_cast<uint32_t>(e >> 32) + b;
                bc <<= nb;
                c += nb;
                out_l[k] = static_cast<uint8_t>(e & 0xFFu);
                if (e & (1ull << 24)) {
                    out_l[k + 1ull] = static_cast<uint8_t>((e >> 8) & 0xFFu);
                    k += 2ull;
                } else {
                    k += 1ull;
                }
                if (c >= 24u) { p -= (c >> 3); c &= 7u; bc = load_le64_unaligned(p) << c; }
            }
            if (k < syms_per_lane) {
                const uint32_t e = lut[s];
                const uint32_t nb = (e >> 8) & 0xFu;
                uint32_t b;
                if constexpr (UseBmi2) {
                    b = static_cast<uint32_t>(NEXUS_V8_SHRX64(bc >> 54, (e >> 12) & 0xFu));
                } else {
                    b = static_cast<uint32_t>((bc >> 54) >> ((e >> 12) & 0xFu));
                }
                s = (e >> 16) + b;
                bc <<= nb;
                c += nb;
                out_l[k] = static_cast<uint8_t>(e & 0xFFu);
            }
            p -= (c >> 3); c &= 7u;
            lane_p[l] = p; lane_c[l] = c; st[l] = s;
        }

        // Transpose 8 x syms_per_lane bytes into AoS order (L1D-hot)
        for (uint64_t k = 0ull; k < syms_per_lane; k += 4ull) {
            const uint64_t base = k * 8ull;
            for (uint64_t u = 0ull; u < 4ull; ++u) {
                const uint64_t ku = k + u;
                const uint64_t o = base + u * 8ull;
                eb_ao[o + 0u] = eb_l[0][ku]; eb_ao[o + 1u] = eb_l[1][ku];
                eb_ao[o + 2u] = eb_l[2][ku]; eb_ao[o + 3u] = eb_l[3][ku];
                eb_ao[o + 4u] = eb_l[4][ku]; eb_ao[o + 5u] = eb_l[5][ku];
                eb_ao[o + 6u] = eb_l[6][ku]; eb_ao[o + 7u] = eb_l[7][ku];
            }
        }
        auto merge16 = [&](__m128i ev, __m128i sv, uint64_t o) noexcept {
            const __m256i e16 = _mm256_cvtepu8_epi16(ev);
            const __m256i s16 = _mm256_cvtepu8_epi16(sv);
            const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, v_80), 8);
            const __m256i exp  = _mm256_slli_epi16(e16, 7);
            const __m256i mant = _mm256_and_si256(s16, v_7f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + o),
                _mm256_or_si256(_mm256_or_si256(sign, exp), mant));
        };
        uint64_t off_e = 0ull;
        if constexpr (DoCrcSm) {
            for (; off_e + 64ull <= chunk_elems; off_e += 64ull) {
                const __m128i sm0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e +  0u));
                const __m128i sm1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e + 16u));
                const __m128i sm2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e + 32u));
                const __m128i sm3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e + 48u));
                if (crc_pos == idx + off_e) {
                    if (crc_pos == 0ull) {
                        x0 = _mm_xor_si128(sm0, _mm_set_epi32(0, 0, 0, -1));
                        x1 = sm1; x2 = sm2; x3 = sm3;
                    } else {
                        pclmul_fold4_128(x0, x1, x2, x3, sm0, sm1, sm2, sm3, k1k2);
                    }
                    crc_pos += 64ull;
                }
                merge16(_mm_load_si128(reinterpret_cast<const __m128i*>(eb_ao + off_e +  0u)), sm0, idx + off_e +  0u);
                merge16(_mm_load_si128(reinterpret_cast<const __m128i*>(eb_ao + off_e + 16u)), sm1, idx + off_e + 16u);
                merge16(_mm_load_si128(reinterpret_cast<const __m128i*>(eb_ao + off_e + 32u)), sm2, idx + off_e + 32u);
                merge16(_mm_load_si128(reinterpret_cast<const __m128i*>(eb_ao + off_e + 48u)), sm3, idx + off_e + 48u);
            }
        }
        for (; off_e + 16ull <= chunk_elems; off_e += 16ull) {
            merge16(_mm_load_si128(reinterpret_cast<const __m128i*>(eb_ao + off_e)),
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx + off_e)),
                    idx + off_e);
        }
        idx += chunk_elems;
    }

    if constexpr (DoCrcSm) {
        if (crc_pos >= 64ull) {
            uint32_t c_sm = pclmul_finalize4_128(x0, x1, x2, x3);
            if (crc_pos < count) c_sm = crc32_ieee_update(c_sm, sm_raw + crc_pos, static_cast<size_t>(count - crc_pos));
            out_sm_crc = c_sm;
            out_sm_crc_valid = true;
        }
    }
}
#endif

inline bool tans10_v8_fused_zexp_decode_raw_sm(
    const TansDecTableV7& tbl,
    const uint16_t init_st[8],
    const uint8_t* lane_base,
    const uint32_t lane_len[8],
    const uint8_t* sm_raw,
    uint16_t* dst_bf16,
    uint64_t count,
    uint32_t* out_sm_crc = nullptr,
    bool* out_sm_crc_valid = nullptr
) noexcept {
    if (out_sm_crc_valid) *out_sm_crc_valid = false;
    if (tbl.is_const != 0u) {
        for (int l = 0; l < 8; ++l) {
            if (init_st[l] != 0u || lane_len[l] != 0u) return false;
        }
        const uint16_t e16_s = static_cast<uint16_t>(tbl.const_sym) << 7;
        uint64_t idx = 0u;
#if defined(NEXUS_NX_AVX2)
        const __m256i v_e  = _mm256_set1_epi16(static_cast<short>(e16_s));
        const __m256i v_80 = _mm256_set1_epi16(0x0080);
        const __m256i v_7f = _mm256_set1_epi16(0x007F);
        for (; idx + 16u <= count; idx += 16u) {
            const __m256i s16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx)));
            const __m256i sign = _mm256_slli_epi16(_mm256_and_si256(s16, v_80), 8);
            const __m256i mant = _mm256_and_si256(s16, v_7f);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx),
                _mm256_or_si256(_mm256_or_si256(sign, v_e), mant));
        }
#elif defined(NEXUS_NX_NEON)
        const uint8x16_t v_e8 = vdupq_n_u8(tbl.const_sym);
        const uint8x16_t mask_80 = vdupq_n_u8(0x80);
        for (; idx + 16u <= count; idx += 16u) {
            const uint8x16_t sm = vld1q_u8(sm_raw + idx);
            uint8x16x2_t paired;
            paired.val[0] = vbslq_u8(mask_80, vshlq_n_u8(v_e8, 7), sm);
            paired.val[1] = vbslq_u8(mask_80, sm, vshrq_n_u8(v_e8, 1));
            vst2q_u8(reinterpret_cast<uint8_t*>(dst_bf16 + idx), paired);
        }
#endif
        for (; idx < count; ++idx) {
            const uint16_t sm = sm_raw[idx];
            dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | e16_s | (sm & 0x7Fu));
        }
        return true;
    }

    const uint8_t* start[8];
    const uint8_t* end[8];
    uint32_t st[8];
    uint64_t rem_bits[8];
    bool all_ge9 = (count >= 32u);
    const uint8_t* cur = lane_base;
    for (int l = 0; l < 8; ++l) {
        if (lane_len[l] == 0u || init_st[l] >= kTansL) return false;
        start[l] = cur;
        end[l] = cur + lane_len[l];
        cur = end[l];
        if (end[l][-1] == 0u) return false;
        const uint32_t lead = static_cast<uint32_t>(std::countl_zero(static_cast<uint32_t>(end[l][-1])) - 24) + 1u;
        rem_bits[l] = static_cast<uint64_t>(lane_len[l]) * 8ull - static_cast<uint64_t>(lead);
        st[l] = init_st[l];
        if (lane_len[l] < 9u) all_ge9 = false;
    }

    const uint32_t* const lut = tbl.lut;
    uint64_t idx = 0u;

    if (all_ge9) {
        const uint8_t* lane_p[8];
        uint32_t lane_c[8];
        for (int l = 0; l < 8; ++l) {
            const uint32_t c = static_cast<uint32_t>(std::countl_zero(static_cast<uint32_t>(end[l][-1])) - 24) + 1u;
            lane_p[l] = end[l] - 8 - (c >> 3);
            lane_c[l] = c & 7u;
        }

#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
        const CpuFeatures& feat = get_cpu_features();
        const bool do_crc_sm = (out_sm_crc != nullptr && out_sm_crc_valid != nullptr && feat.has_pclmul && count >= 64ull);
        uint32_t sm_crc_val = 0u;
        bool sm_crc_ok = false;
        if (do_crc_sm) {
            if (false && tbl.has_lut2) {
                if (feat.has_bmi2) {
                    tans10_v8_decode_all_ge9_lut2_avx2<true, true>(
                        lut, tbl.lut2, start, lane_p, lane_c, st, sm_raw, dst_bf16, count, idx, sm_crc_val, sm_crc_ok);
                } else {
                    tans10_v8_decode_all_ge9_lut2_avx2<false, true>(
                        lut, tbl.lut2, start, lane_p, lane_c, st, sm_raw, dst_bf16, count, idx, sm_crc_val, sm_crc_ok);
                }
            } else if (feat.has_bmi2) {
                tans10_v8_decode_all_ge9_avx2<true, true>(
                    lut, start, lane_p, lane_c, st, sm_raw, dst_bf16, count, idx, sm_crc_val, sm_crc_ok);
            } else {
                tans10_v8_decode_all_ge9_avx2<false, true>(
                    lut, start, lane_p, lane_c, st, sm_raw, dst_bf16, count, idx, sm_crc_val, sm_crc_ok);
            }
        } else {
            if (false && tbl.has_lut2) {
                if (feat.has_bmi2) {
                    tans10_v8_decode_all_ge9_lut2_avx2<true, false>(
                        lut, tbl.lut2, start, lane_p, lane_c, st, sm_raw, dst_bf16, count, idx, sm_crc_val, sm_crc_ok);
                } else {
                    tans10_v8_decode_all_ge9_lut2_avx2<false, false>(
                        lut, tbl.lut2, start, lane_p, lane_c, st, sm_raw, dst_bf16, count, idx, sm_crc_val, sm_crc_ok);
                }
            } else if (feat.has_bmi2) {
                tans10_v8_decode_all_ge9_avx2<true, false>(
                    lut, start, lane_p, lane_c, st, sm_raw, dst_bf16, count, idx, sm_crc_val, sm_crc_ok);
            } else {
                tans10_v8_decode_all_ge9_avx2<false, false>(
                    lut, start, lane_p, lane_c, st, sm_raw, dst_bf16, count, idx, sm_crc_val, sm_crc_ok);
            }
        }
        if (sm_crc_ok) {
            *out_sm_crc = sm_crc_val;
            *out_sm_crc_valid = true;
        }
#else
        for (;;) {
            const uint64_t rem_it = (count - idx) >> 5;
            size_t min_b = static_cast<size_t>(lane_p[0] - start[0]);
            for (int l = 1; l < 8; ++l) min_b = std::min(min_b, static_cast<size_t>(lane_p[l] - start[l]));
            const uint64_t safe_iters = std::min<uint64_t>(rem_it, static_cast<uint64_t>(min_b / 5u));
            if (safe_iters == 0u) break;
            for (uint64_t it = 0u; it < safe_iters; ++it) {
                alignas(16) uint8_t eb[32];
                for (uint32_t l = 0u; l < 8u; l += 2u) {
                    const uint8_t* p0 = lane_p[l];
                    const uint8_t* p1 = lane_p[l + 1u];
                    uint32_t c0 = lane_c[l], c1 = lane_c[l + 1u];
                    uint32_t s0 = st[l], s1 = st[l + 1u];
                    uint64_t bc0 = load_le64_unaligned(p0) << c0;
                    uint64_t bc1 = load_le64_unaligned(p1) << c1;
                    for (uint32_t step = 0u; step < 32u; step += 8u) {
                        const uint32_t e0 = lut[s0];
                        const uint32_t nb0 = (e0 >> 8) & 0xFu;
                        const uint32_t e1 = lut[s1];
                        const uint32_t nb1 = (e1 >> 8) & 0xFu;
                        eb[step + l]      = static_cast<uint8_t>(e0 & 0xFFu);
                        eb[step + l + 1u] = static_cast<uint8_t>(e1 & 0xFFu);
                        s0 = (e0 >> 16) + static_cast<uint32_t>((bc0 >> 54) >> ((e0 >> 12) & 0xFu));
                        s1 = (e1 >> 16) + static_cast<uint32_t>((bc1 >> 54) >> ((e1 >> 12) & 0xFu));
                        bc0 <<= nb0; c0 += nb0;
                        bc1 <<= nb1; c1 += nb1;
                    }
                    lane_p[l] = p0 - (c0 >> 3); lane_c[l] = c0 & 7u;
                    lane_p[l + 1u] = p1 - (c1 >> 3); lane_c[l + 1u] = c1 & 7u;
                    st[l] = s0; st[l + 1u] = s1;
                }
#if defined(NEXUS_NX_NEON)
                const uint8x16_t mask_80 = vdupq_n_u8(0x80);
                for (uint32_t off_e = 0u; off_e < 32u; off_e += 16u) {
                    const uint8x16_t e = vld1q_u8(eb + off_e);
                    const uint8x16_t sm = vld1q_u8(sm_raw + idx + off_e);
                    uint8x16x2_t paired;
                    paired.val[0] = vbslq_u8(mask_80, vshlq_n_u8(e, 7), sm);
                    paired.val[1] = vbslq_u8(mask_80, sm, vshrq_n_u8(e, 1));
                    vst2q_u8(reinterpret_cast<uint8_t*>(dst_bf16 + idx + off_e), paired);
                }
#else
                for (uint32_t k = 0u; k < 32u; ++k) {
                    const uint16_t ev = eb[k];
                    const uint16_t sv = sm_raw[idx + k];
                    dst_bf16[idx + k] = static_cast<uint16_t>(((sv & 0x80u) << 8) | (ev << 7) | (sv & 0x7Fu));
                }
#endif
                idx += 32u;
            }
        }
#endif

        for (int l = 0; l < 8; ++l) {
            rem_bits[l] = static_cast<uint64_t>(lane_p[l] - start[l]) * 8ull + (64ull - lane_c[l]);
        }
    }

    for (; idx < count; ++idx) {
        const uint32_t l = static_cast<uint32_t>(idx & 7u);
        const uint32_t entry = lut[st[l]];
        const uint32_t nb = (entry >> 8) & 0xFu;
        if (nb > rem_bits[l]) return false;
        const uint64_t new_rem = rem_bits[l] - nb;
        uint32_t bits = 0u;
        if (nb > 0u) {
            const uint64_t byte_lo = new_rem >> 3;
            const uint32_t bit_sh = static_cast<uint32_t>(new_rem & 7u);
            const uint64_t avail = static_cast<uint64_t>(lane_len[l]) - byte_lo;
            uint32_t chunk = start[l][byte_lo];
            if (avail > 1u) chunk |= static_cast<uint32_t>(start[l][byte_lo + 1u]) << 8;
            if (avail > 2u) chunk |= static_cast<uint32_t>(start[l][byte_lo + 2u]) << 16;
            bits = (chunk >> bit_sh) & kMask10[nb];
        }
        rem_bits[l] = new_rem;
        st[l] = (entry >> 16) + bits;
        const uint16_t e = static_cast<uint16_t>(entry & 0xFFu);
        const uint16_t sm = sm_raw[idx];
        dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }

    for (int l = 0; l < 8; ++l) {
        if (rem_bits[l] != 0u || st[l] != 0u) return false;
    }
    return true;
}

inline bool tans10_v8_fused_zexp_decode_pair_raw_sm(
    const TansDecTableV7& tbl,
    const uint16_t init_stA[8], const uint8_t* lane_baseA, const uint32_t lane_lenA[8], const uint8_t* smA, uint16_t* dstA,
    const uint16_t init_stB[8], const uint8_t* lane_baseB, const uint32_t lane_lenB[8], const uint8_t* smB, uint16_t* dstB,
    uint64_t count,
    uint32_t* out_crcA, bool* out_crcOkA,
    uint32_t* out_crcB, bool* out_crcOkB
) noexcept {
    if (out_crcOkA) *out_crcOkA = false;
    if (out_crcOkB) *out_crcOkB = false;
#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
    if (tbl.is_const == 0u && count >= 32u) {
        const uint8_t* startA[8], *endA[8], *lane_pA[8];
        const uint8_t* startB[8], *endB[8], *lane_pB[8];
        uint32_t stA[8], stB[8], lane_cA[8], lane_cB[8];
        const uint8_t* curA = lane_baseA;
        const uint8_t* curB = lane_baseB;
        for (int l = 0; l < 8; ++l) {
            if (lane_lenA[l] < 9u || init_stA[l] >= kTansL || lane_lenB[l] < 9u || init_stB[l] >= kTansL) return false;
            startA[l] = curA; endA[l] = curA + lane_lenA[l]; curA = endA[l];
            startB[l] = curB; endB[l] = curB + lane_lenB[l]; curB = endB[l];
            if (endA[l][-1] == 0u || endB[l][-1] == 0u) return false;
            const uint32_t cA = static_cast<uint32_t>(std::countl_zero(static_cast<uint32_t>(endA[l][-1])) - 24) + 1u;
            const uint32_t cB = static_cast<uint32_t>(std::countl_zero(static_cast<uint32_t>(endB[l][-1])) - 24) + 1u;
            lane_pA[l] = endA[l] - 8 - (cA >> 3); lane_cA[l] = cA & 7u; stA[l] = init_stA[l];
            lane_pB[l] = endB[l] - 8 - (cB >> 3); lane_cB[l] = cB & 7u; stB[l] = init_stB[l];
        }
        uint64_t idxA = 0ull, idxB = 0ull;
        uint32_t cA = 0u, cB = 0u;
        bool okCA = false, okCB = false;
        const CpuFeatures& feat = get_cpu_features();
        const bool do_crc_sm = (out_crcA && out_crcOkA && out_crcB && out_crcOkB && feat.has_pclmul && count >= 64ull);
        if (do_crc_sm) {
            if (feat.has_bmi2) {
                tans10_v8_decode_pair_all_ge9_avx2<true, true>(
                    tbl.lut, startA, lane_pA, lane_cA, stA, smA, dstA, idxA, cA, okCA,
                    startB, lane_pB, lane_cB, stB, smB, dstB, idxB, cB, okCB, count);
            } else {
                tans10_v8_decode_pair_all_ge9_avx2<false, true>(
                    tbl.lut, startA, lane_pA, lane_cA, stA, smA, dstA, idxA, cA, okCA,
                    startB, lane_pB, lane_cB, stB, smB, dstB, idxB, cB, okCB, count);
            }
        } else {
            if (feat.has_bmi2) {
                tans10_v8_decode_pair_all_ge9_avx2<true, false>(
                    tbl.lut, startA, lane_pA, lane_cA, stA, smA, dstA, idxA, cA, okCA,
                    startB, lane_pB, lane_cB, stB, smB, dstB, idxB, cB, okCB, count);
            } else {
                tans10_v8_decode_pair_all_ge9_avx2<false, false>(
                    tbl.lut, startA, lane_pA, lane_cA, stA, smA, dstA, idxA, cA, okCA,
                    startB, lane_pB, lane_cB, stB, smB, dstB, idxB, cB, okCB, count);
            }
        }
        if (okCA) { *out_crcA = cA; *out_crcOkA = true; }
        if (okCB) { *out_crcB = cB; *out_crcOkB = true; }
        auto finish_tail = [&](const uint8_t* st_p[8], const uint32_t ll[8], const uint8_t* lp[8],
                               const uint32_t lc[8], uint32_t s[8], const uint8_t* sm_raw, uint16_t* dst, uint64_t idx) noexcept -> bool {
            uint64_t rem_bits[8];
            for (int l = 0; l < 8; ++l) rem_bits[l] = static_cast<uint64_t>(lp[l] - st_p[l]) * 8ull + (64ull - lc[l]);
            for (; idx < count; ++idx) {
                const uint32_t l = static_cast<uint32_t>(idx & 7u);
                const uint32_t entry = tbl.lut[s[l]];
                const uint32_t nb = (entry >> 8) & 0xFu;
                if (nb > rem_bits[l]) return false;
                const uint64_t new_rem = rem_bits[l] - nb;
                uint32_t bits = 0u;
                if (nb > 0u) {
                    const uint64_t byte_lo = new_rem >> 3;
                    const uint32_t bit_sh = static_cast<uint32_t>(new_rem & 7u);
                    const uint64_t avail = static_cast<uint64_t>(ll[l]) - byte_lo;
                    uint32_t chunk = st_p[l][byte_lo];
                    if (avail > 1u) chunk |= static_cast<uint32_t>(st_p[l][byte_lo + 1u]) << 8;
                    if (avail > 2u) chunk |= static_cast<uint32_t>(st_p[l][byte_lo + 2u]) << 16;
                    bits = (chunk >> bit_sh) & kMask10[nb];
                }
                rem_bits[l] = new_rem;
                s[l] = (entry >> 16) + bits;
                const uint16_t e = static_cast<uint16_t>(entry & 0xFFu);
                const uint16_t sm = sm_raw[idx];
                dst[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            }
            for (int l = 0; l < 8; ++l) {
                if (rem_bits[l] != 0u || s[l] != 0u) return false;
            }
            return true;
        };
        return finish_tail(startA, lane_lenA, lane_pA, lane_cA, stA, smA, dstA, idxA) &&
               finish_tail(startB, lane_lenB, lane_pB, lane_cB, stB, smB, dstB, idxB);
    }
#endif
    return tans10_v8_fused_zexp_decode_raw_sm(tbl, init_stA, lane_baseA, lane_lenA, smA, dstA, count, out_crcA, out_crcOkA) &&
           tans10_v8_fused_zexp_decode_raw_sm(tbl, init_stB, lane_baseB, lane_lenB, smB, dstB, count, out_crcB, out_crcOkB);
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

inline void zexp_split_exp_only_slice(const uint16_t* src, uint64_t n, uint8_t* out_exp) noexcept {
    uint64_t i = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i mask_ff = _mm256_set1_epi16(0x00FF);
    for (; i + 16u <= n; i += 16u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i e16 = _mm256_and_si256(_mm256_srli_epi16(v, 7), mask_ff);
        __m256i ep = _mm256_packus_epi16(e16, e16);
        ep = _mm256_permute4x64_epi64(ep, _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_exp + i), _mm256_castsi256_si128(ep));
    }
#elif defined(NEXUS_NX_NEON)
    for (; i + 16u <= n; i += 16u) {
        const uint16x8_t v0 = vld1q_u16(src + i);
        const uint16x8_t v1 = vld1q_u16(src + i + 8u);
        const uint8x16_t e16 = vcombine_u8(vshrn_n_u16(v0, 7), vshrn_n_u16(v1, 7));
        vst1q_u8(out_exp + i, e16);
    }
#endif
    for (; i < n; ++i) {
        out_exp[i] = static_cast<uint8_t>((src[i] >> 7) & 0xFFu);
    }
}

inline void zexp_sm_only_slice(const uint16_t* src, uint64_t n, uint8_t* out_sm) noexcept {
    uint64_t i = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i mask_7f = _mm256_set1_epi16(0x007F);
    const __m256i mask_80 = _mm256_set1_epi16(0x0080);
    for (; i + 16u <= n; i += 16u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        const __m256i s16 = _mm256_and_si256(_mm256_srli_epi16(v, 8), mask_80);
        const __m256i m16 = _mm256_and_si256(v, mask_7f);
        const __m256i sm16 = _mm256_or_si256(s16, m16);
        __m256i sp = _mm256_packus_epi16(sm16, sm16);
        sp = _mm256_permute4x64_epi64(sp, _MM_SHUFFLE(3, 1, 2, 0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + i), _mm256_castsi256_si128(sp));
    }
#elif defined(NEXUS_NX_NEON)
    const uint8x16_t mask_80 = vdupq_n_u8(0x80);
    for (; i + 16u <= n; i += 16u) {
        const uint16x8_t v0 = vld1q_u16(src + i);
        const uint16x8_t v1 = vld1q_u16(src + i + 8u);
        const uint8x16_t hi16 = vcombine_u8(vshrn_n_u16(v0, 8), vshrn_n_u16(v1, 8));
        const uint8x16_t lo16 = vcombine_u8(vmovn_u16(v0), vmovn_u16(v1));
        const uint8x16_t sm16 = vbslq_u8(mask_80, hi16, lo16);
        vst1q_u8(out_sm + i, sm16);
    }
#endif
    for (; i < n; ++i) {
        const uint16_t w = src[i];
        out_sm[i] = static_cast<uint8_t>(((w >> 8) & 0x80u) | (w & 0x7Fu));
    }
}

#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
NEXUS_TARGET_PCLMUL_AVX2
inline uint32_t zexp_sm_only_crc32_pclmul_slice(const uint16_t* src, uint64_t n, uint8_t* out_sm) noexcept {
    const __m256i mask_7f = _mm256_set1_epi16(0x007F);
    const __m256i mask_80 = _mm256_set1_epi16(0x0080);
    const __m128i k1k2 = _mm_set_epi64x(0x00000001c6e41596ll, 0x0000000154442bd4ll);

    auto pack16 = [&](const uint16_t* p) noexcept -> __m128i {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        const __m256i s16 = _mm256_and_si256(_mm256_srli_epi16(v, 8), mask_80);
        const __m256i m16 = _mm256_and_si256(v, mask_7f);
        const __m256i sm16 = _mm256_or_si256(s16, m16);
        __m256i sp = _mm256_packus_epi16(sm16, sm16);
        sp = _mm256_permute4x64_epi64(sp, _MM_SHUFFLE(3, 1, 2, 0));
        return _mm256_castsi256_si128(sp);
    };

    const __m128i d0_i = pack16(src +  0u);
    const __m128i d1_i = pack16(src + 16u);
    const __m128i d2_i = pack16(src + 32u);
    const __m128i d3_i = pack16(src + 48u);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm +  0u), d0_i);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + 16u), d1_i);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + 32u), d2_i);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + 48u), d3_i);
    __m128i x0 = _mm_xor_si128(d0_i, _mm_set_epi32(0, 0, 0, -1));
    __m128i x1 = d1_i;
    __m128i x2 = d2_i;
    __m128i x3 = d3_i;

    uint64_t i = 64ull;
    for (; i + 64ull <= n; i += 64ull) {
        const __m128i d0 = pack16(src + i +  0u);
        const __m128i d1 = pack16(src + i + 16u);
        const __m128i d2 = pack16(src + i + 32u);
        const __m128i d3 = pack16(src + i + 48u);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + i +  0u), d0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + i + 16u), d1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + i + 32u), d2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out_sm + i + 48u), d3);
        pclmul_fold4_128(x0, x1, x2, x3, d0, d1, d2, d3, k1k2);
    }
    uint32_t crc = pclmul_finalize4_128(x0, x1, x2, x3);
    if (i < n) {
        zexp_sm_only_slice(src + i, n - i, out_sm + i);
        crc = crc32_ieee_slicing8_update(crc, out_sm + i, n - i);
    }
    return crc;
}
#endif

inline uint32_t zexp_sm_only_crc32_slice(const uint16_t* src, uint64_t n, uint8_t* out_sm) noexcept {
#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
    if (n >= 64ull && get_cpu_features().has_pclmul) {
        return zexp_sm_only_crc32_pclmul_slice(src, n, out_sm);
    }
#endif
    zexp_sm_only_slice(src, n, out_sm);
    return (n > 0ull) ? crc32_ieee_fast(out_sm, n) : 0u;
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

inline size_t rans_write_sparse_table_buf(uint8_t* out, size_t out_cap, const uint16_t freq[256]) noexcept {
    uint16_t nnz = 0u;
    for (int s = 0; s < 256; ++s) if (freq[s] > 0u) ++nnz;
    const size_t need = 2u + static_cast<size_t>(nnz) * 3u;
    if (!out || need > out_cap) return 0u;
    size_t off = 0u;
    out[off++] = static_cast<uint8_t>(nnz & 0xFFu);
    out[off++] = static_cast<uint8_t>((nnz >> 8) & 0xFFu);
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0u) {
            out[off++] = static_cast<uint8_t>(s);
            out[off++] = static_cast<uint8_t>(freq[s] & 0xFFu);
            out[off++] = static_cast<uint8_t>((freq[s] >> 8) & 0xFFu);
        }
    }
    return off;
}

void rans_write_sparse_table(std::vector<uint8_t>& out, const uint16_t freq[256]) {
    uint8_t buf[770];
    const size_t n = rans_write_sparse_table_buf(buf, sizeof(buf), freq);
    out.insert(out.end(), buf, buf + n);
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
// NXAR v3 Branchless 16-Bit rANS (kRansBits=12, kRansL=2^16, 8-way interleaved)
// ============================================================================
struct RansEncTableV3 {
    uint16_t freq[256] = {};
    uint16_t start[256] = {};
    uint32_t x_max_m1[256] = {};
    uint32_t xmax_xor[256] = {};
    uint32_t rcp_m[256] = {};
    uint32_t enc_pack[256] = {};   // [12:0]=freq, [24:13]=start, [28:25]=l_m1
    uint8_t  rcp_shift[256] = {};
};

struct RansDecTableV3 {
    // Packed slot entry: [7:0] = sym, [19:8] = freq - 1, [31:20] = slot - start[sym]
    uint32_t lut[kRansM] = {};
};

void rans_build_enc_v3(RansEncTableV3& tbl) noexcept {
    constexpr uint32_t kMaxScale = (kRansL_v3 >> kRansBits) << 16; // 1 << 20
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = tbl.freq[s];
        if (f == 0u) {
            tbl.x_max_m1[s] = 0u;
            tbl.xmax_xor[s] = 0x80000000u;
            tbl.rcp_m[s] = 0u;
            tbl.rcp_shift[s] = 0u;
            tbl.enc_pack[s] = 0u;
            continue;
        }
        tbl.x_max_m1[s] = (f >= kRansM) ? 0xFFFFFFFFu : (kMaxScale * f - 1u);
        tbl.xmax_xor[s] = tbl.x_max_m1[s] ^ 0x80000000u;
        uint32_t lm1 = 0u;
        if (f == 1u) {
            tbl.rcp_m[s] = 0u;
            tbl.rcp_shift[s] = 0u;
            lm1 = 0u;
        } else {
            // Exact for ALL x in [0, 2^32 - 1] and f in [2, 4096].
            const uint32_t l = static_cast<uint32_t>(std::bit_width(f - 1u));
            const uint32_t sh = 32u + l;
            tbl.rcp_m[s] = static_cast<uint32_t>(((1ull << sh) + static_cast<uint64_t>(f) - 1ull) / static_cast<uint64_t>(f) - (1ull << 32));
            tbl.rcp_shift[s] = static_cast<uint8_t>(l);
            lm1 = l - 1u;
        }
        tbl.enc_pack[s] = f | (static_cast<uint32_t>(tbl.start[s]) << 13) | (lm1 << 25);
    }
}

bool rans_read_sparse_table_v3(const uint8_t* data, uint64_t len, uint64_t& off, RansDecTableV3& tbl) noexcept {
    if (off > len || len - off < 2u) return false;
    const uint16_t nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    if (nnz == 0u || nnz > 256u || len - off < uint64_t(nnz) * 3u) return false;
    uint16_t freq[256] = {};
    uint32_t sum = 0u;
    for (uint16_t i = 0u; i < nnz; ++i) {
        const uint8_t s = data[off++];
        const uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
        off += 2u;
        if (f == 0u || freq[s] != 0u) return false;
        freq[s] = f;
        sum += f;
    }
    if (sum != kRansM) return false;
    uint32_t acc = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i v_ramp = _mm256_setr_epi32(0 << 20, 1 << 20, 2 << 20, 3 << 20,
                                             4 << 20, 5 << 20, 6 << 20, 7 << 20);
    const __m256i v_step = _mm256_set1_epi32(8 << 20);
#endif
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = freq[s];
        if (f > 0u) {
            const uint32_t base = static_cast<uint32_t>(s) | ((f - 1u) << 8);
            uint32_t b = 0u;
#if defined(NEXUS_NX_AVX2)
            __m256i cur = _mm256_or_si256(_mm256_set1_epi32(static_cast<int>(base)), v_ramp);
            for (; b + 8u <= f; b += 8u) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(tbl.lut + acc + b), cur);
                cur = _mm256_add_epi32(cur, v_step);
            }
#endif
            for (; b < f; ++b) {
                tbl.lut[acc + b] = base | (b << 20);
            }
            acc += f;
        }
    }
    return true;
}

// Sparse (nnz<=128) or dense 12-bit packed (384B, tag=0x8000) frequency table for 4-lane rANS16.
// Exact max encoded length is 2 + 128*3 = 386 bytes (fits safely in uint8_t[392]).
inline uint64_t rans_write_compact_table_4l_buf(uint8_t out[392], const uint16_t freq[256]) noexcept {
    uint16_t nnz = 0u;
    for (int s = 0; s < 256; ++s) if (freq[s] > 0u) ++nnz;
    uint64_t off = 0u;
    if (nnz <= 128u) {
        out[off++] = static_cast<uint8_t>(nnz & 0xFFu);
        out[off++] = static_cast<uint8_t>((nnz >> 8) & 0xFFu);
        for (int s = 0; s < 256; ++s) {
            if (freq[s] > 0u) {
                out[off++] = static_cast<uint8_t>(s);
                out[off++] = static_cast<uint8_t>(freq[s] & 0xFFu);
                out[off++] = static_cast<uint8_t>((freq[s] >> 8) & 0xFFu);
            }
        }
    } else {
        out[off++] = 0x00u;
        out[off++] = 0x80u;
        for (int s = 0; s < 256; s += 2) {
            const uint32_t f0 = freq[s];
            const uint32_t f1 = freq[s + 1];
            out[off++] = static_cast<uint8_t>(f0 & 0xFFu);
            out[off++] = static_cast<uint8_t>(((f0 >> 8) & 0x0Fu) | ((f1 & 0x0Fu) << 4));
            out[off++] = static_cast<uint8_t>((f1 >> 4) & 0xFFu);
        }
    }
    return off;
}

void rans_write_compact_table_4l(std::vector<uint8_t>& out, const uint16_t freq[256]) {
    uint8_t buf[392];
    const uint64_t n = rans_write_compact_table_4l_buf(buf, freq);
    out.insert(out.end(), buf, buf + n);
}

bool rans_read_compact_table_4l(const uint8_t* data, uint64_t len, uint64_t& off, RansDecTableV3& tbl) noexcept {
    if (off > len || len - off < 2u) return false;
    const uint16_t tag_nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    uint16_t freq[256] = {};
    uint32_t sum = 0u;
    if ((tag_nnz & 0x8000u) != 0u) {
        if ((tag_nnz & 0x7FFFu) != 0u || len - off < 384u) return false;
        for (int s = 0; s < 256; s += 2) {
            const uint32_t b0 = data[off++];
            const uint32_t b1 = data[off++];
            const uint32_t b2 = data[off++];
            freq[s] = static_cast<uint16_t>(b0 | ((b1 & 0x0Fu) << 8));
            freq[s + 1] = static_cast<uint16_t>((b1 >> 4) | (b2 << 4));
            sum += static_cast<uint32_t>(freq[s]) + static_cast<uint32_t>(freq[s + 1]);
        }
    } else {
        if (tag_nnz == 0u || tag_nnz > 128u || len - off < uint64_t(tag_nnz) * 3u) return false;
        for (uint16_t i = 0u; i < tag_nnz; ++i) {
            const uint8_t s = data[off++];
            const uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
            off += 2u;
            if (f == 0u || freq[s] != 0u) return false;
            freq[s] = f;
            sum += f;
        }
    }
    if (sum != kRansM) return false;
    uint32_t acc = 0u;
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = freq[s];
        if (f > 0u) {
            const uint32_t base = static_cast<uint32_t>(s) | ((f - 1u) << 8);
            for (uint32_t b = 0u; b < f; ++b) {
                tbl.lut[acc + b] = base | (b << 20);
            }
            acc += f;
        }
    }
    return true;
}

inline void rans_put_v3(uint32_t& x, const RansEncTableV3& tbl, uint8_t sym, uint16_t*& ptr16) noexcept {
    const uint32_t emit = (x > tbl.x_max_m1[sym]) ? 1u : 0u;
    ptr16[-1] = static_cast<uint16_t>(x & 0xFFFFu);
    ptr16 -= emit;
    x >>= (emit << 4);
    const uint32_t f = tbl.freq[sym];
    const uint64_t q = (((static_cast<uint64_t>(x) * static_cast<uint64_t>(tbl.rcp_m[sym])) >> 32) + static_cast<uint64_t>(x)) >> tbl.rcp_shift[sym];
    const uint32_t q32 = static_cast<uint32_t>(q);
    const uint32_t r = x - q32 * f;
    x = (q32 << kRansBits) + r + static_cast<uint32_t>(tbl.start[sym]);
}

inline uint8_t rans_get_v3_fast(uint32_t& x, const RansDecTableV3& tbl, const uint8_t*& ptr) noexcept {
    const uint32_t entry = tbl.lut[x & kRansMask];
    const uint8_t sym = static_cast<uint8_t>(entry & 0xFFu);
    const uint32_t freq = ((entry >> 8) & 0xFFFu) + 1u;
    const uint32_t bias = entry >> 20;
    x = freq * (x >> kRansBits) + bias;
    const uint32_t refill = (x < kRansL_v3) ? 1u : 0u;
    uint16_t word = 0u;
    std::memcpy(&word, ptr, 2u);
    x = refill ? ((x << 16) | static_cast<uint32_t>(word)) : x;
    ptr += (refill << 1);
    return sym;
}

inline uint8_t rans_get_v3_checked(uint32_t& x, const RansDecTableV3& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) noexcept {
    const uint32_t entry = tbl.lut[x & kRansMask];
    const uint8_t sym = static_cast<uint8_t>(entry & 0xFFu);
    const uint32_t freq = ((entry >> 8) & 0xFFFu) + 1u;
    const uint32_t bias = entry >> 20;
    x = freq * (x >> kRansBits) + bias;
    if (x < kRansL_v3) {
        if (static_cast<size_t>(end - ptr) < 2u) { ok = false; return 0u; }
        uint16_t word = 0u;
        std::memcpy(&word, ptr, 2u);
        ptr += 2u;
        x = (x << 16) | static_cast<uint32_t>(word);
    }
    return sym;
}

inline void write_u32_le_ptr(uint8_t* p, uint32_t x) noexcept {
    p[0] = static_cast<uint8_t>(x & 0xFFu);
    p[1] = static_cast<uint8_t>((x >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((x >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((x >> 24) & 0xFFu);
}

inline void write_u64_le_ptr(uint8_t* p, uint64_t x) noexcept {
    write_u32_le_ptr(p, static_cast<uint32_t>(x & 0xFFFFFFFFu));
    write_u32_le_ptr(p + 4u, static_cast<uint32_t>((x >> 32) & 0xFFFFFFFFu));
}

// ============================================================================
// NXAR v4 Compact L1/L2-Hot Split Decode LUT (5 KiB/table, ~45 KiB for 9 tables):
//   sym[slot] = byte symbol (0..255), fs[s] = freq | (start << 16).
//   Exact for 12-bit rANS: 1 <= freq <= 4096, 0 <= start < 4096.
// ============================================================================
struct RansDecTableV4 {
    uint8_t  sym[kRansM] = {};
    uint32_t fs[256] = {};
};

inline bool rans_read_sparse_table_v4(const uint8_t* data, uint64_t len, uint64_t& off, RansDecTableV4& tbl) noexcept {
    if (off > len || len - off < 2u) return false;
    const uint16_t nnz = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
    off += 2u;
    if (nnz == 0u || nnz > 256u || len - off < uint64_t(nnz) * 3u) return false;
    uint16_t freqs[256] = {};
    uint32_t sum = 0u;
    for (uint16_t i = 0u; i < nnz; ++i) {
        const uint8_t s = data[off++];
        const uint16_t f = static_cast<uint16_t>(data[off] | (uint16_t(data[off + 1u]) << 8));
        off += 2u;
        if (f == 0u || f > kRansM || freqs[s] != 0u) return false;
        freqs[s] = f;
        sum += f;
    }
    if (sum != kRansM) return false;
    uint32_t acc = 0u;
    for (int s = 0; s < 256; ++s) {
        const uint32_t f = freqs[s];
        if (f > 0u) {
            tbl.fs[s] = f | (acc << 16);
            std::memset(tbl.sym + acc, static_cast<uint8_t>(s), f);
            acc += f;
        }
    }
    return true;
}

inline uint8_t rans_get_v4_fast(uint32_t& x, const RansDecTableV4& tbl, const uint8_t*& ptr) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t s = tbl.sym[slot];
    const uint32_t packed = tbl.fs[s];
    const uint32_t f = packed & 0xFFFFu;
    const uint32_t st = packed >> 16;
    x = f * (x >> kRansBits) + (slot - st);
    const uint32_t refill = (x < kRansL_v3) ? 1u : 0u;
    uint16_t word = 0u;
    std::memcpy(&word, ptr, 2u);
    x = refill ? ((x << 16) | static_cast<uint32_t>(word)) : x;
    ptr += (refill << 1);
    return s;
}

inline uint8_t rans_get_v4_checked(uint32_t& x, const RansDecTableV4& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t s = tbl.sym[slot];
    const uint32_t packed = tbl.fs[s];
    const uint32_t f = packed & 0xFFFFu;
    const uint32_t st = packed >> 16;
    x = f * (x >> kRansBits) + (slot - st);
    if (x < kRansL_v3) {
        if (static_cast<size_t>(end - ptr) < 2u) { ok = false; return 0u; }
        uint16_t word = 0u;
        std::memcpy(&word, ptr, 2u);
        ptr += 2u;
        x = (x << 16) | static_cast<uint32_t>(word);
    }
    return s;
}

inline uint8_t rans_get_8b_v4_fast(uint32_t& x, const RansDecTableV4& tbl, const uint8_t*& ptr) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t s = tbl.sym[slot];
    const uint32_t packed = tbl.fs[s];
    const uint32_t f = packed & 0xFFFFu;
    const uint32_t st = packed >> 16;
    x = f * (x >> kRansBits) + (slot - st);
    while (x < kRansL) {
        x = (x << 8) | static_cast<uint32_t>(*ptr++);
    }
    return s;
}

inline uint8_t rans_get_8b_v4_checked(uint32_t& x, const RansDecTableV4& tbl, const uint8_t*& ptr, const uint8_t* end, bool& ok) noexcept {
    const uint32_t slot = x & kRansMask;
    const uint8_t s = tbl.sym[slot];
    const uint32_t packed = tbl.fs[s];
    const uint32_t f = packed & 0xFFFFu;
    const uint32_t st = packed >> 16;
    x = f * (x >> kRansBits) + (slot - st);
    while (x < kRansL) {
        if (ptr >= end) { ok = false; return 0u; }
        x = (x << 8) | static_cast<uint32_t>(*ptr++);
    }
    return s;
}

// Encode a single byte stream with compact 1-table 8-lane 8-bit rANS (M=4096, L=2^22).
// Writes [u16 nnz, nnz*(u8 sym, u16 freq_le), 8*u32 init_state, u32 payload_bytes, payload].
// Returns encoded byte count (>0) if strictly smaller than `n`, else 0 (caller uses RAW=0).
uint64_t compact_rans8_encode_stream(
    const uint8_t* src,
    uint64_t n,
    uint8_t* dst,
    uint64_t dst_cap,
    uint8_t* rev_scratch
) noexcept {
    if (n < 64u || !src || !dst || !rev_scratch) return 0u;
    uint64_t counts[256] = {};
    for (uint64_t i = 0u; i < n; ++i) counts[src[i]] += 1u;

    RansEncTable tbl;
    rans_normalize_counts(counts, tbl.freq, tbl.start);
    rans_build_enc_rcp(tbl);

    uint16_t nnz = 0u;
    for (int s = 0; s < 256; ++s) if (tbl.freq[s] > 0u) ++nnz;
    const uint64_t hdr_bytes = 2u + static_cast<uint64_t>(nnz) * 3u + 32u + 4u;
    if (hdr_bytes >= n || hdr_bytes > dst_cap) return 0u;

    // Guard so encoded payload + hdr_bytes < n (strict win over RAW)
    const uint64_t max_payload = std::min<uint64_t>(n - hdr_bytes - 1u, dst_cap - hdr_bytes);
    uint8_t* const end_ptr = rev_scratch + n;
    uint8_t* const guard_ptr = end_ptr - max_payload;
    uint8_t* ptr_rev = end_ptr;

    uint32_t s0 = kRansL, s1 = kRansL, s2 = kRansL, s3 = kRansL;
    uint32_t s4 = kRansL, s5 = kRansL, s6 = kRansL, s7 = kRansL;
    uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};

    uint64_t k = n;
    while (k > 0u && (k & 7u) != 0u) {
        const uint64_t idx = --k;
        if (!rans_put_fast(*lanes[idx & 7u], tbl, src[idx], ptr_rev, guard_ptr)) return 0u;
    }
    for (; k >= 8u; k -= 8u) {
        if (!rans_put_fast(s7, tbl, src[k - 1u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s6, tbl, src[k - 2u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s5, tbl, src[k - 3u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s4, tbl, src[k - 4u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s3, tbl, src[k - 5u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s2, tbl, src[k - 6u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s1, tbl, src[k - 7u], ptr_rev, guard_ptr)) return 0u;
        if (!rans_put_fast(s0, tbl, src[k - 8u], ptr_rev, guard_ptr)) return 0u;
    }

    const uint64_t payload_bytes = static_cast<uint64_t>(end_ptr - ptr_rev);
    const uint64_t total_bytes = hdr_bytes + payload_bytes;
    if (total_bytes >= n || total_bytes > dst_cap || payload_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return 0u;
    }

    uint64_t off = 0u;
    dst[off++] = static_cast<uint8_t>(nnz & 0xFFu);
    dst[off++] = static_cast<uint8_t>((nnz >> 8) & 0xFFu);
    for (int s = 0; s < 256; ++s) {
        if (tbl.freq[s] > 0u) {
            dst[off++] = static_cast<uint8_t>(s);
            dst[off++] = static_cast<uint8_t>(tbl.freq[s] & 0xFFu);
            dst[off++] = static_cast<uint8_t>((tbl.freq[s] >> 8) & 0xFFu);
        }
    }
    const uint32_t st_arr[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
    for (int l = 0; l < 8; ++l) {
        write_u32_le_ptr(dst + off, st_arr[l]);
        off += 4u;
    }
    write_u32_le_ptr(dst + off, static_cast<uint32_t>(payload_bytes));
    off += 4u;
    if (payload_bytes > 0u) std::memcpy(dst + off, ptr_rev, static_cast<size_t>(payload_bytes));
    return total_bytes;
}

bool compact_rans8_decode_stream(
    const uint8_t* src,
    uint64_t src_len,
    uint8_t* dst,
    uint64_t count
) noexcept {
    thread_local RansDecTableV4 tbl;
    uint64_t off = 0u;
    if (!rans_read_sparse_table_v4(src, src_len, off, tbl)) return false;
    if (src_len - off < 36u) return false;
    uint32_t s0 = read_u32_le(src + off + 0u),  s1 = read_u32_le(src + off + 4u);
    uint32_t s2 = read_u32_le(src + off + 8u),  s3 = read_u32_le(src + off + 12u);
    uint32_t s4 = read_u32_le(src + off + 16u), s5 = read_u32_le(src + off + 20u);
    uint32_t s6 = read_u32_le(src + off + 24u), s7 = read_u32_le(src + off + 28u);
    const uint32_t payload_bytes = read_u32_le(src + off + 32u);
    off += 36u;
    if (payload_bytes != src_len - off) return false;

    const uint8_t* ptr = src + off;
    const uint8_t* const end = ptr + payload_bytes;
    uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};

    uint64_t idx = 0u;
    // Fast unguarded path: max 3 refill bytes per symbol * 8 lanes = 24 bytes guard
    for (; idx + 8u <= count && static_cast<size_t>(end - ptr) >= 24u; idx += 8u) {
        dst[idx + 0u] = rans_get_8b_v4_fast(s0, tbl, ptr);
        dst[idx + 1u] = rans_get_8b_v4_fast(s1, tbl, ptr);
        dst[idx + 2u] = rans_get_8b_v4_fast(s2, tbl, ptr);
        dst[idx + 3u] = rans_get_8b_v4_fast(s3, tbl, ptr);
        dst[idx + 4u] = rans_get_8b_v4_fast(s4, tbl, ptr);
        dst[idx + 5u] = rans_get_8b_v4_fast(s5, tbl, ptr);
        dst[idx + 6u] = rans_get_8b_v4_fast(s6, tbl, ptr);
        dst[idx + 7u] = rans_get_8b_v4_fast(s7, tbl, ptr);
    }
    bool ok = true;
    for (; idx < count; ++idx) {
        dst[idx] = rans_get_8b_v4_checked(*lanes[idx & 7u], tbl, ptr, end, ok);
        if (!ok) return false;
    }
    return ptr == end;
}

// ============================================================================
// 16-Lane AVX2 16-Bit rANS (M=4096, L=2^16, 16 KiB single-load LUT in L1D)
// Shared by NXAR v5, NXZC3001 (codec=3), and NXDB3001 (pred_id=3, plane_codec=3)
// ============================================================================
consteval std::array<std::array<int8_t, 16>, 16> make_rans_shuf128() {
    std::array<std::array<int8_t, 16>, 16> tbl{};
    for (uint32_t m = 0u; m < 16u; ++m) {
        int8_t src = 0;
        for (uint32_t l = 0u; l < 4u; ++l) {
            if ((m >> l) & 1u) {
                tbl[m][l * 4u + 0u] = src;
                tbl[m][l * 4u + 1u] = static_cast<int8_t>(src + 1);
                tbl[m][l * 4u + 2u] = -1;
                tbl[m][l * 4u + 3u] = -1;
                src = static_cast<int8_t>(src + 2);
            } else {
                tbl[m][l * 4u + 0u] = -1;
                tbl[m][l * 4u + 1u] = -1;
                tbl[m][l * 4u + 2u] = -1;
                tbl[m][l * 4u + 3u] = -1;
            }
        }
    }
    return tbl;
}

consteval std::array<uint8_t, 16> make_rans_popcnt2() {
    std::array<uint8_t, 16> p{};
    for (uint32_t m = 0u; m < 16u; ++m) {
        uint8_t c = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            if ((m >> b) & 1u) c = static_cast<uint8_t>(c + 2u);
        }
        p[m] = c;
    }
    return p;
}

alignas(16) constexpr std::array<std::array<int8_t, 16>, 16> kRansShuf128 = make_rans_shuf128();
constexpr std::array<uint8_t, 16> kRansPopCnt2 = make_rans_popcnt2();

consteval std::array<std::array<int8_t, 16>, 16> make_rans_enc_shuf128() {
    std::array<std::array<int8_t, 16>, 16> tbl{};
    for (uint32_t m = 0u; m < 16u; ++m) {
        tbl[m].fill(-1);
        uint32_t cnt_bytes = 0u;
        for (uint32_t l = 0u; l < 4u; ++l) {
            if ((m >> l) & 1u) cnt_bytes += 2u;
        }
        int8_t dst = static_cast<int8_t>(8u - cnt_bytes);
        for (uint32_t l = 0u; l < 4u; ++l) {
            if ((m >> l) & 1u) {
                tbl[m][dst + 0] = static_cast<int8_t>(l * 4u + 0u);
                tbl[m][dst + 1] = static_cast<int8_t>(l * 4u + 1u);
                dst = static_cast<int8_t>(dst + 2);
            }
        }
    }
    return tbl;
}

alignas(16) constexpr std::array<std::array<int8_t, 16>, 16> kRansEncShuf128 = make_rans_enc_shuf128();

template <bool Bounded>
inline uint64_t rans16_l16_encode_raw_payload_impl(
    const uint8_t* src,
    uint64_t n,
    const RansEncTableV3& tbl,
    uint16_t* scratch_u16,
    uint64_t scratch_cap_u16,
    uint32_t out_st[16],
    uint16_t** out_ptr16,
    uint64_t max_payload_bytes
) noexcept {
    if (!scratch_u16 || scratch_cap_u16 < n + 64u) return 0u;
    uint16_t* const end16 = scratch_u16 + scratch_cap_u16;
    uint16_t* ptr16 = end16;

    uint32_t st[16];
    for (int l = 0; l < 16; ++l) st[l] = kRansL_v3;

    uint64_t k = n;
    while (k > 0u && (k & 15u) != 0u) {
        const uint64_t idx = --k;
        rans_put_v3(st[idx & 15u], tbl, src[idx], ptr16);
    }

#if defined(NEXUS_NX_AVX2)
    if (k >= 16u) {
        const __m256i v_sign  = _mm256_set1_epi32(static_cast<int>(0x80000000u));
        const __m256i v_one   = _mm256_set1_epi32(1);
        const __m256i v_m1fff = _mm256_set1_epi32(0x1FFF);
        const __m256i v_mfff  = _mm256_set1_epi32(0x0FFF);
        const int32_t* const p_pack = reinterpret_cast<const int32_t*>(tbl.enc_pack);
        const int32_t* const p_rcp  = reinterpret_cast<const int32_t*>(tbl.rcp_m);
        const int32_t* const p_xmx  = reinterpret_cast<const int32_t*>(tbl.xmax_xor);

        __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + 0));
        __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + 8));
        uint8_t* ptr_b = reinterpret_cast<uint8_t*>(ptr16);
        uint8_t* const end_b = reinterpret_cast<uint8_t*>(end16);

        // Dual-accumulator interleaved enc2: overlaps gathers & GM divides for x1/x0
        // while preserving exact x1-then-x0 byte emission order (bit-identical output).
        auto enc2 = [&](__m256i& x_hi, const uint8_t* blk_hi, __m256i& x_lo, const uint8_t* blk_lo) noexcept {
            const __m256i syms1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk_hi)));
            const __m256i syms0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk_lo)));
            const __m256i xmx1  = _mm256_i32gather_epi32(p_xmx, syms1, 4);
            const __m256i xmx0  = _mm256_i32gather_epi32(p_xmx, syms0, 4);
            const __m256i need1 = _mm256_cmpgt_epi32(_mm256_xor_si256(x_hi, v_sign), xmx1);
            const __m256i need0 = _mm256_cmpgt_epi32(_mm256_xor_si256(x_lo, v_sign), xmx0);
            const uint32_t mask1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(need1)));
            const uint32_t mask0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(need0)));

            const uint32_t m1_hi = mask1 >> 4;
            const uint32_t m1_lo = mask1 & 0xFu;
            const __m128i p1_hi = _mm_shuffle_epi8(_mm256_extracti128_si256(x_hi, 1),
                _mm_load_si128(reinterpret_cast<const __m128i*>(kRansEncShuf128[m1_hi].data())));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(ptr_b - 8), p1_hi);
            ptr_b -= kRansPopCnt2[m1_hi];
            const __m128i p1_lo = _mm_shuffle_epi8(_mm256_castsi256_si128(x_hi),
                _mm_load_si128(reinterpret_cast<const __m128i*>(kRansEncShuf128[m1_lo].data())));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(ptr_b - 8), p1_lo);
            ptr_b -= kRansPopCnt2[m1_lo];
            x_hi = _mm256_blendv_epi8(x_hi, _mm256_srli_epi32(x_hi, 16), need1);

            const uint32_t m0_hi = mask0 >> 4;
            const uint32_t m0_lo = mask0 & 0xFu;
            const __m128i p0_hi = _mm_shuffle_epi8(_mm256_extracti128_si256(x_lo, 1),
                _mm_load_si128(reinterpret_cast<const __m128i*>(kRansEncShuf128[m0_hi].data())));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(ptr_b - 8), p0_hi);
            ptr_b -= kRansPopCnt2[m0_hi];
            const __m128i p0_lo = _mm_shuffle_epi8(_mm256_castsi256_si128(x_lo),
                _mm_load_si128(reinterpret_cast<const __m128i*>(kRansEncShuf128[m0_lo].data())));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(ptr_b - 8), p0_lo);
            ptr_b -= kRansPopCnt2[m0_lo];
            x_lo = _mm256_blendv_epi8(x_lo, _mm256_srli_epi32(x_lo, 16), need0);

            // Carry-free Granlund-Montgomery division: exact for all f in [1..4096], x in [0..2^32-1]
            const __m256i pk1 = _mm256_i32gather_epi32(p_pack, syms1, 4);
            const __m256i mp1 = _mm256_i32gather_epi32(p_rcp,  syms1, 4);
            const __m256i pk0 = _mm256_i32gather_epi32(p_pack, syms0, 4);
            const __m256i mp0 = _mm256_i32gather_epi32(p_rcp,  syms0, 4);

            const __m256i f1   = _mm256_and_si256(pk1, v_m1fff);
            const __m256i f0   = _mm256_and_si256(pk0, v_m1fff);
            const __m256i st1  = _mm256_and_si256(_mm256_srli_epi32(pk1, 13), v_mfff);
            const __m256i st0  = _mm256_and_si256(_mm256_srli_epi32(pk0, 13), v_mfff);
            const __m256i lm11 = _mm256_srli_epi32(pk1, 25);
            const __m256i lm10 = _mm256_srli_epi32(pk0, 25);

            const __m256i pe1 = _mm256_srli_epi64(_mm256_mul_epu32(x_hi, mp1), 32);
            const __m256i po1 = _mm256_mul_epu32(_mm256_srli_epi64(x_hi, 32), _mm256_srli_epi64(mp1, 32));
            const __m256i pe0 = _mm256_srli_epi64(_mm256_mul_epu32(x_lo, mp0), 32);
            const __m256i po0 = _mm256_mul_epu32(_mm256_srli_epi64(x_lo, 32), _mm256_srli_epi64(mp0, 32));

            const __m256i tm1 = _mm256_blend_epi32(pe1, po1, 0xAA);
            const __m256i tm0 = _mm256_blend_epi32(pe0, po0, 0xAA);
            const __m256i t1  = _mm256_blendv_epi8(tm1, x_hi, _mm256_cmpeq_epi32(f1, v_one));
            const __m256i t0  = _mm256_blendv_epi8(tm0, x_lo, _mm256_cmpeq_epi32(f0, v_one));

            const __m256i q1 = _mm256_srlv_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_sub_epi32(x_hi, t1), 1), t1), lm11);
            const __m256i q0 = _mm256_srlv_epi32(_mm256_add_epi32(_mm256_srli_epi32(_mm256_sub_epi32(x_lo, t0), 1), t0), lm10);
            const __m256i r1 = _mm256_sub_epi32(x_hi, _mm256_mullo_epi32(q1, f1));
            const __m256i r0 = _mm256_sub_epi32(x_lo, _mm256_mullo_epi32(q0, f0));
            x_hi = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(q1, kRansBits), r1), st1);
            x_lo = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(q0, kRansBits), r0), st0);
        };

        for (; k >= 16u; k -= 16u) {
            const uint8_t* const blk = src + (k - 16u);
            enc2(x1, blk + 8u, x0, blk);
            if constexpr (Bounded) {
                if (static_cast<uint64_t>(end_b - ptr_b) >= max_payload_bytes) {
                    return 0u;
                }
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + 0), x0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + 8), x1);
        ptr16 = reinterpret_cast<uint16_t*>(ptr_b);
    }
#else
    for (; k >= 16u; k -= 16u) {
        const uint8_t* const blk = src + (k - 16u);
        rans_put_v3(st[15], tbl, blk[15], ptr16);
        rans_put_v3(st[14], tbl, blk[14], ptr16);
        rans_put_v3(st[13], tbl, blk[13], ptr16);
        rans_put_v3(st[12], tbl, blk[12], ptr16);
        rans_put_v3(st[11], tbl, blk[11], ptr16);
        rans_put_v3(st[10], tbl, blk[10], ptr16);
        rans_put_v3(st[9],  tbl, blk[9],  ptr16);
        rans_put_v3(st[8],  tbl, blk[8],  ptr16);
        rans_put_v3(st[7],  tbl, blk[7],  ptr16);
        rans_put_v3(st[6],  tbl, blk[6],  ptr16);
        rans_put_v3(st[5],  tbl, blk[5],  ptr16);
        rans_put_v3(st[4],  tbl, blk[4],  ptr16);
        rans_put_v3(st[3],  tbl, blk[3],  ptr16);
        rans_put_v3(st[2],  tbl, blk[2],  ptr16);
        rans_put_v3(st[1],  tbl, blk[1],  ptr16);
        rans_put_v3(st[0],  tbl, blk[0],  ptr16);
        if constexpr (Bounded) {
            if (static_cast<uint64_t>(end16 - ptr16) * 2u >= max_payload_bytes) {
                return 0u;
            }
        }
    }
#endif
    const uint64_t payload_bytes = static_cast<uint64_t>(end16 - ptr16) * 2u;
    if constexpr (Bounded) {
        if (payload_bytes >= max_payload_bytes) return 0u;
    }
    for (int l = 0; l < 16; ++l) out_st[l] = st[l];
    *out_ptr16 = ptr16;
    return payload_bytes;
}

inline uint64_t rans16_l16_encode_raw_payload(
    const uint8_t* src,
    uint64_t n,
    const RansEncTableV3& tbl,
    uint16_t* scratch_u16,
    uint64_t scratch_cap_u16,
    uint32_t out_st[16],
    uint16_t** out_ptr16,
    uint64_t max_payload_bytes
) noexcept {
    if (max_payload_bytes > 0u) {
        return rans16_l16_encode_raw_payload_impl<true>(
            src, n, tbl, scratch_u16, scratch_cap_u16, out_st, out_ptr16, max_payload_bytes);
    }
    return rans16_l16_encode_raw_payload_impl<false>(
        src, n, tbl, scratch_u16, scratch_cap_u16, out_st, out_ptr16, 0u);
}

// 4-lane rANS16 stream codec (self-describing: u32 uncomp_len + sparse/dense-12b table + 4*u32 st + u32 pay_len + pay)
inline uint64_t compact_rans16_4l_encode_stream(
    const uint8_t* src,
    uint64_t n,
    uint8_t* dst,
    uint64_t dst_cap,
    uint16_t* scratch_u16,
    uint64_t scratch_cap_u16
) noexcept {
    if (n < 64u || n > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
        !src || !dst || !scratch_u16 || scratch_cap_u16 < n + 64u) {
        return 0u;
    }
    uint64_t counts[256] = {};
    for (uint64_t i = 0u; i < n; ++i) counts[src[i]] += 1u;

    RansEncTableV3 tbl;
    rans_normalize_counts(counts, tbl.freq, tbl.start);
    rans_build_enc_v3(tbl);

    uint8_t tbl_bytes[392];
    const uint64_t tbl_len = rans_write_compact_table_4l_buf(tbl_bytes, tbl.freq);

    const uint64_t hdr_bytes = 4u + tbl_len + 16u + 4u;
    if (hdr_bytes >= n || hdr_bytes > dst_cap) return 0u;

    const uint64_t max_payload = std::min<uint64_t>(n - hdr_bytes, dst_cap - hdr_bytes);
    uint16_t* const end16 = scratch_u16 + scratch_cap_u16;
    uint16_t* ptr16 = end16;
    uint32_t st[4] = {kRansL_v3, kRansL_v3, kRansL_v3, kRansL_v3};

    uint64_t k = n;
    while (k > 0u && (k & 3u) != 0u) {
        const uint64_t idx = --k;
        rans_put_v3(st[idx & 3u], tbl, src[idx], ptr16);
    }
    for (; k >= 4u; k -= 4u) {
        rans_put_v3(st[3], tbl, src[k - 1u], ptr16);
        rans_put_v3(st[2], tbl, src[k - 2u], ptr16);
        rans_put_v3(st[1], tbl, src[k - 3u], ptr16);
        rans_put_v3(st[0], tbl, src[k - 4u], ptr16);
        if (static_cast<uint64_t>(end16 - ptr16) * 2u >= max_payload) return 0u;
    }
    const uint64_t payload_bytes = static_cast<uint64_t>(end16 - ptr16) * 2u;
    const uint64_t total_bytes = hdr_bytes + payload_bytes;
    if (total_bytes >= n || total_bytes > dst_cap ||
        payload_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return 0u;
    }

    uint64_t off = 0u;
    write_u32_le_ptr(dst + off, static_cast<uint32_t>(n)); off += 4u;
    std::memcpy(dst + off, tbl_bytes, static_cast<size_t>(tbl_len));
    off += tbl_len;
    for (int l = 0; l < 4; ++l) { write_u32_le_ptr(dst + off, st[l]); off += 4u; }
    write_u32_le_ptr(dst + off, static_cast<uint32_t>(payload_bytes)); off += 4u;
    if (payload_bytes > 0u) std::memcpy(dst + off, ptr16, static_cast<size_t>(payload_bytes));
    return off + payload_bytes;
}

inline bool compact_rans16_4l_decode_stream(
    const uint8_t* src,
    uint64_t src_len,
    uint8_t* dst,
    uint64_t expected_len
) noexcept {
    if (!src || src_len < 26u) return false;
    const uint32_t uncomp_len = read_u32_le(src);
    if (static_cast<uint64_t>(uncomp_len) != expected_len) return false;
    alignas(64) thread_local RansDecTableV3 tbl;
    thread_local uint8_t tl_hdr_bytes[386];
    thread_local uint16_t tl_hdr_len = 0u;
    thread_local uint64_t tl_hdr_hash = 0ull;
    uint64_t off = 4u;
    if (src_len - off < 2u) return false;
    const uint16_t tag_nnz = static_cast<uint16_t>(src[off] | (uint16_t(src[off + 1u]) << 8));
    uint64_t tbl_hdr_len = 0u;
    if ((tag_nnz & 0x8000u) != 0u) {
        if ((tag_nnz & 0x7FFFu) != 0u) return false;
        tbl_hdr_len = 2ull + 384ull;
    } else {
        if (tag_nnz == 0u || tag_nnz > 128u) return false;
        tbl_hdr_len = 2ull + static_cast<uint64_t>(tag_nnz) * 3ull;
    }
    if (tbl_hdr_len > src_len - off) return false;
    const uint64_t tbl_hash = hash_bytes_u64(src + off, tbl_hdr_len);
    if (tl_hdr_len == tbl_hdr_len && tl_hdr_hash == tbl_hash &&
        std::memcmp(tl_hdr_bytes, src + off, static_cast<size_t>(tbl_hdr_len)) == 0) {
        off += tbl_hdr_len;
    } else {
        const uint64_t start_off = off;
        if (!rans_read_compact_table_4l(src, src_len, off, tbl) || (off - start_off) != tbl_hdr_len) return false;
        tl_hdr_len = static_cast<uint16_t>(tbl_hdr_len);
        tl_hdr_hash = tbl_hash;
        std::memcpy(tl_hdr_bytes, src + start_off, static_cast<size_t>(tbl_hdr_len));
    }
    if (src_len - off < 20u) return false;
    uint32_t st[4];
    for (int l = 0; l < 4; ++l) { st[l] = read_u32_le(src + off); off += 4u; }
    const uint32_t payload_bytes = read_u32_le(src + off); off += 4u;
    if ((payload_bytes & 1u) != 0u || payload_bytes != src_len - off) return false;
    if (payload_bytes == 0u && ((tbl.lut[0] >> 8) & 0xFFFu) == kRansM - 1u) {
        std::memset(dst, static_cast<uint8_t>(tbl.lut[0] & 0xFFu), static_cast<size_t>(expected_len));
        return true;
    }
    const uint8_t* ptr = src + off;
    const uint8_t* const end = ptr + payload_bytes;
    uint64_t idx = 0u;
    for (; idx + 4u <= expected_len && static_cast<size_t>(end - ptr) >= 8u; idx += 4u) {
        const uint32_t x0 = st[0], x1 = st[1], x2 = st[2], x3 = st[3];
        const uint32_t e0 = tbl.lut[x0 & kRansMask];
        const uint32_t e1 = tbl.lut[x1 & kRansMask];
        const uint32_t e2 = tbl.lut[x2 & kRansMask];
        const uint32_t e3 = tbl.lut[x3 & kRansMask];
        dst[idx + 0u] = static_cast<uint8_t>(e0 & 0xFFu);
        dst[idx + 1u] = static_cast<uint8_t>(e1 & 0xFFu);
        dst[idx + 2u] = static_cast<uint8_t>(e2 & 0xFFu);
        dst[idx + 3u] = static_cast<uint8_t>(e3 & 0xFFu);
        uint32_t y0 = (((e0 >> 8) & 0xFFFu) + 1u) * (x0 >> kRansBits) + (e0 >> 20);
        uint32_t y1 = (((e1 >> 8) & 0xFFFu) + 1u) * (x1 >> kRansBits) + (e1 >> 20);
        uint32_t y2 = (((e2 >> 8) & 0xFFFu) + 1u) * (x2 >> kRansBits) + (e2 >> 20);
        uint32_t y3 = (((e3 >> 8) & 0xFFFu) + 1u) * (x3 >> kRansBits) + (e3 >> 20);
        uint64_t words = 0ull;
        std::memcpy(&words, ptr, 8u);
        const uint32_t r0 = (y0 < kRansL_v3) ? 1u : 0u;
        y0 = r0 ? ((y0 << 16) | static_cast<uint32_t>(words & 0xFFFFu)) : y0;
        words >>= (r0 << 4);
        const uint32_t r1 = (y1 < kRansL_v3) ? 1u : 0u;
        y1 = r1 ? ((y1 << 16) | static_cast<uint32_t>(words & 0xFFFFu)) : y1;
        words >>= (r1 << 4);
        const uint32_t r2 = (y2 < kRansL_v3) ? 1u : 0u;
        y2 = r2 ? ((y2 << 16) | static_cast<uint32_t>(words & 0xFFFFu)) : y2;
        words >>= (r2 << 4);
        const uint32_t r3 = (y3 < kRansL_v3) ? 1u : 0u;
        y3 = r3 ? ((y3 << 16) | static_cast<uint32_t>(words & 0xFFFFu)) : y3;
        ptr += (r0 + r1 + r2 + r3) << 1;
        st[0] = y0; st[1] = y1; st[2] = y2; st[3] = y3;
    }
    bool ok = true;
    for (; idx < expected_len; ++idx) {
        dst[idx] = rans_get_v3_checked(st[idx & 3u], tbl, ptr, end, ok);
        if (!ok) return false;
    }
    return ptr == end;
}

inline uint64_t compact_rans16_encode_stream(
    const uint8_t* src,
    uint64_t n,
    uint8_t* dst,
    uint64_t dst_cap,
    uint16_t* scratch_u16,
    uint64_t scratch_cap_u16
) noexcept {
    if (n < 64u || !src || !dst || !scratch_u16) return 0u;
    uint64_t counts[256] = {};
    for (uint64_t i = 0u; i < n; ++i) counts[src[i]] += 1u;

    RansEncTableV3 tbl;
    rans_normalize_counts(counts, tbl.freq, tbl.start);
    rans_build_enc_v3(tbl);

    uint16_t nnz = 0u;
    for (int s = 0; s < 256; ++s) if (tbl.freq[s] > 0u) ++nnz;
    // Header: u16 nnz + nnz*3B table + 16*u32 init_state (64B) + u32 payload_bytes (4B)
    const uint64_t hdr_bytes = 2u + static_cast<uint64_t>(nnz) * 3u + 64u + 4u;
    if (hdr_bytes >= n || hdr_bytes > dst_cap) return 0u;

    const uint64_t max_payload = std::min<uint64_t>(n - hdr_bytes, dst_cap - hdr_bytes);
    uint32_t st[16];
    uint16_t* ptr16 = nullptr;
    const uint64_t payload_bytes = rans16_l16_encode_raw_payload(
        src, n, tbl, scratch_u16, scratch_cap_u16, st, &ptr16, max_payload);
    if (ptr16 == nullptr || hdr_bytes + payload_bytes >= n || hdr_bytes + payload_bytes > dst_cap ||
        payload_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return 0u;
    }

    uint64_t off = 0u;
    dst[off++] = static_cast<uint8_t>(nnz & 0xFFu);
    dst[off++] = static_cast<uint8_t>((nnz >> 8) & 0xFFu);
    for (int s = 0; s < 256; ++s) {
        if (tbl.freq[s] > 0u) {
            dst[off++] = static_cast<uint8_t>(s);
            dst[off++] = static_cast<uint8_t>(tbl.freq[s] & 0xFFu);
            dst[off++] = static_cast<uint8_t>((tbl.freq[s] >> 8) & 0xFFu);
        }
    }
    for (int l = 0; l < 16; ++l) {
        write_u32_le_ptr(dst + off, st[l]);
        off += 4u;
    }
    write_u32_le_ptr(dst + off, static_cast<uint32_t>(payload_bytes));
    off += 4u;
    if (payload_bytes > 0u) std::memcpy(dst + off, ptr16, static_cast<size_t>(payload_bytes));
    return off + payload_bytes;
}

#if defined(NEXUS_NX_AVX2)
inline __m256i rans16_step_avx2(__m256i& x, const int32_t* lut_i32, const uint8_t*& ptr) noexcept {
    const __m256i v_mask = _mm256_set1_epi32(static_cast<int>(kRansMask));
    const __m256i v_ff   = _mm256_set1_epi32(0xFF);
    const __m256i v_fff  = _mm256_set1_epi32(0xFFF);
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_zero = _mm256_setzero_si256();

    const __m256i slot = _mm256_and_si256(x, v_mask);
    const __m256i ent  = _mm256_i32gather_epi32(lut_i32, slot, 4);
    const __m256i sym  = _mm256_and_si256(ent, v_ff);
    const __m256i freq = _mm256_add_epi32(_mm256_and_si256(_mm256_srli_epi32(ent, 8), v_fff), v_one);
    const __m256i bias = _mm256_srli_epi32(ent, 20);
    x = _mm256_add_epi32(_mm256_mullo_epi32(freq, _mm256_srli_epi32(x, kRansBits)), bias);

    // Unsigned check x < 65536 (safe for all uint32 x in [0, 0xFFFFFFFF])
    const __m256i need = _mm256_cmpeq_epi32(_mm256_srli_epi32(x, 16), v_zero);
    const uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(need)));
    const uint32_t m_lo = mask & 0xFu;
    const uint32_t m_hi = mask >> 4;
    const __m128i raw_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
    ptr += kRansPopCnt2[m_lo];
    const __m128i raw_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr));
    ptr += kRansPopCnt2[m_hi];
    const __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(raw_lo), raw_hi, 1);
    const __m256i shf = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kRansShuf128[m_lo].data()))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(kRansShuf128[m_hi].data())), 1);
    const __m256i words = _mm256_shuffle_epi8(raw, shf);
    const __m256i refilled = _mm256_or_si256(_mm256_slli_epi32(x, 16), words);
    x = _mm256_blendv_epi8(x, refilled, need);
    return sym;
}
#endif

#if defined(NEXUS_NX_AVX2)
// Breaks ex0 -> ptr -> ex1 serial dependency: issues both gathers, both muls, both cmpeqs & movemasks first.
inline void rans16_step2_avx2(
    __m256i& x0, __m256i& x1,
    const int32_t* lut_i32,
    const uint8_t*& ptr,
    __m256i& s0, __m256i& s1
) noexcept {
    const __m256i v_mask = _mm256_set1_epi32(static_cast<int>(kRansMask));
    const __m256i v_ff   = _mm256_set1_epi32(0xFF);
    const __m256i v_fff  = _mm256_set1_epi32(0xFFF);
    const __m256i v_one  = _mm256_set1_epi32(1);
    const __m256i v_zero = _mm256_setzero_si256();

    const __m256i slot0 = _mm256_and_si256(x0, v_mask);
    const __m256i slot1 = _mm256_and_si256(x1, v_mask);
    const __m256i ent0  = _mm256_i32gather_epi32(lut_i32, slot0, 4);
    const __m256i ent1  = _mm256_i32gather_epi32(lut_i32, slot1, 4);

    s0 = _mm256_and_si256(ent0, v_ff);
    s1 = _mm256_and_si256(ent1, v_ff);
    const __m256i f0 = _mm256_add_epi32(_mm256_and_si256(_mm256_srli_epi32(ent0, 8), v_fff), v_one);
    const __m256i f1 = _mm256_add_epi32(_mm256_and_si256(_mm256_srli_epi32(ent1, 8), v_fff), v_one);
    const __m256i b0 = _mm256_srli_epi32(ent0, 20);
    const __m256i b1 = _mm256_srli_epi32(ent1, 20);
    x0 = _mm256_add_epi32(_mm256_mullo_epi32(f0, _mm256_srli_epi32(x0, kRansBits)), b0);
    x1 = _mm256_add_epi32(_mm256_mullo_epi32(f1, _mm256_srli_epi32(x1, kRansBits)), b1);

    const __m256i need0 = _mm256_cmpeq_epi32(_mm256_srli_epi32(x0, 16), v_zero);
    const __m256i need1 = _mm256_cmpeq_epi32(_mm256_srli_epi32(x1, 16), v_zero);
    const uint32_t mask0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(need0)));
    const uint32_t mask1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(need1)));

    const uint32_t m0l = mask0 & 0xFu, m0h = mask0 >> 4;
    const uint32_t m1l = mask1 & 0xFu, m1h = mask1 >> 4;
    const __m128i r0l = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr)); ptr += kRansPopCnt2[m0l];
    const __m128i r0h = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr)); ptr += kRansPopCnt2[m0h];
    const __m128i r1l = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr)); ptr += kRansPopCnt2[m1l];
    const __m128i r1h = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ptr)); ptr += kRansPopCnt2[m1h];

    const __m256i raw0 = _mm256_inserti128_si256(_mm256_castsi128_si256(r0l), r0h, 1);
    const __m256i shf0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kRansShuf128[m0l].data()))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(kRansShuf128[m0h].data())), 1);
    const __m256i w0 = _mm256_shuffle_epi8(raw0, shf0);
    x0 = _mm256_blendv_epi8(x0, _mm256_or_si256(_mm256_slli_epi32(x0, 16), w0), need0);

    const __m256i raw1 = _mm256_inserti128_si256(_mm256_castsi128_si256(r1l), r1h, 1);
    const __m256i shf1 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kRansShuf128[m1l].data()))),
        _mm_load_si128(reinterpret_cast<const __m128i*>(kRansShuf128[m1h].data())), 1);
    const __m256i w1 = _mm256_shuffle_epi8(raw1, shf1);
    x1 = _mm256_blendv_epi8(x1, _mm256_or_si256(_mm256_slli_epi32(x1, 16), w1), need1);
}
#endif

inline bool rans16_l16_decode_raw(
    const RansDecTableV3& tbl,
    const uint32_t init_st[16],
    const uint8_t* ptr,
    uint64_t payload_len,
    uint8_t* dst,
    uint64_t count
) noexcept {
    if ((payload_len & 1u) != 0u) return false;
    if (payload_len == 0u && ((tbl.lut[0] >> 8) & 0xFFFu) == kRansM - 1u) {
        std::memset(dst, static_cast<uint8_t>(tbl.lut[0] & 0xFFu), static_cast<size_t>(count));
        return true;
    }
    const uint8_t* const end = ptr + payload_len;
    uint32_t st[16];
    for (int l = 0; l < 16; ++l) st[l] = init_st[l];
    uint64_t idx = 0u;

#if defined(NEXUS_NX_AVX2)
    __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + 0));
    __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(st + 8));
    const int32_t* const lut_i32 = reinterpret_cast<const int32_t*>(tbl.lut);
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_b = static_cast<uint64_t>(end - ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_b);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            __m256i s0, s1;
            rans16_step2_avx2(x0, x1, lut_i32, ptr, s0, s1);
            const __m256i p16 = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(s0, s1), _MM_SHUFFLE(3, 1, 2, 0));
            const __m256i p8 = _mm256_permute4x64_epi64(
                _mm256_packus_epi16(p16, p16), _MM_SHUFFLE(3, 1, 2, 0));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + idx), _mm256_castsi256_si128(p8));
            idx += 16u;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + 0), x0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(st + 8), x1);
#else
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_b = static_cast<uint64_t>(end - ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_b);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            for (int l = 0; l < 16; ++l) {
                dst[idx + static_cast<uint64_t>(l)] = rans_get_v3_fast(st[l], tbl, ptr);
            }
            idx += 16u;
        }
    }
#endif
    bool ok = true;
    for (; idx < count; ++idx) {
        dst[idx] = rans_get_v3_checked(st[idx & 15u], tbl, ptr, end, ok);
        if (!ok) return false;
    }
    return ptr == end;
}

inline bool rans16_fused_zexp_decode(
    const RansDecTableV3& exp_tbl,
    const uint32_t exp_init[16],
    const uint8_t* exp_ptr,
    uint64_t exp_len,
    const RansDecTableV3& sm_tbl,
    const uint32_t sm_init[16],
    const uint8_t* sm_ptr,
    uint64_t sm_len,
    uint16_t* dst_bf16,
    uint64_t count
) noexcept {
    if ((exp_len & 1u) != 0u || (sm_len & 1u) != 0u) return false;
    if (exp_len == 0u && sm_len == 0u &&
        ((exp_tbl.lut[0] >> 8) & 0xFFFu) == kRansM - 1u &&
        ((sm_tbl.lut[0] >> 8) & 0xFFFu) == kRansM - 1u) {
        const uint16_t e = static_cast<uint16_t>(exp_tbl.lut[0] & 0xFFu);
        const uint16_t sm = static_cast<uint16_t>(sm_tbl.lut[0] & 0xFFu);
        const uint16_t v = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
        std::fill_n(dst_bf16, static_cast<size_t>(count), v);
        return true;
    }
    const uint8_t* const exp_end = exp_ptr + exp_len;
    const uint8_t* const sm_end = sm_ptr + sm_len;
    uint32_t est[16], sst[16];
    for (int l = 0; l < 16; ++l) { est[l] = exp_init[l]; sst[l] = sm_init[l]; }
    uint64_t idx = 0u;

#if defined(NEXUS_NX_AVX2)
    __m256i ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
    __m256i ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
    __m256i sx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sst + 0));
    __m256i sx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sst + 8));
    const int32_t* const e_lut = reinterpret_cast<const int32_t*>(exp_tbl.lut);
    const int32_t* const s_lut = reinterpret_cast<const int32_t*>(sm_tbl.lut);
    const __m256i v_80 = _mm256_set1_epi32(0x80);
    const __m256i v_7f = _mm256_set1_epi32(0x7F);
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_e = static_cast<uint64_t>(exp_end - exp_ptr) >> 5;
        const uint64_t rem_s = static_cast<uint64_t>(sm_end - sm_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, std::min(rem_e, rem_s));
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            __m256i e0, e1, m0, m1;
            rans16_step2_avx2(ex0, ex1, e_lut, exp_ptr, e0, e1);
            rans16_step2_avx2(sx0, sx1, s_lut, sm_ptr, m0, m1);
            const __m256i bf0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                _mm256_slli_epi32(e0, 7)),
                _mm256_and_si256(m0, v_7f));
            const __m256i bf1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                _mm256_slli_epi32(e1, 7)),
                _mm256_and_si256(m1, v_7f));
            const __m256i packed = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(bf0, bf1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx), packed);
            idx += 16u;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sst + 0), sx0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sst + 8), sx1);
#else
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_e = static_cast<uint64_t>(exp_end - exp_ptr) >> 5;
        const uint64_t rem_s = static_cast<uint64_t>(sm_end - sm_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, std::min(rem_e, rem_s));
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            uint8_t eb[16], sb[16];
            for (int l = 0; l < 16; ++l) eb[l] = rans_get_v3_fast(est[l], exp_tbl, exp_ptr);
            for (int l = 0; l < 16; ++l) sb[l] = rans_get_v3_fast(sst[l], sm_tbl, sm_ptr);
            for (int l = 0; l < 16; ++l) {
                const uint16_t e = eb[l];
                const uint16_t sm = sb[l];
                dst_bf16[idx + static_cast<uint64_t>(l)] =
                    static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            }
            idx += 16u;
        }
    }
#endif
    bool ok = true;
    for (; idx < count; ++idx) {
        const uint32_t lane = static_cast<uint32_t>(idx & 15u);
        const uint16_t e = rans_get_v3_checked(est[lane], exp_tbl, exp_ptr, exp_end, ok);
        if (!ok) return false;
        const uint16_t sm = rans_get_v3_checked(sst[lane], sm_tbl, sm_ptr, sm_end, ok);
        if (!ok) return false;
        dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    return (exp_ptr == exp_end) && (sm_ptr == sm_end);
}

inline bool rans16_fused_zexp_decode_raw_sm(
    const RansDecTableV3& exp_tbl,
    const uint32_t exp_init[16],
    const uint8_t* exp_ptr,
    uint64_t exp_len,
    const uint8_t* sm_raw,
    uint16_t* dst_bf16,
    uint64_t count
) noexcept {
    if ((exp_len & 1u) != 0u) return false;
    const uint8_t* const exp_end = exp_ptr + exp_len;
    uint32_t est[16];
    for (int l = 0; l < 16; ++l) est[l] = exp_init[l];
    uint64_t idx = 0u;

#if defined(NEXUS_NX_AVX2)
    __m256i ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
    __m256i ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
    const int32_t* const e_lut = reinterpret_cast<const int32_t*>(exp_tbl.lut);
    const __m256i v_80 = _mm256_set1_epi32(0x80);
    const __m256i v_7f = _mm256_set1_epi32(0x7F);
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_e = static_cast<uint64_t>(exp_end - exp_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_e);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            __m256i e0, e1;
            rans16_step2_avx2(ex0, ex1, e_lut, exp_ptr, e0, e1);
            const __m128i sm16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_raw + idx));
            const __m256i m0 = _mm256_cvtepu8_epi32(sm16);
            const __m256i m1 = _mm256_cvtepu8_epi32(_mm_srli_si128(sm16, 8));
            const __m256i bf0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                _mm256_slli_epi32(e0, 7)),
                _mm256_and_si256(m0, v_7f));
            const __m256i bf1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                _mm256_slli_epi32(e1, 7)),
                _mm256_and_si256(m1, v_7f));
            const __m256i packed = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(bf0, bf1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx), packed);
            idx += 16u;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
#else
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_e = static_cast<uint64_t>(exp_end - exp_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_e);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            for (int l = 0; l < 16; ++l) {
                const uint16_t e = rans_get_v3_fast(est[l], exp_tbl, exp_ptr);
                const uint16_t sm = sm_raw[idx + static_cast<uint64_t>(l)];
                dst_bf16[idx + static_cast<uint64_t>(l)] =
                    static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            }
            idx += 16u;
        }
    }
#endif
    bool ok = true;
    for (; idx < count; ++idx) {
        const uint16_t e = rans_get_v3_checked(est[idx & 15u], exp_tbl, exp_ptr, exp_end, ok);
        if (!ok) return false;
        const uint16_t sm = sm_raw[idx];
        dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    return exp_ptr == exp_end;
}

inline bool rans16_fused_zexp_decode_raw_exp(
    const uint8_t* exp_raw,
    const RansDecTableV3& sm_tbl,
    const uint32_t sm_init[16],
    const uint8_t* sm_ptr,
    uint64_t sm_len,
    uint16_t* dst_bf16,
    uint64_t count
) noexcept {
    if ((sm_len & 1u) != 0u) return false;
    const uint8_t* const sm_end = sm_ptr + sm_len;
    uint32_t sst[16];
    for (int l = 0; l < 16; ++l) sst[l] = sm_init[l];
    uint64_t idx = 0u;

#if defined(NEXUS_NX_AVX2)
    __m256i sx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sst + 0));
    __m256i sx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sst + 8));
    const int32_t* const s_lut = reinterpret_cast<const int32_t*>(sm_tbl.lut);
    const __m256i v_80 = _mm256_set1_epi32(0x80);
    const __m256i v_7f = _mm256_set1_epi32(0x7F);
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_s = static_cast<uint64_t>(sm_end - sm_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_s);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            const __m128i e16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(exp_raw + idx));
            const __m256i e0 = _mm256_cvtepu8_epi32(e16);
            const __m256i e1 = _mm256_cvtepu8_epi32(_mm_srli_si128(e16, 8));
            __m256i m0, m1;
            rans16_step2_avx2(sx0, sx1, s_lut, sm_ptr, m0, m1);
            const __m256i bf0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                _mm256_slli_epi32(e0, 7)),
                _mm256_and_si256(m0, v_7f));
            const __m256i bf1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                _mm256_slli_epi32(e1, 7)),
                _mm256_and_si256(m1, v_7f));
            const __m256i packed = _mm256_permute4x64_epi64(
                _mm256_packus_epi32(bf0, bf1), _MM_SHUFFLE(3, 1, 2, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_bf16 + idx), packed);
            idx += 16u;
        }
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sst + 0), sx0);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(sst + 8), sx1);
#else
    for (;;) {
        const uint64_t rem_el = (count - idx) >> 4;
        const uint64_t rem_s = static_cast<uint64_t>(sm_end - sm_ptr) >> 5;
        const uint64_t safe_iters = std::min(rem_el, rem_s);
        if (safe_iters == 0u) break;
        for (uint64_t it = 0u; it < safe_iters; ++it) {
            for (int l = 0; l < 16; ++l) {
                const uint16_t e = exp_raw[idx + static_cast<uint64_t>(l)];
                const uint16_t sm = rans_get_v3_fast(sst[l], sm_tbl, sm_ptr);
                dst_bf16[idx + static_cast<uint64_t>(l)] =
                    static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
            }
            idx += 16u;
        }
    }
#endif
    bool ok = true;
    for (; idx < count; ++idx) {
        const uint16_t e = exp_raw[idx];
        const uint16_t sm = rans_get_v3_checked(sst[idx & 15u], sm_tbl, sm_ptr, sm_end, ok);
        if (!ok) return false;
        dst_bf16[idx] = static_cast<uint16_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu));
    }
    return sm_ptr == sm_end;
}

inline bool compact_rans16_decode_stream(
    const uint8_t* src,
    uint64_t src_len,
    uint8_t* dst,
    uint64_t count
) noexcept {
    thread_local RansDecTableV3 tbl;
    uint64_t off = 0u;
    if (!rans_read_sparse_table_v3(src, src_len, off, tbl)) return false;
    if (src_len - off < 68u) return false;
    uint32_t st[16];
    for (int l = 0; l < 16; ++l) { st[l] = read_u32_le(src + off); off += 4u; }
    const uint32_t payload_bytes = read_u32_le(src + off);
    off += 4u;
    if (payload_bytes != src_len - off) return false;
    return rans16_l16_decode_raw(tbl, st, src + off, payload_bytes, dst, count);
}

inline float fast_entropy_bytes(const uint8_t* src, uint64_t len) noexcept {
    if (len == 0u) return 0.0f;
    uint32_t hist[256] = {};
    // Exact histogram up to 64 KiB; odd stride above 64 KiB avoids power-of-2 tensor aliasing.
    const uint64_t step = (len > 65536u) ? ((len / 8192u) | 1ull) : 1u;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < len; i += step) {
        hist[src[i]] += 1u;
        ++total;
    }
    const double inv_t = 1.0 / static_cast<double>(total);
    double ent = 0.0;
    for (int c = 0; c < 256; ++c) {
        if (hist[c] == 0u) continue;
        const double p = static_cast<double>(hist[c]) * inv_t;
        ent -= p * std::log2(p);
    }
    return static_cast<float>(std::max(0.0, ent));
}

// ============================================================================
// Sorting Networks (n <= 8) + Insertion Sort + Direct Out-of-Place Radix
// (Zero memcpy, zero cycle-chasing!)
// ============================================================================
inline void cswap_u64(uint64_t& a, uint64_t& b) noexcept {
    const uint64_t lo = (a < b) ? a : b;
    const uint64_t hi = (a < b) ? b : a;
    a = lo;
    b = hi;
}

inline void sort_small_u64(uint64_t* a, uint64_t n) noexcept {
    switch (n) {
        case 0:
        case 1:
            return;
        case 2:
            cswap_u64(a[0], a[1]);
            return;
        case 3:
            cswap_u64(a[1], a[2]); cswap_u64(a[0], a[2]); cswap_u64(a[0], a[1]);
            return;
        case 4:
            cswap_u64(a[0], a[1]); cswap_u64(a[2], a[3]);
            cswap_u64(a[0], a[2]); cswap_u64(a[1], a[3]);
            cswap_u64(a[1], a[2]);
            return;
        case 5:
            cswap_u64(a[0], a[1]); cswap_u64(a[3], a[4]); cswap_u64(a[2], a[4]);
            cswap_u64(a[2], a[3]); cswap_u64(a[0], a[3]); cswap_u64(a[0], a[2]);
            cswap_u64(a[1], a[4]); cswap_u64(a[1], a[3]); cswap_u64(a[1], a[2]);
            return;
        case 6:
            cswap_u64(a[1], a[2]); cswap_u64(a[0], a[2]); cswap_u64(a[0], a[1]);
            cswap_u64(a[4], a[5]); cswap_u64(a[3], a[5]); cswap_u64(a[3], a[4]);
            cswap_u64(a[0], a[3]); cswap_u64(a[1], a[4]); cswap_u64(a[2], a[5]);
            cswap_u64(a[2], a[4]); cswap_u64(a[1], a[3]); cswap_u64(a[2], a[3]);
            return;
        case 7:
            cswap_u64(a[1], a[2]); cswap_u64(a[0], a[2]); cswap_u64(a[0], a[1]);
            cswap_u64(a[3], a[4]); cswap_u64(a[5], a[6]); cswap_u64(a[3], a[5]);
            cswap_u64(a[4], a[6]); cswap_u64(a[4], a[5]); cswap_u64(a[0], a[4]);
            cswap_u64(a[0], a[3]); cswap_u64(a[1], a[5]); cswap_u64(a[2], a[6]);
            cswap_u64(a[2], a[5]); cswap_u64(a[1], a[3]); cswap_u64(a[2], a[4]);
            cswap_u64(a[2], a[3]);
            return;
        case 8:
            cswap_u64(a[0], a[1]); cswap_u64(a[2], a[3]); cswap_u64(a[4], a[5]); cswap_u64(a[6], a[7]);
            cswap_u64(a[0], a[2]); cswap_u64(a[1], a[3]); cswap_u64(a[4], a[6]); cswap_u64(a[5], a[7]);
            cswap_u64(a[1], a[2]); cswap_u64(a[5], a[6]); cswap_u64(a[0], a[4]); cswap_u64(a[2], a[6]);
            cswap_u64(a[1], a[5]); cswap_u64(a[3], a[7]); cswap_u64(a[2], a[4]); cswap_u64(a[3], a[5]);
            cswap_u64(a[1], a[2]); cswap_u64(a[3], a[4]); cswap_u64(a[5], a[6]);
            return;
        default:
            for (uint64_t i = 1u; i < n; ++i) {
                const uint64_t key = a[i];
                uint64_t j = i;
                while (j > 0u && a[j - 1u] > key) { a[j] = a[j - 1u]; --j; }
                a[j] = key;
            }
            return;
    }
}

void msd_sort_u64_oop(const uint64_t* src, uint64_t* dst, uint64_t n, int max_pass, bool in_dst, bool skip_prescan = false) noexcept {
    if (n <= 32u) {
        if (!in_dst && src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        sort_small_u64(dst, n);
        return;
    }
    if (max_pass < 0) {
        if (!in_dst && src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        return;
    }

    // 9-bit uint16_t[512] Step-2 radix for n <= 8192 (2 KiB L1D-hot tables, ~7.6 elems/leaf on 1M/256!)
    if (!in_dst && n >= 256u && n <= 8192u && skip_prescan) {
        constexpr uint32_t kRadix9 = 512u;
        constexpr uint32_t kMask9 = kRadix9 - 1u;
        const int rem_bits = (max_pass + 1) * 8;
        const int rbits = (rem_bits >= 9) ? 9 : rem_bits;
        const uint32_t shift = static_cast<uint32_t>(rem_bits - rbits);
        uint16_t count[kRadix9] = {};
        uint16_t cur[kRadix9];
        for (uint64_t i = 0u; i < n; ++i) count[(src[i] >> shift) & kMask9] += 1u;
        uint16_t s = 0u;
        for (uint32_t b = 0u; b < kRadix9; ++b) { cur[b] = s; s = static_cast<uint16_t>(s + count[b]); }
        for (uint64_t i = 0u; i < n; ++i) {
            const uint64_t v = src[i];
            dst[cur[(v >> shift) & kMask9]++] = v;
        }
        if (shift > 0u) {
            const int next_pass = static_cast<int>((shift - 1u) / 8u);
            uint32_t pos = 0u;
            for (uint32_t b = 0u; b < kRadix9; ++b) {
                const uint32_t c = count[b];
                if (c > 1u) {
                    if (c <= 32u) sort_small_u64(dst + pos, c);
                    else msd_sort_u64_oop(dst + pos, dst + pos, c, next_pass, true, false);
                }
                pos += c;
            }
        }
        return;
    }

    // 11-bit uint16_t[2048] Step-2 radix (skips redundant or/and pre-scan & drops start[] array!)
    if (!in_dst && n >= 256u && n <= 65535u && skip_prescan) {
        constexpr uint32_t kRadix11 = 2048u;
        constexpr uint32_t kMask11 = kRadix11 - 1u;
        const int rem_bits = (max_pass + 1) * 8;
        const int rbits = (rem_bits >= 11) ? 11 : rem_bits;
        const uint32_t shift = static_cast<uint32_t>(rem_bits - rbits);
        uint16_t count[kRadix11] = {};
        uint16_t cur[kRadix11];
        for (uint64_t i = 0u; i < n; ++i) count[(src[i] >> shift) & kMask11] += 1u;
        uint16_t s = 0u;
        for (uint32_t b = 0u; b < kRadix11; ++b) { cur[b] = s; s = static_cast<uint16_t>(s + count[b]); }
        for (uint64_t i = 0u; i < n; ++i) {
            const uint64_t v = src[i];
            dst[cur[(v >> shift) & kMask11]++] = v;
        }
        if (shift > 0u) {
            const int next_pass = static_cast<int>((shift - 1u) / 8u);
            uint32_t pos = 0u;
            for (uint32_t b = 0u; b < kRadix11; ++b) {
                const uint32_t c = count[b];
                if (c > 1u) {
                    if (c <= 32u) sort_small_u64(dst + pos, c);
                    else msd_sort_u64_oop(dst + pos, dst + pos, c, next_pass, true, false);
                }
                pos += c;
            }
        }
        return;
    }

    const uint64_t* cur_in = in_dst ? dst : src;
    uint64_t or_v = 0u, and_v = ~0ull;
    for (uint64_t i = 0u; i < n; ++i) {
        const uint64_t v = cur_in[i];
        or_v |= v;
        and_v &= v;
    }
    const uint64_t diff = or_v ^ and_v;
    if (diff == 0u) {
        if (!in_dst && src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        return;
    }

    const int top_bit = 63 - std::countl_zero(diff);
    const int rem_bits = std::min<int>(top_bit + 1, (max_pass + 1) * 8);

    // 9-bit uint16_t[512] radix for n <= 8192 (keeps counts L1D-hot)
    if (n >= 256u && n <= 8192u && rem_bits >= 1 && !in_dst) {
        constexpr uint32_t kRadix9 = 512u;
        constexpr uint32_t kMask9 = kRadix9 - 1u;
        const int rbits = (rem_bits >= 9) ? 9 : rem_bits;
        const uint32_t shift = static_cast<uint32_t>(rem_bits - rbits);
        uint16_t count[kRadix9] = {};
        uint16_t cur[kRadix9];
        for (uint64_t i = 0u; i < n; ++i) count[(src[i] >> shift) & kMask9] += 1u;
        uint16_t s = 0u;
        for (uint32_t b = 0u; b < kRadix9; ++b) { cur[b] = s; s = static_cast<uint16_t>(s + count[b]); }
        for (uint64_t i = 0u; i < n; ++i) {
            const uint64_t v = src[i];
            dst[cur[(v >> shift) & kMask9]++] = v;
        }
        if (shift > 0u) {
            const int next_pass = static_cast<int>((shift - 1u) / 8u);
            uint32_t pos = 0u;
            for (uint32_t b = 0u; b < kRadix9; ++b) {
                const uint32_t c = count[b];
                if (c > 1u) {
                    if (c <= 32u) sort_small_u64(dst + pos, c);
                    else msd_sort_u64_oop(dst + pos, dst + pos, c, next_pass, true, false);
                }
                pos += c;
            }
        }
        return;
    }

    // 11-bit uint16_t[2048] radix for 8192 < n <= 65535 (no start[] array)
    if (n >= 256u && n <= 65535u && rem_bits >= 1 && !in_dst) {
        constexpr uint32_t kRadix11 = 2048u;
        constexpr uint32_t kMask11 = kRadix11 - 1u;
        const int rbits = (rem_bits >= 11) ? 11 : rem_bits;
        const uint32_t shift = static_cast<uint32_t>(rem_bits - rbits);
        uint16_t count[kRadix11] = {};
        uint16_t cur[kRadix11];
        for (uint64_t i = 0u; i < n; ++i) count[(src[i] >> shift) & kMask11] += 1u;
        uint16_t s = 0u;
        for (uint32_t b = 0u; b < kRadix11; ++b) { cur[b] = s; s = static_cast<uint16_t>(s + count[b]); }
        for (uint64_t i = 0u; i < n; ++i) {
            const uint64_t v = src[i];
            dst[cur[(v >> shift) & kMask11]++] = v;
        }
        if (shift > 0u) {
            const int next_pass = static_cast<int>((shift - 1u) / 8u);
            uint32_t pos = 0u;
            for (uint32_t b = 0u; b < kRadix11; ++b) {
                const uint32_t c = count[b];
                if (c > 1u) {
                    if (c <= 32u) sort_small_u64(dst + pos, c);
                    else msd_sort_u64_oop(dst + pos, dst + pos, c, next_pass, true, false);
                }
                pos += c;
            }
        }
        return;
    }

    // 10-bit (1024-bucket) Step-2 radix: ~3.81 elems/leaf on 1M/256 buckets
    if (n >= 256u && rem_bits >= 1) {
        constexpr uint32_t kRadix10 = 1024u;
        constexpr uint32_t kMask10 = kRadix10 - 1u;
        const int rbits = (rem_bits >= 10) ? 10 : rem_bits;
        const uint32_t shift = static_cast<uint32_t>(rem_bits - rbits);
        uint32_t count[kRadix10] = {};
        uint32_t start[kRadix10];
        uint32_t cur[kRadix10];

        if (!in_dst) {
            for (uint64_t i = 0u; i < n; ++i) count[(src[i] >> shift) & kMask10] += 1u;
            uint32_t s = 0u;
            for (uint32_t b = 0u; b < kRadix10; ++b) { start[b] = cur[b] = s; s += count[b]; }
            for (uint64_t i = 0u; i < n; ++i) {
                const uint64_t v = src[i];
                dst[cur[(v >> shift) & kMask10]++] = v;
            }
            if (shift > 0u) {
                const int next_pass = static_cast<int>((shift - 1u) / 8u);
                for (uint32_t b = 0u; b < kRadix10; ++b) {
                    const uint32_t c = count[b];
                    if (c <= 1u) continue;
                    if (c <= 32u) {
                        sort_small_u64(dst + start[b], c);
                    } else {
                        msd_sort_u64_oop(dst + start[b], dst + start[b], c, next_pass, true);
                    }
                }
            }
            return;
        } else if (n <= 4096u) {
            thread_local uint64_t tl_local[4096];
            for (uint64_t i = 0u; i < n; ++i) count[(dst[i] >> shift) & kMask10] += 1u;
            uint32_t s = 0u;
            for (uint32_t b = 0u; b < kRadix10; ++b) { start[b] = cur[b] = s; s += count[b]; }
            for (uint64_t i = 0u; i < n; ++i) {
                const uint64_t v = dst[i];
                tl_local[cur[(v >> shift) & kMask10]++] = v;
            }
            std::memcpy(dst, tl_local, static_cast<size_t>(n) * sizeof(uint64_t));
            if (shift > 0u) {
                const int next_pass = static_cast<int>((shift - 1u) / 8u);
                for (uint32_t b = 0u; b < kRadix10; ++b) {
                    const uint32_t c = count[b];
                    if (c <= 1u) continue;
                    if (c <= 32u) {
                        sort_small_u64(dst + start[b], c);
                    } else {
                        msd_sort_u64_oop(dst + start[b], dst + start[b], c, next_pass, true);
                    }
                }
            }
            return;
        }
    }

    int pass = top_bit / 8;
    if (pass > max_pass) pass = max_pass;
    const uint32_t shift = static_cast<uint32_t>(pass * 8);

    uint64_t count[256] = {};
    for (uint64_t i = 0u; i < n; ++i) count[(cur_in[i] >> shift) & 0xFFu] += 1u;

    uint64_t start[256], cur[256];
    uint64_t s = 0u;
    for (int b = 0; b < 256; ++b) {
        start[b] = cur[b] = s;
        s += count[b];
    }

    if (!in_dst) {
        for (uint64_t i = 0u; i < n; ++i) {
            const uint64_t v = src[i];
            dst[cur[(v >> shift) & 0xFFu]++] = v;
        }
    } else {
        uint64_t end[256];
        for (int b = 0; b < 256; ++b) end[b] = start[b] + count[b];
        for (int b = 0; b < 256; ++b) {
            while (cur[b] < end[b]) {
                uint64_t v = dst[cur[b]];
                int db = static_cast<int>((v >> shift) & 0xFFu);
                if (db == b) {
                    ++cur[b];
                } else {
                    do {
                        uint64_t t = dst[cur[db]];
                        dst[cur[db]++] = v;
                        v = t;
                        db = static_cast<int>((v >> shift) & 0xFFu);
                    } while (db != b);
                    dst[cur[b]++] = v;
                }
            }
        }
    }

    if (pass > 0) {
        for (int b = 0; b < 256; ++b) {
            if (count[b] > 1u) {
                msd_sort_u64_oop(dst + start[b], dst + start[b], count[b], pass - 1, true);
            }
        }
    }
}

void parallel_radix_sort_range(const uint64_t* src, uint64_t* dst, uint64_t n, uint64_t* tmp_ptr, int max_pass) {
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (n <= 16384u || pool.num_threads() <= 1 || max_pass < 0) {
        msd_sort_u64_oop(src, dst, n, max_pass, src == dst);
        return;
    }

    const uint32_t nt_cap = static_cast<uint32_t>(std::min<int32_t>(pool.num_threads(), nexus::io::NexusSpinPool::kMaxThreads));

    // Step 0: single h[256] histogram for max_pass + (or_all, and_all) (2 KiB/thread, L1D-hot!)
    struct alignas(64) ThreadHist {
        uint64_t or_v = 0u;
        uint64_t and_v = ~0ull;
        uint64_t h[256] = {};
    };
    thread_local AlignedScratch<ThreadHist> tl_hist;
    ThreadHist* const th_ptr = tl_hist.ensure(nt_cap);
    if (!th_ptr) {
        msd_sort_u64_oop(src, dst, n, max_pass, src == dst);
        return;
    }

    const uint32_t init_shift = static_cast<uint32_t>(max_pass * 8);
    int32_t used_nt = 1;
    pool.parallel_for_tid(std::max<uint32_t>(32u, nt_cap), [&](int32_t tid, int32_t nt, uint32_t, uint32_t) {
        const int32_t eff = std::min<int32_t>(nt, static_cast<int32_t>(nt_cap));
        if (tid == 0) used_nt = eff;
        if (tid >= eff) return;
        ThreadHist& th = th_ptr[tid];
        uint64_t ov = 0u, av = ~0ull;
        std::memset(th.h, 0, sizeof(th.h));
        const uint64_t b = (n * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff);
        const uint64_t e = (n * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff);
        for (uint64_t i = b; i < e; ++i) {
            const uint64_t v = src[i];
            ov |= v;
            av &= v;
            th.h[(v >> init_shift) & 0xFFu] += 1u;
        }
        th.or_v = ov;
        th.and_v = av;
    });

    const int32_t eff_nt = used_nt;
    uint64_t or_all = 0u, and_all = ~0ull;
    for (int32_t t = 0; t < eff_nt; ++t) {
        or_all |= th_ptr[t].or_v;
        and_all &= th_ptr[t].and_v;
    }
    const uint64_t diff_bits = or_all ^ and_all;
    if (diff_bits == 0u) {
        if (src != dst) std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint64_t));
        return;
    }

    int top_pass = (63 - std::countl_zero(diff_bits)) / 8;
    if (top_pass > max_pass) top_pass = max_pass;
    const uint32_t shift = static_cast<uint32_t>(top_pass * 8);

    // Rare skewed-MSB case where max_pass byte is constant: compute ONE h[256] for chosen top_pass.
    if (top_pass < max_pass) {
        pool.parallel_for_tid(std::max<uint32_t>(32u, static_cast<uint32_t>(eff_nt)), [&](int32_t tid, int32_t, uint32_t, uint32_t) {
            if (tid >= eff_nt) return;
            ThreadHist& th = th_ptr[tid];
            std::memset(th.h, 0, sizeof(th.h));
            const uint64_t b = (n * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff_nt);
            const uint64_t e = (n * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff_nt);
            for (uint64_t i = b; i < e; ++i) {
                th.h[(src[i] >> shift) & 0xFFu] += 1u;
            }
        });
    }

    // Step 1: exact prefix sums using TLS buffer (zero heap alloc!) + aligned NT WC scatter -> tmp_ptr
    uint64_t b_start[256], b_cnt[256];
    uint64_t* const off_ptr = g_tls_scratch.rad_off.ensure(static_cast<size_t>(eff_nt) * 256u);
    if (!off_ptr) {
        msd_sort_u64_oop(src, dst, n, max_pass, src == dst);
        return;
    }
    uint64_t run = 0u;
    for (uint32_t bk = 0u; bk < 256u; ++bk) {
        b_start[bk] = run;
        uint64_t total_bk = 0u;
        for (int32_t t = 0; t < eff_nt; ++t) {
            off_ptr[static_cast<size_t>(t) * 256u + bk] = run + total_bk;
            total_bk += th_ptr[t].h[bk];
        }
        b_cnt[bk] = total_bk;
        run += total_bk;
    }

    pool.parallel_for_tid(std::max<uint32_t>(32u, static_cast<uint32_t>(eff_nt)), [&](int32_t tid, int32_t, uint32_t, uint32_t) {
        if (tid >= eff_nt) return;
        const uint64_t beg = (n * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(eff_nt);
        const uint64_t end = (n * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(eff_nt);
        alignas(64) uint64_t wc[256][8];
        uint8_t wc_cnt[256] = {};
        uint8_t wc_need[256];
        uint64_t cur_off[256];
        for (uint32_t bk = 0u; bk < 256u; ++bk) {
            cur_off[bk] = off_ptr[static_cast<size_t>(tid) * 256u + bk];
            // Flush unaligned head bytes first so every subsequent 64B chunk is 64B-aligned for _mm256_stream_si256.
            const uintptr_t addr = reinterpret_cast<uintptr_t>(tmp_ptr + cur_off[bk]);
            const uint32_t mis = static_cast<uint32_t>((addr >> 3) & 7u);
            wc_need[bk] = static_cast<uint8_t>(mis ? (8u - mis) : 8u);
        }

        auto flush_aligned = [&](uint32_t bk, uint32_t cnt) noexcept {
            uint64_t* out = tmp_ptr + cur_off[bk];
#if defined(NEXUS_NX_AVX2)
            if (cnt == 8u && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u)) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(out + 0), _mm256_load_si256(reinterpret_cast<const __m256i*>(&wc[bk][0])));
                _mm256_stream_si256(reinterpret_cast<__m256i*>(out + 4), _mm256_load_si256(reinterpret_cast<const __m256i*>(&wc[bk][4])));
            } else {
                for (uint32_t k = 0u; k < cnt; ++k) out[k] = wc[bk][k];
            }
#else
            for (uint32_t k = 0u; k < cnt; ++k) out[k] = wc[bk][k];
#endif
            cur_off[bk] += cnt;
        };

        for (uint64_t i = beg; i < end; ++i) {
            const uint64_t v = src[i];
            const uint32_t bk = static_cast<uint32_t>((v >> shift) & 0xFFu);
            uint8_t c = wc_cnt[bk];
            wc[bk][c++] = v;
            if (c == wc_need[bk]) {
                flush_aligned(bk, c);
                c = 0u;
                wc_need[bk] = 8u;
            }
            wc_cnt[bk] = c;
        }
        for (uint32_t bk = 0u; bk < 256u; ++bk) {
            if (wc_cnt[bk] > 0u) flush_aligned(bk, wc_cnt[bk]);
        }
#if defined(NEXUS_NX_AVX2)
        _mm_sfence();
#endif
    });

    // Step 2: stack bucket list (zero heap alloc!) + 11-bit OOP radix scatter tmp -> dst
    uint32_t small_buckets[256];
    uint32_t n_small = 0u;
    int32_t big_bucket = -1;
    for (uint32_t bk = 0u; bk < 256u; ++bk) {
        if (b_cnt[bk] == 0u) continue;
        if (top_pass > 0 && b_cnt[bk] > (n >> 1)) {
            big_bucket = static_cast<int32_t>(bk);
        } else {
            small_buckets[n_small++] = bk;
        }
    }

    std::sort(small_buckets, small_buckets + n_small, [&](uint32_t a, uint32_t b) {
        return b_cnt[a] > b_cnt[b];
    });

    if (n_small > 0u) {
        std::atomic<uint32_t> next_idx{0u};
        const uint32_t* const sb_ptr = small_buckets;
        pool.parallel_for(std::max<uint32_t>(32u, std::min<uint32_t>(n_small, static_cast<uint32_t>(eff_nt))),
            [&](uint32_t, uint32_t) {
                for (;;) {
                    const uint32_t idx = next_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (idx >= n_small) break;
                    const uint32_t bk = sb_ptr[idx];
                    const uint64_t off = b_start[bk];
                    const uint64_t cnt = b_cnt[bk];
                    if (top_pass == 0) {
                        std::memcpy(dst + off, tmp_ptr + off, static_cast<size_t>(cnt) * sizeof(uint64_t));
                    } else {
                        msd_sort_u64_oop(tmp_ptr + off, dst + off, cnt, top_pass - 1, false, true);
                    }
                }
            });
    }

    if (big_bucket >= 0) {
        const uint32_t bk = static_cast<uint32_t>(big_bucket);
        const uint64_t off = b_start[bk];
        const uint64_t cnt = b_cnt[bk];
        uint64_t* const sub_tmp = g_tls_scratch.rad_sub_tmp.ensure(static_cast<size_t>(cnt));
        if (sub_tmp) {
            parallel_radix_sort_range(tmp_ptr + off, dst + off, cnt, sub_tmp, top_pass - 1);
        } else {
            msd_sort_u64_oop(tmp_ptr + off, dst + off, cnt, top_pass - 1, false, true);
        }
    }
}

// ============================================================================
// Bitmap Rank/Select Helper (512-bit superblocks + Rank9 + BMI2 PDEP/TZCNT)
// ============================================================================
#if defined(NEXUS_NX_X64)
NEXUS_TARGET_BMI2
inline uint64_t select_in_word_bmi2(uint64_t w, uint64_t k) noexcept {
    return static_cast<uint64_t>(_tzcnt_u64(_pdep_u64(1ull << k, w)));
}

static inline uint64_t nx_mask_low_bits_u64(uint64_t w, uint32_t bo) noexcept {
#if defined(__BMI2__) || (defined(_MSC_VER) && !defined(__clang__) && defined(__AVX2__))
    return _bzhi_u64(w, bo + 1u);
#else
    return w & (~0ull >> (63u - bo));
#endif
}

NEXUS_TARGET_BMI2
void rank9_contains_and_rank_range_bmi2(
    const uint64_t* words,
    const uint64_t* r9,
    uint64_t max_bits,
    const uint64_t* queries,
    uint64_t q_beg,
    uint64_t q_end,
    uint8_t* out_hits,
    uint32_t* out_inc_ranks,
    bool use_nt_stores,
    std::atomic<int32_t>& oob_flag
) noexcept {
    bool local_oob = false;
    uint64_t qi = q_beg;

    auto eval_one = [&](uint64_t idx, uint8_t& h_out, uint32_t& r_out) noexcept {
        const uint64_t q = queries[idx];
        if (q >= max_bits) [[unlikely]] {
            h_out = 0u;
            r_out = 0u;
            local_oob = true;
            return;
        }
        const uint64_t wi = q >> 6;
        const uint32_t bo = static_cast<uint32_t>(q & 63u);
        const uint64_t sb = wi >> 3;
        const uint32_t sub = static_cast<uint32_t>(wi & 7u);
        const uint64_t base = r9[(sb << 1) + 0u];
        const uint64_t packed = r9[(sb << 1) + 1u];
        const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
        const uint64_t w = words[wi];
        h_out = static_cast<uint8_t>((w >> bo) & 1ull);
        r_out = static_cast<uint32_t>(
            base + rel + static_cast<uint64_t>(std::popcount(nx_mask_low_bits_u64(w, bo))));
    };

    // Prologue: align out_inc_ranks to 32B boundary when NT stores requested.
    if (use_nt_stores) {
        while (qi < q_end && ((reinterpret_cast<uintptr_t>(out_inc_ranks + qi) & 31u) != 0u)) {
            eval_one(qi, out_hits[qi], out_inc_ranks[qi]);
            ++qi;
        }
    }

    const uint64_t q_main = (q_end > 40u) ? (q_end - 40u) : qi;
    bool did_nt = false;
#if defined(NEXUS_NX_AVX2)
    const bool nt_ranks = use_nt_stores && (qi + 8u <= q_main) &&
                          ((reinterpret_cast<uintptr_t>(out_inc_ranks + qi) & 31u) == 0u);
    const bool nt_hits = use_nt_stores && (qi + 16u <= q_main) &&
                         ((reinterpret_cast<uintptr_t>(out_hits + qi) & 15u) == 0u);
    if (nt_ranks && nt_hits) {
        for (; qi + 16u <= q_main; qi += 16u) {
            for (uint64_t p = 0u; p < 16u; ++p) {
                const uint64_t qpf = queries[qi + 24u + p];
                const uint64_t wpf = (qpf < max_bits) ? (qpf >> 6) : 0u;
                _mm_prefetch(reinterpret_cast<const char*>(words + wpf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r9 + ((wpf >> 3) << 1)), _MM_HINT_T0);
            }
            uint8_t hb[16];
            uint32_t rb[16];
            for (uint64_t k = 0u; k < 16u; ++k) eval_one(qi + k, hb[k], rb[k]);
            _mm256_stream_si256(
                reinterpret_cast<__m256i*>(out_inc_ranks + qi + 0u),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb + 0u)));
            _mm256_stream_si256(
                reinterpret_cast<__m256i*>(out_inc_ranks + qi + 8u),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb + 8u)));
            _mm_stream_si128(
                reinterpret_cast<__m128i*>(out_hits + qi),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(hb)));
        }
        did_nt = true;
    }
#else
    const bool nt_ranks = false;
#endif

    // Branchless main 8-query unrolled loop (zero prefetch boundary ifs!)
    for (; qi + 8u <= q_main; qi += 8u) {
        for (uint64_t p = 0u; p < 8u; ++p) {
            const uint64_t qpf = queries[qi + 32u + p];
            const uint64_t wpf = (qpf < max_bits) ? (qpf >> 6) : 0u;
            _mm_prefetch(reinterpret_cast<const char*>(words + wpf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r9 + ((wpf >> 3) << 1)), _MM_HINT_T0);
        }
        uint8_t hb[8];
        uint32_t rb[8];
        eval_one(qi + 0u, hb[0], rb[0]);
        eval_one(qi + 1u, hb[1], rb[1]);
        eval_one(qi + 2u, hb[2], rb[2]);
        eval_one(qi + 3u, hb[3], rb[3]);
        eval_one(qi + 4u, hb[4], rb[4]);
        eval_one(qi + 5u, hb[5], rb[5]);
        eval_one(qi + 6u, hb[6], rb[6]);
        eval_one(qi + 7u, hb[7], rb[7]);
#if defined(NEXUS_NX_AVX2)
        if (nt_ranks) {
            _mm256_stream_si256(
                reinterpret_cast<__m256i*>(out_inc_ranks + qi),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb)));
            did_nt = true;
        } else {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(out_inc_ranks + qi),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb)));
        }
#else
        std::memcpy(out_inc_ranks + qi, rb, sizeof(rb));
#endif
        std::memcpy(out_hits + qi, hb, sizeof(hb));
    }

    // Tail loop
    for (; qi < q_end; ++qi) {
        eval_one(qi, out_hits[qi], out_inc_ranks[qi]);
    }
    if (did_nt) {
        _mm_sfence();
    }
    if (local_oob) oob_flag.store(1, std::memory_order_relaxed);
}

NEXUS_TARGET_BMI2
void rank9_contains_and_rank_range_u64_bmi2(
    const uint64_t* words,
    const uint64_t* r9,
    uint64_t max_bits,
    const uint64_t* queries,
    uint64_t q_beg,
    uint64_t q_end,
    uint8_t* out_hits,
    uint64_t* out_inc_ranks,
    bool use_nt_stores,
    std::atomic<int32_t>& oob_flag
) noexcept {
    bool local_oob = false;
    uint64_t qi = q_beg;
    auto eval_one = [&](uint64_t idx, uint8_t& h_out, uint64_t& r_out) noexcept {
        const uint64_t q = queries[idx];
        if (q >= max_bits) [[unlikely]] {
            h_out = 0u;
            r_out = 0u;
            local_oob = true;
            return;
        }
        const uint64_t wi = q >> 6;
        const uint32_t bo = static_cast<uint32_t>(q & 63u);
        const uint64_t sb = wi >> 3;
        const uint32_t sub = static_cast<uint32_t>(wi & 7u);
        const uint64_t base = r9[(sb << 1) + 0u];
        const uint64_t packed = r9[(sb << 1) + 1u];
        const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
        const uint64_t w = words[wi];
        h_out = static_cast<uint8_t>((w >> bo) & 1ull);
        r_out = base + rel + static_cast<uint64_t>(std::popcount(nx_mask_low_bits_u64(w, bo)));
    };
    if (use_nt_stores) {
        while (qi < q_end && ((reinterpret_cast<uintptr_t>(out_inc_ranks + qi) & 31u) != 0u)) {
            eval_one(qi, out_hits[qi], out_inc_ranks[qi]);
            ++qi;
        }
    }
    const uint64_t q_main = (q_end > 40u) ? (q_end - 40u) : qi;
    bool did_nt = false;
#if defined(NEXUS_NX_AVX2)
    const bool nt_ranks = use_nt_stores && (qi + 8u <= q_main) &&
                          ((reinterpret_cast<uintptr_t>(out_inc_ranks + qi) & 31u) == 0u);
    const bool nt_hits = use_nt_stores && (qi + 16u <= q_main) &&
                         ((reinterpret_cast<uintptr_t>(out_hits + qi) & 15u) == 0u);
#else
    const bool nt_ranks = false;
    const bool nt_hits = false;
#endif
    for (; qi + 16u <= q_main; qi += 16u) {
        for (uint64_t p = 0u; p < 16u; ++p) {
            const uint64_t qpf = queries[qi + 24u + p];
            const uint64_t wpf = (qpf < max_bits) ? (qpf >> 6) : 0u;
            _mm_prefetch(reinterpret_cast<const char*>(words + wpf), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(r9 + ((wpf >> 3) << 1)), _MM_HINT_T0);
        }
        uint8_t hb[16];
        uint64_t rb[16];
        for (uint64_t k = 0u; k < 16u; ++k) eval_one(qi + k, hb[k], rb[k]);
#if defined(NEXUS_NX_AVX2)
        if (nt_ranks) {
            for (uint64_t off = 0u; off < 16u; off += 4u) {
                _mm256_stream_si256(
                    reinterpret_cast<__m256i*>(out_inc_ranks + qi + off),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rb + off)));
            }
            did_nt = true;
        } else {
            std::memcpy(out_inc_ranks + qi, rb, sizeof(rb));
        }
        if (nt_hits) {
            _mm_stream_si128(
                reinterpret_cast<__m128i*>(out_hits + qi),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(hb)));
            did_nt = true;
        } else {
            std::memcpy(out_hits + qi, hb, sizeof(hb));
        }
#else
        std::memcpy(out_inc_ranks + qi, rb, sizeof(rb));
        std::memcpy(out_hits + qi, hb, sizeof(hb));
#endif
    }
    for (; qi < q_end; ++qi) {
        eval_one(qi, out_hits[qi], out_inc_ranks[qi]);
    }
    if (did_nt) {
        _mm_sfence();
    }
    if (local_oob) oob_flag.store(1, std::memory_order_relaxed);
}
#endif

inline uint64_t select_in_word_swar(uint64_t x, uint64_t k) noexcept {
    const uint64_t s2 = x - ((x >> 1) & 0x5555555555555555ull);
    const uint64_t s4 = (s2 & 0x3333333333333333ull) + ((s2 >> 2) & 0x3333333333333333ull);
    const uint64_t s8 = (s4 + (s4 >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    const uint64_t ps = s8 * 0x0101010101010101ull;
    uint32_t shift = 0u;
    uint64_t t = (ps >> 24) & 0xFFull;
    if (k >= t) { k -= t; shift += 32u; }
    const uint64_t wlo = s8 >> shift;
    t = (wlo & 0xFFull) + ((wlo >> 8) & 0xFFull);
    if (k >= t) { k -= t; shift += 16u; }
    t = (s8 >> shift) & 0xFFull;
    if (k >= t) { k -= t; shift += 8u; }
    t = (s4 >> shift) & 0xFull;
    if (k >= t) { k -= t; shift += 4u; }
    t = (s2 >> shift) & 0x3ull;
    if (k >= t) { k -= t; shift += 2u; }
    t = (x >> shift) & 0x1ull;
    if (k >= t) { shift += 1u; }
    return static_cast<uint64_t>(shift);
}

inline uint64_t select_in_word(uint64_t w, uint64_t k, bool use_bmi2) noexcept {
#if defined(NEXUS_NX_X64)
    if (use_bmi2) return select_in_word_bmi2(w, k);
#else
    (void)use_bmi2;
#endif
    return select_in_word_swar(w, k);
}

inline uint64_t select1_dir(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* dir,
    uint64_t dir_len,
    uint64_t total_ones,
    uint64_t rank0_based,
    bool use_bmi2 = false
) noexcept {
    if (rank0_based >= total_ones || dir_len == 0u) return std::numeric_limits<uint64_t>::max();
    uint64_t lo = 0u, span = dir_len;
    while (span > 1u) {
        const uint64_t half = span >> 1;
        const uint64_t mid = lo + half;
        lo = (dir[mid] <= rank0_based) ? mid : lo;
        span -= half;
    }
    uint64_t rem = rank0_based - dir[lo];
    const uint64_t w_beg = lo * 8u;
    const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
    for (uint64_t wi = w_beg; wi < w_end; ++wi) {
        const uint64_t w = words[wi];
        const uint64_t pc = static_cast<uint64_t>(std::popcount(w));
        if (rem < pc) return (wi << 6) + select_in_word(w, rem, use_bmi2);
        rem -= pc;
    }
    return std::numeric_limits<uint64_t>::max();
}

inline uint64_t select0_dir(
    const uint64_t* words,
    uint64_t num_words,
    const uint64_t* dir1,
    uint64_t dir_len,
    uint64_t zero_rank0_based,
    bool use_bmi2 = false
) noexcept {
    if (num_words == 0u || dir_len == 0u) return std::numeric_limits<uint64_t>::max();
    const uint64_t total_zeros = num_words * 64u - (dir1[dir_len - 1u] + [&]() {
        uint64_t last_pc = 0u;
        for (uint64_t wi = (dir_len - 1u) * 8u; wi < num_words; ++wi) last_pc += static_cast<uint64_t>(std::popcount(words[wi]));
        return last_pc;
    }());
    if (zero_rank0_based >= total_zeros) return std::numeric_limits<uint64_t>::max();

    uint64_t lo = 0u, span = dir_len;
    while (span > 1u) {
        const uint64_t half = span >> 1;
        const uint64_t mid = lo + half;
        const uint64_t z_before_mid = mid * 512u - dir1[mid];
        lo = (z_before_mid <= zero_rank0_based) ? mid : lo;
        span -= half;
    }
    uint64_t rem = zero_rank0_based - (lo * 512u - dir1[lo]);
    const uint64_t w_beg = lo * 8u;
    const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
    for (uint64_t wi = w_beg; wi < w_end; ++wi) {
        const uint64_t inv = ~words[wi];
        const uint64_t zc = static_cast<uint64_t>(std::popcount(inv));
        if (rem < zc) return (wi << 6) + select_in_word(inv, rem, use_bmi2);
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
// NaN-Preserving RNE FP32 -> BF16 uint16 Conversion
// ============================================================================
NEXUS_API int32_t nexus_f32_to_bf16_u16(
    const float* src,
    uint64_t count,
    uint16_t* dst
) {
    if (count == 0u) return 0;
    if (!src || !dst) return -1;
    if (count >= kZexpParThreshold && count <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t n_chunks = static_cast<uint32_t>((count + 65535u) / 65536u);
        nexus::io::nexus_global_spin_pool().parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t b = static_cast<uint64_t>(cb) * 65536u;
            const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(ce) * 65536u);
            if (b < e) f32_to_bf16_u16_slice(src + b, e - b, dst + b);
        });
    } else {
        f32_to_bf16_u16_slice(src, count, dst);
    }
    return 0;
}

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
// Fast Hardware IEEE 802.3 CRC32 Export (PCLMULQDQ w/ Slicing-by-8 fallback)
// ============================================================================
NEXUS_API uint32_t nexus_crc32_ieee_update_fast(
    uint32_t seed_crc,
    const uint8_t* data,
    size_t len
) {
    if (!data || len == 0u) return seed_crc;
    return crc32_ieee_update(seed_crc, data, len);
}

NEXUS_API void nexus_nexter_trim_scratch(void) {
    g_tls_scratch.release_all();
}

// ============================================================================
// NXAR v5/v6 16-Lane & Dual 16-Lane AVX2 16-Bit ZEXP-SM rANS
//   - v5 tag: 0xF0 | flags (0xF0..0xF3) for count < 262144
//   - v6 tag: 0xF4 | flags (0xF4..0xF7) for count >= 262144 (dual 16-lane sub-blocks)
//   - Single fused split + 4-bank exp_counts + sampled sm_counts pass
//   - L1-hot CRC32 fused inside encode pass -> pure memcpy emit
//   - Decoder transparently supports v1/v2, v3, v4, v5, AND v6 + _ex flags.
// ============================================================================
NEXUS_API int64_t nexus_rans_lohi_encode_bf16_ex(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint32_t enc_flags
) {
    if (!src_bf16 || !out_buf || count == 0u) return -1;
    const bool force_v9 = (enc_flags & NEXUS_NXAR_ENC_FORCE_V9) != 0u;
    const bool force_v8 = (enc_flags & NEXUS_NXAR_ENC_FORCE_V8) != 0u;
    const bool fast_hist = (enc_flags & NEXUS_NXAR_ENC_FAST_HIST) != 0u;
    const uint64_t raw_bytes = count * 2u;
    auto& pool = nexus::io::nexus_global_spin_pool();
    const int32_t max_nt = std::max<int32_t>(1, pool.num_threads());

    auto hist_entropy = [](const uint64_t h[256]) noexcept -> float {
        uint64_t tot = 0u;
        for (int c = 0; c < 256; ++c) tot += h[c];
        if (tot == 0u) return 0.0f;
        const double inv_t = 1.0 / static_cast<double>(tot);
        double ent = 0.0;
        for (int c = 0; c < 256; ++c) {
            if (h[c] == 0u) continue;
            const double p = static_cast<double>(h[c]) * inv_t;
            ent -= p * std::log2(p);
        }
        return static_cast<float>(std::max(0.0, ent));
    };

    // 0. Fast stratified contiguous-window entropy probe (<=64 x 128-elem windows = 64-128 cache lines)
    bool probe_raw_sm = false;
    bool skip_sm_buf = false;
    uint64_t exp_counts[256] = {};
    uint64_t sm_counts[256] = {};
    const bool sm_exact = (count <= 65536ull);
    const uint64_t sm_stride = sm_exact ? 1ull : ((count / 16384ull) | 1ull);
    auto sample_windows = [&](uint64_t* e_hist_or_null, uint64_t* s_hist_or_null, uint64_t max_windows) noexcept {
        constexpr uint64_t kWinElems = 128ull;
        if (count <= max_windows * kWinElems) {
            for (uint64_t j = 0u; j < count; ++j) {
                const uint16_t w = src_bf16[j];
                if (e_hist_or_null) e_hist_or_null[(w >> 7) & 0xFFu] += 1u;
                if (s_hist_or_null) s_hist_or_null[((w >> 8) & 0x80u) | (w & 0x7Fu)] += 1u;
            }
            return;
        }
        const uint64_t span = count - kWinElems;
        const uint64_t denom = (max_windows > 1ull) ? (max_windows - 1ull) : 1ull;
        for (uint64_t wi = 0u; wi < max_windows; ++wi) {
            const uint64_t base = (span * wi) / denom;
            for (uint64_t k = 0u; k < kWinElems; ++k) {
                const uint16_t w = src_bf16[base + k];
                if (e_hist_or_null) e_hist_or_null[(w >> 7) & 0xFFu] += 1u;
                if (s_hist_or_null) s_hist_or_null[((w >> 8) & 0x80u) | (w & 0x7Fu)] += 1u;
            }
        }
    };

    if (count > 16384ull) {
        uint64_t p_sm[256] = {};
        sample_windows(nullptr, p_sm, 64ull);
        if (hist_entropy(p_sm) > 7.50f) {
            probe_raw_sm = true;
            std::memcpy(sm_counts, p_sm, sizeof(sm_counts));
            skip_sm_buf = true;
        }
    }

    // ------------------------------------------------------------------------
    // NXAR v9 (tag 0xFE): Single-pass block-fused encode!
    //   Layout per block: n_elems(4) + init_st[8](16) + lane_len[8](32) + blk_crc(4)
    //                     + sm_raw(n) + exp_lanes(sum lane_len)
    //   Writes sm_raw + CRC directly from src_bf16 while extracting L1D-hot exp[32 KiB]
    //   and encodes exp straight into out_buf (zero skip_sm_buf re-read, zero blk_arena copy!).
    // ------------------------------------------------------------------------
    if (force_v9 && count >= 1024ull && raw_bytes > 29ull + 2048ull) {
        uint64_t p_sm[256] = {};
        uint64_t p_exp[256] = {};
        sample_windows(nullptr, p_sm, (count > 65536ull) ? 256ull : 64ull);
        const float h_ps = hist_entropy(p_sm);
        if (h_ps > 7.50f) {
            // Balance v9_blk_elems across max_nt (multiple of max_nt blocks, e.g. 24 on 6 threads).
            uint32_t v9_blk_elems = 65536u;
            if (count >= 65536ull && max_nt > 1) {
                const uint64_t nt_u = static_cast<uint64_t>(max_nt);
                const uint64_t min_nb = (count + 65535ull) / 65536ull;
                uint64_t tgt_b = std::min<uint64_t>(64ull, 4ull * nt_u);
                if (min_nb > tgt_b) {
                    const uint64_t waves = (min_nb + nt_u - 1ull) / nt_u;
                    tgt_b = waves * nt_u;
                }
                const uint64_t ideal_b = (((count + tgt_b - 1ull) / tgt_b) + 15ull) & ~15ull;
                v9_blk_elems = static_cast<uint32_t>(std::min<uint64_t>(65536ull, std::max<uint64_t>(4096ull, ideal_b)));
            }
            const uint64_t nb64 = (count + v9_blk_elems - 1u) / v9_blk_elems;
            const uint32_t n_blk9_tmp = (nb64 >= 1ull && nb64 <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
                ? static_cast<uint32_t>(nb64) : 0u;
            bool v9_used_fast_hist = false;
            if (fast_hist && count > 65536ull && n_blk9_tmp >= 1u) {
                // Stratified histogram + safety halo eliminates the Pass-1 full scan over src_bf16!
                sample_windows(p_exp, nullptr, 256ull);
                uint32_t fh_nnz = 0u, fh_min = 256u, fh_max = 0u;
                for (uint32_t s = 0u; s < 256u; ++s) {
                    if (p_exp[s] != 0u) {
                        ++fh_nnz;
                        if (s < fh_min) fh_min = s;
                        if (s > fh_max) fh_max = s;
                    }
                }
                if (fh_nnz > 0u && fh_nnz <= kTansMaxNnz) {
                    if (p_exp[0] == 0u && fh_nnz < kTansMaxNnz) {
                        p_exp[0] = 1u;
                        ++fh_nnz;
                    }
                    const uint32_t lo_h = (fh_min > 8u) ? (fh_min - 8u) : 0u;
                    const uint32_t hi_h = std::min<uint32_t>(255u, fh_max + 4u);
                    for (uint32_t s = fh_min; s <= fh_max && fh_nnz < kTansMaxNnz; ++s) {
                        if (p_exp[s] == 0u) { p_exp[s] = 1u; ++fh_nnz; }
                    }
                    for (uint32_t s = fh_min; s > lo_h && fh_nnz < kTansMaxNnz; ) {
                        --s;
                        if (p_exp[s] == 0u) { p_exp[s] = 1u; ++fh_nnz; }
                    }
                    for (uint32_t s = fh_max + 1u; s <= hi_h && fh_nnz < kTansMaxNnz; ++s) {
                        if (p_exp[s] == 0u) { p_exp[s] = 1u; ++fh_nnz; }
                    }
                }
                v9_used_fast_hist = true;
            } else if (n_blk9_tmp >= 1u && static_cast<uint64_t>(n_blk9_tmp) * (static_cast<uint64_t>(v9_blk_elems) * 2ull) <= (64ull << 20)) {
                uint32_t* const ec_v9 = (n_blk9_tmp > 1u && max_nt > 1)
                    ? g_tls_scratch.ec.ensure(static_cast<size_t>(max_nt) * 1024u)
                    : nullptr;
                if (ec_v9) {
                    std::memset(ec_v9, 0, static_cast<size_t>(max_nt) * 1024u * sizeof(uint32_t));
                    int32_t used_h = 1;
                    pool.parallel_for_tid_min(n_blk9_tmp, 1u, [&](int32_t tid, int32_t nt, uint32_t bb, uint32_t be) {
                        if (tid == 0) used_h = std::min<int32_t>(nt, max_nt);
                        if (tid >= max_nt) return;
                        uint32_t* const lh0 = ec_v9 + static_cast<size_t>(tid) * 1024u;
                        uint32_t* const lh1 = lh0 + 256u;
                        uint32_t* const lh2 = lh0 + 512u;
                        uint32_t* const lh3 = lh0 + 768u;
                        for (uint32_t bi = bb; bi < be; ++bi) {
                            const uint64_t g0 = static_cast<uint64_t>(bi) * v9_blk_elems;
                            const uint64_t gn = std::min<uint64_t>(v9_blk_elems, count - g0);
                            const uint16_t* const sp = src_bf16 + g0;
                            uint64_t i = 0u;
                            for (; i + 4u <= gn; i += 4u) {
                                lh0[(sp[i + 0u] >> 7) & 0xFFu] += 1u;
                                lh1[(sp[i + 1u] >> 7) & 0xFFu] += 1u;
                                lh2[(sp[i + 2u] >> 7) & 0xFFu] += 1u;
                                lh3[(sp[i + 3u] >> 7) & 0xFFu] += 1u;
                            }
                            for (; i < gn; ++i) lh0[(sp[i] >> 7) & 0xFFu] += 1u;
                        }
                    });
                    for (int32_t t = 0; t < used_h; ++t) {
                        const uint32_t* const lh = ec_v9 + static_cast<size_t>(t) * 1024u;
                        for (uint32_t s = 0u; s < 256u; ++s) {
                            p_exp[s] += static_cast<uint64_t>(lh[s]) + lh[256u + s] + lh[512u + s] + lh[768u + s];
                        }
                    }
                } else {
                    uint32_t eh4[4][256] = {};
                    uint64_t i = 0u;
                    for (; i + 4u <= count; i += 4u) {
                        eh4[0][(src_bf16[i + 0u] >> 7) & 0xFFu] += 1u;
                        eh4[1][(src_bf16[i + 1u] >> 7) & 0xFFu] += 1u;
                        eh4[2][(src_bf16[i + 2u] >> 7) & 0xFFu] += 1u;
                        eh4[3][(src_bf16[i + 3u] >> 7) & 0xFFu] += 1u;
                    }
                    for (; i < count; ++i) eh4[0][(src_bf16[i] >> 7) & 0xFFu] += 1u;
                    for (uint32_t s = 0u; s < 256u; ++s) {
                        p_exp[s] += static_cast<uint64_t>(eh4[0][s]) + eh4[1][s] + eh4[2][s] + eh4[3][s];
                    }
                }
            }
            const float h_pe = hist_entropy(p_exp);
            uint32_t p_nnz = 0u;
            for (uint32_t s = 0u; s < 256u; ++s) { if (p_exp[s] > 0u) ++p_nnz; }
            if (n_blk9_tmp >= 1u && h_pe <= 7.80f && p_nnz > 0u && p_nnz <= kTansMaxNnz) {
                const uint32_t kV9BlkElems = v9_blk_elems;
                const uint32_t n_blk9 = n_blk9_tmp;
                TansEncTableV7 v9_tbl;
                tans_normalize_counts_10b(p_exp, v9_tbl.freq);
                tans_build_enc_v7(v9_tbl);
                uint64_t v9_unseen_m[4] = {};
                if (v9_used_fast_hist) {
                    uint64_t seen_m[4] = {};
                    for (uint32_t s = 0u; s < 256u; ++s) {
                        if (v9_tbl.freq[s] > 0u) seen_m[s >> 6] |= (1ull << (s & 63u));
                    }
                    for (int k = 0; k < 4; ++k) v9_unseen_m[k] = ~seen_m[k];
                }
                uint8_t v9_hdr[776];
                const size_t v9_hdr_len = rans_write_sparse_table_buf(v9_hdr, sizeof(v9_hdr), v9_tbl.freq);
                if (v9_hdr_len > 0u && 29ull + v9_hdr_len < raw_bytes && 29ull + v9_hdr_len <= out_cap) {
                    struct V9Blk {
                        uint32_t n_elems = 0u;
                        uint16_t st[8] = {};
                        uint32_t len[8] = {};
                        uint32_t exp_sum = 0u;
                        uint32_t c_exp = 0u;
                        uint32_t crc_blk = 0u;
                        uint64_t out_off = 0ull;
                    };
                    std::vector<V9Blk> blks(n_blk9);
                    std::atomic<bool> v9_miss{false};
                    const uint64_t v9_est_lane_cap = ((static_cast<uint64_t>(kV9BlkElems) + 7u) / 8u) * 2ull + 16ull;
                    const uint64_t v9_exp_slot = 8ull * v9_est_lane_cap;
                    const uint64_t v9_stage_stride = static_cast<uint64_t>(kV9BlkElems) + 256ull;
                    const uint64_t v9_wave_cap_elems = 32ull * 1024ull * 1024ull; // 64 MiB BF16 wave cap
                    const uint32_t v9_wave_blks = std::max<uint32_t>(
                        1u,
                        static_cast<uint32_t>(std::min<uint64_t>(
                            n_blk9,
                            std::max<uint64_t>(1ull, v9_wave_cap_elems / std::max<uint32_t>(1u, kV9BlkElems)))));
                    if (v9_wave_blks >= 1u) {
                        // Bounded 64 MiB wave staging keeps >64 MiB BF16 tensors on single-pass NXAR v9 (0xFE)!
                        const uint64_t est_hdr_tot = 29ull + static_cast<uint64_t>(v9_hdr_len) + static_cast<uint64_t>(n_blk9) * kNxarV8BlkHdrBytes;
                        const bool single_wave = (v9_wave_blks >= n_blk9);
                        uint8_t* const exp_stage = single_wave
                            ? g_tls_scratch.v9_exp_tmp.ensure(static_cast<size_t>(static_cast<uint64_t>(n_blk9) * v9_stage_stride))
                            : g_tls_scratch.v9_exp_tmp.ensure(static_cast<size_t>(static_cast<uint64_t>(v9_wave_blks) * v9_stage_stride));
                        if (exp_stage && est_hdr_tot <= out_cap) {
                            auto do_v9_blk_off = [&](uint32_t bi, uint32_t local_bi) {
                                if (v9_miss.load(std::memory_order_relaxed)) return;
                                const uint64_t g0 = static_cast<uint64_t>(bi) * kV9BlkElems;
                                const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(kV9BlkElems, count - g0));
                                uint8_t* const e_local = g_tls_scratch.exp.ensure(n);
                                uint8_t* const tl_lanes = g_tls_scratch.v8_lane_tmp.ensure(static_cast<size_t>(v9_exp_slot));
                                if (!e_local || !tl_lanes) { v9_miss.store(true, std::memory_order_relaxed); return; }
                                zexp_split_exp_only_slice(src_bf16 + g0, n, e_local);
                                if (v9_used_fast_hist) {
                                    uint64_t miss_bit = 0ull;
                                    uint32_t i = 0u;
                                    for (; i + 8u <= n; i += 8u) {
                                        const uint8_t e0 = e_local[i+0u], e1 = e_local[i+1u], e2 = e_local[i+2u], e3 = e_local[i+3u];
                                        const uint8_t e4 = e_local[i+4u], e5 = e_local[i+5u], e6 = e_local[i+6u], e7 = e_local[i+7u];
                                        miss_bit |= (v9_unseen_m[e0 >> 6] & (1ull << (e0 & 63u))) |
                                                    (v9_unseen_m[e1 >> 6] & (1ull << (e1 & 63u))) |
                                                    (v9_unseen_m[e2 >> 6] & (1ull << (e2 & 63u))) |
                                                    (v9_unseen_m[e3 >> 6] & (1ull << (e3 & 63u))) |
                                                    (v9_unseen_m[e4 >> 6] & (1ull << (e4 & 63u))) |
                                                    (v9_unseen_m[e5 >> 6] & (1ull << (e5 & 63u))) |
                                                    (v9_unseen_m[e6 >> 6] & (1ull << (e6 & 63u))) |
                                                    (v9_unseen_m[e7 >> 6] & (1ull << (e7 & 63u)));
                                    }
                                    for (; i < n; ++i) {
                                        const uint8_t ev = e_local[i];
                                        miss_bit |= v9_unseen_m[ev >> 6] & (1ull << (ev & 63u));
                                    }
                                    if (miss_bit != 0ull) {
                                        v9_miss.store(true, std::memory_order_relaxed);
                                        return;
                                    }
                                }
                                uint16_t st8[8] = {};
                                uint32_t len8[8] = {};
                                uint8_t* ptr8[8] = {};
                                const uint64_t lcap = ((static_cast<uint64_t>(n) + 7u) / 8u) * 2ull + 16ull;
                                if (!tans10_v8_encode_8lanes(e_local, n, v9_tbl, tl_lanes, lcap, st8, len8, ptr8)) {
                                    v9_miss.store(true, std::memory_order_relaxed);
                                    return;
                                }
                                uint64_t esum = 0ull;
                                for (int l = 0; l < 8; ++l) esum += len8[l];
                                if (esum > static_cast<uint64_t>(n) + 256ull) {
                                    v9_miss.store(true, std::memory_order_relaxed);
                                    return;
                                }
                                uint8_t* const dst_e = exp_stage + static_cast<size_t>(local_bi) * static_cast<size_t>(v9_stage_stride);
                                uint64_t pos = 0ull;
                                for (int l = 0; l < 8; ++l) {
                                    if (len8[l] > 0u) {
                                        std::memcpy(dst_e + pos, ptr8[l], len8[l]);
                                        pos += len8[l];
                                    }
                                }
                                const uint32_t c_exp = (esum > 0ull) ? crc32_ieee_fast(dst_e, esum) : 0u;
                                V9Blk& b = blks[bi];
                                b.n_elems = n;
                                for (int l = 0; l < 8; ++l) { b.st[l] = st8[l]; b.len[l] = len8[l]; }
                                b.exp_sum = static_cast<uint32_t>(esum);
                                b.c_exp = c_exp;
                            };
                            uint8_t* const body_dst = out_buf + 29u;
                            uint64_t body_len = static_cast<uint64_t>(v9_hdr_len);
                            bool out_overflow = false;
                            for (uint32_t w0 = 0u; w0 < n_blk9 && !v9_miss.load(std::memory_order_relaxed); w0 += v9_wave_blks) {
                                const uint32_t w_cnt = std::min<uint32_t>(v9_wave_blks, n_blk9 - w0);
                                if (w_cnt == 1u || max_nt <= 1) {
                                    for (uint32_t lb = 0u; lb < w_cnt; ++lb) do_v9_blk_off(w0 + lb, lb);
                                } else {
                                    pool.parallel_for_tid_min(w_cnt, 1u, [&](int32_t, int32_t, uint32_t bb, uint32_t be) {
                                        for (uint32_t lb = bb; lb < be; ++lb) do_v9_blk_off(w0 + lb, lb);
                                    });
                                }
                                if (v9_miss.load(std::memory_order_relaxed)) break;
                                for (uint32_t lb = 0u; lb < w_cnt; ++lb) {
                                    const uint32_t bi = w0 + lb;
                                    blks[bi].out_off = body_len;
                                    body_len += static_cast<uint64_t>(kNxarV8BlkHdrBytes) + blks[bi].n_elems + blks[bi].exp_sum;
                                }
                                if (29ull + body_len >= raw_bytes || 29ull + body_len > out_cap) {
                                    out_overflow = true;
                                    break;
                                }
                                auto emit_v9 = [&](uint32_t lb) {
                                    const uint32_t bi = w0 + lb;
                                    V9Blk& b = blks[bi];
                                    const uint64_t g0 = static_cast<uint64_t>(bi) * kV9BlkElems;
                                    uint8_t* dst = body_dst + b.out_off;
                                    uint32_t hp = 0u;
                                    write_u32_le_ptr(dst + hp, b.n_elems); hp += 4u;
                                    for (int l = 0; l < 8; ++l) {
                                        dst[hp++] = static_cast<uint8_t>(b.st[l] & 0xFFu);
                                        dst[hp++] = static_cast<uint8_t>((b.st[l] >> 8) & 0xFFu);
                                    }
                                    for (int l = 0; l < 8; ++l) {
                                        write_u32_le_ptr(dst + hp, b.len[l]); hp += 4u;
                                    }
                                    const uint32_t crc_off = hp;
                                    hp += 4u;
                                    const uint32_t c_sm = (b.n_elems > 0u)
                                        ? zexp_sm_only_crc32_slice(src_bf16 + g0, b.n_elems, dst + hp)
                                        : 0u;
                                    if (b.exp_sum > 0u) {
                                        std::memcpy(dst + hp + b.n_elems,
                                                    exp_stage + static_cast<size_t>(lb) * static_cast<size_t>(v9_stage_stride),
                                                    b.exp_sum);
                                    }
                                    const uint32_t pay_crc = crc32_combine(c_sm, b.c_exp, b.exp_sum);
                                    const uint32_t pay_len = b.n_elems + b.exp_sum;
                                    const uint32_t c_hdr0 = crc32_ieee_fast(dst, crc_off);
                                    const uint32_t bc = crc32_combine(c_hdr0, pay_crc, pay_len);
                                    write_u32_le_ptr(dst + crc_off, bc);
                                    const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, dst + crc_off, 4u);
                                    b.crc_blk = crc32_combine(c_hdr_full, pay_crc, pay_len);
                                };
                                if (w_cnt == 1u || max_nt <= 1) {
                                    for (uint32_t lb = 0u; lb < w_cnt; ++lb) emit_v9(lb);
                                } else {
                                    pool.parallel_for_tid_min(w_cnt, 1u, [&](int32_t, int32_t, uint32_t bb, uint32_t be) {
                                        for (uint32_t lb = bb; lb < be; ++lb) emit_v9(lb);
                                    });
                                }
                            }
                            if (!v9_miss.load(std::memory_order_relaxed) && !out_overflow) {
                                const uint64_t total_sz = 29ull + body_len;
                                std::memcpy(body_dst, v9_hdr, v9_hdr_len);
                                uint32_t crc_total = crc32_ieee_fast(body_dst, v9_hdr_len);
                                for (uint32_t bi = 0u; bi < n_blk9; ++bi) {
                                    const uint64_t btot = static_cast<uint64_t>(kNxarV8BlkHdrBytes) + blks[bi].n_elems + blks[bi].exp_sum;
                                    crc_total = crc32_combine(crc_total, blks[bi].crc_blk, btot);
                                }
                                std::memcpy(out_buf, "NXAR", 4u);
                                write_u64_le_ptr(out_buf + 4u, count);
                                out_buf[12u] = kNxarV9Tag;
                                write_u32_le_ptr(out_buf + 13u, n_blk9);
                                write_u32_le_ptr(out_buf + 17u, crc_total);
                                write_u64_le_ptr(out_buf + 21u, body_len);
                                return static_cast<int64_t>(total_sz);
                            }
                        }
                    }
                }
            }
        }
    }

    constexpr uint64_t kMaxStackBlocks = 64ull;
    constexpr uint32_t kMaxBlockElems = (1u << 20); // 1M BF16 elems = 2 MiB tile (>16 GiB safe!)

    uint32_t block_elems = static_cast<uint32_t>(std::min<uint64_t>(count, 65536ull));
    uint32_t n_blocks = 1u;
    int32_t use_nt = 1;
    if (count >= 65536ull) {
        if (max_nt > 1) {
            const uint64_t target_blocks = std::min<uint64_t>(kMaxStackBlocks, 4ull * static_cast<uint64_t>(max_nt));
            const uint64_t ideal_blk = (((count + target_blocks - 1u) / target_blocks) + 15ull) & ~15ull;
            block_elems = static_cast<uint32_t>(std::min<uint64_t>(kMaxBlockElems, std::max<uint64_t>(8192ull, ideal_blk)));
            use_nt = max_nt;
        }
        const uint64_t n_blocks64 = (count + block_elems - 1u) / block_elems;
        if (n_blocks64 == 0u || n_blocks64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return -3;
        n_blocks = static_cast<uint32_t>(n_blocks64);
    }

    const bool multi_wave = (n_blocks > static_cast<uint32_t>(kMaxStackBlocks));
    const uint64_t wave_buf_elems = multi_wave ? (kMaxStackBlocks * static_cast<uint64_t>(block_elems)) : count;
    uint8_t* const exp_buf = g_tls_scratch.exp.ensure(static_cast<size_t>(wave_buf_elems));
    uint8_t* const sm_buf  = skip_sm_buf ? nullptr : g_tls_scratch.sm.ensure(static_cast<size_t>(wave_buf_elems));
    if (!exp_buf || (!skip_sm_buf && !sm_buf)) return -4;

    if (multi_wave) {
        // Huge (>128 MiB, up to >16 GiB) fast bounded-scratch wave mode: stratified sample for tables + safety floor.
        sample_windows(exp_counts, probe_raw_sm ? nullptr : sm_counts, 256ull);
        for (uint32_t s = 0u; s < 256u; ++s) {
            if (exp_counts[s] == 0u) exp_counts[s] = 1u;
            if (!probe_raw_sm && sm_counts[s] == 0u) sm_counts[s] = 1u;
        }
    } else {
        // 1. FUSED pass aligned to exact block boundaries so Pass 2/3 stay L2-hot on the same core!
        const bool use_par_split = (count >= kZexpParThreshold && use_nt > 1 && n_blocks > 1u);
        bool used_fast_hist = false;
        if (fast_hist && count > 65536ull) {
            // Fast stratified histogram + [max(0,e_min-8)..min(255,e_max+4)]+{0} safety halo
            // + fused 256-bit bitmask unseen-exp check inside the split loop!
            sample_windows(exp_counts, (skip_sm_buf || probe_raw_sm) ? nullptr : sm_counts, 256ull);
            uint32_t fh_nnz = 0u, fh_min = 256u, fh_max = 0u;
            for (uint32_t s = 0u; s < 256u; ++s) {
                if (exp_counts[s] != 0u) {
                    ++fh_nnz;
                    if (s < fh_min) fh_min = s;
                    if (s > fh_max) fh_max = s;
                }
            }
            if (fh_nnz > 0u && fh_nnz <= kTansMaxNnz) {
                if (exp_counts[0] == 0u && fh_nnz < kTansMaxNnz) {
                    exp_counts[0] = 1u;
                    ++fh_nnz;
                }
                const uint32_t lo_h = (fh_min > 8u) ? (fh_min - 8u) : 0u;
                const uint32_t hi_h = std::min<uint32_t>(255u, fh_max + 4u);
                for (uint32_t s = fh_min; s <= fh_max && fh_nnz < kTansMaxNnz; ++s) {
                    if (exp_counts[s] == 0u) { exp_counts[s] = 1u; ++fh_nnz; }
                }
                for (uint32_t s = fh_min; s > lo_h && fh_nnz < kTansMaxNnz; ) {
                    --s;
                    if (exp_counts[s] == 0u) { exp_counts[s] = 1u; ++fh_nnz; }
                }
                for (uint32_t s = fh_max + 1u; s <= hi_h && fh_nnz < kTansMaxNnz; ++s) {
                    if (exp_counts[s] == 0u) { exp_counts[s] = 1u; ++fh_nnz; }
                }
            }
            uint64_t seen_mask[4] = {};
            for (uint32_t s = 0u; s < 256u; ++s) {
                if (exp_counts[s] != 0u) seen_mask[s >> 6] |= (1ull << (s & 63u));
            }
            const uint64_t unseen_m0 = ~seen_mask[0];
            const uint64_t unseen_m1 = ~seen_mask[1];
            const uint64_t unseen_m2 = ~seen_mask[2];
            const uint64_t unseen_m3 = ~seen_mask[3];
            std::atomic<uint32_t> miss_any{0u};
            auto split_check = [&](uint64_t b, uint64_t e) noexcept {
                const uint64_t n = e - b;
                const uint16_t* const s = src_bf16 + b;
                uint8_t* const eo = exp_buf + b;
                uint64_t um[4] = {unseen_m0, unseen_m1, unseen_m2, unseen_m3};
                uint64_t miss_bit = 0ull;
#if defined(NEXUS_NX_X64) && defined(NEXUS_NX_AVX2)
                if (skip_sm_buf) {
                    zexp_split_exp_only_slice(s, n, eo);
                    uint64_t um[4] = {unseen_m0, unseen_m1, unseen_m2, unseen_m3};
                    uint64_t i = 0u;
                    for (; i + 8u <= n; i += 8u) {
                        const uint8_t e0 = eo[i+0u], e1 = eo[i+1u], e2 = eo[i+2u], e3 = eo[i+3u];
                        const uint8_t e4 = eo[i+4u], e5 = eo[i+5u], e6 = eo[i+6u], e7 = eo[i+7u];
                        miss_bit |= (um[e0 >> 6] & (1ull << (e0 & 63u))) |
                                    (um[e1 >> 6] & (1ull << (e1 & 63u))) |
                                    (um[e2 >> 6] & (1ull << (e2 & 63u))) |
                                    (um[e3 >> 6] & (1ull << (e3 & 63u))) |
                                    (um[e4 >> 6] & (1ull << (e4 & 63u))) |
                                    (um[e5 >> 6] & (1ull << (e5 & 63u))) |
                                    (um[e6 >> 6] & (1ull << (e6 & 63u))) |
                                    (um[e7 >> 6] & (1ull << (e7 & 63u)));
                    }
                    for (; i < n; ++i) miss_bit |= um[eo[i] >> 6] & (1ull << (eo[i] & 63u));
                } else
#endif
                if (skip_sm_buf) {
                    for (uint64_t i = 0u; i < n; ++i) {
                        const uint8_t ev = static_cast<uint8_t>((s[i] >> 7) & 0xFFu);
                        eo[i] = ev;
                        miss_bit |= unseen_m0 & (ev < 64u ? (1ull << ev) : 0ull);
                        miss_bit |= unseen_m1 & ((ev >= 64u && ev < 128u) ? (1ull << (ev - 64u)) : 0ull);
                        miss_bit |= unseen_m2 & ((ev >= 128u && ev < 192u) ? (1ull << (ev - 128u)) : 0ull);
                        miss_bit |= unseen_m3 & (ev >= 192u ? (1ull << (ev - 192u)) : 0ull);
                    }
                } else {
                    uint8_t* const so = sm_buf + b;
                    for (uint64_t i = 0u; i < n; ++i) {
                        const uint16_t w = s[i];
                        const uint8_t ev = static_cast<uint8_t>((w >> 7) & 0xFFu);
                        eo[i] = ev;
                        so[i] = static_cast<uint8_t>(((w >> 8) & 0x80u) | (w & 0x7Fu));
                        miss_bit |= um[ev >> 6] & (1ull << (ev & 63u));
                    }
                }
                if (miss_bit != 0ull) miss_any.store(1u, std::memory_order_relaxed);
            };
            if (use_par_split) {
                pool.parallel_for_tid_min(n_blocks, 2u, [&](int32_t, int32_t, uint32_t b_beg, uint32_t b_end) {
                    const uint64_t b = static_cast<uint64_t>(b_beg) * block_elems;
                    const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(b_end) * block_elems);
                    if (b < e) split_check(b, e);
                });
            } else {
                split_check(0u, count);
            }
            if (miss_any.load(std::memory_order_relaxed) == 0u) {
                used_fast_hist = true;
            } else {
                std::memset(exp_counts, 0, sizeof(exp_counts));
                if (!skip_sm_buf && !probe_raw_sm) std::memset(sm_counts, 0, sizeof(sm_counts));
            }
        }
        if (!used_fast_hist) {
            const bool already_split = (fast_hist && count > 65536ull);
            if (use_par_split) {
                uint32_t* const ec_loc = g_tls_scratch.ec.ensure(static_cast<size_t>(use_nt) * 1024u);
                uint32_t* const sc_loc = (skip_sm_buf || probe_raw_sm) ? nullptr : g_tls_scratch.sc.ensure(static_cast<size_t>(use_nt) * 256u);
                if (!ec_loc || (!skip_sm_buf && !probe_raw_sm && !sc_loc)) return -4;
                std::memset(ec_loc, 0, static_cast<size_t>(use_nt) * 1024u * sizeof(uint32_t));
                if (sc_loc) {
                    std::memset(sc_loc, 0, static_cast<size_t>(use_nt) * 256u * sizeof(uint32_t));
                }
                int32_t used_nt = 1;
                pool.parallel_for_tid_min(n_blocks, 2u, [&](int32_t tid, int32_t nt, uint32_t b_beg, uint32_t b_end) {
                    if (tid == 0) used_nt = nt;
                    if (tid >= use_nt || b_beg >= b_end) return;
                    const uint64_t b = static_cast<uint64_t>(b_beg) * block_elems;
                    const uint64_t e = std::min<uint64_t>(count, static_cast<uint64_t>(b_end) * block_elems);
                    if (b >= e) return;
                    if (!already_split) {
                        if (skip_sm_buf) {
                            zexp_split_exp_only_slice(src_bf16 + b, e - b, exp_buf + b);
                        } else {
                            zexp_split_slice(src_bf16 + b, e - b, exp_buf + b, sm_buf + b);
                        }
                    }
                    uint32_t* const eb0 = ec_loc + static_cast<size_t>(tid) * 1024u;
                    uint32_t* const eb1 = eb0 + 256u;
                    uint32_t* const eb2 = eb0 + 512u;
                    uint32_t* const eb3 = eb0 + 768u;
                    uint64_t i = b;
                    for (; i + 4u <= e; i += 4u) {
                        eb0[exp_buf[i + 0u]] += 1u;
                        eb1[exp_buf[i + 1u]] += 1u;
                        eb2[exp_buf[i + 2u]] += 1u;
                        eb3[exp_buf[i + 3u]] += 1u;
                    }
                    for (; i < e; ++i) eb0[exp_buf[i]] += 1u;
                    if (sc_loc) {
                        uint32_t* const sb = sc_loc + static_cast<size_t>(tid) * 256u;
                        for (uint64_t j = b; j < e; j += sm_stride) sb[sm_buf[j]] += 1u;
                    }
                });
                for (int32_t t = 0; t < used_nt && t < use_nt; ++t) {
                    const uint32_t* const eb = ec_loc + static_cast<size_t>(t) * 1024u;
                    for (uint32_t s = 0u; s < 256u; ++s) {
                        exp_counts[s] += static_cast<uint64_t>(eb[s]) + eb[256u + s] + eb[512u + s] + eb[768u + s];
                    }
                    if (sc_loc) {
                        const uint32_t* const sb = sc_loc + static_cast<size_t>(t) * 256u;
                        for (uint32_t s = 0u; s < 256u; ++s) {
                            sm_counts[s] += static_cast<uint64_t>(sb[s]);
                        }
                    }
                }
            } else {
                if (!already_split) {
                    if (skip_sm_buf) {
                        zexp_split_exp_only_slice(src_bf16, count, exp_buf);
                    } else {
                        zexp_split_slice(src_bf16, count, exp_buf, sm_buf);
                    }
                }
                uint32_t ec4[4][256] = {};
                uint64_t i = 0u;
                for (; i + 4u <= count; i += 4u) {
                    ec4[0][exp_buf[i + 0u]] += 1u;
                    ec4[1][exp_buf[i + 1u]] += 1u;
                    ec4[2][exp_buf[i + 2u]] += 1u;
                    ec4[3][exp_buf[i + 3u]] += 1u;
                }
                for (; i < count; ++i) ec4[0][exp_buf[i]] += 1u;
                for (uint32_t s = 0u; s < 256u; ++s) {
                    exp_counts[s] = static_cast<uint64_t>(ec4[0][s]) + ec4[1][s] + ec4[2][s] + ec4[3][s];
                }
                if (!skip_sm_buf && !probe_raw_sm) {
                    for (uint64_t j = 0u; j < count; j += sm_stride) sm_counts[sm_buf[j]] += 1u;
                }
            }
        }
    }

    // 2. Entropy-gated plane bypass computed directly from the histograms (zero re-read!)
    const float h_exp = hist_entropy(exp_counts);
    const float h_sm  = (skip_sm_buf || probe_raw_sm) ? 8.0f : hist_entropy(sm_counts);
    uint8_t flags = 0u;
    if (h_exp > 7.80f) flags |= kNxarV5FlagRawExp;
    if (skip_sm_buf || probe_raw_sm || h_sm > 7.50f) flags |= kNxarV5FlagRawSm;
    const bool raw_exp = (flags & kNxarV5FlagRawExp) != 0u;
    const bool raw_sm  = (flags & kNxarV5FlagRawSm) != 0u;
    if (raw_exp && raw_sm) return 0; // Incompressible -> RAW_BYPASS (0 B expansion)

    // Safety floor when sm_counts was sampled (guarantees freq[s] >= 1 for every byte 0..255!)
    if (!raw_sm && !sm_exact) {
        for (uint32_t s = 0u; s < 256u; ++s) {
            if (sm_counts[s] == 0u) sm_counts[s] = 1u;
        }
    }

    uint32_t exp_nnz = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
        if (exp_counts[s] > 0u) ++exp_nnz;
    }

    struct NxarEnvPrefs {
        bool prefer_v7 = false;
        bool prefer_v8 = true;
    };
    const NxarEnvPrefs env_prefs = []() noexcept {
        bool env_v7_set = false;
        char env_v7_ch = '\0';
        bool env_v8_set = false;
        char env_v8_ch = '\0';
#if defined(_WIN32)
        char env_v7_buf[8] = {};
        if (::GetEnvironmentVariableA("NEXUS_NXAR_PREFER_V7", env_v7_buf, static_cast<DWORD>(sizeof(env_v7_buf))) > 0) {
            env_v7_set = true;
            env_v7_ch = env_v7_buf[0];
        }
        char env_v8_buf[8] = {};
        if (::GetEnvironmentVariableA("NEXUS_NXAR_PREFER_V8", env_v8_buf, static_cast<DWORD>(sizeof(env_v8_buf))) > 0) {
            env_v8_set = true;
            env_v8_ch = env_v8_buf[0];
        }
#else
        if (const char* env_v7 = std::getenv("NEXUS_NXAR_PREFER_V7")) {
            env_v7_set = true;
            env_v7_ch = env_v7[0];
        }
        if (const char* env_v8 = std::getenv("NEXUS_NXAR_PREFER_V8")) {
            env_v8_set = true;
            env_v8_ch = env_v8[0];
        }
#endif
        NxarEnvPrefs p{};
#if defined(NEXUS_NX_AVX2)
        p.prefer_v7 = env_v7_set && (env_v7_ch == '1');
#else
        p.prefer_v7 = !env_v7_set || (env_v7_ch != '0');
#endif
        const bool env_v7_override = env_v7_set && (env_v7_ch == '1');
        p.prefer_v8 = !env_v7_override && (!env_v8_set || (env_v8_ch != '0'));
        return p;
    }();

    const bool prefer_v8 = force_v8 || env_prefs.prefer_v8;
    const bool prefer_v7 = !force_v8 && env_prefs.prefer_v7;
    const uint64_t v8_min_count = force_v8 ? 1024ull : 262144ull;
    const bool use_v8 = !multi_wave && prefer_v8 && (count >= v8_min_count) && raw_sm && !raw_exp && (exp_nnz <= kTansMaxNnz);
    const bool use_v7 = !use_v8 && !multi_wave && prefer_v7 && (count >= 262144ull) && raw_sm && !raw_exp && (exp_nnz <= kTansMaxNnz);
    const bool use_v6 = !use_v8 && !use_v7 && (count >= 262144ull);

    // Keep v8 block count balanced across cores (e.g. 24 blocks = 12 pairs on 6T instead of 16/6 tail imbalance).
    if (use_v8 && count < 262144ull) {
        const uint64_t nb64k = (count + 65535ull) / 65536ull;
        if (nb64k >= 1ull && nb64k <= kMaxStackBlocks) {
            block_elems = 65536u;
            n_blocks = static_cast<uint32_t>(nb64k);
        }
    }

    // Exact max size for two sparse tables is 2 * (2 + 256*3) = 1540 bytes; sized at 1544 with overflow guard.
    RansEncTableV3 exp_tbl, sm_tbl;
    TansEncTableV7 tans_tbl;
    uint8_t tbl_hdr[1544];
    size_t tbl_hdr_len = 0u;
    if (use_v8 || use_v7) {
        tans_normalize_counts_10b(exp_counts, tans_tbl.freq);
        tans_build_enc_v7(tans_tbl);
        const size_t w = rans_write_sparse_table_buf(tbl_hdr, sizeof(tbl_hdr), tans_tbl.freq);
        if (w == 0u) return -3;
        tbl_hdr_len = w;
    } else {
        if (!raw_exp) {
            rans_normalize_counts(exp_counts, exp_tbl.freq, exp_tbl.start);
            rans_build_enc_v3(exp_tbl);
            const size_t w = rans_write_sparse_table_buf(tbl_hdr + tbl_hdr_len, sizeof(tbl_hdr) - tbl_hdr_len, exp_tbl.freq);
            if (w == 0u) return -3;
            tbl_hdr_len += w;
        }
        if (!raw_sm) {
            rans_normalize_counts(sm_counts, sm_tbl.freq, sm_tbl.start);
            rans_build_enc_v3(sm_tbl);
            const size_t w = rans_write_sparse_table_buf(tbl_hdr + tbl_hdr_len, sizeof(tbl_hdr) - tbl_hdr_len, sm_tbl.freq);
            if (w == 0u) return -3;
            tbl_hdr_len += w;
        }
    }

    const uint64_t hdr_total = 29ull + static_cast<uint64_t>(tbl_hdr_len);
    if (hdr_total >= raw_bytes) return 0;
    if (hdr_total > out_cap) return -2;
    uint8_t* const body_dst = out_buf + 29u;
    if (tbl_hdr_len > 0u) std::memcpy(body_dst, tbl_hdr, tbl_hdr_len);

    // 3. Encode blocks (v5: 16-lane, v6: dual 16-lane, v7: 4-stream tANS-10b, v8: 8-lane backward-LE tANS-10b) with L1-hot CRC32 fused!
    const uint32_t blk_hdr_bytes = use_v8
        ? kNxarV8BlkHdrBytes
        : (use_v7
            ? kNxarV7BlkHdrBytes
            : (use_v6
                ? (20u + (raw_exp ? 0u : 128u) + (raw_sm ? 0u : 128u) + 4u)
                : (12u + (raw_exp ? 0u : 64u)  + (raw_sm ? 0u : 64u)  + 4u)));
    const size_t exp_cap_u16 = raw_exp ? 0u : (static_cast<size_t>(block_elems) + (use_v8 ? 256u : 128u));
    const size_t sm_cap_u16  = raw_sm  ? 0u : (static_cast<size_t>(block_elems) + 128u);
    const size_t slot_u16_cap = exp_cap_u16 + sm_cap_u16;

    const uint32_t wave_blocks_cap = static_cast<uint32_t>(std::min<uint64_t>(n_blocks, kMaxStackBlocks));
    uint16_t* const blk_arena = g_tls_scratch.v5_blk_u16.ensure(static_cast<size_t>(wave_blocks_cap) * slot_u16_cap);
    if (!blk_arena) return -4;

    struct alignas(64) EncBlockV56 {
        uint32_t n_elems = 0u;
        uint32_t exp_len0 = 0u, exp_len1 = 0u;
        uint32_t sm_len0 = 0u,  sm_len1 = 0u;
        uint32_t exp_st0[16] = {}, exp_st1[16] = {};
        uint32_t sm_st0[16] = {},  sm_st1[16] = {};
        uint16_t tans_st[4] = {};
        uint16_t v8_st[8] = {};
        uint32_t v8_len[8] = {};
        uint8_t* v8_ptr[8] = {};
        uint8_t* tans_ptr = nullptr;
        uint16_t* exp_ptr0 = nullptr;
        uint16_t* exp_ptr1 = nullptr;
        uint16_t* sm_ptr0 = nullptr;
        uint16_t* sm_ptr1 = nullptr;
        uint64_t body_off = 0u;
        uint32_t c_exp = 0u;
        uint32_t crc_pay = 0u;
        uint32_t crc = 0u;
    };
    alignas(64) EncBlockV56 blocks[64];
    std::atomic<bool> tans_failed{false};

    const uint32_t crc_hdr = (tbl_hdr_len == 0u) ? 0u : crc32_ieee_fast(body_dst, static_cast<uint64_t>(tbl_hdr_len));
    uint64_t running_body_len = static_cast<uint64_t>(tbl_hdr_len);
    uint32_t crc_total = crc_hdr;

    for (uint32_t w_base = 0u; w_base < n_blocks; w_base += wave_blocks_cap) {
        const uint32_t w_n = std::min<uint32_t>(wave_blocks_cap, n_blocks - w_base);
        const uint64_t w_elem_base = static_cast<uint64_t>(w_base) * block_elems;
        const uint64_t w_elem_end = std::min<uint64_t>(count, w_elem_base + static_cast<uint64_t>(w_n) * block_elems);

        if (multi_wave) {
            if (w_n == 1u || use_nt <= 1) {
                if (skip_sm_buf) {
                    zexp_split_exp_only_slice(src_bf16 + w_elem_base, w_elem_end - w_elem_base, exp_buf);
                } else {
                    zexp_split_slice(src_bf16 + w_elem_base, w_elem_end - w_elem_base, exp_buf, sm_buf);
                }
            } else {
                pool.parallel_for_tid_min(w_n, 2u, [&](int32_t, int32_t, uint32_t lb, uint32_t le) {
                    const uint64_t off_l = static_cast<uint64_t>(lb) * block_elems;
                    const uint64_t end_l = std::min<uint64_t>(w_elem_end - w_elem_base, static_cast<uint64_t>(le) * block_elems);
                    if (off_l >= end_l) return;
                    if (skip_sm_buf) {
                        zexp_split_exp_only_slice(src_bf16 + w_elem_base + off_l, end_l - off_l, exp_buf + off_l);
                    } else {
                        zexp_split_slice(src_bf16 + w_elem_base + off_l, end_l - off_l, exp_buf + off_l, sm_buf + off_l);
                    }
                });
            }
        }

        auto enc_one = [&](uint32_t li) {
            const uint64_t l0 = static_cast<uint64_t>(li) * block_elems;
            const uint64_t g0 = w_elem_base + l0;
            const uint64_t g1 = std::min<uint64_t>(count, g0 + block_elems);
            const uint32_t n = static_cast<uint32_t>(g1 - g0);
            auto& blk = blocks[li];
            blk.n_elems = n;
            uint16_t* const base = blk_arena + static_cast<size_t>(li) * slot_u16_cap;

            if (use_v8) {
                const uint64_t lane_cap = ((static_cast<uint64_t>(n) + 7u) / 8u) * 2ull + 16ull;
                uint8_t* const tl_lanes = g_tls_scratch.v8_lane_tmp.ensure(static_cast<size_t>(8ull * lane_cap));
                if (!tl_lanes || !tans10_v8_encode_8lanes(
                        exp_buf + l0, n, tans_tbl,
                        tl_lanes, lane_cap,
                        blk.v8_st, blk.v8_len, blk.v8_ptr)) {
                    tans_failed.store(true, std::memory_order_relaxed);
                    return;
                }
                // Pack contiguously into blk_arena slot and compute c_exp while L1D/L2-hot in Pass 2!
                uint8_t* const packed = reinterpret_cast<uint8_t*>(base);
                uint64_t sum_l = 0ull;
                for (int l = 0; l < 8; ++l) {
                    if (blk.v8_len[l] > 0u) {
                        std::memcpy(packed + sum_l, blk.v8_ptr[l], blk.v8_len[l]);
                        sum_l += blk.v8_len[l];
                    }
                }
                blk.v8_ptr[0] = packed;
                blk.exp_len0 = static_cast<uint32_t>(sum_l);
                blk.exp_len1 = 0u;
                blk.sm_len0 = n;
                blk.sm_len1 = 0u;
                blk.c_exp = (sum_l > 0u) ? crc32_ieee_fast(packed, sum_l) : 0u;
                blk.crc_pay = 0u;
            } else if (use_v7) {
                const uint64_t pay_len = tans10_encode_raw_payload(
                    exp_buf + l0, n, tans_tbl,
                    reinterpret_cast<uint8_t*>(base),
                    static_cast<uint64_t>(exp_cap_u16) * 2ull,
                    blk.tans_st, &blk.tans_ptr);
                if (!blk.tans_ptr || (tans_tbl.is_const == 0u && pay_len == 0u)) {
                    tans_failed.store(true, std::memory_order_relaxed);
                    return;
                }
                blk.exp_len0 = static_cast<uint32_t>(pay_len);
                blk.exp_len1 = 0u;
                blk.sm_len0 = n;
                blk.sm_len1 = 0u;
                const uint32_t c_exp = (pay_len > 0u) ? crc32_ieee_fast(blk.tans_ptr, pay_len) : 0u;
                if (skip_sm_buf) {
                    blk.crc_pay = c_exp;
                } else {
                    const uint32_t c_sm = crc32_ieee_fast(sm_buf + l0, n);
                    blk.crc_pay = crc32_combine(c_exp, c_sm, n);
                }
            } else if (!use_v6) {
                uint32_t c_exp = 0u, c_sm = 0u;
                if (raw_exp) {
                    blk.exp_len0 = n;
                    c_exp = crc32_ieee_fast(exp_buf + l0, n);
                } else {
                    blk.exp_len0 = static_cast<uint32_t>(rans16_l16_encode_raw_payload(
                        exp_buf + l0, n, exp_tbl, base, exp_cap_u16, blk.exp_st0, &blk.exp_ptr0, 0u));
                    if (blk.exp_len0 > 0u) c_exp = crc32_ieee_fast(reinterpret_cast<const uint8_t*>(blk.exp_ptr0), blk.exp_len0);
                }
                if (raw_sm) {
                    blk.sm_len0 = n;
                    if (skip_sm_buf) {
                        blk.crc_pay = c_exp;
                    } else {
                        c_sm = crc32_ieee_fast(sm_buf + l0, n);
                        blk.crc_pay = crc32_combine(c_exp, c_sm, blk.sm_len0);
                    }
                } else {
                    blk.sm_len0 = static_cast<uint32_t>(rans16_l16_encode_raw_payload(
                        sm_buf + l0, n, sm_tbl, base + exp_cap_u16, sm_cap_u16, blk.sm_st0, &blk.sm_ptr0, 0u));
                    if (blk.sm_len0 > 0u) c_sm = crc32_ieee_fast(reinterpret_cast<const uint8_t*>(blk.sm_ptr0), blk.sm_len0);
                    blk.crc_pay = crc32_combine(c_exp, c_sm, blk.sm_len0);
                }
            } else {
                const uint32_t n0 = (n >= 32u) ? std::min<uint32_t>(n, (((n + 1u) >> 1) + 15u) & ~15u) : n;
                const uint32_t n1 = n - n0;
                uint32_t ce0 = 0u, ce1 = 0u, cs0 = 0u, cs1 = 0u;
                if (raw_exp) {
                    blk.exp_len0 = n0;
                    blk.exp_len1 = n1;
                    ce0 = crc32_ieee_fast(exp_buf + l0, n0);
                    if (n1 > 0u) ce1 = crc32_ieee_fast(exp_buf + l0 + n0, n1);
                } else {
                    const size_t e_cap0 = static_cast<size_t>(n0) + 64u;
                    blk.exp_len0 = static_cast<uint32_t>(rans16_l16_encode_raw_payload(
                        exp_buf + l0, n0, exp_tbl, base, e_cap0, blk.exp_st0, &blk.exp_ptr0, 0u));
                    if (blk.exp_len0 > 0u) ce0 = crc32_ieee_fast(reinterpret_cast<const uint8_t*>(blk.exp_ptr0), blk.exp_len0);
                    if (n1 > 0u) {
                        blk.exp_len1 = static_cast<uint32_t>(rans16_l16_encode_raw_payload(
                            exp_buf + l0 + n0, n1, exp_tbl, base + e_cap0, exp_cap_u16 - e_cap0, blk.exp_st1, &blk.exp_ptr1, 0u));
                        if (blk.exp_len1 > 0u) ce1 = crc32_ieee_fast(reinterpret_cast<const uint8_t*>(blk.exp_ptr1), blk.exp_len1);
                    } else {
                        for (int l = 0; l < 16; ++l) blk.exp_st1[l] = kRansL_v3;
                    }
                }
                if (raw_sm) {
                    blk.sm_len0 = n0;
                    blk.sm_len1 = n1;
                    if (skip_sm_buf) {
                        blk.crc_pay = crc32_combine(ce0, ce1, blk.exp_len1);
                    } else {
                        cs0 = crc32_ieee_fast(sm_buf + l0, n0);
                        if (n1 > 0u) cs1 = crc32_ieee_fast(sm_buf + l0 + n0, n1);
                        uint32_t cp = crc32_combine(ce0, ce1, blk.exp_len1);
                        cp = crc32_combine(cp, cs0, blk.sm_len0);
                        cp = crc32_combine(cp, cs1, blk.sm_len1);
                        blk.crc_pay = cp;
                    }
                } else {
                    uint16_t* const sbase = base + exp_cap_u16;
                    const size_t s_cap0 = static_cast<size_t>(n0) + 64u;
                    blk.sm_len0 = static_cast<uint32_t>(rans16_l16_encode_raw_payload(
                        sm_buf + l0, n0, sm_tbl, sbase, s_cap0, blk.sm_st0, &blk.sm_ptr0, 0u));
                    if (blk.sm_len0 > 0u) cs0 = crc32_ieee_fast(reinterpret_cast<const uint8_t*>(blk.sm_ptr0), blk.sm_len0);
                    if (n1 > 0u) {
                        blk.sm_len1 = static_cast<uint32_t>(rans16_l16_encode_raw_payload(
                            sm_buf + l0 + n0, n1, sm_tbl, sbase + s_cap0, sm_cap_u16 - s_cap0, blk.sm_st1, &blk.sm_ptr1, 0u));
                        if (blk.sm_len1 > 0u) cs1 = crc32_ieee_fast(reinterpret_cast<const uint8_t*>(blk.sm_ptr1), blk.sm_len1);
                    } else {
                        for (int l = 0; l < 16; ++l) blk.sm_st1[l] = kRansL_v3;
                    }
                    uint32_t cp = crc32_combine(ce0, ce1, blk.exp_len1);
                    cp = crc32_combine(cp, cs0, blk.sm_len0);
                    cp = crc32_combine(cp, cs1, blk.sm_len1);
                    blk.crc_pay = cp;
                }
            }
        };

        // Static block partitioning matches Pass 1 split -> keeps exp[l0..l1] & sm[l0..l1] L2-hot per core!
        if (w_n == 1u || use_nt <= 1) {
            for (uint32_t li = 0u; li < w_n; ++li) enc_one(li);
        } else {
            pool.parallel_for_tid_min(w_n, 2u, [&](int32_t, int32_t, uint32_t lb, uint32_t le) {
                for (uint32_t li = lb; li < le; ++li) enc_one(li);
            });
        }
        if (tans_failed.load(std::memory_order_relaxed)) return 0;

        for (uint32_t li = 0u; li < w_n; ++li) {
            blocks[li].body_off = running_body_len;
            running_body_len += static_cast<uint64_t>(blk_hdr_bytes) +
                blocks[li].exp_len0 + blocks[li].exp_len1 + blocks[li].sm_len0 + blocks[li].sm_len1;
        }
        const uint64_t cur_total_sz = 29ull + running_body_len;
        if (cur_total_sz >= raw_bytes) return 0; // Incompressible -> RAW_BYPASS
        if (cur_total_sz > out_cap) return -2;

        auto emit_block = [&](uint32_t li) {
            auto& blk = blocks[li];
            const uint64_t l0 = static_cast<uint64_t>(li) * block_elems;
            const uint64_t g0 = w_elem_base + l0;
            uint8_t* dst = body_dst + blk.body_off;
            uint32_t hp = 0u;
            if (use_v8) {
                write_u32_le_ptr(dst + hp, blk.n_elems); hp += 4u;
                for (int l = 0; l < 8; ++l) {
                    dst[hp++] = static_cast<uint8_t>(blk.v8_st[l] & 0xFFu);
                    dst[hp++] = static_cast<uint8_t>((blk.v8_st[l] >> 8) & 0xFFu);
                }
                for (int l = 0; l < 8; ++l) {
                    write_u32_le_ptr(dst + hp, blk.v8_len[l]); hp += 4u;
                }
                const uint32_t crc_off = hp;
                hp += 4u;
                uint8_t* const p_exp = dst + hp;
                uint8_t* p_out = p_exp;
                if (blk.exp_len0 > 0u) {
                    std::memcpy(p_out, blk.v8_ptr[0], blk.exp_len0);
                    p_out += blk.exp_len0;
                }
                uint32_t pay_crc = blk.c_exp;
                if (blk.sm_len0 > 0u) {
                    if (skip_sm_buf) {
                        const uint32_t c_sm = zexp_sm_only_crc32_slice(src_bf16 + g0, blk.sm_len0, p_out);
                        pay_crc = crc32_combine(blk.c_exp, c_sm, blk.sm_len0);
                    } else {
                        std::memcpy(p_out, sm_buf + l0, blk.sm_len0);
                        const uint32_t c_sm = crc32_ieee_fast(p_out, blk.sm_len0);
                        pay_crc = crc32_combine(blk.c_exp, c_sm, blk.sm_len0);
                    }
                }
                const uint32_t pay_len = blk.exp_len0 + blk.sm_len0;
                const uint32_t c_hdr0 = crc32_ieee_fast(dst, crc_off);
                const uint32_t bc = crc32_combine(c_hdr0, pay_crc, pay_len);
                write_u32_le_ptr(dst + crc_off, bc);
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, dst + crc_off, 4u);
                blk.crc = crc32_combine(c_hdr_full, pay_crc, pay_len);
            } else if (use_v7) {
                write_u32_le_ptr(dst + hp, blk.n_elems); hp += 4u;
                for (int l = 0; l < 4; ++l) {
                    dst[hp++] = static_cast<uint8_t>(blk.tans_st[l] & 0xFFu);
                    dst[hp++] = static_cast<uint8_t>((blk.tans_st[l] >> 8) & 0xFFu);
                }
                write_u32_le_ptr(dst + hp, blk.exp_len0); hp += 4u;
                const uint32_t crc_off = hp;
                hp += 4u;
                uint8_t* p_out = dst + hp;
                if (blk.exp_len0 > 0u) {
                    std::memcpy(p_out, blk.tans_ptr, blk.exp_len0);
                    p_out += blk.exp_len0;
                }
                uint32_t pay_crc = blk.crc_pay;
                if (blk.sm_len0 > 0u) {
                    if (skip_sm_buf) {
                        const uint32_t c_sm = zexp_sm_only_crc32_slice(src_bf16 + g0, blk.sm_len0, p_out);
                        pay_crc = crc32_combine(pay_crc, c_sm, blk.sm_len0);
                    } else {
                        std::memcpy(p_out, sm_buf + l0, blk.sm_len0);
                    }
                }
                const uint32_t pay_len = blk.exp_len0 + blk.sm_len0;
                const uint32_t c_hdr0 = crc32_ieee_fast(dst, crc_off);
                const uint32_t bc = crc32_combine(c_hdr0, pay_crc, pay_len);
                write_u32_le_ptr(dst + crc_off, bc);
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, dst + crc_off, 4u);
                blk.crc = crc32_combine(c_hdr_full, pay_crc, pay_len);
            } else if (!use_v6) {
                write_u32_le_ptr(dst + hp, blk.n_elems);  hp += 4u;
                write_u32_le_ptr(dst + hp, blk.exp_len0); hp += 4u;
                write_u32_le_ptr(dst + hp, blk.sm_len0);  hp += 4u;
                if (!raw_exp) {
                    for (int l = 0; l < 16; ++l) { write_u32_le_ptr(dst + hp, blk.exp_st0[l]); hp += 4u; }
                }
                if (!raw_sm) {
                    for (int l = 0; l < 16; ++l) { write_u32_le_ptr(dst + hp, blk.sm_st0[l]); hp += 4u; }
                }
                const uint32_t crc_off = hp;
                hp += 4u;
                uint8_t* p_out = dst + hp;
                if (blk.exp_len0 > 0u) {
                    std::memcpy(p_out, raw_exp ? static_cast<const void*>(exp_buf + l0)
                                               : static_cast<const void*>(blk.exp_ptr0), blk.exp_len0);
                    p_out += blk.exp_len0;
                }
                uint32_t pay_crc = blk.crc_pay;
                if (blk.sm_len0 > 0u) {
                    if (skip_sm_buf) {
                        const uint32_t c_sm = zexp_sm_only_crc32_slice(src_bf16 + g0, blk.sm_len0, p_out);
                        pay_crc = crc32_combine(pay_crc, c_sm, blk.sm_len0);
                    } else {
                        std::memcpy(p_out, raw_sm ? static_cast<const void*>(sm_buf + l0)
                                                  : static_cast<const void*>(blk.sm_ptr0), blk.sm_len0);
                    }
                }
                const uint32_t pay_len = blk.exp_len0 + blk.sm_len0;
                const uint32_t c_hdr0 = crc32_ieee_fast(dst, crc_off);
                const uint32_t bc = crc32_combine(c_hdr0, pay_crc, pay_len);
                write_u32_le_ptr(dst + crc_off, bc);
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, dst + crc_off, 4u);
                blk.crc = crc32_combine(c_hdr_full, pay_crc, pay_len);
            } else {
                write_u32_le_ptr(dst + hp, blk.n_elems);  hp += 4u;
                write_u32_le_ptr(dst + hp, blk.exp_len0); hp += 4u;
                write_u32_le_ptr(dst + hp, blk.exp_len1); hp += 4u;
                write_u32_le_ptr(dst + hp, blk.sm_len0);  hp += 4u;
                write_u32_le_ptr(dst + hp, blk.sm_len1);  hp += 4u;
                if (!raw_exp) {
                    for (int l = 0; l < 16; ++l) { write_u32_le_ptr(dst + hp, blk.exp_st0[l]); hp += 4u; }
                    for (int l = 0; l < 16; ++l) { write_u32_le_ptr(dst + hp, blk.exp_st1[l]); hp += 4u; }
                }
                if (!raw_sm) {
                    for (int l = 0; l < 16; ++l) { write_u32_le_ptr(dst + hp, blk.sm_st0[l]); hp += 4u; }
                    for (int l = 0; l < 16; ++l) { write_u32_le_ptr(dst + hp, blk.sm_st1[l]); hp += 4u; }
                }
                const uint32_t crc_off = hp;
                hp += 4u;
                uint8_t* p_out = dst + hp;
                if (raw_exp) {
                    const uint32_t el = blk.exp_len0 + blk.exp_len1;
                    if (el > 0u) { std::memcpy(p_out, exp_buf + l0, el); p_out += el; }
                } else {
                    if (blk.exp_len0 > 0u) { std::memcpy(p_out, blk.exp_ptr0, blk.exp_len0); p_out += blk.exp_len0; }
                    if (blk.exp_len1 > 0u) { std::memcpy(p_out, blk.exp_ptr1, blk.exp_len1); p_out += blk.exp_len1; }
                }
                uint32_t pay_crc = blk.crc_pay;
                if (raw_sm) {
                    const uint32_t sl = blk.sm_len0 + blk.sm_len1;
                    if (sl > 0u) {
                        if (skip_sm_buf) {
                            const uint32_t c_sm = zexp_sm_only_crc32_slice(src_bf16 + g0, sl, p_out);
                            pay_crc = crc32_combine(pay_crc, c_sm, sl);
                        } else {
                            std::memcpy(p_out, sm_buf + l0, sl);
                        }
                    }
                } else {
                    if (blk.sm_len0 > 0u) { std::memcpy(p_out, blk.sm_ptr0, blk.sm_len0); p_out += blk.sm_len0; }
                    if (blk.sm_len1 > 0u) { std::memcpy(p_out, blk.sm_ptr1, blk.sm_len1); }
                }
                const uint32_t pay_len = blk.exp_len0 + blk.exp_len1 + blk.sm_len0 + blk.sm_len1;
                const uint32_t c_hdr0 = crc32_ieee_fast(dst, crc_off);
                const uint32_t bc = crc32_combine(c_hdr0, pay_crc, pay_len);
                write_u32_le_ptr(dst + crc_off, bc);
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, dst + crc_off, 4u);
                blk.crc = crc32_combine(c_hdr_full, pay_crc, pay_len);
            }
        };

        if (w_n == 1u || use_nt <= 1) {
            for (uint32_t li = 0u; li < w_n; ++li) emit_block(li);
        } else {
            pool.parallel_for_tid_min(w_n, 2u, [&](int32_t, int32_t, uint32_t lb, uint32_t le) {
                for (uint32_t li = lb; li < le; ++li) emit_block(li);
            });
        }
        for (uint32_t li = 0u; li < w_n; ++li) {
            const uint64_t btot = static_cast<uint64_t>(blk_hdr_bytes) +
                blocks[li].exp_len0 + blocks[li].exp_len1 + blocks[li].sm_len0 + blocks[li].sm_len1;
            crc_total = crc32_combine(crc_total, blocks[li].crc, btot);
        }
    }

    const uint64_t body_len = running_body_len;
    const uint64_t total_sz = 29ull + body_len;

    std::memcpy(out_buf, "NXAR", 4u);
    write_u64_le_ptr(out_buf + 4u, count);
    out_buf[12u] = static_cast<uint8_t>(
        (use_v8 ? kNxarV8Tag : (use_v7 ? (kNxarV5Tag | kNxarV7Bit) : (use_v6 ? (kNxarV5Tag | kNxarV6Bit) : kNxarV5Tag))) | flags);
    write_u32_le_ptr(out_buf + 13u, n_blocks);
    write_u32_le_ptr(out_buf + 17u, crc_total);
    write_u64_le_ptr(out_buf + 21u, body_len);
    return static_cast<int64_t>(total_sz);
}

NEXUS_API int64_t nexus_rans_lohi_encode_bf16(
    const uint16_t* src_bf16,
    uint64_t count,
    uint8_t* out_buf,
    uint64_t out_cap
) {
    return nexus_rans_lohi_encode_bf16_ex(src_bf16, count, out_buf, out_cap, 0u);
}

NEXUS_API int32_t nexus_rans_lohi_decode_bf16_ex(
    const uint8_t* src_buf,
    uint64_t src_len,
    uint16_t* out_bf16,
    uint64_t out_count_cap,
    uint64_t* out_count,
    int32_t verify_crc,
    int32_t single_thread
) {
    if (!src_buf || !out_bf16 || src_len < 29u) return -1;
    if (std::memcmp(src_buf, "NXAR", 4u) != 0) return -2;

    const uint64_t count = read_u64_le(src_buf + 4u);
    const uint8_t tag = src_buf[12u];
    const bool is_v56 = (tag & kNxarV5Tag) == kNxarV5Tag;
    const bool is_v9 = (tag == kNxarV9Tag);
    const bool is_v8 = is_v56 && !is_v9 && ((tag & kNxarV8Tag) == kNxarV8Tag);
    const bool is_v7 = is_v56 && !is_v9 && !is_v8 && ((tag & kNxarV7Bit) != 0u);
    const bool is_v6 = is_v56 && !is_v9 && !is_v8 && !is_v7 && ((tag & kNxarV6Bit) != 0u);
    const bool is_v4 = !is_v56 && ((tag & kNxarV4Tag) == kNxarV4Tag);
    const bool is_v3 = !is_v56 && !is_v4 && ((tag & kNxarV3Flag) != 0u);
    const uint32_t n_top = is_v56 ? 0u : static_cast<uint32_t>(tag & 0x3Fu);
    const uint32_t n_blocks = read_u32_le(src_buf + 13u);
    const uint32_t crc_exp = read_u32_le(src_buf + 17u);
    const uint64_t body_len = read_u64_le(src_buf + 21u);

    if (count == 0u || count > out_count_cap || n_top > kRansMaxCtx ||
        n_blocks == 0u || body_len > src_len - 29u) {
        return -3;
    }

    const uint8_t* body = src_buf + 29u;
    const bool do_crc = (verify_crc != 0);
    const bool force_st = (single_thread != 0);
    auto& pool = nexus::io::nexus_global_spin_pool();
    const bool use_par = (!force_st && n_blocks > 1u && count >= 65536ull && pool.num_threads() > 1);

    uint64_t off = 0u;

    // ------------------------------------------------------------------------
    // NXAR v5 (0xF0..0xF3), v6 (0xF4..0xF7), v7 (0xF9), & v8 (0xFD backward-LE tANS-10b)
    // ------------------------------------------------------------------------
    if (is_v56) {
        const uint8_t flags = static_cast<uint8_t>(tag & 0x03u);
        if (is_v7 && (tag & kNxarV6Bit) != 0u) return -5;
        if (!is_v6 && !is_v7 && !is_v8 && !is_v9 && (tag & 0x0Cu) != 0u) return -5;
        if (is_v6 && (tag & 0x08u) != 0u) return -5;
        const bool raw_sm  = is_v9 || ((flags & kNxarV5FlagRawSm) != 0u);
        const bool raw_exp = !is_v9 && ((flags & kNxarV5FlagRawExp) != 0u);
        if (raw_exp && raw_sm) return -5;
        if ((is_v7 || is_v8) && (!raw_sm || raw_exp)) return -5;

        alignas(64) thread_local RansDecTableV3 tl_exp_tbl;
        alignas(64) thread_local RansDecTableV3 tl_sm_tbl;
        thread_local uint8_t tl_exp_hdr[770];
        thread_local uint16_t tl_exp_hdr_len = 0u;
        thread_local uint64_t tl_exp_hdr_hash = 0ull;
        thread_local uint8_t tl_sm_hdr[770];
        thread_local uint16_t tl_sm_hdr_len = 0u;
        thread_local uint64_t tl_sm_hdr_hash = 0ull;
        alignas(64) thread_local TansDecTableV7 tl_tans_tbl;
        thread_local uint8_t tl_tans_hdr[770];
        thread_local uint16_t tl_tans_hdr_len = 0u;
        thread_local uint64_t tl_tans_hdr_hash = 0ull;

        auto read_cached_v3_table = [&](RansDecTableV3& tbl, uint8_t c_hdr[770], uint16_t& c_len, uint64_t& c_hash) noexcept -> bool {
            if (off > body_len || body_len - off < 2u) return false;
            const uint16_t nnz = static_cast<uint16_t>(body[off] | (uint16_t(body[off + 1u]) << 8));
            if (nnz == 0u || nnz > 256u) return false;
            const uint64_t hdr_len = 2ull + static_cast<uint64_t>(nnz) * 3ull;
            if (hdr_len > body_len - off) return false;
            const uint64_t hdr_hash = hash_bytes_u64(body + off, hdr_len);
            if (c_len == hdr_len && c_hash == hdr_hash &&
                std::memcmp(c_hdr, body + off, static_cast<size_t>(hdr_len)) == 0) {
                off += hdr_len;
                return true;
            }
            const uint64_t start_off = off;
            if (!rans_read_sparse_table_v3(body, body_len, off, tbl) || (off - start_off) != hdr_len) return false;
            c_len = static_cast<uint16_t>(hdr_len);
            c_hash = hdr_hash;
            std::memcpy(c_hdr, body + start_off, static_cast<size_t>(hdr_len));
            return true;
        };

        if (is_v7 || is_v8 || is_v9) {
            if (body_len < 2u) return -6;
            const uint16_t nnz = static_cast<uint16_t>(body[0] | (uint16_t(body[1]) << 8));
            if (nnz == 0u || nnz > 256u) return -6;
            const uint64_t hdr_len = 2ull + static_cast<uint64_t>(nnz) * 3ull;
            if (hdr_len > body_len) return -6;
            const uint64_t hdr_hash = hash_bytes_u64(body, hdr_len);
            if (tl_tans_hdr_len == hdr_len && tl_tans_hdr_hash == hdr_hash &&
                std::memcmp(tl_tans_hdr, body, static_cast<size_t>(hdr_len)) == 0) {
                off = hdr_len;
            } else {
                if (!tans_read_sparse_table_v7(body, body_len, off, tl_tans_tbl) || off != hdr_len) return -6;
                tl_tans_hdr_len = static_cast<uint16_t>(hdr_len);
                tl_tans_hdr_hash = hdr_hash;
                std::memcpy(tl_tans_hdr, body, static_cast<size_t>(hdr_len));
            }
        } else {
            if (!raw_exp) {
                if (!read_cached_v3_table(tl_exp_tbl, tl_exp_hdr, tl_exp_hdr_len, tl_exp_hdr_hash)) return -6;
            }
            if (!raw_sm) {
                if (!read_cached_v3_table(tl_sm_tbl, tl_sm_hdr, tl_sm_hdr_len, tl_sm_hdr_hash)) return -7;
            }
        }
        const uint64_t tbl_end_off = off;
        const uint32_t blk_hdr_bytes = (is_v8 || is_v9)
            ? kNxarV8BlkHdrBytes
            : (is_v7
                ? kNxarV7BlkHdrBytes
                : (is_v6
                    ? (20u + (raw_exp ? 0u : 128u) + (raw_sm ? 0u : 128u) + 4u)
                    : (12u + (raw_exp ? 0u : 64u)  + (raw_sm ? 0u : 64u)  + 4u)));
        if (off > body_len || static_cast<uint64_t>(n_blocks) * blk_hdr_bytes > body_len - off) return -8;

        struct DecJobV5 {
            uint64_t out_off = 0u;
            uint32_t n_elems = 0u;
            uint32_t n0 = 0u, n1 = 0u;
            uint32_t exp_len0 = 0u, exp_len1 = 0u;
            uint32_t sm_len0 = 0u, sm_len1 = 0u;
            uint32_t exp_st0[16] = {}, exp_st1[16] = {};
            uint32_t sm_st0[16] = {}, sm_st1[16] = {};
            uint16_t tans_st[4] = {};
            uint16_t v8_st[8] = {};
            uint32_t v8_len[8] = {};
            uint32_t blk_crc = 0u;
            uint32_t crc_off = 0u;
            const uint8_t* raw_blk = nullptr;
            const uint8_t* exp_ptr0 = nullptr;
            const uint8_t* exp_ptr1 = nullptr;
            const uint8_t* sm_ptr0 = nullptr;
            const uint8_t* sm_ptr1 = nullptr;
        };
        DecJobV5 stack_jobs[64];
        std::vector<DecJobV5> heap_jobs;
        DecJobV5* const jobs = (n_blocks <= 64u)
            ? stack_jobs
            : (heap_jobs.resize(n_blocks), heap_jobs.data());

        uint64_t cursor = 0u;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            if (body_len - off < blk_hdr_bytes) return -8;
            const uint8_t* bh = body + off;
            uint32_t hp = 0u;
            auto& jb = jobs[bi];
            jb.raw_blk = bh;
            jb.out_off = cursor;
            const uint32_t n = read_u32_le(bh + hp); hp += 4u;
            if (n > count - cursor) return -9;
            jb.n_elems = n;
            if (is_v8 || is_v9) {
                for (int l = 0; l < 8; ++l) {
                    const uint16_t s = static_cast<uint16_t>(bh[hp] | (uint16_t(bh[hp + 1u]) << 8));
                    hp += 2u;
                    if (s >= kTansL || (tl_tans_tbl.is_const != 0u && s != 0u)) return -9;
                    jb.v8_st[l] = s;
                }
                uint64_t sum_len = 0ull;
                for (int l = 0; l < 8; ++l) {
                    const uint32_t ll = read_u32_le(bh + hp); hp += 4u;
                    if (tl_tans_tbl.is_const != 0u ? (ll != 0u) : (ll == 0u)) return -9;
                    jb.v8_len[l] = ll;
                    sum_len += ll;
                }
                jb.crc_off = hp;
                jb.blk_crc = read_u32_le(bh + hp); hp += 4u;
                off += blk_hdr_bytes;
                const uint64_t rem = body_len - off;
                if (sum_len > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
                    sum_len > rem || static_cast<uint64_t>(n) > rem - sum_len) {
                    return -9;
                }
                jb.n0 = n; jb.n1 = 0u;
                jb.exp_len0 = static_cast<uint32_t>(sum_len); jb.exp_len1 = 0u;
                jb.sm_len0 = n; jb.sm_len1 = 0u;
                if (is_v9) {
                    // v9 layout: sm_raw(n) first, then exp_lanes(sum_len)
                    jb.sm_ptr0 = body + off;
                    jb.exp_ptr0 = body + off + static_cast<uint64_t>(n);
                } else {
                    jb.exp_ptr0 = body + off;
                    jb.sm_ptr0 = body + off + sum_len;
                }
                off += sum_len + static_cast<uint64_t>(n);
            } else if (is_v7) {
                for (int l = 0; l < 4; ++l) {
                    const uint16_t s = static_cast<uint16_t>(bh[hp] | (uint16_t(bh[hp + 1u]) << 8));
                    hp += 2u;
                    if (s >= kTansL) return -9;
                    jb.tans_st[l] = s;
                }
                const uint32_t pl = read_u32_le(bh + hp); hp += 4u;
                jb.crc_off = hp;
                jb.blk_crc = read_u32_le(bh + hp); hp += 4u;
                jb.n0 = n; jb.n1 = 0u;
                jb.exp_len0 = pl; jb.exp_len1 = 0u;
                jb.sm_len0 = n;   jb.sm_len1 = 0u;
                off += blk_hdr_bytes;
                const uint64_t pay_len = static_cast<uint64_t>(pl) + static_cast<uint64_t>(n);
                if (pay_len > body_len - off) return -9;
                jb.exp_ptr0 = body + off;
                jb.sm_ptr0 = body + off + pl;
                off += pay_len;
            } else if (!is_v6) {
                const uint32_t el = read_u32_le(bh + hp); hp += 4u;
                const uint32_t sl = read_u32_le(bh + hp); hp += 4u;
                if (raw_exp ? (el != n) : ((el & 1u) != 0u)) return -9;
                if (raw_sm  ? (sl != n) : ((sl & 1u) != 0u)) return -9;
                jb.n0 = n; jb.n1 = 0u;
                jb.exp_len0 = el; jb.exp_len1 = 0u;
                jb.sm_len0 = sl;  jb.sm_len1 = 0u;
                if (!raw_exp) { for (int l = 0; l < 16; ++l) { jb.exp_st0[l] = read_u32_le(bh + hp); hp += 4u; } }
                if (!raw_sm)  { for (int l = 0; l < 16; ++l) { jb.sm_st0[l]  = read_u32_le(bh + hp); hp += 4u; } }
                jb.crc_off = hp;
                jb.blk_crc = read_u32_le(bh + hp); hp += 4u;
                off += blk_hdr_bytes;
                const uint64_t pay_len = static_cast<uint64_t>(el) + static_cast<uint64_t>(sl);
                if (pay_len > body_len - off) return -9;
                jb.exp_ptr0 = body + off;
                jb.sm_ptr0 = body + off + el;
                off += pay_len;
            } else {
                const uint32_t el0 = read_u32_le(bh + hp); hp += 4u;
                const uint32_t el1 = read_u32_le(bh + hp); hp += 4u;
                const uint32_t sl0 = read_u32_le(bh + hp); hp += 4u;
                const uint32_t sl1 = read_u32_le(bh + hp); hp += 4u;
                const uint32_t n0 = (n >= 32u) ? std::min<uint32_t>(n, (((n + 1u) >> 1) + 15u) & ~15u) : n;
                const uint32_t n1 = n - n0;
                if (raw_exp ? (el0 != n0 || el1 != n1) : (((el0 | el1) & 1u) != 0u || (n1 == 0u && el1 != 0u))) return -9;
                if (raw_sm  ? (sl0 != n0 || sl1 != n1) : (((sl0 | sl1) & 1u) != 0u || (n1 == 0u && sl1 != 0u))) return -9;
                jb.n0 = n0; jb.n1 = n1;
                jb.exp_len0 = el0; jb.exp_len1 = el1;
                jb.sm_len0 = sl0;  jb.sm_len1 = sl1;
                if (!raw_exp) {
                    for (int l = 0; l < 16; ++l) { jb.exp_st0[l] = read_u32_le(bh + hp); hp += 4u; }
                    for (int l = 0; l < 16; ++l) { jb.exp_st1[l] = read_u32_le(bh + hp); hp += 4u; }
                }
                if (!raw_sm) {
                    for (int l = 0; l < 16; ++l) { jb.sm_st0[l] = read_u32_le(bh + hp); hp += 4u; }
                    for (int l = 0; l < 16; ++l) { jb.sm_st1[l] = read_u32_le(bh + hp); hp += 4u; }
                }
                jb.crc_off = hp;
                jb.blk_crc = read_u32_le(bh + hp); hp += 4u;
                off += blk_hdr_bytes;
                const uint64_t pay_len = static_cast<uint64_t>(el0) + el1 + sl0 + sl1;
                if (pay_len > body_len - off) return -9;
                jb.exp_ptr0 = body + off;
                jb.exp_ptr1 = jb.exp_ptr0 + el0;
                jb.sm_ptr0  = jb.exp_ptr1 + el1;
                jb.sm_ptr1  = jb.sm_ptr0 + sl0;
                off += pay_len;
            }
            cursor += n;
        }
        if (cursor != count || off != body_len) return -10;

        std::atomic<bool> crc_ok{true};
        std::atomic<bool> all_ok{true};
        uint32_t stack_blk_crc[64];
        std::vector<uint32_t> heap_blk_crc;
        uint32_t* const blk_crcs = (!do_crc) ? nullptr
            : ((n_blocks <= 64u)
                ? stack_blk_crc
                : (heap_blk_crc.resize(n_blocks), heap_blk_crc.data()));
        const RansDecTableV3& exp_tbl = tl_exp_tbl;
        const RansDecTableV3& sm_tbl = tl_sm_tbl;
        const TansDecTableV7& tans_tbl = tl_tans_tbl;

        auto dec_sub = [&](const uint32_t* est, const uint8_t* ep, uint32_t el,
                           const uint32_t* sst, const uint8_t* sp, uint32_t sl,
                           uint16_t* dst, uint32_t n) noexcept -> bool {
            if (n == 0u) return el == 0u && sl == 0u;
            if (!raw_exp && !raw_sm) {
                return rans16_fused_zexp_decode(exp_tbl, est, ep, el, sm_tbl, sst, sp, sl, dst, n);
            } else if (!raw_exp && raw_sm) {
                return rans16_fused_zexp_decode_raw_sm(exp_tbl, est, ep, el, sp, dst, n);
            } else {
                return rans16_fused_zexp_decode_raw_exp(ep, sm_tbl, sst, sp, sl, dst, n);
            }
        };

        auto dec_one = [&](uint32_t bi) {
            const DecJobV5& jb = jobs[bi];
            uint16_t* dst = out_bf16 + jb.out_off;
            if ((is_v8 || is_v9) && do_crc) {
                // Fuse sm_raw PCLMULQDQ CRC32 inside decode loop (zero second read of sm_raw!).
                const uint32_t pay_len = jb.exp_len0 + jb.sm_len0;
                const uint32_t c_hdr0 = crc32_ieee_fast(jb.raw_blk, jb.crc_off);
                const uint32_t c_exp = (jb.exp_len0 > 0u) ? crc32_ieee_fast(jb.exp_ptr0, jb.exp_len0) : 0u;
                uint32_t c_sm = 0u;
                bool sm_crc_valid = false;
                const bool ok = tans10_v8_fused_zexp_decode_raw_sm(
                    tans_tbl, jb.v8_st, jb.exp_ptr0, jb.v8_len, jb.sm_ptr0, dst, jb.n_elems,
                    &c_sm, &sm_crc_valid);
                if (!sm_crc_valid) {
                    c_sm = (jb.sm_len0 > 0u) ? crc32_ieee_fast(jb.sm_ptr0, jb.sm_len0) : 0u;
                }
                const uint32_t c_pay = is_v9
                    ? crc32_combine(c_sm, c_exp, jb.exp_len0)
                    : crc32_combine(c_exp, c_sm, jb.sm_len0);
                const uint32_t bc = crc32_combine(c_hdr0, c_pay, pay_len);
                if (bc != jb.blk_crc) {
                    crc_ok.store(false, std::memory_order_relaxed);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, jb.raw_blk + jb.crc_off, 4u);
                blk_crcs[bi] = crc32_combine(c_hdr_full, c_pay, pay_len);
                if (!ok) all_ok.store(false, std::memory_order_relaxed);
                return;
            }
            if (do_crc) {
                const uint32_t pay_len = jb.exp_len0 + jb.exp_len1 + jb.sm_len0 + jb.sm_len1;
                const uint32_t c_hdr0 = crc32_ieee_fast(jb.raw_blk, jb.crc_off);
                const uint32_t c_pay = (pay_len > 0u) ? crc32_ieee_fast(jb.exp_ptr0, pay_len) : 0u;
                const uint32_t bc = crc32_combine(c_hdr0, c_pay, pay_len);
                if (bc != jb.blk_crc) {
                    crc_ok.store(false, std::memory_order_relaxed);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, jb.raw_blk + jb.crc_off, 4u);
                blk_crcs[bi] = crc32_combine(c_hdr_full, c_pay, pay_len);
            }
            bool ok = false;
            if (is_v8 || is_v9) {
                ok = tans10_v8_fused_zexp_decode_raw_sm(
                    tans_tbl, jb.v8_st, jb.exp_ptr0, jb.v8_len, jb.sm_ptr0, dst, jb.n_elems);
            } else if (is_v7) {
                ok = tans10_fused_zexp_decode_raw_sm(
                    tans_tbl, jb.tans_st, jb.exp_ptr0, jb.exp_len0, jb.sm_ptr0, dst, jb.n_elems);
            } else {
                ok = dec_sub(jb.exp_st0, jb.exp_ptr0, jb.exp_len0,
                             jb.sm_st0,  jb.sm_ptr0,  jb.sm_len0, dst, jb.n0);
                if (ok && is_v6 && jb.n1 > 0u) {
                    ok = dec_sub(jb.exp_st1, jb.exp_ptr1, jb.exp_len1,
                                 jb.sm_st1,  jb.sm_ptr1,  jb.sm_len1, dst + jb.n0, jb.n1);
                }
            }
            if (!ok) all_ok.store(false, std::memory_order_relaxed);
        };

        auto dec_pair_v8 = [&](uint32_t biA, uint32_t biB) {
            const DecJobV5& jA = jobs[biA];
            const DecJobV5& jB = jobs[biB];
            bool pair_ok = (jA.n_elems == jB.n_elems) && (jA.n_elems >= 32u) && (tans_tbl.is_const == 0u);
            if (pair_ok) {
                for (int l = 0; l < 8; ++l) {
                    if (jA.v8_len[l] < 9u || jB.v8_len[l] < 9u) { pair_ok = false; break; }
                }
            }
            if (!pair_ok) {
                dec_one(biA);
                if (!do_crc || crc_ok.load(std::memory_order_relaxed)) dec_one(biB);
                return;
            }
            uint16_t* dstA = out_bf16 + jA.out_off;
            uint16_t* dstB = out_bf16 + jB.out_off;
            if (do_crc) {
                const uint32_t pay_lenA = jA.exp_len0 + jA.sm_len0;
                const uint32_t pay_lenB = jB.exp_len0 + jB.sm_len0;
                const uint32_t c_hdr0A = crc32_ieee_fast(jA.raw_blk, jA.crc_off);
                const uint32_t c_hdr0B = crc32_ieee_fast(jB.raw_blk, jB.crc_off);
                const uint32_t c_expA = (jA.exp_len0 > 0u) ? crc32_ieee_fast(jA.exp_ptr0, jA.exp_len0) : 0u;
                const uint32_t c_expB = (jB.exp_len0 > 0u) ? crc32_ieee_fast(jB.exp_ptr0, jB.exp_len0) : 0u;
                uint32_t c_smA = 0u, c_smB = 0u;
                bool okCA = false, okCB = false;
                const bool ok = tans10_v8_fused_zexp_decode_pair_raw_sm(
                    tans_tbl,
                    jA.v8_st, jA.exp_ptr0, jA.v8_len, jA.sm_ptr0, dstA,
                    jB.v8_st, jB.exp_ptr0, jB.v8_len, jB.sm_ptr0, dstB,
                    jA.n_elems, &c_smA, &okCA, &c_smB, &okCB);
                if (!okCA) c_smA = (jA.sm_len0 > 0u) ? crc32_ieee_fast(jA.sm_ptr0, jA.sm_len0) : 0u;
                if (!okCB) c_smB = (jB.sm_len0 > 0u) ? crc32_ieee_fast(jB.sm_ptr0, jB.sm_len0) : 0u;
                const uint32_t c_payA = is_v9
                    ? crc32_combine(c_smA, c_expA, jA.exp_len0)
                    : crc32_combine(c_expA, c_smA, jA.sm_len0);
                const uint32_t c_payB = is_v9
                    ? crc32_combine(c_smB, c_expB, jB.exp_len0)
                    : crc32_combine(c_expB, c_smB, jB.sm_len0);
                if (crc32_combine(c_hdr0A, c_payA, pay_lenA) != jA.blk_crc ||
                    crc32_combine(c_hdr0B, c_payB, pay_lenB) != jB.blk_crc) {
                    crc_ok.store(false, std::memory_order_relaxed);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                const uint32_t c_hdrA = crc32_ieee_update(c_hdr0A, jA.raw_blk + jA.crc_off, 4u);
                const uint32_t c_hdrB = crc32_ieee_update(c_hdr0B, jB.raw_blk + jB.crc_off, 4u);
                blk_crcs[biA] = crc32_combine(c_hdrA, c_payA, pay_lenA);
                blk_crcs[biB] = crc32_combine(c_hdrB, c_payB, pay_lenB);
                if (!ok) all_ok.store(false, std::memory_order_relaxed);
            } else {
                const bool ok = tans10_v8_fused_zexp_decode_pair_raw_sm(
                    tans_tbl,
                    jA.v8_st, jA.exp_ptr0, jA.v8_len, jA.sm_ptr0, dstA,
                    jB.v8_st, jB.exp_ptr0, jB.v8_len, jB.sm_ptr0, dstB,
                    jA.n_elems, nullptr, nullptr, nullptr, nullptr);
                if (!ok) all_ok.store(false, std::memory_order_relaxed);
            }
        };

        const bool use_v8_pair = false;
        if (!use_par) {
            if (use_v8_pair) {
                uint32_t bi = 0u;
                for (; bi + 1u < n_blocks; bi += 2u) dec_pair_v8(bi, bi + 1u);
                if (bi < n_blocks) dec_one(bi);
            } else {
                for (uint32_t bi = 0u; bi < n_blocks; ++bi) dec_one(bi);
            }
        } else if (use_v8_pair) {
            const uint32_t n_pairs = n_blocks / 2u;
            const uint32_t has_odd = n_blocks & 1u;
            pool.parallel_for_decode_tid_min(
                n_pairs + has_odd, 1u,
                [&](int32_t, int32_t, uint32_t p_beg, uint32_t p_end) {
                    for (uint32_t pi = p_beg; pi < p_end; ++pi) {
                        if (pi < n_pairs) {
                            dec_pair_v8(pi * 2u, pi * 2u + 1u);
                        } else {
                            dec_one(n_blocks - 1u);
                        }
                        if (do_crc && !crc_ok.load(std::memory_order_relaxed)) break;
                    }
                });
        } else {
            pool.parallel_for_decode_steal_min(
                n_blocks, 2u, 1u,
                [&](int32_t, int32_t, uint32_t b_beg, uint32_t b_end) {
                    for (uint32_t bi = b_beg; bi < b_end; ++bi) {
                        dec_one(bi);
                        if (do_crc && !crc_ok.load(std::memory_order_relaxed)) break;
                    }
                });
        }
        if (do_crc && !crc_ok.load(std::memory_order_relaxed)) return -4;
        if (do_crc) {
            uint32_t check_crc = (tbl_end_off > 0u) ? crc32_ieee_fast(body, tbl_end_off) : 0u;
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                const uint64_t btot = static_cast<uint64_t>(blk_hdr_bytes) +
                    jobs[bi].exp_len0 + jobs[bi].exp_len1 + jobs[bi].sm_len0 + jobs[bi].sm_len1;
                check_crc = crc32_combine(check_crc, blk_crcs[bi], btot);
            }
            if (check_crc != crc_exp) return -4;
        }
        if (!all_ok.load(std::memory_order_relaxed)) return -11;
        if (out_count) *out_count = count;
        return 0;
    }

    if (n_top > body_len) return -5;
    uint8_t hi_to_ctx[256];
    std::memset(hi_to_ctx, static_cast<uint8_t>(n_top), sizeof(hi_to_ctx));
    for (uint32_t k = 0u; k < n_top; ++k) hi_to_ctx[body[off++]] = static_cast<uint8_t>(k);

    const uint32_t n_ctx = n_top + 1u;

    // ------------------------------------------------------------------------
    // NXAR v4: 8 independent sub-streams + thread_local compact split LUT + per-block CRC32
    // ------------------------------------------------------------------------
    if (is_v4) {
        thread_local RansDecTableV4 tl_hi_tbl;
        thread_local RansDecTableV4 tl_lo_tbls[kRansMaxCtx + 1u];
        if (!rans_read_sparse_table_v4(body, body_len, off, tl_hi_tbl)) return -6;
        for (uint32_t c = 0u; c < n_ctx; ++c) {
            if (!rans_read_sparse_table_v4(body, body_len, off, tl_lo_tbls[c])) return -7;
        }
        const uint64_t tbl_end_off = off;
        if (off > body_len || static_cast<uint64_t>(n_blocks) * kNxarV4BlockHdrBytes > body_len - off) return -8;

        struct DecJobV4 {
            uint64_t out_off = 0u;
            uint32_t n_elems = 0u;
            uint32_t st[8] = {};
            uint32_t blk_crc = 0u;
            const uint8_t* raw_blk = nullptr;
            const uint8_t* p[8] = {};
            const uint8_t* e[8] = {};
            uint32_t total_stream = 0u;
        };
        std::vector<DecJobV4> jobs(n_blocks);
        uint64_t cursor = 0u;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            if (body_len - off < kNxarV4BlockHdrBytes) return -8;
            const uint8_t* bh = body + off;
            const uint32_t n = read_u32_le(bh + 0u);
            if (n > count - cursor) return -9;
            jobs[bi].raw_blk = bh;
            jobs[bi].out_off = cursor;
            jobs[bi].n_elems = n;
            for (int l = 0; l < 8; ++l) jobs[bi].st[l] = read_u32_le(bh + 4u + l * 4u);
            uint64_t sum_len = 0u;
            for (int l = 0; l < 8; ++l) {
                const uint32_t lb = read_u32_le(bh + 36u + l * 4u);
                if ((lb & 1u) != 0u) return -9;
                sum_len += lb;
            }
            jobs[bi].blk_crc = read_u32_le(bh + 68u);
            off += kNxarV4BlockHdrBytes;
            if (sum_len > body_len - off) return -9;
            const uint8_t* lp = body + off;
            for (int l = 0; l < 8; ++l) {
                const uint32_t lb = read_u32_le(bh + 36u + l * 4u);
                jobs[bi].p[l] = lp;
                jobs[bi].e[l] = lp + lb;
                lp += lb;
            }
            jobs[bi].total_stream = static_cast<uint32_t>(sum_len);
            off += sum_len;
            cursor += n;
        }
        if (cursor != count || off != body_len) return -10;

        // NXAR v4: 8 independent sub-streams + thread_local compact split LUT + per-block CRC32
        std::atomic<bool> crc_ok{true};
        std::atomic<bool> all_ok{true};
        if (do_crc && tbl_end_off > body_len) return -10;

        const RansDecTableV4& hi_tbl = tl_hi_tbl;
        const RansDecTableV4* const lo_tbls = tl_lo_tbls;
        std::vector<uint32_t> full_blk_crc(do_crc ? n_blocks : 0u, 0u);

        auto dec_one = [&](uint32_t bi) {
            const DecJobV4& jb = jobs[bi];
            if (do_crc) {
                const uint32_t c_hdr0 = crc32_ieee_fast(jb.raw_blk, 68u);
                const uint32_t c_pay = (jb.total_stream > 0u)
                    ? crc32_ieee_fast(jb.raw_blk + kNxarV4BlockHdrBytes, jb.total_stream) : 0u;
                const uint32_t bc = crc32_combine(c_hdr0, c_pay, jb.total_stream);
                if (bc != jb.blk_crc) {
                    crc_ok.store(false, std::memory_order_relaxed);
                    all_ok.store(false, std::memory_order_relaxed);
                    return;
                }
                const uint32_t c_hdr_full = crc32_ieee_update(c_hdr0, jb.raw_blk + 68u, 4u);
                full_blk_crc[bi] = crc32_combine(c_hdr_full, c_pay, jb.total_stream);
            }
            uint32_t s0 = jb.st[0], s1 = jb.st[1], s2 = jb.st[2], s3 = jb.st[3];
            uint32_t s4 = jb.st[4], s5 = jb.st[5], s6 = jb.st[6], s7 = jb.st[7];
            uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};
            const uint8_t* p0 = jb.p[0], *p1 = jb.p[1], *p2 = jb.p[2], *p3 = jb.p[3];
            const uint8_t* p4 = jb.p[4], *p5 = jb.p[5], *p6 = jb.p[6], *p7 = jb.p[7];
            const uint8_t** ptrs[8] = {&p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7};
            uint16_t* dst = out_bf16 + jb.out_off;

            // Fast unguarded 8-lane loop with hoisted safe_iters (zero per-iter bounds checks)
            uint32_t idx = 0u;
            for (;;) {
                const uint32_t rem_el = (jb.n_elems - idx) >> 3;
                size_t min_b = static_cast<size_t>(jb.e[0] - p0);
                min_b = std::min(min_b, static_cast<size_t>(jb.e[1] - p1));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[2] - p2));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[3] - p3));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[4] - p4));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[5] - p5));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[6] - p6));
                min_b = std::min(min_b, static_cast<size_t>(jb.e[7] - p7));
                const uint32_t safe_iters = std::min(rem_el, static_cast<uint32_t>(min_b >> 2));
                if (safe_iters == 0u) break;
                for (uint32_t it = 0u; it < safe_iters; ++it) {
                    const uint8_t h0 = rans_get_v4_fast(s0, hi_tbl, p0);
                    const uint8_t h1 = rans_get_v4_fast(s1, hi_tbl, p1);
                    const uint8_t h2 = rans_get_v4_fast(s2, hi_tbl, p2);
                    const uint8_t h3 = rans_get_v4_fast(s3, hi_tbl, p3);
                    const uint8_t h4 = rans_get_v4_fast(s4, hi_tbl, p4);
                    const uint8_t h5 = rans_get_v4_fast(s5, hi_tbl, p5);
                    const uint8_t h6 = rans_get_v4_fast(s6, hi_tbl, p6);
                    const uint8_t h7 = rans_get_v4_fast(s7, hi_tbl, p7);
                    const uint8_t l0 = rans_get_v4_fast(s0, lo_tbls[hi_to_ctx[h0]], p0);
                    const uint8_t l1 = rans_get_v4_fast(s1, lo_tbls[hi_to_ctx[h1]], p1);
                    const uint8_t l2 = rans_get_v4_fast(s2, lo_tbls[hi_to_ctx[h2]], p2);
                    const uint8_t l3 = rans_get_v4_fast(s3, lo_tbls[hi_to_ctx[h3]], p3);
                    const uint8_t l4 = rans_get_v4_fast(s4, lo_tbls[hi_to_ctx[h4]], p4);
                    const uint8_t l5 = rans_get_v4_fast(s5, lo_tbls[hi_to_ctx[h5]], p5);
                    const uint8_t l6 = rans_get_v4_fast(s6, lo_tbls[hi_to_ctx[h6]], p6);
                    const uint8_t l7 = rans_get_v4_fast(s7, lo_tbls[hi_to_ctx[h7]], p7);
                    dst[idx + 0u] = static_cast<uint16_t>((uint16_t(h0) << 8) | uint16_t(l0));
                    dst[idx + 1u] = static_cast<uint16_t>((uint16_t(h1) << 8) | uint16_t(l1));
                    dst[idx + 2u] = static_cast<uint16_t>((uint16_t(h2) << 8) | uint16_t(l2));
                    dst[idx + 3u] = static_cast<uint16_t>((uint16_t(h3) << 8) | uint16_t(l3));
                    dst[idx + 4u] = static_cast<uint16_t>((uint16_t(h4) << 8) | uint16_t(l4));
                    dst[idx + 5u] = static_cast<uint16_t>((uint16_t(h5) << 8) | uint16_t(l5));
                    dst[idx + 6u] = static_cast<uint16_t>((uint16_t(h6) << 8) | uint16_t(l6));
                    dst[idx + 7u] = static_cast<uint16_t>((uint16_t(h7) << 8) | uint16_t(l7));
                    idx += 8u;
                }
            }
            bool ok = true;
            for (; idx < jb.n_elems; ++idx) {
                const uint32_t l = idx & 7u;
                const uint8_t hi = rans_get_v4_checked(*lanes[l], hi_tbl, *ptrs[l], jb.e[l], ok);
                const uint8_t lo = rans_get_v4_checked(*lanes[l], lo_tbls[hi_to_ctx[hi]], *ptrs[l], jb.e[l], ok);
                if (!ok) { all_ok.store(false, std::memory_order_relaxed); return; }
                dst[idx] = static_cast<uint16_t>((uint16_t(hi) << 8) | uint16_t(lo));
            }
            if (p0 != jb.e[0] || p1 != jb.e[1] || p2 != jb.e[2] || p3 != jb.e[3] ||
                p4 != jb.e[4] || p5 != jb.e[5] || p6 != jb.e[6] || p7 != jb.e[7]) {
                all_ok.store(false, std::memory_order_relaxed);
            }
        };

        if (!use_par) {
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
        if (do_crc && !crc_ok.load(std::memory_order_relaxed)) return -4;
        if (do_crc) {
            // Combine table CRC + already-computed per-block CRCs (zero re-read of payload!)
            uint32_t check_crc = crc32_ieee_fast(body, tbl_end_off);
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                check_crc = crc32_combine(check_crc, full_blk_crc[bi],
                                          static_cast<uint64_t>(kNxarV4BlockHdrBytes) + jobs[bi].total_stream);
            }
            if (check_crc != crc_exp) return -4;
        }
        if (!all_ok.load(std::memory_order_relaxed)) return -11;
        if (out_count) *out_count = count;
        return 0;
    }

    // Legacy v1/v2/v3 full-body CRC32 verification (skipped when verify_crc == 0)
    if (do_crc) {
        const uint32_t got_crc = force_st ? crc32_ieee_fast(body, body_len) : crc32_ieee_parallel(body, body_len);
        if (got_crc != crc_exp) return -4;
    }

    if (is_v3) {
        RansDecTableV3 hi_tbl;
        if (!rans_read_sparse_table_v3(body, body_len, off, hi_tbl)) return -6;
        std::vector<RansDecTableV3> lo_tbls(n_ctx);
        for (uint32_t c = 0u; c < n_ctx; ++c) {
            if (!rans_read_sparse_table_v3(body, body_len, off, lo_tbls[c])) return -7;
        }
        // Strict DoS guard BEFORE allocating jobs[n_blocks]
        if (off > body_len || static_cast<uint64_t>(n_blocks) * 40ull > body_len - off) return -8;

        struct DecJobV3 {
            uint64_t out_off = 0u;
            uint32_t n_elems = 0u;
            uint32_t st[8] = {};
            const uint8_t* ptr = nullptr;
            const uint8_t* end = nullptr;
        };
        std::vector<DecJobV3> jobs(n_blocks);
        uint64_t cursor = 0u;
        for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
            if (body_len - off < 40u) return -8;
            const uint32_t n = read_u32_le(body + off); off += 4u;
            for (int l = 0; l < 8; ++l) { jobs[bi].st[l] = read_u32_le(body + off); off += 4u; }
            const uint32_t bsz = read_u32_le(body + off); off += 4u;
            if ((bsz & 1u) != 0u || bsz > body_len - off || n > count - cursor) return -9;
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
            const DecJobV3& jb = jobs[bi];
            uint32_t s0 = jb.st[0], s1 = jb.st[1], s2 = jb.st[2], s3 = jb.st[3];
            uint32_t s4 = jb.st[4], s5 = jb.st[5], s6 = jb.st[6], s7 = jb.st[7];
            uint32_t* lanes[8] = {&s0, &s1, &s2, &s3, &s4, &s5, &s6, &s7};
            const uint8_t* ptr = jb.ptr;
            const uint8_t* const end = jb.end;
            uint16_t* dst = out_bf16 + jb.out_off;
            uint32_t idx = 0u;

            // Fast branchless loop: 8 lanes * 2 symbols (hi+lo) * 2 bytes <= 32 bytes guard.
            for (; idx + 8u <= jb.n_elems && static_cast<size_t>(end - ptr) >= 32u; idx += 8u) {
                const uint8_t h0 = rans_get_v3_fast(s0, hi_tbl, ptr);
                const uint8_t l0 = rans_get_v3_fast(s0, lo_tbls[hi_to_ctx[h0]], ptr);
                const uint8_t h1 = rans_get_v3_fast(s1, hi_tbl, ptr);
                const uint8_t l1 = rans_get_v3_fast(s1, lo_tbls[hi_to_ctx[h1]], ptr);
                const uint8_t h2 = rans_get_v3_fast(s2, hi_tbl, ptr);
                const uint8_t l2 = rans_get_v3_fast(s2, lo_tbls[hi_to_ctx[h2]], ptr);
                const uint8_t h3 = rans_get_v3_fast(s3, hi_tbl, ptr);
                const uint8_t l3 = rans_get_v3_fast(s3, lo_tbls[hi_to_ctx[h3]], ptr);
                const uint8_t h4 = rans_get_v3_fast(s4, hi_tbl, ptr);
                const uint8_t l4 = rans_get_v3_fast(s4, lo_tbls[hi_to_ctx[h4]], ptr);
                const uint8_t h5 = rans_get_v3_fast(s5, hi_tbl, ptr);
                const uint8_t l5 = rans_get_v3_fast(s5, lo_tbls[hi_to_ctx[h5]], ptr);
                const uint8_t h6 = rans_get_v3_fast(s6, hi_tbl, ptr);
                const uint8_t l6 = rans_get_v3_fast(s6, lo_tbls[hi_to_ctx[h6]], ptr);
                const uint8_t h7 = rans_get_v3_fast(s7, hi_tbl, ptr);
                const uint8_t l7 = rans_get_v3_fast(s7, lo_tbls[hi_to_ctx[h7]], ptr);
                dst[idx + 0u] = static_cast<uint16_t>((uint16_t(h0) << 8) | uint16_t(l0));
                dst[idx + 1u] = static_cast<uint16_t>((uint16_t(h1) << 8) | uint16_t(l1));
                dst[idx + 2u] = static_cast<uint16_t>((uint16_t(h2) << 8) | uint16_t(l2));
                dst[idx + 3u] = static_cast<uint16_t>((uint16_t(h3) << 8) | uint16_t(l3));
                dst[idx + 4u] = static_cast<uint16_t>((uint16_t(h4) << 8) | uint16_t(l4));
                dst[idx + 5u] = static_cast<uint16_t>((uint16_t(h5) << 8) | uint16_t(l5));
                dst[idx + 6u] = static_cast<uint16_t>((uint16_t(h6) << 8) | uint16_t(l6));
                dst[idx + 7u] = static_cast<uint16_t>((uint16_t(h7) << 8) | uint16_t(l7));
            }
            bool ok = true;
            for (; idx < jb.n_elems; ++idx) {
                uint32_t& st = *lanes[idx & 7u];
                const uint8_t hi = rans_get_v3_checked(st, hi_tbl, ptr, end, ok);
                const uint8_t lo = rans_get_v3_checked(st, lo_tbls[hi_to_ctx[hi]], ptr, end, ok);
                if (!ok) { all_ok.store(false, std::memory_order_relaxed); return; }
                dst[idx] = static_cast<uint16_t>((uint16_t(hi) << 8) | uint16_t(lo));
            }
            if (ptr != end) {
                all_ok.store(false, std::memory_order_relaxed);
            }
        };

        if (!use_par) {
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

    // Legacy NXAR v2 decode path (4-way interleaved 8-bit rANS)
    RansDecTable hi_tbl;
    if (!rans_read_sparse_table(body, body_len, off, hi_tbl)) return -6;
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

    if (!use_par) {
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

NEXUS_API int32_t nexus_rans_lohi_decode_bf16(
    const uint8_t* src_buf,
    uint64_t src_len,
    uint16_t* out_bf16,
    uint64_t out_count_cap,
    uint64_t* out_count
) {
    return nexus_rans_lohi_decode_bf16_ex(src_buf, src_len, out_bf16, out_count_cap, out_count, 1, 0);
}

// ============================================================================
// ZEXP-COMPACT Lossless Single-Table BF16 Codec ("NXZC3001", 32B header)
//   exp_codec/sm_codec: 0 = RAW, 1 = COMPACT_RANS8_12B
//   flags bit 0 (0x01) = RAW_BYPASS (body = raw count*2 LE bytes)
// ============================================================================
NEXUS_API int64_t nexus_zexp_compact_encode_bf16(
    const uint16_t* src_u16,
    uint64_t count,
    uint8_t* dst,
    uint64_t dst_cap,
    uint64_t* out_bytes
) {
    if (!src_u16 || !dst) return -1;
    const uint64_t raw_bytes = count * 2u;
    if (dst_cap < kZxcHeaderBytes + raw_bytes) return -2;

    if (count == 0u) {
        std::memcpy(dst, "NXZC3001", 8u);
        dst[8] = kZxcFlagRawBypass; dst[9] = kZxcCodecRaw; dst[10] = kZxcCodecRaw; dst[11] = 0u;
        write_u64_le_ptr(dst + 12u, 0u);
        write_u32_le_ptr(dst + 20u, 0u);
        write_u32_le_ptr(dst + 24u, 0u);
        write_u32_le_ptr(dst + 28u, 0u);
        if (out_bytes) *out_bytes = kZxcHeaderBytes;
        return static_cast<int64_t>(kZxcHeaderBytes);
    }

    const uint64_t r16_cap = count + 64u;
    uint8_t* const exp_buf = g_tls_scratch.exp.ensure(static_cast<size_t>(count));
    uint8_t* const sm_buf  = g_tls_scratch.sm.ensure(static_cast<size_t>(count));
    uint16_t* const r16_scr = g_tls_scratch.r16_scr.ensure(static_cast<size_t>(r16_cap));
    uint8_t* const exp_enc = g_tls_scratch.exp_enc.ensure(static_cast<size_t>(count));
    uint8_t* const sm_enc  = g_tls_scratch.sm_enc.ensure(static_cast<size_t>(count));
    if (!exp_buf || !sm_buf || !r16_scr || !exp_enc || !sm_enc) return -3;

    // Split BF16 into (exp8, sm8) using existing AVX2/NEON/scalar kernel
    zexp_split_slice(src_u16, count, exp_buf, sm_buf);

    uint8_t exp_codec = kZxcCodecRaw;
    uint64_t exp_bytes = count;
    const uint8_t* exp_src = exp_buf;
    // Try gather-free 8-lane tANS-10b (exp_codec=4) first when nnz <= 64 and count >= 256.
    if (count >= 256ull) {
        uint64_t ec[256] = {};
        for (uint64_t i = 0u; i < count; ++i) ec[exp_buf[i]] += 1u;
        uint32_t nnz = 0u;
        for (uint32_t s = 0u; s < 256u; ++s) { if (ec[s] > 0u) ++nnz; }
        if (nnz > 0u && nnz <= kTansMaxNnz) {
            TansEncTableV7 t_tbl;
            tans_normalize_counts_10b(ec, t_tbl.freq);
            tans_build_enc_v7(t_tbl);
            uint8_t t_hdr[776];
            const size_t t_hlen = rans_write_sparse_table_buf(t_hdr, sizeof(t_hdr), t_tbl.freq);
            const uint64_t lcap = ((count + 7u) / 8u) * 2ull + 16ull;
            uint8_t* const tl_lanes = g_tls_scratch.v8_lane_tmp.ensure(static_cast<size_t>(8ull * lcap));
            uint16_t st8[8] = {};
            uint32_t len8[8] = {};
            uint8_t* ptr8[8] = {};
            if (t_hlen > 0u && tl_lanes &&
                tans10_v8_encode_8lanes(exp_buf, count, t_tbl, tl_lanes, lcap, st8, len8, ptr8)) {
                uint64_t esum = 0ull;
                for (int l = 0; l < 8; ++l) esum += len8[l];
                const uint64_t tot_t = static_cast<uint64_t>(t_hlen) + 48ull + esum;
                // Ratio gate: require >= 1.12x exp savings so marginal pages emit RAW (zero decode!)
                if (tot_t * 112ull <= count * 100ull && tot_t <= count) {
                    uint64_t pos = 0ull;
                    std::memcpy(exp_enc + pos, t_hdr, t_hlen); pos += t_hlen;
                    for (int l = 0; l < 8; ++l) {
                        exp_enc[pos++] = static_cast<uint8_t>(st8[l] & 0xFFu);
                        exp_enc[pos++] = static_cast<uint8_t>((st8[l] >> 8) & 0xFFu);
                    }
                    for (int l = 0; l < 8; ++l) {
                        write_u32_le_ptr(exp_enc + pos, len8[l]); pos += 4u;
                    }
                    for (int l = 0; l < 8; ++l) {
                        if (len8[l] > 0u) { std::memcpy(exp_enc + pos, ptr8[l], len8[l]); pos += len8[l]; }
                    }
                    exp_codec = kZxcCodecTans10;
                    exp_bytes = tot_t;
                    exp_src = exp_enc;
                }
            }
        }
    }
    if (exp_codec == kZxcCodecRaw) {
        const uint64_t exp_comp = compact_rans16_encode_stream(exp_buf, count, exp_enc, count, r16_scr, r16_cap);
        if (exp_comp > 0u && exp_comp * 112ull <= count * 100ull) {
            exp_codec = kZxcCodecRans16;
            exp_bytes = exp_comp;
            exp_src = exp_enc;
        }
    }

    uint8_t sm_codec = kZxcCodecRaw;
    uint64_t sm_bytes = count;
    const uint8_t* sm_src = sm_buf;
    const float h_sm = fast_entropy_bytes(sm_buf, count);
    if (h_sm <= 7.5f) {
        const uint64_t sm_comp = compact_rans16_encode_stream(sm_buf, count, sm_enc, count, r16_scr, r16_cap);
        if (sm_comp > 0u && sm_comp < count) {
            sm_codec = kZxcCodecRans16;
            sm_bytes = sm_comp;
            sm_src = sm_enc;
        }
    }

    // Bounded expansion guarantee: if neither stream shrinks, emit RAW_BYPASS
    if (exp_bytes + sm_bytes >= raw_bytes) {
        const uint8_t* raw_ptr = reinterpret_cast<const uint8_t*>(src_u16);
        std::memcpy(dst + kZxcHeaderBytes, raw_ptr, static_cast<size_t>(raw_bytes));
        const uint32_t body_crc = crc32_ieee_fast(dst + kZxcHeaderBytes, raw_bytes);
        std::memcpy(dst, "NXZC3001", 8u);
        dst[8] = kZxcFlagRawBypass;
        dst[9] = kZxcCodecRaw;
        dst[10] = kZxcCodecRaw;
        dst[11] = 0u;
        write_u64_le_ptr(dst + 12u, count);
        write_u32_le_ptr(dst + 20u, static_cast<uint32_t>(raw_bytes));
        write_u32_le_ptr(dst + 24u, 0u);
        write_u32_le_ptr(dst + 28u, body_crc);
        const uint64_t tot = kZxcHeaderBytes + raw_bytes;
        if (out_bytes) *out_bytes = tot;
        return static_cast<int64_t>(tot);
    }

    const uint64_t body_len = exp_bytes + sm_bytes;
    const uint64_t total_len = kZxcHeaderBytes + body_len;
    if (total_len > dst_cap ||
        exp_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
        sm_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return -2;
    }

    uint8_t* body = dst + kZxcHeaderBytes;
    std::memcpy(body, exp_src, static_cast<size_t>(exp_bytes));
    std::memcpy(body + exp_bytes, sm_src, static_cast<size_t>(sm_bytes));
    const uint32_t body_crc = crc32_ieee_fast(body, body_len);

    std::memcpy(dst, "NXZC3001", 8u);
    dst[8] = 0u;
    dst[9] = exp_codec;
    dst[10] = sm_codec;
    dst[11] = 0u;
    write_u64_le_ptr(dst + 12u, count);
    write_u32_le_ptr(dst + 20u, static_cast<uint32_t>(exp_bytes));
    write_u32_le_ptr(dst + 24u, static_cast<uint32_t>(sm_bytes));
    write_u32_le_ptr(dst + 28u, body_crc);
    if (out_bytes) *out_bytes = total_len;
    return static_cast<int64_t>(total_len);
}

NEXUS_API int32_t nexus_zexp_compact_decode_bf16(
    const uint8_t* src,
    uint64_t src_bytes,
    uint16_t* dst_u16,
    uint64_t max_elems,
    uint64_t* out_elems,
    int32_t verify_crc
) {
    if (!src || !dst_u16 || src_bytes < kZxcHeaderBytes) return -1;
    if (std::memcmp(src, "NXZC3001", 8u) != 0) return -2;

    const uint8_t flags = src[8];
    const uint8_t exp_codec = src[9];
    const uint8_t sm_codec = src[10];
    const uint64_t count = read_u64_le(src + 12u);
    const uint32_t exp_bytes = read_u32_le(src + 20u);
    const uint32_t sm_bytes = read_u32_le(src + 24u);
    const uint32_t crc_exp = read_u32_le(src + 28u);

    if (count > max_elems) return -3;
    const uint64_t body_len = static_cast<uint64_t>(exp_bytes) + static_cast<uint64_t>(sm_bytes);
    if (body_len != src_bytes - kZxcHeaderBytes) return -4;

    const uint8_t* body = src + kZxcHeaderBytes;
    if (verify_crc != 0 && body_len > 0u) {
        if (crc32_ieee_fast(body, body_len) != crc_exp) return -5;
    }

    if (count == 0u) {
        if (out_elems) *out_elems = 0u;
        return 0;
    }

    if ((flags & kZxcFlagRawBypass) != 0u) {
        if (body_len != count * 2u) return -6;
        std::memcpy(dst_u16, body, static_cast<size_t>(count * 2u));
        if (out_elems) *out_elems = count;
        return 0;
    }

    const uint8_t* exp_ptr = body;
    const uint8_t* sm_ptr = body + exp_bytes;

    // Validate codec IDs first (return -9 / -12 for ZLIB=2 or unknown so caller falls back cleanly)
    if (exp_codec != kZxcCodecRaw && exp_codec != kZxcCodecRans8 &&
        exp_codec != kZxcCodecRans16 && exp_codec != kZxcCodecTans10) return -9;
    if (sm_codec != kZxcCodecRaw && sm_codec != kZxcCodecRans8 && sm_codec != kZxcCodecRans16) return -12;

    // Fast fused single-pass gather-free tANS-10b (exp_codec=4) with raw or compressed sm8
    if (exp_codec == kZxcCodecTans10) {
        const uint8_t* sm_src_eff = sm_ptr;
        if (sm_codec == kZxcCodecRaw) {
            if (sm_bytes != count) return -10;
        } else if (sm_codec == kZxcCodecRans8) {
            uint8_t* buf = g_tls_scratch.dec_sm.ensure(static_cast<size_t>(count));
            if (!buf || !compact_rans8_decode_stream(sm_ptr, sm_bytes, buf, count)) return -11;
            sm_src_eff = buf;
        } else {
            uint8_t* buf = g_tls_scratch.dec_sm.ensure(static_cast<size_t>(count));
            if (!buf || !compact_rans16_decode_stream(sm_ptr, sm_bytes, buf, count)) return -11;
            sm_src_eff = buf;
        }
        alignas(64) thread_local TansDecTableV7 tl_tt;
        thread_local uint8_t tl_th[770];
        thread_local uint16_t tl_tl = 0u;
        thread_local uint64_t tl_thash = 0ull;
        if (exp_bytes < 2u) return -8;
        const uint16_t nnz = static_cast<uint16_t>(exp_ptr[0] | (uint16_t(exp_ptr[1]) << 8));
        if (nnz == 0u || nnz > 256u) return -8;
        const uint64_t hlen = 2ull + static_cast<uint64_t>(nnz) * 3ull;
        if (hlen > exp_bytes || exp_bytes - hlen < 48u) return -8;
        const uint64_t hh = hash_bytes_u64(exp_ptr, hlen);
        uint64_t eo = 0u;
        if (tl_tl == hlen && tl_thash == hh && std::memcmp(tl_th, exp_ptr, static_cast<size_t>(hlen)) == 0) {
            eo = hlen;
        } else {
            if (!tans_read_sparse_table_v7(exp_ptr, exp_bytes, eo, tl_tt) || eo != hlen) return -8;
            tl_tl = static_cast<uint16_t>(eo);
            tl_thash = hh;
            std::memcpy(tl_th, exp_ptr, static_cast<size_t>(eo));
        }
        uint16_t init_st[8];
        uint32_t lane_len[8];
        for (int l = 0; l < 8; ++l) {
            const uint16_t s = static_cast<uint16_t>(exp_ptr[eo] | (uint16_t(exp_ptr[eo + 1u]) << 8));
            eo += 2u;
            if (s >= kTansL || (tl_tt.is_const != 0u && s != 0u)) return -8;
            init_st[l] = s;
        }
        uint64_t sum_l = 0ull;
        for (int l = 0; l < 8; ++l) {
            const uint32_t ll = read_u32_le(exp_ptr + eo); eo += 4u;
            if (tl_tt.is_const != 0u ? (ll != 0u) : (ll == 0u)) return -8;
            lane_len[l] = ll;
            sum_l += ll;
        }
        if (sum_l != exp_bytes - eo) return -8;
        if (!tans10_v8_fused_zexp_decode_raw_sm(tl_tt, init_st, exp_ptr + eo, lane_len, sm_src_eff, dst_u16, count)) {
            return -8;
        }
        if (out_elems) *out_elems = count;
        return 0;
    }

    // Fast fused single-pass decode + in-register zexp_merge for rANS16 streams (zero scratch buffers!)
    if (exp_codec == kZxcCodecRans16 && sm_codec == kZxcCodecRans16) {
        thread_local RansDecTableV3 tl_et, tl_st;
        uint64_t eo = 0u, so = 0u;
        if (!rans_read_sparse_table_v3(exp_ptr, exp_bytes, eo, tl_et) || exp_bytes - eo < 68u) return -8;
        if (!rans_read_sparse_table_v3(sm_ptr, sm_bytes, so, tl_st) || sm_bytes - so < 68u) return -11;
        uint32_t est[16], sst[16];
        for (int l = 0; l < 16; ++l) { est[l] = read_u32_le(exp_ptr + eo); eo += 4u; }
        const uint32_t ep_len = read_u32_le(exp_ptr + eo); eo += 4u;
        if (ep_len != exp_bytes - eo) return -8;
        for (int l = 0; l < 16; ++l) { sst[l] = read_u32_le(sm_ptr + so); so += 4u; }
        const uint32_t sp_len = read_u32_le(sm_ptr + so); so += 4u;
        if (sp_len != sm_bytes - so) return -11;
        if (!rans16_fused_zexp_decode(tl_et, est, exp_ptr + eo, ep_len,
                                      tl_st, sst, sm_ptr + so, sp_len, dst_u16, count)) {
            return -8;
        }
        if (out_elems) *out_elems = count;
        return 0;
    }
    if (exp_codec == kZxcCodecRans16 && sm_codec == kZxcCodecRaw) {
        if (sm_bytes != count) return -10;
        thread_local RansDecTableV3 tl_et;
        uint64_t eo = 0u;
        if (!rans_read_sparse_table_v3(exp_ptr, exp_bytes, eo, tl_et) || exp_bytes - eo < 68u) return -8;
        uint32_t est[16];
        for (int l = 0; l < 16; ++l) { est[l] = read_u32_le(exp_ptr + eo); eo += 4u; }
        const uint32_t ep_len = read_u32_le(exp_ptr + eo); eo += 4u;
        if (ep_len != exp_bytes - eo) return -8;
        if (!rans16_fused_zexp_decode_raw_sm(tl_et, est, exp_ptr + eo, ep_len, sm_ptr, dst_u16, count)) {
            return -8;
        }
        if (out_elems) *out_elems = count;
        return 0;
    }
    if (exp_codec == kZxcCodecRaw && sm_codec == kZxcCodecRans16) {
        if (exp_bytes != count) return -7;
        thread_local RansDecTableV3 tl_st;
        uint64_t so = 0u;
        if (!rans_read_sparse_table_v3(sm_ptr, sm_bytes, so, tl_st) || sm_bytes - so < 68u) return -11;
        uint32_t sst[16];
        for (int l = 0; l < 16; ++l) { sst[l] = read_u32_le(sm_ptr + so); so += 4u; }
        const uint32_t sp_len = read_u32_le(sm_ptr + so); so += 4u;
        if (sp_len != sm_bytes - so) return -11;
        if (!rans16_fused_zexp_decode_raw_exp(exp_ptr, tl_st, sst, sm_ptr + so, sp_len, dst_u16, count)) {
            return -11;
        }
        if (out_elems) *out_elems = count;
        return 0;
    }

    const uint8_t* exp_dec = nullptr;
    const uint8_t* sm_dec = nullptr;

    if (exp_codec == kZxcCodecRaw) {
        if (exp_bytes != count) return -7;
        exp_dec = exp_ptr;
    } else if (exp_codec == kZxcCodecRans8) {
        uint8_t* buf = g_tls_scratch.dec_exp.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans8_decode_stream(exp_ptr, exp_bytes, buf, count)) return -8;
        exp_dec = buf;
    } else {
        uint8_t* buf = g_tls_scratch.dec_exp.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans16_decode_stream(exp_ptr, exp_bytes, buf, count)) return -8;
        exp_dec = buf;
    }

    if (sm_codec == kZxcCodecRaw) {
        if (sm_bytes != count) return -10;
        sm_dec = sm_ptr;
    } else if (sm_codec == kZxcCodecRans8) {
        uint8_t* buf = g_tls_scratch.dec_sm.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans8_decode_stream(sm_ptr, sm_bytes, buf, count)) return -11;
        sm_dec = buf;
    } else {
        uint8_t* buf = g_tls_scratch.dec_sm.ensure(static_cast<size_t>(count));
        if (!buf || !compact_rans16_decode_stream(sm_ptr, sm_bytes, buf, count)) return -11;
        sm_dec = buf;
    }

    zexp_merge_slice(exp_dec, sm_dec, count, dst_u16);
    if (out_elems) *out_elems = count;
    return 0;
}

// ============================================================================
// Direct ZEXP-COMPACT (exp_codec=3, sm_codec=0) Fused Page Attention (0 32KiB tl_dec!)
// ============================================================================
// Pack args by pointer to avoid the LLVM/AppleClang arm64-apple-darwin tail-call bug
// where widening stacked uint32_t start_tok to uint64_t omits zeroing the upper 32 bits
// packed with head_dim at [sp+4].
struct ZxcAttendPageArgs {
    const uint8_t* payload;
    uint64_t payload_bytes;
    const float* q_scaled_f32;
    const int64_t* q_positions_or_null;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t num_q_tokens;
    uint32_t page_tokens;
    uint64_t start_tok;
    uint32_t head_dim;
    int32_t causal;
    double* io_m;
    double* io_l;
    float* io_o;
};

static int32_t zxc_attend_page_bf16_f32_impl(const ZxcAttendPageArgs& args) {
    const uint8_t* const payload = args.payload;
    const uint64_t payload_bytes = args.payload_bytes;
    const float* const q_scaled_f32 = args.q_scaled_f32;
    const int64_t* const q_positions_or_null = args.q_positions_or_null;
    const uint32_t num_q_heads = args.num_q_heads;
    const uint32_t num_kv_heads = args.num_kv_heads;
    const uint32_t num_q_tokens = args.num_q_tokens;
    const uint32_t page_tokens = args.page_tokens;
    const uint64_t start_tok = args.start_tok;
    const uint32_t head_dim = args.head_dim;
    const int32_t causal = args.causal;
    double* const io_m = args.io_m;
    double* const io_l = args.io_l;
    float* const io_o = args.io_o;
    if (!payload || !q_scaled_f32 || !io_m || !io_l || !io_o) return -1;
    if (start_tok > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - static_cast<uint64_t>(page_tokens)) {
        return -1;
    }
    if (num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u ||
        (num_q_heads % num_kv_heads) != 0u ||
        head_dim == 0u || (head_dim & 15u) != 0u ||
        head_dim > 256u || page_tokens > 256u) {
        return -4;
    }
    if (page_tokens == 0u) return 0;
    if (payload_bytes < kZxcHeaderBytes || std::memcmp(payload, "NXZC3001", 8u) != 0) return -2;

    const uint8_t flags = payload[8];
    const uint8_t exp_codec = payload[9];
    const uint8_t sm_codec = payload[10];
    if ((flags & kZxcFlagRawBypass) != 0u ||
        (exp_codec != kZxcCodecRans16 && exp_codec != kZxcCodecTans10) ||
        sm_codec != kZxcCodecRaw) {
        return -4;
    }
    if (exp_codec == kZxcCodecTans10) {
        const size_t q_elems = static_cast<size_t>(num_q_heads) * num_q_tokens * head_dim;
        float stack_ql[4096];
        std::vector<float> heap_ql;
        float* const ql = (q_elems <= 4096u) ? stack_ql : (heap_ql.resize(q_elems), heap_ql.data());
        constexpr float kLog2E = 1.44269504088896340736f;
        for (size_t i = 0u; i < q_elems; ++i) ql[i] = q_scaled_f32[i] * kLog2E;
        return nexus_zexp_compact_attend_page_gqa_f32_u64(
            payload, payload_bytes, ql, q_positions_or_null, nullptr, 0u,
            num_q_heads, num_kv_heads, num_q_tokens, page_tokens, start_tok, head_dim, causal,
            io_m, io_l, io_o, nullptr);
    }

    const uint64_t count = read_u64_le(payload + 12u);
    const uint32_t exp_bytes = read_u32_le(payload + 20u);
    const uint32_t sm_bytes = read_u32_le(payload + 24u);
    const uint64_t half_elems = static_cast<uint64_t>(num_kv_heads) * page_tokens * head_dim;
    const uint64_t total_elems = half_elems * 2ull;
    if (count != total_elems ||
        static_cast<uint64_t>(exp_bytes) + static_cast<uint64_t>(sm_bytes) != payload_bytes - kZxcHeaderBytes ||
        sm_bytes != count) {
        return -2;
    }

    const uint8_t* const body = payload + kZxcHeaderBytes;
    thread_local RansDecTableV3 tl_exp_tbl;
    thread_local uint8_t tl_exp_hdr[770];
    thread_local uint16_t tl_exp_hdr_len = 0u;
    thread_local uint64_t tl_exp_hdr_hash = 0ull;
    if (exp_bytes < 2u) return -2;
    const uint16_t exp_nnz = static_cast<uint16_t>(body[0] | (uint16_t(body[1]) << 8));
    if (exp_nnz == 0u || exp_nnz > 256u) return -2;
    const uint64_t exp_hdr_len = 2ull + static_cast<uint64_t>(exp_nnz) * 3ull;
    if (exp_hdr_len > exp_bytes || exp_bytes - exp_hdr_len < 68u) return -2;
    const uint64_t exp_hdr_hash = hash_bytes_u64(body, exp_hdr_len);
    uint64_t eo = 0u;
    if (tl_exp_hdr_len == exp_hdr_len && tl_exp_hdr_hash == exp_hdr_hash &&
        std::memcmp(tl_exp_hdr, body, static_cast<size_t>(exp_hdr_len)) == 0) {
        eo = exp_hdr_len;
    } else {
        if (!rans_read_sparse_table_v3(body, exp_bytes, eo, tl_exp_tbl) || exp_bytes - eo < 68u || eo != exp_hdr_len) return -2;
        tl_exp_hdr_len = static_cast<uint16_t>(eo);
        tl_exp_hdr_hash = exp_hdr_hash;
        std::memcpy(tl_exp_hdr, body, static_cast<size_t>(eo));
    }
    uint32_t est[16];
    for (int l = 0; l < 16; ++l) { est[l] = read_u32_le(body + eo); eo += 4u; }
    const uint32_t ep_len = read_u32_le(body + eo); eo += 4u;
    if (ep_len != exp_bytes - eo || (ep_len & 1u) != 0u) return -2;

    const uint8_t* exp_ptr = body + eo;
    const uint8_t* const exp_end = exp_ptr + ep_len;
    const uint8_t* sm_ptr = body + exp_bytes;

    const uint32_t q_group = num_q_heads / num_kv_heads;
    const uint32_t G_all = q_group * num_q_tokens;
    const uint32_t total_q = num_q_heads * num_q_tokens;
    const size_t sw_elems = static_cast<size_t>(total_q) * page_tokens;

    float stack_sw[8192];
    std::vector<float> heap_sw;
    float* const sw = (sw_elems <= 8192u) ? stack_sw : (heap_sw.resize(sw_elems), heap_sw.data());

#if defined(NEXUS_NX_AVX2)
    __m256i ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
    __m256i ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
    const int32_t* const e_lut = reinterpret_cast<const int32_t*>(tl_exp_tbl.lut);
    const __m256i v_80 = _mm256_set1_epi32(0x80);
    const __m256i v_7f = _mm256_set1_epi32(0x7F);
#endif
    bool ok = true;
    alignas(32) float tok_f32[256];

    auto decode_token_f32 = [&]() noexcept -> bool {
        for (uint32_t d = 0u; d < head_dim; d += 16u) {
#if defined(NEXUS_NX_AVX2)
            if (static_cast<uint64_t>(exp_end - exp_ptr) >= 32u) {
                __m256i e0, e1;
                rans16_step2_avx2(ex0, ex1, e_lut, exp_ptr, e0, e1);
                const __m128i sm16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_ptr));
                sm_ptr += 16u;
                const __m256i m0 = _mm256_cvtepu8_epi32(sm16);
                const __m256i m1 = _mm256_cvtepu8_epi32(_mm_srli_si128(sm16, 8));
                const __m256i bf0 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                    _mm256_slli_epi32(e0, 7)),
                    _mm256_and_si256(m0, v_7f));
                const __m256i bf1 = _mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                    _mm256_slli_epi32(e1, 7)),
                    _mm256_and_si256(m1, v_7f));
                _mm256_store_ps(tok_f32 + d, _mm256_castsi256_ps(_mm256_slli_epi32(bf0, 16)));
                _mm256_store_ps(tok_f32 + d + 8u, _mm256_castsi256_ps(_mm256_slli_epi32(bf1, 16)));
                continue;
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
#endif
            for (uint32_t l = 0u; l < 16u; ++l) {
                const uint16_t e = rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok);
                if (!ok) return false;
                const uint16_t sm = sm_ptr[l];
                const uint32_t bits = static_cast<uint32_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu)) << 16;
                std::memcpy(tok_f32 + d + l, &bits, 4u);
            }
            sm_ptr += 16u;
#if defined(NEXUS_NX_AVX2)
            ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
            ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
#endif
        }
        return true;
    };

    // Pass 1: Decode K [num_kv_heads, page_tokens, head_dim] token-by-token -> dot with q_scaled_f32
    // When G_all == 1 (AVX2), fuse K-dot directly in-register (zero tok_f32 stack bounce!).
#if defined(NEXUS_NX_AVX2)
    if (G_all == 1u) {
        const int64_t pos = (causal != 0 && q_positions_or_null)
            ? q_positions_or_null[0]
            : std::numeric_limits<int64_t>::max();
        for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
            const float* qv = q_scaled_f32 + static_cast<size_t>(kvh) * head_dim;
            for (uint32_t t = 0u; t < page_tokens; ++t) {
                const bool masked = (causal != 0) &&
                    (static_cast<int64_t>(start_tok) + static_cast<int64_t>(t) > pos);
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                float dot_tail = 0.0f;
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
                    if (static_cast<uint64_t>(exp_end - exp_ptr) >= 32u) {
                        __m256i e0, e1;
                        rans16_step2_avx2(ex0, ex1, e_lut, exp_ptr, e0, e1);
                        const __m128i sm16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_ptr));
                        sm_ptr += 16u;
                        if (!masked) {
                            const __m256i m0 = _mm256_cvtepu8_epi32(sm16);
                            const __m256i m1 = _mm256_cvtepu8_epi32(_mm_srli_si128(sm16, 8));
                            const __m256i bf0 = _mm256_or_si256(
                                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                                _mm256_slli_epi32(e0, 7)),
                                _mm256_and_si256(m0, v_7f));
                            const __m256i bf1 = _mm256_or_si256(
                                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                                _mm256_slli_epi32(e1, 7)),
                                _mm256_and_si256(m1, v_7f));
                            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d),
                                _mm256_castsi256_ps(_mm256_slli_epi32(bf0, 16)), acc0);
                            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 8u),
                                _mm256_castsi256_ps(_mm256_slli_epi32(bf1, 16)), acc1);
                        }
                        continue;
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const uint16_t e = rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok);
                        if (!ok) return -2;
                        if (!masked) {
                            const uint16_t sm = sm_ptr[l];
                            const uint32_t bits = static_cast<uint32_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu)) << 16;
                            float kv = 0.0f;
                            std::memcpy(&kv, &bits, 4u);
                            dot_tail += qv[d + l] * kv;
                        }
                    }
                    sm_ptr += 16u;
                    ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
                    ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
                }
                if (masked) {
                    sw[static_cast<size_t>(kvh) * page_tokens + t] = -std::numeric_limits<float>::infinity();
                } else {
                    const __m256 s = _mm256_add_ps(acc0, acc1);
                    const __m128 lo = _mm256_castps256_ps128(s);
                    const __m128 hi = _mm256_extractf128_ps(s, 1);
                    __m128 sum = _mm_add_ps(lo, hi);
                    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
                    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
                    sw[static_cast<size_t>(kvh) * page_tokens + t] = _mm_cvtss_f32(sum) + dot_tail;
                }
            }
        }
    } else
#endif
    for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
        const uint32_t q_base = kvh * G_all;
        for (uint32_t t = 0u; t < page_tokens; ++t) {
            if (!decode_token_f32()) return -2;
            const int64_t tok_pos = static_cast<int64_t>(start_tok) + static_cast<int64_t>(t);
            for (uint32_t g = 0u; g < G_all; ++g) {
                const uint32_t qt = g % num_q_tokens;
                if (causal != 0) {
                    const int64_t pos = q_positions_or_null ? q_positions_or_null[qt] : std::numeric_limits<int64_t>::max();
                    if (tok_pos > pos) {
                        sw[static_cast<size_t>(q_base + g) * page_tokens + t] = -std::numeric_limits<float>::infinity();
                        continue;
                    }
                }
                const float* qv = q_scaled_f32 + static_cast<size_t>(q_base + g) * head_dim;
                float dot = 0.0f;
#if defined(NEXUS_NX_AVX2)
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
                    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), _mm256_load_ps(tok_f32 + d), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 8u), _mm256_load_ps(tok_f32 + d + 8u), acc1);
                }
                const __m256 s = _mm256_add_ps(acc0, acc1);
                const __m128 lo = _mm256_castps256_ps128(s);
                const __m128 hi = _mm256_extractf128_ps(s, 1);
                __m128 sum = _mm_add_ps(lo, hi);
                sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
                sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
                dot = _mm_cvtss_f32(sum);
#else
                for (uint32_t d = 0u; d < head_dim; ++d) dot += qv[d] * tok_f32[d];
#endif
                sw[static_cast<size_t>(q_base + g) * page_tokens + t] = dot;
            }
        }
    }

    // Online softmax update & single io_o rescale per query before V pass
    for (uint32_t q_idx = 0u; q_idx < total_q; ++q_idx) {
        const uint32_t qt = q_idx % num_q_tokens;
        const int64_t pos = (causal != 0 && q_positions_or_null)
            ? q_positions_or_null[qt]
            : std::numeric_limits<int64_t>::max();
        float* const row = sw + static_cast<size_t>(q_idx) * page_tokens;
        double m_tile = -1e300;
        bool any = false;
        for (uint32_t t = 0u; t < page_tokens; ++t) {
            if (causal != 0 && static_cast<int64_t>(start_tok) + static_cast<int64_t>(t) > pos) {
                row[t] = 0.0f;
                continue;
            }
            const double sc = static_cast<double>(row[t]);
            if (!any || sc > m_tile) { m_tile = sc; any = true; }
        }
        if (!any) continue;

        const double m_old = io_m[q_idx];
        const double l_old = io_l[q_idx];
        const double m_new = (l_old > 0.0 && m_old > m_tile) ? m_old : m_tile;
        const double alpha = (l_old > 0.0) ? std::exp(m_old - m_new) : 0.0;
        double l_new = l_old * alpha;
        for (uint32_t t = 0u; t < page_tokens; ++t) {
            if (causal != 0 && static_cast<int64_t>(start_tok) + static_cast<int64_t>(t) > pos) {
                row[t] = 0.0f;
                continue;
            }
            const double w = std::exp(static_cast<double>(row[t]) - m_new);
            row[t] = static_cast<float>(w);
            l_new += w;
        }
        float* const o_ptr = io_o + static_cast<size_t>(q_idx) * head_dim;
        if (l_old <= 0.0) {
            std::memset(o_ptr, 0, static_cast<size_t>(head_dim) * sizeof(float));
        } else if (alpha != 1.0) {
            const float af = static_cast<float>(alpha);
#if defined(NEXUS_NX_AVX2)
            const __m256 va = _mm256_set1_ps(af);
            for (uint32_t d = 0u; d < head_dim; d += 8u) {
                _mm256_storeu_ps(o_ptr + d, _mm256_mul_ps(_mm256_loadu_ps(o_ptr + d), va));
            }
#else
            for (uint32_t d = 0u; d < head_dim; ++d) o_ptr[d] *= af;
#endif
        }
        io_m[q_idx] = m_new;
        io_l[q_idx] = l_new;
    }

    // Pass 2: Continue EXACT same ex0, ex1, exp_ptr, sm_ptr through V -> FMA directly into io_o
#if defined(NEXUS_NX_AVX2)
    if (G_all == 1u) {
        for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
            float* const o_ptr = io_o + static_cast<size_t>(kvh) * head_dim;
            for (uint32_t t = 0u; t < page_tokens; ++t) {
                const float w = sw[static_cast<size_t>(kvh) * page_tokens + t];
                const __m256 vw = _mm256_set1_ps(w);
                const bool nz = (w != 0.0f);
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
                    if (static_cast<uint64_t>(exp_end - exp_ptr) >= 32u) {
                        __m256i e0, e1;
                        rans16_step2_avx2(ex0, ex1, e_lut, exp_ptr, e0, e1);
                        const __m128i sm16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_ptr));
                        sm_ptr += 16u;
                        if (nz) {
                            const __m256i m0 = _mm256_cvtepu8_epi32(sm16);
                            const __m256i m1 = _mm256_cvtepu8_epi32(_mm_srli_si128(sm16, 8));
                            const __m256i bf0 = _mm256_or_si256(
                                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8),
                                                _mm256_slli_epi32(e0, 7)),
                                _mm256_and_si256(m0, v_7f));
                            const __m256i bf1 = _mm256_or_si256(
                                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8),
                                                _mm256_slli_epi32(e1, 7)),
                                _mm256_and_si256(m1, v_7f));
                            _mm256_storeu_ps(o_ptr + d, _mm256_fmadd_ps(vw,
                                _mm256_castsi256_ps(_mm256_slli_epi32(bf0, 16)),
                                _mm256_loadu_ps(o_ptr + d)));
                            _mm256_storeu_ps(o_ptr + d + 8u, _mm256_fmadd_ps(vw,
                                _mm256_castsi256_ps(_mm256_slli_epi32(bf1, 16)),
                                _mm256_loadu_ps(o_ptr + d + 8u)));
                        }
                        continue;
                    }
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        const uint16_t e = rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok);
                        if (!ok) return -2;
                        if (nz) {
                            const uint16_t sm = sm_ptr[l];
                            const uint32_t bits = static_cast<uint32_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu)) << 16;
                            float vv = 0.0f;
                            std::memcpy(&vv, &bits, 4u);
                            o_ptr[d + l] += w * vv;
                        }
                    }
                    sm_ptr += 16u;
                    ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
                    ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
                }
            }
        }
    } else
#endif
    for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
        const uint32_t q_base = kvh * G_all;
        for (uint32_t t = 0u; t < page_tokens; ++t) {
            if (!decode_token_f32()) return -2;
            for (uint32_t g = 0u; g < G_all; ++g) {
                const uint32_t q_idx = q_base + g;
                const float w = sw[static_cast<size_t>(q_idx) * page_tokens + t];
                if (w == 0.0f) continue;
                float* const o_ptr = io_o + static_cast<size_t>(q_idx) * head_dim;
#if defined(NEXUS_NX_AVX2)
                const __m256 vw = _mm256_set1_ps(w);
                for (uint32_t d = 0u; d < head_dim; d += 8u) {
                    _mm256_storeu_ps(o_ptr + d, _mm256_fmadd_ps(vw, _mm256_load_ps(tok_f32 + d), _mm256_loadu_ps(o_ptr + d)));
                }
#else
                for (uint32_t d = 0u; d < head_dim; ++d) o_ptr[d] += w * tok_f32[d];
#endif
            }
        }
    }
    return (exp_ptr == exp_end) ? 0 : -2;
}

NEXUS_API int32_t nexus_zexp_compact_attend_page_bf16_f32_u64(
    const uint8_t* payload, uint64_t payload_bytes,
    const float* q_scaled_f32, const int64_t* q_positions_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t page_tokens, uint64_t start_tok, uint32_t head_dim, int32_t causal,
    double* io_m, double* io_l, float* io_o
) {
    const ZxcAttendPageArgs args{
        payload, payload_bytes, q_scaled_f32, q_positions_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, page_tokens,
        start_tok, head_dim, causal, io_m, io_l, io_o
    };
    return zxc_attend_page_bf16_f32_impl(args);
}

NEXUS_API int32_t nexus_zexp_compact_attend_page_bf16_f32(
    const uint8_t* payload, uint64_t payload_bytes,
    const float* q_scaled_f32, const int64_t* q_positions_or_null,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t page_tokens, uint32_t start_tok, uint32_t head_dim, int32_t causal,
    double* io_m, double* io_l, float* io_o
) {
    const ZxcAttendPageArgs args{
        payload, payload_bytes, q_scaled_f32, q_positions_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, page_tokens,
        static_cast<uint64_t>(start_tok), head_dim, causal, io_m, io_l, io_o
    };
    return zxc_attend_page_bf16_f32_impl(args);
}

// Fast base-2 exp helpers (max rel error < 2e-7, exact 2^0 = 1.0, flushes < -126 to 0).
static inline float zxc_fast_exp2_f32(float u) noexcept {
    if (u < -126.0f) return 0.0f;
    if (u > 127.0f)  u = 127.0f;
    const float kf = std::floor(u + 0.5f);
    const float f = u - kf;
    float p = 0.00015403530393381608f;
    p = p * f + 0.0013333558146428443f;
    p = p * f + 0.009618129107628477f;
    p = p * f + 0.05550410866482158f;
    p = p * f + 0.2402265069591007f;
    p = p * f + 0.6931471805599453f;
    p = p * f + 1.0f;
    const uint32_t ki = static_cast<uint32_t>(static_cast<int32_t>(kf) + 127) << 23;
    float scale = 0.0f;
    std::memcpy(&scale, &ki, 4u);
    return p * scale;
}

#if defined(NEXUS_NX_AVX2)
static inline __m256 zxc_fast_exp2_8_avx2(__m256 u) noexcept {
    const __m256 lo_lim = _mm256_set1_ps(-126.0f);
    const __m256 hi_lim = _mm256_set1_ps(127.0f);
    const __m256 valid = _mm256_cmp_ps(u, lo_lim, _CMP_GE_OQ);
    u = _mm256_min_ps(hi_lim, _mm256_max_ps(lo_lim, u));
    const __m256 k_f = _mm256_round_ps(u, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 f = _mm256_sub_ps(u, k_f);
    __m256 p = _mm256_set1_ps(0.00015403530393381608f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.0013333558146428443f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009618129107628477f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05550410866482158f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.2402265069591007f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931471805599453f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k_f), _mm256_set1_epi32(127)), 23);
    return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(ki)), valid);
}

static inline float zxc_hsum256_ps(__m256 s) noexcept {
    const __m128 lo = _mm256_castps256_ps128(s);
    const __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    sum = _mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 1));
    return _mm_cvtss_f32(sum);
}
#endif

// GQA multi-query fused NXZC3001 decode + FlashAttention-2 (base-2 exp2, 4 active Qs/register tile,
// caller scratch buffer, zero tok_f32 bounce, skips zero-mask kvh dot/FMA while advancing rANS lanes).
NEXUS_API int32_t nexus_zexp_compact_attend_page_gqa_f32_u64(
    const uint8_t* payload, uint64_t payload_bytes,
    const float* q_scaled_log2e_f32, const int64_t* q_positions_or_null,
    const uint64_t* kvh_g_mask_or_null, uint32_t g_words,
    uint32_t num_q_heads, uint32_t num_kv_heads, uint32_t num_q_tokens,
    uint32_t page_tokens, uint64_t start_tok, uint32_t head_dim, int32_t causal,
    double* io_m, double* io_l, float* io_o,
    float* scratch_sw_or_null
) {
    if (!payload || !q_scaled_log2e_f32 || !io_m || !io_l || !io_o) return -1;
    if (start_tok > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - static_cast<uint64_t>(page_tokens)) {
        return -1;
    }
    if (num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u ||
        (num_q_heads % num_kv_heads) != 0u ||
        head_dim == 0u || (head_dim & 15u) != 0u ||
        head_dim > 256u || page_tokens > 256u) {
        return -4;
    }
    if (page_tokens == 0u) return 0;

    const uint32_t q_group = num_q_heads / num_kv_heads;
    const uint32_t G_all = q_group * num_q_tokens;
    const uint32_t need_g_words = (G_all + 63u) / 64u;
    if (kvh_g_mask_or_null && g_words < need_g_words) return -1;

    if (payload_bytes < kZxcHeaderBytes || std::memcmp(payload, "NXZC3001", 8u) != 0) return -2;
    const uint8_t flags = payload[8];
    const uint8_t exp_codec = payload[9];
    const uint8_t sm_codec = payload[10];
    if ((flags & kZxcFlagRawBypass) != 0u ||
        (exp_codec != kZxcCodecRans16 && exp_codec != kZxcCodecTans10) ||
        sm_codec != kZxcCodecRaw) {
        return -4;
    }

    const uint64_t count = read_u64_le(payload + 12u);
    const uint32_t exp_bytes = read_u32_le(payload + 20u);
    const uint32_t sm_bytes = read_u32_le(payload + 24u);
    const uint64_t half_elems = static_cast<uint64_t>(num_kv_heads) * page_tokens * head_dim;
    const uint64_t total_elems = half_elems * 2ull;
    if (count != total_elems ||
        static_cast<uint64_t>(exp_bytes) + static_cast<uint64_t>(sm_bytes) != payload_bytes - kZxcHeaderBytes ||
        sm_bytes != count) {
        return -2;
    }

    // Fast path for gather-free tANS-10b (exp_codec=4): decode into TLS BF16 buffer and register-tile attend!
    if (exp_codec == kZxcCodecTans10) {
        uint16_t* const kv_u16 = reinterpret_cast<uint16_t*>(g_tls_scratch.dec_exp.ensure(static_cast<size_t>(total_elems * 2ull)));
        if (!kv_u16) return -4;
        uint64_t got = 0ull;
        const int32_t drc = nexus_zexp_compact_decode_bf16(payload, payload_bytes, kv_u16, total_elems, &got, 0);
        if (drc != 0 || got != total_elems) return -2;

        const uint32_t q_group = num_q_heads / num_kv_heads;
        const uint32_t G_all = q_group * num_q_tokens;
        const uint32_t total_q = num_q_heads * num_q_tokens;
        const size_t sw_elems = static_cast<size_t>(total_q) * page_tokens;
        float stack_sw[8192];
        std::vector<float> heap_sw;
        float* const sw = scratch_sw_or_null
            ? scratch_sw_or_null
            : ((sw_elems <= 8192u) ? stack_sw : (heap_sw.resize(sw_elems), heap_sw.data()));

        const uint16_t* const k_all = kv_u16;
        const uint16_t* const v_all = kv_u16 + half_elems;
        const uint32_t need_g_words = (G_all + 63u) / 64u;
        uint32_t stack_ag[256];
        std::vector<uint32_t> heap_ag;
        uint32_t* const active_g = (G_all <= 256u) ? stack_ag : (heap_ag.resize(G_all), heap_ag.data());

        for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
            uint32_t n_act = 0u;
            if (!kvh_g_mask_or_null) {
                for (uint32_t g = 0u; g < G_all; ++g) active_g[g] = g;
                n_act = G_all;
            } else {
                const uint64_t* const gm = kvh_g_mask_or_null + static_cast<size_t>(kvh) * g_words;
                for (uint32_t w = 0u; w < need_g_words; ++w) {
                    uint64_t bits = gm[w];
                    if (w + 1u == need_g_words && (G_all & 63u) != 0u) bits &= (1ull << (G_all & 63u)) - 1ull;
                    while (bits != 0ull) {
                        const uint32_t b = static_cast<uint32_t>(std::countr_zero(bits));
                        bits &= bits - 1ull;
                        active_g[n_act++] = (w << 6) + b;
                    }
                }
            }
            if (n_act == 0u) continue;
            const uint32_t q_base = kvh * G_all;
            const uint16_t* const kh = k_all + static_cast<size_t>(kvh) * page_tokens * head_dim;
            const uint16_t* const vh = v_all + static_cast<size_t>(kvh) * page_tokens * head_dim;

            for (uint32_t ai = 0u; ai < n_act; ++ai) {
                const uint32_t g = active_g[ai];
                const uint32_t q_idx = q_base + g;
                const int64_t pos = (causal != 0 && q_positions_or_null)
                    ? q_positions_or_null[g % num_q_tokens] : std::numeric_limits<int64_t>::max();
                uint32_t eff_len = page_tokens;
                if (causal != 0) {
                    if (static_cast<int64_t>(start_tok) > pos) continue;
                    const int64_t avail = pos - static_cast<int64_t>(start_tok) + 1;
                    if (avail < static_cast<int64_t>(eff_len)) eff_len = static_cast<uint32_t>(avail);
                }
                if (eff_len == 0u) continue;
                const float* const qv = q_scaled_log2e_f32 + static_cast<size_t>(q_idx) * head_dim;
                float* const row = sw + static_cast<size_t>(q_idx) * page_tokens;
                double m_tile = -1e300;
                for (uint32_t t = 0u; t < eff_len; ++t) {
                    const uint16_t* const kt = kh + static_cast<size_t>(t) * head_dim;
                    float dot = 0.0f;
#if defined(NEXUS_NX_AVX2)
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    for (uint32_t d = 0u; d < head_dim; d += 16u) {
                        const __m256 kf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + d))), 16));
                        const __m256 kf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + d + 8u))), 16));
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), kf0, a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 8u), kf1, a1);
                    }
                    dot = zxc_hsum256_ps(_mm256_add_ps(a0, a1));
#else
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        const uint32_t bits = static_cast<uint32_t>(kt[d]) << 16;
                        float kv = 0.0f; std::memcpy(&kv, &bits, 4u);
                        dot += qv[d] * kv;
                    }
#endif
                    row[t] = dot;
                    if (static_cast<double>(dot) > m_tile) m_tile = static_cast<double>(dot);
                }
                const double m_old = io_m[q_idx];
                const double l_old = io_l[q_idx];
                const double m_new = (l_old > 0.0 && m_old > m_tile) ? m_old : m_tile;
                const float m_new_f = static_cast<float>(m_new);
                const float af = (l_old > 0.0) ? zxc_fast_exp2_f32(static_cast<float>(m_old - m_new)) : 0.0f;
                double l_new = l_old * static_cast<double>(af);
                uint32_t t = 0u;
#if defined(NEXUS_NX_AVX2)
                const __m256 vm = _mm256_set1_ps(m_new_f);
                __m256 vsum = _mm256_setzero_ps();
                for (; t + 8u <= eff_len; t += 8u) {
                    const __m256 w = zxc_fast_exp2_8_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + t), vm));
                    _mm256_storeu_ps(row + t, w);
                    vsum = _mm256_add_ps(vsum, w);
                }
                l_new += static_cast<double>(zxc_hsum256_ps(vsum));
#endif
                for (; t < eff_len; ++t) {
                    const float w = zxc_fast_exp2_f32(row[t] - m_new_f);
                    row[t] = w;
                    l_new += static_cast<double>(w);
                }
                float* const o_ptr = io_o + static_cast<size_t>(q_idx) * head_dim;
#if defined(NEXUS_NX_AVX2)
                // Keep o0..o7 register-tiled across t (no 64x io_o load/store churn per page!)
                const __m256 va = _mm256_set1_ps(af);
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
                    __m256 o0 = (l_old <= 0.0) ? _mm256_setzero_ps() : _mm256_mul_ps(_mm256_loadu_ps(o_ptr + d), va);
                    __m256 o1 = (l_old <= 0.0) ? _mm256_setzero_ps() : _mm256_mul_ps(_mm256_loadu_ps(o_ptr + d + 8u), va);
                    for (uint32_t tt = 0u; tt < eff_len; ++tt) {
                        const float wt = row[tt];
                        if (wt == 0.0f) continue;
                        const __m256 vw = _mm256_set1_ps(wt);
                        const uint16_t* const vt = vh + static_cast<size_t>(tt) * head_dim + d;
                        const __m256 vf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt))), 16));
                        const __m256 vf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(vt + 8u))), 16));
                        o0 = _mm256_fmadd_ps(vw, vf0, o0);
                        o1 = _mm256_fmadd_ps(vw, vf1, o1);
                    }
                    _mm256_storeu_ps(o_ptr + d, o0);
                    _mm256_storeu_ps(o_ptr + d + 8u, o1);
                }
#else
                if (l_old <= 0.0) std::memset(o_ptr, 0, static_cast<size_t>(head_dim) * sizeof(float));
                else if (af != 1.0f) { for (uint32_t d = 0u; d < head_dim; ++d) o_ptr[d] *= af; }
                for (uint32_t tt = 0u; tt < eff_len; ++tt) {
                    const float wt = row[tt];
                    if (wt == 0.0f) continue;
                    const uint16_t* const vt = vh + static_cast<size_t>(tt) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        const uint32_t bits = static_cast<uint32_t>(vt[d]) << 16;
                        float vv = 0.0f; std::memcpy(&vv, &bits, 4u);
                        o_ptr[d] += wt * vv;
                    }
                }
#endif
                io_m[q_idx] = m_new;
                io_l[q_idx] = l_new;
            }
        }
        return 0;
    }

    const uint8_t* const body = payload + kZxcHeaderBytes;
    alignas(64) thread_local RansDecTableV3 tl_exp_tbl;
    thread_local uint8_t tl_exp_hdr[770];
    thread_local uint16_t tl_exp_hdr_len = 0u;
    thread_local uint64_t tl_exp_hdr_hash = 0ull;
    if (exp_bytes < 2u) return -2;
    const uint16_t exp_nnz = static_cast<uint16_t>(body[0] | (uint16_t(body[1]) << 8));
    if (exp_nnz == 0u || exp_nnz > 256u) return -2;
    const uint64_t exp_hdr_len = 2ull + static_cast<uint64_t>(exp_nnz) * 3ull;
    if (exp_hdr_len > exp_bytes || exp_bytes - exp_hdr_len < 68u) return -2;
    const uint64_t exp_hdr_hash = hash_bytes_u64(body, exp_hdr_len);
    uint64_t eo = 0u;
    if (tl_exp_hdr_len == exp_hdr_len && tl_exp_hdr_hash == exp_hdr_hash &&
        std::memcmp(tl_exp_hdr, body, static_cast<size_t>(exp_hdr_len)) == 0) {
        eo = exp_hdr_len;
    } else {
        if (!rans_read_sparse_table_v3(body, exp_bytes, eo, tl_exp_tbl) || exp_bytes - eo < 68u || eo != exp_hdr_len) return -2;
        tl_exp_hdr_len = static_cast<uint16_t>(eo);
        tl_exp_hdr_hash = exp_hdr_hash;
        std::memcpy(tl_exp_hdr, body, static_cast<size_t>(eo));
    }
    uint32_t est[16];
    for (int l = 0; l < 16; ++l) { est[l] = read_u32_le(body + eo); eo += 4u; }
    const uint32_t ep_len = read_u32_le(body + eo); eo += 4u;
    if (ep_len != exp_bytes - eo || (ep_len & 1u) != 0u) return -2;

    const uint8_t* exp_ptr = body + eo;
    const uint8_t* const exp_end = exp_ptr + ep_len;
    const uint8_t* sm_ptr = body + exp_bytes;

    const uint32_t total_q = num_q_heads * num_q_tokens;
    const size_t sw_elems = static_cast<size_t>(total_q) * page_tokens;
    float stack_sw[8192];
    std::vector<float> heap_sw;
    float* const sw = scratch_sw_or_null
        ? scratch_sw_or_null
        : ((sw_elems <= 8192u) ? stack_sw : (heap_sw.resize(sw_elems), heap_sw.data()));

    uint32_t stack_ag[256];
    std::vector<uint32_t> heap_ag;
    uint32_t* const active_g = (G_all <= 256u) ? stack_ag : (heap_ag.resize(G_all), heap_ag.data());
    auto extract_active = [&](uint32_t kvh) noexcept -> uint32_t {
        if (!kvh_g_mask_or_null) {
            for (uint32_t g = 0u; g < G_all; ++g) active_g[g] = g;
            return G_all;
        }
        const uint64_t* const gm = kvh_g_mask_or_null + static_cast<size_t>(kvh) * g_words;
        uint32_t n_act = 0u;
        for (uint32_t w = 0u; w < need_g_words; ++w) {
            uint64_t bits = gm[w];
            if (w + 1u == need_g_words && (G_all & 63u) != 0u) {
                bits &= (1ull << (G_all & 63u)) - 1ull;
            }
            while (bits != 0ull) {
                const uint32_t b = static_cast<uint32_t>(std::countr_zero(bits));
                bits &= bits - 1ull;
                active_g[n_act++] = (w << 6) + b;
            }
        }
        return n_act;
    };

#if defined(NEXUS_NX_AVX2)
    __m256i ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
    __m256i ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
    const int32_t* const e_lut = reinterpret_cast<const int32_t*>(tl_exp_tbl.lut);
    const __m256i v_80 = _mm256_set1_epi32(0x80);
    const __m256i v_7f = _mm256_set1_epi32(0x7F);
    auto decode_chunk16_f32 = [&](__m256& out0, __m256& out1, bool& ok_ref) noexcept -> bool {
        if (static_cast<uint64_t>(exp_end - exp_ptr) >= 32u) {
            __m256i e0, e1;
            rans16_step2_avx2(ex0, ex1, e_lut, exp_ptr, e0, e1);
            const __m128i sm16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sm_ptr));
            sm_ptr += 16u;
            const __m256i m0 = _mm256_cvtepu8_epi32(sm16);
            const __m256i m1 = _mm256_cvtepu8_epi32(_mm_srli_si128(sm16, 8));
            const __m256i bf0 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m0, v_80), 8), _mm256_slli_epi32(e0, 7)),
                _mm256_and_si256(m0, v_7f));
            const __m256i bf1 = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi32(_mm256_and_si256(m1, v_80), 8), _mm256_slli_epi32(e1, 7)),
                _mm256_and_si256(m1, v_7f));
            out0 = _mm256_castsi256_ps(_mm256_slli_epi32(bf0, 16));
            out1 = _mm256_castsi256_ps(_mm256_slli_epi32(bf1, 16));
            return true;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
        alignas(32) float tmp16[16];
        for (uint32_t l = 0u; l < 16u; ++l) {
            const uint16_t e = rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok_ref);
            if (!ok_ref) return false;
            const uint16_t sm = sm_ptr[l];
            const uint32_t bits = static_cast<uint32_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu)) << 16;
            std::memcpy(tmp16 + l, &bits, 4u);
        }
        sm_ptr += 16u;
        ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
        ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
        out0 = _mm256_load_ps(tmp16);
        out1 = _mm256_load_ps(tmp16 + 8u);
        return true;
    };
    auto skip_chunk16 = [&](bool& ok_ref) noexcept -> bool {
        if (static_cast<uint64_t>(exp_end - exp_ptr) >= 32u) {
            __m256i e0, e1;
            rans16_step2_avx2(ex0, ex1, e_lut, exp_ptr, e0, e1);
            sm_ptr += 16u;
            return true;
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 0), ex0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(est + 8), ex1);
        for (uint32_t l = 0u; l < 16u; ++l) {
            (void)rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok_ref);
            if (!ok_ref) return false;
        }
        sm_ptr += 16u;
        ex0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 0));
        ex1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(est + 8));
        return true;
    };
#endif

    bool ok = true;
    // Scratch for n_active > 4 partial 16-lane dot accumulators (zero tok_f32 bounce!).
    alignas(32) float stack_qacc[16 * 16];
    std::vector<float> heap_qacc;

    // Pass 1: K-dot (register-tiled 4 active queries, zero tok_f32 bounce, skips zero-mask kvh).
    for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
        const uint32_t n_act = extract_active(kvh);
        const uint32_t q_base = kvh * G_all;
        if (n_act == 0u) {
            for (uint32_t t = 0u; t < page_tokens; ++t) {
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
#if defined(NEXUS_NX_AVX2)
                    if (!skip_chunk16(ok)) return -2;
#else
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        (void)rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok);
                        if (!ok) return -2;
                    }
                    sm_ptr += 16u;
#endif
                }
            }
            continue;
        }

#if defined(NEXUS_NX_AVX2)
        if (n_act == 1u) {
            const uint32_t q_idx = q_base + active_g[0];
            const float* const qv = q_scaled_log2e_f32 + static_cast<size_t>(q_idx) * head_dim;
            const int64_t pos = (causal != 0 && q_positions_or_null)
                ? q_positions_or_null[active_g[0] % num_q_tokens] : std::numeric_limits<int64_t>::max();
            float* const row = sw + static_cast<size_t>(q_idx) * page_tokens;
            for (uint32_t t = 0u; t < page_tokens; ++t) {
                const bool masked = (causal != 0) && (static_cast<int64_t>(start_tok) + static_cast<int64_t>(t) > pos);
                if (masked) {
                    for (uint32_t d = 0u; d < head_dim; d += 16u) { if (!skip_chunk16(ok)) return -2; }
                    row[t] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
                    __m256 kf0, kf1;
                    if (!decode_chunk16_f32(kf0, kf1, ok)) return -2;
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d), kf0, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qv + d + 8u), kf1, a1);
                }
                row[t] = zxc_hsum256_ps(_mm256_add_ps(a0, a1));
            }
        } else if (n_act <= 4u) {
            const float* qv[4] = {nullptr, nullptr, nullptr, nullptr};
            float* rows[4] = {nullptr, nullptr, nullptr, nullptr};
            int64_t qpos[4] = {};
            int64_t max_pos = std::numeric_limits<int64_t>::min();
            for (uint32_t ai = 0u; ai < n_act; ++ai) {
                const uint32_t q_idx = q_base + active_g[ai];
                qv[ai] = q_scaled_log2e_f32 + static_cast<size_t>(q_idx) * head_dim;
                rows[ai] = sw + static_cast<size_t>(q_idx) * page_tokens;
                qpos[ai] = (causal != 0 && q_positions_or_null)
                    ? q_positions_or_null[active_g[ai] % num_q_tokens] : std::numeric_limits<int64_t>::max();
                if (qpos[ai] > max_pos) max_pos = qpos[ai];
            }
            for (uint32_t t = 0u; t < page_tokens; ++t) {
                const int64_t tok_pos = static_cast<int64_t>(start_tok) + static_cast<int64_t>(t);
                if (causal != 0 && tok_pos > max_pos) {
                    for (uint32_t d = 0u; d < head_dim; d += 16u) { if (!skip_chunk16(ok)) return -2; }
                    for (uint32_t ai = 0u; ai < n_act; ++ai) rows[ai][t] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
                __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
                __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
                __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
                    __m256 kf0, kf1;
                    if (!decode_chunk16_f32(kf0, kf1, ok)) return -2;
                    a00 = _mm256_fmadd_ps(_mm256_loadu_ps(qv[0] + d), kf0, a00);
                    a01 = _mm256_fmadd_ps(_mm256_loadu_ps(qv[0] + d + 8u), kf1, a01);
                    a10 = _mm256_fmadd_ps(_mm256_loadu_ps(qv[1] + d), kf0, a10);
                    a11 = _mm256_fmadd_ps(_mm256_loadu_ps(qv[1] + d + 8u), kf1, a11);
                    if (n_act > 2u) {
                        a20 = _mm256_fmadd_ps(_mm256_loadu_ps(qv[2] + d), kf0, a20);
                        a21 = _mm256_fmadd_ps(_mm256_loadu_ps(qv[2] + d + 8u), kf1, a21);
                    }
                    if (n_act > 3u) {
                        a30 = _mm256_fmadd_ps(_mm256_loadu_ps(qv[3] + d), kf0, a30);
                        a31 = _mm256_fmadd_ps(_mm256_loadu_ps(qv[3] + d + 8u), kf1, a31);
                    }
                }
                rows[0][t] = (causal != 0 && tok_pos > qpos[0]) ? -std::numeric_limits<float>::infinity() : zxc_hsum256_ps(_mm256_add_ps(a00, a01));
                rows[1][t] = (causal != 0 && tok_pos > qpos[1]) ? -std::numeric_limits<float>::infinity() : zxc_hsum256_ps(_mm256_add_ps(a10, a11));
                if (n_act > 2u) rows[2][t] = (causal != 0 && tok_pos > qpos[2]) ? -std::numeric_limits<float>::infinity() : zxc_hsum256_ps(_mm256_add_ps(a20, a21));
                if (n_act > 3u) rows[3][t] = (causal != 0 && tok_pos > qpos[3]) ? -std::numeric_limits<float>::infinity() : zxc_hsum256_ps(_mm256_add_ps(a30, a31));
            }
        } else {
            float* const qacc = (n_act <= 16u) ? stack_qacc : (heap_qacc.resize(static_cast<size_t>(n_act) * 16u), heap_qacc.data());
            int64_t max_pos = std::numeric_limits<int64_t>::min();
            for (uint32_t ai = 0u; ai < n_act; ++ai) {
                const int64_t pos = (causal != 0 && q_positions_or_null)
                    ? q_positions_or_null[active_g[ai] % num_q_tokens] : std::numeric_limits<int64_t>::max();
                if (pos > max_pos) max_pos = pos;
            }
            for (uint32_t t = 0u; t < page_tokens; ++t) {
                const int64_t tok_pos = static_cast<int64_t>(start_tok) + static_cast<int64_t>(t);
                if (causal != 0 && tok_pos > max_pos) {
                    for (uint32_t d = 0u; d < head_dim; d += 16u) { if (!skip_chunk16(ok)) return -2; }
                    for (uint32_t ai = 0u; ai < n_act; ++ai) {
                        sw[static_cast<size_t>(q_base + active_g[ai]) * page_tokens + t] = -std::numeric_limits<float>::infinity();
                    }
                    continue;
                }
                std::memset(qacc, 0, static_cast<size_t>(n_act) * 16u * sizeof(float));
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
                    __m256 kf0, kf1;
                    if (!decode_chunk16_f32(kf0, kf1, ok)) return -2;
                    for (uint32_t ai = 0u; ai < n_act; ++ai) {
                        const float* const qv = q_scaled_log2e_f32 + static_cast<size_t>(q_base + active_g[ai]) * head_dim + d;
                        float* const ap = qacc + static_cast<size_t>(ai) * 16u;
                        _mm256_store_ps(ap, _mm256_fmadd_ps(_mm256_loadu_ps(qv), kf0, _mm256_load_ps(ap)));
                        _mm256_store_ps(ap + 8u, _mm256_fmadd_ps(_mm256_loadu_ps(qv + 8u), kf1, _mm256_load_ps(ap + 8u)));
                    }
                }
                for (uint32_t ai = 0u; ai < n_act; ++ai) {
                    const uint32_t g = active_g[ai];
                    const int64_t pos = (causal != 0 && q_positions_or_null)
                        ? q_positions_or_null[g % num_q_tokens] : std::numeric_limits<int64_t>::max();
                    float* const ap = qacc + static_cast<size_t>(ai) * 16u;
                    sw[static_cast<size_t>(q_base + g) * page_tokens + t] =
                        (causal != 0 && tok_pos > pos)
                            ? -std::numeric_limits<float>::infinity()
                            : zxc_hsum256_ps(_mm256_add_ps(_mm256_load_ps(ap), _mm256_load_ps(ap + 8u)));
                }
            }
        }
#else
        (void)stack_qacc; (void)heap_qacc;
        for (uint32_t t = 0u; t < page_tokens; ++t) {
            const int64_t tok_pos = static_cast<int64_t>(start_tok) + static_cast<int64_t>(t);
            for (uint32_t ai = 0u; ai < n_act; ++ai) {
                sw[static_cast<size_t>(q_base + active_g[ai]) * page_tokens + t] = 0.0f;
            }
            for (uint32_t d = 0u; d < head_dim; d += 16u) {
                float k16[16];
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint16_t e = rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok);
                    if (!ok) return -2;
                    const uint16_t sm = sm_ptr[l];
                    const uint32_t bits = static_cast<uint32_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu)) << 16;
                    std::memcpy(k16 + l, &bits, 4u);
                }
                sm_ptr += 16u;
                for (uint32_t ai = 0u; ai < n_act; ++ai) {
                    const uint32_t q_idx = q_base + active_g[ai];
                    const float* const qv = q_scaled_log2e_f32 + static_cast<size_t>(q_idx) * head_dim + d;
                    float s = 0.0f;
                    for (uint32_t l = 0u; l < 16u; ++l) s += qv[l] * k16[l];
                    sw[static_cast<size_t>(q_idx) * page_tokens + t] += s;
                }
            }
            if (causal != 0) {
                for (uint32_t ai = 0u; ai < n_act; ++ai) {
                    const uint32_t g = active_g[ai];
                    const int64_t pos = q_positions_or_null ? q_positions_or_null[g % num_q_tokens] : std::numeric_limits<int64_t>::max();
                    if (tok_pos > pos) sw[static_cast<size_t>(q_base + g) * page_tokens + t] = -std::numeric_limits<float>::infinity();
                }
            }
        }
#endif

        // Online base-2 softmax update + single io_o rescale for active queries in this kvh
        for (uint32_t ai = 0u; ai < n_act; ++ai) {
            const uint32_t g = active_g[ai];
            const uint32_t q_idx = q_base + g;
            const int64_t pos = (causal != 0 && q_positions_or_null)
                ? q_positions_or_null[g % num_q_tokens] : std::numeric_limits<int64_t>::max();
            float* const row = sw + static_cast<size_t>(q_idx) * page_tokens;
            uint32_t eff_len = page_tokens;
            if (causal != 0) {
                if (static_cast<int64_t>(start_tok) > pos) {
                    std::memset(row, 0, static_cast<size_t>(page_tokens) * sizeof(float));
                    continue;
                }
                const int64_t avail = pos - static_cast<int64_t>(start_tok) + 1;
                if (avail < static_cast<int64_t>(eff_len)) eff_len = static_cast<uint32_t>(avail);
            }
            if (eff_len == 0u) continue;
            double m_tile = -1e300;
            for (uint32_t t = 0u; t < eff_len; ++t) {
                const double sc = static_cast<double>(row[t]);
                if (sc > m_tile) m_tile = sc;
            }
            const double m_old = io_m[q_idx];
            const double l_old = io_l[q_idx];
            const double m_new = (l_old > 0.0 && m_old > m_tile) ? m_old : m_tile;
            const float m_new_f = static_cast<float>(m_new);
            const double alpha = (l_old > 0.0) ? static_cast<double>(zxc_fast_exp2_f32(static_cast<float>(m_old - m_new))) : 0.0;
            double l_new = l_old * alpha;
            uint32_t t = 0u;
#if defined(NEXUS_NX_AVX2)
            const __m256 vm = _mm256_set1_ps(m_new_f);
            __m256 vsum = _mm256_setzero_ps();
            for (; t + 8u <= eff_len; t += 8u) {
                const __m256 w = zxc_fast_exp2_8_avx2(_mm256_sub_ps(_mm256_loadu_ps(row + t), vm));
                _mm256_storeu_ps(row + t, w);
                vsum = _mm256_add_ps(vsum, w);
            }
            l_new += static_cast<double>(zxc_hsum256_ps(vsum));
#endif
            for (; t < eff_len; ++t) {
                const float w = zxc_fast_exp2_f32(row[t] - m_new_f);
                row[t] = w;
                l_new += static_cast<double>(w);
            }
            if (eff_len < page_tokens) {
                std::memset(row + eff_len, 0, static_cast<size_t>(page_tokens - eff_len) * sizeof(float));
            }
            float* const o_ptr = io_o + static_cast<size_t>(q_idx) * head_dim;
            if (l_old <= 0.0) {
                std::memset(o_ptr, 0, static_cast<size_t>(head_dim) * sizeof(float));
            } else if (alpha != 1.0) {
                const float af = static_cast<float>(alpha);
#if defined(NEXUS_NX_AVX2)
                const __m256 va = _mm256_set1_ps(af);
                for (uint32_t d = 0u; d < head_dim; d += 8u) {
                    _mm256_storeu_ps(o_ptr + d, _mm256_mul_ps(_mm256_loadu_ps(o_ptr + d), va));
                }
#else
                for (uint32_t d = 0u; d < head_dim; ++d) o_ptr[d] *= af;
#endif
            }
            io_m[q_idx] = m_new;
            io_l[q_idx] = l_new;
        }
    }

    // Pass 2: Continue exact rANS state through V -> FMA directly into io_o (zero tok_f32 bounce!)
    for (uint32_t kvh = 0u; kvh < num_kv_heads; ++kvh) {
        const uint32_t n_act = extract_active(kvh);
        const uint32_t q_base = kvh * G_all;
        if (n_act == 0u) {
            for (uint32_t t = 0u; t < page_tokens; ++t) {
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
#if defined(NEXUS_NX_AVX2)
                    if (!skip_chunk16(ok)) return -2;
#else
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        (void)rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok);
                        if (!ok) return -2;
                    }
                    sm_ptr += 16u;
#endif
                }
            }
            continue;
        }
        for (uint32_t t = 0u; t < page_tokens; ++t) {
            bool any_nz = false;
            for (uint32_t ai = 0u; ai < n_act; ++ai) {
                if (sw[static_cast<size_t>(q_base + active_g[ai]) * page_tokens + t] != 0.0f) {
                    any_nz = true;
                    break;
                }
            }
            if (!any_nz) {
                for (uint32_t d = 0u; d < head_dim; d += 16u) {
#if defined(NEXUS_NX_AVX2)
                    if (!skip_chunk16(ok)) return -2;
#else
                    for (uint32_t l = 0u; l < 16u; ++l) {
                        (void)rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok);
                        if (!ok) return -2;
                    }
                    sm_ptr += 16u;
#endif
                }
                continue;
            }
            for (uint32_t d = 0u; d < head_dim; d += 16u) {
#if defined(NEXUS_NX_AVX2)
                __m256 vf0, vf1;
                if (!decode_chunk16_f32(vf0, vf1, ok)) return -2;
                for (uint32_t ai = 0u; ai < n_act; ++ai) {
                    const uint32_t q_idx = q_base + active_g[ai];
                    const float w = sw[static_cast<size_t>(q_idx) * page_tokens + t];
                    if (w == 0.0f) continue;
                    const __m256 vw = _mm256_set1_ps(w);
                    float* const o_ptr = io_o + static_cast<size_t>(q_idx) * head_dim + d;
                    _mm256_storeu_ps(o_ptr, _mm256_fmadd_ps(vw, vf0, _mm256_loadu_ps(o_ptr)));
                    _mm256_storeu_ps(o_ptr + 8u, _mm256_fmadd_ps(vw, vf1, _mm256_loadu_ps(o_ptr + 8u)));
                }
#else
                float v16[16];
                for (uint32_t l = 0u; l < 16u; ++l) {
                    const uint16_t e = rans_get_v3_checked(est[l], tl_exp_tbl, exp_ptr, exp_end, ok);
                    if (!ok) return -2;
                    const uint16_t sm = sm_ptr[l];
                    const uint32_t bits = static_cast<uint32_t>(((sm & 0x80u) << 8) | (e << 7) | (sm & 0x7Fu)) << 16;
                    std::memcpy(v16 + l, &bits, 4u);
                }
                sm_ptr += 16u;
                for (uint32_t ai = 0u; ai < n_act; ++ai) {
                    const uint32_t q_idx = q_base + active_g[ai];
                    const float w = sw[static_cast<size_t>(q_idx) * page_tokens + t];
                    if (w == 0.0f) continue;
                    float* const o_ptr = io_o + static_cast<size_t>(q_idx) * head_dim + d;
                    for (uint32_t l = 0u; l < 16u; ++l) o_ptr[l] += w * v16[l];
                }
#endif
            }
        }
    }
    return (exp_ptr == exp_end) ? 0 : -2;
}

// ============================================================================
// Mobile State Codec ("NXST3301", 24B header, bounded <= 2 MiB scratch!)
//   magic(8B) + flags(1B: 0=RAW, 1=TILED_ZEXP) + rsv[3](3B) + orig_bytes(u64) + body_crc32(u32)
// ============================================================================
NEXUS_API int64_t nexus_state_compress_fast(
    const uint8_t* src, uint64_t src_bytes,
    uint8_t* dst, uint64_t dst_cap,
    uint32_t min_gain_pct, uint64_t* out_bytes
) {
    if (out_bytes) *out_bytes = 0u;
    if (!src || !dst) return -1;
    if (dst_cap < kStHeaderBytes || src_bytes > dst_cap - kStHeaderBytes) return -2;

    const uint32_t eff_min_gain = (min_gain_pct == 0u) ? 15u : min_gain_pct;
    auto emit_raw = [&]() -> int64_t {
        const uint32_t crc = (src_bytes > 0u)
            ? memcpy_crc32_ieee_parallel(dst + kStHeaderBytes, src, src_bytes)
            : 0u;
        std::memcpy(dst, "NXST3301", 8u);
        dst[8] = kStFlagRaw; dst[9] = 0u; dst[10] = 0u; dst[11] = 0u;
        write_u64_le_ptr(dst + 12u, src_bytes);
        write_u32_le_ptr(dst + 20u, crc);
        const uint64_t tot = kStHeaderBytes + src_bytes;
        if (out_bytes) *out_bytes = tot;
        return static_cast<int64_t>(tot);
    };

    if (src_bytes < 256u || (src_bytes & 1u) != 0u) return emit_raw();

    // Stratified 8 x 1 KiB micro-probe across [0, src_bytes) (BF16 exponent + sign-mantissa entropy).
    const uint64_t total_elems = src_bytes >> 1;
    uint32_t exp_h[256] = {}, sm_h[256] = {};
    const uint16_t* const probe_u16 = reinterpret_cast<const uint16_t*>(src);
    uint64_t probe_elems = 0u;
    constexpr uint64_t kProbeWins = 8ull;
    constexpr uint64_t kWinElems = 512ull; // 1 KiB per window -> 8 KiB total
    if (total_elems <= kProbeWins * kWinElems) {
        probe_elems = total_elems;
        for (uint64_t i = 0u; i < total_elems; ++i) {
            const uint16_t w = probe_u16[i];
            exp_h[(w >> 7) & 0xFFu] += 1u;
            sm_h[((w >> 8) & 0x80u) | (w & 0x7Fu)] += 1u;
        }
    } else {
        const uint64_t span = total_elems - kWinElems;
        for (uint64_t wi = 0u; wi < kProbeWins; ++wi) {
            const uint64_t base = (span * wi) / (kProbeWins - 1ull);
            for (uint64_t k = 0u; k < kWinElems; ++k) {
                const uint16_t w = probe_u16[base + k];
                exp_h[(w >> 7) & 0xFFu] += 1u;
                sm_h[((w >> 8) & 0x80u) | (w & 0x7Fu)] += 1u;
            }
        }
        probe_elems = kProbeWins * kWinElems;
    }
    auto shan = [](const uint32_t h[256], uint64_t n) noexcept -> double {
        const double inv = 1.0 / static_cast<double>(n);
        double e = 0.0;
        for (int c = 0; c < 256; ++c) {
            if (h[c] == 0u) continue;
            const double p = static_cast<double>(h[c]) * inv;
            e -= p * std::log2(p);
        }
        return std::max(0.0, e);
    };
    const double proj_bpb = 0.5 * (shan(exp_h, probe_elems) + std::min(8.0, shan(sm_h, probe_elems)));
    const double proj_gain = 100.0 * (1.0 - proj_bpb / 8.0);
    if (proj_gain < static_cast<double>(eff_min_gain)) {
        return emit_raw();
    }

    // Parallelized <= 1 MiB tiles using NXZC3001 with early bail if first 2 tiles miss eff_min_gain!
    const uint64_t n_tiles64 = (src_bytes + kStTileBytes - 1ull) / kStTileBytes;
    if (n_tiles64 == 0u || n_tiles64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return emit_raw();
    }
    const uint32_t n_tiles = static_cast<uint32_t>(n_tiles64);
    const uint64_t tile_cap = kStTileBytes + 128u;

    struct CompTile {
        uint32_t t_raw = 0u;
        uint32_t comp_len = 0u;
        std::vector<uint8_t> data;
    };
    std::vector<CompTile> tiles(n_tiles);

    auto compress_one_tile = [&](uint32_t ti) -> bool {
        const uint64_t pos = static_cast<uint64_t>(ti) * kStTileBytes;
        const uint64_t t_raw = std::min<uint64_t>(kStTileBytes, src_bytes - pos);
        const uint64_t t_elems = t_raw >> 1;
        uint8_t* const tile_buf = g_tls_scratch.st_tile.ensure(static_cast<size_t>(tile_cap));
        if (!tile_buf) {
            tiles[ti].t_raw = static_cast<uint32_t>(t_raw);
            tiles[ti].comp_len = 0u;
            return false;
        }
        uint64_t comp_len = 0u;
        const int64_t rc = nexus_zexp_compact_encode_bf16(
            reinterpret_cast<const uint16_t*>(src + pos), t_elems, tile_buf, tile_cap, &comp_len);
        const bool use_comp = (rc > 0 && comp_len > 0u && comp_len < t_raw);
        tiles[ti].t_raw = static_cast<uint32_t>(t_raw);
        if (use_comp) {
            tiles[ti].comp_len = static_cast<uint32_t>(comp_len);
            tiles[ti].data.assign(tile_buf, tile_buf + comp_len);
            return ((t_raw - comp_len) * 100ull >= static_cast<uint64_t>(eff_min_gain) * t_raw);
        }
        tiles[ti].comp_len = 0u;
        return false;
    };

    const uint32_t early_n = std::min<uint32_t>(2u, n_tiles);
    bool any_early_hit = false;
    for (uint32_t ti = 0u; ti < early_n; ++ti) {
        if (compress_one_tile(ti)) any_early_hit = true;
    }
    if (!any_early_hit) {
        return emit_raw();
    }

    if (n_tiles > early_n) {
        const uint32_t rem_tiles = n_tiles - early_n;
        auto& pool = nexus::io::nexus_global_spin_pool();
        if (rem_tiles >= 2u && pool.num_threads() > 1) {
            pool.parallel_for_min(rem_tiles, 2u, [&](uint32_t tb, uint32_t te) {
                for (uint32_t ti = tb; ti < te; ++ti) compress_one_tile(early_n + ti);
            });
        } else {
            for (uint32_t ti = early_n; ti < n_tiles; ++ti) compress_one_tile(ti);
        }
    }

    uint64_t est_body_len = 0u;
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
        est_body_len += 8ull + (tiles[ti].comp_len > 0u ? tiles[ti].comp_len : tiles[ti].t_raw);
    }
    if (est_body_len >= src_bytes ||
        est_body_len > dst_cap - kStHeaderBytes ||
        (src_bytes - est_body_len) * 100ull < static_cast<uint64_t>(eff_min_gain) * src_bytes) {
        return emit_raw();
    }

    uint64_t out_off = kStHeaderBytes;
    uint32_t body_crc = 0u;
    for (uint32_t ti = 0u; ti < n_tiles; ++ti) {
        const auto& tl = tiles[ti];
        const uint64_t pos = static_cast<uint64_t>(ti) * kStTileBytes;
        write_u32_le_ptr(dst + out_off + 0u, tl.t_raw);
        write_u32_le_ptr(dst + out_off + 4u, tl.comp_len);
        body_crc = crc32_ieee_update(body_crc, dst + out_off, 8u);
        if (tl.comp_len > 0u) {
            std::memcpy(dst + out_off + 8u, tl.data.data(), tl.comp_len);
            body_crc = crc32_ieee_update(body_crc, dst + out_off + 8u, tl.comp_len);
            out_off += 8ull + tl.comp_len;
        } else {
            std::memcpy(dst + out_off + 8u, src + pos, tl.t_raw);
            body_crc = crc32_ieee_update(body_crc, dst + out_off + 8u, tl.t_raw);
            out_off += 8ull + tl.t_raw;
        }
    }

    std::memcpy(dst, "NXST3301", 8u);
    dst[8] = kStFlagTiledZexp; dst[9] = 0u; dst[10] = 0u; dst[11] = 0u;
    write_u64_le_ptr(dst + 12u, src_bytes);
    write_u32_le_ptr(dst + 20u, body_crc);
    if (out_bytes) *out_bytes = out_off;
    return static_cast<int64_t>(out_off);
}

NEXUS_API int32_t nexus_state_decompress_fast(
    const uint8_t* src, uint64_t src_bytes,
    uint8_t* dst, uint64_t dst_cap,
    uint64_t* out_bytes, int32_t verify_crc
) {
    if (out_bytes) *out_bytes = 0u;
    if (!src || !dst || src_bytes < kStHeaderBytes) return -1;
    if (std::memcmp(src, "NXST3301", 8u) != 0) return -2;

    const uint8_t flags = src[8];
    const uint64_t orig_bytes = read_u64_le(src + 12u);
    const uint32_t crc_exp = read_u32_le(src + 20u);
    if (orig_bytes > dst_cap) return -3;

    const uint8_t* const body = src + kStHeaderBytes;
    const uint64_t body_len = src_bytes - kStHeaderBytes;

    if (flags == kStFlagRaw) {
        if (body_len != orig_bytes) return -4;
        if (orig_bytes > 0u) {
            if (verify_crc != 0) {
                if (memcpy_crc32_ieee_parallel(dst, body, orig_bytes) != crc_exp) return -5;
            } else {
                std::memcpy(dst, body, static_cast<size_t>(orig_bytes));
            }
        }
        if (out_bytes) *out_bytes = orig_bytes;
        return 0;
    }
    if (flags != kStFlagTiledZexp || (orig_bytes & 1u) != 0u) return -2;

    if (verify_crc != 0 && body_len > 0u) {
        if (crc32_ieee_parallel(body, body_len) != crc_exp) return -5;
    }

    uint64_t off = 0u;
    uint64_t out_off = 0u;
    while (off < body_len) {
        if (body_len - off < 8u) return -4;
        const uint32_t t_raw = read_u32_le(body + off + 0u);
        const uint32_t t_comp = read_u32_le(body + off + 4u);
        off += 8u;
        if (t_raw == 0u || (t_raw & 1u) != 0u || t_raw > orig_bytes - out_off) return -4;
        if (t_comp == 0u) {
            if (t_raw > body_len - off) return -4;
            std::memcpy(dst + out_off, body + off, static_cast<size_t>(t_raw));
            off += t_raw;
        } else {
            if (t_comp > body_len - off) return -4;
            uint64_t got_elems = 0u;
            const int32_t rc = nexus_zexp_compact_decode_bf16(
                body + off, t_comp,
                reinterpret_cast<uint16_t*>(dst + out_off), t_raw >> 1, &got_elems,
                /*verify_crc=*/0);
            if (rc != 0 || got_elems != (t_raw >> 1)) return -6;
            off += t_comp;
        }
        out_off += t_raw;
    }
    if (out_off != orig_bytes) return -4;
    if (out_bytes) *out_bytes = orig_bytes;
    return 0;
}

// ============================================================================
// Native NXDB3001 pred_id=3 (PRED_COMPACT_MONO_DELTA) + plane_codec=3 (RANS16)
// Exact 32B header: magic(8) pred_id(1)=3 elem_bytes(1)=2 num_planes(1)=3 flags(1)=1
//   plane_codecs[0..2](3) + K_minus_1(1) + H(u32) + T(u32) + D(u32) + body_crc32(u32)
// Followed by 3*u32 compressed plane lengths and plane blobs.
// ============================================================================
NEXUS_API int32_t nexus_delta_bp_encode_bf16_ex(
    const uint16_t* k_bf16,
    const uint16_t* v_bf16_or_null,
    uint32_t n_heads_k,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t pred_mask,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_bytes
) {
    if (out_bytes) *out_bytes = 0u;
    if (!k_bf16 || !dst || n_heads_k == 0u || seq_len == 0u || head_dim == 0u) return -1;
    const uint32_t n_heads = v_bf16_or_null ? (n_heads_k * 2u) : n_heads_k;
    if (v_bf16_or_null && n_heads < n_heads_k) return -1;
    const uint32_t eff_mask = (pred_mask == 0u)
        ? (NEXUS_DB_PRED_MASK_P3 | NEXUS_DB_PRED_MASK_P4)
        : pred_mask;
    const bool allow_p5 = (eff_mask & NEXUS_DB_PRED_MASK_P5) != 0u;
    const bool allow_p4 = (eff_mask & NEXUS_DB_PRED_MASK_P4) != 0u;
    const bool allow_p3 = (eff_mask & NEXUS_DB_PRED_MASK_P3) != 0u;
    if (!allow_p5 && !allow_p4 && !allow_p3) return -4;

    const uint64_t hd_elems = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(head_dim);
    const uint64_t total = hd_elems * static_cast<uint64_t>(seq_len);
    if (total == 0u || total > (1ull << 29)) return -1;
    const uint64_t raw_bytes = total * 2u;
    const uint64_t n_deltas = hd_elems * static_cast<uint64_t>(seq_len - 1u);

    auto src_head_ptr = [&](uint32_t h) noexcept -> const uint16_t* {
        if (v_bf16_or_null && h >= n_heads_k) {
            return v_bf16_or_null + static_cast<uint64_t>(h - n_heads_k) * seq_len * head_dim;
        }
        return k_bf16 + static_cast<uint64_t>(h) * seq_len * head_dim;
    };

    // 1. 4-way parallel shared exponent histogram scan reused by pred_id=5, 4, and 3
    uint64_t exp_hist[256] = {};
    auto& pool = nexus::io::nexus_global_spin_pool();
    if (n_heads >= 2u && total >= 65536ull && pool.num_threads() > 1) {
        const uint32_t max_nt_h = static_cast<uint32_t>(std::min<int32_t>(pool.num_threads(), 32));
        uint32_t* const eh_loc = g_tls_scratch.ec.ensure(static_cast<size_t>(max_nt_h) * 1024u);
        if (eh_loc) {
            std::memset(eh_loc, 0, static_cast<size_t>(max_nt_h) * 1024u * sizeof(uint32_t));
            int32_t used_h = 1;
            pool.parallel_for_tid_min(n_heads, 1u, [&](int32_t tid, int32_t nt, uint32_t hb, uint32_t he) {
                if (tid == 0) used_h = std::min<int32_t>(nt, static_cast<int32_t>(max_nt_h));
                if (static_cast<uint32_t>(tid) >= max_nt_h) return;
                uint32_t* const lh0 = eh_loc + static_cast<size_t>(tid) * 1024u;
                uint32_t* const lh1 = lh0 + 256u;
                uint32_t* const lh2 = lh0 + 512u;
                uint32_t* const lh3 = lh0 + 768u;
                for (uint32_t h = hb; h < he; ++h) {
                    const uint16_t* const hp = src_head_ptr(h);
                    const uint64_t h_elems = static_cast<uint64_t>(seq_len) * head_dim;
                    uint64_t i = 0u;
                    for (; i + 4u <= h_elems; i += 4u) {
                        lh0[(hp[i + 0u] >> 7) & 0xFFu] += 1u;
                        lh1[(hp[i + 1u] >> 7) & 0xFFu] += 1u;
                        lh2[(hp[i + 2u] >> 7) & 0xFFu] += 1u;
                        lh3[(hp[i + 3u] >> 7) & 0xFFu] += 1u;
                    }
                    for (; i < h_elems; ++i) lh0[(hp[i] >> 7) & 0xFFu] += 1u;
                }
            });
            for (int32_t t = 0; t < used_h; ++t) {
                const uint32_t* const lh = eh_loc + static_cast<size_t>(t) * 1024u;
                for (uint32_t s = 0u; s < 256u; ++s) {
                    exp_hist[s] += static_cast<uint64_t>(lh[s]) + lh[256u + s] + lh[512u + s] + lh[768u + s];
                }
            }
        } else {
            for (uint32_t h = 0u; h < n_heads; ++h) {
                const uint16_t* const hp = src_head_ptr(h);
                const uint64_t h_elems = static_cast<uint64_t>(seq_len) * head_dim;
                for (uint64_t i = 0u; i < h_elems; ++i) exp_hist[(hp[i] >> 7) & 0xFFu] += 1u;
            }
        }
    } else {
        uint32_t eh4[4][256] = {};
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const uint16_t* const hp = src_head_ptr(h);
            const uint64_t h_elems = static_cast<uint64_t>(seq_len) * head_dim;
            uint64_t i = 0u;
            for (; i + 4u <= h_elems; i += 4u) {
                eh4[0][(hp[i + 0u] >> 7) & 0xFFu] += 1u;
                eh4[1][(hp[i + 1u] >> 7) & 0xFFu] += 1u;
                eh4[2][(hp[i + 2u] >> 7) & 0xFFu] += 1u;
                eh4[3][(hp[i + 3u] >> 7) & 0xFFu] += 1u;
            }
            for (; i < h_elems; ++i) eh4[0][(hp[i] >> 7) & 0xFFu] += 1u;
        }
        for (uint32_t s = 0u; s < 256u; ++s) {
            exp_hist[s] = static_cast<uint64_t>(eh4[0][s]) + eh4[1][s] + eh4[2][s] + eh4[3][s];
        }
    }

    // 1b. Optional pred_id=5 candidate buffer when racing against pred_id=4 / pred_id=3 (strict smallest wins; ties keep p4/p3).
    std::vector<uint8_t> p5_cand;
    auto emit_p5_cand = [&]() noexcept -> int32_t {
        if (p5_cand.empty()) return -4;
        if (p5_cand.size() > static_cast<uint64_t>(dst_cap)) return -2;
        std::memcpy(dst, p5_cand.data(), p5_cand.size());
        if (out_bytes) *out_bytes = p5_cand.size();
        return 0;
    };

    // 1c. pred_id=5 (NEXUS_DB_PRED_MASK_P5): Head/Tile-partitioned P4-SIMD!
    //     Layout: 32B NXDB3001 header (pred_id=5, num_planes=0, flags=1|(k_off<<1))
    //             + shared meta: e_floor(1) + K_big(1) + big_exps[K_big] + n_parts(u32)
    //             + part_off[n_parts](u32) (relative to end of dir)
    //             Per partition (h, d0..d0+pd-1):
    //               q_codec(1: 0=RAW, 4=RANS16_4L, 5=TANS10_8L) + rsv(3)
    //               + small_cnt(u32) + esc_cnt(u32) + rem_bytes(u32) + q_comp_bytes(u32)
    //               + anchors[pd * 2] + small[small_cnt * 2] + rem[rem_bytes] + esc[esc_cnt * 2] + q_blob
    if (allow_p5 && seq_len >= 2u) {
        uint32_t p5_e_floor = 0u, p5_K_big = 0u;
        const uint64_t limit = (total * 15ull) / 1000ull;
        uint64_t cum = 0u;
        for (uint32_t e = 0u; e < 256u; ++e) {
            if (cum + exp_hist[e] <= limit) {
                cum += exp_hist[e];
                p5_e_floor = e + 1u;
            } else {
                break;
            }
        }
        if (p5_e_floor > 255u) p5_e_floor = 255u;
        uint8_t big_exps[256] = {};
        uint8_t big_rank[256] = {};
        for (uint32_t e = p5_e_floor; e < 256u; ++e) {
            if (exp_hist[e] > 0u) {
                big_rank[e] = static_cast<uint8_t>(p5_K_big);
                big_exps[p5_K_big++] = static_cast<uint8_t>(e);
            }
        }
        if (p5_K_big >= 1u && p5_K_big <= 255u && head_dim <= 65535u) {
            // Balance d_tile so n_parts >= 2 * max_nt5 whenever head_dim allows 16-aligned tiling.
            const uint32_t max_nt5 = static_cast<uint32_t>(std::max<int32_t>(1, pool.num_threads()));
            const uint32_t target_parts5 = std::max<uint32_t>(1u, 2u * max_nt5);
            uint32_t d_tile = head_dim;
            if (n_heads < target_parts5 && head_dim >= 32u) {
                const uint32_t need_tiles_per_h = (target_parts5 + n_heads - 1u) / n_heads;
                uint32_t raw_tile = (head_dim + need_tiles_per_h - 1u) / need_tiles_per_h;
                raw_tile = (raw_tile / 16u) * 16u;
                d_tile = std::max<uint32_t>(16u, std::min<uint32_t>(head_dim, raw_tile));
            }
            const uint32_t tiles_per_h = (head_dim + d_tile - 1u) / d_tile;
            const uint32_t n_parts = n_heads * tiles_per_h;
            const uint32_t base5 = p5_K_big * 128u;
            const uint32_t k_base_hi = p5_K_big - 1u;
            const uint32_t max_code5 = p5_K_big * 256u;

            // Choose winning global k_off via branchless 4-way probe capped at min(32, d_tile).
            uint32_t q_hist_p[4][256] = {};
            uint64_t rem_bits_p[4] = {};
            uint32_t esc_cnt_p[4] = {};
            const uint32_t p0_d = std::min<uint32_t>(32u, std::min<uint32_t>(d_tile, head_dim));
            {
                const uint16_t* const hs = src_head_ptr(0u);
                for (uint32_t d = 0u; d < p0_d; ++d) {
                    auto map_u = [&](uint16_t u) noexcept -> uint16_t {
                        const uint32_t e = (u >> 7) & 0xFFu;
                        if (e < p5_e_floor) return static_cast<uint16_t>(base5);
                        const uint32_t mag = (static_cast<uint32_t>(big_rank[e]) << 7) | (u & 0x7Fu);
                        return static_cast<uint16_t>((u & 0x8000u) ? (base5 - 1u - mag) : (base5 + 1u + mag));
                    };
                    uint16_t prev = map_u(hs[d]);
                    for (uint32_t t = 1u; t < seq_len; ++t) {
                        const uint16_t cur = map_u(hs[static_cast<uint64_t>(t) * head_dim + d]);
                        const uint16_t diff = static_cast<uint16_t>(cur - prev);
                        const uint32_t zz = static_cast<uint32_t>(static_cast<uint16_t>((diff << 1) ^ static_cast<uint16_t>(0u - (diff >> 15))));
                        const uint32_t is_big = (prev != base5) ? 1u : 0u;
                        const uint32_t pmag = (prev > base5) ? (prev - base5 - 1u) : (base5 - 1u - prev);
                        const uint32_t bk = k_base_hi - (pmag >> 7);
                        const uint32_t k0 = is_big * ((bk <= 8u) ? bk : 8u);
                        const uint32_t k1 = is_big * ((bk + 1u <= 8u) ? (bk + 1u) : 8u);
                        const uint32_t k2 = is_big * ((bk + 2u <= 8u) ? (bk + 2u) : 8u);
                        const uint32_t k3 = is_big * ((bk + 3u <= 8u) ? (bk + 3u) : 8u);
                        const uint32_t q0 = zz >> k0, q1 = zz >> k1, q2 = zz >> k2, q3 = zz >> k3;
                        q_hist_p[0][q0 < 255u ? q0 : 255u] += 1u; esc_cnt_p[0] += (q0 >= 255u); rem_bits_p[0] += k0;
                        q_hist_p[1][q1 < 255u ? q1 : 255u] += 1u; esc_cnt_p[1] += (q1 >= 255u); rem_bits_p[1] += k1;
                        q_hist_p[2][q2 < 255u ? q2 : 255u] += 1u; esc_cnt_p[2] += (q2 >= 255u); rem_bits_p[2] += k2;
                        q_hist_p[3][q3 < 255u ? q3 : 255u] += 1u; esc_cnt_p[3] += (q3 >= 255u); rem_bits_p[3] += k3;
                        prev = cur;
                    }
                }
            }
            uint32_t p5_k_off = 0u;
            uint64_t best_est5 = std::numeric_limits<uint64_t>::max();
            const uint64_t n_probe_d = static_cast<uint64_t>(p0_d) * (seq_len - 1u);
            const double inv_pd = 1.0 / static_cast<double>(std::max<uint64_t>(1u, n_probe_d));
            for (uint32_t ko = 0u; ko < 4u; ++ko) {
                const uint64_t rl = (rem_bits_p[ko] + 7ull) >> 3;
                const uint64_t p2l = 8ull + rl + static_cast<uint64_t>(esc_cnt_p[ko]) * 2ull;
                double eq = 0.0;
                for (int s = 0; s < 256; ++s) {
                    if (q_hist_p[ko][s] == 0u) continue;
                    const double p = static_cast<double>(q_hist_p[ko][s]) * inv_pd;
                    eq -= p * std::log2(p);
                }
                const uint64_t est = static_cast<uint64_t>((eq / 8.0) * static_cast<double>(n_probe_d)) + p2l;
                if (est < best_est5) { best_est5 = est; p5_k_off = ko; }
            }

            // Branchless L1D-hot k_lut[code] (0..max_code5) shared read-only by all workers
            std::vector<uint8_t> k_lut_vec(static_cast<size_t>(max_code5) + 1u, 0u);
            const int32_t ko_s5 = static_cast<int32_t>(p5_k_off);
            for (uint32_t r = 0u; r < p5_K_big; ++r) {
                int32_t k = static_cast<int32_t>(p5_K_big) - 1 - static_cast<int32_t>(r) + ko_s5;
                if (k < 0) k = 0;
                else if (k > 8) k = 8;
                const uint8_t kb = static_cast<uint8_t>(k);
                const uint32_t m_lo = r << 7;
                for (uint32_t m = 0u; m < 128u; ++m) {
                    k_lut_vec[base5 + 1u + m_lo + m] = kb;
                    k_lut_vec[base5 - 1u - m_lo - m] = kb;
                }
            }
            const uint8_t* const k_lut5 = k_lut_vec.data();

            const uint64_t p5_slot_stride = 20ull +
                static_cast<uint64_t>(d_tile) * 2ull +
                static_cast<uint64_t>(d_tile) * static_cast<uint64_t>(seq_len) * 2ull +
                static_cast<uint64_t>(d_tile) * static_cast<uint64_t>(seq_len - 1u) * 4ull +
                64ull;
            const bool p5_use_arena = (static_cast<uint64_t>(n_parts) <= ((256ull << 20) / std::max<uint64_t>(1ull, p5_slot_stride)));
            uint8_t* const p5_arena_ptr = p5_use_arena
                ? g_tls_scratch.p5_arena.ensure(static_cast<size_t>(n_parts) * static_cast<size_t>(p5_slot_stride))
                : nullptr;
            const bool p5_flat = (p5_arena_ptr != nullptr);
            std::vector<std::vector<uint8_t>> part_blobs_fb(p5_flat ? 0u : n_parts);
            std::vector<uint32_t> part_lens(n_parts, 0u);
            std::vector<uint32_t> part_crcs(n_parts, 0u);
            std::atomic<bool> p5_ok{true};

            auto transpose_u16_8x8_to_dt = [](
                const uint16_t* src, size_t src_stride,
                uint16_t* dst, size_t dst_stride
            ) noexcept {
#if defined(NEXUS_NX_AVX2) || (defined(NEXUS_NX_X64) && defined(__SSE2__))
                const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0u * src_stride));
                const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 1u * src_stride));
                const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2u * src_stride));
                const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 3u * src_stride));
                const __m128i r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4u * src_stride));
                const __m128i r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 5u * src_stride));
                const __m128i r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 6u * src_stride));
                const __m128i r7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 7u * src_stride));
                const __m128i t0 = _mm_unpacklo_epi16(r0, r1), t1 = _mm_unpackhi_epi16(r0, r1);
                const __m128i t2 = _mm_unpacklo_epi16(r2, r3), t3 = _mm_unpackhi_epi16(r2, r3);
                const __m128i t4 = _mm_unpacklo_epi16(r4, r5), t5 = _mm_unpackhi_epi16(r4, r5);
                const __m128i t6 = _mm_unpacklo_epi16(r6, r7), t7 = _mm_unpackhi_epi16(r6, r7);
                const __m128i u0 = _mm_unpacklo_epi32(t0, t2), u1 = _mm_unpackhi_epi32(t0, t2);
                const __m128i u2 = _mm_unpacklo_epi32(t1, t3), u3 = _mm_unpackhi_epi32(t1, t3);
                const __m128i u4 = _mm_unpacklo_epi32(t4, t6), u5 = _mm_unpackhi_epi32(t4, t6);
                const __m128i u6 = _mm_unpacklo_epi32(t5, t7), u7 = _mm_unpackhi_epi32(t5, t7);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u * dst_stride), _mm_unpacklo_epi64(u0, u4));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 1u * dst_stride), _mm_unpackhi_epi64(u0, u4));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 2u * dst_stride), _mm_unpacklo_epi64(u1, u5));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 3u * dst_stride), _mm_unpackhi_epi64(u1, u5));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4u * dst_stride), _mm_unpacklo_epi64(u2, u6));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 5u * dst_stride), _mm_unpackhi_epi64(u2, u6));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 6u * dst_stride), _mm_unpacklo_epi64(u3, u7));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 7u * dst_stride), _mm_unpackhi_epi64(u3, u7));
#else
                for (size_t r = 0u; r < 8u; ++r) {
                    for (size_t c = 0u; c < 8u; ++c) dst[c * dst_stride + r] = src[r * src_stride + c];
                }
#endif
            };

            auto enc_part5 = [&](uint32_t pi) {
                const uint32_t h = pi / tiles_per_h;
                const uint32_t ti = pi % tiles_per_h;
                const uint32_t d0 = ti * d_tile;
                const uint32_t pd = std::min<uint32_t>(d_tile, head_dim - d0);
                const uint64_t p_elems = static_cast<uint64_t>(pd) * seq_len;
                const uint64_t p_deltas = static_cast<uint64_t>(pd) * (seq_len - 1u);
                const uint16_t* const h_src = src_head_ptr(h);

                uint16_t* const codes = g_tls_scratch.p4_codes.ensure(static_cast<size_t>(p_elems));
                uint8_t* const q_raw = g_tls_scratch.p4_p1.ensure(static_cast<size_t>(p_deltas));
                uint16_t* const small_ptr = g_tls_scratch.p5_small.ensure(static_cast<size_t>(p_elems));
                uint16_t* const esc_ptr = g_tls_scratch.p5_esc.ensure(static_cast<size_t>(p_deltas));
                uint8_t* const rem_ptr = g_tls_scratch.p5_rem.ensure(static_cast<size_t>(p_deltas + 16ull));
                uint16_t* const anc_ptr = g_tls_scratch.p5_anc.ensure(static_cast<size_t>(pd));
                uint8_t* const qcomp_ptr = g_tls_scratch.p5_qcomp.ensure(static_cast<size_t>(p_deltas + 1024ull));
                if (!codes || !q_raw || !small_ptr || !esc_ptr || !rem_ptr || !anc_ptr || !qcomp_ptr) {
                    p5_ok.store(false, std::memory_order_relaxed);
                    return;
                }

                // AVX2/SSE2 8x8 blocked [T, pd] -> [pd, T] transpose directly into codes!
                uint32_t t0 = 0u;
                for (; t0 + 8u <= seq_len; t0 += 8u) {
                    uint32_t dj = 0u;
                    for (; dj + 8u <= pd; dj += 8u) {
                        transpose_u16_8x8_to_dt(
                            h_src + static_cast<uint64_t>(t0) * head_dim + d0 + dj,
                            head_dim,
                            codes + static_cast<uint64_t>(dj) * seq_len + t0,
                            seq_len);
                    }
                    for (; dj < pd; ++dj) {
                        uint16_t* const drow = codes + static_cast<uint64_t>(dj) * seq_len + t0;
                        for (uint32_t tt = 0u; tt < 8u; ++tt) {
                            drow[tt] = h_src[static_cast<uint64_t>(t0 + tt) * head_dim + d0 + dj];
                        }
                    }
                }
                for (; t0 < seq_len; ++t0) {
                    for (uint32_t dj = 0u; dj < pd; ++dj) {
                        codes[static_cast<uint64_t>(dj) * seq_len + t0] =
                            h_src[static_cast<uint64_t>(t0) * head_dim + d0 + dj];
                    }
                }

                uint64_t small_cnt = 0ull, esc_cnt = 0ull, rem_len = 0ull, qi = 0ull;
                uint64_t acc = 0ull;
                uint32_t nbits = 0u;
                for (uint32_t dj = 0u; dj < pd; ++dj) {
                    const uint16_t* const row = codes + static_cast<uint64_t>(dj) * seq_len;
                    const uint16_t u0 = row[0];
                    const uint32_t e0 = (u0 >> 7) & 0xFFu;
                    uint16_t prev;
                    if (e0 < p5_e_floor) {
                        prev = static_cast<uint16_t>(base5);
                        small_ptr[small_cnt++] = u0;
                    } else {
                        const uint32_t mag0 = (static_cast<uint32_t>(big_rank[e0]) << 7) | (u0 & 0x7Fu);
                        prev = static_cast<uint16_t>((u0 & 0x8000u) ? (base5 - 1u - mag0) : (base5 + 1u + mag0));
                    }
                    anc_ptr[dj] = prev;
                    for (uint32_t t = 1u; t < seq_len; ++t) {
                        const uint16_t u = row[t];
                        const uint32_t e = (u >> 7) & 0xFFu;
                        uint16_t c_val;
                        if (e < p5_e_floor) {
                            c_val = static_cast<uint16_t>(base5);
                            small_ptr[small_cnt++] = u;
                        } else {
                            const uint32_t mag = (static_cast<uint32_t>(big_rank[e]) << 7) | (u & 0x7Fu);
                            c_val = static_cast<uint16_t>((u & 0x8000u) ? (base5 - 1u - mag) : (base5 + 1u + mag));
                        }
                        const uint16_t diff = static_cast<uint16_t>(c_val - prev);
                        const uint16_t zz = static_cast<uint16_t>((diff << 1) ^ static_cast<uint16_t>(0u - (diff >> 15)));
                        const uint32_t k = k_lut5[prev];
                        const uint16_t q = static_cast<uint16_t>(zz >> k);
                        if (q >= 255u) { q_raw[qi++] = 255u; esc_ptr[esc_cnt++] = q; }
                        else { q_raw[qi++] = static_cast<uint8_t>(q); }
                        acc |= static_cast<uint64_t>(zz & ((1u << k) - 1u)) << nbits;
                        nbits += k;
                        if (nbits >= 32u) {
                            write_u32_le_ptr(rem_ptr + rem_len, static_cast<uint32_t>(acc & 0xFFFFFFFFu));
                            rem_len += 4u;
                            acc >>= 32;
                            nbits -= 32u;
                        }
                        prev = c_val;
                    }
                }
                while (nbits > 0u) {
                    rem_ptr[rem_len++] = static_cast<uint8_t>(acc & 0xFFu);
                    acc >>= 8;
                    nbits = (nbits >= 8u) ? (nbits - 8u) : 0u;
                }

                // Encode q_raw with 8-lane tANS-10b (4-bank hist) or 4-lane rANS16 fallback!
                uint8_t q_codec = kDbPlaneRaw;
                const uint8_t* q_blob_ptr = q_raw;
                uint64_t q_blob_len = p_deltas;
                if (p_deltas >= 128ull) {
                    uint32_t qh4[4][256] = {};
                    uint64_t hi = 0u;
                    for (; hi + 4u <= p_deltas; hi += 4u) {
                        qh4[0][q_raw[hi + 0u]] += 1u;
                        qh4[1][q_raw[hi + 1u]] += 1u;
                        qh4[2][q_raw[hi + 2u]] += 1u;
                        qh4[3][q_raw[hi + 3u]] += 1u;
                    }
                    for (; hi < p_deltas; ++hi) qh4[0][q_raw[hi]] += 1u;
                    uint64_t qh[256] = {};
                    uint32_t q_nnz = 0u;
                    for (uint32_t s = 0u; s < 256u; ++s) {
                        const uint64_t c = static_cast<uint64_t>(qh4[0][s]) + qh4[1][s] + qh4[2][s] + qh4[3][s];
                        qh[s] = c;
                        if (c > 0u) ++q_nnz;
                    }
                    if (q_nnz > 0u && q_nnz <= kTansMaxNnz) {
                        TansEncTableV7 qtbl;
                        tans_normalize_counts_10b(qh, qtbl.freq);
                        tans_build_enc_v7(qtbl);
                        uint8_t qth[776];
                        const size_t qth_len = rans_write_sparse_table_buf(qth, sizeof(qth), qtbl.freq);
                        const uint64_t lcap = ((p_deltas + 7u) / 8u) * 2ull + 16ull;
                        uint8_t* const lanes = g_tls_scratch.v8_lane_tmp.ensure(static_cast<size_t>(8ull * lcap));
                        uint16_t st8[8] = {};
                        uint32_t len8[8] = {};
                        uint8_t* ptr8[8] = {};
                        if (qth_len > 0u && lanes && tans10_v8_encode_8lanes(q_raw, p_deltas, qtbl, lanes, lcap, st8, len8, ptr8)) {
                            uint64_t esum = 0ull;
                            for (int l = 0; l < 8; ++l) esum += len8[l];
                            const uint64_t tot_t = static_cast<uint64_t>(qth_len) + 48ull + esum;
                            if (tot_t < p_deltas) {
                                uint64_t pos = 0ull;
                                std::memcpy(qcomp_ptr + pos, qth, qth_len); pos += qth_len;
                                for (int l = 0; l < 8; ++l) {
                                    qcomp_ptr[pos++] = static_cast<uint8_t>(st8[l] & 0xFFu);
                                    qcomp_ptr[pos++] = static_cast<uint8_t>((st8[l] >> 8) & 0xFFu);
                                }
                                for (int l = 0; l < 8; ++l) { write_u32_le_ptr(qcomp_ptr + pos, len8[l]); pos += 4u; }
                                for (int l = 0; l < 8; ++l) {
                                    if (len8[l] > 0u) { std::memcpy(qcomp_ptr + pos, ptr8[l], len8[l]); pos += len8[l]; }
                                }
                                q_codec = kDbPlaneTans10_8L;
                                q_blob_ptr = qcomp_ptr;
                                q_blob_len = tot_t;
                            }
                        }
                    }
                    if (q_codec == kDbPlaneRaw) {
                        uint16_t* const scr = g_tls_scratch.r16_scr.ensure(static_cast<size_t>(p_deltas + 64u));
                        if (scr) {
                            const uint64_t cl = compact_rans16_4l_encode_stream(q_raw, p_deltas, qcomp_ptr, p_deltas, scr, p_deltas + 64u);
                            if (cl > 0u && cl < p_deltas) {
                                q_codec = kDbPlaneRans16_4L;
                                q_blob_ptr = qcomp_ptr;
                                q_blob_len = cl;
                            }
                        }
                    }
                }

                const uint64_t part_sz = 20ull + static_cast<uint64_t>(pd) * 2ull +
                    small_cnt * 2ull + rem_len + esc_cnt * 2ull + q_blob_len;
                uint8_t* wp = nullptr;
                uint8_t* pb_base = nullptr;
                if (p5_flat) {
                    if (part_sz > p5_slot_stride) { p5_ok.store(false, std::memory_order_relaxed); return; }
                    pb_base = p5_arena_ptr + static_cast<size_t>(pi) * static_cast<size_t>(p5_slot_stride);
                    wp = pb_base;
                } else {
                    auto& pb = part_blobs_fb[pi];
                    pb.resize(static_cast<size_t>(part_sz));
                    pb_base = pb.data();
                    wp = pb_base;
                }
                wp[0] = q_codec; wp[1] = 0u; wp[2] = 0u; wp[3] = 0u;
                write_u32_le_ptr(wp + 4u, static_cast<uint32_t>(small_cnt));
                write_u32_le_ptr(wp + 8u, static_cast<uint32_t>(esc_cnt));
                write_u32_le_ptr(wp + 12u, static_cast<uint32_t>(rem_len));
                write_u32_le_ptr(wp + 16u, static_cast<uint32_t>(q_blob_len));
                wp += 20u;
                std::memcpy(wp, anc_ptr, static_cast<size_t>(pd) * 2u); wp += static_cast<size_t>(pd) * 2u;
                if (small_cnt > 0ull) { std::memcpy(wp, small_ptr, static_cast<size_t>(small_cnt) * 2u); wp += small_cnt * 2u; }
                if (rem_len > 0ull)   { std::memcpy(wp, rem_ptr, static_cast<size_t>(rem_len)); wp += rem_len; }
                if (esc_cnt > 0ull)   { std::memcpy(wp, esc_ptr, static_cast<size_t>(esc_cnt) * 2u); wp += esc_cnt * 2u; }
                if (q_blob_len > 0u)  { std::memcpy(wp, q_blob_ptr, static_cast<size_t>(q_blob_len)); }
                part_lens[pi] = static_cast<uint32_t>(part_sz);
                part_crcs[pi] = crc32_ieee_fast(pb_base, static_cast<size_t>(part_sz));
            };

            if (n_parts == 1u || pool.num_threads() <= 1) {
                for (uint32_t pi = 0u; pi < n_parts; ++pi) enc_part5(pi);
            } else {
                pool.parallel_for_min(n_parts, 1u, [&](uint32_t pb, uint32_t pe) {
                    for (uint32_t pi = pb; pi < pe; ++pi) enc_part5(pi);
                });
            }
            if (p5_ok.load(std::memory_order_relaxed)) {
                const uint64_t meta_sz = 2ull + p5_K_big + 4ull + static_cast<uint64_t>(n_parts) * 4ull;
                uint64_t body_sz = meta_sz;
                for (uint32_t pi = 0u; pi < n_parts; ++pi) body_sz += part_lens[pi];
                const uint64_t total_sz = kDbHeaderBytes + body_sz;
                if (total_sz < raw_bytes && total_sz <= static_cast<uint64_t>(dst_cap)) {
                    const bool race_others = (allow_p4 || allow_p3);
                    uint8_t* out_base = dst;
                    if (race_others) {
                        p5_cand.resize(static_cast<size_t>(total_sz));
                        out_base = p5_cand.data();
                    }
                    uint8_t* wp = out_base + kDbHeaderBytes;
                    wp[0] = static_cast<uint8_t>(p5_e_floor);
                    wp[1] = static_cast<uint8_t>(p5_K_big);
                    std::memcpy(wp + 2u, big_exps, p5_K_big);
                    wp += 2u + p5_K_big;
                    write_u32_le_ptr(wp, n_parts); wp += 4u;
                    uint64_t rel = 0ull;
                    for (uint32_t pi = 0u; pi < n_parts; ++pi) {
                        write_u32_le_ptr(wp, static_cast<uint32_t>(rel)); wp += 4u;
                        rel += part_lens[pi];
                    }
                    uint32_t body_crc5 = crc32_ieee_fast(out_base + kDbHeaderBytes, meta_sz);
                    for (uint32_t pi = 0u; pi < n_parts; ++pi) {
                        const uint8_t* const pb_src = p5_flat
                            ? (p5_arena_ptr + static_cast<size_t>(pi) * static_cast<size_t>(p5_slot_stride))
                            : part_blobs_fb[pi].data();
                        const size_t pl_sz = static_cast<size_t>(part_lens[pi]);
                        std::memcpy(wp, pb_src, pl_sz);
                        wp += pl_sz;
                        body_crc5 = crc32_combine(body_crc5, part_crcs[pi], pl_sz);
                    }
                    std::memcpy(out_base, "NXDB3001", 8u);
                    out_base[8]  = kDbPredHeadPartP5;
                    out_base[9]  = 2u;
                    out_base[10] = 0u;
                    out_base[11] = static_cast<uint8_t>(1u | ((p5_k_off & 3u) << 1));
                    out_base[12] = static_cast<uint8_t>(d_tile & 0xFFu);
                    out_base[13] = static_cast<uint8_t>((d_tile >> 8) & 0xFFu);
                    out_base[14] = 0u;
                    out_base[15] = 0u;
                    write_u32_le_ptr(out_base + 16u, n_heads);
                    write_u32_le_ptr(out_base + 20u, seq_len);
                    write_u32_le_ptr(out_base + 24u, head_dim);
                    write_u32_le_ptr(out_base + 28u, body_crc5);
                    if (!race_others) {
                        if (out_bytes) *out_bytes = static_cast<size_t>(total_sz);
                        return 0;
                    }
                }
            }
        }
    }

    // 2. pred_id=4 (zero-collapse bijection + adaptive Rice + 4-lane rANS16)
    if (allow_p4 && seq_len >= 2u) {
        uint32_t p4_e_floor = 0u, p4_K_big = 0u;
        const uint64_t limit = (total * 15ull) / 1000ull;
        uint64_t cum = 0u;
        for (uint32_t e = 0u; e < 256u; ++e) {
            if (cum + exp_hist[e] <= limit) {
                cum += exp_hist[e];
                p4_e_floor = e + 1u;
            } else {
                break;
            }
        }
        if (p4_e_floor > 255u) p4_e_floor = 255u;

        uint8_t big_exps[256] = {};
        uint8_t big_rank[256] = {};
        for (uint32_t e = p4_e_floor; e < 256u; ++e) {
            if (exp_hist[e] > 0u) {
                big_rank[e] = static_cast<uint8_t>(p4_K_big);
                big_exps[p4_K_big++] = static_cast<uint8_t>(e);
            }
        }

        if (p4_K_big >= 1u && p4_K_big <= 255u) {
            const uint32_t base4 = p4_K_big * 128u;
            const uint64_t p4_p0_len = 2ull + p4_K_big + hd_elems * 2ull;
            const uint64_t p4_p3_max = 4ull + total * 2ull;
            uint16_t* const codes_cdt = g_tls_scratch.p4_codes.ensure(static_cast<size_t>(total));
            uint8_t* const p4_p0_raw = g_tls_scratch.p4_p0.ensure(static_cast<size_t>(p4_p0_len));
            uint8_t* const p4_p1_raw = g_tls_scratch.p4_p1.ensure(static_cast<size_t>(n_deltas));
            uint8_t* const p4_p3_raw = g_tls_scratch.p4_p3.ensure(static_cast<size_t>(p4_p3_max));
            if (!codes_cdt || !p4_p0_raw || !p4_p1_raw || !p4_p3_raw) return -3;

            // 16x16 L1D-blocked [H,T,D] -> [H,D,T] transpose into codes_cdt, then in-place map to
            // codes in exact (h, d, t) order so p4_p3_raw small_cnt ordering is byte-identical!
            alignas(32) uint16_t tile[16][16];
            for (uint32_t h = 0u; h < n_heads; ++h) {
                const uint16_t* const h_src = src_head_ptr(h);
                uint16_t* const h_dst = codes_cdt + static_cast<uint64_t>(h) * head_dim * seq_len;
                for (uint32_t t0 = 0u; t0 < seq_len; t0 += 16u) {
                    const uint32_t nt = std::min<uint32_t>(16u, seq_len - t0);
                    for (uint32_t d0 = 0u; d0 < head_dim; d0 += 16u) {
                        const uint32_t nd = std::min<uint32_t>(16u, head_dim - d0);
                        for (uint32_t ti = 0u; ti < nt; ++ti) {
                            std::memcpy(tile[ti], h_src + static_cast<uint64_t>(t0 + ti) * head_dim + d0,
                                        static_cast<size_t>(nd) * sizeof(uint16_t));
                        }
                        for (uint32_t di = 0u; di < nd; ++di) {
                            uint16_t* const drow = h_dst + static_cast<uint64_t>(d0 + di) * seq_len + t0;
                            for (uint32_t ti = 0u; ti < nt; ++ti) {
                                drow[ti] = tile[ti][di];
                            }
                        }
                    }
                }
            }

            p4_p0_raw[0] = static_cast<uint8_t>(p4_e_floor);
            p4_p0_raw[1] = static_cast<uint8_t>(p4_K_big);
            std::memcpy(p4_p0_raw + 2u, big_exps, p4_K_big);
            uint8_t* a4 = p4_p0_raw + 2u + p4_K_big;
            uint32_t small_cnt = 0u;
            for (uint64_t ci = 0u; ci < hd_elems; ++ci) {
                uint16_t* const row = codes_cdt + ci * seq_len;
                for (uint32_t t = 0u; t < seq_len; ++t) {
                    const uint16_t u = row[t];
                    const uint32_t e = (u >> 7) & 0xFFu;
                    if (e < p4_e_floor) {
                        row[t] = static_cast<uint16_t>(base4);
                        p4_p3_raw[4u + small_cnt * 2u + 0u] = static_cast<uint8_t>(u & 0xFFu);
                        p4_p3_raw[4u + small_cnt * 2u + 1u] = static_cast<uint8_t>(u >> 8);
                        ++small_cnt;
                    } else {
                        const uint32_t mag = (static_cast<uint32_t>(big_rank[e]) << 7) | (u & 0x7Fu);
                        row[t] = static_cast<uint16_t>((u & 0x8000u) ? (base4 - 1u - mag) : (base4 + 1u + mag));
                    }
                }
                a4[0] = static_cast<uint8_t>(row[0] & 0xFFu);
                a4[1] = static_cast<uint8_t>(row[0] >> 8);
                a4 += 2u;
            }
            write_u32_le_ptr(p4_p3_raw, small_cnt);
            const uint64_t p4_p3_len = 4ull + static_cast<uint64_t>(small_cnt) * 2ull;

            // Fast branchless fused single-pass evaluation across all 4 ko in {0..3}
            uint32_t q_hist[4][256] = {};
            uint64_t rem_bits[4] = {};
            uint32_t esc_cnt[4] = {};
            const uint32_t k_base_hi = p4_K_big - 1u;
            for (uint64_t ci = 0u; ci < hd_elems; ++ci) {
                const uint16_t* const row = codes_cdt + ci * seq_len;
                uint16_t prev = row[0];
                for (uint32_t t = 1u; t < seq_len; ++t) {
                    const uint16_t cur = row[t];
                    const uint16_t diff = static_cast<uint16_t>(cur - prev);
                    const uint32_t zz = static_cast<uint32_t>(static_cast<uint16_t>((diff << 1) ^ static_cast<uint16_t>(0u - (diff >> 15))));
                    if (prev == base4) {
                        const uint32_t qb = (zz < 255u) ? zz : 255u;
                        const uint32_t ie = (zz >= 255u) ? 1u : 0u;
                        q_hist[0][qb] += 1u; esc_cnt[0] += ie;
                        q_hist[1][qb] += 1u; esc_cnt[1] += ie;
                        q_hist[2][qb] += 1u; esc_cnt[2] += ie;
                        q_hist[3][qb] += 1u; esc_cnt[3] += ie;
                    } else {
                        const uint32_t pmag = (prev > base4) ? (prev - base4 - 1u) : (base4 - 1u - prev);
                        const uint32_t bk = k_base_hi - (pmag >> 7);
                        const uint32_t k0 = (bk <= 8u) ? bk : 8u;
                        const uint32_t k1 = (bk + 1u <= 8u) ? (bk + 1u) : 8u;
                        const uint32_t k2 = (bk + 2u <= 8u) ? (bk + 2u) : 8u;
                        const uint32_t k3 = (bk + 3u <= 8u) ? (bk + 3u) : 8u;
                        const uint32_t q0 = zz >> k0, q1 = zz >> k1, q2 = zz >> k2, q3 = zz >> k3;
                        q_hist[0][q0 < 255u ? q0 : 255u] += 1u; esc_cnt[0] += (q0 >= 255u); rem_bits[0] += k0;
                        q_hist[1][q1 < 255u ? q1 : 255u] += 1u; esc_cnt[1] += (q1 >= 255u); rem_bits[1] += k1;
                        q_hist[2][q2 < 255u ? q2 : 255u] += 1u; esc_cnt[2] += (q2 >= 255u); rem_bits[2] += k2;
                        q_hist[3][q3 < 255u ? q3 : 255u] += 1u; esc_cnt[3] += (q3 >= 255u); rem_bits[3] += k3;
                    }
                    prev = cur;
                }
            }

            uint32_t p4_k_off = 0u;
            uint64_t best_est = std::numeric_limits<uint64_t>::max();
            const double inv_n = 1.0 / static_cast<double>(std::max<uint64_t>(1u, n_deltas));
            for (uint32_t ko = 0u; ko < 4u; ++ko) {
                const uint64_t r_len = (rem_bits[ko] + 7ull) >> 3;
                const uint64_t p2_len = 8ull + r_len + static_cast<uint64_t>(esc_cnt[ko]) * 2ull;
                double ent_q = 0.0;
                for (int s = 0; s < 256; ++s) {
                    if (q_hist[ko][s] == 0u) continue;
                    const double p = static_cast<double>(q_hist[ko][s]) * inv_n;
                    ent_q -= p * std::log2(p);
                }
                const uint64_t est = static_cast<uint64_t>((ent_q / 8.0) * static_cast<double>(n_deltas)) + p2_len;
                if (est < best_est) {
                    best_est = est;
                    p4_k_off = ko;
                }
            }

            const uint64_t rem_len = (rem_bits[p4_k_off] + 7ull) >> 3;
            const uint32_t best_esc_cnt = esc_cnt[p4_k_off];
            const uint64_t p4_p2_len = 8ull + rem_len + static_cast<uint64_t>(best_esc_cnt) * 2ull;
            uint8_t* const p4_p2_raw = g_tls_scratch.p4_p2.ensure(static_cast<size_t>(p4_p2_len));
            if (!p4_p2_raw) return -3;

            write_u32_le_ptr(p4_p2_raw + 0u, static_cast<uint32_t>(rem_len));
            write_u32_le_ptr(p4_p2_raw + 4u, best_esc_cnt);
            uint8_t* const rem_out = p4_p2_raw + 8u;
            uint8_t* const esc_out = rem_out + rem_len;

            // Materialize & bit-pack p1_raw / p2_raw ONCE for winning ko using a 64-bit bit-reservoir
            uint64_t qi = 0u, r_pos = 0u;
            uint32_t ei = 0u;
            uint64_t acc = 0ull;
            uint32_t nbits = 0u;
            const int32_t ko_s = static_cast<int32_t>(p4_k_off);
            for (uint64_t ci = 0u; ci < hd_elems; ++ci) {
                const uint16_t* const row = codes_cdt + ci * seq_len;
                uint16_t prev = row[0];
                for (uint32_t t = 1u; t < seq_len; ++t) {
                    const uint16_t cur = row[t];
                    const uint16_t diff = static_cast<uint16_t>(cur - prev);
                    const uint16_t zz = static_cast<uint16_t>((diff << 1) ^ static_cast<uint16_t>(0u - (diff >> 15)));
                    int32_t k = 0;
                    if (prev != base4) {
                        const uint32_t pmag = (prev > base4) ? (prev - base4 - 1u) : (base4 - 1u - prev);
                        k = static_cast<int32_t>(p4_K_big) - 1 - static_cast<int32_t>(pmag >> 7) + ko_s;
                        if (k < 0) k = 0;
                        else if (k > 8) k = 8;
                    }
                    const uint16_t q = static_cast<uint16_t>(zz >> k);
                    if (q >= 255u) {
                        p4_p1_raw[qi++] = 255u;
                        esc_out[static_cast<size_t>(ei) * 2u + 0u] = static_cast<uint8_t>(q & 0xFFu);
                        esc_out[static_cast<size_t>(ei) * 2u + 1u] = static_cast<uint8_t>(q >> 8);
                        ++ei;
                    } else {
                        p4_p1_raw[qi++] = static_cast<uint8_t>(q);
                    }
                    if (k > 0) {
                        const uint64_t rem = static_cast<uint64_t>(zz & ((1u << k) - 1u));
                        acc |= rem << nbits;
                        nbits += static_cast<uint32_t>(k);
                        if (nbits >= 56u) {
                            write_u32_le_ptr(rem_out + r_pos, static_cast<uint32_t>(acc));
                            r_pos += 4u;
                            acc >>= 32;
                            nbits -= 32u;
                        }
                    }
                    prev = cur;
                }
            }
            while (nbits >= 8u) {
                rem_out[r_pos++] = static_cast<uint8_t>(acc & 0xFFu);
                acc >>= 8;
                nbits -= 8u;
            }
            if (nbits > 0u) rem_out[r_pos++] = static_cast<uint8_t>(acc & 0xFFu);

            // Disjoint per-plane scratch slices inside r16_scr -> lock-free parallel encode for pi in [1,2,3]!
            const uint64_t len_arr[4] = {p4_p0_len, n_deltas, p4_p2_len, p4_p3_len};
            uint64_t scr_off[4] = {};
            uint64_t scr_cap_arr[4] = {};
            uint64_t total_scr = 0u;
            for (int pi = 0; pi < 4; ++pi) {
                scr_off[pi] = total_scr;
                scr_cap_arr[pi] = len_arr[pi] + 64u;
                total_scr += scr_cap_arr[pi];
            }
            uint16_t* const p4_scr = g_tls_scratch.r16_scr.ensure(static_cast<size_t>(total_scr));
            uint8_t* const p4_c0 = g_tls_scratch.c0.ensure(static_cast<size_t>(p4_p0_len));
            uint8_t* const p4_c1 = g_tls_scratch.c1.ensure(static_cast<size_t>(n_deltas));
            uint8_t* const p4_c2 = g_tls_scratch.c2.ensure(static_cast<size_t>(p4_p2_len));
            uint8_t* const p4_c3 = g_tls_scratch.c3.ensure(static_cast<size_t>(p4_p3_len));
            if (p4_scr && p4_c0 && p4_c1 && p4_c2 && p4_c3) {
                uint8_t p4_pc[4] = {kDbPlaneRaw, kDbPlaneRaw, kDbPlaneRaw, kDbPlaneRaw};
                uint64_t p4_len[4] = {};
                const uint8_t* p4_blob[4] = {};
                const uint8_t* raw_arr[4] = {p4_p0_raw, p4_p1_raw, p4_p2_raw, p4_p3_raw};
                uint8_t* dst_arr[4] = {p4_c0, p4_c1, p4_c2, p4_c3};

                auto enc_plane = [&](int pi) noexcept {
                    p4_blob[pi] = raw_arr[pi];
                    p4_len[pi] = len_arr[pi];
                    if (len_arr[pi] >= 64u) {
                        const uint64_t cl = compact_rans16_4l_encode_stream(
                            raw_arr[pi], len_arr[pi], dst_arr[pi], len_arr[pi],
                            p4_scr + scr_off[pi], scr_cap_arr[pi]);
                        if (cl > 0u && cl < len_arr[pi]) {
                            p4_pc[pi] = kDbPlaneRans16_4L;
                            p4_blob[pi] = dst_arr[pi];
                            p4_len[pi] = cl;
                        }
                    }
                };
                enc_plane(0);
                if (n_deltas >= 65536ull && pool.num_threads() > 1) {
                    pool.parallel_for_min(3u, 2u, [&](uint32_t pb, uint32_t pe) {
                        for (uint32_t p = pb; p < pe; ++p) enc_plane(static_cast<int>(p + 1u));
                    });
                } else {
                    for (int pi = 1; pi < 4; ++pi) enc_plane(pi);
                }

                uint64_t sum4 = 0u;
                for (int pi = 0; pi < 4; ++pi) sum4 += p4_len[pi];
                const uint64_t p4_total = kDbHeaderBytes + 16ull + sum4;
                if (p4_total < raw_bytes) {
                    if (!p5_cand.empty() && p5_cand.size() < p4_total) return emit_p5_cand();
                    if (p4_total > static_cast<uint64_t>(dst_cap)) return -2;
                    uint32_t body_crc = 0u;
                    for (int pi = 0; pi < 4; ++pi) {
                        if (p4_len[pi] > 0u) body_crc = crc32_ieee_update(body_crc, p4_blob[pi], static_cast<size_t>(p4_len[pi]));
                    }
                    std::memcpy(dst, "NXDB3001", 8u);
                    dst[8]  = kDbPredZeroCollapseRice;
                    dst[9]  = 2u;
                    dst[10] = 4u;
                    dst[11] = static_cast<uint8_t>(1u | ((p4_k_off & 3u) << 1));
                    dst[12] = p4_pc[0];
                    dst[13] = p4_pc[1];
                    dst[14] = p4_pc[2];
                    dst[15] = p4_pc[3];
                    write_u32_le_ptr(dst + 16u, n_heads);
                    write_u32_le_ptr(dst + 20u, seq_len);
                    write_u32_le_ptr(dst + 24u, head_dim);
                    write_u32_le_ptr(dst + 28u, body_crc);
                    for (int pi = 0; pi < 4; ++pi) {
                        write_u32_le_ptr(dst + 32u + pi * 4u, static_cast<uint32_t>(p4_len[pi]));
                    }
                    uint8_t* p_out = dst + 48u;
                    for (int pi = 0; pi < 4; ++pi) {
                        if (p4_len[pi] > 0u) {
                            std::memcpy(p_out, p4_blob[pi], static_cast<size_t>(p4_len[pi]));
                            p_out += p4_len[pi];
                        }
                    }
                    if (out_bytes) *out_bytes = static_cast<size_t>(p4_total);
                    return 0;
                }
            }
        }
    }

    if (!allow_p3) return emit_p5_cand();

    // 3. Fallback (or direct when pred_mask only allows p3): pred_id=3 (PRED_COMPACT_MONO_DELTA)
    uint8_t used_exps[256] = {};
    uint8_t exp_to_rank[256] = {};
    uint32_t K = 0u;
    for (uint32_t e = 0u; e < 256u; ++e) {
        if (exp_hist[e] > 0u) {
            exp_to_rank[e] = static_cast<uint8_t>(K);
            used_exps[K++] = static_cast<uint8_t>(e);
        }
    }
    const uint32_t base = K * 128u;
    auto to_code = [&](uint16_t u) noexcept -> uint16_t {
        const uint32_t r = exp_to_rank[(u >> 7) & 0xFFu];
        const uint32_t mag = (r << 7) | (u & 0x7Fu);
        return static_cast<uint16_t>((u & 0x8000u) ? (base - 1u - mag) : (base + mag));
    };

    const uint64_t p0_len = 1ull + static_cast<uint64_t>(K) + hd_elems * 2ull;
    uint8_t* const p0_raw = g_tls_scratch.p0.ensure(static_cast<size_t>(p0_len));
    uint8_t* const hi_raw = n_deltas ? g_tls_scratch.hi.ensure(static_cast<size_t>(n_deltas)) : nullptr;
    uint8_t* const lo_raw = n_deltas ? g_tls_scratch.lo.ensure(static_cast<size_t>(n_deltas)) : nullptr;
    const uint64_t max_pl = std::max(p0_len, n_deltas);
    uint8_t* const c0_buf = g_tls_scratch.c0.ensure(static_cast<size_t>(p0_len));
    uint8_t* const c1_buf = n_deltas ? g_tls_scratch.c1.ensure(static_cast<size_t>(n_deltas)) : nullptr;
    uint8_t* const c2_buf = n_deltas ? g_tls_scratch.c2.ensure(static_cast<size_t>(n_deltas)) : nullptr;
    const uint64_t scr_cap = max_pl + 64u;
    uint16_t* const r16_scr = g_tls_scratch.r16_scr.ensure(static_cast<size_t>(scr_cap));
    uint16_t* const t_cdt = g_tls_scratch.p4_codes.ensure(static_cast<size_t>(total));
    if (!p0_raw || !c0_buf || !r16_scr || !t_cdt || (n_deltas > 0u && (!hi_raw || !lo_raw || !c1_buf || !c2_buf))) {
        return -3;
    }

    // 16x16 L1D-blocked [H,T,D] -> [H,D,T] transpose for pred_id=3
    alignas(32) uint16_t tile3[16][16];
    for (uint32_t h = 0u; h < n_heads; ++h) {
        const uint16_t* const h_src = src_head_ptr(h);
        uint16_t* const h_dst = t_cdt + static_cast<uint64_t>(h) * head_dim * seq_len;
        for (uint32_t t0 = 0u; t0 < seq_len; t0 += 16u) {
            const uint32_t nt = std::min<uint32_t>(16u, seq_len - t0);
            for (uint32_t d0 = 0u; d0 < head_dim; d0 += 16u) {
                const uint32_t nd = std::min<uint32_t>(16u, head_dim - d0);
                for (uint32_t ti = 0u; ti < nt; ++ti) {
                    std::memcpy(tile3[ti], h_src + static_cast<uint64_t>(t0 + ti) * head_dim + d0,
                                static_cast<size_t>(nd) * sizeof(uint16_t));
                }
                for (uint32_t di = 0u; di < nd; ++di) {
                    uint16_t* const drow = h_dst + static_cast<uint64_t>(d0 + di) * seq_len + t0;
                    for (uint32_t ti = 0u; ti < nt; ++ti) drow[ti] = tile3[ti][di];
                }
            }
        }
    }

    p0_raw[0] = static_cast<uint8_t>(K - 1u);
    std::memcpy(p0_raw + 1u, used_exps, K);
    uint8_t* anchor_ptr = p0_raw + 1u + K;

    uint64_t d_idx = 0u;
    for (uint64_t ci = 0u; ci < hd_elems; ++ci) {
        const uint16_t* const row = t_cdt + ci * seq_len;
        uint16_t prev = to_code(row[0]);
        anchor_ptr[0] = static_cast<uint8_t>(prev & 0xFFu);
        anchor_ptr[1] = static_cast<uint8_t>((prev >> 8) & 0xFFu);
        anchor_ptr += 2u;
        for (uint32_t t = 1u; t < seq_len; ++t) {
            const uint16_t cur = to_code(row[t]);
            const uint16_t diff = static_cast<uint16_t>(cur - prev);
            prev = cur;
            const uint16_t zz = static_cast<uint16_t>((diff << 1) ^ static_cast<uint16_t>(0u - (diff >> 15)));
            hi_raw[d_idx] = static_cast<uint8_t>(zz >> 8);
            lo_raw[d_idx] = static_cast<uint8_t>(zz & 0xFFu);
            ++d_idx;
        }
    }

    uint8_t pc0 = kDbPlaneRaw, pc1 = kDbPlaneRaw, pc2 = kDbPlaneRaw;
    const uint8_t* b0 = p0_raw; uint64_t l0 = p0_len;
    const uint8_t* b1 = hi_raw; uint64_t l1 = n_deltas;
    const uint8_t* b2 = lo_raw; uint64_t l2 = n_deltas;

    if (p0_len >= 64u) {
        const uint64_t cl0 = compact_rans16_encode_stream(p0_raw, p0_len, c0_buf, p0_len, r16_scr, scr_cap);
        if (cl0 > 0u && cl0 < p0_len) { pc0 = kDbPlaneRans16; b0 = c0_buf; l0 = cl0; }
    }
    if (n_deltas >= 64u) {
        const uint64_t cl1 = compact_rans16_encode_stream(hi_raw, n_deltas, c1_buf, n_deltas, r16_scr, scr_cap);
        if (cl1 > 0u && cl1 < n_deltas) { pc1 = kDbPlaneRans16; b1 = c1_buf; l1 = cl1; }
        if (fast_entropy_bytes(lo_raw, n_deltas) <= 7.85f) {
            const uint64_t cl2 = compact_rans16_encode_stream(lo_raw, n_deltas, c2_buf, n_deltas, r16_scr, scr_cap);
            if (cl2 > 0u && cl2 < n_deltas) { pc2 = kDbPlaneRans16; b2 = c2_buf; l2 = cl2; }
        }
    }

    const uint64_t pred3_sz = kDbHeaderBytes + 12ull + l0 + l1 + l2;
    if (pred3_sz < raw_bytes) {
        if (!p5_cand.empty() && p5_cand.size() < pred3_sz) return emit_p5_cand();
        if (pred3_sz > static_cast<uint64_t>(dst_cap)) return -2;
        uint32_t body_crc3 = (l0 > 0u) ? crc32_ieee_update(0u, b0, static_cast<size_t>(l0)) : 0u;
        if (l1 > 0u) body_crc3 = crc32_ieee_update(body_crc3, b1, static_cast<size_t>(l1));
        if (l2 > 0u) body_crc3 = crc32_ieee_update(body_crc3, b2, static_cast<size_t>(l2));
        std::memcpy(dst, "NXDB3001", 8u);
        dst[8]  = kDbPredCompactMonoDelta;
        dst[9]  = 2u;
        dst[10] = 3u;
        dst[11] = 1u;
        dst[12] = pc0;
        dst[13] = pc1;
        dst[14] = pc2;
        dst[15] = static_cast<uint8_t>(K - 1u);
        write_u32_le_ptr(dst + 16u, n_heads);
        write_u32_le_ptr(dst + 20u, seq_len);
        write_u32_le_ptr(dst + 24u, head_dim);
        write_u32_le_ptr(dst + 28u, body_crc3);
        write_u32_le_ptr(dst + 32u, static_cast<uint32_t>(l0));
        write_u32_le_ptr(dst + 36u, static_cast<uint32_t>(l1));
        write_u32_le_ptr(dst + 40u, static_cast<uint32_t>(l2));
        uint8_t* p_out = dst + 44u;
        if (l0 > 0u) { std::memcpy(p_out, b0, static_cast<size_t>(l0)); p_out += l0; }
        if (l1 > 0u) { std::memcpy(p_out, b1, static_cast<size_t>(l1)); p_out += l1; }
        if (l2 > 0u) { std::memcpy(p_out, b2, static_cast<size_t>(l2)); }
        if (out_bytes) *out_bytes = static_cast<size_t>(pred3_sz);
        return 0;
    }
    return emit_p5_cand();
}

NEXUS_API int32_t nexus_delta_bp_encode_bf16(
    const uint16_t* src_bf16,
    uint32_t n_heads,
    uint32_t seq_len,
    uint32_t head_dim,
    uint8_t* dst,
    size_t dst_cap,
    size_t* out_bytes
) {
    return nexus_delta_bp_encode_bf16_ex(
        src_bf16, nullptr, n_heads, seq_len, head_dim,
        NEXUS_DB_PRED_MASK_P3 | NEXUS_DB_PRED_MASK_P4,
        dst, dst_cap, out_bytes);
}

NEXUS_API int32_t nexus_delta_bp_decode_bf16_ex(
    const uint8_t* src,
    size_t src_bytes,
    uint16_t* dst_k_bf16,
    uint16_t* dst_v_bf16_or_null,
    size_t dst_elems_total,
    int32_t verify_crc,
    uint32_t* out_n_heads,
    uint32_t* out_seq_len,
    uint32_t* out_head_dim
) {
    if (!src || !dst_k_bf16 || src_bytes < kDbHeaderBytes) return -1;
    if (std::memcmp(src, "NXDB3001", 8u) != 0) return -2;

    const uint8_t pred_id = src[8];
    const uint8_t elem_bytes = src[9];
    const uint8_t num_planes = src[10];
    const uint8_t flags = src[11];
    const bool do_crc = (verify_crc != 0);

    // Native pred_id=5: head/tile-partitioned P4-SIMD (lock-free parallel decode + TLS dt_buf)
    if (pred_id == kDbPredHeadPartP5) {
        if (elem_bytes != 2u || num_planes != 0u || (flags & 1u) == 0u) return -4;
        const uint32_t k_off = (flags >> 1) & 3u;
        const uint32_t d_tile = static_cast<uint32_t>(src[12]) | (static_cast<uint32_t>(src[13]) << 8);
        const uint32_t H = read_u32_le(src + 16u);
        const uint32_t T = read_u32_le(src + 20u);
        const uint32_t D = read_u32_le(src + 24u);
        const uint32_t body_crc_exp = read_u32_le(src + 28u);
        if (H == 0u || T < 2u || D == 0u || d_tile == 0u || d_tile > D) return -2;
        if (dst_v_bf16_or_null && (H & 1u) != 0u) return -2;
        const uint64_t total = static_cast<uint64_t>(H) * T * D;
        if (total > static_cast<uint64_t>(dst_elems_total)) return -1;
        const uint64_t body_len = static_cast<uint64_t>(src_bytes) - kDbHeaderBytes;
        const uint8_t* const body = src + kDbHeaderBytes;
        if (do_crc && (body_len > 0u ? (body_len >= 65536ull ? crc32_ieee_parallel(body, body_len) : crc32_ieee_fast(body, body_len)) : 0u) != body_crc_exp) return -2;
        if (body_len < 7u) return -2;
        const uint32_t e_floor = body[0];
        const uint32_t K_big = body[1];
        if (K_big == 0u || K_big > 255u || body_len < 2ull + K_big + 4ull) return -2;
        const uint8_t* const big_exps = body + 2u;
        for (uint32_t i = 0u; i < K_big; ++i) {
            if (big_exps[i] < e_floor || (i > 0u && big_exps[i] <= big_exps[i - 1u])) return -2;
        }
        const uint32_t n_parts = read_u32_le(body + 2u + K_big);
        const uint32_t tiles_per_h = (D + d_tile - 1u) / d_tile;
        if (n_parts != H * tiles_per_h) return -2;
        const uint64_t dir_off = 2ull + K_big + 4ull;
        const uint64_t data_off = dir_off + static_cast<uint64_t>(n_parts) * 4ull;
        if (data_off > body_len) return -2;
        const uint64_t data_len = body_len - data_off;
        const uint8_t* const dir_p = body + dir_off;
        const uint8_t* const data_p = body + data_off;
        const uint32_t base5 = K_big * 128u;
        const uint32_t half_h = dst_v_bf16_or_null ? (H >> 1) : H;

        // Branchless inv_code_lut[K_big * 256 + 1] + k_lut[K_big * 256 + 1] via TLS scratch
        const uint32_t max_code5_dec = K_big * 256u;
        uint16_t* const inv_ptr = g_tls_scratch.p5_inv_lut.ensure(static_cast<size_t>(max_code5_dec) + 1u);
        uint8_t* const k_lut_dec = g_tls_scratch.p5_qcomp.ensure(static_cast<size_t>(max_code5_dec) + 1u);
        if (!inv_ptr || !k_lut_dec) return -3;
        std::memset(inv_ptr, 0, (static_cast<size_t>(max_code5_dec) + 1u) * sizeof(uint16_t));
        std::memset(k_lut_dec, 0, static_cast<size_t>(max_code5_dec) + 1u);
        for (uint32_t r = 0u; r < K_big; ++r) {
            const uint16_t eb = static_cast<uint16_t>(big_exps[r]) << 7;
            int32_t kv = static_cast<int32_t>(K_big) - 1 - static_cast<int32_t>(r) + static_cast<int32_t>(k_off);
            if (kv < 0) kv = 0; else if (kv > 8) kv = 8;
            const uint8_t kb = static_cast<uint8_t>(kv);
            for (uint32_t m = 0u; m < 128u; ++m) {
                const uint32_t mag = (r << 7) | m;
                inv_ptr[base5 + 1u + mag] = static_cast<uint16_t>(eb | m);
                inv_ptr[base5 - 1u - mag] = static_cast<uint16_t>(0x8000u | eb | m);
                k_lut_dec[base5 + 1u + mag] = kb;
                k_lut_dec[base5 - 1u - mag] = kb;
            }
        }

        auto transpose_u16_8x8_from_dt = [](
            const uint16_t* src, size_t src_stride,
            uint16_t* dst, size_t dst_stride
        ) noexcept {
#if defined(NEXUS_NX_AVX2) || (defined(NEXUS_NX_X64) && defined(__SSE2__))
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 0u * src_stride));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 1u * src_stride));
            const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 2u * src_stride));
            const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 3u * src_stride));
            const __m128i r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 4u * src_stride));
            const __m128i r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 5u * src_stride));
            const __m128i r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 6u * src_stride));
            const __m128i r7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 7u * src_stride));
            const __m128i t0 = _mm_unpacklo_epi16(r0, r1), t1 = _mm_unpackhi_epi16(r0, r1);
            const __m128i t2 = _mm_unpacklo_epi16(r2, r3), t3 = _mm_unpackhi_epi16(r2, r3);
            const __m128i t4 = _mm_unpacklo_epi16(r4, r5), t5 = _mm_unpackhi_epi16(r4, r5);
            const __m128i t6 = _mm_unpacklo_epi16(r6, r7), t7 = _mm_unpackhi_epi16(r6, r7);
            const __m128i u0 = _mm_unpacklo_epi32(t0, t2), u1 = _mm_unpackhi_epi32(t0, t2);
            const __m128i u2 = _mm_unpacklo_epi32(t1, t3), u3 = _mm_unpackhi_epi32(t1, t3);
            const __m128i u4 = _mm_unpacklo_epi32(t4, t6), u5 = _mm_unpackhi_epi32(t4, t6);
            const __m128i u6 = _mm_unpacklo_epi32(t5, t7), u7 = _mm_unpackhi_epi32(t5, t7);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0u * dst_stride), _mm_unpacklo_epi64(u0, u4));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 1u * dst_stride), _mm_unpackhi_epi64(u0, u4));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 2u * dst_stride), _mm_unpacklo_epi64(u1, u5));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 3u * dst_stride), _mm_unpackhi_epi64(u1, u5));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 4u * dst_stride), _mm_unpacklo_epi64(u2, u6));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 5u * dst_stride), _mm_unpackhi_epi64(u2, u6));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 6u * dst_stride), _mm_unpacklo_epi64(u3, u7));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 7u * dst_stride), _mm_unpackhi_epi64(u3, u7));
#else
            for (size_t r = 0u; r < 8u; ++r) {
                for (size_t c = 0u; c < 8u; ++c) dst[c * dst_stride + r] = src[r * src_stride + c];
            }
#endif
        };

        std::atomic<bool> ok5{true};
        auto dec_part5 = [&](uint32_t pi) {
            const uint32_t p_rel = read_u32_le(dir_p + static_cast<size_t>(pi) * 4u);
            const uint32_t p_end = (pi + 1u < n_parts)
                ? read_u32_le(dir_p + static_cast<size_t>(pi + 1u) * 4u)
                : static_cast<uint32_t>(data_len);
            if (p_rel > p_end || p_end > data_len || (p_end - p_rel) < 20u) {
                ok5.store(false, std::memory_order_relaxed); return;
            }
            const uint8_t* const pp = data_p + p_rel;
            const uint64_t plen = p_end - p_rel;
            const uint8_t q_codec = pp[0];
            const uint32_t small_cnt = read_u32_le(pp + 4u);
            const uint32_t esc_cnt = read_u32_le(pp + 8u);
            const uint32_t rem_len = read_u32_le(pp + 12u);
            const uint32_t q_len = read_u32_le(pp + 16u);
            const uint32_t h = pi / tiles_per_h;
            const uint32_t ti = pi % tiles_per_h;
            const uint32_t d0 = ti * d_tile;
            const uint32_t pd = std::min<uint32_t>(d_tile, D - d0);
            const uint64_t p_deltas = static_cast<uint64_t>(pd) * (T - 1u);
            const uint64_t need = 20ull + static_cast<uint64_t>(pd) * 2ull +
                static_cast<uint64_t>(small_cnt) * 2ull + rem_len +
                static_cast<uint64_t>(esc_cnt) * 2ull + q_len;
            if (need != plen) { ok5.store(false, std::memory_order_relaxed); return; }

            const uint8_t* const anc_p = pp + 20u;
            const uint8_t* const small_p = anc_p + static_cast<size_t>(pd) * 2u;
            const uint8_t* const rem_p = small_p + static_cast<size_t>(small_cnt) * 2u;
            const uint8_t* const esc_p = rem_p + rem_len;
            const uint8_t* const q_src = esc_p + static_cast<size_t>(esc_cnt) * 2u;

            // Validate tANS/rANS stream strictly without ever overflowing buffers!
            if (p_deltas == 0u && q_len != 0u) { ok5.store(false, std::memory_order_relaxed); return; }

            const uint8_t* q_dec = q_src;
            if (q_codec == kDbPlaneRaw) {
                if (q_len != p_deltas) { ok5.store(false, std::memory_order_relaxed); return; }
            } else if (q_codec == kDbPlaneRans16_4L) {
                uint8_t* const qb = g_tls_scratch.dhi.ensure(static_cast<size_t>(p_deltas));
                if (!qb || !compact_rans16_4l_decode_stream(q_src, q_len, qb, p_deltas)) {
                    ok5.store(false, std::memory_order_relaxed); return;
                }
                q_dec = qb;
            } else if (q_codec == kDbPlaneTans10_8L) {
                uint8_t* const qb = g_tls_scratch.dhi.ensure(static_cast<size_t>(p_deltas));
                if (!qb || q_len < 50u) { ok5.store(false, std::memory_order_relaxed); return; }
                TansDecTableV7 qtbl;
                uint64_t qo = 0u;
                if (!tans_read_sparse_table_v7(q_src, q_len, qo, qtbl) || q_len - qo < 48u) {
                    ok5.store(false, std::memory_order_relaxed); return;
                }
                uint16_t st8[8]; uint32_t len8[8]; uint64_t sum_l = 0ull;
                for (int l = 0; l < 8; ++l) {
                    st8[l] = static_cast<uint16_t>(q_src[qo] | (uint16_t(q_src[qo + 1u]) << 8)); qo += 2u;
                    if (st8[l] >= kTansL || (qtbl.is_const != 0u && st8[l] != 0u)) { ok5.store(false, std::memory_order_relaxed); return; }
                }
                for (int l = 0; l < 8; ++l) {
                    len8[l] = read_u32_le(q_src + qo); qo += 4u;
                    if (qtbl.is_const != 0u ? (len8[l] != 0u) : (len8[l] == 0u)) { ok5.store(false, std::memory_order_relaxed); return; }
                    sum_l += len8[l];
                }
                if (sum_l != q_len - qo) { ok5.store(false, std::memory_order_relaxed); return; }
                if (qtbl.is_const != 0u) {
                    std::memset(qb, qtbl.const_sym, static_cast<size_t>(p_deltas));
                } else {
                    const uint8_t* start[8]; const uint8_t* end8[8]; uint32_t st[8]; uint64_t rb[8];
                    const uint8_t* cur = q_src + qo;
                    bool all_ge9 = (p_deltas >= 32u);
                    for (int l = 0; l < 8; ++l) {
                        start[l] = cur; cur += len8[l]; end8[l] = cur;
                        if (cur[-1] == 0u) { ok5.store(false, std::memory_order_relaxed); return; }
                        const uint32_t lead = static_cast<uint32_t>(std::countl_zero(static_cast<uint32_t>(cur[-1])) - 24) + 1u;
                        rb[l] = static_cast<uint64_t>(len8[l]) * 8ull - lead;
                        st[l] = st8[l];
                        if (len8[l] < 9u) all_ge9 = false;
                    }
                    uint64_t idx = 0u;
                    if (all_ge9) {
                        const uint8_t* lp[8];
                        uint32_t lc[8];
                        for (int l = 0; l < 8; ++l) {
                            const uint32_t c = static_cast<uint32_t>(std::countl_zero(static_cast<uint32_t>(end8[l][-1])) - 24) + 1u;
                            lp[l] = end8[l] - 8 - (c >> 3);
                            lc[l] = c & 7u;
                        }
                        const uint32_t* const qlut = qtbl.lut;
                        for (;;) {
                            const uint64_t rem_it = (p_deltas - idx) >> 5;
                            if (rem_it == 0u) break;
                            size_t min_b = static_cast<size_t>(lp[0] - start[0]);
                            for (int l = 1; l < 8; ++l) min_b = std::min(min_b, static_cast<size_t>(lp[l] - start[l]));
                            if (min_b < 5u) break;
                            alignas(16) uint32_t lo_w[4];
                            alignas(16) uint32_t hi_w[4];
                            for (uint32_t half = 0u; half < 2u; ++half) {
                                const uint32_t l = half * 4u;
                                uint32_t c0 = lc[l+0u], c1 = lc[l+1u], c2 = lc[l+2u], c3 = lc[l+3u];
                                uint32_t s0 = st[l+0u], s1 = st[l+1u], s2 = st[l+2u], s3 = st[l+3u];
                                const uint8_t* p0 = lp[l+0u], *p1 = lp[l+1u], *p2 = lp[l+2u], *p3 = lp[l+3u];
                                uint64_t bc0 = load_le64_unaligned(p0) << c0;
                                uint64_t bc1 = load_le64_unaligned(p1) << c1;
                                uint64_t bc2 = load_le64_unaligned(p2) << c2;
                                uint64_t bc3 = load_le64_unaligned(p3) << c3;
                                uint32_t* const dw = (half == 0u) ? lo_w : hi_w;
                                for (uint32_t step = 0u; step < 4u; ++step) {
                                    const uint32_t e0 = qlut[s0]; const uint32_t n0 = (e0 >> 8) & 0xFu;
                                    const uint32_t e1 = qlut[s1]; const uint32_t n1 = (e1 >> 8) & 0xFu;
                                    const uint32_t e2 = qlut[s2]; const uint32_t n2 = (e2 >> 8) & 0xFu;
                                    const uint32_t e3 = qlut[s3]; const uint32_t n3 = (e3 >> 8) & 0xFu;
                                    dw[step] = (e0 & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
                                    s0 = (e0 >> 16) + static_cast<uint32_t>((bc0 >> 54) >> ((e0 >> 12) & 0xFu));
                                    s1 = (e1 >> 16) + static_cast<uint32_t>((bc1 >> 54) >> ((e1 >> 12) & 0xFu));
                                    s2 = (e2 >> 16) + static_cast<uint32_t>((bc2 >> 54) >> ((e2 >> 12) & 0xFu));
                                    s3 = (e3 >> 16) + static_cast<uint32_t>((bc3 >> 54) >> ((e3 >> 12) & 0xFu));
                                    bc0 <<= n0; c0 += n0;
                                    bc1 <<= n1; c1 += n1;
                                    bc2 <<= n2; c2 += n2;
                                    bc3 <<= n3; c3 += n3;
                                }
                                lp[l+0u] = p0 - (c0 >> 3); lc[l+0u] = c0 & 7u;
                                lp[l+1u] = p1 - (c1 >> 3); lc[l+1u] = c1 & 7u;
                                lp[l+2u] = p2 - (c2 >> 3); lc[l+2u] = c2 & 7u;
                                lp[l+3u] = p3 - (c3 >> 3); lc[l+3u] = c3 & 7u;
                                st[l+0u] = s0; st[l+1u] = s1; st[l+2u] = s2; st[l+3u] = s3;
                            }
#if defined(NEXUS_NX_AVX2) || (defined(NEXUS_NX_X64) && defined(__SSE2__))
                            const __m128i lv = _mm_load_si128(reinterpret_cast<const __m128i*>(lo_w));
                            const __m128i hv = _mm_load_si128(reinterpret_cast<const __m128i*>(hi_w));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(qb + idx +  0u), _mm_unpacklo_epi32(lv, hv));
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(qb + idx + 16u), _mm_unpackhi_epi32(lv, hv));
#else
                            for (uint32_t step = 0u; step < 4u; ++step) {
                                std::memcpy(qb + idx + step * 8u + 0u, &lo_w[step], 4u);
                                std::memcpy(qb + idx + step * 8u + 4u, &hi_w[step], 4u);
                            }
#endif
                            idx += 32ull;
                        }
                        for (int l = 0; l < 8; ++l) {
                            rb[l] = static_cast<uint64_t>(lp[l] - start[l]) * 8ull + (64ull - lc[l]);
                        }
                    }
                    for (; idx < p_deltas; ++idx) {
                        const uint32_t l = static_cast<uint32_t>(idx & 7u);
                        const uint32_t entry = qtbl.lut[st[l]];
                        const uint32_t nb = (entry >> 8) & 0xFu;
                        if (nb > rb[l]) { ok5.store(false, std::memory_order_relaxed); return; }
                        const uint64_t nr = rb[l] - nb;
                        uint32_t bits = 0u;
                        if (nb > 0u) {
                            const uint64_t blo = nr >> 3;
                            const uint32_t bsh = static_cast<uint32_t>(nr & 7u);
                            const uint64_t avail = static_cast<uint64_t>(len8[l]) - blo;
                            uint32_t chk = start[l][blo];
                            if (avail > 1u) chk |= static_cast<uint32_t>(start[l][blo + 1u]) << 8;
                            if (avail > 2u) chk |= static_cast<uint32_t>(start[l][blo + 2u]) << 16;
                            bits = (chk >> bsh) & kMask10[nb];
                        }
                        rb[l] = nr;
                        st[l] = (entry >> 16) + bits;
                        qb[idx] = static_cast<uint8_t>(entry & 0xFFu);
                    }
                    for (int l = 0; l < 8; ++l) {
                        if (rb[l] != 0u || st[l] != 0u) { ok5.store(false, std::memory_order_relaxed); return; }
                    }
                }
                q_dec = qb;
            } else {
                ok5.store(false, std::memory_order_relaxed); return;
            }

            uint16_t* const h_dst = (dst_v_bf16_or_null && h >= half_h)
                ? (dst_v_bf16_or_null + static_cast<uint64_t>(h - half_h) * T * D)
                : (dst_k_bf16 + static_cast<uint64_t>(h) * T * D);
            uint16_t* const dt_buf = g_tls_scratch.dt_buf.ensure(static_cast<size_t>(pd) * T);
            if (!dt_buf) { ok5.store(false, std::memory_order_relaxed); return; }

            uint64_t qi = 0ull;
            uint32_t ei = 0u, si = 0u, r_pos = 0u;
            uint64_t acc = 0ull;
            uint32_t nbits = 0u;
            const uint32_t max_code = K_big * 256u;
            for (uint32_t dj = 0u; dj < pd; ++dj) {
                uint16_t code = static_cast<uint16_t>(anc_p[dj * 2u] | (uint16_t(anc_p[dj * 2u + 1u]) << 8));
                uint16_t* const drow = dt_buf + static_cast<size_t>(dj) * T;
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t > 0u) {
                        uint32_t q = q_dec[qi++];
                        if (q == 255u) {
                            if (ei >= esc_cnt) { ok5.store(false, std::memory_order_relaxed); return; }
                            q = uint32_t(esc_p[ei * 2u]) | (uint32_t(esc_p[ei * 2u + 1u]) << 8);
                            ++ei;
                        }
                        const uint32_t k = (code <= max_code5_dec) ? k_lut_dec[code] : 0u;
                        uint32_t rem = 0u;
                        if (k > 0u) {
                            if (nbits < k) {
                                if (rem_len - r_pos >= 8u && nbits == 0u) {
                                    acc = read_u64_le(rem_p + r_pos); r_pos += 8u; nbits = 64u;
                                } else if (rem_len - r_pos >= 4u && nbits <= 32u) {
                                    acc |= static_cast<uint64_t>(read_u32_le(rem_p + r_pos)) << nbits;
                                    r_pos += 4u; nbits += 32u;
                                } else {
                                    while (nbits < 56u && r_pos < rem_len) {
                                        acc |= static_cast<uint64_t>(rem_p[r_pos++]) << nbits; nbits += 8u;
                                    }
                                }
                                if (nbits < k) { ok5.store(false, std::memory_order_relaxed); return; }
                            }
                            rem = static_cast<uint32_t>(acc) & ((1u << k) - 1u);
                            acc >>= k;
                            nbits -= k;
                        }
                        const uint32_t zz = (q << k) | rem;
                        if (zz > 0xFFFFu) { ok5.store(false, std::memory_order_relaxed); return; }
                        const uint16_t diff = static_cast<uint16_t>((zz >> 1) ^ static_cast<uint32_t>(0u - (zz & 1u)));
                        code = static_cast<uint16_t>(code + diff);
                    }
                    if (code > max_code) { ok5.store(false, std::memory_order_relaxed); return; }
                    if (code == base5) {
                        if (si >= small_cnt) { ok5.store(false, std::memory_order_relaxed); return; }
                        drow[t] = static_cast<uint16_t>(small_p[si * 2u] | (uint16_t(small_p[si * 2u + 1u]) << 8));
                        ++si;
                    } else {
                        drow[t] = inv_ptr[code];
                    }
                }
            }
            if (ei != esc_cnt || si != small_cnt || r_pos != rem_len || nbits >= 8u) {
                ok5.store(false, std::memory_order_relaxed); return;
            }
            uint32_t dj = 0u;
            for (; dj + 8u <= pd; dj += 8u) {
                uint32_t t0 = 0u;
                for (; t0 + 8u <= T; t0 += 8u) {
                    transpose_u16_8x8_from_dt(
                        dt_buf + static_cast<size_t>(dj) * T + t0,
                        T,
                        h_dst + static_cast<uint64_t>(t0) * D + d0 + dj,
                        D);
                }
                for (; t0 < T; ++t0) {
                    uint16_t* const dr = h_dst + static_cast<uint64_t>(t0) * D + d0 + dj;
                    for (uint32_t dd = 0u; dd < 8u; ++dd) dr[dd] = dt_buf[static_cast<size_t>(dj + dd) * T + t0];
                }
            }
            for (; dj < pd; ++dj) {
                const uint16_t* const drow = dt_buf + static_cast<size_t>(dj) * T;
                for (uint32_t t = 0u; t < T; ++t) h_dst[static_cast<uint64_t>(t) * D + d0 + dj] = drow[t];
            }
        };
        auto& pool5 = nexus::io::nexus_global_spin_pool();
        if (n_parts == 1u || pool5.num_threads() <= 1) {
            for (uint32_t pi = 0u; pi < n_parts; ++pi) dec_part5(pi);
        } else {
            pool5.parallel_for_min(n_parts, 1u, [&](uint32_t pb, uint32_t pe) {
                for (uint32_t pi = pb; pi < pe; ++pi) dec_part5(pi);
            });
        }
        if (!ok5.load(std::memory_order_relaxed)) return -2;
        if (out_n_heads) *out_n_heads = H;
        if (out_seq_len) *out_seq_len = T;
        if (out_head_dim) *out_head_dim = D;
        return 0;
    }

    // Native pred_id=4: zero-collapse bijection + adaptive Rice + 4-lane rANS16
    if (pred_id == kDbPredZeroCollapseRice) {
        if (elem_bytes != 2u || num_planes != 4u || (flags & 1u) == 0u) return -4;
        const uint8_t pc[4] = {src[12], src[13], src[14], src[15]};
        for (int pi = 0; pi < 4; ++pi) {
            if (pc[pi] != kDbPlaneRaw && pc[pi] != kDbPlaneRans16_4L) return -4;
        }
        const uint32_t k_off = (flags >> 1) & 3u;
        const uint32_t H = read_u32_le(src + 16u);
        const uint32_t T = read_u32_le(src + 20u);
        const uint32_t D = read_u32_le(src + 24u);
        const uint32_t body_crc_exp = read_u32_le(src + 28u);
        if (H == 0u || T == 0u || D == 0u || src_bytes < 48u) return -2;
        if (dst_v_bf16_or_null && (H & 1u) != 0u) return -2;
        const uint64_t hd_elems = static_cast<uint64_t>(H) * static_cast<uint64_t>(D);
        const uint64_t total = hd_elems * static_cast<uint64_t>(T);
        if (total > static_cast<uint64_t>(dst_elems_total)) return -1;
        const uint64_t n_deltas = hd_elems * static_cast<uint64_t>(T - 1u);
        const uint32_t half_h = dst_v_bf16_or_null ? (H >> 1) : H;

        uint32_t pl[4];
        uint64_t body_len = 0u;
        for (int pi = 0; pi < 4; ++pi) { pl[pi] = read_u32_le(src + 32u + pi * 4u); body_len += pl[pi]; }
        if (48ull + body_len != static_cast<uint64_t>(src_bytes)) return -2;
        const uint8_t* psrc[4];
        psrc[0] = src + 48u;
        psrc[1] = psrc[0] + pl[0];
        psrc[2] = psrc[1] + pl[1];
        psrc[3] = psrc[2] + pl[2];
        if (do_crc && (body_len > 0u ? crc32_ieee_fast(psrc[0], body_len) : 0u) != body_crc_exp) return -2;

        const uint8_t* pdec[4] = {};
        uint8_t* dec_bufs[4] = {};
        uint32_t dlen[4] = {};
        AlignedScratch<uint8_t>* dscr[4] = {&g_tls_scratch.dp0, &g_tls_scratch.dhi, &g_tls_scratch.dlo, &g_tls_scratch.d3};
        const uint64_t ul_min[4] = {3ull + hd_elems * 2ull, n_deltas, 8ull, 4ull};
        const uint64_t ul_max[4] = {257ull + hd_elems * 2ull, n_deltas, 8ull + n_deltas * 3ull, 4ull + total * 2ull};
        for (int pi = 0; pi < 4; ++pi) {
            if (pc[pi] == kDbPlaneRaw) {
                pdec[pi] = psrc[pi];
                dlen[pi] = pl[pi];
            } else {
                if (pl[pi] < 26u) return -2;
                const uint32_t ul = read_u32_le(psrc[pi]);
                if (ul < ul_min[pi] || ul > ul_max[pi]) return -2;
                uint8_t* const buf = dscr[pi]->ensure(static_cast<size_t>(ul));
                if (!buf) return -2;
                dec_bufs[pi] = buf;
                pdec[pi] = buf;
                dlen[pi] = ul;
            }
        }
        auto& pool = nexus::io::nexus_global_spin_pool();
        std::atomic<bool> dec_ok{true};
        auto dec_plane = [&](int pi) noexcept {
            if (pc[pi] == kDbPlaneRans16_4L) {
                if (!compact_rans16_4l_decode_stream(psrc[pi], pl[pi], dec_bufs[pi], dlen[pi])) {
                    dec_ok.store(false, std::memory_order_relaxed);
                }
            }
        };
        dec_plane(0);
        if (n_deltas >= 65536ull && pool.num_threads() > 1) {
            pool.parallel_for_min(3u, 2u, [&](uint32_t pb, uint32_t pe) {
                for (uint32_t p = pb; p < pe; ++p) dec_plane(static_cast<int>(p + 1u));
            });
        } else {
            for (int pi = 1; pi < 4; ++pi) dec_plane(pi);
        }
        if (!dec_ok.load(std::memory_order_relaxed)) return -2;

        if (dlen[0] < 3u) return -2;
        const uint32_t e_floor = pdec[0][0];
        const uint32_t K_big = pdec[0][1];
        if (K_big == 0u || K_big > 255u || dlen[0] != 2ull + K_big + hd_elems * 2ull) return -2;
        const uint8_t* const big_exps = pdec[0] + 2u;
        for (uint32_t i = 0u; i < K_big; ++i) {
            if (big_exps[i] < e_floor || (i > 0u && big_exps[i] <= big_exps[i - 1u])) return -2;
        }
        const uint8_t* anchor_ptr = pdec[0] + 2u + K_big;
        if (dlen[1] != n_deltas || dlen[2] < 8u || dlen[3] < 4u) return -2;
        const uint32_t rem_byte_len = read_u32_le(pdec[2] + 0u);
        const uint32_t esc_count = read_u32_le(pdec[2] + 4u);
        if (8ull + rem_byte_len + static_cast<uint64_t>(esc_count) * 2ull != dlen[2]) return -2;
        const uint8_t* const rem_bytes = pdec[2] + 8u;
        const uint8_t* const esc_bytes = rem_bytes + rem_byte_len;
        const uint32_t small_count = read_u32_le(pdec[3]);
        if (4ull + static_cast<uint64_t>(small_count) * 2ull != dlen[3]) return -2;
        const uint8_t* const small_bytes = pdec[3] + 4u;

        // 16x16 L1D-blocked [H,D,T] -> [H,T,D] decode writeout using TLS dt_buf (zero heap_dt churn!)
        uint16_t* const dt_buf = g_tls_scratch.dt_buf.ensure(static_cast<size_t>(16u) * T);
        if (!dt_buf) return -1;

        const uint32_t base4 = K_big * 128u;
        uint64_t d_idx = 0u;
        uint32_t e_idx = 0u, s_idx = 0u, r_pos = 0u;
        uint64_t acc = 0ull;
        uint32_t nbits = 0u;
        for (uint32_t h = 0u; h < H; ++h) {
            uint16_t* const h_dst = (dst_v_bf16_or_null && h >= half_h)
                ? (dst_v_bf16_or_null + static_cast<uint64_t>(h - half_h) * T * D)
                : (dst_k_bf16 + static_cast<uint64_t>(h) * T * D);
            for (uint32_t d0 = 0u; d0 < D; d0 += 16u) {
                const uint32_t nd = std::min<uint32_t>(16u, D - d0);
                for (uint32_t di = 0u; di < nd; ++di) {
                    uint16_t code = static_cast<uint16_t>(anchor_ptr[0] | (uint16_t(anchor_ptr[1]) << 8));
                    anchor_ptr += 2u;
                    uint16_t* const drow = dt_buf + static_cast<size_t>(di) * T;
                    for (uint32_t t = 0u; t < T; ++t) {
                        if (t > 0u) {
                            uint32_t q = pdec[1][d_idx++];
                            if (q == 255u) {
                                if (e_idx >= esc_count) return -2;
                                q = uint32_t(esc_bytes[e_idx * 2u]) | (uint32_t(esc_bytes[e_idx * 2u + 1u]) << 8);
                                ++e_idx;
                            }
                            int32_t k = 0;
                            if (code != base4) {
                                const uint32_t pmag = (code > base4) ? (code - base4 - 1u) : (base4 - 1u - code);
                                const int32_t pr = static_cast<int32_t>(pmag >> 7);
                                k = static_cast<int32_t>(K_big) - 1 - pr + static_cast<int32_t>(k_off);
                                if (k < 0) k = 0;
                                else if (k > 8) k = 8;
                            }
                            uint32_t rem = 0u;
                            if (k > 0) {
                                if (nbits < static_cast<uint32_t>(k)) {
                                    if (rem_byte_len - r_pos >= 8u && nbits == 0u) {
                                        acc = read_u64_le(rem_bytes + r_pos);
                                        r_pos += 8u;
                                        nbits = 64u;
                                    } else if (rem_byte_len - r_pos >= 4u && nbits <= 32u) {
                                        acc |= static_cast<uint64_t>(read_u32_le(rem_bytes + r_pos)) << nbits;
                                        r_pos += 4u;
                                        nbits += 32u;
                                    } else {
                                        while (nbits < 56u && r_pos < rem_byte_len) {
                                            acc |= static_cast<uint64_t>(rem_bytes[r_pos++]) << nbits;
                                            nbits += 8u;
                                        }
                                    }
                                    if (nbits < static_cast<uint32_t>(k)) return -2;
                                }
                                rem = static_cast<uint32_t>(acc) & ((1u << k) - 1u);
                                acc >>= k;
                                nbits -= static_cast<uint32_t>(k);
                            }
                            const uint32_t zz = (q << k) | rem;
                            if (zz > 0xFFFFu) return -2;
                            const uint16_t diff = static_cast<uint16_t>((zz >> 1) ^ static_cast<uint32_t>(0u - (zz & 1u)));
                            code = static_cast<uint16_t>(code + diff);
                        }
                        uint16_t out_u = 0u;
                        if (code == base4) {
                            if (s_idx >= small_count) return -2;
                            out_u = static_cast<uint16_t>(small_bytes[s_idx * 2u] | (uint16_t(small_bytes[s_idx * 2u + 1u]) << 8));
                            ++s_idx;
                        } else if (code > base4) {
                            const uint32_t mag = code - base4 - 1u;
                            const uint32_t r = mag >> 7;
                            if (r >= K_big) return -2;
                            out_u = static_cast<uint16_t>((static_cast<uint16_t>(big_exps[r]) << 7) | (mag & 0x7Fu));
                        } else {
                            const uint32_t mag = base4 - 1u - code;
                            const uint32_t r = mag >> 7;
                            if (r >= K_big) return -2;
                            out_u = static_cast<uint16_t>(0x8000u | (static_cast<uint16_t>(big_exps[r]) << 7) | (mag & 0x7Fu));
                        }
                        drow[t] = out_u;
                    }
                }
                for (uint32_t t0 = 0u; t0 < T; t0 += 16u) {
                    const uint32_t nt = std::min<uint32_t>(16u, T - t0);
                    for (uint32_t ti = 0u; ti < nt; ++ti) {
                        uint16_t* const dst_row = h_dst + static_cast<uint64_t>(t0 + ti) * D + d0;
                        for (uint32_t di = 0u; di < nd; ++di) {
                            dst_row[di] = dt_buf[static_cast<size_t>(di) * T + t0 + ti];
                        }
                    }
                }
            }
        }
        if (e_idx != esc_count || s_idx != small_count || r_pos != rem_byte_len || nbits >= 8u) return -2;
        if (out_n_heads) *out_n_heads = H;
        if (out_seq_len) *out_seq_len = T;
        if (out_head_dim) *out_head_dim = D;
        return 0;
    }

    // Cleanly return -4 for legacy pred_id=0/1/2 or non-BF16 so Python handles them
    if (pred_id != kDbPredCompactMonoDelta || elem_bytes != 2u || num_planes != 3u || (flags & 1u) == 0u) {
        return -4;
    }
    const uint8_t pc0 = src[12];
    const uint8_t pc1 = src[13];
    const uint8_t pc2 = src[14];
    const uint32_t hdr_K = static_cast<uint32_t>(src[15]) + 1u;
    if (pc0 == kDbPlaneZlib || pc0 == kDbPlaneLzma ||
        pc1 == kDbPlaneZlib || pc1 == kDbPlaneLzma ||
        pc2 == kDbPlaneZlib || pc2 == kDbPlaneLzma) {
        return -4;
    }
    if ((pc0 != kDbPlaneRaw && pc0 != kDbPlaneRans16) ||
        (pc1 != kDbPlaneRaw && pc1 != kDbPlaneRans16) ||
        (pc2 != kDbPlaneRaw && pc2 != kDbPlaneRans16)) {
        return -4;
    }

    const uint32_t H = read_u32_le(src + 16u);
    const uint32_t T = read_u32_le(src + 20u);
    const uint32_t D = read_u32_le(src + 24u);
    const uint32_t body_crc_exp = read_u32_le(src + 28u);
    if (H == 0u || T == 0u || D == 0u) return -2;
    if (dst_v_bf16_or_null && (H & 1u) != 0u) return -2;

    const uint64_t hd_elems = static_cast<uint64_t>(H) * static_cast<uint64_t>(D);
    const uint64_t total = hd_elems * static_cast<uint64_t>(T);
    if (total > static_cast<uint64_t>(dst_elems_total)) return -1;
    const uint64_t n_deltas = hd_elems * static_cast<uint64_t>(T - 1u);
    const uint32_t half_h = dst_v_bf16_or_null ? (H >> 1) : H;

    if (src_bytes < 44u) return -2;
    const uint32_t l0 = read_u32_le(src + 32u);
    const uint32_t l1 = read_u32_le(src + 36u);
    const uint32_t l2 = read_u32_le(src + 40u);
    const uint64_t body_len = static_cast<uint64_t>(l0) + static_cast<uint64_t>(l1) + static_cast<uint64_t>(l2);
    if (44ull + body_len != static_cast<uint64_t>(src_bytes)) return -2;

    const uint8_t* p0_src = src + 44u;
    const uint8_t* p1_src = p0_src + l0;
    const uint8_t* p2_src = p1_src + l1;
    if (do_crc) {
        const uint32_t got_crc = (body_len > 0u) ? crc32_ieee_fast(p0_src, body_len) : 0u;
        if (got_crc != body_crc_exp) return -2;
    }

    const uint64_t p0_uncomp = 1ull + static_cast<uint64_t>(hdr_K) + hd_elems * 2ull;
    const uint8_t* p0_dec = nullptr;
    if (pc0 == kDbPlaneRaw) {
        if (l0 < 2u + hd_elems * 2ull) return -2;
        const uint32_t raw_K = static_cast<uint32_t>(p0_src[0]) + 1u;
        if (l0 != 1ull + raw_K + hd_elems * 2ull) return -2;
        p0_dec = p0_src;
    } else {
        uint8_t* buf = g_tls_scratch.dp0.ensure(static_cast<size_t>(p0_uncomp));
        if (!buf || !compact_rans16_decode_stream(p0_src, l0, buf, p0_uncomp)) return -2;
        if (static_cast<uint32_t>(buf[0]) + 1u != hdr_K) return -2;
        p0_dec = buf;
    }

    const uint32_t K = static_cast<uint32_t>(p0_dec[0]) + 1u;
    const uint8_t* used_exps = p0_dec + 1u;
    const uint8_t* anchor_ptr = p0_dec + 1u + K;
    const uint32_t base = K * 128u;

    const uint8_t* hi_dec = nullptr;
    const uint8_t* lo_dec = nullptr;
    if (n_deltas > 0u) {
        if (pc1 == kDbPlaneRaw) {
            if (l1 != n_deltas) return -2;
            hi_dec = p1_src;
        } else {
            uint8_t* buf = g_tls_scratch.dhi.ensure(static_cast<size_t>(n_deltas));
            if (!buf || !compact_rans16_decode_stream(p1_src, l1, buf, n_deltas)) return -2;
            hi_dec = buf;
        }
        if (pc2 == kDbPlaneRaw) {
            if (l2 != n_deltas) return -2;
            lo_dec = p2_src;
        } else {
            uint8_t* buf = g_tls_scratch.dlo.ensure(static_cast<size_t>(n_deltas));
            if (!buf || !compact_rans16_decode_stream(p2_src, l2, buf, n_deltas)) return -2;
            lo_dec = buf;
        }
    } else if (l1 != 0u || l2 != 0u) {
        return -2;
    }

    uint16_t stack_dt3[16 * 64];
    std::vector<uint16_t> heap_dt3;
    uint16_t* const dt_buf3 = (T <= 64u) ? stack_dt3 : (heap_dt3.resize(static_cast<size_t>(16u) * T), heap_dt3.data());

    uint64_t d_idx = 0u;
    for (uint32_t h = 0u; h < H; ++h) {
        uint16_t* const h_dst = (dst_v_bf16_or_null && h >= half_h)
            ? (dst_v_bf16_or_null + static_cast<uint64_t>(h - half_h) * T * D)
            : (dst_k_bf16 + static_cast<uint64_t>(h) * T * D);
        for (uint32_t d0 = 0u; d0 < D; d0 += 16u) {
            const uint32_t nd = std::min<uint32_t>(16u, D - d0);
            for (uint32_t di = 0u; di < nd; ++di) {
                uint16_t code = static_cast<uint16_t>(anchor_ptr[0] | (uint16_t(anchor_ptr[1]) << 8));
                anchor_ptr += 2u;
                uint16_t* const drow = dt_buf3 + static_cast<size_t>(di) * T;
                for (uint32_t t = 0u; t < T; ++t) {
                    if (t > 0u) {
                        const uint16_t zz = static_cast<uint16_t>((uint16_t(hi_dec[d_idx]) << 8) | uint16_t(lo_dec[d_idx]));
                        ++d_idx;
                        const uint16_t diff = static_cast<uint16_t>((zz >> 1) ^ static_cast<uint16_t>(0u - (zz & 1u)));
                        code = static_cast<uint16_t>(code + diff);
                    }
                    uint16_t sign, mag;
                    if (code < base) {
                        sign = 0x8000u;
                        mag = static_cast<uint16_t>(base - 1u - code);
                    } else {
                        sign = 0x0000u;
                        mag = static_cast<uint16_t>(code - base);
                    }
                    const uint32_t r = mag >> 7;
                    if (r >= K) return -2;
                    drow[t] = static_cast<uint16_t>(sign | (static_cast<uint16_t>(used_exps[r]) << 7) | (mag & 0x7Fu));
                }
            }
            for (uint32_t t0 = 0u; t0 < T; t0 += 16u) {
                const uint32_t nt = std::min<uint32_t>(16u, T - t0);
                for (uint32_t ti = 0u; ti < nt; ++ti) {
                    uint16_t* const dst_row = h_dst + static_cast<uint64_t>(t0 + ti) * D + d0;
                    for (uint32_t di = 0u; di < nd; ++di) {
                        dst_row[di] = dt_buf3[static_cast<size_t>(di) * T + t0 + ti];
                    }
                }
            }
        }
    }

    if (out_n_heads) *out_n_heads = H;
    if (out_seq_len) *out_seq_len = T;
    if (out_head_dim) *out_head_dim = D;
    return 0;
}

NEXUS_API int32_t nexus_delta_bp_decode_bf16(
    const uint8_t* src,
    size_t src_bytes,
    uint16_t* dst_bf16,
    size_t dst_elems,
    uint32_t* out_n_heads,
    uint32_t* out_seq_len,
    uint32_t* out_head_dim
) {
    return nexus_delta_bp_decode_bf16_ex(
        src, src_bytes, dst_bf16, nullptr, dst_elems, 1,
        out_n_heads, out_seq_len, out_head_dim);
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
    constexpr uint32_t kQStrides[3] = {10u, 18u, 34u};
    constexpr uint64_t kMaxSamples = 32768u;
    uint32_t hist_raw[256] = {};
    uint32_t hist_d[5][256] = {};
    uint64_t cnt_raw = 0u;
    uint64_t cnt_d[5] = {};

    const uint64_t step = (len > kMaxSamples) ? (len / kMaxSamples) : 1u;
    uint64_t i = 0u;
    for (; i < 16u && i < len; i += step) {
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
    uint64_t main_cnt = 0u;
    for (; i < len; i += step) {
        const uint8_t b = src[i];
        hist_raw[b] += 1u;
        hist_d[0][static_cast<uint8_t>(b - src[i - 1u])] += 1u;
        hist_d[1][static_cast<uint8_t>(b - src[i - 2u])] += 1u;
        hist_d[2][static_cast<uint8_t>(b - src[i - 4u])] += 1u;
        hist_d[3][static_cast<uint8_t>(b - src[i - 8u])] += 1u;
        hist_d[4][static_cast<uint8_t>(b - src[i - 16u])] += 1u;
        ++main_cnt;
    }
    cnt_raw += main_cnt;
    for (int s = 0; s < 5; ++s) cnt_d[s] += main_cnt;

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
    // Also probe quantized block strides {10, 18, 34} when buffer length is divisible (or >= 320 B)
    for (int qs = 0; qs < 3; ++qs) {
        const uint32_t st = kQStrides[qs];
        if (len < static_cast<uint64_t>(st) * 2ull) continue;
        if ((len % st) != 0u && len < 10ull * 32ull) continue;
        uint32_t hq[256] = {};
        uint64_t cq = 0u;
        const uint64_t qstep = (len > kMaxSamples) ? (len / kMaxSamples) : 1u;
        for (uint64_t qi = st; qi < len; qi += qstep) {
            hq[static_cast<uint8_t>(src[qi] - src[qi - st])] += 1u;
            ++cq;
        }
        if (cq > 0u) {
            const float hd = shannon(hq, cq);
            if (!found_delta || hd < best_hd) {
                best_hd = hd;
                best_stride = static_cast<int32_t>(st);
                found_delta = true;
            }
        }
    }
    *out_h_raw = h_raw;
    *out_h_best_delta = found_delta ? best_hd : h_raw;
    *out_best_stride = best_stride;
    return 0;
}

// ============================================================================
// Parallel Top-Level Radix + WC Scatter + Dynamic Work-Stealing MSD Sort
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
        sort_small_u64(dst, n);
        return 0;
    }

    uint64_t* const tmp_ptr = g_tls_scratch.rad_tmp.ensure(static_cast<size_t>(n));
    if (!tmp_ptr) return -2;
    parallel_radix_sort_range(src, dst, n, tmp_ptr, 7);
    return 0;
}

// ============================================================================
// Bitmap Popcount, Rank9 Builder, Fused Contains+Rank & BMI2/SWAR Rank/Select
// ============================================================================
NEXUS_API uint64_t nexus_bitmap_popcount(const uint64_t* words, uint64_t num_words) {
    if (!words || num_words == 0u) return 0u;
    uint64_t total = 0u;
    for (uint64_t i = 0u; i < num_words; ++i) {
        total += static_cast<uint64_t>(std::popcount(words[i]));
    }
    return total;
}

NEXUS_API int32_t nexus_bitmap_build_rank9_dir(
    const uint64_t* words,
    uint64_t num_words,
    uint64_t* out_dir_u64,
    uint64_t dir_cap_u64,
    uint64_t* out_u64_written
) {
    if ((!words && num_words > 0u) || !out_dir_u64) return -1;
    const uint64_t n_blocks = (num_words + 7u) / 8u;
    const uint64_t needed = n_blocks * 2u;
    if (dir_cap_u64 < needed) return -2;

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (n_blocks >= 4096ull && pool.num_threads() > 1 &&
        n_blocks <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t nt_cap = static_cast<uint32_t>(std::min<int32_t>(pool.num_threads(), nexus::io::NexusSpinPool::kMaxThreads));
        thread_local AlignedScratch<uint64_t> tl_sums;
        uint64_t* const sums = tl_sums.ensure(static_cast<size_t>(nt_cap) * 2u);
        if (sums) {
            int32_t used_nt = 1;
            const uint32_t nb32 = static_cast<uint32_t>(n_blocks);
            pool.parallel_for_tid_min(nb32, 4096u, [&](int32_t tid, int32_t nt, uint32_t sb_beg, uint32_t sb_end) {
                if (tid == 0) used_nt = std::min<int32_t>(nt, static_cast<int32_t>(nt_cap));
                if (static_cast<uint32_t>(tid) >= nt_cap) return;
                uint64_t base = 0u;
                for (uint64_t sb = sb_beg; sb < sb_end; ++sb) {
                    const uint64_t w_beg = sb * 8u;
                    const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
                    uint64_t rel = 0u;
                    uint64_t packed = 0u;
                    for (uint64_t wi = w_beg; wi < w_end; ++wi) {
                        const uint64_t sub = wi - w_beg;
                        if (sub > 0u) packed |= (rel << ((sub - 1u) * 9u));
                        rel += static_cast<uint64_t>(std::popcount(words[wi]));
                    }
                    for (uint64_t sub = (w_end - w_beg); sub < 8u; ++sub) {
                        if (sub > 0u) packed |= (rel << ((sub - 1u) * 9u));
                    }
                    out_dir_u64[sb * 2u + 0u] = base;
                    out_dir_u64[sb * 2u + 1u] = packed;
                    base += rel;
                }
                sums[tid] = base;
            });
            uint64_t prefix = 0u;
            for (int32_t t = 0; t < used_nt; ++t) {
                sums[nt_cap + static_cast<uint32_t>(t)] = prefix;
                prefix += sums[t];
            }
            pool.parallel_for_tid_min(nb32, 4096u, [&](int32_t tid, int32_t, uint32_t sb_beg, uint32_t sb_end) {
                if (static_cast<uint32_t>(tid) >= nt_cap) return;
                const uint64_t add = sums[nt_cap + static_cast<uint32_t>(tid)];
                if (add == 0u) return;
                for (uint64_t sb = sb_beg; sb < sb_end; ++sb) {
                    out_dir_u64[sb * 2u + 0u] += add;
                }
            });
            if (out_u64_written) *out_u64_written = needed;
            return 0;
        }
    }

    uint64_t base = 0u;
    for (uint64_t sb = 0u; sb < n_blocks; ++sb) {
        const uint64_t w_beg = sb * 8u;
        const uint64_t w_end = std::min<uint64_t>(num_words, w_beg + 8u);
        uint64_t rel = 0u;
        uint64_t packed = 0u;
        for (uint64_t wi = w_beg; wi < w_end; ++wi) {
            const uint64_t sub = wi - w_beg;
            if (sub > 0u) {
                packed |= (rel << ((sub - 1u) * 9u));
            }
            rel += static_cast<uint64_t>(std::popcount(words[wi]));
        }
        for (uint64_t sub = (w_end - w_beg); sub < 8u; ++sub) {
            if (sub > 0u) packed |= (rel << ((sub - 1u) * 9u));
        }
        out_dir_u64[sb * 2u + 0u] = base;
        out_dir_u64[sb * 2u + 1u] = packed;
        base += rel;
    }
    if (out_u64_written) *out_u64_written = needed;
    return 0;
}

NEXUS_API int32_t nexus_bitmap_contains_and_rank_batch_u64(
    const uint64_t* words,
    size_t n_words,
    const uint64_t* rank9_dir_or_null,
    const uint64_t* queries,
    size_t num_queries,
    uint8_t* out_hits,
    uint64_t* out_inc_ranks
) {
    if ((!words && n_words > 0u) || (num_queries > 0u && (!queries || !out_hits || !out_inc_ranks))) return -1;
    if (num_queries == 0u) return 0;

    const uint64_t num_words = static_cast<uint64_t>(n_words);
    const uint64_t n_blocks = (num_words + 7u) / 8u;
    const uint64_t need_r9 = n_blocks * 2u;
    const uint64_t max_bits = num_words * 64ull;

    const uint64_t* r9 = rank9_dir_or_null;
    if (!r9) {
        uint64_t* const r9_buf = g_tls_scratch.r9.ensure(static_cast<size_t>(need_r9));
        if (!r9_buf) return -1;
        uint64_t written = 0u;
        nexus_bitmap_build_rank9_dir(words, num_words, r9_buf, need_r9, &written);
        r9 = r9_buf;
    }

    std::atomic<int32_t> oob_flag{0};
    auto run_range_portable = [&](uint64_t q_beg, uint64_t q_end) noexcept {
        bool local_oob = false;
        for (uint64_t qi = q_beg; qi < q_end; ++qi) {
            const uint64_t q = queries[qi];
            if (q >= max_bits) {
                out_hits[qi] = 0u;
                out_inc_ranks[qi] = 0u;
                local_oob = true;
                continue;
            }
            const uint64_t wi = q >> 6;
            const uint32_t bo = static_cast<uint32_t>(q & 63u);
            const uint64_t sb = wi >> 3;
            const uint32_t sub = static_cast<uint32_t>(wi & 7u);
            const uint64_t base = r9[(sb << 1) + 0u];
            const uint64_t packed = r9[(sb << 1) + 1u];
            const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
            const uint64_t w = words[wi];
            const uint64_t inc_mask = ~0ull >> (63u - bo);
            out_hits[qi] = static_cast<uint8_t>((w >> bo) & 1ull);
            out_inc_ranks[qi] = base + rel + static_cast<uint64_t>(std::popcount(w & inc_mask));
        }
        if (local_oob) oob_flag.store(1, std::memory_order_relaxed);
    };

#if defined(NEXUS_NX_X64)
    const bool use_bmi2 = get_cpu_features().has_bmi2;
    const bool use_nt_stores = (num_queries >= 65536ull);
#endif
    auto run_range = [&](uint64_t q_beg, uint64_t q_end) noexcept {
#if defined(NEXUS_NX_X64)
        if (use_bmi2) {
            rank9_contains_and_rank_range_u64_bmi2(
                words, r9, max_bits, queries, q_beg, q_end,
                out_hits, out_inc_ranks, use_nt_stores, oob_flag);
            return;
        }
#endif
        run_range_portable(q_beg, q_end);
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_queries >= 8192ull && pool.num_threads() > 1 &&
        num_queries <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t chunk = 2048u;
        const uint32_t n_chunks = static_cast<uint32_t>((num_queries + chunk - 1u) / chunk);
        pool.parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t qb = static_cast<uint64_t>(cb) * chunk;
            const uint64_t qe = std::min<uint64_t>(num_queries, static_cast<uint64_t>(ce) * chunk);
            if (qb < qe) run_range(qb, qe);
        });
    } else {
        run_range(0u, num_queries);
    }
    return oob_flag.load(std::memory_order_relaxed) ? -2 : 0;
}

NEXUS_API int32_t nexus_bitmap_contains_and_rank_batch(
    const uint64_t* words,
    uint64_t num_words,
    uint64_t universe_bits,
    const uint64_t* rank9_dir_or_null,
    uint64_t num_rank9_u64,
    const uint64_t* queries,
    uint64_t num_queries,
    uint8_t* out_hits,
    uint32_t* out_inc_ranks
) {
    if (!words || (num_queries > 0u && (!queries || !out_hits || !out_inc_ranks))) return -1;
    if (num_queries == 0u) return 0;

    const uint64_t n_blocks = (num_words + 7u) / 8u;
    const uint64_t need_r9 = n_blocks * 2u;
    const bool has_valid_r9 = (rank9_dir_or_null != nullptr) && (num_rank9_u64 >= need_r9);
    const uint64_t max_bits = std::min<uint64_t>(universe_bits, num_words * 64u);

    const uint64_t* r9 = rank9_dir_or_null;
    if (!has_valid_r9) {
        if (rank9_dir_or_null != nullptr && num_rank9_u64 < need_r9) return -1;
        uint64_t* const r9_buf = g_tls_scratch.r9.ensure(static_cast<size_t>(need_r9));
        if (!r9_buf) return -1;
        uint64_t written = 0u;
        nexus_bitmap_build_rank9_dir(words, num_words, r9_buf, need_r9, &written);
        r9 = r9_buf;
    }

    std::atomic<int32_t> oob_flag{0};

    auto prefetch_one = [&](uint64_t pf_idx, uint64_t q_end) noexcept {
#if defined(NEXUS_NX_X64)
        if (pf_idx < q_end) {
            const uint64_t qpf = queries[pf_idx];
            if (qpf < max_bits) {
                const uint64_t wpf = qpf >> 6;
                _mm_prefetch(reinterpret_cast<const char*>(words + wpf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(r9 + ((wpf >> 3) << 1)), _MM_HINT_T0);
            }
        }
#else
        (void)pf_idx; (void)q_end;
#endif
    };

    auto run_range_portable = [&](uint64_t q_beg, uint64_t q_end) noexcept {
        bool local_oob = false;
        uint64_t qi = q_beg;
        for (; qi + 4u <= q_end; qi += 4u) {
            prefetch_one(qi + 16u, q_end);
            prefetch_one(qi + 17u, q_end);
            prefetch_one(qi + 18u, q_end);
            prefetch_one(qi + 19u, q_end);
            for (uint64_t k = 0u; k < 4u; ++k) {
                const uint64_t idx = qi + k;
                const uint64_t q = queries[idx];
                if (q >= universe_bits || q >= max_bits) {
                    out_hits[idx] = 0u;
                    out_inc_ranks[idx] = 0u;
                    local_oob = true;
                    continue;
                }
                const uint64_t wi = q >> 6;
                const uint32_t bo = static_cast<uint32_t>(q & 63u);
                const uint64_t sb = wi >> 3;
                const uint32_t sub = static_cast<uint32_t>(wi & 7u);
                const uint64_t base = r9[(sb << 1) + 0u];
                const uint64_t packed = r9[(sb << 1) + 1u];
                // Vigna bit-63 branchless rel shift/mask (bit 63 is always 0; sub=0 -> shift 63)
                const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
                const uint64_t w = words[wi];
                const uint64_t inc_mask = ~0ull >> (63u - bo);
                out_hits[idx] = static_cast<uint8_t>((w >> bo) & 1ull);
                out_inc_ranks[idx] = static_cast<uint32_t>(base + rel + static_cast<uint64_t>(std::popcount(w & inc_mask)));
            }
        }
        for (; qi < q_end; ++qi) {
            const uint64_t q = queries[qi];
            if (q >= universe_bits || q >= max_bits) {
                out_hits[qi] = 0u;
                out_inc_ranks[qi] = 0u;
                local_oob = true;
                continue;
            }
            const uint64_t wi = q >> 6;
            const uint32_t bo = static_cast<uint32_t>(q & 63u);
            const uint64_t sb = wi >> 3;
            const uint32_t sub = static_cast<uint32_t>(wi & 7u);
            const uint64_t base = r9[(sb << 1) + 0u];
            const uint64_t packed = r9[(sb << 1) + 1u];
            const uint64_t rel = (packed >> (((sub - 1u) & 7u) * 9u)) & 0x1FFull;
            const uint64_t w = words[wi];
            const uint64_t inc_mask = ~0ull >> (63u - bo);
            out_hits[qi] = static_cast<uint8_t>((w >> bo) & 1ull);
            out_inc_ranks[qi] = static_cast<uint32_t>(base + rel + static_cast<uint64_t>(std::popcount(w & inc_mask)));
        }
        if (local_oob) oob_flag.store(1, std::memory_order_relaxed);
    };

#if defined(NEXUS_NX_X64)
    const bool use_bmi2 = get_cpu_features().has_bmi2;
    const bool use_nt_stores = (num_queries >= 65536ull);
#endif

    auto run_range = [&](uint64_t q_beg, uint64_t q_end) noexcept {
#if defined(NEXUS_NX_X64)
        if (use_bmi2) {
            rank9_contains_and_rank_range_bmi2(
                words, r9, max_bits, queries, q_beg, q_end,
                out_hits, out_inc_ranks, use_nt_stores, oob_flag);
            return;
        }
#endif
        run_range_portable(q_beg, q_end);
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_queries >= 8192ull && pool.num_threads() > 1 && num_queries <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        const uint32_t chunk = 2048u;
        const uint32_t n_chunks = static_cast<uint32_t>((num_queries + chunk - 1u) / chunk);
        pool.parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
            const uint64_t qb = static_cast<uint64_t>(cb) * chunk;
            const uint64_t qe = std::min<uint64_t>(num_queries, static_cast<uint64_t>(ce) * chunk);
            if (qb < qe) run_range(qb, qe);
        });
    } else {
        run_range(0u, num_queries);
    }
    return oob_flag.load(std::memory_order_relaxed) ? -2 : 0;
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

    const bool use_bmi2 = get_cpu_features().has_bmi2;
    auto& pool = nexus::io::nexus_global_spin_pool();

    if (is_select == 0) {
        auto run_rank = [&](uint64_t qb, uint64_t qe) noexcept {
            for (uint64_t qi = qb; qi < qe; ++qi) {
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
        };
        if (num_q >= 8192ull && pool.num_threads() > 1 && num_q <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            const uint32_t chunk = 2048u;
            const uint32_t n_chunks = static_cast<uint32_t>((num_q + chunk - 1u) / chunk);
            pool.parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
                const uint64_t qb = static_cast<uint64_t>(cb) * chunk;
                const uint64_t qe = std::min<uint64_t>(num_q, static_cast<uint64_t>(ce) * chunk);
                if (qb < qe) run_rank(qb, qe);
            });
        } else {
            run_rank(0u, num_q);
        }
    } else {
        auto run_sel = [&](uint64_t qb, uint64_t qe) noexcept {
            for (uint64_t qi = qb; qi < qe; ++qi) {
                out_res[qi] = select1_dir(words, num_words, dir, dir_len, total_ones, queries[qi], use_bmi2);
            }
        };
        if (num_q >= 8192ull && pool.num_threads() > 1 && num_q <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            const uint32_t chunk = 2048u;
            const uint32_t n_chunks = static_cast<uint32_t>((num_q + chunk - 1u) / chunk);
            pool.parallel_for(n_chunks, [&](uint32_t cb, uint32_t ce) {
                const uint64_t qb = static_cast<uint64_t>(cb) * chunk;
                const uint64_t qe = std::min<uint64_t>(num_q, static_cast<uint64_t>(ce) * chunk);
                if (qb < qe) run_sel(qb, qe);
            });
        } else {
            run_sel(0u, num_q);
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
                const uint64_t zpos = select0_dir(high_bits, hb_words, dir1.data(), dir_len, qh - 1u, get_cpu_features().has_bmi2);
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

// ============================================================================
// Native C++20 Crash-Safe Slab Compactor (KV29 / NXKI2900 / NXCM2900)
// ============================================================================
namespace {

constexpr uint64_t kKv29HdrBytes = 40ull;
constexpr uint64_t kCompactMaxCoalesce = 16ull << 20;   // 16 MiB
constexpr size_t   kCompactWriteBufBytes = 4u << 20;    // 4 MiB
constexpr uint16_t kWalFlagImmutable = 1u;
constexpr uint16_t kWalFlagPinned = 2u;
constexpr uint16_t kWalFlagCompressed = 4u;
constexpr uint8_t  kWalResNvme = 16u;

inline void write_u16_le_ptr(uint8_t* p, uint16_t x) noexcept {
    p[0] = static_cast<uint8_t>(x & 0xFFu);
    p[1] = static_cast<uint8_t>((x >> 8) & 0xFFu);
}

inline uint16_t read_u16_le_ptr(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}

inline uint8_t compact_round_entropy_q8(uint32_t phys_bytes, uint32_t log_bytes) noexcept {
    const double denom = static_cast<double>(log_bytes > 0u ? log_bytes : 1u);
    const double x = (255.0 * static_cast<double>(phys_bytes)) / denom;
    if (x <= 0.0) return 0u;
    if (x >= 255.0) return 255u;
    const double fl = std::floor(x);
    const double frac = x - fl;
    int64_t ri = static_cast<int64_t>(fl);
    if (frac > 0.5 || (frac == 0.5 && (ri & 1) != 0)) ++ri;
    return static_cast<uint8_t>(std::min<int64_t>(255, std::max<int64_t>(0, ri)));
}

inline void compact_pack_wal_record(const NexusVaultLiveEntry& e, uint64_t new_off, uint8_t out[64]) noexcept {
    const uint16_t flags = static_cast<uint16_t>(
        kWalFlagImmutable |
        ((e.pin_count > 0u) ? kWalFlagPinned : 0u) |
        ((e.codec_id != 0u) ? kWalFlagCompressed : 0u));
    const uint8_t entropy_q8 = compact_round_entropy_q8(e.physical_bytes, e.logical_bytes);
    const uint64_t version_epoch =
        static_cast<uint64_t>(e.mode_id & 0xFFu) |
        (static_cast<uint64_t>(e.num_tokens & 0xFFFFu) << 8) |
        (static_cast<uint64_t>(e.num_kv_heads & 0xFFFFu) << 24) |
        (static_cast<uint64_t>(e.head_dim & 0xFFFFu) << 40);
    // 48B BlockDesc (<QIIHBBBBHIQQI) — explicit LE writes for unaligned phys_off@28 & version_epoch@36
    write_u64_le_ptr(out + 0,  e.page_id);
    write_u32_le_ptr(out + 8,  e.logical_bytes);
    write_u32_le_ptr(out + 12, e.physical_bytes);
    write_u16_le_ptr(out + 16, flags);
    out[18] = e.codec_id;
    out[19] = entropy_q8;
    out[20] = kWalResNvme;
    out[21] = (e.pin_count > 0u) ? 1u : 0u;
    write_u16_le_ptr(out + 22, e.pin_count);
    write_u32_le_ptr(out + 24, e.layer_idx);
    write_u64_le_ptr(out + 28, new_off);
    write_u64_le_ptr(out + 36, version_epoch);
    write_u32_le_ptr(out + 44, e.payload_crc32);
    // 16B envelope (<QII): page_id, layer_and_flags, entry_crc32
    write_u64_le_ptr(out + 48, e.page_id);
    write_u32_le_ptr(out + 56, e.layer_idx & 0x00FFFFFFu);
    const uint32_t entry_crc = crc32_ieee_fast(out, 60u);
    write_u32_le_ptr(out + 60, entry_crc);
}

#if defined(_WIN32)
inline std::wstring utf8_to_wide_compact(const std::string& s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}

inline std::wstring compact_join_path_w(const std::wstring& dir, const wchar_t* name) {
    if (dir.empty()) return name;
    const wchar_t last = dir.back();
    if (last == L'\\' || last == L'/') return dir + name;
    return dir + L'\\' + name;
}

inline bool win_read_exact(HANDLE h, uint64_t offset, uint8_t* dst, size_t len) noexcept {
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(offset);
    if (!::SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
    size_t done = 0u;
    while (done < len) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - done, 16u << 20));
        DWORD got = 0u;
        if (!::ReadFile(h, dst + done, chunk, &got, nullptr) || got == 0u) return false;
        done += got;
    }
    return true;
}

inline bool win_write_all(HANDLE h, const uint8_t* src, size_t len) noexcept {
    size_t done = 0u;
    while (done < len) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - done, 16u << 20));
        DWORD wrote = 0u;
        if (!::WriteFile(h, src + done, chunk, &wrote, nullptr) || wrote == 0u) return false;
        done += wrote;
    }
    return true;
}
#else
inline std::string compact_join_path_posix(const std::string& dir, const char* name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + '/' + name;
}

inline bool posix_read_exact(int fd, uint64_t offset, uint8_t* dst, size_t len) noexcept {
    size_t done = 0u;
    while (done < len) {
        const ssize_t got = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (got == 0) return false;
        done += static_cast<size_t>(got);
    }
    return true;
}

inline bool posix_write_all(int fd, const uint8_t* src, size_t len) noexcept {
    size_t done = 0u;
    while (done < len) {
        const ssize_t wrote = ::write(fd, src + done, len - done);
        if (wrote < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (wrote == 0) return false;
        done += static_cast<size_t>(wrote);
    }
    return true;
}

inline bool posix_fsync_fd(int fd) noexcept {
#if defined(__APPLE__) && defined(F_FULLFSYNC)
    if (::fcntl(fd, F_FULLFSYNC) == 0) return true;
#endif
    while (::fsync(fd) != 0) {
        if (errno == EINTR) continue;
        return false;
    }
    return true;
}

inline void posix_fsync_dir(const std::string& dir_path) noexcept {
    const int dfd = ::open(dir_path.c_str(), O_RDONLY);
    if (dfd >= 0) {
        (void)posix_fsync_fd(dfd);
        ::close(dfd);
    }
}
#endif

} // anonymous namespace

extern "C" {

NEXUS_API int32_t nexus_vault_compact_slab(
    const char* vault_dir_utf8,
    const NexusVaultLiveEntry* entries,
    uint32_t num_entries,
    uint32_t flags,
    uint64_t* out_new_offsets,
    NexusVaultCompactStats* out_stats
) {
    NexusVaultCompactStats stats{};
    auto finish = [&](int32_t rc) noexcept -> int32_t {
        if (out_stats) *out_stats = stats;
        return rc;
    };

    if (!vault_dir_utf8 || vault_dir_utf8[0] == '\0') return finish(-1);
    if (num_entries > 0u && !entries) return finish(-1);
    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (entries[i].page_id == 0ull) {
            stats.fail_page_id = 0ull;
            return finish(-1);
        }
    }

    const bool verify_crc  = (flags & NEXUS_COMPACT_FLAG_VERIFY_CRC) != 0u;
    const bool do_fsync    = (flags & NEXUS_COMPACT_FLAG_FSYNC) != 0u;
    const bool do_commit   = (flags & NEXUS_COMPACT_FLAG_COMMIT) != 0u;
    const bool allow_trunc = (flags & NEXUS_COMPACT_FLAG_ALLOW_TRUNCATE) != 0u;

    const std::string dir_utf8(vault_dir_utf8);
#if defined(_WIN32)
    const std::wstring wdir = utf8_to_wide_compact(dir_utf8);
    if (wdir.empty()) return finish(-1);
    const std::wstring slab_path   = compact_join_path_w(wdir, L"context.nxkv");
    const std::wstring wal_path    = compact_join_path_w(wdir, L"index.nxki");
    const std::wstring slab_tmp    = compact_join_path_w(wdir, L"context.nxkv.compact.tmp");
    const std::wstring wal_tmp     = compact_join_path_w(wdir, L"index.nxki.compact.tmp");
    const std::wstring commit_path = compact_join_path_w(wdir, L"compact.commit");

    auto unlink_path = [](const std::wstring& p) noexcept { ::DeleteFileW(p.c_str()); };
    auto replace_path = [&](const std::wstring& src_p, const std::wstring& dst_p) noexcept -> bool {
        // Omit MOVEFILE_WRITE_THROUGH when compact.commit is already flushed before the replaces.
        const DWORD mv_flags = MOVEFILE_REPLACE_EXISTING | ((do_fsync && !do_commit) ? MOVEFILE_WRITE_THROUGH : 0u);
        return ::MoveFileExW(src_p.c_str(), dst_p.c_str(), mv_flags) != 0;
    };

    HANDLE src_h = ::CreateFileW(
        slab_path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (src_h == INVALID_HANDLE_VALUE) return finish(-1);
    LARGE_INTEGER src_sz{};
    if (!::GetFileSizeEx(src_h, &src_sz) || src_sz.QuadPart < 0) {
        ::CloseHandle(src_h);
        return finish(-1);
    }
    stats.old_slab_bytes = static_cast<uint64_t>(src_sz.QuadPart);
    auto close_src = [&]() noexcept {
        if (src_h != INVALID_HANDLE_VALUE) { ::CloseHandle(src_h); src_h = INVALID_HANDLE_VALUE; }
    };
#else
    const std::string slab_path   = compact_join_path_posix(dir_utf8, "context.nxkv");
    const std::string wal_path    = compact_join_path_posix(dir_utf8, "index.nxki");
    const std::string slab_tmp    = compact_join_path_posix(dir_utf8, "context.nxkv.compact.tmp");
    const std::string wal_tmp     = compact_join_path_posix(dir_utf8, "index.nxki.compact.tmp");
    const std::string commit_path = compact_join_path_posix(dir_utf8, "compact.commit");

    auto unlink_path = [](const std::string& p) noexcept { ::unlink(p.c_str()); };
    auto replace_path = [](const std::string& src_p, const std::string& dst_p) noexcept -> bool {
        return ::rename(src_p.c_str(), dst_p.c_str()) == 0;
    };

    int src_fd = ::open(slab_path.c_str(), O_RDONLY);
    if (src_fd < 0) return finish(-1);
    struct stat src_st{};
    if (::fstat(src_fd, &src_st) != 0 || src_st.st_size < 0) {
        ::close(src_fd);
        return finish(-1);
    }
    stats.old_slab_bytes = static_cast<uint64_t>(src_st.st_size);
    auto close_src = [&]() noexcept {
        if (src_fd >= 0) { ::close(src_fd); src_fd = -1; }
    };
#endif

    // Deduplicate unique old_offset entries and sort ascending for sequential coalesced reads.
    std::vector<uint32_t> order;
    order.reserve(num_entries);
    for (uint32_t i = 0u; i < num_entries; ++i) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (entries[a].old_offset != entries[b].old_offset) {
            return entries[a].old_offset < entries[b].old_offset;
        }
        return a < b;
    });

    std::vector<uint32_t> unique_idx;
    unique_idx.reserve(num_entries);
    std::vector<uint64_t> entry_unique_slot(num_entries, 0u);
    for (uint32_t idx : order) {
        const NexusVaultLiveEntry& e = entries[idx];
        const uint64_t frame_len = kKv29HdrBytes + static_cast<uint64_t>(e.physical_bytes);
        if (e.old_offset > stats.old_slab_bytes || frame_len > stats.old_slab_bytes - e.old_offset) {
            close_src();
            stats.fail_page_id = e.page_id;
            return finish(-2);
        }
        if (!unique_idx.empty() && entries[unique_idx.back()].old_offset == e.old_offset) {
            const NexusVaultLiveEntry& rep = entries[unique_idx.back()];
            if (rep.physical_bytes != e.physical_bytes ||
                rep.mode_id != e.mode_id ||
                rep.codec_id != e.codec_id ||
                rep.num_tokens != e.num_tokens ||
                rep.num_kv_heads != e.num_kv_heads ||
                rep.head_dim != e.head_dim ||
                rep.payload_crc32 != e.payload_crc32) {
                close_src();
                stats.fail_page_id = e.page_id;
                return finish(-2);
            }
            entry_unique_slot[idx] = unique_idx.size() - 1u;
        } else {
            entry_unique_slot[idx] = unique_idx.size();
            unique_idx.push_back(idx);
        }
    }
    stats.dedup_frames = static_cast<uint64_t>(unique_idx.size());

    struct CompactRun {
        size_t   first_u;
        size_t   count_u;
        uint64_t start_off;
        uint64_t len;
    };
    std::vector<CompactRun> runs;
    uint64_t max_run_bytes = 0ull;
    bool already_packed = true;
    uint64_t packed_end = 0ull;
    if (!unique_idx.empty()) {
        size_t cur_first = 0u;
        uint64_t r_start = entries[unique_idx[0]].old_offset;
        uint64_t r_end = r_start + kKv29HdrBytes + static_cast<uint64_t>(entries[unique_idx[0]].physical_bytes);
        if (r_start != packed_end) already_packed = false;
        packed_end = r_end;
        for (size_t ui = 1u; ui < unique_idx.size(); ++ui) {
            const NexusVaultLiveEntry& u = entries[unique_idx[ui]];
            const uint64_t u_len = kKv29HdrBytes + static_cast<uint64_t>(u.physical_bytes);
            if (already_packed && u.old_offset != packed_end) already_packed = false;
            if (already_packed) packed_end += u_len;
            if (u.old_offset == r_end && (u.old_offset + u_len - r_start) <= kCompactMaxCoalesce) {
                r_end = u.old_offset + u_len;
            } else {
                const uint64_t r_len = r_end - r_start;
                runs.push_back({cur_first, ui - cur_first, r_start, r_len});
                if (r_len > max_run_bytes) max_run_bytes = r_len;
                cur_first = ui;
                r_start = u.old_offset;
                r_end = u.old_offset + u_len;
            }
        }
        const uint64_t r_len = r_end - r_start;
        runs.push_back({cur_first, unique_idx.size() - cur_first, r_start, r_len});
        if (r_len > max_run_bytes) max_run_bytes = r_len;
    }

    // Reuse TLS buffers across compact calls (zero repeated heap allocations!).
    thread_local std::vector<uint8_t> tl_compact_copy;
    thread_local std::vector<uint8_t> tl_compact_write;
    auto& pool = nexus::io::nexus_global_spin_pool();

    auto verify_run_frames = [&](const CompactRun& run, const uint8_t* buf, uint64_t& out_fail_pid) noexcept -> bool {
        std::atomic<int64_t> first_fail{-1};
        auto check_one = [&](uint32_t k) noexcept {
            const size_t ui = run.first_u + static_cast<size_t>(k);
            const NexusVaultLiveEntry& e = entries[unique_idx[ui]];
            const uint8_t* frame = buf + (e.old_offset - run.start_off);
            bool bad = (std::memcmp(frame, "KV29", 4u) != 0);
            if (!bad) {
                const uint32_t hcrc_part = crc32_ieee_update(0u, frame, 32u);
                const uint32_t hcrc = crc32_ieee_update(hcrc_part, frame + 36u, 4u);
                const uint8_t  mode_id = frame[4];
                const uint8_t  codec_id = frame[5];
                const uint16_t num_tokens = read_u16_le_ptr(frame + 6u);
                const uint32_t num_kv_heads = read_u32_le(frame + 8u);
                const uint32_t head_dim = read_u32_le(frame + 12u);
                const uint32_t physical_bytes = read_u32_le(frame + 20u);
                const uint64_t hdr_page_id = read_u64_le(frame + 24u);
                const uint32_t hdr_crc32 = read_u32_le(frame + 32u);
                const uint32_t payload_crc32 = read_u32_le(frame + 36u);
                if (hcrc != hdr_crc32 || hdr_page_id == 0ull ||
                    physical_bytes != e.physical_bytes ||
                    mode_id != e.mode_id ||
                    codec_id != e.codec_id ||
                    num_tokens != e.num_tokens ||
                    num_kv_heads != e.num_kv_heads ||
                    head_dim != e.head_dim ||
                    payload_crc32 != e.payload_crc32) {
                    bad = true;
                } else if (verify_crc) {
                    const uint32_t got_crc = crc32_ieee_fast(frame + kKv29HdrBytes, e.physical_bytes);
                    if (got_crc != e.payload_crc32) bad = true;
                }
            }
            if (bad) {
                int64_t cur = first_fail.load(std::memory_order_relaxed);
                while (cur < 0 || static_cast<int64_t>(ui) < cur) {
                    if (first_fail.compare_exchange_weak(cur, static_cast<int64_t>(ui), std::memory_order_relaxed)) break;
                }
            }
        };
        if (run.count_u >= 4u && pool.num_threads() > 1 && run.count_u <= 0xFFFFFFFFull) {
            pool.parallel_for_min(static_cast<uint32_t>(run.count_u), 4u, [&](uint32_t b, uint32_t e) {
                for (uint32_t k = b; k < e; ++k) check_one(k);
            });
        } else {
            for (uint32_t k = 0u; k < static_cast<uint32_t>(run.count_u); ++k) check_one(k);
        }
        const int64_t ff = first_fail.load(std::memory_order_relaxed);
        if (ff >= 0) {
            out_fail_pid = entries[unique_idx[static_cast<size_t>(ff)]].page_id;
            return false;
        }
        return true;
    };

#if defined(_WIN32)
    auto src_read = [&](uint64_t off, uint8_t* p, size_t n) noexcept -> bool { return win_read_exact(src_h, off, p, n); };
#else
    auto src_read = [&](uint64_t off, uint8_t* p, size_t n) noexcept -> bool { return posix_read_exact(src_fd, off, p, n); };
#endif

    auto write_wal_stream = [&](const std::vector<uint64_t>& u_new_off, uint64_t& out_wal_bytes, uint32_t& out_wal_crc) -> int32_t {
        if (tl_compact_write.capacity() < kCompactWriteBufBytes) {
            try { tl_compact_write.reserve(kCompactWriteBufBytes); } catch (...) { return -4; }
        }
        tl_compact_write.clear();
        uint8_t wal_hdr[16] = {};
        std::memcpy(wal_hdr, "NXKI2900", 8u);
        write_u32_le_ptr(wal_hdr + 8u, 1u);
        write_u32_le_ptr(wal_hdr + 12u, 0u);
        tl_compact_write.insert(tl_compact_write.end(), wal_hdr, wal_hdr + sizeof(wal_hdr));
#if defined(_WIN32)
        HANDLE wal_h = ::CreateFileW(
            wal_tmp.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (wal_h == INVALID_HANDLE_VALUE) return -4;
        auto close_wal = [&]() noexcept {
            if (wal_h != INVALID_HANDLE_VALUE) { ::CloseHandle(wal_h); wal_h = INVALID_HANDLE_VALUE; }
        };
        auto wal_write = [&](const uint8_t* p, size_t n) noexcept -> bool { return win_write_all(wal_h, p, n); };
        auto wal_fsync = [&]() noexcept -> bool { return !do_fsync || (::FlushFileBuffers(wal_h) != 0); };
#else
        int wal_fd = ::open(wal_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (wal_fd < 0) return -4;
        auto close_wal = [&]() noexcept {
            if (wal_fd >= 0) { ::close(wal_fd); wal_fd = -1; }
        };
        auto wal_write = [&](const uint8_t* p, size_t n) noexcept -> bool { return posix_write_all(wal_fd, p, n); };
        auto wal_fsync = [&]() noexcept -> bool { return !do_fsync || posix_fsync_fd(wal_fd); };
#endif
        uint32_t wcrc = 0u;
        uint64_t wbytes = 0ull;
        for (uint32_t i = 0u; i < num_entries; ++i) {
            const uint64_t new_off = u_new_off[entry_unique_slot[i]];
            if (out_new_offsets) out_new_offsets[i] = new_off;
            uint8_t rec[64];
            compact_pack_wal_record(entries[i], new_off, rec);
            tl_compact_write.insert(tl_compact_write.end(), rec, rec + sizeof(rec));
            if (tl_compact_write.size() >= kCompactWriteBufBytes) {
                wcrc = crc32_ieee_update(wcrc, tl_compact_write.data(), tl_compact_write.size());
                wbytes += static_cast<uint64_t>(tl_compact_write.size());
                if (!wal_write(tl_compact_write.data(), tl_compact_write.size())) {
                    close_wal(); unlink_path(wal_tmp); return -4;
                }
                tl_compact_write.clear();
            }
        }
        if (!tl_compact_write.empty()) {
            wcrc = crc32_ieee_update(wcrc, tl_compact_write.data(), tl_compact_write.size());
            wbytes += static_cast<uint64_t>(tl_compact_write.size());
            if (!wal_write(tl_compact_write.data(), tl_compact_write.size())) {
                close_wal(); unlink_path(wal_tmp); return -4;
            }
            tl_compact_write.clear();
        }
        if (!wal_fsync()) {
            close_wal(); unlink_path(wal_tmp); return -4;
        }
        close_wal();
        out_wal_bytes = wbytes;
        out_wal_crc = wcrc;
        return 0;
    };

    try {
        if (max_run_bytes > 0ull) {
            const size_t need = static_cast<size_t>(std::min<uint64_t>(kCompactMaxCoalesce, max_run_bytes));
            if (tl_compact_copy.size() < need) tl_compact_copy.resize(need);
        }
    } catch (...) {
        close_src();
        return finish(-4);
    }

    // Crash-safe in-place tail-truncate fast path (zero slab copy when all unique live frames sit
    // contiguously packed at [0 .. packed_end) with zero interior holes!):
    //   1. Parallel header/CRC verify on [0 .. packed_end)
    //   2. Write & atomically replace index.nxki (referencing ONLY [0 .. packed_end))
    //   3. Truncate context.nxkv in-place to packed_end
    if (allow_trunc && already_packed) {
        std::vector<uint64_t> unique_new_off(unique_idx.size(), 0ull);
        for (size_t ui = 0u; ui < unique_idx.size(); ++ui) {
            unique_new_off[ui] = entries[unique_idx[ui]].old_offset;
        }
        for (const CompactRun& run : runs) {
            if (run.len > tl_compact_copy.size()) {
                try { tl_compact_copy.resize(static_cast<size_t>(run.len)); } catch (...) { close_src(); return finish(-4); }
            }
            if (!src_read(run.start_off, tl_compact_copy.data(), static_cast<size_t>(run.len))) {
                close_src();
                stats.fail_page_id = entries[unique_idx[run.first_u]].page_id;
                return finish(-2);
            }
            uint64_t fail_pid = 0ull;
            if (!verify_run_frames(run, tl_compact_copy.data(), fail_pid)) {
                close_src();
                stats.fail_page_id = fail_pid;
                return finish(-2);
            }
        }
        close_src();
        stats.new_slab_bytes = packed_end;
        stats.reclaimed_bytes = (stats.old_slab_bytes > packed_end) ? (stats.old_slab_bytes - packed_end) : 0ull;

        if (packed_end == stats.old_slab_bytes) {
            for (uint32_t i = 0u; i < num_entries; ++i) {
                if (out_new_offsets) out_new_offsets[i] = unique_new_off[entry_unique_slot[i]];
            }
            return finish(0);
        }

        uint64_t new_wal_bytes = 0ull;
        uint32_t wal_crc = 0u;
        if (write_wal_stream(unique_new_off, new_wal_bytes, wal_crc) != 0) {
            return finish(-4);
        }
        stats.new_wal_bytes = new_wal_bytes;
        stats.wal_crc32 = wal_crc;

        if (!replace_path(wal_tmp, wal_path)) {
            unlink_path(wal_tmp);
            return finish(-4);
        }
#if !defined(_WIN32)
        if (do_fsync) posix_fsync_dir(dir_utf8);
#endif
        // WAL now exclusively references [0 .. packed_end); truncate context.nxkv safely in-place.
#if defined(_WIN32)
        HANDLE trunc_h = ::CreateFileW(
            slab_path.c_str(), GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (trunc_h == INVALID_HANDLE_VALUE) return finish(-4);
        LARGE_INTEGER end_li{};
        end_li.QuadPart = static_cast<LONGLONG>(packed_end);
        const bool ok_trunc = (::SetFilePointerEx(trunc_h, end_li, nullptr, FILE_BEGIN) != 0) &&
                              (::SetEndOfFile(trunc_h) != 0) &&
                              (!do_fsync || ::FlushFileBuffers(trunc_h) != 0);
        ::CloseHandle(trunc_h);
        if (!ok_trunc) return finish(-4);
#else
        int tfd = ::open(slab_path.c_str(), O_WRONLY);
        if (tfd < 0) return finish(-4);
        bool ok_trunc = true;
        while (::ftruncate(tfd, static_cast<off_t>(packed_end)) != 0) {
            if (errno == EINTR) continue;
            ok_trunc = false;
            break;
        }
        if (ok_trunc && do_fsync) ok_trunc = posix_fsync_fd(tfd);
        ::close(tfd);
        if (!ok_trunc) return finish(-4);
        if (do_fsync) posix_fsync_dir(dir_utf8);
#endif
        return finish(0);
    }

#if defined(_WIN32)
    HANDLE dst_h = ::CreateFileW(
        slab_tmp.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (dst_h == INVALID_HANDLE_VALUE) {
        close_src();
        return finish(-4);
    }
    auto close_dst = [&]() noexcept {
        if (dst_h != INVALID_HANDLE_VALUE) { ::CloseHandle(dst_h); dst_h = INVALID_HANDLE_VALUE; }
    };
    auto dst_write = [&](const uint8_t* p, size_t n) noexcept -> bool { return win_write_all(dst_h, p, n); };
    auto dst_fsync = [&]() noexcept -> bool { return !do_fsync || (::FlushFileBuffers(dst_h) != 0); };
#else
    int dst_fd = ::open(slab_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (dst_fd < 0) {
        close_src();
        return finish(-4);
    }
    auto close_dst = [&]() noexcept {
        if (dst_fd >= 0) { ::close(dst_fd); dst_fd = -1; }
    };
    auto dst_write = [&](const uint8_t* p, size_t n) noexcept -> bool { return posix_write_all(dst_fd, p, n); };
    auto dst_fsync = [&]() noexcept -> bool { return !do_fsync || posix_fsync_fd(dst_fd); };
#endif

    std::vector<uint64_t> unique_new_off(unique_idx.size(), 0ull);
    uint64_t new_slab_bytes = 0ull;
    for (const CompactRun& run : runs) {
        if (run.len > tl_compact_copy.size()) {
            try {
                tl_compact_copy.resize(static_cast<size_t>(run.len));
            } catch (...) {
                close_dst();
                close_src();
                unlink_path(slab_tmp);
                return finish(-4);
            }
        }
        if (!src_read(run.start_off, tl_compact_copy.data(), static_cast<size_t>(run.len))) {
            close_dst();
            close_src();
            unlink_path(slab_tmp);
            stats.fail_page_id = entries[unique_idx[run.first_u]].page_id;
            return finish(-2);
        }
        uint64_t fail_pid = 0ull;
        if (!verify_run_frames(run, tl_compact_copy.data(), fail_pid)) {
            close_dst();
            close_src();
            unlink_path(slab_tmp);
            stats.fail_page_id = fail_pid;
            return finish(-2);
        }
        for (size_t k = 0u; k < run.count_u; ++k) {
            const size_t ui = run.first_u + k;
            const NexusVaultLiveEntry& e = entries[unique_idx[ui]];
            unique_new_off[ui] = new_slab_bytes;
            new_slab_bytes += kKv29HdrBytes + static_cast<uint64_t>(e.physical_bytes);
        }
        // Write contiguous CompactRun directly from TLS copy_buf (zero write_buf double-copy!).
        if (!dst_write(tl_compact_copy.data(), static_cast<size_t>(run.len))) {
            close_dst();
            close_src();
            unlink_path(slab_tmp);
            return finish(-4);
        }
    }
    if (!dst_fsync()) {
        close_dst(); close_src(); unlink_path(slab_tmp);
        return finish(-4);
    }
    close_dst();
    close_src();
    stats.new_slab_bytes = new_slab_bytes;
    stats.reclaimed_bytes = (stats.old_slab_bytes > new_slab_bytes) ? (stats.old_slab_bytes - new_slab_bytes) : 0ull;

    // Phase 1b: stream 16B NXKI2900 header + 64B WAL records in TLS 4 MiB buffer
    uint64_t new_wal_bytes = 0ull;
    uint32_t wal_crc = 0u;
    if (write_wal_stream(unique_new_off, new_wal_bytes, wal_crc) != 0) {
        unlink_path(slab_tmp);
        return finish(-4);
    }
    stats.new_wal_bytes = new_wal_bytes;
    stats.wal_crc32 = wal_crc;

    // Phase 2: write 28B NXCM2900 commit marker, atomically swap slab then WAL
    if (do_commit) {
        uint8_t cm[28];
        std::memcpy(cm, "NXCM2900", 8u);
        write_u64_le_ptr(cm + 8u, new_slab_bytes);
        write_u64_le_ptr(cm + 16u, new_wal_bytes);
        write_u32_le_ptr(cm + 24u, wal_crc);
#if defined(_WIN32)
        // Remove redundant FILE_FLAG_WRITE_THROUGH since FlushFileBuffers handles durability below.
        HANDLE cm_h = ::CreateFileW(
            commit_path.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (cm_h == INVALID_HANDLE_VALUE) {
            unlink_path(wal_tmp); unlink_path(slab_tmp);
            return finish(-4);
        }
        const bool ok_cm = win_write_all(cm_h, cm, sizeof(cm)) && (!do_fsync || ::FlushFileBuffers(cm_h) != 0);
        ::CloseHandle(cm_h);
        if (!ok_cm) {
            unlink_path(commit_path); unlink_path(wal_tmp); unlink_path(slab_tmp);
            return finish(-4);
        }
#else
        int cm_fd = ::open(commit_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (cm_fd < 0) {
            unlink_path(wal_tmp); unlink_path(slab_tmp);
            return finish(-4);
        }
        const bool ok_cm = posix_write_all(cm_fd, cm, sizeof(cm)) && (!do_fsync || posix_fsync_fd(cm_fd));
        ::close(cm_fd);
        if (!ok_cm) {
            unlink_path(commit_path); unlink_path(wal_tmp); unlink_path(slab_tmp);
            return finish(-4);
        }
        if (do_fsync) posix_fsync_dir(dir_utf8);
#endif
    }

    if (!replace_path(slab_tmp, slab_path)) {
        if (do_commit) unlink_path(commit_path);
        unlink_path(wal_tmp);
        unlink_path(slab_tmp);
        return finish(-4);
    }
    if (!replace_path(wal_tmp, wal_path)) {
        // Slab replaced; leave compact.commit and wal_tmp intact for roll-forward!
        return finish(-3);
    }
#if !defined(_WIN32)
    if (do_fsync) posix_fsync_dir(dir_utf8);
#endif
    if (do_commit) {
        unlink_path(commit_path);
#if !defined(_WIN32)
        if (do_fsync) posix_fsync_dir(dir_utf8);
#endif
    }
    return finish(0);
}

NEXUS_API int32_t nexus_vault_compact_copy_step(
    const char* vault_dir_utf8,
    const NexusVaultLiveEntry* entries,
    uint32_t num_entries,
    uint32_t flags,
    NexusVaultCopyCursor* io_cursor,
    uint64_t* out_new_offsets,
    NexusVaultCompactStats* out_stats
) {
    NexusVaultCompactStats stats{};
    auto finish = [&](int32_t rc) noexcept -> int32_t {
        if (out_stats) *out_stats = stats;
        return rc;
    };

    if (!vault_dir_utf8 || vault_dir_utf8[0] == '\0' || !io_cursor) return finish(-1);
    if (num_entries > 0u && !entries) return finish(-1);
    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (entries[i].page_id == 0ull) {
            stats.fail_page_id = 0ull;
            return finish(-1);
        }
    }

    const bool verify_crc = (flags & NEXUS_COMPACT_FLAG_VERIFY_CRC) != 0u;
    const bool do_fsync   = (flags & NEXUS_COMPACT_FLAG_FSYNC) != 0u;
    const uint64_t max_chunk = (io_cursor->max_chunk_bytes > 0ull)
        ? io_cursor->max_chunk_bytes
        : kCompactMaxCoalesce;

    const std::string dir_utf8(vault_dir_utf8);
#if defined(_WIN32)
    const std::wstring wdir = utf8_to_wide_compact(dir_utf8);
    if (wdir.empty()) return finish(-1);
    const std::wstring slab_path = compact_join_path_w(wdir, L"context.nxkv");
    const std::wstring slab_tmp  = compact_join_path_w(wdir, L"context.nxkv.compact.tmp");
    auto unlink_tmp = [&]() noexcept { ::DeleteFileW(slab_tmp.c_str()); };
    HANDLE src_h = ::CreateFileW(
        slab_path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (src_h == INVALID_HANDLE_VALUE) return finish(-1);
    LARGE_INTEGER src_sz{};
    if (!::GetFileSizeEx(src_h, &src_sz) || src_sz.QuadPart < 0) {
        ::CloseHandle(src_h);
        return finish(-1);
    }
    stats.old_slab_bytes = static_cast<uint64_t>(src_sz.QuadPart);
    auto close_src = [&]() noexcept {
        if (src_h != INVALID_HANDLE_VALUE) { ::CloseHandle(src_h); src_h = INVALID_HANDLE_VALUE; }
    };
    auto src_read = [&](uint64_t off, uint8_t* p, size_t n) noexcept -> bool {
        return win_read_exact(src_h, off, p, n);
    };
#else
    const std::string slab_path = compact_join_path_posix(dir_utf8, "context.nxkv");
    const std::string slab_tmp  = compact_join_path_posix(dir_utf8, "context.nxkv.compact.tmp");
    auto unlink_tmp = [&]() noexcept { ::unlink(slab_tmp.c_str()); };
    int src_fd = ::open(slab_path.c_str(), O_RDONLY);
    if (src_fd < 0) return finish(-1);
    struct stat src_st{};
    if (::fstat(src_fd, &src_st) != 0 || src_st.st_size < 0) {
        ::close(src_fd);
        return finish(-1);
    }
    stats.old_slab_bytes = static_cast<uint64_t>(src_st.st_size);
    auto close_src = [&]() noexcept {
        if (src_fd >= 0) { ::close(src_fd); src_fd = -1; }
    };
    auto src_read = [&](uint64_t off, uint8_t* p, size_t n) noexcept -> bool {
        return posix_read_exact(src_fd, off, p, n);
    };
#endif

    std::vector<uint32_t> order;
    order.reserve(num_entries);
    for (uint32_t i = 0u; i < num_entries; ++i) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (entries[a].old_offset != entries[b].old_offset) {
            return entries[a].old_offset < entries[b].old_offset;
        }
        return a < b;
    });

    std::vector<uint32_t> unique_idx;
    unique_idx.reserve(num_entries);
    std::vector<uint64_t> entry_unique_slot(num_entries, 0u);
    for (uint32_t idx : order) {
        const NexusVaultLiveEntry& e = entries[idx];
        const uint64_t frame_len = kKv29HdrBytes + static_cast<uint64_t>(e.physical_bytes);
        if (e.old_offset > stats.old_slab_bytes || frame_len > stats.old_slab_bytes - e.old_offset) {
            close_src();
            stats.fail_page_id = e.page_id;
            return finish(-2);
        }
        if (!unique_idx.empty() && entries[unique_idx.back()].old_offset == e.old_offset) {
            const NexusVaultLiveEntry& rep = entries[unique_idx.back()];
            if (rep.physical_bytes != e.physical_bytes ||
                rep.mode_id != e.mode_id ||
                rep.codec_id != e.codec_id ||
                rep.num_tokens != e.num_tokens ||
                rep.num_kv_heads != e.num_kv_heads ||
                rep.head_dim != e.head_dim ||
                rep.payload_crc32 != e.payload_crc32) {
                close_src();
                stats.fail_page_id = e.page_id;
                return finish(-2);
            }
            entry_unique_slot[idx] = unique_idx.size() - 1u;
        } else {
            entry_unique_slot[idx] = unique_idx.size();
            unique_idx.push_back(idx);
        }
    }
    stats.dedup_frames = static_cast<uint64_t>(unique_idx.size());

    if (io_cursor->next_unique_idx > static_cast<uint64_t>(unique_idx.size())) {
        close_src();
        return finish(-1);
    }

    const bool is_first = (io_cursor->next_unique_idx == 0ull && io_cursor->tmp_write_offset == 0ull);
#if defined(_WIN32)
    HANDLE dst_h = ::CreateFileW(
        slab_tmp.c_str(), GENERIC_WRITE, 0u, nullptr,
        is_first ? CREATE_ALWAYS : OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (dst_h == INVALID_HANDLE_VALUE) {
        close_src();
        return finish(-4);
    }
    if (!is_first) {
        LARGE_INTEGER pos_li{};
        pos_li.QuadPart = static_cast<LONGLONG>(io_cursor->tmp_write_offset);
        if (!::SetFilePointerEx(dst_h, pos_li, nullptr, FILE_BEGIN)) {
            ::CloseHandle(dst_h);
            close_src();
            return finish(-4);
        }
    }
    auto close_dst = [&]() noexcept {
        if (dst_h != INVALID_HANDLE_VALUE) { ::CloseHandle(dst_h); dst_h = INVALID_HANDLE_VALUE; }
    };
    auto dst_write = [&](const uint8_t* p, size_t n) noexcept -> bool { return win_write_all(dst_h, p, n); };
    auto dst_fsync = [&]() noexcept -> bool { return !do_fsync || (::FlushFileBuffers(dst_h) != 0); };
#else
    int dst_fd = ::open(
        slab_tmp.c_str(),
        is_first ? (O_WRONLY | O_CREAT | O_TRUNC) : O_WRONLY,
        0644);
    if (dst_fd < 0) {
        close_src();
        return finish(-4);
    }
    if (!is_first) {
        if (::lseek(dst_fd, static_cast<off_t>(io_cursor->tmp_write_offset), SEEK_SET) < 0) {
            ::close(dst_fd);
            close_src();
            return finish(-4);
        }
    }
    auto close_dst = [&]() noexcept {
        if (dst_fd >= 0) { ::close(dst_fd); dst_fd = -1; }
    };
    auto dst_write = [&](const uint8_t* p, size_t n) noexcept -> bool { return posix_write_all(dst_fd, p, n); };
    auto dst_fsync = [&]() noexcept -> bool { return !do_fsync || posix_fsync_fd(dst_fd); };
#endif

    // Deterministic unique new offsets across [0 .. unique_idx.size()).
    std::vector<uint64_t> u_new_off(unique_idx.size(), 0ull);
    uint64_t det_off = 0ull;
    for (size_t ui = 0u; ui < unique_idx.size(); ++ui) {
        u_new_off[ui] = det_off;
        det_off += kKv29HdrBytes + static_cast<uint64_t>(entries[unique_idx[ui]].physical_bytes);
    }
    const size_t start_u = static_cast<size_t>(io_cursor->next_unique_idx);
    const uint64_t expected_tmp_off = (start_u < unique_idx.size()) ? u_new_off[start_u] : det_off;
    if (io_cursor->tmp_write_offset != expected_tmp_off) {
        close_dst();
        close_src();
        return finish(-1);
    }

    size_t end_u = start_u;
    uint64_t step_bytes = 0ull;
    while (end_u < unique_idx.size()) {
        const uint64_t fl = kKv29HdrBytes + static_cast<uint64_t>(entries[unique_idx[end_u]].physical_bytes);
        if (end_u > start_u && step_bytes + fl > max_chunk) break;
        step_bytes += fl;
        ++end_u;
    }

    struct StepRun { size_t first_u; size_t count_u; uint64_t start_off; uint64_t len; };
    std::vector<StepRun> runs;
    uint64_t max_run = 0ull;
    if (end_u > start_u) {
        size_t cur_first = start_u;
        uint64_t r_start = entries[unique_idx[start_u]].old_offset;
        uint64_t r_end = r_start + kKv29HdrBytes + static_cast<uint64_t>(entries[unique_idx[start_u]].physical_bytes);
        for (size_t ui = start_u + 1u; ui < end_u; ++ui) {
            const uint64_t u_off = entries[unique_idx[ui]].old_offset;
            const uint64_t u_len = kKv29HdrBytes + static_cast<uint64_t>(entries[unique_idx[ui]].physical_bytes);
            if (u_off == r_end && (u_off + u_len - r_start) <= kCompactMaxCoalesce) {
                r_end = u_off + u_len;
            } else {
                const uint64_t r_len = r_end - r_start;
                runs.push_back({cur_first, ui - cur_first, r_start, r_len});
                if (r_len > max_run) max_run = r_len;
                cur_first = ui;
                r_start = u_off;
                r_end = u_off + u_len;
            }
        }
        const uint64_t r_len = r_end - r_start;
        runs.push_back({cur_first, end_u - cur_first, r_start, r_len});
        if (r_len > max_run) max_run = r_len;
    }

    thread_local std::vector<uint8_t> tl_step_copy;
    auto& pool = nexus::io::nexus_global_spin_pool();
    try {
        if (max_run > 0ull) {
            const size_t need = static_cast<size_t>(std::min<uint64_t>(kCompactMaxCoalesce, max_run));
            if (tl_step_copy.size() < need) tl_step_copy.resize(need);
        }
    } catch (...) {
        close_dst(); close_src(); unlink_tmp();
        return finish(-4);
    }

    uint64_t cur_tmp_off = io_cursor->tmp_write_offset;
    for (const StepRun& run : runs) {
        if (run.len > tl_step_copy.size()) {
            try { tl_step_copy.resize(static_cast<size_t>(run.len)); } catch (...) {
                close_dst(); close_src(); unlink_tmp();
                return finish(-4);
            }
        }
        if (!src_read(run.start_off, tl_step_copy.data(), static_cast<size_t>(run.len))) {
            close_dst(); close_src(); unlink_tmp();
            stats.fail_page_id = entries[unique_idx[run.first_u]].page_id;
            return finish(-2);
        }
        std::atomic<int64_t> first_fail{-1};
        auto check_one = [&](uint32_t k) noexcept {
            const size_t ui = run.first_u + static_cast<size_t>(k);
            const NexusVaultLiveEntry& e = entries[unique_idx[ui]];
            const uint8_t* frame = tl_step_copy.data() + (e.old_offset - run.start_off);
            bool bad = (std::memcmp(frame, "KV29", 4u) != 0);
            if (!bad) {
                const uint32_t hcrc = crc32_ieee_update(crc32_ieee_update(0u, frame, 32u), frame + 36u, 4u);
                if (hcrc != read_u32_le(frame + 32u) ||
                    read_u64_le(frame + 24u) == 0ull ||
                    read_u32_le(frame + 20u) != e.physical_bytes ||
                    frame[4] != e.mode_id ||
                    frame[5] != e.codec_id ||
                    read_u16_le_ptr(frame + 6u) != e.num_tokens ||
                    read_u32_le(frame + 8u) != e.num_kv_heads ||
                    read_u32_le(frame + 12u) != e.head_dim ||
                    read_u32_le(frame + 36u) != e.payload_crc32) {
                    bad = true;
                } else if (verify_crc && crc32_ieee_fast(frame + kKv29HdrBytes, e.physical_bytes) != e.payload_crc32) {
                    bad = true;
                }
            }
            if (bad) {
                int64_t cur = first_fail.load(std::memory_order_relaxed);
                while (cur < 0 || static_cast<int64_t>(ui) < cur) {
                    if (first_fail.compare_exchange_weak(cur, static_cast<int64_t>(ui), std::memory_order_relaxed)) break;
                }
            }
        };
        if (run.count_u >= 4u && pool.num_threads() > 1 && run.count_u <= 0xFFFFFFFFull) {
            pool.parallel_for_min(static_cast<uint32_t>(run.count_u), 4u, [&](uint32_t b, uint32_t e) {
                for (uint32_t k = b; k < e; ++k) check_one(k);
            });
        } else {
            for (uint32_t k = 0u; k < static_cast<uint32_t>(run.count_u); ++k) check_one(k);
        }
        const int64_t ff = first_fail.load(std::memory_order_relaxed);
        if (ff >= 0) {
            close_dst(); close_src(); unlink_tmp();
            stats.fail_page_id = entries[unique_idx[static_cast<size_t>(ff)]].page_id;
            return finish(-2);
        }
        if (!dst_write(tl_step_copy.data(), static_cast<size_t>(run.len))) {
            close_dst(); close_src(); unlink_tmp();
            return finish(-4);
        }
        cur_tmp_off += run.len;
    }

    const bool is_done = (end_u >= unique_idx.size());
    if (is_done && !dst_fsync()) {
        close_dst(); close_src(); unlink_tmp();
        return finish(-4);
    }
    close_dst();
    close_src();

    io_cursor->next_unique_idx = static_cast<uint64_t>(end_u);
    io_cursor->tmp_write_offset = cur_tmp_off;
    io_cursor->done = is_done ? 1ull : 0ull;

    if (out_new_offsets) {
        for (uint32_t i = 0u; i < num_entries; ++i) {
            const uint64_t slot = entry_unique_slot[i];
            if (slot >= static_cast<uint64_t>(start_u) && slot < static_cast<uint64_t>(end_u)) {
                out_new_offsets[i] = u_new_off[static_cast<size_t>(slot)];
            }
        }
    }

    stats.new_slab_bytes = cur_tmp_off;
    stats.reclaimed_bytes = (stats.old_slab_bytes > cur_tmp_off) ? (stats.old_slab_bytes - cur_tmp_off) : 0ull;
    return finish(0);
}

// ============================================================================
// Persistent NexusVaultCompactSession (O(N log N) sort/dedup ONCE in open!)
// ============================================================================
struct NexusVaultCompactSession {
    std::string dir_utf8;
#if defined(_WIN32)
    std::wstring slab_path;
    std::wstring slab_tmp;
    HANDLE src_h = INVALID_HANDLE_VALUE;
    HANDLE dst_h = INVALID_HANDLE_VALUE;
#else
    std::string slab_path;
    std::string slab_tmp;
    int src_fd = -1;
    int dst_fd = -1;
#endif
    uint32_t flags = 0u;
    uint32_t num_entries = 0u;
    bool verify_crc = false;
    bool do_fsync = false;
    bool do_commit = false;
    bool closed = false;
    bool finished = false;
    bool failed = false;
    uint64_t old_slab_bytes = 0ull;
    uint64_t tmp_write_offset = 0ull;
    uint64_t next_unique_idx = 0ull;
    uint64_t fail_page_id = 0ull;
    std::vector<NexusVaultLiveEntry> entries;
    std::vector<uint32_t> unique_idx;
    std::vector<uint64_t> entry_unique_slot;
    std::vector<uint64_t> u_new_off;

    void close_handles() noexcept {
#if defined(_WIN32)
        if (dst_h != INVALID_HANDLE_VALUE) { ::CloseHandle(dst_h); dst_h = INVALID_HANDLE_VALUE; }
        if (src_h != INVALID_HANDLE_VALUE) { ::CloseHandle(src_h); src_h = INVALID_HANDLE_VALUE; }
#else
        if (dst_fd >= 0) { ::close(dst_fd); dst_fd = -1; }
        if (src_fd >= 0) { ::close(src_fd); src_fd = -1; }
#endif
    }

    void unlink_tmp() noexcept {
#if defined(_WIN32)
        ::DeleteFileW(slab_tmp.c_str());
#else
        ::unlink(slab_tmp.c_str());
#endif
    }

    bool read_src(uint64_t off, uint8_t* p, size_t n) noexcept {
#if defined(_WIN32)
        return win_read_exact(src_h, off, p, n);
#else
        return posix_read_exact(src_fd, off, p, n);
#endif
    }

    bool write_dst(const uint8_t* p, size_t n) noexcept {
#if defined(_WIN32)
        return win_write_all(dst_h, p, n);
#else
        return posix_write_all(dst_fd, p, n);
#endif
    }

    bool fsync_dst() noexcept {
#if defined(_WIN32)
        return !do_fsync || (::FlushFileBuffers(dst_h) != 0);
#else
        return !do_fsync || posix_fsync_fd(dst_fd);
#endif
    }
};

NEXUS_API NexusVaultCompactSession* nexus_vault_compact_session_open(
    const char* vault_dir_utf8,
    const NexusVaultLiveEntry* entries,
    uint32_t num_entries,
    uint32_t flags
) {
    if (!vault_dir_utf8 || vault_dir_utf8[0] == '\0') return nullptr;
    if (num_entries > 0u && !entries) return nullptr;
    for (uint32_t i = 0u; i < num_entries; ++i) {
        if (entries[i].page_id == 0ull) return nullptr;
    }

    auto* s = new (std::nothrow) NexusVaultCompactSession();
    if (!s) return nullptr;
    s->dir_utf8 = vault_dir_utf8;
    s->flags = flags;
    s->num_entries = num_entries;
    s->verify_crc = (flags & NEXUS_COMPACT_FLAG_VERIFY_CRC) != 0u;
    s->do_fsync   = (flags & NEXUS_COMPACT_FLAG_FSYNC) != 0u;
    s->do_commit  = (flags & NEXUS_COMPACT_FLAG_COMMIT) != 0u;

#if defined(_WIN32)
    const std::wstring wdir = utf8_to_wide_compact(s->dir_utf8);
    if (wdir.empty()) { delete s; return nullptr; }
    s->slab_path = compact_join_path_w(wdir, L"context.nxkv");
    s->slab_tmp  = compact_join_path_w(wdir, L"context.nxkv.compact.tmp");
    s->src_h = ::CreateFileW(
        s->slab_path.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (s->src_h == INVALID_HANDLE_VALUE) { delete s; return nullptr; }
    LARGE_INTEGER src_sz{};
    if (!::GetFileSizeEx(s->src_h, &src_sz) || src_sz.QuadPart < 0) {
        s->close_handles(); delete s; return nullptr;
    }
    s->old_slab_bytes = static_cast<uint64_t>(src_sz.QuadPart);
#else
    s->slab_path = compact_join_path_posix(s->dir_utf8, "context.nxkv");
    s->slab_tmp  = compact_join_path_posix(s->dir_utf8, "context.nxkv.compact.tmp");
    s->src_fd = ::open(s->slab_path.c_str(), O_RDONLY);
    if (s->src_fd < 0) { delete s; return nullptr; }
    struct stat src_st{};
    if (::fstat(s->src_fd, &src_st) != 0 || src_st.st_size < 0) {
        s->close_handles(); delete s; return nullptr;
    }
    s->old_slab_bytes = static_cast<uint64_t>(src_st.st_size);
#endif

    try {
        s->entries.assign(entries, entries + num_entries);
        std::vector<uint32_t> order;
        order.reserve(num_entries);
        for (uint32_t i = 0u; i < num_entries; ++i) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (s->entries[a].old_offset != s->entries[b].old_offset) {
                return s->entries[a].old_offset < s->entries[b].old_offset;
            }
            return a < b;
        });

        s->unique_idx.reserve(num_entries);
        s->entry_unique_slot.assign(num_entries, 0u);
        for (uint32_t idx : order) {
            const NexusVaultLiveEntry& e = s->entries[idx];
            const uint64_t fl = kKv29HdrBytes + static_cast<uint64_t>(e.physical_bytes);
            if (e.old_offset > s->old_slab_bytes || fl > s->old_slab_bytes - e.old_offset) {
                s->close_handles(); delete s; return nullptr;
            }
            if (!s->unique_idx.empty() && s->entries[s->unique_idx.back()].old_offset == e.old_offset) {
                const NexusVaultLiveEntry& rep = s->entries[s->unique_idx.back()];
                if (rep.physical_bytes != e.physical_bytes ||
                    rep.mode_id != e.mode_id ||
                    rep.codec_id != e.codec_id ||
                    rep.num_tokens != e.num_tokens ||
                    rep.num_kv_heads != e.num_kv_heads ||
                    rep.head_dim != e.head_dim ||
                    rep.payload_crc32 != e.payload_crc32) {
                    s->close_handles(); delete s; return nullptr;
                }
                s->entry_unique_slot[idx] = s->unique_idx.size() - 1u;
            } else {
                s->entry_unique_slot[idx] = s->unique_idx.size();
                s->unique_idx.push_back(idx);
            }
        }
        s->u_new_off.assign(s->unique_idx.size(), 0ull);
        uint64_t det = 0ull;
        for (size_t ui = 0u; ui < s->unique_idx.size(); ++ui) {
            s->u_new_off[ui] = det;
            det += kKv29HdrBytes + static_cast<uint64_t>(s->entries[s->unique_idx[ui]].physical_bytes);
        }
    } catch (...) {
        s->close_handles(); delete s; return nullptr;
    }

#if defined(_WIN32)
    s->dst_h = ::CreateFileW(
        s->slab_tmp.c_str(), GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (s->dst_h == INVALID_HANDLE_VALUE) {
        s->close_handles(); delete s; return nullptr;
    }
#else
    s->dst_fd = ::open(s->slab_tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (s->dst_fd < 0) {
        s->close_handles(); delete s; return nullptr;
    }
#endif
    return s;
}

NEXUS_API int32_t nexus_vault_compact_session_step(
    NexusVaultCompactSession* sess,
    uint64_t max_chunk_bytes,
    uint64_t* out_done,
    uint64_t* out_bytes_copied
) {
    if (out_done) *out_done = 0ull;
    if (out_bytes_copied) *out_bytes_copied = 0ull;
    if (!sess || sess->closed || sess->failed) return -1;
    if (sess->next_unique_idx >= static_cast<uint64_t>(sess->unique_idx.size())) {
        if (out_done) *out_done = 1ull;
        return 0;
    }

    const uint64_t max_chunk = (max_chunk_bytes > 0ull) ? max_chunk_bytes : kCompactMaxCoalesce;
    const size_t start_u = static_cast<size_t>(sess->next_unique_idx);
    size_t end_u = start_u;
    uint64_t step_bytes = 0ull;
    while (end_u < sess->unique_idx.size()) {
        const uint64_t fl = kKv29HdrBytes + static_cast<uint64_t>(sess->entries[sess->unique_idx[end_u]].physical_bytes);
        if (end_u > start_u && step_bytes + fl > max_chunk) break;
        step_bytes += fl;
        ++end_u;
    }

    struct SRun { size_t first_u; size_t count_u; uint64_t start_off; uint64_t len; };
    std::vector<SRun> runs;
    uint64_t max_run = 0ull;
    {
        size_t cur_first = start_u;
        uint64_t r_start = sess->entries[sess->unique_idx[start_u]].old_offset;
        uint64_t r_end = r_start + kKv29HdrBytes + static_cast<uint64_t>(sess->entries[sess->unique_idx[start_u]].physical_bytes);
        for (size_t ui = start_u + 1u; ui < end_u; ++ui) {
            const uint64_t u_off = sess->entries[sess->unique_idx[ui]].old_offset;
            const uint64_t u_len = kKv29HdrBytes + static_cast<uint64_t>(sess->entries[sess->unique_idx[ui]].physical_bytes);
            if (u_off == r_end && (u_off + u_len - r_start) <= kCompactMaxCoalesce) {
                r_end = u_off + u_len;
            } else {
                const uint64_t r_len = r_end - r_start;
                runs.push_back({cur_first, ui - cur_first, r_start, r_len});
                if (r_len > max_run) max_run = r_len;
                cur_first = ui; r_start = u_off; r_end = u_off + u_len;
            }
        }
        const uint64_t r_len = r_end - r_start;
        runs.push_back({cur_first, end_u - cur_first, r_start, r_len});
        if (r_len > max_run) max_run = r_len;
    }

    uint8_t* const copy_buf = g_tls_scratch.compact_copy.ensure(static_cast<size_t>(max_run));
    if (!copy_buf) {
        sess->failed = true; sess->close_handles(); sess->unlink_tmp(); return -4;
    }

    auto& pool = nexus::io::nexus_global_spin_pool();
    uint64_t copied = 0ull;
    for (const SRun& run : runs) {
        if (!sess->read_src(run.start_off, copy_buf, static_cast<size_t>(run.len))) {
            sess->fail_page_id = sess->entries[sess->unique_idx[run.first_u]].page_id;
            sess->failed = true; sess->close_handles(); sess->unlink_tmp();
            return -2;
        }
        std::atomic<int64_t> first_fail{-1};
        auto check_one = [&](uint32_t k) noexcept {
            const size_t ui = run.first_u + static_cast<size_t>(k);
            const NexusVaultLiveEntry& e = sess->entries[sess->unique_idx[ui]];
            const uint8_t* frame = copy_buf + (e.old_offset - run.start_off);
            bool bad = (std::memcmp(frame, "KV29", 4u) != 0);
            if (!bad) {
                const uint32_t hcrc = crc32_ieee_update(crc32_ieee_update(0u, frame, 32u), frame + 36u, 4u);
                if (hcrc != read_u32_le(frame + 32u) ||
                    read_u64_le(frame + 24u) == 0ull ||
                    read_u32_le(frame + 20u) != e.physical_bytes ||
                    frame[4] != e.mode_id || frame[5] != e.codec_id ||
                    read_u16_le_ptr(frame + 6u) != e.num_tokens ||
                    read_u32_le(frame + 8u) != e.num_kv_heads ||
                    read_u32_le(frame + 12u) != e.head_dim ||
                    read_u32_le(frame + 36u) != e.payload_crc32) {
                    bad = true;
                } else if (sess->verify_crc && crc32_ieee_fast(frame + kKv29HdrBytes, e.physical_bytes) != e.payload_crc32) {
                    bad = true;
                }
            }
            if (bad) {
                int64_t cur = first_fail.load(std::memory_order_relaxed);
                while (cur < 0 || static_cast<int64_t>(ui) < cur) {
                    if (first_fail.compare_exchange_weak(cur, static_cast<int64_t>(ui), std::memory_order_relaxed)) break;
                }
            }
        };
        if (run.count_u >= 4u && pool.num_threads() > 1 && run.count_u <= 0xFFFFFFFFull) {
            pool.parallel_for_min(static_cast<uint32_t>(run.count_u), 4u, [&](uint32_t b, uint32_t e) {
                for (uint32_t k = b; k < e; ++k) check_one(k);
            });
        } else {
            for (uint32_t k = 0u; k < static_cast<uint32_t>(run.count_u); ++k) check_one(k);
        }
        const int64_t ff = first_fail.load(std::memory_order_relaxed);
        if (ff >= 0) {
            sess->fail_page_id = sess->entries[sess->unique_idx[static_cast<size_t>(ff)]].page_id;
            sess->failed = true; sess->close_handles(); sess->unlink_tmp();
            return -2;
        }
        if (!sess->write_dst(copy_buf, static_cast<size_t>(run.len))) {
            sess->failed = true; sess->close_handles(); sess->unlink_tmp();
            return -4;
        }
        copied += run.len;
        sess->tmp_write_offset += run.len;
    }

    sess->next_unique_idx = static_cast<uint64_t>(end_u);
    const bool done = (end_u >= sess->unique_idx.size());
    if (out_done) *out_done = done ? 1ull : 0ull;
    if (out_bytes_copied) *out_bytes_copied = copied;
    return 0;
}

NEXUS_API int32_t nexus_vault_compact_session_finish(
    NexusVaultCompactSession* sess,
    uint64_t* out_new_offsets,
    NexusVaultCompactStats* out_stats
) {
    NexusVaultCompactStats stats{};
    auto emit = [&](int32_t rc) noexcept -> int32_t {
        if (out_stats) *out_stats = stats;
        return rc;
    };
    if (!sess || sess->closed || sess->failed) return emit(-1);
    stats.old_slab_bytes = sess->old_slab_bytes;
    stats.dedup_frames = static_cast<uint64_t>(sess->unique_idx.size());
    stats.fail_page_id = sess->fail_page_id;
    if (sess->next_unique_idx < static_cast<uint64_t>(sess->unique_idx.size())) {
        return emit(-1);
    }
    if (!sess->fsync_dst()) {
        sess->failed = true; sess->close_handles(); sess->unlink_tmp();
        return emit(-4);
    }
    sess->close_handles();
    sess->finished = true;
    if (out_new_offsets) {
        for (uint32_t i = 0u; i < sess->num_entries; ++i) {
            out_new_offsets[i] = sess->u_new_off[static_cast<size_t>(sess->entry_unique_slot[i])];
        }
    }
    stats.new_slab_bytes = sess->tmp_write_offset;
    stats.reclaimed_bytes = (sess->old_slab_bytes > sess->tmp_write_offset)
        ? (sess->old_slab_bytes - sess->tmp_write_offset) : 0ull;
    return emit(0);
}

NEXUS_API void nexus_vault_compact_session_close(
    NexusVaultCompactSession* sess
) {
    if (!sess) return;
    sess->closed = true;
    sess->close_handles();
    if (!sess->finished) {
        sess->unlink_tmp();
    }
    delete sess;
}

// ============================================================================
// PrefixSlotVault (NXPS4200): ROI-Gated State Codec & RFC 7693 BLAKE2b-128
// ============================================================================
static_assert(sizeof(NexusPrefixSlotHeader) == 144u, "NexusPrefixSlotHeader must be exactly 144 bytes");

namespace {

inline void b2b_g(uint64_t v[16], int a, int b, int c, int d, uint64_t x, uint64_t y) noexcept {
    v[a] = v[a] + v[b] + x;
    v[d] = std::rotr(v[d] ^ v[a], 32);
    v[c] = v[c] + v[d];
    v[b] = std::rotr(v[b] ^ v[c], 24);
    v[a] = v[a] + v[b] + y;
    v[d] = std::rotr(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = std::rotr(v[b] ^ v[c], 63);
}

struct Blake2b128Ctx {
    static constexpr uint64_t kIV[8] = {
        0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull,
        0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
        0x510e527fade682d1ull, 0x9b05688c2b3e6c1full,
        0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull
    };
    uint64_t h[8];
    uint64_t t0 = 0ull;
    uint64_t t1 = 0ull;
    uint8_t  buf[128];
    size_t   buflen = 0u;

    void init() noexcept {
        for (int i = 0; i < 8; ++i) h[i] = kIV[i];
        h[0] ^= 0x01010000ull ^ 16ull;  // unkeyed, fanout=1, depth=1, digest_size=16
        t0 = 0ull;
        t1 = 0ull;
        buflen = 0u;
    }

    void compress(const uint8_t block[128], bool last) noexcept {
        static constexpr uint8_t kSigma[12][16] = {
            {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
            { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 },
            { 11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4 },
            {  7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8 },
            {  9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13 },
            {  2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9 },
            { 12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11 },
            { 13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10 },
            {  6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5 },
            { 10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0 },
            {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
            { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 }
        };
        uint64_t m[16];
        for (int i = 0; i < 16; ++i) m[i] = read_u64_le(block + i * 8);
        uint64_t v[16];
        for (int i = 0; i < 8; ++i) {
            v[i] = h[i];
            v[i + 8] = kIV[i];
        }
        v[12] ^= t0;
        v[13] ^= t1;
        if (last) v[14] = ~v[14];
        for (int r = 0; r < 12; ++r) {
            const uint8_t* const s = kSigma[r];
            b2b_g(v, 0, 4,  8, 12, m[s[ 0]], m[s[ 1]]);
            b2b_g(v, 1, 5,  9, 13, m[s[ 2]], m[s[ 3]]);
            b2b_g(v, 2, 6, 10, 14, m[s[ 4]], m[s[ 5]]);
            b2b_g(v, 3, 7, 11, 15, m[s[ 6]], m[s[ 7]]);
            b2b_g(v, 0, 5, 10, 15, m[s[ 8]], m[s[ 9]]);
            b2b_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            b2b_g(v, 2, 7,  8, 13, m[s[12]], m[s[13]]);
            b2b_g(v, 3, 4,  9, 14, m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    }

    void inc_counter(uint64_t inc) noexcept {
        t0 += inc;
        if (t0 < inc) t1 += 1ull;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        while (len > 0u) {
            if (buflen == 128u) {
                inc_counter(128ull);
                compress(buf, false);
                buflen = 0u;
            }
            const size_t take = std::min<size_t>(128u - buflen, len);
            std::memcpy(buf + buflen, data, take);
            buflen += take;
            data += take;
            len -= take;
        }
    }

    void finalize(uint8_t out16[16]) noexcept {
        inc_counter(static_cast<uint64_t>(buflen));
        if (buflen < 128u) std::memset(buf + buflen, 0, 128u - buflen);
        compress(buf, true);
        write_u64_le_ptr(out16, h[0]);
        write_u64_le_ptr(out16 + 8, h[1]);
    }
};

}  // namespace

NEXUS_API int64_t nexus_prefix_slot_encode_state(
    const uint8_t* src,
    uint64_t src_bytes,
    uint32_t min_gain_pct,
    uint32_t allow_nxar_v9,
    uint8_t* dst,
    uint64_t dst_cap,
    uint8_t* out_codec_id,
    uint32_t* out_raw_crc32
) {
    if (out_codec_id) *out_codec_id = static_cast<uint8_t>(NEXUS_PS_CODEC_RAW);
    if (out_raw_crc32) *out_raw_crc32 = 0u;
    if (!dst || (src_bytes > 0u && !src)) return -1;

    const uint32_t raw_crc = (src_bytes > 0u) ? crc32_ieee_parallel(src, src_bytes) : 0u;
    if (out_raw_crc32) *out_raw_crc32 = raw_crc;
    if (src_bytes == 0u) return 0;

    const uint32_t eff_min_gain = (min_gain_pct > 100u) ? 100u : min_gain_pct;
    uint8_t best_codec = static_cast<uint8_t>(NEXUS_PS_CODEC_RAW);
    uint64_t best_len = src_bytes;
    const uint8_t* best_ptr = src;

    auto meets_gain = [&](uint64_t cand_len) noexcept -> bool {
        if (cand_len == 0u || cand_len >= src_bytes) return false;
        if (eff_min_gain == 0u) return true;
        return (src_bytes - cand_len) * 100ull >= static_cast<uint64_t>(eff_min_gain) * src_bytes;
    };

    const bool can_try_comp = (src_bytes >= 256u) && ((src_bytes & 1u) == 0u) && (src_bytes <= (256ull << 20));
    if (can_try_comp) {
        const uint64_t cand_cap = src_bytes + 1024ull;
        uint8_t* const c1 = g_tls_scratch.ps_cand1.ensure(static_cast<size_t>(cand_cap));
        if (c1) {
            uint64_t st_len = 0u;
            const int64_t st_rc = nexus_state_compress_fast(
                src, src_bytes, c1, cand_cap, eff_min_gain, &st_len);
            if (st_rc > 0 && st_len > 0u && st_len < best_len && meets_gain(st_len)) {
                best_codec = static_cast<uint8_t>(NEXUS_PS_CODEC_NXST3301);
                best_len = st_len;
                best_ptr = c1;
            }
        }
        if (allow_nxar_v9 != 0u && src_bytes >= 2048u) {
            uint8_t* const c2 = g_tls_scratch.ps_cand2.ensure(static_cast<size_t>(cand_cap));
            if (c2) {
                const int64_t v9_rc = nexus_rans_lohi_encode_bf16_ex(
                    reinterpret_cast<const uint16_t*>(src),
                    src_bytes >> 1,
                    c2,
                    cand_cap,
                    NEXUS_NXAR_ENC_FORCE_V9 | NEXUS_NXAR_ENC_FAST_HIST);
                if (v9_rc > 0) {
                    const uint64_t v9_len = static_cast<uint64_t>(v9_rc);
                    if (v9_len < best_len && meets_gain(v9_len)) {
                        best_codec = static_cast<uint8_t>(NEXUS_PS_CODEC_NXAR_V9);
                        best_len = v9_len;
                        best_ptr = c2;
                    }
                }
            }
        }
    }

    if (dst_cap < best_len) return -3;
    std::memcpy(dst, best_ptr, static_cast<size_t>(best_len));
    if (out_codec_id) *out_codec_id = best_codec;
    return static_cast<int64_t>(best_len);
}

NEXUS_API int32_t nexus_prefix_slot_decode_state(
    const uint8_t* src,
    uint64_t src_bytes,
    uint8_t codec_id,
    uint32_t expected_raw_crc32,
    int32_t verify_crc,
    uint8_t* dst,
    uint64_t dst_cap,
    uint64_t* out_bytes
) {
    if (out_bytes) *out_bytes = 0u;
    if (!dst || (src_bytes > 0u && !src)) return -1;

    if (codec_id == NEXUS_PS_CODEC_RAW) {
        if (src_bytes > dst_cap) return -3;
        if (src_bytes > 0u) {
            if (verify_crc != 0) {
                if (memcpy_crc32_ieee_parallel(dst, src, src_bytes) != expected_raw_crc32) return -2;
            } else {
                std::memcpy(dst, src, static_cast<size_t>(src_bytes));
            }
        } else if (verify_crc != 0 && expected_raw_crc32 != 0u) {
            return -2;
        }
        if (out_bytes) *out_bytes = src_bytes;
        return 0;
    }

    if (codec_id == NEXUS_PS_CODEC_NXST3301) {
        if (src_bytes < kStHeaderBytes || std::memcmp(src, "NXST3301", 8u) != 0) return -2;
        uint64_t got_bytes = 0u;
        const int32_t rc = nexus_state_decompress_fast(src, src_bytes, dst, dst_cap, &got_bytes, verify_crc);
        if (rc == -3) return -3;
        if (rc != 0) return -2;
        if (verify_crc != 0) {
            const uint32_t got_crc = (got_bytes > 0u) ? crc32_ieee_parallel(dst, got_bytes) : 0u;
            if (got_crc != expected_raw_crc32) return -2;
        }
        if (out_bytes) *out_bytes = got_bytes;
        return 0;
    }

    if (codec_id == NEXUS_PS_CODEC_NXAR_V9) {
        if (src_bytes < 29u || std::memcmp(src, "NXAR", 4u) != 0) return -2;
        const uint64_t count = read_u64_le(src + 4u);
        if (count > dst_cap / 2ull) return -3;
        uint64_t got_elems = 0u;
        const int32_t rc = nexus_rans_lohi_decode_bf16_ex(
            src, src_bytes,
            reinterpret_cast<uint16_t*>(dst),
            dst_cap >> 1,
            &got_elems,
            verify_crc,
            /*single_thread=*/0);
        if (rc != 0) return -2;
        const uint64_t out_len = got_elems * 2ull;
        if (out_len > dst_cap) return -3;
        if (verify_crc != 0) {
            const uint32_t got_crc = (out_len > 0u) ? crc32_ieee_parallel(dst, out_len) : 0u;
            if (got_crc != expected_raw_crc32) return -2;
        }
        if (out_bytes) *out_bytes = out_len;
        return 0;
    }

    return -2;
}

NEXUS_API int32_t nexus_prefix_chain_blake2b128(
    const uint8_t root_hash[16],
    const int64_t* token_ids,
    uint64_t num_tokens,
    uint32_t page_size,
    uint8_t* out_block_hashes_16b,
    uint32_t* out_num_blocks
) {
    if (!root_hash || !out_num_blocks || page_size == 0u) return -1;
    if (num_tokens == 0u) {
        *out_num_blocks = 0u;
        return 0;
    }
    if (!token_ids || !out_block_hashes_16b) return -1;
    const uint64_t n_blocks64 = (num_tokens + static_cast<uint64_t>(page_size) - 1ull) / static_cast<uint64_t>(page_size);
    if (n_blocks64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return -1;

    uint8_t prev[16];
    std::memcpy(prev, root_hash, 16u);
    uint8_t len_le[4];
    uint8_t tok_le[8];
    const uint32_t n_blocks = static_cast<uint32_t>(n_blocks64);

    for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
        const uint64_t off = static_cast<uint64_t>(bi) * static_cast<uint64_t>(page_size);
        const uint32_t clen = static_cast<uint32_t>(std::min<uint64_t>(page_size, num_tokens - off));
        Blake2b128Ctx ctx;
        ctx.init();
        ctx.update(prev, 16u);
        write_u32_le_ptr(len_le, clen);
        ctx.update(len_le, 4u);
        for (uint32_t j = 0u; j < clen; ++j) {
            write_u64_le_ptr(tok_le, static_cast<uint64_t>(token_ids[off + j]));
            ctx.update(tok_le, 8u);
        }
        uint8_t* const out_h = out_block_hashes_16b + static_cast<size_t>(bi) * 16u;
        ctx.finalize(out_h);
        std::memcpy(prev, out_h, 16u);
    }
    *out_num_blocks = n_blocks;
    return 0;
}

}  // extern "C"

// ============================================================================
// NEXUS v48.0: NXAR-Q Lossless Quantized Weight Codec ("NXAQ3101")
//   Header (32 B):
//     "NXAQ3101" (8B) | qtype (1B) | flags (1B) | d_hi_codec (1B) | q_codec (1B)
//     q2_codec (1B)   | rsv (3B)   | num_blocks (u32 LE) | body_len (u64 LE) | body_crc32 (u32 LE)
//   flags:
//     bit0 = d_hi uses zigzag delta(|d|)_hi (else direct d_hi)
//     bit1 = sign_bits stream present (signed Q4_0 only when bit0 is set)
//   stream codec IDs:
//     0 = RAW, 1 = tANS-10b 8-lane (generic), 2 = rANS16
//   Per-tile payload (tile size = 4,096 blocks, except trailing partial tile):
//     u32 tile_len_0, ... concatenated for all tiles; each tile carries:
//       u8 t_d_hi_c | u8 t_q_c | u8 t_q2_c | u8 t_flags
//       u32 l_d_hi  | u32 l_sign | u32 l_q | u32 l_q2
//       d_hi | sign | d_lo (always RAW, B bytes) | q | q2
//   Returns >0 compressed bytes, 0 = RAW_BYPASS (0 B bloat), <0 = error.
// ============================================================================
namespace {

constexpr uint32_t kNxaqHdrBytes = 32u;
constexpr uint32_t kNxaqTileBlocks = 4096u;
constexpr uint8_t  kNxaqCodecRaw = 0u;
constexpr uint8_t  kNxaqCodecTans10 = 1u;
constexpr uint8_t  kNxaqCodecRans16 = 2u;
constexpr uint8_t  kNxaqFlagDelta = 1u << 0;
constexpr uint8_t  kNxaqFlagSign  = 1u << 1;

inline uint32_t nxaq_block_size(int32_t qtype) noexcept {
    switch (qtype) {
        case 2:  return 18u;  // Q4_0
        case 8:  return 34u;  // Q8_0
        case 40: return 18u;  // NXQ4_H
        case 41: return 10u;  // NXQ2_H
        case 43: return 10u;  // NXQ2_E8
        default: return 0u;
    }
}

inline uint8_t nxaq_zigzag_u8(int8_t v) noexcept {
    const uint8_t u = static_cast<uint8_t>(v);
    return static_cast<uint8_t>((u << 1) ^ static_cast<uint8_t>(v >> 7));
}

inline int8_t nxaq_unzigzag_u8(uint8_t z) noexcept {
    return static_cast<int8_t>((z >> 1) ^ static_cast<uint8_t>(0u - (z & 1u)));
}

inline bool nxaq_tans10_decode_bytes(
    const uint8_t* src, uint64_t src_len, uint8_t* dst, uint64_t count
) noexcept {
    if (count == 0u) return src_len == 0u;
    if (!src || !dst || src_len < 50u) return false;
    TansDecTableV7 tbl;
    uint64_t off = 0u;
    if (!tans_read_sparse_table_v7(src, src_len, off, tbl)) return false;
    if (src_len - off < 48u) return false;
    uint16_t init_st[8];
    uint32_t lane_len[8];
    for (int l = 0; l < 8; ++l) {
        init_st[l] = static_cast<uint16_t>(src[off] | (uint16_t(src[off + 1u]) << 8));
        off += 2u;
        if (init_st[l] >= kTansL || (tbl.is_const != 0u && init_st[l] != 0u)) return false;
    }
    uint64_t sum_l = 0ull;
    for (int l = 0; l < 8; ++l) {
        lane_len[l] = read_u32_le(src + off); off += 4u;
        if (tbl.is_const != 0u ? (lane_len[l] != 0u) : (lane_len[l] == 0u)) return false;
        sum_l += lane_len[l];
    }
    if (sum_l != src_len - off) return false;
    if (tbl.is_const != 0u) {
        std::memset(dst, tbl.const_sym, static_cast<size_t>(count));
        return true;
    }
    const uint8_t* start[8];
    uint64_t rem_bits[8];
    uint32_t st[8];
    const uint8_t* cur = src + off;
    for (int l = 0; l < 8; ++l) {
        start[l] = cur;
        const uint8_t* end = cur + lane_len[l];
        cur = end;
        if (end[-1] == 0u) return false;
        const uint32_t lead = static_cast<uint32_t>(std::countl_zero(static_cast<uint32_t>(end[-1])) - 24) + 1u;
        rem_bits[l] = static_cast<uint64_t>(lane_len[l]) * 8ull - static_cast<uint64_t>(lead);
        st[l] = init_st[l];
    }
    const uint32_t* const lut = tbl.lut;
    for (uint64_t idx = 0u; idx < count; ++idx) {
        const uint32_t l = static_cast<uint32_t>(idx & 7u);
        const uint32_t entry = lut[st[l]];
        const uint32_t nb = (entry >> 8) & 0xFu;
        if (nb > rem_bits[l]) return false;
        const uint64_t new_rem = rem_bits[l] - nb;
        uint32_t bits = 0u;
        if (nb > 0u) {
            const uint64_t byte_lo = new_rem >> 3;
            const uint32_t bit_sh = static_cast<uint32_t>(new_rem & 7u);
            const uint64_t avail = static_cast<uint64_t>(lane_len[l]) - byte_lo;
            uint32_t chunk = start[l][byte_lo];
            if (avail > 1u) chunk |= static_cast<uint32_t>(start[l][byte_lo + 1u]) << 8;
            if (avail > 2u) chunk |= static_cast<uint32_t>(start[l][byte_lo + 2u]) << 16;
            bits = (chunk >> bit_sh) & kMask10[nb];
        }
        rem_bits[l] = new_rem;
        st[l] = (entry >> 16) + bits;
        dst[idx] = static_cast<uint8_t>(entry & 0xFFu);
    }
    for (int l = 0; l < 8; ++l) {
        if (rem_bits[l] != 0u || st[l] != 0u) return false;
    }
    return true;
}

inline uint64_t nxaq_tans10_encode_bytes(
    const uint8_t* src, uint64_t n, uint8_t* dst, uint64_t dst_cap, uint8_t* lane_tmp, uint64_t lcap
) noexcept {
    if (n < 64u || !src || !dst || !lane_tmp) return 0u;
    uint64_t counts[256] = {};
    for (uint64_t i = 0u; i < n; ++i) counts[src[i]] += 1u;
    uint32_t nnz = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) if (counts[s] > 0u) ++nnz;
    if (nnz == 0u || nnz > kTansMaxNnz) return 0u;
    TansEncTableV7 tbl;
    tans_normalize_counts_10b(counts, tbl.freq);
    tans_build_enc_v7(tbl);
    uint8_t hdr[776];
    const size_t hlen = rans_write_sparse_table_buf(hdr, sizeof(hdr), tbl.freq);
    if (hlen == 0u || hlen + 48u >= dst_cap || hlen + 48u >= n) return 0u;
    uint16_t st8[8] = {};
    uint32_t len8[8] = {};
    uint8_t* ptr8[8] = {};
    if (!tans10_v8_encode_8lanes(src, n, tbl, lane_tmp, lcap, st8, len8, ptr8)) return 0u;
    uint64_t esum = 0ull;
    for (int l = 0; l < 8; ++l) esum += len8[l];
    const uint64_t tot = static_cast<uint64_t>(hlen) + 48ull + esum;
    if (tot >= n || tot > dst_cap) return 0u;
    uint64_t pos = 0ull;
    std::memcpy(dst + pos, hdr, hlen); pos += hlen;
    for (int l = 0; l < 8; ++l) {
        dst[pos++] = static_cast<uint8_t>(st8[l] & 0xFFu);
        dst[pos++] = static_cast<uint8_t>((st8[l] >> 8) & 0xFFu);
    }
    for (int l = 0; l < 8; ++l) { write_u32_le_ptr(dst + pos, len8[l]); pos += 4u; }
    for (int l = 0; l < 8; ++l) {
        if (len8[l] > 0u) { std::memcpy(dst + pos, ptr8[l], len8[l]); pos += len8[l]; }
    }
    return tot;
}

inline uint8_t nxaq_encode_stream_best(
    const uint8_t* src, uint64_t n, uint64_t gate_bytes,
    bool try_tans, bool try_rans,
    std::vector<uint8_t>& out_buf,
    std::vector<uint8_t>& tmp_tans,
    std::vector<uint8_t>& tmp_rans,
    std::vector<uint8_t>& lane_buf,
    std::vector<uint16_t>& r16_scr
) {
    uint64_t best_len = gate_bytes;
    uint8_t best_codec = kNxaqCodecRaw;
    if (try_tans && n >= 64u) {
        const uint64_t lcap = ((n + 7u) / 8u) * 2ull + 16ull;
        if (lane_buf.size() < 8ull * lcap) lane_buf.resize(static_cast<size_t>(8ull * lcap));
        if (tmp_tans.size() < n) tmp_tans.resize(static_cast<size_t>(n));
        const uint64_t tl = nxaq_tans10_encode_bytes(src, n, tmp_tans.data(), n, lane_buf.data(), lcap);
        if (tl > 0u && tl < best_len) {
            best_len = tl;
            best_codec = kNxaqCodecTans10;
        }
    }
    if (try_rans && n >= 64u) {
        if (r16_scr.size() < n + 64u) r16_scr.resize(static_cast<size_t>(n + 64u));
        if (tmp_rans.size() < n) tmp_rans.resize(static_cast<size_t>(n));
        const uint64_t rl = compact_rans16_encode_stream(src, n, tmp_rans.data(), n, r16_scr.data(), r16_scr.size());
        if (rl > 0u && rl < best_len) {
            best_len = rl;
            best_codec = kNxaqCodecRans16;
        }
    }
    if (best_codec == kNxaqCodecTans10) {
        out_buf.assign(tmp_tans.begin(), tmp_tans.begin() + static_cast<ptrdiff_t>(best_len));
    } else if (best_codec == kNxaqCodecRans16) {
        out_buf.assign(tmp_rans.begin(), tmp_rans.begin() + static_cast<ptrdiff_t>(best_len));
    }
    return best_codec;
}

inline bool nxaq_decode_stream(
    uint8_t codec, const uint8_t* src, uint64_t src_len, uint8_t* dst, uint64_t count
) noexcept {
    if (codec == kNxaqCodecRaw) {
        if (src_len != count) return false;
        if (count > 0u) std::memcpy(dst, src, static_cast<size_t>(count));
        return true;
    }
    if (codec == kNxaqCodecTans10) return nxaq_tans10_decode_bytes(src, src_len, dst, count);
    if (codec == kNxaqCodecRans16) return compact_rans16_decode_stream(src, src_len, dst, count);
    return false;
}

// ============================================================================
// Native SuperCluster ActivationWireCodec ("NXAC", 24B hdr + payload + 16B BLAKE2b-128 MAC)
//   Byte-compatible with nexus/cloud/supercluster.py
// ============================================================================
constexpr uint32_t kNxacHdrBytes = 24u;
constexpr uint32_t kNxacTagBytes = 16u;
constexpr uint8_t  kNxacVersion = 1u;
constexpr uint16_t kNxacFlagWas1D = 1u << 0;
constexpr uint16_t kNxacFlagDeltaKf = 1u << 1;
constexpr float    kNxacInvSqrt32 = 0.17677669529663688f;
constexpr uint64_t kNxacSignSeed = 0x4E58514841443332ull;

static constexpr int8_t kNxacNxq4LutI8[16] = {
    -104, -79, -62, -48, -36, -25, -15, -5, 5, 15, 25, 36, 48, 62, 79, 104
};
static constexpr float kNxacNxq4InvScale = 1.0f / 38.2f;

struct Blake2b128KeyedCtx {
    static constexpr uint64_t kIV[8] = {
        0x6a09e667f3bcc908ull, 0xbb67ae8584caa73bull,
        0x3c6ef372fe94f82bull, 0xa54ff53a5f1d36f1ull,
        0x510e527fade682d1ull, 0x9b05688c2b3e6c1full,
        0x1f83d9abfb41bd6bull, 0x5be0cd19137e2179ull
    };
    uint64_t h[8]{};
    uint64_t t0 = 0ull, t1 = 0ull;
    uint8_t buf[128]{};
    size_t buflen = 0u;

    void init_keyed(const uint8_t* key, size_t key_len) noexcept {
        for (int i = 0; i < 8; ++i) h[i] = kIV[i];
        h[0] ^= 0x01010000ull ^ (static_cast<uint64_t>(key_len) << 8) ^ 16ull;
        t0 = 0ull; t1 = 0ull; buflen = 0u;
        if (key_len > 0u) {
            std::memset(buf, 0, 128u);
            std::memcpy(buf, key, std::min<size_t>(key_len, 64u));
            buflen = 128u;
        }
    }
    void compress(const uint8_t block[128], bool last) noexcept {
        static constexpr uint8_t kSigma[12][16] = {
            {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
            { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 },
            { 11,  8, 12,  0,  5,  2, 15, 13, 10, 14,  3,  6,  7,  1,  9,  4 },
            {  7,  9,  3,  1, 13, 12, 11, 14,  2,  6,  5, 10,  4,  0, 15,  8 },
            {  9,  0,  5,  7,  2,  4, 10, 15, 14,  1, 11, 12,  6,  8,  3, 13 },
            {  2, 12,  6, 10,  0, 11,  8,  3,  4, 13,  7,  5, 15, 14,  1,  9 },
            { 12,  5,  1, 15, 14, 13,  4, 10,  0,  7,  6,  3,  9,  2,  8, 11 },
            { 13, 11,  7, 14, 12,  1,  3,  9,  5,  0, 15,  4,  8,  6,  2, 10 },
            {  6, 15, 14,  9, 11,  3,  0,  8, 12,  2, 13,  7,  1,  4, 10,  5 },
            { 10,  2,  8,  4,  7,  6,  1,  5, 15, 11,  9, 14,  3, 12, 13,  0 },
            {  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15 },
            { 14, 10,  4,  8,  9, 15, 13,  6,  1, 12,  0,  2, 11,  7,  5,  3 }
        };
        uint64_t m[16], v[16];
        for (int i = 0; i < 16; ++i) m[i] = read_u64_le(block + i * 8);
        for (int i = 0; i < 8; ++i) { v[i] = h[i]; v[i + 8] = kIV[i]; }
        v[12] ^= t0; v[13] ^= t1;
        if (last) v[14] = ~v[14];
        for (int r = 0; r < 12; ++r) {
            const uint8_t* const s = kSigma[r];
            b2b_g(v, 0, 4,  8, 12, m[s[ 0]], m[s[ 1]]);
            b2b_g(v, 1, 5,  9, 13, m[s[ 2]], m[s[ 3]]);
            b2b_g(v, 2, 6, 10, 14, m[s[ 4]], m[s[ 5]]);
            b2b_g(v, 3, 7, 11, 15, m[s[ 6]], m[s[ 7]]);
            b2b_g(v, 0, 5, 10, 15, m[s[ 8]], m[s[ 9]]);
            b2b_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            b2b_g(v, 2, 7,  8, 13, m[s[12]], m[s[13]]);
            b2b_g(v, 3, 4,  9, 14, m[s[14]], m[s[15]]);
        }
        for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
    }
    void inc(uint64_t d) noexcept { t0 += d; if (t0 < d) ++t1; }
    void update(const uint8_t* data, size_t len) noexcept {
        while (len > 0u) {
            if (buflen == 128u) { inc(128ull); compress(buf, false); buflen = 0u; }
            const size_t take = std::min<size_t>(128u - buflen, len);
            std::memcpy(buf + buflen, data, take);
            buflen += take; data += take; len -= take;
        }
    }
    void finalize(uint8_t out16[16]) noexcept {
        inc(static_cast<uint64_t>(buflen));
        if (buflen < 128u) std::memset(buf + buflen, 0, 128u - buflen);
        compress(buf, true);
        write_u64_le_ptr(out16, h[0]);
        write_u64_le_ptr(out16 + 8, h[1]);
    }
};

inline void nxac_default_key32(uint8_t out_key[32]) noexcept {
    static const uint8_t kSeed[] = "nexus.cloud.supercluster.nxac.v1";
    Blake2b128KeyedCtx ctx;
    for (int i = 0; i < 8; ++i) ctx.h[i] = Blake2b128KeyedCtx::kIV[i];
    ctx.h[0] ^= 0x01010000ull ^ 32ull;
    ctx.update(kSeed, sizeof(kSeed) - 1u);
    ctx.inc(static_cast<uint64_t>(ctx.buflen));
    if (ctx.buflen < 128u) std::memset(ctx.buf + ctx.buflen, 0, 128u - ctx.buflen);
    ctx.compress(ctx.buf, true);
    for (int i = 0; i < 4; ++i) write_u64_le_ptr(out_key + i * 8, ctx.h[i]);
}

inline void nxac_compute_mac(const uint8_t* data, size_t len, const uint8_t* key32_or_null, uint8_t out16[16]) noexcept {
    uint8_t def_k[32];
    const uint8_t* kptr = key32_or_null;
    if (!kptr) { nxac_default_key32(def_k); kptr = def_k; }
    Blake2b128KeyedCtx ctx;
    ctx.init_keyed(kptr, 32u);
    ctx.update(data, len);
    ctx.finalize(out16);
}

inline bool nxac_ct_eq16(const uint8_t a[16], const uint8_t b[16]) noexcept {
    uint8_t d = 0u;
    for (int i = 0; i < 16; ++i) d |= static_cast<uint8_t>(a[i] ^ b[i]);
    return d == 0u;
}

inline uint16_t nxac_f32_to_f16_rne(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4u);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x47800000u) {
        if (abs_u > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u | ((abs_u >> 13) & 0x01FFu));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return static_cast<uint16_t>(sign);
        const uint32_t sh = 125u - (abs_u >> 23);
        uint32_t m = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t rb = 1u << (sh - 1u);
        const uint32_t rem = m & ((1u << sh) - 1u);
        m >>= sh;
        if (rem > rb || (rem == rb && (m & 1u))) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    const uint32_t exp = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = (abs_u >> 13) & 0x03FFu;
    const uint32_t rem = abs_u & 0x00001FFFu;
    uint32_t h = sign | exp | mant;
    if (rem > 0x00001000u || (rem == 0x00001000u && (mant & 1u))) ++h;
    return static_cast<uint16_t>(h);
}

inline float nxac_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) bits = sign << 31;
        else {
            uint32_t e = 127u - 14u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
            bits = (sign << 31) | (e << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = (sign << 31) | 0x7F800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4u);
    return f;
}

inline uint16_t nxac_f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float nxac_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4u);
    return f;
}

inline const uint32_t* nxac_rademacher_sign_bits(uint32_t n) noexcept {
    thread_local uint32_t tl_n = 0u;
    thread_local std::vector<uint32_t> tl_bits;
    if (tl_n != n || tl_bits.size() < n) {
        tl_bits.resize(n);
        for (uint32_t i = 0u; i < n; ++i) {
            uint64_t x = static_cast<uint64_t>(i) + 0x9E3779B97F4A7C15ull;
            x ^= kNxacSignSeed;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            x = x ^ (x >> 31);
            tl_bits[i] = (x & 1ull) ? 0x80000000u : 0u;
        }
        tl_n = n;
    }
    return tl_bits.data();
}

inline void nxac_xor_rademacher(const float* src, float* dst, uint32_t len, const uint32_t* sign_bits) noexcept {
    uint32_t i = 0u;
#if defined(NEXUS_NX_AVX2)
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    for (; i + 8u <= len; i += 8u) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m256i bad = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(v), exp_mask), exp_mask);
        const __m256 vf = _mm256_andnot_ps(_mm256_castsi256_ps(bad), v);
        const __m256 sb = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sign_bits + i)));
        _mm256_storeu_ps(dst + i, _mm256_xor_ps(vf, sb));
    }
#elif defined(NEXUS_NX_NEON)
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    for (; i + 4u <= len; i += 4u) {
        const uint32x4_t vu = vreinterpretq_u32_f32(vld1q_f32(src + i));
        const uint32x4_t bad = vceqq_u32(vandq_u32(vu, exp_mask), exp_mask);
        const uint32x4_t vf = vbicq_u32(vu, bad);
        const uint32x4_t sb = vld1q_u32(sign_bits + i);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(veorq_u32(vf, sb)));
    }
#endif
    for (; i < len; ++i) {
        uint32_t u = 0u;
        const float v = std::isfinite(src[i]) ? src[i] : 0.0f;
        std::memcpy(&u, &v, 4u);
        u ^= sign_bits[i];
        std::memcpy(&dst[i], &u, 4u);
    }
}

inline void nxac_fwht32_inplace(float* v) noexcept {
#if defined(NEXUS_NX_AVX2)
    __m256 v0 = _mm256_loadu_ps(v + 0u),  v1 = _mm256_loadu_ps(v + 8u);
    __m256 v2 = _mm256_loadu_ps(v + 16u), v3 = _mm256_loadu_ps(v + 24u);
    const __m256 s1 = _mm256_setr_ps(0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f, 0.0f, -0.0f);
    const __m256 s2 = _mm256_setr_ps(0.0f, 0.0f, -0.0f, -0.0f, 0.0f, 0.0f, -0.0f, -0.0f);
    const __m256 s4 = _mm256_setr_ps(0.0f, 0.0f, 0.0f, 0.0f, -0.0f, -0.0f, -0.0f, -0.0f);
    auto st124 = [&](__m256& r) noexcept {
        r = _mm256_add_ps(_mm256_xor_ps(r, s1), _mm256_permute_ps(r, 0xB1));
        r = _mm256_add_ps(_mm256_xor_ps(r, s2), _mm256_permute_ps(r, 0x4E));
        r = _mm256_add_ps(_mm256_xor_ps(r, s4), _mm256_permute2f128_ps(r, r, 0x01));
    };
    st124(v0); st124(v1); st124(v2); st124(v3);
    const __m256 a0 = _mm256_add_ps(v0, v1), b0 = _mm256_sub_ps(v0, v1);
    const __m256 a1 = _mm256_add_ps(v2, v3), b1 = _mm256_sub_ps(v2, v3);
    const __m256 sc = _mm256_set1_ps(kNxacInvSqrt32);
    _mm256_storeu_ps(v + 0u,  _mm256_mul_ps(_mm256_add_ps(a0, a1), sc));
    _mm256_storeu_ps(v + 8u,  _mm256_mul_ps(_mm256_add_ps(b0, b1), sc));
    _mm256_storeu_ps(v + 16u, _mm256_mul_ps(_mm256_sub_ps(a0, a1), sc));
    _mm256_storeu_ps(v + 24u, _mm256_mul_ps(_mm256_sub_ps(b0, b1), sc));
#elif defined(NEXUS_NX_NEON)
    float32x4_t v0 = vld1q_f32(v + 0u),  v1 = vld1q_f32(v + 4u);
    float32x4_t v2 = vld1q_f32(v + 8u),  v3 = vld1q_f32(v + 12u);
    float32x4_t v4 = vld1q_f32(v + 16u), v5 = vld1q_f32(v + 20u);
    float32x4_t v6 = vld1q_f32(v + 24u), v7 = vld1q_f32(v + 28u);
    static constexpr uint32_t kS1[4] = { 0u, 0x80000000u, 0u, 0x80000000u };
    static constexpr uint32_t kS2[4] = { 0u, 0u, 0x80000000u, 0x80000000u };
    const uint32x4_t s1 = vld1q_u32(kS1), s2 = vld1q_u32(kS2);
    auto st12 = [&](float32x4_t& r) noexcept {
        r = vaddq_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r), s1)), vrev64q_f32(r));
        r = vaddq_f32(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(r), s2)), vextq_f32(r, r, 2));
    };
    st12(v0); st12(v1); st12(v2); st12(v3); st12(v4); st12(v5); st12(v6); st12(v7);
    const float32x4_t a0 = vaddq_f32(v0, v1), a1 = vsubq_f32(v0, v1);
    const float32x4_t a2 = vaddq_f32(v2, v3), a3 = vsubq_f32(v2, v3);
    const float32x4_t a4 = vaddq_f32(v4, v5), a5 = vsubq_f32(v4, v5);
    const float32x4_t a6 = vaddq_f32(v6, v7), a7 = vsubq_f32(v6, v7);
    const float32x4_t b0 = vaddq_f32(a0, a2), b1 = vaddq_f32(a1, a3);
    const float32x4_t b2 = vsubq_f32(a0, a2), b3 = vsubq_f32(a1, a3);
    const float32x4_t b4 = vaddq_f32(a4, a6), b5 = vaddq_f32(a5, a7);
    const float32x4_t b6 = vsubq_f32(a4, a6), b7 = vsubq_f32(a5, a7);
    vst1q_f32(v + 0u,  vmulq_n_f32(vaddq_f32(b0, b4), kNxacInvSqrt32));
    vst1q_f32(v + 4u,  vmulq_n_f32(vaddq_f32(b1, b5), kNxacInvSqrt32));
    vst1q_f32(v + 8u,  vmulq_n_f32(vaddq_f32(b2, b6), kNxacInvSqrt32));
    vst1q_f32(v + 12u, vmulq_n_f32(vaddq_f32(b3, b7), kNxacInvSqrt32));
    vst1q_f32(v + 16u, vmulq_n_f32(vsubq_f32(b0, b4), kNxacInvSqrt32));
    vst1q_f32(v + 20u, vmulq_n_f32(vsubq_f32(b1, b5), kNxacInvSqrt32));
    vst1q_f32(v + 24u, vmulq_n_f32(vsubq_f32(b2, b6), kNxacInvSqrt32));
    vst1q_f32(v + 28u, vmulq_n_f32(vsubq_f32(b3, b7), kNxacInvSqrt32));
#else
    for (uint32_t h = 1u; h < 32u; h <<= 1u) {
        for (uint32_t i = 0u; i < 32u; i += (h << 1u)) {
            for (uint32_t j = 0u; j < h; ++j) {
                const float a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 32u; ++i) v[i] *= kNxacInvSqrt32;
#endif
}

inline uint32_t nxac_pack_nxq4_signed(const float* signed_blk, uint32_t n_blocks, uint8_t* out_q) noexcept {
    // Use nexus_nxq4_h_pack_f32 directly so pack matches native kernel verbatim
    const int32_t rc = nexus_nxq4_h_pack_f32(signed_blk, n_blocks, 32u, 1, out_q);
    return (rc == 0) ? (n_blocks * 18u) : 0u;
}

inline uint32_t nxac_pack_e8_signed(const float* signed_blk, uint32_t n_blocks, uint8_t* out_q) noexcept {
    const int32_t rc = nexus_nxq2_e8_pack_f32(signed_blk, n_blocks, 32u, 1, out_q);
    return (rc == 0) ? (n_blocks * 10u) : 0u;
}

}  // namespace

extern "C" {

NEXUS_API int64_t nexus_nxar_quant_encode(
    const uint8_t* src,
    uint64_t src_bytes,
    int32_t qtype,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint32_t enc_flags
) {
    (void)enc_flags;
    const uint32_t bsz = nxaq_block_size(qtype);
    if (bsz == 0u || (!src && src_bytes > 0u) || (src_bytes % bsz) != 0u) return -1;
    if (src_bytes == 0u) return 0;
    if (!out_buf || out_cap < kNxaqHdrBytes) return -1;

    const uint64_t num_blocks64 = src_bytes / bsz;
    if (num_blocks64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return -1;
    const uint32_t num_blocks = static_cast<uint32_t>(num_blocks64);
    const uint32_t num_tiles = static_cast<uint32_t>((static_cast<uint64_t>(num_blocks) + kNxaqTileBlocks - 1ull) / kNxaqTileBlocks);

    struct TileOut {
        std::vector<uint8_t> blob;
        uint8_t d_hi_c = 0u, q_c = 0u, q2_c = 0u, flags = 0u;
        bool raw_bypass = false;
    };
    std::vector<TileOut> tiles(num_tiles);
    std::atomic<bool> any_compressed{false};

    auto& pool = nexus::io::nexus_global_spin_pool();
    auto encode_tile = [&](uint32_t ti) {
        const uint32_t b0 = ti * kNxaqTileBlocks;
        const uint32_t B = std::min<uint32_t>(kNxaqTileBlocks, num_blocks - b0);
        const uint8_t* const tsrc = src + static_cast<uint64_t>(b0) * bsz;
        auto& sc = g_tls_scratch.nxaq;

        // SoA deinterleaving into thread-local reusable scratch (skip q_sym expansion until entropy check passes).
        const uint32_t sign_len = (qtype == 2) ? ((B + 7u) / 8u) : 0u;
        const uint32_t q_raw_bytes = (qtype == 8) ? (B * 32u) : ((qtype == 2 || qtype == 40) ? (B * 16u) : ((qtype == 41) ? (B * 8u) : (B * 4u)));
        sc.d_hi.resize(B);
        sc.d_lo.resize(B);
        sc.d_delta.resize(B);
        if (sign_len > 0u) {
            sc.sign_bytes.resize(sign_len);
            std::memset(sc.sign_bytes.data(), 0, sign_len);
        } else {
            sc.sign_bytes.clear();
        }
        sc.q_raw.resize(q_raw_bytes);
        if (qtype == 43) sc.q2_raw.resize(static_cast<size_t>(B) * 4u);

        uint16_t prev_abs_d = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint8_t* bp = tsrc + static_cast<uint64_t>(i) * bsz;
            const uint16_t d16 = static_cast<uint16_t>(bp[0] | (static_cast<uint16_t>(bp[1]) << 8));
            sc.d_lo[i] = bp[0];
            sc.d_hi[i] = bp[1];
            const uint16_t abs_d = static_cast<uint16_t>(d16 & 0x7FFFu);
            if (qtype == 2 && (d16 & 0x8000u) != 0u) sc.sign_bytes[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
            const int32_t diff = static_cast<int32_t>(abs_d) - static_cast<int32_t>(prev_abs_d);
            prev_abs_d = abs_d;
            const uint8_t diff_hi = static_cast<uint8_t>((static_cast<uint32_t>(diff) >> 8) & 0xFFu);
            sc.d_delta[i] = nxaq_zigzag_u8(static_cast<int8_t>(diff_hi));

            if (qtype == 2 || qtype == 40) {
                std::memcpy(sc.q_raw.data() + static_cast<size_t>(i) * 16u, bp + 2u, 16u);
            } else if (qtype == 41) {
                std::memcpy(sc.q_raw.data() + static_cast<size_t>(i) * 8u, bp + 2u, 8u);
            } else if (qtype == 8) {
                std::memcpy(sc.q_raw.data() + static_cast<size_t>(i) * 32u, bp + 2u, 32u);
            } else { // 43 = NXQ2_E8
                for (uint32_t e = 0u; e < 4u; ++e) {
                    sc.q_raw[static_cast<size_t>(i) * 4u + e] = bp[2u + 2u * e];
                    sc.q2_raw[static_cast<size_t>(i) * 4u + e] = bp[3u + 2u * e];
                }
            }
        }

        // Fast uniform-noise early exit BEFORE q_sym expansion and dual tANS/rANS16 racing.
        // d_hi + d_delta check avoids false exits on structured weights with skewed scales.
        const float d_ent_thr = (B >= 1024u) ? 7.80f : 7.15f;
        const bool is_uniform_noise = (B >= 64u) &&
            (fast_entropy_bytes(sc.q_raw.data(), sc.q_raw.size()) >= 7.80f) &&
            ((qtype != 43) || (fast_entropy_bytes(sc.q2_raw.data(), sc.q2_raw.size()) >= 7.80f)) &&
            (fast_entropy_bytes(sc.d_hi.data(), B) >= d_ent_thr) &&
            (fast_entropy_bytes(sc.d_delta.data(), B) >= d_ent_thr);
        if (is_uniform_noise) {
            TileOut& to = tiles[ti];
            to.d_hi_c = kNxaqCodecRaw; to.q_c = kNxaqCodecRaw; to.q2_c = kNxaqCodecRaw; to.flags = 0u;
            to.raw_bypass = true;
            return;
        }

        if (qtype == 2 || qtype == 40) {
            sc.q_sym.resize(static_cast<size_t>(B) * 32u);
            for (uint32_t i = 0u; i < B; ++i) {
                const uint8_t* qp = sc.q_raw.data() + static_cast<size_t>(i) * 16u;
                uint8_t* qs = sc.q_sym.data() + static_cast<size_t>(i) * 32u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t qv = qp[j];
                    qs[j] = static_cast<uint8_t>(qv & 0x0Fu);
                    qs[16u + j] = static_cast<uint8_t>(qv >> 4);
                }
            }
        } else if (qtype == 41) {
            sc.q_sym.resize(static_cast<size_t>(B) * 32u);
            for (uint32_t i = 0u; i < B; ++i) {
                const uint8_t* qp = sc.q_raw.data() + static_cast<size_t>(i) * 8u;
                uint8_t* qs = sc.q_sym.data() + static_cast<size_t>(i) * 32u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t qv = qp[j];
                    qs[j] = static_cast<uint8_t>(qv & 0x03u);
                    qs[8u + j] = static_cast<uint8_t>((qv >> 2) & 0x03u);
                    qs[16u + j] = static_cast<uint8_t>((qv >> 4) & 0x03u);
                    qs[24u + j] = static_cast<uint8_t>((qv >> 6) & 0x03u);
                }
            }
        }

        // Race direct d_hi vs zigzag order-preserving delta(|d|)_hi (+ sign bits only for signed Q4_0!)
        const uint8_t c_dir = nxaq_encode_stream_best(sc.d_hi.data(), B, B, true, true, sc.d_dir_enc, sc.tmp_t, sc.tmp_r, sc.lane_b, sc.r16_s);
        const uint64_t dir_cost = (c_dir == kNxaqCodecRaw) ? B : sc.d_dir_enc.size();

        const uint8_t c_del = nxaq_encode_stream_best(sc.d_delta.data(), B, B, true, true, sc.d_del_enc, sc.tmp_t, sc.tmp_r, sc.lane_b, sc.r16_s);
        uint64_t sign_cost = (qtype == 2) ? sc.sign_bytes.size() : 0u;
        const bool delta_sign = (qtype == 2);
        const uint64_t del_cost = ((c_del == kNxaqCodecRaw) ? B : sc.d_del_enc.size()) + sign_cost;

        uint8_t t_flags = 0u;
        uint8_t t_d_hi_c = c_dir;
        const uint8_t* d_ptr = (c_dir == kNxaqCodecRaw) ? sc.d_hi.data() : sc.d_dir_enc.data();
        uint32_t l_d = static_cast<uint32_t>((c_dir == kNxaqCodecRaw) ? B : sc.d_dir_enc.size());
        const uint8_t* s_ptr = nullptr;
        uint32_t l_s = 0u;
        if (del_cost < dir_cost) {
            t_flags |= kNxaqFlagDelta;
            t_d_hi_c = c_del;
            d_ptr = (c_del == kNxaqCodecRaw) ? sc.d_delta.data() : sc.d_del_enc.data();
            l_d = static_cast<uint32_t>((c_del == kNxaqCodecRaw) ? B : sc.d_del_enc.size());
            if (delta_sign) {
                t_flags |= kNxaqFlagSign;
                s_ptr = sc.sign_bytes.data();
                l_s = static_cast<uint32_t>(sc.sign_bytes.size());
            }
        }

        // Quant plane encoding with STRICT raw-size bloat gate!
        uint8_t t_q_c = kNxaqCodecRaw;
        uint8_t t_q2_c = kNxaqCodecRaw;
        if (qtype == 2 || qtype == 40) {
            // CRITICAL BLOAT GATE: gate < num_blocks * 16 (NOT * 32!)
            t_q_c = nxaq_encode_stream_best(sc.q_sym.data(), static_cast<uint64_t>(B) * 32u, static_cast<uint64_t>(B) * 16u,
                                            true, false, sc.q_enc, sc.tmp_t, sc.tmp_r, sc.lane_b, sc.r16_s);
        } else if (qtype == 41) {
            // CRITICAL BLOAT GATE: gate < num_blocks * 8 (NOT * 32!)
            t_q_c = nxaq_encode_stream_best(sc.q_sym.data(), static_cast<uint64_t>(B) * 32u, static_cast<uint64_t>(B) * 8u,
                                            true, false, sc.q_enc, sc.tmp_t, sc.tmp_r, sc.lane_b, sc.r16_s);
        } else if (qtype == 8) {
            if (fast_entropy_bytes(sc.q_raw.data(), sc.q_raw.size()) < 7.75f) {
                t_q_c = nxaq_encode_stream_best(sc.q_raw.data(), sc.q_raw.size(), static_cast<uint64_t>(B) * 32u,
                                                false, true, sc.q_enc, sc.tmp_t, sc.tmp_r, sc.lane_b, sc.r16_s);
            }
        } else { // 43 = NXQ2_E8
            if (fast_entropy_bytes(sc.q_raw.data(), sc.q_raw.size()) < 7.75f) {
                t_q_c = nxaq_encode_stream_best(sc.q_raw.data(), sc.q_raw.size(), static_cast<uint64_t>(B) * 4u,
                                                false, true, sc.q_enc, sc.tmp_t, sc.tmp_r, sc.lane_b, sc.r16_s);
            }
            if (fast_entropy_bytes(sc.q2_raw.data(), sc.q2_raw.size()) < 7.75f) {
                t_q2_c = nxaq_encode_stream_best(sc.q2_raw.data(), sc.q2_raw.size(), static_cast<uint64_t>(B) * 4u,
                                                 false, true, sc.q2_enc, sc.tmp_t, sc.tmp_r, sc.lane_b, sc.r16_s);
            }
        }

        if (t_d_hi_c != kNxaqCodecRaw || t_q_c != kNxaqCodecRaw || t_q2_c != kNxaqCodecRaw) {
            any_compressed.store(true, std::memory_order_relaxed);
        }

        const uint8_t* q_ptr = (t_q_c == kNxaqCodecRaw) ? sc.q_raw.data() : sc.q_enc.data();
        const uint32_t l_q = static_cast<uint32_t>((t_q_c == kNxaqCodecRaw) ? sc.q_raw.size() : sc.q_enc.size());
        const uint8_t* q2_ptr = (qtype == 43) ? ((t_q2_c == kNxaqCodecRaw) ? sc.q2_raw.data() : sc.q2_enc.data()) : nullptr;
        const uint32_t l_q2 = (qtype == 43) ? static_cast<uint32_t>((t_q2_c == kNxaqCodecRaw) ? sc.q2_raw.size() : sc.q2_enc.size()) : 0u;

        // Tile header (20B): d_hi_c(1), q_c(1), q2_c(1), flags(1), l_d(4), l_s(4), l_q(4), l_q2(4)
        const size_t tsz = 20u + l_d + l_s + B + l_q + l_q2;
        TileOut& to = tiles[ti];
        to.d_hi_c = t_d_hi_c; to.q_c = t_q_c; to.q2_c = t_q2_c; to.flags = t_flags;
        to.blob.resize(tsz);
        uint8_t* wp = to.blob.data();
        wp[0] = t_d_hi_c; wp[1] = t_q_c; wp[2] = t_q2_c; wp[3] = t_flags;
        write_u32_le_ptr(wp + 4u, l_d);
        write_u32_le_ptr(wp + 8u, l_s);
        write_u32_le_ptr(wp + 12u, l_q);
        write_u32_le_ptr(wp + 16u, l_q2);
        wp += 20u;
        std::memcpy(wp, d_ptr, l_d); wp += l_d;
        if (l_s > 0u) { std::memcpy(wp, s_ptr, l_s); wp += l_s; }
        std::memcpy(wp, sc.d_lo.data(), B); wp += B;
        if (l_q > 0u) { std::memcpy(wp, q_ptr, l_q); wp += l_q; }
        if (l_q2 > 0u) { std::memcpy(wp, q2_ptr, l_q2); }
    };

    if (num_tiles > 1u && pool.num_threads() > 1) {
        pool.parallel_for_min(num_tiles, 1u, [&](uint32_t tb, uint32_t te) {
            for (uint32_t ti = tb; ti < te; ++ti) encode_tile(ti);
        });
    } else {
        for (uint32_t ti = 0u; ti < num_tiles; ++ti) encode_tile(ti);
    }

    if (!any_compressed.load(std::memory_order_relaxed)) return 0;

    // Materialize any early-exited raw tiles if another tile in the same buffer compressed.
    for (uint32_t ti = 0u; ti < num_tiles; ++ti) {
        TileOut& to = tiles[ti];
        if (!to.raw_bypass) continue;
        const uint32_t b0 = ti * kNxaqTileBlocks;
        const uint32_t B = std::min<uint32_t>(kNxaqTileBlocks, num_blocks - b0);
        const uint8_t* const tsrc = src + static_cast<uint64_t>(b0) * bsz;
        const uint32_t q_raw_bytes = (qtype == 8) ? (B * 32u) : ((qtype == 2 || qtype == 40) ? (B * 16u) : ((qtype == 41) ? (B * 8u) : (B * 4u)));
        const uint32_t q2_raw_bytes = (qtype == 43) ? (B * 4u) : 0u;
        to.blob.resize(20u + static_cast<size_t>(B) * 2u + q_raw_bytes + q2_raw_bytes);
        uint8_t* wp = to.blob.data();
        wp[0] = kNxaqCodecRaw; wp[1] = kNxaqCodecRaw; wp[2] = kNxaqCodecRaw; wp[3] = 0u;
        write_u32_le_ptr(wp + 4u, B);
        write_u32_le_ptr(wp + 8u, 0u);
        write_u32_le_ptr(wp + 12u, q_raw_bytes);
        write_u32_le_ptr(wp + 16u, q2_raw_bytes);
        uint8_t* dh = wp + 20u;
        uint8_t* dl = dh + B;
        uint8_t* qr = dl + B;
        uint8_t* q2 = qr + q_raw_bytes;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint8_t* bp = tsrc + static_cast<uint64_t>(i) * bsz;
            dl[i] = bp[0];
            dh[i] = bp[1];
            if (qtype == 2 || qtype == 40) std::memcpy(qr + static_cast<size_t>(i) * 16u, bp + 2u, 16u);
            else if (qtype == 41) std::memcpy(qr + static_cast<size_t>(i) * 8u, bp + 2u, 8u);
            else if (qtype == 8) std::memcpy(qr + static_cast<size_t>(i) * 32u, bp + 2u, 32u);
            else {
                for (uint32_t e = 0u; e < 4u; ++e) {
                    qr[static_cast<size_t>(i) * 4u + e] = bp[2u + 2u * e];
                    q2[static_cast<size_t>(i) * 4u + e] = bp[3u + 2u * e];
                }
            }
        }
    }

    uint64_t body_len = 0ull;
    for (uint32_t ti = 0u; ti < num_tiles; ++ti) body_len += 4ull + tiles[ti].blob.size();
    const uint64_t total_bytes = kNxaqHdrBytes + body_len;
    // CRITICAL: zero-bloat guarantee -> return 0 (RAW_BYPASS) whenever >= src_bytes!
    if (total_bytes >= src_bytes) return 0;
    if (total_bytes > out_cap) return -2;

    uint8_t* wp = out_buf + kNxaqHdrBytes;
    for (uint32_t ti = 0u; ti < num_tiles; ++ti) {
        const uint32_t bl = static_cast<uint32_t>(tiles[ti].blob.size());
        write_u32_le_ptr(wp, bl); wp += 4u;
        std::memcpy(wp, tiles[ti].blob.data(), bl); wp += bl;
    }
    const uint32_t crc = nexus_crc32_ieee_update_fast(0u, out_buf + kNxaqHdrBytes, static_cast<size_t>(body_len));
    std::memcpy(out_buf, "NXAQ3101", 8u);
    out_buf[8] = static_cast<uint8_t>(qtype);
    out_buf[9] = tiles[0].flags;
    out_buf[10] = tiles[0].d_hi_c;
    out_buf[11] = tiles[0].q_c;
    out_buf[12] = tiles[0].q2_c;
    out_buf[13] = 0u; out_buf[14] = 0u; out_buf[15] = 0u;
    write_u32_le_ptr(out_buf + 16u, num_blocks);
    write_u64_le_ptr(out_buf + 20u, body_len);
    write_u32_le_ptr(out_buf + 28u, crc);
    return static_cast<int64_t>(total_bytes);
}

NEXUS_API int32_t nexus_nxar_quant_decode(
    const uint8_t* src,
    uint64_t src_bytes,
    int32_t expected_qtype,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint64_t* out_bytes,
    int32_t verify_crc
) {
    if (out_bytes) *out_bytes = 0u;
    if (!src || src_bytes < kNxaqHdrBytes || !out_buf) return -1;
    if (std::memcmp(src, "NXAQ3101", 8u) != 0) return -2;
    const int32_t qtype = static_cast<int32_t>(src[8]);
    const uint32_t bsz = nxaq_block_size(qtype);
    if (bsz == 0u || (expected_qtype >= 0 && qtype != expected_qtype)) return -2;
    const uint32_t num_blocks = read_u32_le(src + 16u);
    const uint64_t body_len = read_u64_le(src + 20u);
    const uint32_t exp_crc = read_u32_le(src + 28u);
    if (body_len != src_bytes - kNxaqHdrBytes) return -2;
    const uint64_t req_out = static_cast<uint64_t>(num_blocks) * bsz;
    if (req_out > out_cap) return -3;
    const uint8_t* const body = src + kNxaqHdrBytes;
    if (verify_crc != 0 && body_len > 0u) {
        if (nexus_crc32_ieee_update_fast(0u, body, static_cast<size_t>(body_len)) != exp_crc) return -4;
    }

    const uint32_t num_tiles = static_cast<uint32_t>((static_cast<uint64_t>(num_blocks) + kNxaqTileBlocks - 1ull) / kNxaqTileBlocks);
    std::vector<uint64_t> tile_offs(num_tiles, 0u);
    std::vector<uint32_t> tile_lens(num_tiles, 0u);
    uint64_t cur = 0u;
    for (uint32_t ti = 0u; ti < num_tiles; ++ti) {
        if (cur + 4u > body_len) return -2;
        const uint32_t tl = read_u32_le(body + cur);
        cur += 4u;
        if (tl < 20u || cur + tl > body_len) return -2;
        tile_offs[ti] = cur;
        tile_lens[ti] = tl;
        cur += tl;
    }
    if (cur != body_len) return -2;

    std::atomic<int32_t> err_rc{0};
    auto decode_tile = [&](uint32_t ti) {
        if (err_rc.load(std::memory_order_relaxed) != 0) return;
        const uint32_t b0 = ti * kNxaqTileBlocks;
        const uint32_t B = std::min<uint32_t>(kNxaqTileBlocks, num_blocks - b0);
        const uint8_t* tp = body + tile_offs[ti];
        const uint32_t tl = tile_lens[ti];
        const uint8_t t_d_hi_c = tp[0], t_q_c = tp[1], t_q2_c = tp[2], t_flags = tp[3];
        const uint32_t l_d = read_u32_le(tp + 4u);
        const uint32_t l_s = read_u32_le(tp + 8u);
        const uint32_t l_q = read_u32_le(tp + 12u);
        const uint32_t l_q2 = read_u32_le(tp + 16u);
        if (20ull + l_d + l_s + B + l_q + l_q2 != tl) { err_rc.store(-2, std::memory_order_relaxed); return; }
        const uint8_t* dp = tp + 20u;
        const uint8_t* sp = dp + l_d;
        const uint8_t* lp = sp + l_s;
        const uint8_t* qp = lp + B;
        const uint8_t* q2p = qp + l_q;

        auto& sc = g_tls_scratch.nxaq;
        sc.dec_d_hi.resize(B);
        if (!nxaq_decode_stream(t_d_hi_c, dp, l_d, sc.dec_d_hi.data(), B)) { err_rc.store(-2, std::memory_order_relaxed); return; }
        const bool is_delta = (t_flags & kNxaqFlagDelta) != 0u;
        const bool has_sign = (t_flags & kNxaqFlagSign) != 0u;
        if (has_sign && l_s != (B + 7u) / 8u) { err_rc.store(-2, std::memory_order_relaxed); return; }

        if (qtype == 2 || qtype == 40) {
            const uint64_t need_q = (t_q_c == kNxaqCodecRaw) ? (static_cast<uint64_t>(B) * 16u) : (static_cast<uint64_t>(B) * 32u);
            sc.dec_q.resize(static_cast<size_t>(need_q));
            if (!nxaq_decode_stream(t_q_c, qp, l_q, sc.dec_q.data(), need_q)) { err_rc.store(-2, std::memory_order_relaxed); return; }
        } else if (qtype == 41) {
            const uint64_t need_q = (t_q_c == kNxaqCodecRaw) ? (static_cast<uint64_t>(B) * 8u) : (static_cast<uint64_t>(B) * 32u);
            sc.dec_q.resize(static_cast<size_t>(need_q));
            if (!nxaq_decode_stream(t_q_c, qp, l_q, sc.dec_q.data(), need_q)) { err_rc.store(-2, std::memory_order_relaxed); return; }
        } else if (qtype == 8) {
            sc.dec_q.resize(static_cast<size_t>(B) * 32u);
            if (!nxaq_decode_stream(t_q_c, qp, l_q, sc.dec_q.data(), static_cast<uint64_t>(B) * 32u)) { err_rc.store(-2, std::memory_order_relaxed); return; }
        } else {
            sc.dec_q.resize(static_cast<size_t>(B) * 4u);
            sc.dec_q2.resize(static_cast<size_t>(B) * 4u);
            if (!nxaq_decode_stream(t_q_c, qp, l_q, sc.dec_q.data(), static_cast<uint64_t>(B) * 4u) ||
                !nxaq_decode_stream(t_q2_c, q2p, l_q2, sc.dec_q2.data(), static_cast<uint64_t>(B) * 4u)) {
                err_rc.store(-2, std::memory_order_relaxed); return;
            }
        }

        uint8_t* const dst_base = out_buf + static_cast<uint64_t>(b0) * bsz;
        uint16_t prev_abs_d = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            uint8_t* dst = dst_base + static_cast<uint64_t>(i) * bsz;
            uint8_t lo = lp[i];
            uint8_t hi = sc.dec_d_hi[i];
            if (is_delta) {
                const int8_t diff_hi = nxaq_unzigzag_u8(hi);
                const uint16_t diff_mag = static_cast<uint16_t>((static_cast<uint16_t>(static_cast<uint8_t>(diff_hi)) << 8));
                // Reconstruct exact abs_d using known low byte `lo` and carry from prev_abs_d
                const uint16_t diff_lo = static_cast<uint16_t>(lo) - static_cast<uint16_t>(prev_abs_d & 0xFFu);
                const uint16_t raw_diff = static_cast<uint16_t>(diff_mag | (diff_lo & 0xFFu));
                const uint16_t abs_d = static_cast<uint16_t>((prev_abs_d + raw_diff) & 0x7FFFu);
                prev_abs_d = abs_d;
                hi = static_cast<uint8_t>(abs_d >> 8);
                if (has_sign && ((sp[i >> 3] >> (i & 7u)) & 1u) != 0u) hi |= 0x80u;
            }
            dst[0] = lo;
            dst[1] = hi;
            if (qtype == 2 || qtype == 40) {
                if (t_q_c == kNxaqCodecRaw) {
                    std::memcpy(dst + 2u, sc.dec_q.data() + static_cast<size_t>(i) * 16u, 16u);
                } else {
                    const uint8_t* qs = sc.dec_q.data() + static_cast<size_t>(i) * 32u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        dst[2u + j] = static_cast<uint8_t>((qs[j] & 0x0Fu) | ((qs[16u + j] & 0x0Fu) << 4));
                    }
                }
            } else if (qtype == 41) {
                if (t_q_c == kNxaqCodecRaw) {
                    std::memcpy(dst + 2u, sc.dec_q.data() + static_cast<size_t>(i) * 8u, 8u);
                } else {
                    const uint8_t* qs = sc.dec_q.data() + static_cast<size_t>(i) * 32u;
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        dst[2u + j] = static_cast<uint8_t>(
                            (qs[j] & 3u) | ((qs[8u + j] & 3u) << 2) |
                            ((qs[16u + j] & 3u) << 4) | ((qs[24u + j] & 3u) << 6));
                    }
                }
            } else if (qtype == 8) {
                std::memcpy(dst + 2u, sc.dec_q.data() + static_cast<size_t>(i) * 32u, 32u);
            } else {
                for (uint32_t e = 0u; e < 4u; ++e) {
                    dst[2u + 2u * e] = sc.dec_q[static_cast<size_t>(i) * 4u + e];
                    dst[3u + 2u * e] = sc.dec_q2[static_cast<size_t>(i) * 4u + e];
                }
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (num_tiles > 1u && pool.num_threads() > 1) {
        pool.parallel_for_min(num_tiles, 1u, [&](uint32_t tb, uint32_t te) {
            for (uint32_t ti = tb; ti < te; ++ti) decode_tile(ti);
        });
    } else {
        for (uint32_t ti = 0u; ti < num_tiles; ++ti) decode_tile(ti);
    }
    if (err_rc.load(std::memory_order_relaxed) != 0) return err_rc.load(std::memory_order_relaxed);
    if (out_bytes) *out_bytes = req_out;
    return 0;
}

NEXUS_API int32_t nexus_wire_pack_f32(
    const float* x_f32,
    const float* prev_f32_or_null,
    uint32_t rows,
    uint32_t cols,
    uint32_t mode_id,
    float delta_rms_thresh,
    uint64_t seq_id,
    const uint8_t* key_32_or_null,
    uint8_t* out_buf,
    uint64_t out_cap,
    uint64_t* out_bytes,
    uint32_t* out_flags
) {
    if (out_bytes) *out_bytes = 0u;
    if (out_flags) *out_flags = 0u;
    if (mode_id > 6u || !out_buf) return -1;
    const uint64_t total_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    if (total_elems > 0u && !x_f32) return -1;

    uint16_t flags = 0u;
    const uint64_t n_groups64 = (static_cast<uint64_t>(cols) + 31ull) / 32ull;
    const uint64_t pad_cols64 = n_groups64 * 32ull;
    const uint64_t n_blocks64 = static_cast<uint64_t>(rows) * n_groups64;
    if (pad_cols64 > std::numeric_limits<uint32_t>::max() ||
        n_blocks64 > std::numeric_limits<uint32_t>::max()) {
        return -1;
    }
    const uint32_t n_groups = static_cast<uint32_t>(n_groups64);
    const uint32_t pad_cols = static_cast<uint32_t>(pad_cols64);
    const uint32_t n_blocks = static_cast<uint32_t>(n_blocks64);
    auto& wsc = g_tls_scratch.nxac;
    auto& payload = wsc.payload;
    payload.clear();

    if (mode_id == 0u) { // fp32
        payload.resize(static_cast<size_t>(total_elems) * 4u);
        if (total_elems > 0u) std::memcpy(payload.data(), x_f32, payload.size());
    } else if (mode_id == 1u) { // bf16
        payload.resize(static_cast<size_t>(total_elems) * 2u);
        for (uint64_t i = 0u; i < total_elems; ++i) {
            const uint16_t b = nxac_f32_to_bf16_rne(x_f32[i]);
            payload[i * 2u] = static_cast<uint8_t>(b & 0xFFu);
            payload[i * 2u + 1u] = static_cast<uint8_t>(b >> 8);
        }
    } else if (mode_id == 2u) { // int8_g32
        if (total_elems > 0u) {
            const size_t sc_bytes = static_cast<size_t>(rows) * n_groups * 2u;
            payload.resize(sc_bytes + static_cast<size_t>(total_elems));
            uint8_t* sc_ptr = payload.data();
            int8_t* q_ptr = reinterpret_cast<int8_t*>(payload.data() + sc_bytes);
            for (uint32_t r = 0u; r < rows; ++r) {
                const float* rp = x_f32 + static_cast<size_t>(r) * cols;
                for (uint32_t g = 0u; g < n_groups; ++g) {
                    const uint32_t c0 = g * 32u;
                    const uint32_t clen = std::min<uint32_t>(32u, cols - c0);
                    float amax = 0.0f;
                    for (uint32_t j = 0u; j < clen; ++j) {
                        const float v = rp[c0 + j];
                        if (std::isfinite(v)) amax = std::max(amax, std::fabs(v));
                    }
                    const float sf = std::min(65504.0f, std::max(0.0f, amax / 127.0f));
                    const uint16_t s16 = nxac_f32_to_f16_rne(sf);
                    sc_ptr[(static_cast<size_t>(r) * n_groups + g) * 2u] = static_cast<uint8_t>(s16 & 0xFFu);
                    sc_ptr[(static_cast<size_t>(r) * n_groups + g) * 2u + 1u] = static_cast<uint8_t>(s16 >> 8);
                    const float eff_s = nxac_f16_to_f32(s16);
                    const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
                    for (uint32_t j = 0u; j < clen; ++j) {
                        const float v = rp[c0 + j];
                        int32_t qv = static_cast<int32_t>(std::rint(v * inv_s));
                        qv = std::max(-127, std::min(127, qv));
                        q_ptr[static_cast<size_t>(r) * cols + c0 + j] = static_cast<int8_t>(qv);
                    }
                }
            }
        }
    } else if (mode_id == 3u || mode_id == 4u) { // fwht_nxq4, fwht_e8
        const uint32_t blk_b = (mode_id == 3u) ? 18u : 10u;
        payload.resize(static_cast<size_t>(n_blocks) * blk_b);
        if (n_blocks > 0u) {
            const uint32_t* sbits = nxac_rademacher_sign_bits(pad_cols);
            wsc.signed_all.resize(static_cast<size_t>(n_blocks) * 32u);
            float* const s_all = wsc.signed_all.data();
            auto xor_rows = [x_f32, s_all, cols, pad_cols, sbits](uint32_t rb, uint32_t re) noexcept {
                for (uint32_t r = rb; r < re; ++r) {
                    float* dst_r = s_all + static_cast<size_t>(r) * pad_cols;
                    nxac_xor_rademacher(x_f32 + static_cast<size_t>(r) * cols, dst_r, cols, sbits);
                    if (pad_cols > cols) {
                        std::memset(dst_r + cols, 0, static_cast<size_t>(pad_cols - cols) * sizeof(float));
                    }
                }
            };
            auto& pool = nexus::io::nexus_global_spin_pool();
            if (n_blocks >= 64u && rows > 1u && pool.num_threads() > 1) {
                pool.parallel_for_min(rows, 2u, xor_rows);
            } else {
                xor_rows(0u, rows);
            }
            if (mode_id == 3u) {
                if (nxac_pack_nxq4_signed(s_all, n_blocks, payload.data()) == 0u) return -2;
            } else {
                if (nxac_pack_e8_signed(s_all, n_blocks, payload.data()) == 0u) return -2;
            }
        }
    } else { // 5 = fwht_nxq4_delta, 6 = fwht_e8_delta
        const uint32_t blk_b = (mode_id == 5u) ? 18u : 10u;
        const bool is_kf = (prev_f32_or_null == nullptr);
        if (is_kf) flags |= kNxacFlagDeltaKf;
        if (n_blocks == 0u) {
            payload.resize(4u);
            std::memset(payload.data(), 0, 4u);
        } else {
            const uint32_t* sbits = nxac_rademacher_sign_bits(pad_cols);
            const uint32_t mask_len = (n_blocks + 7u) / 8u;
            wsc.mask.resize(mask_len);
            std::memset(wsc.mask.data(), 0, mask_len);
            wsc.active_signed.resize(static_cast<size_t>(n_blocks) * 32u);
            uint32_t n_active = 0u;
            const float skip_tol = (delta_rms_thresh > 0.0f) ? delta_rms_thresh : 0.02f;
            float cur_blk[32], prev_blk[32];
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t g = 0u; g < n_groups; ++g) {
                    const uint32_t bi = r * n_groups + g;
                    const uint32_t c0 = g * 32u;
                    const uint32_t clen = (c0 < cols) ? std::min<uint32_t>(32u, cols - c0) : 0u;
                    std::memset(cur_blk, 0, sizeof(cur_blk));
                    if (clen > 0u) nxac_xor_rademacher(x_f32 + static_cast<size_t>(r) * cols + c0, cur_blk, clen, sbits + c0);
                    bool act = is_kf;
                    if (!is_kf) {
                        std::memset(prev_blk, 0, sizeof(prev_blk));
                        if (clen > 0u) nxac_xor_rademacher(prev_f32_or_null + static_cast<size_t>(r) * cols + c0, prev_blk, clen, sbits + c0);
                        float sd = 0.0f, sc = 0.0f;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            const float df = cur_blk[j] - prev_blk[j];
                            sd += df * df;
                            sc += cur_blk[j] * cur_blk[j];
                        }
                        const float rms_d = std::sqrt(sd * (1.0f / 32.0f));
                        const float rms_c = std::sqrt(sc * (1.0f / 32.0f));
                        const float thr = std::max(skip_tol * rms_c, 1e-5f);
                        act = (rms_d > thr);
                    }
                    if (act) {
                        wsc.mask[bi >> 3] |= static_cast<uint8_t>(1u << (bi & 7u));
                        std::memcpy(wsc.active_signed.data() + static_cast<size_t>(n_active) * 32u, cur_blk, sizeof(cur_blk));
                        ++n_active;
                    }
                }
            }
            payload.resize(4u + mask_len + static_cast<size_t>(n_active) * blk_b);
            write_u32_le_ptr(payload.data(), n_active);
            std::memcpy(payload.data() + 4u, wsc.mask.data(), mask_len);
            if (n_active > 0u) {
                uint8_t* qp = payload.data() + 4u + mask_len;
                const uint32_t ok = (mode_id == 5u)
                    ? nxac_pack_nxq4_signed(wsc.active_signed.data(), n_active, qp)
                    : nxac_pack_e8_signed(wsc.active_signed.data(), n_active, qp);
                if (ok == 0u) return -2;
            }
        }
    }

    if (payload.size() > std::numeric_limits<uint32_t>::max()) return -3;
    const uint64_t total_len = static_cast<uint64_t>(kNxacHdrBytes) + payload.size() + kNxacTagBytes;
    if (total_len > out_cap) return -3;
    std::memcpy(out_buf, "NXAC", 4u);
    out_buf[4] = kNxacVersion;
    out_buf[5] = static_cast<uint8_t>(mode_id);
    out_buf[6] = static_cast<uint8_t>(flags & 0xFFu);
    out_buf[7] = static_cast<uint8_t>(flags >> 8);
    write_u32_le_ptr(out_buf + 8u, rows);
    write_u32_le_ptr(out_buf + 12u, cols);
    write_u32_le_ptr(out_buf + 16u, static_cast<uint32_t>(payload.size()));
    write_u32_le_ptr(out_buf + 20u, static_cast<uint32_t>(seq_id & 0xFFFFFFFFull));
    if (!payload.empty()) std::memcpy(out_buf + kNxacHdrBytes, payload.data(), payload.size());
    nxac_compute_mac(out_buf, kNxacHdrBytes + payload.size(), key_32_or_null, out_buf + kNxacHdrBytes + payload.size());
    if (out_bytes) *out_bytes = total_len;
    if (out_flags) *out_flags = flags;
    return 0;
}

NEXUS_API int32_t nexus_wire_unpack_f32(
    const uint8_t* pkt,
    uint64_t pkt_bytes,
    const float* prev_f32_or_null,
    const uint8_t* key_32_or_null,
    float* out_f32,
    uint32_t max_rows,
    uint32_t max_cols,
    uint32_t* out_rows,
    uint32_t* out_cols,
    uint32_t* out_mode_id,
    uint64_t* out_seq_id,
    uint32_t* out_flags
) {
    if (!pkt || pkt_bytes < kNxacHdrBytes + kNxacTagBytes) return -1;
    const uint64_t body_len = pkt_bytes - kNxacTagBytes;
    uint8_t exp_tag[16];
    nxac_compute_mac(pkt, static_cast<size_t>(body_len), key_32_or_null, exp_tag);
    if (!nxac_ct_eq16(exp_tag, pkt + body_len)) return -2; // MAC mismatch

    if (std::memcmp(pkt, "NXAC", 4u) != 0 || pkt[4] != kNxacVersion) return -3;
    const uint32_t mode_id = static_cast<uint32_t>(pkt[5]);
    const uint16_t flags = static_cast<uint16_t>(pkt[6] | (static_cast<uint16_t>(pkt[7]) << 8));
    const uint32_t rows = read_u32_le(pkt + 8u);
    const uint32_t cols = read_u32_le(pkt + 12u);
    const uint32_t payload_len = read_u32_le(pkt + 16u);
    const uint32_t seq = read_u32_le(pkt + 20u);
    if (mode_id > 6u || static_cast<uint64_t>(kNxacHdrBytes) + payload_len != body_len) return -3;
    if (rows > max_rows || cols > max_cols) return -4;
    const uint64_t total_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    if (total_elems > 0u && !out_f32) return -1;

    const uint8_t* payload = pkt + kNxacHdrBytes;
    const uint64_t n_groups64 = (static_cast<uint64_t>(cols) + 31ull) / 32ull;
    const uint64_t pad_cols64 = n_groups64 * 32ull;
    const uint64_t n_blocks64 = static_cast<uint64_t>(rows) * n_groups64;
    if (pad_cols64 > std::numeric_limits<uint32_t>::max() ||
        n_blocks64 > std::numeric_limits<uint32_t>::max()) {
        return -3;
    }
    const uint32_t n_groups = static_cast<uint32_t>(n_groups64);
    const uint32_t pad_cols = static_cast<uint32_t>(pad_cols64);
    const uint32_t n_blocks = static_cast<uint32_t>(n_blocks64);

    if (mode_id == 0u) {
        if (payload_len != total_elems * 4u) return -3;
        if (total_elems > 0u) std::memcpy(out_f32, payload, payload_len);
    } else if (mode_id == 1u) {
        if (payload_len != total_elems * 2u) return -3;
        for (uint64_t i = 0u; i < total_elems; ++i) {
            const uint16_t b = static_cast<uint16_t>(payload[i * 2u] | (static_cast<uint16_t>(payload[i * 2u + 1u]) << 8));
            out_f32[i] = nxac_bf16_to_f32(b);
        }
    } else if (mode_id == 2u) {
        const size_t sc_bytes = static_cast<size_t>(rows) * n_groups * 2u;
        if (payload_len != sc_bytes + total_elems) return -3;
        const uint8_t* sc_ptr = payload;
        const int8_t* q_ptr = reinterpret_cast<const int8_t*>(payload + sc_bytes);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t c = 0u; c < cols; ++c) {
                const uint32_t g = c / 32u;
                const size_t soff = (static_cast<size_t>(r) * n_groups + g) * 2u;
                const uint16_t s16 = static_cast<uint16_t>(sc_ptr[soff] | (static_cast<uint16_t>(sc_ptr[soff + 1u]) << 8));
                out_f32[static_cast<size_t>(r) * cols + c] = static_cast<float>(q_ptr[static_cast<size_t>(r) * cols + c]) * nxac_f16_to_f32(s16);
            }
        }
    } else if (mode_id == 3u || mode_id == 4u) {
        const uint32_t blk_b = (mode_id == 3u) ? 18u : 10u;
        if (payload_len != static_cast<uint64_t>(n_blocks) * blk_b) return -3;
        if (n_blocks > 0u) {
            auto& tmp = g_tls_scratch.nxac.unpack_tmp;
            tmp.resize(static_cast<size_t>(n_blocks) * 32u);
            const int32_t rc = (mode_id == 3u)
                ? nexus_nxq4_h_dequant_f32(payload, n_blocks, 32u, 1, tmp.data())
                : nexus_nxq2_e8_dequant_f32(payload, n_blocks, 32u, 1, tmp.data());
            if (rc != 0) return -3;
            const uint32_t* sbits = nxac_rademacher_sign_bits(pad_cols);
            const float* const tmp_ptr = tmp.data();
            auto xor_rows = [tmp_ptr, out_f32, cols, pad_cols, sbits](uint32_t rb, uint32_t re) noexcept {
                for (uint32_t r = rb; r < re; ++r) {
                    nxac_xor_rademacher(tmp_ptr + static_cast<size_t>(r) * pad_cols,
                                        out_f32 + static_cast<size_t>(r) * cols, cols, sbits);
                }
            };
            auto& pool = nexus::io::nexus_global_spin_pool();
            if (n_blocks >= 64u && rows > 1u && pool.num_threads() > 1) {
                pool.parallel_for_min(rows, 2u, xor_rows);
            } else {
                xor_rows(0u, rows);
            }
        }
    } else { // 5 = fwht_nxq4_delta, 6 = fwht_e8_delta
        const uint32_t blk_b = (mode_id == 5u) ? 18u : 10u;
        const bool is_kf = (flags & kNxacFlagDeltaKf) != 0u;
        if (payload_len < 4u) return -3;
        const uint32_t n_active = read_u32_le(payload);
        if (n_blocks == 0u) {
            if (n_active != 0u || payload_len != 4u) return -3;
        } else {
            const uint32_t mask_len = (n_blocks + 7u) / 8u;
            if (payload_len != 4ull + mask_len + static_cast<uint64_t>(n_active) * blk_b) return -3;
            const uint8_t* mask = payload + 4u;
            uint32_t pop = 0u;
            for (uint32_t bi = 0u; bi < n_blocks; ++bi) {
                if ((mask[bi >> 3] >> (bi & 7u)) & 1u) ++pop;
            }
            if (pop != n_active) return -3;
            if (is_kf) {
                std::memset(out_f32, 0, static_cast<size_t>(total_elems) * sizeof(float));
            } else {
                if (!prev_f32_or_null) return -5;
                std::memcpy(out_f32, prev_f32_or_null, static_cast<size_t>(total_elems) * sizeof(float));
            }
            if (n_active > 0u) {
                auto& act = g_tls_scratch.nxac.unpack_tmp;
                act.resize(static_cast<size_t>(n_active) * 32u);
                const int32_t rc = (mode_id == 5u)
                    ? nexus_nxq4_h_dequant_f32(payload + 4u + mask_len, n_active, 32u, 1, act.data())
                    : nexus_nxq2_e8_dequant_f32(payload + 4u + mask_len, n_active, 32u, 1, act.data());
                if (rc != 0) return -3;
                const uint32_t* sbits = nxac_rademacher_sign_bits(pad_cols);
                uint32_t ai = 0u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    for (uint32_t g = 0u; g < n_groups; ++g) {
                        const uint32_t bi = r * n_groups + g;
                        if (((mask[bi >> 3] >> (bi & 7u)) & 1u) == 0u) continue;
                        const uint32_t c0 = g * 32u;
                        const uint32_t clen = (c0 < cols) ? std::min<uint32_t>(32u, cols - c0) : 0u;
                        if (clen > 0u) {
                            nxac_xor_rademacher(act.data() + static_cast<size_t>(ai) * 32u,
                                                out_f32 + static_cast<size_t>(r) * cols + c0, clen, sbits + c0);
                        }
                        ++ai;
                    }
                }
            }
        }
    }

    if (out_rows) *out_rows = rows;
    if (out_cols) *out_cols = cols;
    if (out_mode_id) *out_mode_id = mode_id;
    if (out_seq_id) *out_seq_id = seq;
    if (out_flags) *out_flags = flags;
    return 0;
}

}  // extern "C"
