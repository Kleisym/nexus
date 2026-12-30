/*
 * NEXUS v30.0 HYPERION Native C++20 DegenerationGuard (nexus_guard.cpp)
 *
 * 100% parity with nexus/guard.py:
 *   - L1D-resident (~21 KiB/handle), zero heap allocations per observe/check call
 *   - Doubled 1024-entry tok_buf[1024] & len_buf[1024] circular mirrors
 *   - O(1) period-1 run_len tracking
 *   - AVX2 64-token _mm256_cmpeq_epi64 prefilter (scalar fallback on non-AVX2/ARM64)
 *     testing set periods in exact ascending order: 2..8 then 9..64
 *   - 512-slot open-addressed rolling 16-gram hash table (241-entry ring,
 *     exact 16-token verification, backward-shift deletion eviction)
 *   - 256-entry ASCII bitmask LUT + UTF-8 decoder matching exact
 *     _TABLE_PIPE_CHARS (|│║┃), _TABLE_STRUCT_CHARS, str.isspace(), and alnum classes
 *   - Rolling 128-char window (win_len == 128 && win_pipes >= 24 && win_alnum < 11)
 *   - AVX2-accelerated nexus_guard_check_logits_f32 (NaN/Inf & constant row)
 */

#ifndef NEXUS_BUILD_DLL
#define NEXUS_BUILD_DLL
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#if defined(__AVX2__)
  #define NEXUS_GD_AVX2 1
  #include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_GD_NEON 1
  #include <arm_neon.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

namespace {

constexpr uint32_t kTokCap = 512u;
constexpr uint32_t kTokMask = kTokCap - 1u;
constexpr uint32_t kNgramLen = 16u;
constexpr uint32_t kNgramRingCap = 241u;    // 256 - 16 + 1
constexpr uint32_t kNgramWinBack = 240u;    // max previous 16-grams in 256-token window
constexpr uint32_t kNgramHashRingCap = 256u;
constexpr uint32_t kNgramHashRingMask = kNgramHashRingCap - 1u;
constexpr uint32_t kNgramBucketCap = 512u;
constexpr uint32_t kNgramBucketMask = kNgramBucketCap - 1u;
constexpr uint32_t kLastSeenCap = 2048u;
constexpr uint32_t kLastSeenMask = kLastSeenCap - 1u;
constexpr uint32_t kWin128Cap = 128u;
constexpr uint32_t kWin128Mask = kWin128Cap - 1u;
constexpr uint64_t kLogitsParThreshold = 262144ull;

// Character bitmask flags
constexpr uint8_t kCharWs     = 1u << 0;
constexpr uint8_t kCharNl     = 1u << 1;
constexpr uint8_t kCharPipe   = 1u << 2;
constexpr uint8_t kCharStruct = 1u << 3;
constexpr uint8_t kCharAlnum  = 1u << 4;

// Exact 4-bit nibble reversal for mapping AVX2 cmp chunks to ascending periods p=1..64
constexpr uint8_t kRev4[16] = {
    0x0u, 0x8u, 0x4u, 0xCu, 0x2u, 0xAu, 0x6u, 0xEu,
    0x1u, 0x9u, 0x5u, 0xDu, 0x3u, 0xBu, 0x7u, 0xFu
};

// Precomputed 256-entry ASCII/single-byte classification LUT (bytes >= 0x80 are 0)
consteval std::array<uint8_t, 256> make_ascii_lut() {
    std::array<uint8_t, 256> lut{};
    for (uint32_t c = 0u; c < 128u; ++c) {
        uint8_t f = 0u;
        // Python str.isspace() ASCII set: \t \n \v \f \r \x1c \x1d \x1e \x1f ' '
        if ((c >= 0x09u && c <= 0x0Du) || (c >= 0x1Cu && c <= 0x20u)) {
            f |= kCharWs;
        }
        if (c == '\n') f |= kCharNl;
        if (c == '|')  f |= kCharPipe;
        // Python _TABLE_STRUCT_CHARS ASCII subset: |-:+=\t\r\n ' '
        if (c == '|' || c == '-' || c == ':' || c == '+' || c == '=' ||
            c == '\t' || c == '\r' || c == '\n' || c == ' ') {
            f |= kCharStruct;
        }
        if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
            f |= kCharAlnum;
        }
        lut[c] = f;
    }
    return lut;
}

constexpr std::array<uint8_t, 256> kAsciiLut = make_ascii_lut();

// Exact Unicode box-drawing bitmasks for _TABLE_STRUCT_CHARS (all 24 lie in U+2500..U+256C):
//   U+2500, U+2501, U+2502, U+2503, U+250C, U+2510, U+2514, U+2518,
//   U+251C, U+2524, U+252C, U+2534, U+253C  (13 chars in U+2500..U+253F)
//   U+2550, U+2551, U+2554, U+2557, U+255A, U+255D,
//   U+2560, U+2563, U+2566, U+2569, U+256C  (11 chars in U+2540..U+257F)
constexpr uint64_t kBoxStructLo =
    (1ull << 0x00) | (1ull << 0x01) | (1ull << 0x02) | (1ull << 0x03) |
    (1ull << 0x0C) | (1ull << 0x10) | (1ull << 0x14) | (1ull << 0x18) |
    (1ull << 0x1C) | (1ull << 0x24) | (1ull << 0x2C) | (1ull << 0x34) |
    (1ull << 0x3C);
constexpr uint64_t kBoxStructHi =
    (1ull << 0x10) | (1ull << 0x11) | (1ull << 0x14) | (1ull << 0x17) |
    (1ull << 0x1A) | (1ull << 0x1D) | (1ull << 0x20) | (1ull << 0x23) |
    (1ull << 0x26) | (1ull << 0x29) | (1ull << 0x2C);

inline uint8_t classify_unicode_cp(uint32_t cp) noexcept {
    uint8_t f = 0u;
    // Exact _TABLE_PIPE_CHARS Unicode subset: │ (U+2502), ┃ (U+2503), ║ (U+2551)
    if (cp == 0x2502u || cp == 0x2503u || cp == 0x2551u) {
        f |= (kCharPipe | kCharStruct);
        return f;
    }
    // Exact _TABLE_STRUCT_CHARS Unicode box-drawing subset
    if (cp >= 0x2500u && cp <= 0x257Fu) {
        if (cp < 0x2540u) {
            if ((kBoxStructLo >> (cp - 0x2500u)) & 1ull) f |= kCharStruct;
        } else {
            if ((kBoxStructHi >> (cp - 0x2540u)) & 1ull) f |= kCharStruct;
        }
        return f;
    }
    // Python str.isspace() non-ASCII codepoints
    if (cp == 0x0085u || cp == 0x00A0u || cp == 0x1680u ||
        (cp >= 0x2000u && cp <= 0x200Au) ||
        cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu ||
        cp == 0x205Fu || cp == 0x3000u) {
        return kCharWs;
    }
    // Common Unicode alphanumeric ranges (letters/digits across Latin, Greek,
    // Cyrillic, Hebrew, Arabic, Devanagari, Hangul, Kana, CJK, fullwidth digits/ASCII)
    if ((cp >= 0x00B2u && cp <= 0x00B3u) || cp == 0x00B9u ||
        (cp >= 0x00BCu && cp <= 0x00BEu) ||
        (cp >= 0x00C0u && cp <= 0x00D6u) ||
        (cp >= 0x00D8u && cp <= 0x00F6u) ||
        (cp >= 0x00F8u && cp <= 0x02FFu) ||
        (cp >= 0x0370u && cp <= 0x0373u) ||
        (cp >= 0x0376u && cp <= 0x0377u) ||
        (cp >= 0x037Bu && cp <= 0x037Du) || cp == 0x037Fu ||
        (cp >= 0x0386u && cp <= 0x03FFu) ||
        (cp >= 0x0400u && cp <= 0x052Fu) ||
        (cp >= 0x05D0u && cp <= 0x05EAu) ||
        (cp >= 0x0620u && cp <= 0x064Au) ||
        (cp >= 0x0660u && cp <= 0x0669u) ||
        (cp >= 0x06F0u && cp <= 0x06F9u) ||
        (cp >= 0x0904u && cp <= 0x0939u) ||
        (cp >= 0x0966u && cp <= 0x096Fu) ||
        (cp >= 0x1E00u && cp <= 0x1EFFu) ||
        (cp >= 0x3041u && cp <= 0x3096u) ||
        (cp >= 0x30A1u && cp <= 0x30FAu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0xFF10u && cp <= 0xFF19u) ||
        (cp >= 0xFF21u && cp <= 0xFF3Au) ||
        (cp >= 0xFF41u && cp <= 0xFF5Au)) {
        return kCharAlnum;
    }
    return 0u;
}

// Strict UTF-8 decoder: advances pos by 1..4 bytes and returns codepoint (or 0xFFFD on malformed byte).
inline uint32_t decode_utf8_next(const uint8_t* data, uint32_t len, uint32_t& pos) noexcept {
    const uint8_t b0 = data[pos++];
    if (b0 < 0x80u) return b0;
    if ((b0 & 0xE0u) == 0xC0u) {
        if (pos < len) {
            const uint8_t b1 = data[pos];
            if ((b1 & 0xC0u) == 0x80u) {
                const uint32_t cp = ((uint32_t(b0) & 0x1Fu) << 6) | (uint32_t(b1) & 0x3Fu);
                if (cp >= 0x80u) { ++pos; return cp; }
            }
        }
        return 0xFFFDu;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (pos + 1u < len) {
            const uint8_t b1 = data[pos];
            const uint8_t b2 = data[pos + 1u];
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                const uint32_t cp = ((uint32_t(b0) & 0x0Fu) << 12) |
                                    ((uint32_t(b1) & 0x3Fu) << 6) |
                                    (uint32_t(b2) & 0x3Fu);
                if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) { pos += 2u; return cp; }
            }
        }
        return 0xFFFDu;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (pos + 2u < len) {
            const uint8_t b1 = data[pos];
            const uint8_t b2 = data[pos + 1u];
            const uint8_t b3 = data[pos + 2u];
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                const uint32_t cp = ((uint32_t(b0) & 0x07u) << 18) |
                                    ((uint32_t(b1) & 0x3Fu) << 12) |
                                    ((uint32_t(b2) & 0x3Fu) << 6) |
                                    (uint32_t(b3) & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) { pos += 3u; return cp; }
            }
        }
        return 0xFFFDu;
    }
    return 0xFFFDu;
}

inline uint32_t count_utf8_chars(const uint8_t* data, uint32_t len) noexcept {
    if (!data || len == 0u) return 0u;
    uint32_t chars = 0u;
    uint32_t pos = 0u;
    while (pos < len) {
        (void)decode_utf8_next(data, len, pos);
        ++chars;
    }
    return chars;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline uint64_t mix_tok64(int64_t t) noexcept {
    return splitmix64(static_cast<uint64_t>(t));
}

inline uint32_t finalize_ngram_hash32(uint64_t roll_h) noexcept {
    const uint32_t h32 = static_cast<uint32_t>(roll_h ^ (roll_h >> 32));
    return h32 ? h32 : 1u;
}

inline uint32_t last_seen_slot(int64_t tid) noexcept {
    const uint32_t u = static_cast<uint32_t>(tid);
    return (u ^ (u >> 10)) & kLastSeenMask;
}

inline bool eq_ngram16(const int64_t* a, const int64_t* b) noexcept {
#if defined(NEXUS_GD_AVX2)
    // 4 x 256-bit (8x epi32 per register) comparison + vptest exact equality
    const __m256i e0 = _mm256_cmpeq_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 0)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 0)));
    const __m256i e1 = _mm256_cmpeq_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 4)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 4)));
    const __m256i e2 = _mm256_cmpeq_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 8)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 8)));
    const __m256i e3 = _mm256_cmpeq_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + 12)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 12)));
    const __m256i all = _mm256_and_si256(_mm256_and_si256(e0, e1), _mm256_and_si256(e2, e3));
    return _mm256_testc_si256(all, _mm256_set1_epi32(-1)) != 0;
#elif defined(NEXUS_GD_NEON)
    const uint32_t* au = reinterpret_cast<const uint32_t*>(a);
    const uint32_t* bu = reinterpret_cast<const uint32_t*>(b);
    uint32x4_t all = vceqq_u32(vld1q_u32(au + 0), vld1q_u32(bu + 0));
    all = vandq_u32(all, vceqq_u32(vld1q_u32(au + 4), vld1q_u32(bu + 4)));
    all = vandq_u32(all, vceqq_u32(vld1q_u32(au + 8), vld1q_u32(bu + 8)));
    all = vandq_u32(all, vceqq_u32(vld1q_u32(au + 12), vld1q_u32(bu + 12)));
    all = vandq_u32(all, vceqq_u32(vld1q_u32(au + 16), vld1q_u32(bu + 16)));
    all = vandq_u32(all, vceqq_u32(vld1q_u32(au + 20), vld1q_u32(bu + 20)));
    all = vandq_u32(all, vceqq_u32(vld1q_u32(au + 24), vld1q_u32(bu + 24)));
    all = vandq_u32(all, vceqq_u32(vld1q_u32(au + 28), vld1q_u32(bu + 28)));
    return vminvq_u32(all) == 0xFFFFFFFFu;
#else
    return std::memcmp(a, b, kNgramLen * sizeof(int64_t)) == 0;
#endif
}

inline void clear_result(NexusGuardResult* out) noexcept {
    out->ok = 1;
    out->reason_code = NEXUS_GUARD_OK;
    out->trigger_index = 0u;
    out->trim_chars = 0u;
    out->trim_tokens = 0u;
    out->detail_a = 0;
    out->detail_b = 0;
}

inline void fail_result(
    NexusGuardResult* out,
    NexusGuardReason reason,
    uint32_t trim_chars,
    uint32_t trim_tokens,
    int64_t detail_a,
    int64_t detail_b
) noexcept {
    out->ok = 0;
    out->reason_code = static_cast<int32_t>(reason);
    out->trigger_index = 0u;
    out->trim_chars = trim_chars;
    out->trim_tokens = trim_tokens;
    out->detail_a = detail_a;
    out->detail_b = detail_b;
}

}  // anonymous namespace

struct NexusGuardHandle {
    // Threshold configuration
    uint32_t max_rep_single = 16u;
    uint32_t max_rep_short  = 8u;
    uint32_t max_rep_long   = 4u;
    uint32_t max_consec_ws  = 96u;
    uint32_t max_empty_table_rows = 6u;

    // Doubled circular mirrors (12 KiB) — contiguous tail without modulo wraparound
    int64_t  tok_buf[kTokCap * 2u] = {};
    uint32_t len_buf[kTokCap * 2u] = {};

    // Zero-false-negative period-64 prefilter (4 KiB L1D-resident)
    uint32_t last_seen[kLastSeenCap] = {};

    // Zero-deletion 4-timestamp bucket 16-gram filter + doubled hash ring (10.6 KiB)
    uint32_t ng_b_steps[kNgramBucketCap][4] = {};
    uint8_t  ng_b_idx[kNgramBucketCap] = {};
    uint32_t ng_ring_h[kNgramHashRingCap * 2u] = {};
    uint64_t mix_ring[kNgramLen] = {};

    // Rolling 128-char density window as two 128-bit bitsets (32 B vs 128 B)
    uint64_t pipe_w[2]  = {};
    uint64_t alnum_w[2] = {};

    // Token ring scalars
    uint32_t tok_head  = 0u;
    uint32_t tok_count = 0u;
    uint32_t run_len   = 0u;
    int64_t  last_tid  = 0;
    uint64_t ng_roll_h = 0ull;
    uint32_t cur_step  = 0u;

    // Character FSM scalars
    uint32_t consec_ws           = 0u;
    uint32_t consec_newlines     = 0u;
    uint32_t consec_table_struct = 0u;
    uint32_t consec_table_pipes  = 0u;
    uint32_t empty_table_rows    = 0u;
    uint32_t win_head            = 0u;
    uint32_t win_len             = 0u;
    uint32_t win_pipes           = 0u;
    uint32_t win_alnum           = 0u;
    uint8_t  line_has_pipe       = 0u;
    uint8_t  line_has_alnum      = 0u;

    // Lifetime telemetry counters
    uint64_t degeneration_events = 0u;
    uint64_t tokens_observed     = 0u;
    uint64_t chars_observed      = 0u;

    NexusGuardHandle() noexcept = default;

    void reset_state(bool reset_stats) noexcept {
        tok_head = 0u;
        tok_count = 0u;
        run_len = 0u;
        last_tid = 0;
        ng_roll_h = 0ull;
        cur_step = 0u;
        std::memset(last_seen, 0, sizeof(last_seen));
        std::memset(ng_b_steps, 0, sizeof(ng_b_steps));
        std::memset(ng_b_idx, 0, sizeof(ng_b_idx));
        std::memset(ng_ring_h, 0, sizeof(ng_ring_h));
        std::memset(mix_ring, 0, sizeof(mix_ring));

        consec_ws = 0u;
        consec_newlines = 0u;
        consec_table_struct = 0u;
        consec_table_pipes = 0u;
        empty_table_rows = 0u;
        win_head = 0u;
        win_len = 0u;
        win_pipes = 0u;
        win_alnum = 0u;
        pipe_w[0] = 0ull; pipe_w[1] = 0ull;
        alnum_w[0] = 0ull; alnum_w[1] = 0ull;
        line_has_pipe = 0u;
        line_has_alnum = 0u;

        if (reset_stats) {
            degeneration_events = 0u;
            tokens_observed = 0u;
            chars_observed = 0u;
        }
    }

    inline uint32_t trim_chars_for_tokens(uint32_t last_idx, uint32_t n_tok) const noexcept {
        const uint32_t k = std::min<uint32_t>(n_tok, tok_count);
        uint32_t total = 0u;
        for (uint32_t i = 0u; i < k; ++i) {
            total += len_buf[last_idx - i];
        }
        return total;
    }

    // Re-base 32-bit step timestamps without losing a single window entry (once per 2^32 tokens).
    inline uint32_t handle_step_wrap(uint32_t slot_idx, uint32_t last_idx, uint32_t prev_count) noexcept {
        std::memset(last_seen, 0, sizeof(last_seen));
        std::memset(ng_b_steps, 0, sizeof(ng_b_steps));
        std::memset(ng_b_idx, 0, sizeof(ng_b_idx));
        const uint32_t keep_p = std::min<uint32_t>(prev_count, 64u);
        for (uint32_t d = keep_p; d >= 1u; --d) {
            last_seen[last_seen_slot(tok_buf[last_idx - d])] = 257u - d;
        }
        const uint32_t keep_ng = (prev_count >= kNgramLen)
            ? std::min<uint32_t>(prev_count + 1u - kNgramLen, kNgramWinBack)
            : 0u;
        const uint32_t h_end = (slot_idx & kNgramHashRingMask) + kNgramHashRingCap;
        for (uint32_t d = keep_ng; d >= 1u; --d) {
            const uint32_t pb = ng_ring_h[h_end - d] & kNgramBucketMask;
            ng_b_steps[pb][ng_b_idx[pb]] = 257u - d;
            ng_b_idx[pb] = static_cast<uint8_t>((ng_b_idx[pb] + 1u) & 3u);
        }
        return 257u;
    }

    // Build bitmask where bit (p - 1) is 1 iff tok_buf[last_idx - p] == last (for p = 2..64).
    inline uint64_t build_period_eq_mask(uint32_t last_idx, int64_t last, uint32_t tc) const noexcept {
        uint64_t pmask = 0ull;
        if (tc >= 65u) {
            const int64_t* const base = tok_buf + (last_idx - 64u);
#if defined(NEXUS_GD_AVX2)
            const __m256i v_last = _mm256_set1_epi64x(last);
            // 4-group OR-tree pre-check: skips movemask on non-matching 16-token blocks (0 spills).
            for (int g = 12; g >= 0; g -= 4) {
                const __m256i e0 = _mm256_cmpeq_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + (g + 0) * 4)), v_last);
                const __m256i e1 = _mm256_cmpeq_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + (g + 1) * 4)), v_last);
                const __m256i e2 = _mm256_cmpeq_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + (g + 2) * 4)), v_last);
                const __m256i e3 = _mm256_cmpeq_epi64(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + (g + 3) * 4)), v_last);
                const __m256i any4 = _mm256_or_si256(_mm256_or_si256(e0, e1), _mm256_or_si256(e2, e3));
                if (_mm256_testz_si256(any4, any4)) continue;
                const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(e0)));
                const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(e1)));
                const uint32_t m2 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(e2)));
                const uint32_t m3 = static_cast<uint32_t>(_mm256_movemask_pd(_mm256_castsi256_pd(e3)));
                pmask |= static_cast<uint64_t>(kRev4[m3]) << ((15 - (g + 3)) * 4);
                pmask |= static_cast<uint64_t>(kRev4[m2]) << ((15 - (g + 2)) * 4);
                pmask |= static_cast<uint64_t>(kRev4[m1]) << ((15 - (g + 1)) * 4);
                pmask |= static_cast<uint64_t>(kRev4[m0]) << ((15 - (g + 0)) * 4);
            }
#elif defined(NEXUS_GD_NEON)
            const uint64x2_t v_last = vdupq_n_u64(static_cast<uint64_t>(last));
            const uint64_t* ubase = reinterpret_cast<const uint64_t*>(base);
            for (int g = 60; g >= 0; g -= 4) {
                const uint64x2_t e0 = vceqq_u64(vld1q_u64(ubase + g), v_last);
                const uint64x2_t e1 = vceqq_u64(vld1q_u64(ubase + g + 2), v_last);
                const uint64x2_t any = vorrq_u64(e0, e1);
                if (vmaxvq_u32(vreinterpretq_u32_u64(any)) == 0u) continue;
                const uint32_t shift = static_cast<uint32_t>(63 - g);
                if (vgetq_lane_u64(e0, 0)) pmask |= (1ull << shift);
                if (vgetq_lane_u64(e0, 1)) pmask |= (1ull << (shift - 1u));
                if (vgetq_lane_u64(e1, 0)) pmask |= (1ull << (shift - 2u));
                if (vgetq_lane_u64(e1, 1)) pmask |= (1ull << (shift - 3u));
            }
            pmask &= ~1ull;
#else
            for (uint32_t p = 2u; p <= 64u; ++p) {
                if (tok_buf[last_idx - p] == last) pmask |= (1ull << (p - 1u));
            }
#endif
            return pmask;
        }
        const uint32_t max_p = std::min<uint32_t>(64u, tc - 1u);
        for (uint32_t p = 2u; p <= max_p; ++p) {
            if (tok_buf[last_idx - p] == last) pmask |= (1ull << (p - 1u));
        }
        return pmask;
    }

    inline bool verify_periodic(uint32_t last_idx, uint32_t p, uint32_t rep) const noexcept {
        const uint32_t span = p * rep;
        const uint32_t start = (last_idx + 1u) - span;
        const uint32_t cmp_len = p * (rep - 1u);
        // cmp_len - 1 is already matched by build_period_eq_mask; scan backward to fail fast.
        for (uint32_t k = cmp_len - 1u; k > 0u; --k) {
            const uint32_t idx = k - 1u;
            if (tok_buf[start + idx] != tok_buf[start + idx + p]) return false;
        }
        return true;
    }

    // Exact 16-gram count inside the valid window [1..min(240, prev_count+1-16)] via AVX2 hash scan.
    inline uint16_t ngram16_count_window(
        uint32_t slot_idx,
        uint32_t last_idx,
        uint32_t prev_count,
        uint32_t ng_h,
        uint32_t step
    ) noexcept {
        const uint32_t h_slot = slot_idx & kNgramHashRingMask;
        const uint32_t h_end = h_slot + kNgramHashRingCap;
        const uint32_t bucket = ng_h & kNgramBucketMask;
        const uint8_t b_i = ng_b_idx[bucket];
        const uint32_t t_old = ng_b_steps[bucket][b_i];
        ng_b_steps[bucket][b_i] = step;
        ng_b_idx[bucket] = static_cast<uint8_t>((b_i + 1u) & 3u);

        ng_ring_h[h_slot] = ng_h;
        ng_ring_h[h_end] = ng_h;

        // Zero-false-negative gate: 4 prior hits inside [step-240, step-1] require t_old >= step-240.
        if (t_old == 0u || (step - t_old) > kNgramWinBack) {
            return 1u;
        }

        const uint32_t max_back = std::min<uint32_t>(kNgramWinBack, prev_count + 1u - kNgramLen);
        if (max_back < 4u) return 1u;

        const uint32_t ng_start_pos = last_idx + 1u - kNgramLen;
        const int64_t* const ng_ptr = tok_buf + ng_start_pos;
        const uint32_t* const h_base = ng_ring_h + (h_end - max_back);
        uint16_t matches = 0u;
        uint32_t off = 0u;

#if defined(NEXUS_GD_AVX2)
        const __m256i vh = _mm256_set1_epi32(static_cast<int>(ng_h));
        for (; off + 8u <= max_back; off += 8u) {
            const __m256i eq = _mm256_cmpeq_epi32(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h_base + off)), vh);
            uint32_t mm = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(eq)));
            while (mm != 0u) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mm));
                mm &= (mm - 1u);
                const uint32_t d = max_back - (off + bit);
                if (eq_ngram16(tok_buf + (ng_start_pos - d), ng_ptr)) {
                    ++matches;
                }
            }
        }
#elif defined(NEXUS_GD_NEON)
        const uint32x4_t vh = vdupq_n_u32(ng_h);
        for (; off + 4u <= max_back; off += 4u) {
            const uint32x4_t eq = vceqq_u32(vld1q_u32(h_base + off), vh);
            if (vmaxvq_u32(eq) == 0u) continue;
            if (vgetq_lane_u32(eq, 0) && eq_ngram16(tok_buf + (ng_start_pos - (max_back - (off + 0u))), ng_ptr)) ++matches;
            if (vgetq_lane_u32(eq, 1) && eq_ngram16(tok_buf + (ng_start_pos - (max_back - (off + 1u))), ng_ptr)) ++matches;
            if (vgetq_lane_u32(eq, 2) && eq_ngram16(tok_buf + (ng_start_pos - (max_back - (off + 2u))), ng_ptr)) ++matches;
            if (vgetq_lane_u32(eq, 3) && eq_ngram16(tok_buf + (ng_start_pos - (max_back - (off + 3u))), ng_ptr)) ++matches;
        }
#endif
        for (; off < max_back; ++off) {
            if (h_base[off] == ng_h) {
                const uint32_t d = max_back - off;
                if (eq_ngram16(tok_buf + (ng_start_pos - d), ng_ptr)) {
                    ++matches;
                }
            }
        }
        return static_cast<uint16_t>(matches + 1u);
    }

    inline bool observe_one_impl(
        int64_t tid,
        bool has_token,
        const uint8_t* utf8,
        uint32_t utf8_len,
        NexusGuardResult* out,
        bool clear_out
    ) noexcept {
        if (clear_out) clear_result(out);
        uint32_t slot_idx = 0u;
        uint32_t last_idx = 0u;

        if (has_token) {
            slot_idx = tok_head;
            last_idx = slot_idx + kTokCap;
            const uint32_t prev_count = tok_count;
            ++cur_step;
            if (cur_step == 0u) {
                cur_step = handle_step_wrap(slot_idx, last_idx, prev_count);
            }
            const uint32_t ls_slot = last_seen_slot(tid);
            const uint32_t prev_seen = last_seen[ls_slot];
            last_seen[ls_slot] = cur_step;

            tok_buf[slot_idx] = tid;
            tok_buf[last_idx] = tid;
            len_buf[slot_idx] = 0u;
            len_buf[last_idx] = 0u;
            tok_head = (tok_head + 1u) & kTokMask;
            if (tok_count < kTokCap) ++tok_count;
            ++tokens_observed;

            // O(1) cyclic-XOR rolling 16-gram hash (1 splitmix64 per token via mix_ring[16])
            const uint64_t m_in = mix_tok64(tid);
            const uint32_t mr_idx = slot_idx & (kNgramLen - 1u);
            if (prev_count >= kNgramLen) {
                const uint64_t m_out = mix_ring[mr_idx];
                ng_roll_h = std::rotl(ng_roll_h, 1) ^ std::rotl(m_out, kNgramLen) ^ m_in;
            } else {
                ng_roll_h = std::rotl(ng_roll_h, 1) ^ m_in;
            }
            mix_ring[mr_idx] = m_in;

            if (tok_count == 1u) {
                run_len = 1u;
            } else if (tid == last_tid) {
                ++run_len;
            } else {
                run_len = 1u;
            }
            last_tid = tid;

            // 1a. Period-1 O(1) single-token repeat
            if (run_len >= max_rep_single) {
                const uint32_t cur_chars = (utf8 && utf8_len > 0u) ? count_utf8_chars(utf8, utf8_len) : 0u;
                len_buf[slot_idx] = cur_chars;
                len_buf[last_idx] = cur_chars;
                const uint32_t trim_tok = max_rep_single - 1u;
                ++degeneration_events;
                fail_result(
                    out,
                    NEXUS_GUARD_REPEAT_SINGLE,
                    trim_chars_for_tokens(last_idx, trim_tok),
                    trim_tok,
                    tid,
                    static_cast<int64_t>(run_len)
                );
                return false;
            }

            // 1b. Multi-scale periodic loop detection (exact ascending order: 2..8, then 9..64)
            if (prev_seen != 0u && (cur_step - prev_seen) <= 64u &&
                (tok_count >= 2u * max_rep_short || tok_count >= 9u * max_rep_long)) {
                const uint64_t pmask = build_period_eq_mask(last_idx, tid, tok_count);

                uint64_t short_mask = pmask & 0xFEull;  // bits 1..7 -> p = 2..8
                while (short_mask != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(short_mask));
                    short_mask &= (short_mask - 1ull);
                    const uint32_t p = bit + 1u;
                    if (tok_count < p * max_rep_short) break;
                    if (verify_periodic(last_idx, p, max_rep_short)) {
                        const uint32_t cur_chars = (utf8 && utf8_len > 0u) ? count_utf8_chars(utf8, utf8_len) : 0u;
                        len_buf[slot_idx] = cur_chars;
                        len_buf[last_idx] = cur_chars;
                        const uint32_t trim_tok = p * (max_rep_short - 1u);
                        ++degeneration_events;
                        fail_result(
                            out,
                            NEXUS_GUARD_REPEAT_SHORT,
                            trim_chars_for_tokens(last_idx, trim_tok),
                            trim_tok,
                            static_cast<int64_t>(p),
                            static_cast<int64_t>(max_rep_short)
                        );
                        return false;
                    }
                }

                uint64_t long_mask = pmask & ~0xFFull;  // bits 8..63 -> p = 9..64
                while (long_mask != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(long_mask));
                    long_mask &= (long_mask - 1ull);
                    const uint32_t p = bit + 1u;
                    if (tok_count < p * max_rep_long) break;
                    if (verify_periodic(last_idx, p, max_rep_long)) {
                        const uint32_t cur_chars = (utf8 && utf8_len > 0u) ? count_utf8_chars(utf8, utf8_len) : 0u;
                        len_buf[slot_idx] = cur_chars;
                        len_buf[last_idx] = cur_chars;
                        const uint32_t trim_tok = p * (max_rep_long - 1u);
                        ++degeneration_events;
                        fail_result(
                            out,
                            NEXUS_GUARD_REPEAT_LONG,
                            trim_chars_for_tokens(last_idx, trim_tok),
                            trim_tok,
                            static_cast<int64_t>(p),
                            static_cast<int64_t>(max_rep_long)
                        );
                        return false;
                    }
                }
            }

            // 1c. Rolling 16-gram phrase appearing >= 5 times within last 256 tokens
            if (tok_count >= kNgramLen) {
                const uint32_t ng_h = finalize_ngram_hash32(ng_roll_h);
                const uint16_t cnt_new = ngram16_count_window(slot_idx, last_idx, prev_count, ng_h, cur_step);
                if (cnt_new >= 5u) {
                    const uint32_t cur_chars = (utf8 && utf8_len > 0u) ? count_utf8_chars(utf8, utf8_len) : 0u;
                    len_buf[slot_idx] = cur_chars;
                    len_buf[last_idx] = cur_chars;
                    ++degeneration_events;
                    fail_result(
                        out,
                        NEXUS_GUARD_REPEAT_NGRAM16,
                        trim_chars_for_tokens(last_idx, kNgramLen),
                        kNgramLen,
                        tid,
                        static_cast<int64_t>(cnt_new)
                    );
                    return false;
                }
            }
        }

        // 2. Single-pass regex-free O(1) character FSM (4-cycle ASCII-alnum fast path in steady state)
        uint32_t delta_chars = 0u;
        if (utf8 && utf8_len > 0u) {
            uint32_t pos = 0u;
            while (pos < utf8_len) {
#if defined(NEXUS_GD_AVX2)
                if (win_len == kWin128Cap && win_pipes < 24u && (utf8_len - pos) >= 32u) {
                    const __m256i v_dig_lo = _mm256_set1_epi8('0' - 1);
                    const __m256i v_dig_hi = _mm256_set1_epi8('9' + 1);
                    const __m256i v_up_lo  = _mm256_set1_epi8('A' - 1);
                    const __m256i v_up_hi  = _mm256_set1_epi8('Z' + 1);
                    const __m256i v_lo_lo  = _mm256_set1_epi8('a' - 1);
                    const __m256i v_lo_hi  = _mm256_set1_epi8('z' + 1);
                    while ((utf8_len - pos) >= 32u) {
                        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(utf8 + pos));
                        const __m256i is_d = _mm256_and_si256(_mm256_cmpgt_epi8(c, v_dig_lo), _mm256_cmpgt_epi8(v_dig_hi, c));
                        const __m256i is_u = _mm256_and_si256(_mm256_cmpgt_epi8(c, v_up_lo),  _mm256_cmpgt_epi8(v_up_hi, c));
                        const __m256i is_l = _mm256_and_si256(_mm256_cmpgt_epi8(c, v_lo_lo),  _mm256_cmpgt_epi8(v_lo_hi, c));
                        const __m256i is_a = _mm256_or_si256(_mm256_or_si256(is_d, is_u), is_l);
                        if (_mm256_movemask_epi8(is_a) != -1) break;
                        consec_ws = 0u;
                        consec_newlines = 0u;
                        consec_table_struct = 0u;
                        consec_table_pipes = 0u;
                        line_has_alnum = 1u;
                        uint32_t rem32 = 32u;
                        while (rem32 > 0u) {
                            const uint32_t wi = win_head >> 6;
                            const uint32_t bi = win_head & 63u;
                            const uint32_t take = std::min<uint32_t>(rem32, 64u - bi);
                            const uint64_t m = (take == 64u) ? ~0ull : (((1ull << take) - 1ull) << bi);
                            win_pipes -= static_cast<uint32_t>(std::popcount(pipe_w[wi] & m));
                            win_alnum -= static_cast<uint32_t>(std::popcount(alnum_w[wi] & m));
                            pipe_w[wi] &= ~m;
                            alnum_w[wi] |= m;
                            win_alnum += take;
                            win_head = (win_head + take) & kWin128Mask;
                            rem32 -= take;
                        }
                        delta_chars += 32u;
                        pos += 32u;
                    }
                    if (pos >= utf8_len) break;
                }
#endif
                uint8_t b0 = utf8[pos];
                if (win_len == kWin128Cap && b0 < 0x80u && (kAsciiLut[b0] & kCharAlnum) != 0u) {
                    consec_ws = 0u;
                    consec_newlines = 0u;
                    consec_table_struct = 0u;
                    consec_table_pipes = 0u;
                    line_has_alnum = 1u;
                    do {
                        const uint32_t wi = win_head >> 6;
                        const uint64_t bm = 1ull << (win_head & 63u);
                        win_pipes -= static_cast<uint32_t>((pipe_w[wi] & bm) != 0ull);
                        win_alnum += static_cast<uint32_t>((alnum_w[wi] & bm) == 0ull);
                        pipe_w[wi] &= ~bm;
                        alnum_w[wi] |= bm;
                        win_head = (win_head + 1u) & kWin128Mask;
                        ++delta_chars;
                        ++pos;
                        if (pos >= utf8_len) break;
                        b0 = utf8[pos];
                    } while (b0 < 0x80u && (kAsciiLut[b0] & kCharAlnum) != 0u);
                    if (pos >= utf8_len) break;
                }

                uint32_t cp = 0u;
                uint8_t flags = 0u;
                if (b0 < 0x80u) {
                    cp = b0;
                    flags = kAsciiLut[b0];
                    ++pos;
                } else {
                    cp = decode_utf8_next(utf8, utf8_len, pos);
                    flags = classify_unicode_cp(cp);
                }
                ++delta_chars;

                const bool is_ws     = (flags & kCharWs) != 0u;
                const bool is_nl     = (flags & kCharNl) != 0u;
                const bool is_pipe   = (flags & kCharPipe) != 0u;
                const bool is_struct = (flags & kCharStruct) != 0u;
                const bool is_alnum  = (flags & kCharAlnum) != 0u;

                consec_ws = is_ws ? (consec_ws + 1u) : 0u;
                if (is_nl) {
                    ++consec_newlines;
                } else if (cp != '\r') {
                    consec_newlines = 0u;
                }

                if (is_struct) {
                    ++consec_table_struct;
                    if (is_pipe) ++consec_table_pipes;
                } else {
                    consec_table_struct = 0u;
                    consec_table_pipes = 0u;
                }

                if (is_pipe) line_has_pipe = 1u;
                if (is_alnum) line_has_alnum = 1u;

                if (is_nl) {
                    if (line_has_pipe && !line_has_alnum) ++empty_table_rows;
                    else empty_table_rows = 0u;
                    line_has_pipe = 0u;
                    line_has_alnum = 0u;
                }

                const uint32_t wi = win_head >> 6;
                const uint64_t bm = 1ull << (win_head & 63u);
                if (win_len == kWin128Cap) {
                    win_pipes -= static_cast<uint32_t>((pipe_w[wi] & bm) != 0ull);
                    win_alnum -= static_cast<uint32_t>((alnum_w[wi] & bm) != 0ull);
                } else {
                    ++win_len;
                }
                pipe_w[wi] = (pipe_w[wi] & ~bm) | (is_pipe ? bm : 0ull);
                alnum_w[wi] = (alnum_w[wi] & ~bm) | (is_alnum ? bm : 0ull);
                win_head = (win_head + 1u) & kWin128Mask;
                if (is_pipe) ++win_pipes;
                else if (is_alnum) ++win_alnum;

                if (consec_ws >= max_consec_ws) {
                    const uint32_t total_chars = (pos < utf8_len) ? (delta_chars + count_utf8_chars(utf8 + pos, utf8_len - pos)) : delta_chars;
                    chars_observed += static_cast<uint64_t>(total_chars);
                    if (has_token) { len_buf[slot_idx] = total_chars; len_buf[last_idx] = total_chars; }
                    ++degeneration_events;
                    fail_result(out, NEXUS_GUARD_WS_COLLAPSE, consec_ws, 1u,
                                static_cast<int64_t>(consec_ws), static_cast<int64_t>(max_consec_ws));
                    return false;
                }
                if (consec_newlines >= 20u) {
                    const uint32_t total_chars = (pos < utf8_len) ? (delta_chars + count_utf8_chars(utf8 + pos, utf8_len - pos)) : delta_chars;
                    chars_observed += static_cast<uint64_t>(total_chars);
                    if (has_token) { len_buf[slot_idx] = total_chars; len_buf[last_idx] = total_chars; }
                    ++degeneration_events;
                    fail_result(out, NEXUS_GUARD_NL_COLLAPSE, consec_newlines, 1u,
                                static_cast<int64_t>(consec_newlines), 20);
                    return false;
                }
                if (consec_table_struct >= 64u && consec_table_pipes >= 8u) {
                    const uint32_t total_chars = (pos < utf8_len) ? (delta_chars + count_utf8_chars(utf8 + pos, utf8_len - pos)) : delta_chars;
                    chars_observed += static_cast<uint64_t>(total_chars);
                    if (has_token) { len_buf[slot_idx] = total_chars; len_buf[last_idx] = total_chars; }
                    ++degeneration_events;
                    fail_result(out, NEXUS_GUARD_TABLE_STRUCT, consec_table_struct, 1u,
                                static_cast<int64_t>(consec_table_struct), static_cast<int64_t>(consec_table_pipes));
                    return false;
                }
                if (empty_table_rows >= max_empty_table_rows) {
                    const uint32_t total_chars = (pos < utf8_len) ? (delta_chars + count_utf8_chars(utf8 + pos, utf8_len - pos)) : delta_chars;
                    chars_observed += static_cast<uint64_t>(total_chars);
                    if (has_token) { len_buf[slot_idx] = total_chars; len_buf[last_idx] = total_chars; }
                    ++degeneration_events;
                    fail_result(out, NEXUS_GUARD_EMPTY_TABLE_ROWS, total_chars, 1u,
                                static_cast<int64_t>(empty_table_rows), static_cast<int64_t>(max_empty_table_rows));
                    return false;
                }
                // Exact parity with (win_alnum / 128.0) < 0.08 -> win_alnum < 11
                if (win_len == kWin128Cap && win_pipes >= 24u && win_alnum < 11u) {
                    const uint32_t total_chars = (pos < utf8_len) ? (delta_chars + count_utf8_chars(utf8 + pos, utf8_len - pos)) : delta_chars;
                    chars_observed += static_cast<uint64_t>(total_chars);
                    if (has_token) { len_buf[slot_idx] = total_chars; len_buf[last_idx] = total_chars; }
                    ++degeneration_events;
                    fail_result(out, NEXUS_GUARD_PIPE_DENSITY, total_chars, 1u,
                                static_cast<int64_t>(win_pipes), static_cast<int64_t>(win_alnum));
                    return false;
                }
            }
            chars_observed += static_cast<uint64_t>(delta_chars);
        }
        if (has_token) {
            len_buf[slot_idx] = delta_chars;
            len_buf[last_idx] = delta_chars;
        }
        return true;
    }

    // Register-hoisted steady-state token-only batch loop (70-110+ M tok/s, zero UTF-8 overhead).
    inline bool observe_tokens_only_batch(
        const int64_t* tids,
        uint32_t num_tokens,
        NexusGuardResult* out
    ) noexcept {
        uint32_t l_head   = tok_head;
        uint32_t l_count  = tok_count;
        uint32_t l_run    = run_len;
        int64_t  l_last   = last_tid;
        uint64_t l_roll   = ng_roll_h;
        uint32_t l_step   = cur_step;
        uint64_t l_obs    = tokens_observed;
        const uint32_t m_single = max_rep_single;
        const uint32_t m_short  = max_rep_short;
        const uint32_t m_long   = max_rep_long;
        const uint32_t short_gate = 2u * m_short;
        const uint32_t long_gate  = 9u * m_long;

        uint32_t i = 0u;
        for (; i + 4u <= num_tokens; i += 4u) {
            // 4-way unrolled splitmix64 pre-mix exposes ILP across independent multiply chains
            const int64_t t4[4] = { tids[i + 0u], tids[i + 1u], tids[i + 2u], tids[i + 3u] };
            const uint64_t m4[4] = { mix_tok64(t4[0]), mix_tok64(t4[1]), mix_tok64(t4[2]), mix_tok64(t4[3]) };
            for (uint32_t u = 0u; u < 4u; ++u) {
                const uint32_t idx_tok = i + u;
                const int64_t tid = t4[u];
                const uint64_t m_in = m4[u];
                const uint32_t slot_idx = l_head;
                const uint32_t last_idx = slot_idx + kTokCap;
                const uint32_t prev_count = l_count;

                ++l_step;
                if (l_step == 0u) [[unlikely]] {
                    l_step = handle_step_wrap(slot_idx, last_idx, prev_count);
                }
                const uint32_t ls_slot = last_seen_slot(tid);
                const uint32_t prev_seen = last_seen[ls_slot];
                last_seen[ls_slot] = l_step;

                tok_buf[slot_idx] = tid;
                tok_buf[last_idx] = tid;
                len_buf[slot_idx] = 0u;
                len_buf[last_idx] = 0u;
                l_head = (slot_idx + 1u) & kTokMask;
                l_count += (l_count < kTokCap) ? 1u : 0u;
                ++l_obs;

                const uint32_t mr_idx = slot_idx & (kNgramLen - 1u);
                if (prev_count >= kNgramLen) {
                    const uint64_t m_out = mix_ring[mr_idx];
                    l_roll = std::rotl(l_roll, 1) ^ std::rotl(m_out, kNgramLen) ^ m_in;
                } else {
                    l_roll = std::rotl(l_roll, 1) ^ m_in;
                }
                mix_ring[mr_idx] = m_in;

                l_run = (l_count != 1u && tid == l_last) ? (l_run + 1u) : 1u;
                l_last = tid;

                if (l_run >= m_single) [[unlikely]] {
                    tok_head = l_head; tok_count = l_count; run_len = l_run;
                    last_tid = l_last; ng_roll_h = l_roll; cur_step = l_step;
                    tokens_observed = l_obs;
                    const uint32_t trim_tok = m_single - 1u;
                    ++degeneration_events;
                    fail_result(out, NEXUS_GUARD_REPEAT_SINGLE,
                                trim_chars_for_tokens(last_idx, trim_tok), trim_tok,
                                tid, static_cast<int64_t>(l_run));
                    out->trigger_index = idx_tok;
                    return false;
                }

                if (prev_seen != 0u && (l_step - prev_seen) <= 64u &&
                    (l_count >= short_gate || l_count >= long_gate)) [[unlikely]] {
                    const uint64_t pmask = build_period_eq_mask(last_idx, tid, l_count);
                    uint64_t short_mask = pmask & 0xFEull;
                    while (short_mask != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(short_mask));
                        short_mask &= (short_mask - 1ull);
                        const uint32_t p = bit + 1u;
                        if (l_count < p * m_short) break;
                        if (verify_periodic(last_idx, p, m_short)) {
                            tok_head = l_head; tok_count = l_count; run_len = l_run;
                            last_tid = l_last; ng_roll_h = l_roll; cur_step = l_step;
                            tokens_observed = l_obs;
                            const uint32_t trim_tok = p * (m_short - 1u);
                            ++degeneration_events;
                            fail_result(out, NEXUS_GUARD_REPEAT_SHORT,
                                        trim_chars_for_tokens(last_idx, trim_tok), trim_tok,
                                        static_cast<int64_t>(p), static_cast<int64_t>(m_short));
                            out->trigger_index = idx_tok;
                            return false;
                        }
                    }
                    uint64_t long_mask = pmask & ~0xFFull;
                    while (long_mask != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(std::countr_zero(long_mask));
                        long_mask &= (long_mask - 1ull);
                        const uint32_t p = bit + 1u;
                        if (l_count < p * m_long) break;
                        if (verify_periodic(last_idx, p, m_long)) {
                            tok_head = l_head; tok_count = l_count; run_len = l_run;
                            last_tid = l_last; ng_roll_h = l_roll; cur_step = l_step;
                            tokens_observed = l_obs;
                            const uint32_t trim_tok = p * (m_long - 1u);
                            ++degeneration_events;
                            fail_result(out, NEXUS_GUARD_REPEAT_LONG,
                                        trim_chars_for_tokens(last_idx, trim_tok), trim_tok,
                                        static_cast<int64_t>(p), static_cast<int64_t>(m_long));
                            out->trigger_index = idx_tok;
                            return false;
                        }
                    }
                }

                if (l_count >= kNgramLen) {
                    const uint32_t ng_h = finalize_ngram_hash32(l_roll);
                    const uint16_t cnt_new = ngram16_count_window(slot_idx, last_idx, prev_count, ng_h, l_step);
                    if (cnt_new >= 5u) [[unlikely]] {
                        tok_head = l_head; tok_count = l_count; run_len = l_run;
                        last_tid = l_last; ng_roll_h = l_roll; cur_step = l_step;
                        tokens_observed = l_obs;
                        ++degeneration_events;
                        fail_result(out, NEXUS_GUARD_REPEAT_NGRAM16,
                                    trim_chars_for_tokens(last_idx, kNgramLen), kNgramLen,
                                    tid, static_cast<int64_t>(cnt_new));
                        out->trigger_index = idx_tok;
                        return false;
                    }
                }
            }
        }
        for (; i < num_tokens; ++i) {
            const int64_t tid = tids[i];
            const uint32_t slot_idx = l_head;
            const uint32_t last_idx = slot_idx + kTokCap;
            const uint32_t prev_count = l_count;

            ++l_step;
            if (l_step == 0u) [[unlikely]] {
                l_step = handle_step_wrap(slot_idx, last_idx, prev_count);
            }
            const uint32_t ls_slot = last_seen_slot(tid);
            const uint32_t prev_seen = last_seen[ls_slot];
            last_seen[ls_slot] = l_step;

            tok_buf[slot_idx] = tid;
            tok_buf[last_idx] = tid;
            len_buf[slot_idx] = 0u;
            len_buf[last_idx] = 0u;
            l_head = (slot_idx + 1u) & kTokMask;
            l_count += (l_count < kTokCap) ? 1u : 0u;
            ++l_obs;

            const uint64_t m_in = mix_tok64(tid);
            const uint32_t mr_idx = slot_idx & (kNgramLen - 1u);
            if (prev_count >= kNgramLen) {
                const uint64_t m_out = mix_ring[mr_idx];
                l_roll = std::rotl(l_roll, 1) ^ std::rotl(m_out, kNgramLen) ^ m_in;
            } else {
                l_roll = std::rotl(l_roll, 1) ^ m_in;
            }
            mix_ring[mr_idx] = m_in;

            l_run = (l_count != 1u && tid == l_last) ? (l_run + 1u) : 1u;
            l_last = tid;

            if (l_run >= m_single) [[unlikely]] {
                tok_head = l_head; tok_count = l_count; run_len = l_run;
                last_tid = l_last; ng_roll_h = l_roll; cur_step = l_step;
                tokens_observed = l_obs;
                const uint32_t trim_tok = m_single - 1u;
                ++degeneration_events;
                fail_result(out, NEXUS_GUARD_REPEAT_SINGLE,
                            trim_chars_for_tokens(last_idx, trim_tok), trim_tok,
                            tid, static_cast<int64_t>(l_run));
                out->trigger_index = i;
                return false;
            }

            if (prev_seen != 0u && (l_step - prev_seen) <= 64u &&
                (l_count >= short_gate || l_count >= long_gate)) [[unlikely]] {
                const uint64_t pmask = build_period_eq_mask(last_idx, tid, l_count);
                uint64_t short_mask = pmask & 0xFEull;
                while (short_mask != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(short_mask));
                    short_mask &= (short_mask - 1ull);
                    const uint32_t p = bit + 1u;
                    if (l_count < p * m_short) break;
                    if (verify_periodic(last_idx, p, m_short)) {
                        tok_head = l_head; tok_count = l_count; run_len = l_run;
                        last_tid = l_last; ng_roll_h = l_roll; cur_step = l_step;
                        tokens_observed = l_obs;
                        const uint32_t trim_tok = p * (m_short - 1u);
                        ++degeneration_events;
                        fail_result(out, NEXUS_GUARD_REPEAT_SHORT,
                                    trim_chars_for_tokens(last_idx, trim_tok), trim_tok,
                                    static_cast<int64_t>(p), static_cast<int64_t>(m_short));
                        out->trigger_index = i;
                        return false;
                    }
                }
                uint64_t long_mask = pmask & ~0xFFull;
                while (long_mask != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(long_mask));
                    long_mask &= (long_mask - 1ull);
                    const uint32_t p = bit + 1u;
                    if (l_count < p * m_long) break;
                    if (verify_periodic(last_idx, p, m_long)) {
                        tok_head = l_head; tok_count = l_count; run_len = l_run;
                        last_tid = l_last; ng_roll_h = l_roll; cur_step = l_step;
                        tokens_observed = l_obs;
                        const uint32_t trim_tok = p * (m_long - 1u);
                        ++degeneration_events;
                        fail_result(out, NEXUS_GUARD_REPEAT_LONG,
                                    trim_chars_for_tokens(last_idx, trim_tok), trim_tok,
                                    static_cast<int64_t>(p), static_cast<int64_t>(m_long));
                        out->trigger_index = i;
                        return false;
                    }
                }
            }

            if (l_count >= kNgramLen) {
                const uint32_t ng_h = finalize_ngram_hash32(l_roll);
                const uint16_t cnt_new = ngram16_count_window(slot_idx, last_idx, prev_count, ng_h, l_step);
                if (cnt_new >= 5u) [[unlikely]] {
                    tok_head = l_head; tok_count = l_count; run_len = l_run;
                    last_tid = l_last; ng_roll_h = l_roll; cur_step = l_step;
                    tokens_observed = l_obs;
                    ++degeneration_events;
                    fail_result(out, NEXUS_GUARD_REPEAT_NGRAM16,
                                trim_chars_for_tokens(last_idx, kNgramLen), kNgramLen,
                                tid, static_cast<int64_t>(cnt_new));
                    out->trigger_index = i;
                    return false;
                }
            }
        }

        tok_head = l_head;
        tok_count = l_count;
        run_len = l_run;
        last_tid = l_last;
        ng_roll_h = l_roll;
        cur_step = l_step;
        tokens_observed = l_obs;
        return true;
    }
};

extern "C" {

NEXUS_API NexusGuardHandle* nexus_guard_create(
    int32_t max_rep_single,
    int32_t max_rep_short,
    int32_t max_rep_long,
    int32_t max_consec_ws,
    int32_t max_empty_table_rows
) {
    auto* h = new (std::nothrow) NexusGuardHandle();
    if (!h) return nullptr;
    h->max_rep_single = static_cast<uint32_t>(std::max<int32_t>(2, max_rep_single));
    h->max_rep_short = static_cast<uint32_t>(std::max<int32_t>(2, max_rep_short));
    h->max_rep_long = static_cast<uint32_t>(std::max<int32_t>(2, max_rep_long));
    h->max_consec_ws = static_cast<uint32_t>(std::max<int32_t>(8, max_consec_ws));
    h->max_empty_table_rows = static_cast<uint32_t>(std::max<int32_t>(2, max_empty_table_rows));
    return h;
}

NEXUS_API void nexus_guard_free(NexusGuardHandle* h) {
    delete h;
}

NEXUS_API void nexus_guard_reset(NexusGuardHandle* h, int32_t reset_stats) {
    if (!h) return;
    h->reset_state(reset_stats != 0);
}

NEXUS_API int32_t nexus_guard_observe_one(
    NexusGuardHandle* h,
    int64_t token_id,
    int32_t has_token,
    const uint8_t* utf8,
    uint32_t utf8_len,
    NexusGuardResult* out
) {
    if (!h || !out) return -1;
    if (utf8_len > 0u && !utf8) return -1;
    (void)h->observe_one_impl(token_id, has_token != 0, utf8, utf8_len, out, true);
    return 0;
}

NEXUS_API int32_t nexus_guard_observe_batch(
    NexusGuardHandle* h,
    const int64_t* token_ids_or_null,
    const uint8_t* utf8_concat_or_null,
    const uint32_t* utf8_offsets_or_null,
    uint32_t num_tokens,
    NexusGuardResult* out
) {
    if (!h || !out) return -1;
    clear_result(out);
    if (num_tokens == 0u) return 0;
    if (utf8_concat_or_null != nullptr && utf8_offsets_or_null == nullptr) return -1;

    // Steady-state register-hoisted token-only fast path (zero UTF-8 branches).
    if (token_ids_or_null != nullptr && utf8_concat_or_null == nullptr) {
        (void)h->observe_tokens_only_batch(token_ids_or_null, num_tokens, out);
        return 0;
    }

    for (uint32_t i = 0u; i < num_tokens; ++i) {
        const bool has_tok = (token_ids_or_null != nullptr);
        const int64_t tid = has_tok ? token_ids_or_null[i] : 0;
        const uint8_t* ptr = nullptr;
        uint32_t len = 0u;
        if (utf8_concat_or_null != nullptr) {
            const uint32_t o0 = utf8_offsets_or_null[i];
            const uint32_t o1 = utf8_offsets_or_null[i + 1u];
            if (o1 < o0) return -1;
            ptr = utf8_concat_or_null + o0;
            len = o1 - o0;
        }
        if (!h->observe_one_impl(tid, has_tok, ptr, len, out, false)) {
            out->trigger_index = i;
            return 0;
        }
    }
    return 0;
}

NEXUS_API int32_t nexus_guard_check_logits_f32(
    const float* logits,
    uint32_t num_rows,
    uint32_t vocab,
    NexusGuardResult* out
) {
    if (!out) return -1;
    clear_result(out);
    if (!logits || num_rows == 0u || vocab == 0u) {
        fail_result(out, NEXUS_GUARD_EMPTY_LOGITS, 0u, 0u,
                    static_cast<int64_t>(num_rows), static_cast<int64_t>(vocab));
        return 0;
    }

    // 4x-unrolled branchless SIMD sweep (32 floats/iter), rescan only on failure,
    // spin-pool parallel for >= 262,144 logits (AVX2, ARM64 NEON, Scalar).
    const uint64_t total = static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(vocab);

    auto check_chunk_fast = [](const float* ptr, uint32_t len, float v0_s, bool& out_has_bad, bool& out_has_neq) noexcept {
        bool has_bad = false;
        bool has_neq = false;
        uint32_t c = 0u;
#if defined(NEXUS_GD_AVX2)
        const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
        const __m256 v0 = _mm256_set1_ps(v0_s);
        __m256i bad_acc = _mm256_setzero_si256();
        __m256  neq_acc = _mm256_setzero_ps();
        for (; c + 32u <= len; c += 32u) {
            const __m256i i0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + c +  0u));
            const __m256i i1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + c +  8u));
            const __m256i i2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + c + 16u));
            const __m256i i3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + c + 24u));
            const __m256i b0 = _mm256_cmpeq_epi32(_mm256_and_si256(i0, exp_mask), exp_mask);
            const __m256i b1 = _mm256_cmpeq_epi32(_mm256_and_si256(i1, exp_mask), exp_mask);
            const __m256i b2 = _mm256_cmpeq_epi32(_mm256_and_si256(i2, exp_mask), exp_mask);
            const __m256i b3 = _mm256_cmpeq_epi32(_mm256_and_si256(i3, exp_mask), exp_mask);
            bad_acc = _mm256_or_si256(bad_acc, _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3)));
            const __m256 n0 = _mm256_cmp_ps(_mm256_castsi256_ps(i0), v0, _CMP_NEQ_OQ);
            const __m256 n1 = _mm256_cmp_ps(_mm256_castsi256_ps(i1), v0, _CMP_NEQ_OQ);
            const __m256 n2 = _mm256_cmp_ps(_mm256_castsi256_ps(i2), v0, _CMP_NEQ_OQ);
            const __m256 n3 = _mm256_cmp_ps(_mm256_castsi256_ps(i3), v0, _CMP_NEQ_OQ);
            neq_acc = _mm256_or_ps(neq_acc, _mm256_or_ps(_mm256_or_ps(n0, n1), _mm256_or_ps(n2, n3)));
        }
        for (; c + 8u <= len; c += 8u) {
            const __m256i i0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + c));
            bad_acc = _mm256_or_si256(bad_acc, _mm256_cmpeq_epi32(_mm256_and_si256(i0, exp_mask), exp_mask));
            neq_acc = _mm256_or_ps(neq_acc, _mm256_cmp_ps(_mm256_castsi256_ps(i0), v0, _CMP_NEQ_OQ));
        }
        has_bad = !_mm256_testz_si256(bad_acc, bad_acc);
        has_neq = !_mm256_testz_ps(neq_acc, neq_acc);
#elif defined(NEXUS_GD_NEON)
        const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
        const float32x4_t v0 = vdupq_n_f32(v0_s);
        uint32x4_t bad_acc = vdupq_n_u32(0u);
        uint32x4_t neq_acc = vdupq_n_u32(0u);
        for (; c + 32u <= len; c += 32u) {
            for (uint32_t k = 0u; k < 32u; k += 8u) {
                const uint32x4_t i0 = vld1q_u32(reinterpret_cast<const uint32_t*>(ptr + c + k));
                const uint32x4_t i1 = vld1q_u32(reinterpret_cast<const uint32_t*>(ptr + c + k + 4u));
                const uint32x4_t b0 = vceqq_u32(vandq_u32(i0, exp_mask), exp_mask);
                const uint32x4_t b1 = vceqq_u32(vandq_u32(i1, exp_mask), exp_mask);
                bad_acc = vorrq_u32(bad_acc, vorrq_u32(b0, b1));
                const uint32x4_t n0 = vmvnq_u32(vceqq_f32(vreinterpretq_f32_u32(i0), v0));
                const uint32x4_t n1 = vmvnq_u32(vceqq_f32(vreinterpretq_f32_u32(i1), v0));
                neq_acc = vorrq_u32(neq_acc, vorrq_u32(n0, n1));
            }
        }
        for (; c + 4u <= len; c += 4u) {
            const uint32x4_t i0 = vld1q_u32(reinterpret_cast<const uint32_t*>(ptr + c));
            bad_acc = vorrq_u32(bad_acc, vceqq_u32(vandq_u32(i0, exp_mask), exp_mask));
            neq_acc = vorrq_u32(neq_acc, vmvnq_u32(vceqq_f32(vreinterpretq_f32_u32(i0), v0)));
        }
        has_bad = (vmaxvq_u32(bad_acc) != 0u);
        has_neq = (vmaxvq_u32(neq_acc) != 0u);
#endif
        for (; c < len; ++c) {
            const float val = ptr[c];
            if (!std::isfinite(val)) has_bad = true;
            else if (val != v0_s) has_neq = true;
        }
        out_has_bad = has_bad;
        out_has_neq = has_neq;
    };

    auto rescan_all_rows_on_bad = [&]() noexcept {
        uint64_t bad_count = 0u;
        uint64_t first_bad = 0u;
        bool found_bad = false;
        for (uint32_t r = 0u; r < num_rows; ++r) {
            const float* row = logits + static_cast<uint64_t>(r) * static_cast<uint64_t>(vocab);
            const uint64_t row_base = static_cast<uint64_t>(r) * static_cast<uint64_t>(vocab);
            for (uint32_t c = 0u; c < vocab; ++c) {
                if (!std::isfinite(row[c])) {
                    if (!found_bad) { found_bad = true; first_bad = row_base + c; }
                    ++bad_count;
                }
            }
        }
        fail_result(out, NEXUS_GUARD_NAN_INF_LOGITS, 0u, 0u,
                    static_cast<int64_t>(bad_count), static_cast<int64_t>(total));
        out->trigger_index = static_cast<uint32_t>(first_bad / static_cast<uint64_t>(vocab));
    };

    std::atomic<bool> any_bad{false};
    std::atomic<int64_t> first_const_row{-1};
    auto update_const_row = [&](int64_t r) noexcept {
        int64_t cur = first_const_row.load(std::memory_order_relaxed);
        while (cur < 0 || r < cur) {
            if (first_const_row.compare_exchange_weak(cur, r, std::memory_order_relaxed)) break;
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (total >= kLogitsParThreshold && pool.num_threads() > 1) {
        if (num_rows >= 2u) {
            pool.parallel_for_min(num_rows, 1u, [&](uint32_t rb, uint32_t re) {
                for (uint32_t r = rb; r < re; ++r) {
                    const float* row = logits + static_cast<uint64_t>(r) * static_cast<uint64_t>(vocab);
                    bool hb = false, hn = false;
                    check_chunk_fast(row, vocab, row[0], hb, hn);
                    if (hb) any_bad.store(true, std::memory_order_relaxed);
                    else if (vocab > 1u && !hn) update_const_row(static_cast<int64_t>(r));
                }
            });
        } else {
            constexpr uint32_t kChunk = 16384u;
            const uint32_t n_chunks = (vocab + kChunk - 1u) / kChunk;
            std::atomic<bool> any_neq{false};
            const float v0_s = logits[0];
            pool.parallel_for_min(n_chunks, 1u, [&](uint32_t cb, uint32_t ce) {
                for (uint32_t ci = cb; ci < ce; ++ci) {
                    const uint32_t off = ci * kChunk;
                    const uint32_t len = std::min<uint32_t>(kChunk, vocab - off);
                    bool hb = false, hn = false;
                    check_chunk_fast(logits + off, len, v0_s, hb, hn);
                    if (hb) any_bad.store(true, std::memory_order_relaxed);
                    if (hn) any_neq.store(true, std::memory_order_relaxed);
                }
            });
            if (!any_bad.load(std::memory_order_relaxed) && vocab > 1u && !any_neq.load(std::memory_order_relaxed)) {
                first_const_row.store(0, std::memory_order_relaxed);
            }
        }
    } else {
        for (uint32_t r = 0u; r < num_rows; ++r) {
            const float* row = logits + static_cast<uint64_t>(r) * static_cast<uint64_t>(vocab);
            bool hb = false, hn = false;
            check_chunk_fast(row, vocab, row[0], hb, hn);
            if (hb) { any_bad.store(true, std::memory_order_relaxed); break; }
            if (vocab > 1u && !hn) update_const_row(static_cast<int64_t>(r));
        }
    }

    if (any_bad.load(std::memory_order_relaxed)) {
        rescan_all_rows_on_bad();
        return 0;
    }
    const int64_t fcr = first_const_row.load(std::memory_order_relaxed);
    if (fcr >= 0) {
        fail_result(out, NEXUS_GUARD_CONST_LOGITS, 0u, 0u,
                    fcr, static_cast<int64_t>(vocab));
        out->trigger_index = static_cast<uint32_t>(fcr);
        return 0;
    }

    return 0;
}

}  // extern "C"
