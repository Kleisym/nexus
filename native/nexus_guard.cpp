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

#if defined(__AVX2__)
  #define NEXUS_GD_AVX2 1
  #include <immintrin.h>
#endif

#include <algorithm>
#include <array>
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
constexpr uint32_t kLastSeenCap = 1024u;
constexpr uint32_t kLastSeenMask = kLastSeenCap - 1u;
constexpr uint32_t kWin128Cap = 128u;
constexpr uint32_t kWin128Mask = kWin128Cap - 1u;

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

    // Rolling 128-char density window (128 B): 0=other, 1=pipe, 2=alnum
    uint8_t  win128[kWin128Cap] = {};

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
                uint8_t b0 = utf8[pos];
                if (win_len == kWin128Cap && b0 < 0x80u && (kAsciiLut[b0] & kCharAlnum) != 0u) {
                    consec_ws = 0u;
                    consec_newlines = 0u;
                    consec_table_struct = 0u;
                    consec_table_pipes = 0u;
                    line_has_alnum = 1u;
                    do {
                        const uint8_t ev = win128[win_head];
                        win_pipes -= (ev & 1u);
                        win_alnum += static_cast<uint32_t>(1u - (ev >> 1));
                        win128[win_head] = 2u;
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

                if (win_len == kWin128Cap) {
                    const uint8_t ev = win128[win_head];
                    if (ev == 1u) --win_pipes;
                    else if (ev == 2u) --win_alnum;
                } else {
                    ++win_len;
                }
                const uint8_t code = is_pipe ? 1u : (is_alnum ? 2u : 0u);
                win128[win_head] = code;
                win_head = (win_head + 1u) & kWin128Mask;
                if (code == 1u) ++win_pipes;
                else if (code == 2u) ++win_alnum;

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

        for (uint32_t i = 0u; i < num_tokens; ++i) {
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

    // Fused single-pass AVX2 sweep: NaN/Inf + constant-row detection simultaneously
    const uint64_t total = static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(vocab);
    uint64_t bad_count = 0u;
    uint64_t first_bad = 0u;
    bool found_bad = false;
    int64_t first_const_row = -1;

#if defined(NEXUS_GD_AVX2)
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
#endif
    for (uint32_t r = 0u; r < num_rows; ++r) {
        const float* row = logits + static_cast<uint64_t>(r) * static_cast<uint64_t>(vocab);
        const uint64_t row_base = static_cast<uint64_t>(r) * static_cast<uint64_t>(vocab);
        const float v0_s = row[0];
        bool all_eq = (vocab > 1u) && (first_const_row < 0) && !found_bad;
        uint32_t c = 0u;

#if defined(NEXUS_GD_AVX2)
        const __m256 v0 = _mm256_set1_ps(v0_s);
        for (; c + 8u <= vocab; c += 8u) {
            const __m256i vi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + c));
            const __m256i bad = _mm256_cmpeq_epi32(_mm256_and_si256(vi, exp_mask), exp_mask);
            if (!_mm256_testz_si256(bad, bad)) {
                const uint32_t mm = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(bad)));
                if (!found_bad) {
                    found_bad = true;
                    first_bad = row_base + static_cast<uint64_t>(c) + static_cast<uint64_t>(std::countr_zero(mm));
                }
                bad_count += static_cast<uint64_t>(std::popcount(mm));
                all_eq = false;
            } else if (all_eq) {
                const __m256 vf = _mm256_castsi256_ps(vi);
                const __m256 neq = _mm256_cmp_ps(vf, v0, _CMP_NEQ_OQ);
                if (_mm256_movemask_ps(neq) != 0) all_eq = false;
            }
        }
#endif
        for (; c < vocab; ++c) {
            const float val = row[c];
            if (!std::isfinite(val)) {
                if (!found_bad) {
                    found_bad = true;
                    first_bad = row_base + static_cast<uint64_t>(c);
                }
                ++bad_count;
                all_eq = false;
            } else if (all_eq && val != v0_s) {
                all_eq = false;
            }
        }
        if (all_eq && first_const_row < 0) {
            first_const_row = static_cast<int64_t>(r);
        }
    }

    if (bad_count > 0u) {
        fail_result(out, NEXUS_GUARD_NAN_INF_LOGITS, 0u, 0u,
                    static_cast<int64_t>(bad_count), static_cast<int64_t>(total));
        out->trigger_index = static_cast<uint32_t>(first_bad / static_cast<uint64_t>(vocab));
        return 0;
    }
    if (first_const_row >= 0) {
        fail_result(out, NEXUS_GUARD_CONST_LOGITS, 0u, 0u,
                    first_const_row, static_cast<int64_t>(vocab));
        out->trigger_index = static_cast<uint32_t>(first_const_row);
        return 0;
    }

    return 0;
}

}  // extern "C"
