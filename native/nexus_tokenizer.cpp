/*
 * NEXUS v49.0 SOVEREIGN — Standalone Native C++20 Tokenizer
 *
 * Supports:
 *   - NEXUS_TOK_MODE_BPE      (0): Rank-ordered BPE merges + UTF-8 codepoint / <0xXX> byte fallback
 *   - NEXUS_TOK_MODE_BYTE_BPE (1): Exact GPT-2 256-byte printable Unicode bijection + rank-ordered BPE
 *   - NEXUS_TOK_MODE_UNIGRAM  (2): SentencePiece-style Viterbi DP with U+2581 space substitution + <0xXX> fallback
 *
 * Zero external dependencies. Strict portable C++20 (MSVC / GCC / Clang / Android NDK).
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif

#include "nexus_c_api.h"
#include "nexus_gguf_reader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
  #include <immintrin.h>
  #define NEXUS_TOK_HAS_AVX2 1
#else
  #define NEXUS_TOK_HAS_AVX2 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
  #include <arm_neon.h>
  #define NEXUS_TOK_HAS_NEON 1
#else
  #define NEXUS_TOK_HAS_NEON 0
#endif

namespace {

static constexpr const char* kSpmSpace = "\xE2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK
static constexpr size_t kSpmSpaceLen = 3u;

inline uint64_t pack_pair(int32_t left_id, int32_t right_id) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(left_id)) << 32u) |
           static_cast<uint64_t>(static_cast<uint32_t>(right_id));
}

inline void append_utf8_cp(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Decodes one UTF-8 codepoint. Returns false on invalid sequence (advances pos by 1).
inline bool decode_utf8_one(const char* s, size_t len, size_t& pos, uint32_t& out_cp, size_t& out_step) noexcept {
    if (pos >= len) {
        out_cp = 0u;
        out_step = 0u;
        return false;
    }
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        out_cp = b0;
        out_step = 1u;
        pos += 1u;
        return true;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < len) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                                static_cast<uint32_t>(b1 & 0x3Fu);
            if (cp >= 0x80u) {
                out_cp = cp;
                out_step = 2u;
                pos += 2u;
                return true;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2u < len) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                                static_cast<uint32_t>(b2 & 0x3Fu);
            if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                out_cp = cp;
                out_step = 3u;
                pos += 3u;
                return true;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3u < len) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(s[pos + 2u]);
        const uint8_t b3 = static_cast<uint8_t>(s[pos + 3u]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 12u) |
                                (static_cast<uint32_t>(b2 & 0x3Fu) << 6u) |
                                static_cast<uint32_t>(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                out_cp = cp;
                out_step = 4u;
                pos += 4u;
                return true;
            }
        }
    }
    out_cp = b0;
    out_step = 1u;
    pos += 1u;
    return false;
}

inline int hex_digit_val(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Parses "<0xXX>" byte fallback token strings.
inline bool parse_byte_token(std::string_view sv, uint8_t& out_byte) noexcept {
    if (sv.size() != 6u) return false;
    if (sv[0] != '<' || sv[1] != '0' || (sv[2] != 'x' && sv[2] != 'X') || sv[5] != '>') return false;
    const int hi = hex_digit_val(sv[3]);
    const int lo = hex_digit_val(sv[4]);
    if (hi < 0 || lo < 0) return false;
    out_byte = static_cast<uint8_t>((hi << 4) | lo);
    return true;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

struct BpeNode {
    int32_t tok = 0;
    int32_t prev = -1;
    int32_t next = -1;
    uint32_t ver = 0u;
    bool alive = true;
};

struct BpeCand {
    uint32_t rank = 0u;
    int32_t left_idx = 0;
    int32_t right_idx = 0;
    uint32_t left_ver = 0u;
    uint32_t right_ver = 0u;
    int32_t merged_id = 0;

    bool operator>(const BpeCand& o) const noexcept {
        if (rank != o.rank) return rank > o.rank;
        return left_idx > o.left_idx;
    }
};

} // namespace

struct NexusTokenizer {
    uint32_t mode = NEXUS_TOK_MODE_BPE;
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string_view, int32_t> tok_to_id;
    std::vector<float> scores;
    std::unordered_map<uint64_t, uint32_t> merge_ranks;
    std::unordered_map<uint64_t, int32_t> merge_result;
    std::array<int32_t, 256> byte_tok_ids{};
    std::array<std::string, 256> byte_to_gpt2{};
    std::unordered_map<uint32_t, uint8_t> gpt2_cp_to_byte;
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t unk_id = -1;
    int32_t pad_id = -1;
    size_t max_tok_len = 0u;
    bool has_spm_space = false;
    bool add_space_prefix = false;
    float unk_penalty = -10.0f;

    NexusTokenizer() {
        byte_tok_ids.fill(-1);
        init_gpt2_byte_map();
    }

    void init_gpt2_byte_map() {
        std::array<bool, 256> direct{};
        direct.fill(false);
        for (uint32_t b = 33u; b <= 126u; ++b) direct[b] = true;
        for (uint32_t b = 161u; b <= 172u; ++b) direct[b] = true;
        for (uint32_t b = 174u; b <= 255u; ++b) direct[b] = true;

        uint32_t extra = 0u;
        gpt2_cp_to_byte.reserve(256u);
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint32_t cp = direct[b] ? b : (256u + extra++);
            byte_to_gpt2[b].clear();
            append_utf8_cp(cp, byte_to_gpt2[b]);
            gpt2_cp_to_byte[cp] = static_cast<uint8_t>(b);
        }
    }

    bool is_special(int32_t id) const noexcept {
        if (id < 0) return false;
        return (bos_id >= 0 && id == bos_id) ||
               (eos_id >= 0 && id == eos_id) ||
               (pad_id >= 0 && id == pad_id);
    }

    void run_bpe_merges(std::vector<int32_t>& seq) const {
        if (seq.size() < 2u || merge_ranks.empty()) return;
        const size_t n = seq.size();
        std::vector<BpeNode> nodes(n);
        for (size_t i = 0u; i < n; ++i) {
            nodes[i].tok = seq[i];
            nodes[i].prev = (i == 0u) ? -1 : static_cast<int32_t>(i - 1u);
            nodes[i].next = (i + 1u == n) ? -1 : static_cast<int32_t>(i + 1u);
            nodes[i].ver = 0u;
            nodes[i].alive = true;
        }

        std::priority_queue<BpeCand, std::vector<BpeCand>, std::greater<BpeCand>> pq;
        auto push_pair = [&](int32_t li, int32_t ri) {
            if (li < 0 || ri < 0) return;
            const uint64_t key = pack_pair(nodes[static_cast<size_t>(li)].tok,
                                           nodes[static_cast<size_t>(ri)].tok);
            auto rit = merge_ranks.find(key);
            if (rit == merge_ranks.end()) return;
            auto mid_it = merge_result.find(key);
            if (mid_it == merge_result.end()) return;
            pq.push(BpeCand{
                rit->second,
                li,
                ri,
                nodes[static_cast<size_t>(li)].ver,
                nodes[static_cast<size_t>(ri)].ver,
                mid_it->second
            });
        };

        for (size_t i = 0u; i + 1u < n; ++i) {
            push_pair(static_cast<int32_t>(i), static_cast<int32_t>(i + 1u));
        }

        while (!pq.empty()) {
            const BpeCand c = pq.top();
            pq.pop();
            BpeNode& ln = nodes[static_cast<size_t>(c.left_idx)];
            BpeNode& rn = nodes[static_cast<size_t>(c.right_idx)];
            if (!ln.alive || !rn.alive) continue;
            if (ln.ver != c.left_ver || rn.ver != c.right_ver) continue;
            if (ln.next != c.right_idx || rn.prev != c.left_idx) continue;

            ln.tok = c.merged_id;
            ln.ver += 1u;
            ln.next = rn.next;
            rn.alive = false;
            rn.ver += 1u;
            if (ln.next >= 0) {
                nodes[static_cast<size_t>(ln.next)].prev = c.left_idx;
            }
            push_pair(ln.prev, c.left_idx);
            push_pair(c.left_idx, ln.next);
        }

        seq.clear();
        int32_t cur = 0;
        while (cur >= 0 && !nodes[static_cast<size_t>(cur)].alive) {
            cur = nodes[static_cast<size_t>(cur)].next;
        }
        for (; cur >= 0; cur = nodes[static_cast<size_t>(cur)].next) {
            if (nodes[static_cast<size_t>(cur)].alive) {
                seq.push_back(nodes[static_cast<size_t>(cur)].tok);
            }
        }
    }

    void push_fallback_byte(uint8_t b, std::vector<int32_t>& seq) const {
        if (byte_tok_ids[b] >= 0) {
            seq.push_back(byte_tok_ids[b]);
        } else if (unk_id >= 0) {
            seq.push_back(unk_id);
        }
    }

    void encode_bpe(const char* text, size_t text_len, std::vector<int32_t>& seq) const {
        size_t pos = 0u;
        while (pos < text_len) {
            const size_t start = pos;
            uint32_t cp = 0u;
            size_t step = 0u;
            const bool valid = decode_utf8_one(text, text_len, pos, cp, step);
            if (valid) {
                const std::string_view sv(text + start, step);
                auto it = tok_to_id.find(sv);
                if (it != tok_to_id.end()) {
                    seq.push_back(it->second);
                    continue;
                }
            }
            // Fall back to byte tokens (<0xXX>) or unk_id.
            bool any_byte = false;
            for (size_t k = 0u; k < step; ++k) {
                const uint8_t b = static_cast<uint8_t>(text[start + k]);
                if (byte_tok_ids[b] >= 0) {
                    seq.push_back(byte_tok_ids[b]);
                    any_byte = true;
                } else {
                    any_byte = false;
                    break;
                }
            }
            if (!any_byte) {
                if (unk_id >= 0) {
                    seq.push_back(unk_id);
                } else {
                    for (size_t k = 0u; k < step; ++k) {
                        push_fallback_byte(static_cast<uint8_t>(text[start + k]), seq);
                    }
                }
            }
        }
        run_bpe_merges(seq);
    }

    void encode_byte_bpe(const char* text, size_t text_len, std::vector<int32_t>& seq) const {
        seq.reserve(seq.size() + text_len);
        for (size_t i = 0u; i < text_len; ++i) {
            const uint8_t b = static_cast<uint8_t>(text[i]);
            const std::string_view mapped(byte_to_gpt2[b]);
            auto it = tok_to_id.find(mapped);
            if (it != tok_to_id.end()) {
                seq.push_back(it->second);
            } else {
                push_fallback_byte(b, seq);
            }
        }
        run_bpe_merges(seq);
    }

    void encode_unigram(const char* text, size_t text_len, std::vector<int32_t>& seq) const {
        if (text_len == 0u) return;
        std::string norm;
        norm.reserve(text_len + 16u);
        if (add_space_prefix) {
            norm.append(kSpmSpace, kSpmSpaceLen);
        }
        if (has_spm_space) {
            for (size_t i = 0u; i < text_len; ++i) {
                if (text[i] == ' ') {
                    norm.append(kSpmSpace, kSpmSpaceLen);
                } else {
                    norm.push_back(text[i]);
                }
            }
        } else {
            norm.append(text, text_len);
        }

        const size_t n = norm.size();
        constexpr double kNegInf = -1e300;
        std::vector<double> dp(n + 1u, kNegInf);
        std::vector<int32_t> prev_pos(n + 1u, -1);
        std::vector<int32_t> prev_tok(n + 1u, -1);
        dp[0] = 0.0;

        // Precompute UTF-8 codepoint boundaries to support clean unk fallback per codepoint.
        std::vector<size_t> cp_step(n, 0u);
        for (size_t p = 0u; p < n; ) {
            size_t st = p;
            uint32_t cp = 0u;
            size_t step = 0u;
            (void)decode_utf8_one(norm.data(), n, p, cp, step);
            cp_step[st] = (step > 0u) ? step : 1u;
        }

        const size_t scan_cap = std::max<size_t>(1u, max_tok_len);
        for (size_t i = 0u; i < n; ++i) {
            if (dp[i] <= kNegInf * 0.5) continue;
            const size_t lim = std::min<size_t>(scan_cap, n - i);
            bool matched_cp = false;
            const size_t cstep = cp_step[i];
            for (size_t l = 1u; l <= lim; ++l) {
                const std::string_view sv(norm.data() + i, l);
                auto it = tok_to_id.find(sv);
                if (it == tok_to_id.end()) continue;
                const int32_t tid = it->second;
                if (is_special(tid)) continue;
                if (tid == unk_id) continue;
                const double sc = (static_cast<size_t>(tid) < scores.size())
                    ? static_cast<double>(scores[static_cast<size_t>(tid)])
                    : 0.0;
                const double cand = dp[i] + sc;
                if (cand > dp[i + l]) {
                    dp[i + l] = cand;
                    prev_pos[i + l] = static_cast<int32_t>(i);
                    prev_tok[i + l] = tid;
                }
                if (l >= cstep) matched_cp = true;
            }
            // Byte fallback (<0xXX>) transition for single raw byte.
            const uint8_t b = static_cast<uint8_t>(norm[i]);
            if (byte_tok_ids[b] >= 0) {
                const int32_t btid = byte_tok_ids[b];
                double bsc = (static_cast<size_t>(btid) < scores.size())
                    ? static_cast<double>(scores[static_cast<size_t>(btid)])
                    : static_cast<double>(unk_penalty);
                if (bsc >= 0.0) {
                    bsc = static_cast<double>(unk_penalty) - 1.0;
                }
                const double cand = dp[i] + bsc;
                if (cand > dp[i + 1u]) {
                    dp[i + 1u] = cand;
                    prev_pos[i + 1u] = static_cast<int32_t>(i);
                    prev_tok[i + 1u] = btid;
                }
            }
            // UNK fallback per UTF-8 codepoint if no real token covers at least that codepoint.
            if (!matched_cp && cstep > 0u && i + cstep <= n && unk_id >= 0) {
                const double cand = dp[i] + static_cast<double>(unk_penalty);
                if (cand > dp[i + cstep]) {
                    dp[i + cstep] = cand;
                    prev_pos[i + cstep] = static_cast<int32_t>(i);
                    prev_tok[i + cstep] = unk_id;
                }
            }
        }

        if (dp[n] <= kNegInf * 0.5) {
            for (size_t i = 0u; i < n; ++i) {
                push_fallback_byte(static_cast<uint8_t>(norm[i]), seq);
            }
            return;
        }

        std::vector<int32_t> rev;
        size_t cur = n;
        while (cur > 0u) {
            const int32_t p = prev_pos[cur];
            const int32_t t = prev_tok[cur];
            if (p < 0 || static_cast<size_t>(p) >= cur) break;
            if (t >= 0) rev.push_back(t);
            cur = static_cast<size_t>(p);
        }
        std::reverse(rev.begin(), rev.end());
        seq.insert(seq.end(), rev.begin(), rev.end());
    }

    void build_indexes(
        const std::vector<std::string>& merges_list,
        int32_t add_space_prefix_override
    ) {
        tok_to_id.clear();
        tok_to_id.reserve(id_to_tok.size() * 2u + 16u);
        byte_tok_ids.fill(-1);
        max_tok_len = 0u;
        has_spm_space = false;

        for (size_t i = 0u; i < id_to_tok.size(); ++i) {
            const std::string& t = id_to_tok[i];
            const int32_t id = static_cast<int32_t>(i);
            // Keep first ID if duplicate entries exist in vocab.
            tok_to_id.emplace(std::string_view(t), id);
            if (t.size() > max_tok_len) max_tok_len = t.size();
            uint8_t bv = 0u;
            if (parse_byte_token(t, bv) && byte_tok_ids[bv] < 0) {
                byte_tok_ids[bv] = id;
            }
            if (t.find(kSpmSpace) != std::string::npos) {
                has_spm_space = true;
            }
        }

        if (scores.empty()) {
            scores.assign(id_to_tok.size(), 0.0f);
        } else if (scores.size() < id_to_tok.size()) {
            scores.resize(id_to_tok.size(), 0.0f);
        }

        float min_sc = 0.0f;
        bool has_neg = false;
        for (size_t i = 0u; i < scores.size(); ++i) {
            if (std::isfinite(scores[i])) {
                if (!has_neg || scores[i] < min_sc) {
                    min_sc = scores[i];
                    has_neg = true;
                }
            }
        }
        unk_penalty = has_neg ? (min_sc - 10.0f) : -10.0f;

        if (add_space_prefix_override >= 0) {
            add_space_prefix = (add_space_prefix_override != 0) && has_spm_space;
        } else {
            add_space_prefix = (mode == NEXUS_TOK_MODE_UNIGRAM) && has_spm_space;
        }

        merge_ranks.clear();
        merge_result.clear();
        if (!merges_list.empty()) {
            merge_ranks.reserve(merges_list.size() * 2u + 16u);
            merge_result.reserve(merges_list.size() * 2u + 16u);
            std::string combined;
            for (size_t r = 0u; r < merges_list.size(); ++r) {
                const std::string& line = merges_list[r];
                if (line.size() < 3u) continue;
                bool added = false;
                auto try_split = [&](size_t sp) -> bool {
                    if (sp == 0u || sp + 1u >= line.size()) return false;
                    const std::string_view lv(line.data(), sp);
                    const std::string_view rv(line.data() + sp + 1u, line.size() - sp - 1u);
                    auto lit = tok_to_id.find(lv);
                    auto rit = tok_to_id.find(rv);
                    if (lit == tok_to_id.end() || rit == tok_to_id.end()) return false;
                    combined.assign(lv.data(), lv.size());
                    combined.append(rv.data(), rv.size());
                    auto mit = tok_to_id.find(std::string_view(combined));
                    if (mit == tok_to_id.end()) return false;
                    const uint64_t key = pack_pair(lit->second, rit->second);
                    if (merge_ranks.emplace(key, static_cast<uint32_t>(r)).second) {
                        merge_result.emplace(key, mit->second);
                    }
                    return true;
                };
                const size_t first_sp = line.find(' ');
                if (first_sp != std::string::npos) {
                    added = try_split(first_sp);
                    if (!added) {
                        for (size_t sp = line.find(' ', first_sp + 1u);
                             sp != std::string::npos && !added;
                             sp = line.find(' ', sp + 1u)) {
                            added = try_split(sp);
                        }
                    }
                }
                (void)added;
            }
        }
    }
};

namespace {

int32_t read_gguf_special_id(const nexus::gguf::NexusGgufReader& reader, const char* key) noexcept {
    const auto* kv = reader.find_kv(key);
    if (!kv) return -1;
    int64_t v = -1;
    if (!kv->as_i64(v)) return -1;
    if (v < -1 || v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) return -1;
    return static_cast<int32_t>(v);
}

} // namespace

extern "C" {

NEXUS_API NexusTokenizer* nexus_tokenizer_create(
    uint32_t mode,
    const char* const* vocab_utf8,
    const uint32_t* vocab_lens,
    uint32_t vocab_size,
    const char* const* merges_utf8,
    const uint32_t* merge_lens,
    uint32_t num_merges,
    const float* scores_or_null,
    int32_t bos_id,
    int32_t eos_id,
    int32_t unk_id,
    int32_t pad_id
) {
    if (mode > NEXUS_TOK_MODE_UNIGRAM) return nullptr;
    if (vocab_size == 0u || !vocab_utf8 || !vocab_lens) return nullptr;
    if (num_merges > 0u && (!merges_utf8 || !merge_lens)) return nullptr;

    try {
        auto* tok = new (std::nothrow) NexusTokenizer();
        if (!tok) return nullptr;
        tok->mode = mode;
        tok->bos_id = (bos_id >= 0 && static_cast<uint32_t>(bos_id) < vocab_size) ? bos_id : -1;
        tok->eos_id = (eos_id >= 0 && static_cast<uint32_t>(eos_id) < vocab_size) ? eos_id : -1;
        tok->unk_id = (unk_id >= 0 && static_cast<uint32_t>(unk_id) < vocab_size) ? unk_id : -1;
        tok->pad_id = (pad_id >= 0 && static_cast<uint32_t>(pad_id) < vocab_size) ? pad_id : -1;

        tok->id_to_tok.resize(vocab_size);
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            const uint32_t l = vocab_lens[i];
            if (l > 0u) {
                if (!vocab_utf8[i]) {
                    delete tok;
                    return nullptr;
                }
                tok->id_to_tok[i].assign(vocab_utf8[i], l);
            }
        }

        if (scores_or_null) {
            tok->scores.assign(scores_or_null, scores_or_null + vocab_size);
        }

        std::vector<std::string> merges_list;
        if (num_merges > 0u) {
            merges_list.resize(num_merges);
            for (uint32_t i = 0u; i < num_merges; ++i) {
                const uint32_t l = merge_lens[i];
                if (l > 0u) {
                    if (!merges_utf8[i]) {
                        delete tok;
                        return nullptr;
                    }
                    merges_list[i].assign(merges_utf8[i], l);
                }
            }
        }

        tok->build_indexes(merges_list, -1);
        return tok;
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API NexusTokenizer* nexus_tokenizer_load_gguf(const char* gguf_path_utf8) {
    if (!gguf_path_utf8 || gguf_path_utf8[0] == '\0') return nullptr;
    try {
        nexus::gguf::NexusGgufReader reader;
        if (!reader.open_file(std::string(gguf_path_utf8), nullptr)) {
            return nullptr;
        }
        std::vector<std::string> vocab;
        if (!reader.get_string_array("tokenizer.ggml.tokens", vocab) || vocab.empty()) {
            return nullptr;
        }
        std::vector<std::string> merges;
        (void)reader.get_string_array("tokenizer.ggml.merges", merges);
        std::vector<float> scores;
        (void)reader.get_f32_array("tokenizer.ggml.scores", scores);

        const std::string tok_model = to_lower_ascii(reader.get_str("tokenizer.ggml.model"));
        uint32_t mode = NEXUS_TOK_MODE_BPE;
        if (tok_model == "gpt2" || tok_model == "byte_bpe") {
            mode = NEXUS_TOK_MODE_BYTE_BPE;
        } else if (tok_model == "unigram" || tok_model == "spm") {
            mode = NEXUS_TOK_MODE_UNIGRAM;
        } else if (tok_model == "bpe") {
            mode = NEXUS_TOK_MODE_BPE;
        } else if (merges.empty() && !scores.empty() && scores.size() == vocab.size()) {
            mode = NEXUS_TOK_MODE_UNIGRAM;
        } else {
            mode = NEXUS_TOK_MODE_BPE;
        }

        int32_t add_sp_override = -1;
        if (const auto* asp = reader.find_kv("tokenizer.ggml.add_space_prefix")) {
            bool bval = false;
            if (asp->as_bool(bval)) {
                add_sp_override = bval ? 1 : 0;
            }
        }

        auto* tok = new (std::nothrow) NexusTokenizer();
        if (!tok) return nullptr;
        tok->mode = mode;
        const int32_t vsz = static_cast<int32_t>(vocab.size());
        const int32_t raw_bos = read_gguf_special_id(reader, "tokenizer.ggml.bos_token_id");
        const int32_t raw_eos = read_gguf_special_id(reader, "tokenizer.ggml.eos_token_id");
        const int32_t raw_unk = read_gguf_special_id(reader, "tokenizer.ggml.unknown_token_id");
        const int32_t raw_pad = read_gguf_special_id(reader, "tokenizer.ggml.padding_token_id");
        tok->bos_id = (raw_bos >= 0 && raw_bos < vsz) ? raw_bos : -1;
        tok->eos_id = (raw_eos >= 0 && raw_eos < vsz) ? raw_eos : -1;
        tok->unk_id = (raw_unk >= 0 && raw_unk < vsz) ? raw_unk : -1;
        tok->pad_id = (raw_pad >= 0 && raw_pad < vsz) ? raw_pad : -1;

        tok->id_to_tok = std::move(vocab);
        tok->scores = std::move(scores);
        tok->build_indexes(merges, add_sp_override);
        return tok;
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_tokenizer_destroy(NexusTokenizer* tok) {
    delete tok;
}

NEXUS_API uint32_t nexus_tokenizer_vocab_size(const NexusTokenizer* tok) {
    if (!tok) return 0u;
    return static_cast<uint32_t>(tok->id_to_tok.size());
}

NEXUS_API int32_t nexus_tokenizer_special_ids(
    const NexusTokenizer* tok,
    int32_t* out_bos,
    int32_t* out_eos,
    int32_t* out_unk,
    int32_t* out_pad
) {
    if (!tok) return -1;
    if (out_bos) *out_bos = tok->bos_id;
    if (out_eos) *out_eos = tok->eos_id;
    if (out_unk) *out_unk = tok->unk_id;
    if (out_pad) *out_pad = tok->pad_id;
    return 0;
}

NEXUS_API int32_t nexus_tokenizer_encode(
    const NexusTokenizer* tok,
    const char* text_utf8,
    uint32_t text_len,
    int32_t add_bos,
    int32_t add_eos,
    int32_t* out_ids,
    uint32_t out_cap,
    uint32_t* out_len
) {
    if (!tok || !out_len || (text_len > 0u && !text_utf8)) {
        return -1;
    }
    try {
        std::vector<int32_t> ids;
        ids.reserve(static_cast<size_t>(text_len) + 2u);
        if (add_bos != 0 && tok->bos_id >= 0) {
            ids.push_back(tok->bos_id);
        }
        if (text_len > 0u) {
            if (tok->mode == NEXUS_TOK_MODE_BYTE_BPE) {
                tok->encode_byte_bpe(text_utf8, text_len, ids);
            } else if (tok->mode == NEXUS_TOK_MODE_UNIGRAM) {
                tok->encode_unigram(text_utf8, text_len, ids);
            } else {
                tok->encode_bpe(text_utf8, text_len, ids);
            }
        }
        if (add_eos != 0 && tok->eos_id >= 0) {
            ids.push_back(tok->eos_id);
        }
        if (ids.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            return -1;
        }
        const uint32_t need = static_cast<uint32_t>(ids.size());
        *out_len = need;
        if (!out_ids || out_cap == 0u) {
            return 0;
        }
        if (out_cap < need) {
            return -2;
        }
        if (need > 0u) {
            std::memcpy(out_ids, ids.data(), static_cast<size_t>(need) * sizeof(int32_t));
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

NEXUS_API int32_t nexus_tokenizer_decode(
    const NexusTokenizer* tok,
    const int32_t* ids,
    uint32_t num_ids,
    int32_t skip_special,
    char* out_utf8,
    uint32_t out_cap,
    uint32_t* out_len
) {
    if (!tok || !out_len || (num_ids > 0u && !ids)) {
        return -1;
    }
    try {
        std::string raw;
        raw.reserve(static_cast<size_t>(num_ids) * 4u);
        const int32_t vsz = static_cast<int32_t>(tok->id_to_tok.size());

        for (uint32_t i = 0u; i < num_ids; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= vsz) {
                return -1;
            }
            if (skip_special != 0 && tok->is_special(id)) {
                continue;
            }
            const std::string& piece = tok->id_to_tok[static_cast<size_t>(id)];
            uint8_t bv = 0u;
            if (parse_byte_token(piece, bv)) {
                raw.push_back(static_cast<char>(bv));
                continue;
            }
            if (tok->mode == NEXUS_TOK_MODE_BYTE_BPE) {
                size_t p = 0u;
                while (p < piece.size()) {
                    const size_t st = p;
                    uint32_t cp = 0u;
                    size_t step = 0u;
                    const bool valid = decode_utf8_one(piece.data(), piece.size(), p, cp, step);
                    if (valid) {
                        auto it = tok->gpt2_cp_to_byte.find(cp);
                        if (it != tok->gpt2_cp_to_byte.end()) {
                            raw.push_back(static_cast<char>(it->second));
                            continue;
                        }
                    }
                    raw.append(piece.data() + st, step);
                }
            } else {
                raw.append(piece);
            }
        }

        std::string out;
        if (tok->mode == NEXUS_TOK_MODE_UNIGRAM && tok->has_spm_space) {
            out.reserve(raw.size());
            size_t p = 0u;
            while (p < raw.size()) {
                if (p + kSpmSpaceLen <= raw.size() &&
                    std::memcmp(raw.data() + p, kSpmSpace, kSpmSpaceLen) == 0) {
                    out.push_back(' ');
                    p += kSpmSpaceLen;
                } else {
                    out.push_back(raw[p]);
                    p += 1u;
                }
            }
            if (tok->add_space_prefix && !out.empty() && out[0] == ' ') {
                out.erase(out.begin());
            }
        } else {
            out = std::move(raw);
        }

        if (out.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            return -1;
        }
        const uint32_t need = static_cast<uint32_t>(out.size());
        *out_len = need;
        if (!out_utf8 || out_cap == 0u) {
            return 0;
        }
        if (out_cap < need) {
            return -2;
        }
        if (need > 0u) {
            std::memcpy(out_utf8, out.data(), need);
        }
        return 0;
    } catch (...) {
        return -1;
    }
}

} // extern "C"
