/*
 * NEXUS v51.0 INFINITY — Standalone Native C++20 Tokenizer
 *
 * Supports:
 *   - NEXUS_TOK_MODE_BPE      (0): Rank-ordered BPE merges + UTF-8 codepoint / <0xXX> byte fallback
 *   - NEXUS_TOK_MODE_BYTE_BPE (1): Exact 256-byte printable Unicode bijection + rank-ordered BPE
 *   - NEXUS_TOK_MODE_UNIGRAM  (2): Unigram Viterbi DP with U+2581 space substitution + <0xXX> fallback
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
#include <functional>
#include <limits>
#include <new>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

static constexpr const char* kSpmSpace = "\xE2\x96\x81"; // U+2581 LOWER ONE EIGHTH BLOCK
static constexpr size_t kSpmSpaceLen = 3u;

// Standard GGML token_type enum values.
static constexpr int32_t kTokTypeUndefined   = 0;
static constexpr int32_t kTokTypeNormal      = 1;
static constexpr int32_t kTokTypeUnknown     = 2;
static constexpr int32_t kTokTypeControl     = 3;
static constexpr int32_t kTokTypeUserDefined = 4;
static constexpr int32_t kTokTypeUnused      = 5;
static constexpr int32_t kTokTypeByte        = 6;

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

struct BpeMergeInfo {
    uint32_t rank = 0u;
    int32_t merged_id = -1;
};

struct TrieNode {
    uint32_t edge_start = 0u;
    uint32_t edge_count = 0u;
    int32_t tok_id = -1;
};

struct TrieEdge {
    uint8_t byte = 0u;
    uint8_t pad0 = 0u;
    uint16_t pad1 = 0u;
    uint32_t child = 0u;
};

} // namespace

struct NexusTokenizer {
    uint32_t mode = NEXUS_TOK_MODE_BPE;
    std::vector<std::string> id_to_tok;
    std::vector<int32_t> token_types;
    std::unordered_map<std::string_view, int32_t> tok_to_id;
    std::vector<float> scores;
    std::unordered_map<uint64_t, BpeMergeInfo> merges;
    std::vector<TrieNode> unigram_trie_nodes;
    std::vector<TrieEdge> unigram_trie_edges;
    std::array<int32_t, 256> byte_tok_ids{};
    std::array<std::string, 256> byte_to_cp_utf8{};
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;
    std::string pre_tokenizer;
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t unk_id = -1;
    int32_t pad_id = -1;
    size_t max_tok_len = 0u;
    bool has_token_types = false;
    bool has_spm_space = false;
    bool use_spm_space = false;
    bool add_space_prefix = false;
    bool default_add_bos = false;
    bool default_add_eos = false;
    float unk_penalty = -10.0f;

    NexusTokenizer() {
        byte_tok_ids.fill(-1);
        init_byte_map();
    }

    void init_byte_map() {
        std::array<bool, 256> direct{};
        direct.fill(false);
        for (uint32_t b = 33u; b <= 126u; ++b) direct[b] = true;
        for (uint32_t b = 161u; b <= 172u; ++b) direct[b] = true;
        for (uint32_t b = 174u; b <= 255u; ++b) direct[b] = true;

        uint32_t extra = 0u;
        cp_to_byte.reserve(256u);
        for (uint32_t b = 0u; b < 256u; ++b) {
            const uint32_t cp = direct[b] ? b : (256u + extra++);
            byte_to_cp_utf8[b].clear();
            append_utf8_cp(cp, byte_to_cp_utf8[b]);
            cp_to_byte[cp] = static_cast<uint8_t>(b);
        }
    }

    int32_t token_type_of(int32_t id) const noexcept {
        if (!has_token_types || id < 0 || static_cast<size_t>(id) >= token_types.size()) {
            return kTokTypeUndefined;
        }
        return token_types[static_cast<size_t>(id)];
    }

    bool is_special(int32_t id) const noexcept {
        if (id < 0) return false;
        if ((bos_id >= 0 && id == bos_id) ||
            (eos_id >= 0 && id == eos_id) ||
            (pad_id >= 0 && id == pad_id)) {
            return true;
        }
        if (has_token_types) {
            const int32_t tt = token_type_of(id);
            return tt == kTokTypeControl || tt == kTokTypeUnused;
        }
        return false;
    }

    bool is_byte_tok(int32_t id, uint8_t& out_byte) const noexcept {
        if (id < 0 || static_cast<size_t>(id) >= id_to_tok.size()) return false;
        if (has_token_types && token_type_of(id) != kTokTypeByte) {
            return false;
        }
        return parse_byte_token(id_to_tok[static_cast<size_t>(id)], out_byte);
    }

    bool has_complete_byte_bpe_alphabet() const noexcept {
        for (uint32_t b = 0u; b < 256u; ++b) {
            if (tok_to_id.find(std::string_view(byte_to_cp_utf8[b])) == tok_to_id.end()) {
                return false;
            }
        }
        return true;
    }

    bool run_bpe_merges(std::vector<int32_t>& seq) const {
        if (seq.size() < 2u || merges.empty()) return true;
        if (seq.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return false;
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
            auto mit = merges.find(key);
            if (mit == merges.end()) return;
            pq.push(BpeCand{
                mit->second.rank,
                li,
                ri,
                nodes[static_cast<size_t>(li)].ver,
                nodes[static_cast<size_t>(ri)].ver,
                mit->second.merged_id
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
        return true;
    }

    void push_fallback_byte(uint8_t b, std::vector<int32_t>& seq) const {
        if (byte_tok_ids[b] >= 0) {
            seq.push_back(byte_tok_ids[b]);
        } else if (unk_id >= 0) {
            seq.push_back(unk_id);
        }
    }

    void normalize_spm_text(const char* text, size_t text_len, std::string& norm) const {
        norm.clear();
        const size_t extra = (add_space_prefix ? kSpmSpaceLen : 0u);
        norm.reserve(text_len + extra + std::min<size_t>(text_len / 4u + 16u, 65536u));
        if (add_space_prefix) {
            norm.append(kSpmSpace, kSpmSpaceLen);
        }
        if (use_spm_space) {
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
    }

    bool encode_bpe(const char* text, size_t text_len, std::vector<int32_t>& seq) const {
        std::string norm;
        const char* src = text;
        size_t src_len = text_len;
        if (use_spm_space) {
            normalize_spm_text(text, text_len, norm);
            src = norm.data();
            src_len = norm.size();
        }
        size_t pos = 0u;
        while (pos < src_len) {
            const size_t start = pos;
            uint32_t cp = 0u;
            size_t step = 0u;
            const bool valid = decode_utf8_one(src, src_len, pos, cp, step);
            if (valid) {
                const std::string_view sv(src + start, step);
                auto it = tok_to_id.find(sv);
                if (it != tok_to_id.end()) {
                    seq.push_back(it->second);
                    continue;
                }
            }
            // Check all bytes before emitting so partial sequences never duplicate tokens.
            bool all_bytes = (step > 0u);
            for (size_t k = 0u; k < step; ++k) {
                const uint8_t b = static_cast<uint8_t>(src[start + k]);
                if (byte_tok_ids[b] < 0) {
                    all_bytes = false;
                    break;
                }
            }
            if (all_bytes) {
                for (size_t k = 0u; k < step; ++k) {
                    seq.push_back(byte_tok_ids[static_cast<uint8_t>(src[start + k])]);
                }
            } else if (unk_id >= 0) {
                seq.push_back(unk_id);
            } else {
                for (size_t k = 0u; k < step; ++k) {
                    push_fallback_byte(static_cast<uint8_t>(src[start + k]), seq);
                }
            }
        }
        return run_bpe_merges(seq);
    }

    bool encode_byte_bpe(const char* text, size_t text_len, std::vector<int32_t>& seq) const {
        if (text_len <= std::numeric_limits<size_t>::max() - seq.size()) {
            seq.reserve(seq.size() + std::min<size_t>(text_len, 1u << 22));
        }
        for (size_t i = 0u; i < text_len; ++i) {
            const uint8_t b = static_cast<uint8_t>(text[i]);
            const std::string_view mapped(byte_to_cp_utf8[b]);
            auto it = tok_to_id.find(mapped);
            if (it != tok_to_id.end()) {
                seq.push_back(it->second);
            } else {
                push_fallback_byte(b, seq);
            }
        }
        return run_bpe_merges(seq);
    }

    uint32_t find_trie_child(uint32_t node_idx, uint8_t byte) const noexcept {
        const TrieNode& nd = unigram_trie_nodes[node_idx];
        uint32_t lo = nd.edge_start;
        uint32_t hi = lo + nd.edge_count;
        if (nd.edge_count <= 8u) {
            for (uint32_t i = lo; i < hi; ++i) {
                if (unigram_trie_edges[i].byte == byte) return unigram_trie_edges[i].child;
            }
            return 0u;
        }
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            const uint8_t mb = unigram_trie_edges[mid].byte;
            if (mb == byte) return unigram_trie_edges[mid].child;
            if (mb < byte) lo = mid + 1u;
            else hi = mid;
        }
        return 0u;
    }

    void build_unigram_trie() {
        unigram_trie_nodes.clear();
        unigram_trie_edges.clear();
        if (mode != NEXUS_TOK_MODE_UNIGRAM || tok_to_id.empty()) return;

        // Build mutable adjacency lists first, then pack into compact CSR arrays for cache locality.
        struct BuildNode {
            std::vector<std::pair<uint8_t, uint32_t>> children;
            int32_t tok_id = -1;
        };
        std::vector<BuildNode> build;
        build.reserve(std::min<size_t>(id_to_tok.size() * 2u + 16u, 1u << 21));
        build.emplace_back(); // root = 0

        for (const auto& kv : tok_to_id) {
            const std::string_view sv = kv.first;
            const int32_t tid = kv.second;
            if (sv.empty() || is_special(tid) || tid == unk_id) continue;
            uint32_t cur = 0u;
            for (size_t k = 0u; k < sv.size(); ++k) {
                const uint8_t b = static_cast<uint8_t>(sv[k]);
                uint32_t next = 0u;
                for (const auto& ch : build[cur].children) {
                    if (ch.first == b) {
                        next = ch.second;
                        break;
                    }
                }
                if (next == 0u) {
                    next = static_cast<uint32_t>(build.size());
                    build[cur].children.emplace_back(b, next);
                    build.emplace_back();
                }
                cur = next;
            }
            build[cur].tok_id = tid;
        }

        unigram_trie_nodes.resize(build.size());
        size_t total_edges = 0u;
        for (const auto& bn : build) total_edges += bn.children.size();
        unigram_trie_edges.reserve(total_edges);

        for (size_t i = 0u; i < build.size(); ++i) {
            auto& ch = build[i].children;
            if (ch.size() > 8u) {
                std::sort(ch.begin(), ch.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }
            TrieNode& dst = unigram_trie_nodes[i];
            dst.edge_start = static_cast<uint32_t>(unigram_trie_edges.size());
            dst.edge_count = static_cast<uint32_t>(ch.size());
            dst.tok_id = build[i].tok_id;
            for (const auto& e : ch) {
                unigram_trie_edges.push_back(TrieEdge{e.first, 0u, 0u, e.second});
            }
        }
    }

    bool encode_unigram(const char* text, size_t text_len, std::vector<int32_t>& seq) const {
        if (text_len == 0u) return true;
        std::string norm;
        normalize_spm_text(text, text_len, norm);

        const size_t n = norm.size();
        if (n == 0u) return true;
        if (n > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return false;

        constexpr double kNegInf = -1e300;
        std::vector<double> dp(n + 1u, kNegInf);
        std::vector<int32_t> prev_pos(n + 1u, -1);
        std::vector<int32_t> prev_tok(n + 1u, -1);
        dp[0] = 0.0;

        // Precompute UTF-8 codepoint lengths (1..4) for clean unk fallback per codepoint.
        std::vector<uint8_t> cp_step(n, 0u);
        for (size_t p = 0u; p < n; ) {
            const size_t st = p;
            uint32_t cp = 0u;
            size_t step = 0u;
            (void)decode_utf8_one(norm.data(), n, p, cp, step);
            cp_step[st] = static_cast<uint8_t>((step > 0u && step <= 4u) ? step : 1u);
        }

        const bool use_trie = !unigram_trie_nodes.empty();
        for (size_t i = 0u; i < n; ++i) {
            if (dp[i] <= kNegInf * 0.5) continue;
            bool matched_cp = false;
            const size_t cstep = cp_step[i];
            if (use_trie) {
                uint32_t node_idx = 0u;
                for (size_t pos = i; pos < n; ++pos) {
                    node_idx = find_trie_child(node_idx, static_cast<uint8_t>(norm[pos]));
                    if (node_idx == 0u) break;
                    const int32_t tid = unigram_trie_nodes[node_idx].tok_id;
                    if (tid < 0) continue;
                    const size_t l = (pos - i) + 1u;
                    const double sc = (static_cast<size_t>(tid) < scores.size())
                        ? static_cast<double>(scores[static_cast<size_t>(tid)])
                        : 0.0;
                    if (!std::isfinite(sc)) continue;
                    const double cand = dp[i] + sc;
                    if (cand > dp[i + l]) {
                        dp[i + l] = cand;
                        prev_pos[i + l] = static_cast<int32_t>(i);
                        prev_tok[i + l] = tid;
                    }
                    if (l >= cstep) matched_cp = true;
                }
            }
            // Byte fallback (<0xXX>) transition for single raw byte.
            const uint8_t b = static_cast<uint8_t>(norm[i]);
            if (byte_tok_ids[b] >= 0) {
                const int32_t btid = byte_tok_ids[b];
                double bsc = (static_cast<size_t>(btid) < scores.size())
                    ? static_cast<double>(scores[static_cast<size_t>(btid)])
                    : static_cast<double>(unk_penalty);
                if (!std::isfinite(bsc) || bsc >= 0.0) {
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
            return true;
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
        return true;
    }

    static int token_type_priority(int32_t tt) noexcept {
        if (tt == kTokTypeNormal || tt == kTokTypeUndefined) return 3;
        if (tt == kTokTypeUserDefined) return 2;
        return 0;
    }

    void build_indexes(
        const std::vector<std::string>& merges_list,
        int32_t add_space_prefix_override,
        bool allow_byte_bpe_autodetect
    ) {
        tok_to_id.clear();
        tok_to_id.reserve(id_to_tok.size());
        byte_tok_ids.fill(-1);
        max_tok_len = 0u;
        has_spm_space = false;

        for (size_t i = 0u; i < id_to_tok.size(); ++i) {
            const std::string& t = id_to_tok[i];
            if (t.empty()) continue;
            const int32_t id = static_cast<int32_t>(i);
            if (t.size() > max_tok_len) max_tok_len = t.size();

            uint8_t bv = 0u;
            const bool is_bt = is_byte_tok(id, bv);
            if (is_bt) {
                if (byte_tok_ids[bv] < 0) byte_tok_ids[bv] = id;
                continue;
            }
            if (is_special(id) || id == unk_id) continue;

            const int32_t tt = token_type_of(id);
            if (has_token_types && (tt == kTokTypeUnknown || tt == kTokTypeControl || tt == kTokTypeUnused || tt == kTokTypeByte)) {
                continue;
            }

            auto ins = tok_to_id.emplace(std::string_view(t), id);
            if (!ins.second && has_token_types) {
                const int old_prio = token_type_priority(token_type_of(ins.first->second));
                const int new_prio = token_type_priority(tt);
                if (new_prio > old_prio) {
                    ins.first->second = id;
                }
            }
            if (t.find(kSpmSpace) != std::string::npos) {
                has_spm_space = true;
            }
        }

        if (allow_byte_bpe_autodetect &&
            mode == NEXUS_TOK_MODE_BPE &&
            !merges_list.empty() &&
            !has_spm_space &&
            has_complete_byte_bpe_alphabet()) {
            mode = NEXUS_TOK_MODE_BYTE_BPE;
        }

        if (scores.empty()) {
            scores.assign(id_to_tok.size(), 0.0f);
        } else if (scores.size() < id_to_tok.size()) {
            scores.resize(id_to_tok.size(), 0.0f);
        } else if (scores.size() > id_to_tok.size()) {
            scores.resize(id_to_tok.size());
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

        if (mode == NEXUS_TOK_MODE_BYTE_BPE) {
            use_spm_space = false;
            add_space_prefix = false;
        } else if (mode == NEXUS_TOK_MODE_UNIGRAM) {
            use_spm_space = has_spm_space;
            add_space_prefix = (add_space_prefix_override >= 0)
                ? ((add_space_prefix_override != 0) && use_spm_space)
                : use_spm_space;
        } else {
            const bool has_ascii_space = (tok_to_id.find(" ") != tok_to_id.end());
            use_spm_space = has_spm_space && (!has_ascii_space || add_space_prefix_override == 1);
            add_space_prefix = (add_space_prefix_override > 0) && use_spm_space;
        }

        merges.clear();
        if (!merges_list.empty()) {
            merges.reserve(merges_list.size());
            std::string combined;
            for (size_t r = 0u; r < merges_list.size(); ++r) {
                if (r > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) break;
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
                    merges.emplace(key, BpeMergeInfo{static_cast<uint32_t>(r), mit->second});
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

        build_unigram_trie();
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

bool read_gguf_bool(const nexus::gguf::NexusGgufReader& reader, const char* key, bool& out) noexcept {
    const auto* kv = reader.find_kv(key);
    if (!kv) return false;
    return kv->as_bool(out);
}

NexusTokenizer* build_tokenizer_from_reader(const nexus::gguf::NexusGgufReader& reader) {
    std::vector<std::string> vocab;
    if (!reader.get_string_array("tokenizer.ggml.tokens", vocab) || vocab.empty()) {
        return nullptr;
    }
    if (vocab.size() > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return nullptr;
    }

    std::vector<std::string> merges;
    (void)reader.get_string_array("tokenizer.ggml.merges", merges);
    std::vector<float> scores;
    (void)reader.get_f32_array("tokenizer.ggml.scores", scores);
    std::vector<int32_t> token_types;
    const bool has_tt = reader.get_i32_array("tokenizer.ggml.token_type", token_types) && !token_types.empty();

    const std::string tok_model = to_lower_ascii(reader.get_str("tokenizer.ggml.model"));
    const std::string tok_pre = to_lower_ascii(reader.get_str("tokenizer.ggml.pre"));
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
    bool bval = false;
    if (read_gguf_bool(reader, "tokenizer.ggml.add_space_prefix", bval)) {
        add_sp_override = bval ? 1 : 0;
    }

    bool add_bos_meta = false;
    bool add_eos_meta = false;
    (void)read_gguf_bool(reader, "tokenizer.ggml.add_bos_token", add_bos_meta);
    (void)read_gguf_bool(reader, "tokenizer.ggml.add_eos_token", add_eos_meta);

    auto* tok = new (std::nothrow) NexusTokenizer();
    if (!tok) return nullptr;
    tok->mode = mode;
    tok->pre_tokenizer = tok_pre;
    tok->default_add_bos = add_bos_meta;
    tok->default_add_eos = add_eos_meta;

    const int32_t vsz = static_cast<int32_t>(vocab.size());
    const int32_t raw_bos = read_gguf_special_id(reader, "tokenizer.ggml.bos_token_id");
    const int32_t raw_eos = read_gguf_special_id(reader, "tokenizer.ggml.eos_token_id");
    const int32_t raw_unk = read_gguf_special_id(reader, "tokenizer.ggml.unknown_token_id");
    const int32_t raw_pad = read_gguf_special_id(reader, "tokenizer.ggml.padding_token_id");
    tok->bos_id = (raw_bos >= 0 && raw_bos < vsz) ? raw_bos : -1;
    tok->eos_id = (raw_eos >= 0 && raw_eos < vsz) ? raw_eos : -1;
    tok->unk_id = (raw_unk >= 0 && raw_unk < vsz) ? raw_unk : -1;
    tok->pad_id = (raw_pad >= 0 && raw_pad < vsz) ? raw_pad : -1;

    if (has_tt) {
        if (token_types.size() < vocab.size()) {
            token_types.resize(vocab.size(), kTokTypeUndefined);
        } else if (token_types.size() > vocab.size()) {
            token_types.resize(vocab.size());
        }
        tok->token_types = std::move(token_types);
        tok->has_token_types = true;
    }

    tok->id_to_tok = std::move(vocab);
    tok->scores = std::move(scores);
    tok->build_indexes(merges, add_sp_override, /*allow_byte_bpe_autodetect=*/true);
    return tok;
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
    if (vocab_size == 0u || vocab_size > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) return nullptr;
    if (!vocab_utf8 || !vocab_lens) return nullptr;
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

        tok->build_indexes(merges_list, -1, /*allow_byte_bpe_autodetect=*/false);
        return tok;
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API NexusTokenizer* nexus_tokenizer_load_gguf(const char* gguf_path_utf8) {
    if (!gguf_path_utf8 || gguf_path_utf8[0] == '\0') return nullptr;
    try {
        const std::string path(gguf_path_utf8);
        nexus::gguf::NexusGgufReader reader;
        if (!reader.open_file(path, nullptr)) {
            return nullptr;
        }
        if (reader.find_kv("tokenizer.ggml.tokens") != nullptr) {
            return build_tokenizer_from_reader(reader);
        }
        // Multi-shard GGUF: tokenizer metadata lives in shard 1 when caller passes shard 2..N.
        const std::string shard1 = nexus::gguf::ShardedGgufSet::resolve_shard1_path(path);
        if (!shard1.empty()) {
            nexus::gguf::NexusGgufReader s1_reader;
            if (s1_reader.open_file(shard1, nullptr) &&
                s1_reader.find_kv("tokenizer.ggml.tokens") != nullptr) {
                return build_tokenizer_from_reader(s1_reader);
            }
        }
        // Fallback: inspect remaining shards if the complete shard set is available.
        nexus::gguf::ShardedGgufSet set;
        if (set.open(path, nullptr)) {
            for (size_t si = 0u; si < set.shard_count(); ++si) {
                if (set.shard(si).find_kv("tokenizer.ggml.tokens") != nullptr) {
                    return build_tokenizer_from_reader(set.shard(si));
                }
            }
        }
        return nullptr;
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
        const size_t init_cap = std::min<size_t>(static_cast<size_t>(text_len), 1u << 20);
        if (init_cap <= std::numeric_limits<size_t>::max() - 2u) {
            ids.reserve(init_cap + 2u);
        }
        const bool do_bos = (add_bos > 0) || (add_bos < 0 && tok->default_add_bos);
        const bool do_eos = (add_eos > 0) || (add_eos < 0 && tok->default_add_eos);
        if (do_bos && tok->bos_id >= 0) {
            ids.push_back(tok->bos_id);
        }
        if (text_len > 0u) {
            bool ok = false;
            if (tok->mode == NEXUS_TOK_MODE_BYTE_BPE) {
                ok = tok->encode_byte_bpe(text_utf8, text_len, ids);
            } else if (tok->mode == NEXUS_TOK_MODE_UNIGRAM) {
                ok = tok->encode_unigram(text_utf8, text_len, ids);
            } else {
                ok = tok->encode_bpe(text_utf8, text_len, ids);
            }
            if (!ok) return -1;
        }
        if (do_eos && tok->eos_id >= 0) {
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
        std::string out;
        const uint64_t est_bytes = std::min<uint64_t>(static_cast<uint64_t>(num_ids) * 4u, 16u << 20);
        out.reserve(static_cast<size_t>(est_bytes));
        const int32_t vsz = static_cast<int32_t>(tok->id_to_tok.size());
        bool stripped_prefix_space = false;

        for (uint32_t i = 0u; i < num_ids; ++i) {
            const int32_t id = ids[i];
            if (id < 0 || id >= vsz) {
                return -1;
            }
            if (skip_special != 0 && tok->is_special(id)) {
                continue;
            }
            uint8_t bv = 0u;
            if (tok->is_byte_tok(id, bv)) {
                out.push_back(static_cast<char>(bv));
                stripped_prefix_space = true;
                continue;
            }
            const std::string& piece = tok->id_to_tok[static_cast<size_t>(id)];
            if (piece.empty()) continue;

            // Keep raw unmapped pieces intact, and skip empty strings.
            if (tok->mode == NEXUS_TOK_MODE_BYTE_BPE) {
                size_t p = 0u;
                while (p < piece.size()) {
                    const size_t st = p;
                    uint32_t cp = 0u;
                    size_t step = 0u;
                    const bool valid = decode_utf8_one(piece.data(), piece.size(), p, cp, step);
                    if (valid) {
                        auto it = tok->cp_to_byte.find(cp);
                        if (it != tok->cp_to_byte.end()) {
                            out.push_back(static_cast<char>(it->second));
                            continue;
                        }
                    }
                    out.append(piece.data() + st, step);
                }
            } else if (tok->use_spm_space) {
                size_t p = 0u;
                while (p < piece.size()) {
                    if (p + kSpmSpaceLen <= piece.size() &&
                        std::memcmp(piece.data() + p, kSpmSpace, kSpmSpaceLen) == 0) {
                        if (!stripped_prefix_space && tok->add_space_prefix && out.empty()) {
                            stripped_prefix_space = true;
                        } else {
                            out.push_back(' ');
                        }
                        p += kSpmSpaceLen;
                    } else {
                        out.push_back(piece[p]);
                        stripped_prefix_space = true;
                        p += 1u;
                    }
                }
            } else {
                out.append(piece);
            }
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
