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
#include "nexus_safetensors_reader.hpp"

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
    std::vector<TrieNode> added_tok_trie_nodes;
    std::vector<TrieEdge> added_tok_trie_edges;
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
    bool has_explicit_byte_types = false;
    bool has_nonzero_scores = false;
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
        if (has_token_types) {
            const int32_t tt = token_type_of(id);
            if (has_explicit_byte_types) {
                if (tt != kTokTypeByte) return false;
            } else {
                if (mode == NEXUS_TOK_MODE_BYTE_BPE) return false;
                if (tt == kTokTypeControl || tt == kTokTypeUnused || tt == kTokTypeUserDefined || tt == kTokTypeUnknown) {
                    return false;
                }
            }
        } else if (mode == NEXUS_TOK_MODE_BYTE_BPE) {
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

    static uint32_t find_trie_child_in(
        const std::vector<TrieNode>& nodes,
        const std::vector<TrieEdge>& edges,
        uint32_t node_idx,
        uint8_t byte
    ) noexcept {
        const TrieNode& nd = nodes[node_idx];
        uint32_t lo = nd.edge_start;
        uint32_t hi = lo + nd.edge_count;
        if (nd.edge_count <= 8u) {
            for (uint32_t i = lo; i < hi; ++i) {
                if (edges[i].byte == byte) return edges[i].child;
            }
            return 0u;
        }
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            const uint8_t mb = edges[mid].byte;
            if (mb == byte) return edges[mid].child;
            if (mb < byte) lo = mid + 1u;
            else hi = mid;
        }
        return 0u;
    }

    uint32_t find_trie_child(uint32_t node_idx, uint8_t byte) const noexcept {
        return find_trie_child_in(unigram_trie_nodes, unigram_trie_edges, node_idx, byte);
    }

    void build_added_tok_trie(const std::vector<std::pair<std::string, int32_t>>& entries) {
        added_tok_trie_nodes.clear();
        added_tok_trie_edges.clear();
        if (entries.empty()) return;

        struct BuildNode {
            std::vector<std::pair<uint8_t, uint32_t>> children;
            int32_t tok_id = -1;
        };
        std::vector<BuildNode> build;
        build.reserve(std::min<size_t>(entries.size() * 4u + 16u, 1u << 20));
        build.emplace_back();

        for (const auto& entry : entries) {
            if (entry.first.empty() || entry.second < 0) continue;
            uint32_t cur = 0u;
            for (unsigned char ch : entry.first) {
                const uint8_t b = static_cast<uint8_t>(ch);
                uint32_t next = 0u;
                for (const auto& c : build[cur].children) {
                    if (c.first == b) {
                        next = c.second;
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
            if (build[cur].tok_id < 0) {
                build[cur].tok_id = entry.second;
            }
        }

        if (build.size() <= 1u) return;
        added_tok_trie_nodes.resize(build.size());
        size_t total_edges = 0u;
        for (const auto& bn : build) total_edges += bn.children.size();
        added_tok_trie_edges.reserve(total_edges);

        for (size_t i = 0u; i < build.size(); ++i) {
            auto& ch = build[i].children;
            if (ch.size() > 8u) {
                std::sort(ch.begin(), ch.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }
            TrieNode& dst = added_tok_trie_nodes[i];
            dst.edge_start = static_cast<uint32_t>(added_tok_trie_edges.size());
            dst.edge_count = static_cast<uint32_t>(ch.size());
            dst.tok_id = build[i].tok_id;
            for (const auto& e : ch) {
                added_tok_trie_edges.push_back(TrieEdge{e.first, 0u, 0u, e.second});
            }
        }
    }

    bool encode_segment(const char* text, size_t text_len, std::vector<int32_t>& seq) const {
        if (text_len == 0u) return true;
        if (mode == NEXUS_TOK_MODE_BYTE_BPE) {
            return encode_byte_bpe(text, text_len, seq);
        }
        if (mode == NEXUS_TOK_MODE_UNIGRAM) {
            return encode_unigram(text, text_len, seq);
        }
        return encode_bpe(text, text_len, seq);
    }

    bool encode_text(const char* text, size_t text_len, std::vector<int32_t>& out_ids) const {
        if (text_len == 0u) return true;
        std::vector<int32_t> seg_ids;
        if (added_tok_trie_nodes.empty()) {
            if (out_ids.empty()) {
                return encode_segment(text, text_len, out_ids);
            }
            if (!encode_segment(text, text_len, seg_ids)) return false;
            out_ids.insert(out_ids.end(), seg_ids.begin(), seg_ids.end());
            return true;
        }

        size_t pos = 0u;
        size_t seg_start = 0u;
        while (pos < text_len) {
            uint32_t node_idx = 0u;
            size_t best_len = 0u;
            int32_t best_id = -1;
            for (size_t cur = pos; cur < text_len; ++cur) {
                node_idx = find_trie_child_in(
                    added_tok_trie_nodes,
                    added_tok_trie_edges,
                    node_idx,
                    static_cast<uint8_t>(text[cur])
                );
                if (node_idx == 0u) break;
                const int32_t tid = added_tok_trie_nodes[node_idx].tok_id;
                if (tid >= 0) {
                    best_len = (cur - pos) + 1u;
                    best_id = tid;
                }
            }
            if (best_len > 0u) {
                if (pos > seg_start) {
                    seg_ids.clear();
                    if (!encode_segment(text + seg_start, pos - seg_start, seg_ids)) return false;
                    out_ids.insert(out_ids.end(), seg_ids.begin(), seg_ids.end());
                }
                out_ids.push_back(best_id);
                pos += best_len;
                seg_start = pos;
            } else {
                pos += 1u;
            }
        }
        if (text_len > seg_start) {
            seg_ids.clear();
            if (!encode_segment(text + seg_start, text_len - seg_start, seg_ids)) return false;
            out_ids.insert(out_ids.end(), seg_ids.begin(), seg_ids.end());
        }
        return true;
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
                    const double sc = has_nonzero_scores
                        ? ((static_cast<size_t>(tid) < scores.size())
                            ? static_cast<double>(scores[static_cast<size_t>(tid)])
                            : 0.0)
                        : -1.0;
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
        has_explicit_byte_types = false;
        has_nonzero_scores = false;

        if (has_token_types) {
            for (size_t i = 0u; i < token_types.size(); ++i) {
                if (token_types[i] == kTokTypeByte) {
                    has_explicit_byte_types = true;
                    break;
                }
            }
        }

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
                if (scores[i] != 0.0f) has_nonzero_scores = true;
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

        build_merges_from_lines(merges_list);
        build_unigram_trie();
    }

    bool insert_merge_pair(
        std::string_view lv,
        std::string_view rv,
        uint32_t rank,
        std::string& combined_scratch
    ) {
        if (lv.empty() || rv.empty()) return false;
        auto lit = tok_to_id.find(lv);
        auto rit = tok_to_id.find(rv);
        if (lit == tok_to_id.end() || rit == tok_to_id.end()) return false;
        combined_scratch.assign(lv.data(), lv.size());
        combined_scratch.append(rv.data(), rv.size());
        auto mit = tok_to_id.find(std::string_view(combined_scratch));
        if (mit == tok_to_id.end()) return false;
        const uint64_t key = pack_pair(lit->second, rit->second);
        merges.emplace(key, BpeMergeInfo{rank, mit->second});
        return true;
    }

    bool insert_merge_line(
        std::string_view line,
        uint32_t rank,
        std::string& combined_scratch
    ) {
        if (line.size() < 3u) return false;
        const size_t first_sp = line.find(' ');
        if (first_sp == std::string_view::npos) return false;
        if (first_sp > 0u && first_sp + 1u < line.size()) {
            if (insert_merge_pair(
                    line.substr(0u, first_sp),
                    line.substr(first_sp + 1u),
                    rank,
                    combined_scratch)) {
                return true;
            }
        }
        for (size_t sp = line.find(' ', first_sp + 1u);
             sp != std::string_view::npos;
             sp = line.find(' ', sp + 1u)) {
            if (sp > 0u && sp + 1u < line.size()) {
                if (insert_merge_pair(
                        line.substr(0u, sp),
                        line.substr(sp + 1u),
                        rank,
                        combined_scratch)) {
                    return true;
                }
            }
        }
        return false;
    }

    void build_merges_from_lines(const std::vector<std::string>& merges_list) {
        merges.clear();
        if (merges_list.empty()) return;
        merges.reserve(merges_list.size());
        std::string combined;
        for (size_t r = 0u; r < merges_list.size(); ++r) {
            if (r > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) break;
            (void)insert_merge_line(merges_list[r], static_cast<uint32_t>(r), combined);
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
    bool vocab_has_spm_space = false;
    if (merges.empty()) {
        for (const std::string& t : vocab) {
            if (t.find(kSpmSpace) != std::string::npos) {
                vocab_has_spm_space = true;
                break;
            }
        }
    }
    uint32_t mode = NEXUS_TOK_MODE_BPE;
    if (tok_model == "gpt2" || tok_model == "byte_bpe") {
        mode = NEXUS_TOK_MODE_BYTE_BPE;
    } else if (tok_model == "unigram" || tok_model == "spm") {
        mode = NEXUS_TOK_MODE_UNIGRAM;
    } else if (merges.empty() && (!scores.empty() || vocab_has_spm_space)) {
        mode = NEXUS_TOK_MODE_UNIGRAM;
    } else if (tok_model == "bpe") {
        mode = NEXUS_TOK_MODE_BPE;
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

bool is_directory_utf8(const std::string& path_utf8) noexcept {
    if (path_utf8.empty()) return false;
#if defined(_WIN32)
    if (path_utf8.size() > static_cast<size_t>((std::numeric_limits<int>::max)())) return false;
    const int req = ::MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8.data(), static_cast<int>(path_utf8.size()), nullptr, 0);
    if (req <= 0) return false;
    std::wstring wpath(static_cast<size_t>(req), L'\0');
    if (::MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8.data(), static_cast<int>(path_utf8.size()),
            wpath.data(), req) <= 0) {
        return false;
    }
    const DWORD attrs = ::GetFileAttributesW(wpath.c_str());
    return (attrs != INVALID_FILE_ATTRIBUTES) && ((attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u);
#else
    struct stat st{};
    if (::stat(path_utf8.c_str(), &st) != 0) return false;
    return S_ISDIR(st.st_mode);
#endif
}

struct HfAddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
};

struct HfMergeSpan {
    uint64_t l_off = 0u;
    uint32_t l_len = 0u;
    uint64_t r_off = 0u;
    uint32_t r_len = 0u; // UINT32_MAX marks a space-separated merge line in l_off/l_len.
};

class HfJsonCursor {
public:
    static constexpr uint32_t kMaxDepth = 128u;

    explicit HfJsonCursor(std::string_view src) noexcept : src_(src) {}

    void skip_ws() noexcept {
        const char* p = src_.data() + pos_;
        const char* end = src_.data() + src_.size();
        while (p < end) {
            const char c = *p;
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++p;
            } else {
                break;
            }
        }
        pos_ = static_cast<size_t>(p - src_.data());
    }

    char peek() noexcept {
        skip_ws();
        return (pos_ < src_.size()) ? src_[pos_] : '\0';
    }

    bool at_end() const noexcept { return pos_ >= src_.size(); }

    bool consume(char expected) noexcept {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != expected) return false;
        ++pos_;
        return true;
    }

    bool consume_null() noexcept {
        skip_ws();
        return match_literal("null");
    }

    bool parse_bool(bool& out) noexcept {
        skip_ws();
        if (match_literal("true")) {
            out = true;
            return true;
        }
        if (match_literal("false")) {
            out = false;
            return true;
        }
        return false;
    }

    bool parse_i64(int64_t& out) noexcept {
        skip_ws();
        if (pos_ >= src_.size()) return false;
        bool neg = false;
        if (src_[pos_] == '-') {
            neg = true;
            ++pos_;
            if (pos_ >= src_.size()) return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') return false;
            if (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E')) return false;
            out = 0;
            return true;
        }
        if (src_[pos_] < '1' || src_[pos_] > '9') return false;
        uint64_t val = 0u;
        constexpr uint64_t kMaxAbs = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1u;
        constexpr uint64_t kMaxPos = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(src_[pos_++] - '0');
            if (val > ((neg ? kMaxAbs : kMaxPos) - d) / 10u) return false;
            val = val * 10u + d;
        }
        if (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E')) return false;
        if (neg) {
            out = (val == kMaxAbs) ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(val);
        } else {
            out = static_cast<int64_t>(val);
        }
        return true;
    }

    bool parse_f64(double& out) noexcept {
        skip_ws();
        if (pos_ >= src_.size()) return false;
        bool neg = false;
        if (src_[pos_] == '-') {
            neg = true;
            ++pos_;
            if (pos_ >= src_.size()) return false;
        }
        double val = 0.0;
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                val = val * 10.0 + static_cast<double>(src_[pos_++] - '0');
            }
        } else {
            return false;
        }
        int64_t frac_digits = 0;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                if (frac_digits < 400) {
                    val = val * 10.0 + static_cast<double>(src_[pos_] - '0');
                    ++frac_digits;
                }
                ++pos_;
            }
        }
        int64_t exp_val = 0;
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            bool exp_neg = false;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) {
                exp_neg = (src_[pos_++] == '-');
            }
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                if (exp_val < 10000) {
                    exp_val = exp_val * 10 + static_cast<int64_t>(src_[pos_] - '0');
                }
                ++pos_;
            }
            if (exp_neg) exp_val = -exp_val;
        }
        if (val != 0.0) {
            const int64_t net_exp = exp_val - frac_digits;
            if (net_exp < -350) {
                val = 0.0;
            } else if (net_exp > 350) {
                return false;
            } else if (net_exp != 0) {
                uint64_t abs_exp = static_cast<uint64_t>(net_exp < 0 ? -net_exp : net_exp);
                double scale = 1.0;
                double base = 10.0;
                while (abs_exp > 0u) {
                    if (abs_exp & 1u) scale *= base;
                    abs_exp >>= 1u;
                    if (abs_exp > 0u) base *= base;
                }
                val = (net_exp > 0) ? (val * scale) : (val / scale);
            }
        }
        if (!std::isfinite(val)) return false;
        out = neg ? -val : val;
        return true;
    }

    // Zero-allocation fast path: returns a view into src_ when no backslash escapes appear,
    // otherwise unescapes into scratch (including \uXXXX and UTF-16 surrogate pairs).
    bool parse_string_view(std::string_view& out, std::string& scratch) {
        skip_ws();
        const size_t n = src_.size();
        const char* data = src_.data();
        if (pos_ >= n || data[pos_] != '"') return false;
        const size_t start = ++pos_;
        size_t p = start;
        while (p < n) {
            const unsigned char ch = static_cast<unsigned char>(data[p]);
            if (ch == '"') {
                out = std::string_view(data + start, p - start);
                pos_ = p + 1u;
                return true;
            }
            if (ch == '\\') break;
            if (ch < 0x20u) return false;
            ++p;
        }
        if (p >= n) return false;

        scratch.assign(data + start, p - start);
        pos_ = p;
        while (pos_ < n) {
            const size_t run_start = pos_;
            while (pos_ < n) {
                const unsigned char ch = static_cast<unsigned char>(data[pos_]);
                if (ch == '"' || ch == '\\') break;
                if (ch < 0x20u) return false;
                ++pos_;
            }
            if (pos_ > run_start) {
                scratch.append(data + run_start, pos_ - run_start);
            }
            if (pos_ >= n) return false;
            if (data[pos_] == '"') {
                ++pos_;
                out = std::string_view(scratch);
                return true;
            }
            ++pos_;
            if (pos_ >= n) return false;
            const char esc = data[pos_++];
            switch (esc) {
                case '"':  scratch.push_back('"');  break;
                case '\\': scratch.push_back('\\'); break;
                case '/':  scratch.push_back('/');  break;
                case 'b':  scratch.push_back('\b'); break;
                case 'f':  scratch.push_back('\f'); break;
                case 'n':  scratch.push_back('\n'); break;
                case 'r':  scratch.push_back('\r'); break;
                case 't':  scratch.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parse_hex4(cp)) return false;
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 6u > n || data[pos_] != '\\' || data[pos_ + 1u] != 'u') {
                            return false;
                        }
                        pos_ += 2u;
                        uint32_t low = 0u;
                        if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        return false;
                    }
                    append_utf8_cp(cp, scratch);
                    break;
                }
                default:
                    return false;
            }
        }
        return false;
    }

    bool parse_string(std::string& out) {
        std::string_view sv;
        std::string scratch;
        if (!parse_string_view(sv, scratch)) return false;
        if (sv.data() == scratch.data()) {
            out = std::move(scratch);
        } else {
            out.assign(sv.data(), sv.size());
        }
        return true;
    }

    bool skip_value(uint32_t depth = 0u) noexcept {
        if (depth >= kMaxDepth) return false;
        const char c = peek();
        if (c == '"') return skip_string();
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            for (;;) {
                if (!skip_string() || !consume(':')) return false;
                if (!skip_value(depth + 1u)) return false;
                if (consume(',')) continue;
                if (consume('}')) return true;
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1u)) return false;
                if (consume(',')) continue;
                if (consume(']')) return true;
                return false;
            }
        }
        if (c == 't') return match_literal("true");
        if (c == 'f') return match_literal("false");
        if (c == 'n') return match_literal("null");
        if (c == '-' || (c >= '0' && c <= '9')) return skip_number();
        return false;
    }

private:
    bool skip_string() noexcept {
        skip_ws();
        const size_t n = src_.size();
        const char* data = src_.data();
        if (pos_ >= n || data[pos_] != '"') return false;
        ++pos_;
        while (pos_ < n) {
            const unsigned char ch = static_cast<unsigned char>(data[pos_++]);
            if (ch == '"') return true;
            if (ch == '\\') {
                if (pos_ >= n) return false;
                const char esc = data[pos_++];
                switch (esc) {
                    case '"': case '\\': case '/': case 'b':
                    case 'f': case 'n':  case 'r': case 't':
                        break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!parse_hex4(cp)) return false;
                        break;
                    }
                    default:
                        return false;
                }
            } else if (ch < 0x20u) {
                return false;
            }
        }
        return false;
    }

    bool skip_number() noexcept {
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) return false;
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            return false;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') return false;
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        return true;
    }

    bool match_literal(std::string_view lit) noexcept {
        if (pos_ + lit.size() > src_.size()) return false;
        if (src_.substr(pos_, lit.size()) != lit) return false;
        pos_ += lit.size();
        return true;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4u > src_.size()) return false;
        uint32_t v = 0u;
        for (size_t i = 0u; i < 4u; ++i) {
            const char c = src_[pos_++];
            const int d = hex_digit_val(c);
            if (d < 0) return false;
            v = (v << 4u) | static_cast<uint32_t>(d);
        }
        out = v;
        return true;
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

bool is_generic_bos_marker(std::string_view s) noexcept {
    return s == "<s>" || s == "<bos>" || s == "<|begin_of_text|>" || s == "<|startoftext|>";
}

bool is_generic_eos_marker(std::string_view s) noexcept {
    return s == "</s>" || s == "<eos>" || s == "<|end_of_text|>" || s == "<|endoftext|>";
}

bool is_generic_unk_marker(std::string_view s) noexcept {
    return s == "<unk>";
}

bool is_generic_pad_marker(std::string_view s) noexcept {
    return s == "<pad>" || s == "<|pad|>";
}

NexusTokenizer* load_tokenizer_hf_json_file(const std::string& tok_path) {
    constexpr uint64_t kMaxTokenizerJsonBytes = 256u << 20; // 256 MiB
    constexpr size_t kMaxHfVocabId = 4u * 1024u * 1024u;

    nexus::safetensors::detail::SafetensorsFile file;
    if (!file.open(tok_path, nullptr)) return nullptr;
    const uint64_t fsz = file.file_size();
    if (fsz == 0u || fsz > kMaxTokenizerJsonBytes) return nullptr;
    if (fsz > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return nullptr;

    std::string json_buf(static_cast<size_t>(fsz), '\0');
    if (!file.read_at(0u, json_buf.data(), static_cast<size_t>(fsz), nullptr)) return nullptr;
    file.close();

    std::string_view src(json_buf);
    if (src.size() >= 3u &&
        static_cast<uint8_t>(src[0]) == 0xEFu &&
        static_cast<uint8_t>(src[1]) == 0xBBu &&
        static_cast<uint8_t>(src[2]) == 0xBFu) {
        src.remove_prefix(3u);
    }

    HfJsonCursor jc(src);
    if (!jc.consume('{')) return nullptr;

    std::string model_type;
    std::string model_unk_token;
    int32_t model_unk_id = -1;
    bool vocab_is_array = false;
    std::vector<std::string> vocab;
    std::vector<uint8_t> in_base_vocab;
    std::vector<float> scores;
    std::string merge_arena;
    std::vector<HfMergeSpan> merge_spans;
    std::vector<HfAddedToken> added_tokens;
    std::string scratch_k;
    std::string scratch_v;
    std::string_view sv_k;
    std::string_view sv_v;

    if (!jc.consume('}')) {
        for (;;) {
            if (!jc.parse_string_view(sv_k, scratch_k) || !jc.consume(':')) return nullptr;
            if (sv_k == "model") {
                if (!jc.consume('{')) return nullptr;
                if (!jc.consume('}')) {
                    for (;;) {
                        if (!jc.parse_string_view(sv_k, scratch_k) || !jc.consume(':')) return nullptr;
                        if (sv_k == "type") {
                            if (!jc.parse_string(model_type)) return nullptr;
                        } else if (sv_k == "unk_id") {
                            if (!jc.consume_null()) {
                                int64_t uv = -1;
                                if (!jc.parse_i64(uv)) return nullptr;
                                if (uv >= 0 && uv <= static_cast<int64_t>(kMaxHfVocabId)) {
                                    model_unk_id = static_cast<int32_t>(uv);
                                }
                            }
                        } else if (sv_k == "unk_token") {
                            if (!jc.consume_null()) {
                                if (!jc.parse_string(model_unk_token)) return nullptr;
                            }
                        } else if (sv_k == "vocab") {
                            const char vc = jc.peek();
                            if (vc == '{') {
                                jc.consume('{');
                                vocab.reserve(65536u);
                                in_base_vocab.reserve(65536u);
                                if (!jc.consume('}')) {
                                    for (;;) {
                                        if (!jc.parse_string_view(sv_k, scratch_k) || !jc.consume(':')) {
                                            return nullptr;
                                        }
                                        int64_t id64 = -1;
                                        if (!jc.parse_i64(id64) || id64 < 0 ||
                                            static_cast<size_t>(id64) > kMaxHfVocabId) {
                                            return nullptr;
                                        }
                                        const size_t idx = static_cast<size_t>(id64);
                                        if (idx >= vocab.size()) {
                                            vocab.resize(idx + 1u);
                                            in_base_vocab.resize(idx + 1u, 0u);
                                        }
                                        vocab[idx].assign(sv_k.data(), sv_k.size());
                                        in_base_vocab[idx] = 1u;
                                        if (jc.consume(',')) continue;
                                        if (jc.consume('}')) break;
                                        return nullptr;
                                    }
                                }
                            } else if (vc == '[') {
                                vocab_is_array = true;
                                jc.consume('[');
                                vocab.reserve(65536u);
                                in_base_vocab.reserve(65536u);
                                scores.reserve(65536u);
                                if (!jc.consume(']')) {
                                    for (;;) {
                                        if (!jc.consume('[')) return nullptr;
                                        if (!jc.parse_string_view(sv_k, scratch_k) || !jc.consume(',')) {
                                            return nullptr;
                                        }
                                        double sc = 0.0;
                                        if (!jc.parse_f64(sc) || !jc.consume(']')) return nullptr;
                                        if (vocab.size() > kMaxHfVocabId) return nullptr;
                                        vocab.emplace_back(sv_k.data(), sv_k.size());
                                        in_base_vocab.push_back(1u);
                                        scores.push_back(static_cast<float>(sc));
                                        if (jc.consume(',')) continue;
                                        if (jc.consume(']')) break;
                                        return nullptr;
                                    }
                                }
                            } else {
                                return nullptr;
                            }
                        } else if (sv_k == "merges") {
                            if (!jc.consume('[')) return nullptr;
                            merge_spans.reserve(65536u);
                            merge_arena.reserve(std::min<size_t>(src.size() / 2u, 32u << 20));
                            if (!jc.consume(']')) {
                                for (;;) {
                                    const char mc = jc.peek();
                                    if (mc == '"') {
                                        if (!jc.parse_string_view(sv_v, scratch_v)) return nullptr;
                                        if (sv_v.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 1u)) {
                                            const uint64_t off = static_cast<uint64_t>(merge_arena.size());
                                            merge_arena.append(sv_v.data(), sv_v.size());
                                            merge_spans.push_back(HfMergeSpan{
                                                off,
                                                static_cast<uint32_t>(sv_v.size()),
                                                0u,
                                                std::numeric_limits<uint32_t>::max()
                                            });
                                        }
                                    } else if (mc == '[') {
                                        jc.consume('[');
                                        if (!jc.parse_string_view(sv_k, scratch_k) || !jc.consume(',') ||
                                            !jc.parse_string_view(sv_v, scratch_v) || !jc.consume(']')) {
                                            return nullptr;
                                        }
                                        if (sv_k.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 1u) &&
                                            sv_v.size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 1u)) {
                                            const uint64_t loff = static_cast<uint64_t>(merge_arena.size());
                                            merge_arena.append(sv_k.data(), sv_k.size());
                                            const uint64_t roff = static_cast<uint64_t>(merge_arena.size());
                                            merge_arena.append(sv_v.data(), sv_v.size());
                                            merge_spans.push_back(HfMergeSpan{
                                                loff,
                                                static_cast<uint32_t>(sv_k.size()),
                                                roff,
                                                static_cast<uint32_t>(sv_v.size())
                                            });
                                        }
                                    } else {
                                        return nullptr;
                                    }
                                    if (jc.consume(',')) continue;
                                    if (jc.consume(']')) break;
                                    return nullptr;
                                }
                            }
                        } else {
                            if (!jc.skip_value()) return nullptr;
                        }
                        if (jc.consume(',')) continue;
                        if (jc.consume('}')) break;
                        return nullptr;
                    }
                }
            } else if (sv_k == "added_tokens") {
                if (!jc.consume('[')) return nullptr;
                if (!jc.consume(']')) {
                    for (;;) {
                        if (!jc.consume('{')) return nullptr;
                        HfAddedToken at;
                        if (!jc.consume('}')) {
                            for (;;) {
                                if (!jc.parse_string_view(sv_k, scratch_k) || !jc.consume(':')) {
                                    return nullptr;
                                }
                                if (sv_k == "id") {
                                    int64_t aid = -1;
                                    if (!jc.parse_i64(aid)) return nullptr;
                                    if (aid >= 0 && static_cast<size_t>(aid) <= kMaxHfVocabId) {
                                        at.id = static_cast<int32_t>(aid);
                                    }
                                } else if (sv_k == "content") {
                                    if (!jc.parse_string(at.content)) return nullptr;
                                } else if (sv_k == "special") {
                                    if (!jc.parse_bool(at.special)) return nullptr;
                                } else {
                                    if (!jc.skip_value()) return nullptr;
                                }
                                if (jc.consume(',')) continue;
                                if (jc.consume('}')) break;
                                return nullptr;
                            }
                        }
                        if (at.id >= 0 && !at.content.empty()) {
                            added_tokens.push_back(std::move(at));
                        }
                        if (jc.consume(',')) continue;
                        if (jc.consume(']')) break;
                        return nullptr;
                    }
                }
            } else {
                if (!jc.skip_value()) return nullptr;
            }
            if (jc.consume(',')) continue;
            if (jc.consume('}')) break;
            return nullptr;
        }
    }

    jc.skip_ws();
    if (!jc.at_end()) return nullptr;
    if (vocab.empty()) return nullptr;

    // Release raw JSON text memory before allocating hash maps and tries.
    json_buf.clear();
    json_buf.shrink_to_fit();

    const std::string mt_lower = to_lower_ascii(model_type);
    uint32_t mode = NEXUS_TOK_MODE_BYTE_BPE;
    if (mt_lower == "bpe") {
        mode = NEXUS_TOK_MODE_BYTE_BPE;
    } else if (mt_lower == "unigram") {
        mode = NEXUS_TOK_MODE_UNIGRAM;
    } else if (vocab_is_array) {
        mode = NEXUS_TOK_MODE_UNIGRAM;
    } else if (!merge_spans.empty()) {
        mode = NEXUS_TOK_MODE_BYTE_BPE;
    }

    auto* tok = new (std::nothrow) NexusTokenizer();
    if (!tok) return nullptr;
    tok->mode = mode;

    std::vector<std::pair<std::string, int32_t>> split_candidates;
    if (!added_tokens.empty()) {
        size_t max_size = vocab.size();
        for (const auto& at : added_tokens) {
            if (at.id >= 0 && static_cast<size_t>(at.id) + 1u > max_size) {
                max_size = static_cast<size_t>(at.id) + 1u;
            }
        }
        if (max_size > kMaxHfVocabId + 1u) {
            delete tok;
            return nullptr;
        }
        vocab.resize(max_size);
        in_base_vocab.resize(max_size, 0u);
        tok->token_types.assign(max_size, kTokTypeUndefined);
        for (size_t i = 0u; i < max_size; ++i) {
            if (in_base_vocab[i] != 0u) {
                tok->token_types[i] = kTokTypeNormal;
            }
        }
        tok->has_token_types = true;

        split_candidates.reserve(added_tokens.size());
        for (const auto& at : added_tokens) {
            const size_t idx = static_cast<size_t>(at.id);
            if (vocab[idx].empty()) {
                vocab[idx] = at.content;
                tok->token_types[idx] = at.special ? kTokTypeControl : kTokTypeUserDefined;
                split_candidates.emplace_back(at.content, at.id);
            } else if (vocab[idx] == at.content) {
                if (at.special) {
                    tok->token_types[idx] = kTokTypeControl;
                    split_candidates.emplace_back(at.content, at.id);
                } else if (in_base_vocab[idx] == 0u) {
                    tok->token_types[idx] = kTokTypeUserDefined;
                    split_candidates.emplace_back(at.content, at.id);
                }
            }
            // Do not overwrite an existing differing regular vocabulary token.

            if (at.special || in_base_vocab[idx] == 0u) {
                if (vocab[idx] == at.content) {
                    if (tok->bos_id < 0 && is_generic_bos_marker(at.content)) tok->bos_id = at.id;
                    if (tok->eos_id < 0 && is_generic_eos_marker(at.content)) tok->eos_id = at.id;
                    if (tok->unk_id < 0 && is_generic_unk_marker(at.content)) tok->unk_id = at.id;
                    if (tok->pad_id < 0 && is_generic_pad_marker(at.content)) tok->pad_id = at.id;
                }
            }
        }
    }

    const int32_t vsz = static_cast<int32_t>(vocab.size());
    if (tok->unk_id < 0 && model_unk_id >= 0 && model_unk_id < vsz) {
        tok->unk_id = model_unk_id;
    }
    if (tok->unk_id < 0 && !model_unk_token.empty()) {
        for (size_t i = 0u; i < vocab.size(); ++i) {
            if (vocab[i] == model_unk_token) {
                tok->unk_id = static_cast<int32_t>(i);
                break;
            }
        }
    }

    // Prefer explicit sibling config.json bos/eos IDs over heuristic added_tokens markers.
    {
        const std::string parent = nexus::safetensors::detail::parent_directory(tok_path);
        const std::string cfg_path = nexus::safetensors::detail::join_path(parent, "config.json");
        nexus::safetensors::HfConfigJson cfg;
        if (nexus::safetensors::parse_hf_config_json(cfg_path, cfg)) {
            if (cfg.bos_token_id >= 0 && cfg.bos_token_id < vsz) {
                tok->bos_id = cfg.bos_token_id;
            }
            if (cfg.eos_token_id >= 0 && cfg.eos_token_id < vsz) {
                tok->eos_id = cfg.eos_token_id;
            }
        }
    }

    tok->id_to_tok = std::move(vocab);
    tok->scores = std::move(scores);
    const std::vector<std::string> no_lines;
    tok->build_indexes(no_lines, -1, /*allow_byte_bpe_autodetect=*/false);

    if (!merge_spans.empty()) {
        tok->merges.reserve(merge_spans.size());
        std::string combined;
        for (size_t r = 0u; r < merge_spans.size(); ++r) {
            if (r > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) break;
            const HfMergeSpan& ms = merge_spans[r];
            if (ms.r_len == std::numeric_limits<uint32_t>::max()) {
                const std::string_view line(merge_arena.data() + ms.l_off, ms.l_len);
                (void)tok->insert_merge_line(line, static_cast<uint32_t>(r), combined);
            } else {
                const std::string_view lv(merge_arena.data() + ms.l_off, ms.l_len);
                const std::string_view rv(merge_arena.data() + ms.r_off, ms.r_len);
                (void)tok->insert_merge_pair(lv, rv, static_cast<uint32_t>(r), combined);
            }
        }
    }

    if (!split_candidates.empty()) {
        tok->build_added_tok_trie(split_candidates);
    }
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

NEXUS_API NexusTokenizer* nexus_tokenizer_load_hf_json(const char* path_utf8) {
    if (!path_utf8 || path_utf8[0] == '\0') return nullptr;
    try {
        std::string path(path_utf8);
        if (is_directory_utf8(path)) {
            path = nexus::safetensors::detail::join_path(path, "tokenizer.json");
        }
        return load_tokenizer_hf_json_file(path);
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
            if (!tok->encode_text(text_utf8, text_len, ids)) return -1;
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

            const int32_t tt = tok->token_type_of(id);
            const bool is_literal_added = tok->has_token_types &&
                (tt == kTokTypeControl ||
                 (tt == kTokTypeUserDefined &&
                  (!tok->use_spm_space || piece.find(kSpmSpace) == std::string::npos)));

            // Keep raw unmapped pieces and control/user-defined added tokens intact.
            if (is_literal_added) {
                out.append(piece);
                stripped_prefix_space = true;
            } else if (tok->mode == NEXUS_TOK_MODE_BYTE_BPE) {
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
