/*
 * NEXUS v37.0 SOLARIS Flat SoA Online Suffix Automaton (SAM) Drafter
 *
 * Bit-exact parity with nexus/core/sam_drafter.py (KL == 0 proposal source):
 *   - Flat SoA arrays: tokens, length, link, endpos, prev_endpos, edge_head
 *   - Bump-allocated EdgeNode arena + pow2 open-addressed (state<<32 | u32(tok)) table
 *   - Lazy grow from cap=4096, zero per-step malloc after warmup
 *   - Safe int64_t ABI boundary: lossless fallback map if any token falls outside int32_t
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint64_t kEmptyKey = ~0ull;
constexpr size_t   kInitialHtCap = 4096u;
constexpr uint32_t kMaxStates = 0xFFFFFFFEu;

inline uint64_t mix64(uint64_t k) noexcept {
    k ^= k >> 30;
    k *= 0xbf58476d1ce4e5b9ull;
    k ^= k >> 27;
    k *= 0x94d049bb133111ebull;
    k ^= k >> 31;
    return k;
}

inline uint64_t pack_key(uint32_t state, int32_t tok) noexcept {
    return (static_cast<uint64_t>(state) << 32) | static_cast<uint32_t>(tok);
}

inline bool fits_i32(int64_t tok) noexcept {
    return tok >= static_cast<int64_t>((std::numeric_limits<int32_t>::min)()) &&
           tok <= static_cast<int64_t>((std::numeric_limits<int32_t>::max)());
}

struct EdgeNode {
    int32_t tok;
    int32_t to;
    int32_t next;
};

struct WideEdgeKey {
    uint32_t state;
    int64_t  tok;
    bool operator==(const WideEdgeKey& o) const noexcept {
        return state == o.state && tok == o.tok;
    }
};

struct WideEdgeKeyHash {
    size_t operator()(const WideEdgeKey& k) const noexcept {
        const uint64_t a = mix64(static_cast<uint64_t>(k.state));
        const uint64_t b = mix64(static_cast<uint64_t>(k.tok));
        return static_cast<size_t>(a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2)));
    }
};

struct WideEdgeNode {
    int64_t tok;
    int32_t to;
    int32_t next;
};

} // anonymous namespace

struct NexusSamHandle {
    uint32_t max_tokens = 131072u;
    uint32_t rollovers = 0u;
    int32_t  last = 0;

    // Flat SoA state tables
    std::vector<int32_t> tokens32;
    std::vector<int32_t> length;
    std::vector<int32_t> link;
    std::vector<int32_t> endpos;
    std::vector<int32_t> prev_endpos;
    std::vector<int32_t> edge_head;

    // Edge bump arena + pow2 open-addressed hash table (state<<32 | uint32(tok))
    std::vector<EdgeNode> edges;
    std::vector<uint64_t> ht_keys;
    std::vector<int32_t>  ht_vals;
    size_t ht_size = 0u;
    size_t ht_mask = 0u;

    // Reusable rollover scratch (zero per-rollover malloc after warmup)
    std::vector<int32_t> tail32_buf;

    // Lossless wide-token fallback (only engaged if an int64_t token exceeds int32_t range)
    bool wide_mode = false;
    std::vector<int64_t> tokens64;
    std::vector<WideEdgeNode> wide_edges;
    std::unordered_map<WideEdgeKey, int32_t, WideEdgeKeyHash> wide_ht;
    std::vector<int64_t> tail64_buf;

    uint32_t tok_len() const noexcept {
        return wide_mode ? static_cast<uint32_t>(tokens64.size())
                         : static_cast<uint32_t>(tokens32.size());
    }

    int64_t token_at(uint32_t idx) const noexcept {
        return wide_mode ? tokens64[idx] : static_cast<int64_t>(tokens32[idx]);
    }

    void reset_state(bool reset_roll) {
        if (reset_roll) {
            rollovers = 0u;
        }
        tokens32.clear();
        tokens64.clear();
        wide_mode = false;
        length.clear();
        link.clear();
        endpos.clear();
        prev_endpos.clear();
        edge_head.clear();
        edges.clear();
        wide_edges.clear();
        wide_ht.clear();
        if (!ht_keys.empty() && ht_size > 0u) {
            std::fill(ht_keys.begin(), ht_keys.end(), kEmptyKey);
        }
        ht_size = 0u;
        last = 0;

        length.push_back(0);
        link.push_back(-1);
        endpos.push_back(-1);
        prev_endpos.push_back(-1);
        edge_head.push_back(-1);
    }

    void ensure_ht_cap(size_t need_entries) {
        if (ht_keys.empty()) {
            size_t cap = kInitialHtCap;
            while (cap < need_entries * 2u) cap <<= 1;
            ht_keys.assign(cap, kEmptyKey);
            ht_vals.assign(cap, -1);
            ht_mask = cap - 1u;
            ht_size = 0u;
            return;
        }
        if ((need_entries + 1u) * 10u < ht_keys.size() * 7u) return;
        const size_t new_cap = ht_keys.size() << 1;
        std::vector<uint64_t> new_keys(new_cap, kEmptyKey);
        std::vector<int32_t>  new_vals(new_cap, -1);
        const size_t new_mask = new_cap - 1u;
        for (size_t i = 0u; i < ht_keys.size(); ++i) {
            const uint64_t k = ht_keys[i];
            if (k == kEmptyKey) continue;
            size_t slot = static_cast<size_t>(mix64(k)) & new_mask;
            while (new_keys[slot] != kEmptyKey) slot = (slot + 1u) & new_mask;
            new_keys[slot] = k;
            new_vals[slot] = ht_vals[i];
        }
        ht_keys.swap(new_keys);
        ht_vals.swap(new_vals);
        ht_mask = new_mask;
    }

    int32_t ht_find(uint32_t state, int32_t tok) const noexcept {
        if (ht_size == 0u || ht_keys.empty()) return -1;
        const uint64_t k = pack_key(state, tok);
        size_t slot = static_cast<size_t>(mix64(k)) & ht_mask;
        while (true) {
            const uint64_t cur = ht_keys[slot];
            if (cur == k) return ht_vals[slot];
            if (cur == kEmptyKey) return -1;
            slot = (slot + 1u) & ht_mask;
        }
    }

    void ht_put(uint32_t state, int32_t tok, int32_t to) {
        ensure_ht_cap(ht_size + 1u);
        const uint64_t k = pack_key(state, tok);
        size_t slot = static_cast<size_t>(mix64(k)) & ht_mask;
        while (true) {
            const uint64_t cur = ht_keys[slot];
            if (cur == k) {
                ht_vals[slot] = to;
                return;
            }
            if (cur == kEmptyKey) {
                ht_keys[slot] = k;
                ht_vals[slot] = to;
                ++ht_size;
                return;
            }
            slot = (slot + 1u) & ht_mask;
        }
    }

    int32_t get_edge(int32_t state, int64_t tok) const noexcept {
        if (wide_mode) {
            auto it = wide_ht.find(WideEdgeKey{static_cast<uint32_t>(state), tok});
            return (it != wide_ht.end()) ? it->second : -1;
        }
        if (!fits_i32(tok)) return -1;
        return ht_find(static_cast<uint32_t>(state), static_cast<int32_t>(tok));
    }

    void add_new_edge32(int32_t state, int32_t tok, int32_t to) {
        const int32_t e_idx = static_cast<int32_t>(edges.size());
        edges.push_back(EdgeNode{tok, to, edge_head[state]});
        edge_head[state] = e_idx;
        ht_put(static_cast<uint32_t>(state), tok, to);
    }

    void update_edge32(int32_t state, int32_t tok, int32_t to) {
        ht_put(static_cast<uint32_t>(state), tok, to);
        for (int32_t e = edge_head[state]; e != -1; e = edges[e].next) {
            if (edges[e].tok == tok) {
                edges[e].to = to;
                return;
            }
        }
    }

    void add_new_edge64(int32_t state, int64_t tok, int32_t to) {
        const int32_t e_idx = static_cast<int32_t>(wide_edges.size());
        wide_edges.push_back(WideEdgeNode{tok, to, edge_head[state]});
        edge_head[state] = e_idx;
        wide_ht[WideEdgeKey{static_cast<uint32_t>(state), tok}] = to;
    }

    void update_edge64(int32_t state, int64_t tok, int32_t to) {
        wide_ht[WideEdgeKey{static_cast<uint32_t>(state), tok}] = to;
        for (int32_t e = edge_head[state]; e != -1; e = wide_edges[e].next) {
            if (wide_edges[e].tok == tok) {
                wide_edges[e].to = to;
                return;
            }
        }
    }

    void promote_to_wide() {
        if (wide_mode) return;
        wide_mode = true;
        tokens64.resize(tokens32.size());
        for (size_t i = 0u; i < tokens32.size(); ++i) {
            tokens64[i] = static_cast<int64_t>(tokens32[i]);
        }
        tokens32.clear();

        wide_edges.clear();
        wide_edges.reserve(edges.size());
        wide_ht.clear();
        wide_ht.reserve(ht_size + 16u);
        for (uint32_t s = 0u; s < static_cast<uint32_t>(edge_head.size()); ++s) {
            int32_t new_head = -1;
            for (int32_t e = edge_head[s]; e != -1; e = edges[e].next) {
                const int64_t t64 = static_cast<int64_t>(edges[e].tok);
                const int32_t to = edges[e].to;
                const int32_t ne = static_cast<int32_t>(wide_edges.size());
                wide_edges.push_back(WideEdgeNode{t64, to, new_head});
                new_head = ne;
                wide_ht[WideEdgeKey{s, t64}] = to;
            }
            edge_head[s] = new_head;
        }
        edges.clear();
        if (!ht_keys.empty() && ht_size > 0u) {
            std::fill(ht_keys.begin(), ht_keys.end(), kEmptyKey);
        }
        ht_size = 0u;
    }

    int32_t new_state(int32_t len_v, int32_t lnk_v, int32_t ep_v, int32_t pep_v) {
        const int32_t id = static_cast<int32_t>(length.size());
        length.push_back(len_v);
        link.push_back(lnk_v);
        endpos.push_back(ep_v);
        prev_endpos.push_back(pep_v);
        edge_head.push_back(-1);
        return id;
    }

    void clear_graph_keep_capacity() {
        length.clear();
        link.clear();
        endpos.clear();
        prev_endpos.clear();
        edge_head.clear();
        edges.clear();
        wide_edges.clear();
        wide_ht.clear();
        if (!ht_keys.empty() && ht_size > 0u) {
            std::fill(ht_keys.begin(), ht_keys.end(), kEmptyKey);
        }
        ht_size = 0u;
        last = 0;
        length.push_back(0);
        link.push_back(-1);
        endpos.push_back(-1);
        prev_endpos.push_back(-1);
        edge_head.push_back(-1);
    }

    void append_single32(int32_t tok_i, int32_t max_ep_steps) {
        const int32_t pos = static_cast<int32_t>(tokens32.size());
        tokens32.push_back(tok_i);
        const int32_t cur = new_state(length[last] + 1, 0, pos, -1);
        int32_t p = last;
        while (p != -1 && ht_find(static_cast<uint32_t>(p), tok_i) < 0) {
            add_new_edge32(p, tok_i, cur);
            p = link[p];
        }
        if (p == -1) {
            link[cur] = 0;
        } else {
            const int32_t q = ht_find(static_cast<uint32_t>(p), tok_i);
            if (length[p] + 1 == length[q]) {
                link[cur] = q;
            } else {
                const int32_t clone = new_state(length[p] + 1, link[q], endpos[q], prev_endpos[q]);
                for (int32_t e = edge_head[q]; e != -1; e = edges[e].next) {
                    add_new_edge32(clone, edges[e].tok, edges[e].to);
                }
                while (p != -1 && ht_find(static_cast<uint32_t>(p), tok_i) == q) {
                    update_edge32(p, tok_i, clone);
                    p = link[p];
                }
                link[q] = clone;
                link[cur] = clone;
            }
        }
        last = cur;

        int32_t s = link[cur];
        int32_t steps = 0;
        while (s > 0 && steps < max_ep_steps) {
            if (endpos[s] != pos) {
                prev_endpos[s] = endpos[s];
                endpos[s] = pos;
            }
            s = link[s];
            ++steps;
        }
    }

    void append_single64(int64_t tok_i, int32_t max_ep_steps) {
        const int32_t pos = static_cast<int32_t>(tokens64.size());
        tokens64.push_back(tok_i);
        const int32_t cur = new_state(length[last] + 1, 0, pos, -1);
        int32_t p = last;
        while (p != -1) {
            auto it = wide_ht.find(WideEdgeKey{static_cast<uint32_t>(p), tok_i});
            if (it != wide_ht.end()) break;
            add_new_edge64(p, tok_i, cur);
            p = link[p];
        }
        if (p == -1) {
            link[cur] = 0;
        } else {
            const int32_t q = wide_ht.find(WideEdgeKey{static_cast<uint32_t>(p), tok_i})->second;
            if (length[p] + 1 == length[q]) {
                link[cur] = q;
            } else {
                const int32_t clone = new_state(length[p] + 1, link[q], endpos[q], prev_endpos[q]);
                // Copy edge indices first because add_new_edge64 may reallocate wide_edges.
                std::vector<std::pair<int64_t, int32_t>> q_edges;
                for (int32_t e = edge_head[q]; e != -1; e = wide_edges[e].next) {
                    q_edges.emplace_back(wide_edges[e].tok, wide_edges[e].to);
                }
                for (const auto& kv : q_edges) {
                    add_new_edge64(clone, kv.first, kv.second);
                }
                while (p != -1) {
                    auto it = wide_ht.find(WideEdgeKey{static_cast<uint32_t>(p), tok_i});
                    if (it == wide_ht.end() || it->second != q) break;
                    update_edge64(p, tok_i, clone);
                    p = link[p];
                }
                link[q] = clone;
                link[cur] = clone;
            }
        }
        last = cur;

        int32_t s = link[cur];
        int32_t steps = 0;
        while (s > 0 && steps < max_ep_steps) {
            if (endpos[s] != pos) {
                prev_endpos[s] = endpos[s];
                endpos[s] = pos;
            }
            s = link[s];
            ++steps;
        }
    }

    int32_t rollover_if_needed() {
        const uint32_t n = tok_len();
        if (max_tokens == 0u || n < max_tokens) return 0;
        if (n <= 1u) {
            ++rollovers;
            reset_state(false);
            return 0;
        }
        const uint32_t keep = std::min<uint32_t>(n - 1u, std::max<uint32_t>(16u, max_tokens / 2u));
        if (keep == 0u) {
            ++rollovers;
            reset_state(false);
            return 0;
        }
        if (wide_mode) {
            tail64_buf.assign(tokens64.end() - keep, tokens64.end());
            ++rollovers;
            tokens64.clear();
            clear_graph_keep_capacity();
            bool all_i32 = true;
            for (int64_t t : tail64_buf) {
                if (!fits_i32(t)) { all_i32 = false; break; }
            }
            if (all_i32) {
                wide_mode = false;
                for (int64_t t : tail64_buf) append_single32(static_cast<int32_t>(t), 16);
            } else {
                for (int64_t t : tail64_buf) append_single64(t, 16);
            }
        } else {
            tail32_buf.assign(tokens32.end() - keep, tokens32.end());
            ++rollovers;
            tokens32.clear();
            clear_graph_keep_capacity();
            for (int32_t t : tail32_buf) append_single32(t, 16);
        }
        return 0;
    }

    int32_t append_one(int64_t tok, int32_t max_ep_steps) {
        if (length.size() + 2u >= static_cast<size_t>(kMaxStates)) {
            return -2;
        }
        const int32_t ep_steps = (max_ep_steps > 0) ? max_ep_steps : 16;
        rollover_if_needed();
        if (!wide_mode && !fits_i32(tok)) {
            promote_to_wide();
        }
        if (wide_mode) {
            append_single64(tok, ep_steps);
        } else {
            append_single32(static_cast<int32_t>(tok), ep_steps);
        }
        return 0;
    }
};

extern "C" {

NEXUS_API NexusSamHandle* nexus_sam_create(uint32_t max_tokens) {
    try {
        auto* h = new (std::nothrow) NexusSamHandle();
        if (!h) return nullptr;
        h->max_tokens = max_tokens;
        h->reset_state(true);
        return h;
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_sam_free(NexusSamHandle* h) {
    delete h;
}

NEXUS_API void nexus_sam_reset(NexusSamHandle* h, int32_t reset_rollovers) {
    if (!h) return;
    try {
        h->reset_state(reset_rollovers != 0);
    } catch (...) {
    }
}

NEXUS_API int32_t nexus_sam_extend_one(NexusSamHandle* h, int64_t tok, int32_t max_ep_steps) {
    if (!h) return -1;
    try {
        return h->append_one(tok, max_ep_steps);
    } catch (...) {
        return -2;
    }
}

NEXUS_API int32_t nexus_sam_extend_batch(NexusSamHandle* h, const int64_t* toks, uint32_t count) {
    if (!h || (count > 0u && !toks)) return -1;
    if (count == 0u) return 0;
    try {
        const int32_t ep_steps = (count > 16u) ? 6 : 16;
        for (uint32_t i = 0u; i < count; ++i) {
            const int32_t rc = h->append_one(toks[i], ep_steps);
            if (rc != 0) return rc;
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

NEXUS_API int32_t nexus_sam_propose_with_period(
    const NexusSamHandle* h,
    const int64_t* suffix_or_null,
    uint32_t suffix_len,
    uint32_t max_len,
    uint32_t min_match,
    int32_t  is_live_tail,
    int64_t* out_tokens,
    NexusSamProposal* out_meta
) {
    if (!h || !out_meta) return -1;
    out_meta->out_len = 0u;
    out_meta->matched_len = 0u;
    out_meta->period = 0u;
    out_meta->rollovers = h->rollovers;

    const uint32_t n = h->tok_len();
    const uint32_t mm = std::max<uint32_t>(1u, min_match);
    const uint32_t ml = max_len;
    const bool live_flag = (is_live_tail != 0);

    uint32_t eff_suf_len = suffix_len;
    bool use_live_buf = false;
    if (!suffix_or_null || suffix_len == 0u) {
        if (!live_flag) return 0;
        eff_suf_len = std::min<uint32_t>(n, 16u);
        use_live_buf = true;
    }
    if (ml == 0u || n < mm + 1u || eff_suf_len == 0u) return 0;

    auto suf_at = [&](uint32_t idx) noexcept -> int64_t {
        if (use_live_buf) return h->token_at((n - eff_suf_len) + idx);
        return suffix_or_null[idx];
    };

    const uint32_t tail_start = (eff_suf_len > 16u) ? (eff_suf_len - 16u) : 0u;
    const uint32_t tail_len = eff_suf_len - tail_start;

    uint32_t best_match_len = 0u;
    int32_t best_endpos = -1;
    int32_t best_prev_ep = -1;

    bool tail_matches_live = live_flag;
    if (!tail_matches_live && n >= tail_len) {
        const uint32_t base = n - tail_len;
        tail_matches_live = true;
        for (uint32_t i = 0u; i < tail_len; ++i) {
            if (h->token_at(base + i) != suf_at(tail_start + i)) {
                tail_matches_live = false;
                break;
            }
        }
    }

    if (tail_matches_live && n >= tail_len) {
        int32_t st = h->link[h->last];
        while (st > 0) {
            if (static_cast<uint32_t>(h->length[st]) < mm) break;
            int32_t ep = -1;
            int32_t pep = -1;
            if (h->endpos[st] >= 0 && static_cast<uint32_t>(h->endpos[st]) < n - 1u) {
                ep = h->endpos[st];
                pep = h->prev_endpos[st];
            } else if (h->prev_endpos[st] >= 0 && static_cast<uint32_t>(h->prev_endpos[st]) < n - 1u) {
                ep = h->prev_endpos[st];
                pep = -1;
            }
            if (ep >= 0) {
                best_match_len = std::min<uint32_t>(static_cast<uint32_t>(h->length[st]), tail_len);
                best_endpos = ep;
                best_prev_ep = pep;
                break;
            }
            st = h->link[st];
        }
        if (best_endpos < 0) return 0;
    } else {
        for (uint32_t start = 0u; start < tail_len; ++start) {
            const uint32_t span_len = tail_len - start;
            if (span_len < mm || span_len <= best_match_len) break;
            int32_t st = 0;
            bool ok = true;
            for (uint32_t i = tail_start + start; i < eff_suf_len; ++i) {
                const int32_t nxt = h->get_edge(st, suf_at(i));
                if (nxt < 0) { ok = false; break; }
                st = nxt;
            }
            if (!ok) continue;
            int32_t ep = -1;
            int32_t pep = -1;
            if (h->endpos[st] >= 0 && static_cast<uint32_t>(h->endpos[st]) < n - 1u) {
                ep = h->endpos[st];
                pep = h->prev_endpos[st];
            } else if (h->prev_endpos[st] >= 0 && static_cast<uint32_t>(h->prev_endpos[st]) < n - 1u) {
                ep = h->prev_endpos[st];
                pep = -1;
            }
            if (ep >= 0) {
                best_match_len = span_len;
                best_endpos = ep;
                best_prev_ep = pep;
                break;
            }
            int32_t lnk = h->link[st];
            while (lnk > 0 && static_cast<uint32_t>(h->length[lnk]) >= mm) {
                int32_t ep2 = -1;
                int32_t pep2 = -1;
                if (h->endpos[lnk] >= 0 && static_cast<uint32_t>(h->endpos[lnk]) < n - 1u) {
                    ep2 = h->endpos[lnk];
                    pep2 = h->prev_endpos[lnk];
                } else if (h->prev_endpos[lnk] >= 0 && static_cast<uint32_t>(h->prev_endpos[lnk]) < n - 1u) {
                    ep2 = h->prev_endpos[lnk];
                    pep2 = -1;
                }
                if (ep2 >= 0) {
                    best_match_len = static_cast<uint32_t>(h->length[lnk]);
                    best_endpos = ep2;
                    best_prev_ep = pep2;
                    break;
                }
                lnk = h->link[lnk];
            }
            if (best_endpos >= 0) break;
        }
    }

    if (best_endpos < 0) return 0;

    int64_t stack_cont[256];
    std::vector<int64_t> heap_cont;
    int64_t* cont = stack_cont;
    if (out_tokens) {
        cont = out_tokens;
    } else if (ml > 256u) {
        try {
            heap_cont.resize(ml);
            cont = heap_cont.data();
        } catch (...) {
            return -2;
        }
    }

    const uint32_t ep_u = static_cast<uint32_t>(best_endpos);
    const uint32_t cont_start = ep_u + 1u;
    const uint32_t cont_end = std::min<uint32_t>(n, cont_start + ml);
    uint32_t cont_len = cont_end - cont_start;
    for (uint32_t i = 0u; i < cont_len; ++i) {
        cont[i] = h->token_at(cont_start + i);
    }

    const uint32_t period = (n - 1u) - ep_u;
    bool overlap_ok = false;
    if (best_match_len >= 2u &&
        period > 0u &&
        (ep_u + 1u) >= best_match_len &&
        n >= best_match_len &&
        tail_len >= best_match_len) {
        const uint32_t n_base = n - best_match_len;
        const uint32_t ep_base = (ep_u + 1u) - best_match_len;
        const uint32_t sf_base = eff_suf_len - best_match_len;
        overlap_ok = true;
        if (!live_flag) {
            for (uint32_t i = 0u; i < best_match_len; ++i) {
                if (h->token_at(n_base + i) != suf_at(sf_base + i)) {
                    overlap_ok = false;
                    break;
                }
            }
        }
        if (overlap_ok) {
            for (uint32_t i = 0u; i < best_match_len; ++i) {
                if (h->token_at(ep_base + i) != h->token_at(n_base + i)) {
                    overlap_ok = false;
                    break;
                }
            }
        }
    }

    uint32_t period_out = (overlap_ok && best_match_len >= 2u * period) ? period : 0u;
    if (overlap_ok && period < ml && cont_len == period) {
        while (cont_len < ml) {
            cont[cont_len] = cont[cont_len - period];
            ++cont_len;
        }
    }

    if (cont_len < ml &&
        best_prev_ep >= 0 &&
        static_cast<uint32_t>(best_prev_ep) < n - 1u &&
        (n - 1u - static_cast<uint32_t>(best_prev_ep)) > period) {
        const uint32_t alt_start = static_cast<uint32_t>(best_prev_ep) + 1u;
        const uint32_t alt_end = std::min<uint32_t>(n, alt_start + ml);
        const uint32_t alt_len = alt_end - alt_start;
        if (alt_len > cont_len) {
            for (uint32_t i = 0u; i < alt_len; ++i) {
                cont[i] = h->token_at(alt_start + i);
            }
            cont_len = alt_len;
            period_out = 0u;
        }
    }

    out_meta->out_len = cont_len;
    out_meta->matched_len = best_match_len;
    out_meta->period = period_out;
    out_meta->rollovers = h->rollovers;
    return 0;
}

NEXUS_API uint32_t nexus_sam_len(const NexusSamHandle* h) {
    return h ? h->tok_len() : 0u;
}

NEXUS_API uint32_t nexus_sam_rollovers(const NexusSamHandle* h) {
    return h ? h->rollovers : 0u;
}

NEXUS_API uint32_t nexus_sam_get_tail(const NexusSamHandle* h, int64_t* out_tokens, uint32_t max_count) {
    if (!h || !out_tokens || max_count == 0u) return 0u;
    const uint32_t n = h->tok_len();
    const uint32_t take = std::min<uint32_t>(n, max_count);
    const uint32_t start = n - take;
    for (uint32_t i = 0u; i < take; ++i) {
        out_tokens[i] = h->token_at(start + i);
    }
    return take;
}

} // extern "C"
