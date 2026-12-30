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
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
  #include <malloc.h>
#endif

#if defined(__AVX2__) && (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
  #include <immintrin.h>
  #define NEXUS_SAM_HAS_AVX2 1
#else
  #define NEXUS_SAM_HAS_AVX2 0
#endif

#if defined(__aarch64__) || defined(__ARM_NEON)
  #include <arm_neon.h>
  #define NEXUS_SAM_HAS_NEON 1
#else
  #define NEXUS_SAM_HAS_NEON 0
#endif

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

constexpr size_t   kJacobiCap = 4096u;
constexpr size_t   kJacobiMask = kJacobiCap - 1u;
constexpr size_t   kJacobiContMax = 15u;
constexpr size_t   kNgInitCap = 4096u;
constexpr size_t   kNgMaxCap = 65536u;

struct JacobiEntry {
    int32_t k0 = 0;
    int32_t k1 = 0;
    int32_t k2 = 0;
    uint8_t order = 0u;  // 0=empty, 1..3
    uint8_t len = 0u;
    uint8_t pad[2]{};
    int32_t cont[kJacobiContMax]{};
};

struct Top4NgramEntry {
    int32_t  k0 = 0;
    int32_t  k1 = 0;
    int32_t  k2 = 0;
    uint32_t total = 0u;  // 0=empty
    int32_t  tok[4]{};
    uint32_t cnt[4]{};
    uint8_t  used = 0u;
    uint8_t  order = 0u;  // 0=empty, 2..3
    uint8_t  pad[2]{};
};

inline uint64_t hash_ng1(int32_t a) noexcept {
    return mix64(static_cast<uint64_t>(static_cast<uint32_t>(a)) ^ 0x9E3779B97F4A7C15ull);
}
inline uint64_t hash_ng2(int32_t a, int32_t b) noexcept {
    const uint64_t k = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                       static_cast<uint32_t>(b);
    return mix64(k ^ 0xBF58476D1CE4E5B9ull);
}
inline uint64_t hash_ng3(int32_t a, int32_t b, int32_t c) noexcept {
    const uint64_t h1 = hash_ng2(a, b);
    const uint64_t h2 = mix64(static_cast<uint64_t>(static_cast<uint32_t>(c)) ^ 0x94D049BB133111EBull);
    return h1 ^ (h2 + 0x9E3779B97F4A7C15ull + (h1 << 6) + (h1 >> 2));
}

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline double rng_uniform_f64(uint64_t& state) noexcept {
    return static_cast<double>(splitmix64_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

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

    // Lazy compact pow2 open-addressed Jacobi 1/2/3-gram tables
    std::vector<JacobiEntry> jac1;
    std::vector<JacobiEntry> jac2;
    std::vector<JacobiEntry> jac3;
    size_t jac1_used = 0u, jac2_used = 0u, jac3_used = 0u;

    // Lazy compact pow2 open-addressed top-4 ngram2/ngram3 tables (persistent across reset(0))
    std::vector<Top4NgramEntry> ng2;
    std::vector<Top4NgramEntry> ng3;
    size_t ng2_used = 0u, ng3_used = 0u;
    int32_t ng_prev[3]{};
    uint8_t ng_prev_len = 0u;

    void clear_jacobi() {
        if (jac1_used > 0u) { std::fill(jac1.begin(), jac1.end(), JacobiEntry{}); jac1_used = 0u; }
        if (jac2_used > 0u) { std::fill(jac2.begin(), jac2.end(), JacobiEntry{}); jac2_used = 0u; }
        if (jac3_used > 0u) { std::fill(jac3.begin(), jac3.end(), JacobiEntry{}); jac3_used = 0u; }
    }

    void clear_ngrams() {
        if (ng2_used > 0u) { std::fill(ng2.begin(), ng2.end(), Top4NgramEntry{}); ng2_used = 0u; }
        if (ng3_used > 0u) { std::fill(ng3.begin(), ng3.end(), Top4NgramEntry{}); ng3_used = 0u; }
        ng_prev_len = 0u;
    }

    void jac_put(std::vector<JacobiEntry>& tbl, size_t& used, uint8_t order,
                 int32_t k0, int32_t k1, int32_t k2,
                 const int32_t* cont, uint8_t clen) {
        if (clen == 0u) return;
        if (tbl.empty()) tbl.assign(kJacobiCap, JacobiEntry{});
        const uint64_t h = (order == 3u) ? hash_ng3(k0, k1, k2)
                         : (order == 2u) ? hash_ng2(k0, k1)
                                         : hash_ng1(k0);
        const size_t start = static_cast<size_t>(h) & kJacobiMask;
        size_t slot = start;
        for (size_t probe = 0u; probe < kJacobiCap; ++probe) {
            auto& e = tbl[slot];
            if (e.order == 0u) {
                if (used * 10u >= kJacobiCap * 7u) {
                    // Evict current slot when table reaches load limit.
                    slot = start;
                    auto& ev = tbl[slot];
                    ev.k0 = k0; ev.k1 = k1; ev.k2 = k2;
                    ev.order = order; ev.len = clen;
                    std::memcpy(ev.cont, cont, clen * sizeof(int32_t));
                    return;
                }
                e.k0 = k0; e.k1 = k1; e.k2 = k2;
                e.order = order; e.len = clen;
                std::memcpy(e.cont, cont, clen * sizeof(int32_t));
                ++used;
                return;
            }
            if (e.order == order && e.k0 == k0 && e.k1 == k1 && e.k2 == k2) {
                if (clen >= 4u || clen >= e.len) {
                    e.len = clen;
                    std::memcpy(e.cont, cont, clen * sizeof(int32_t));
                }
                return;
            }
            slot = (slot + 1u) & kJacobiMask;
        }
        auto& ev = tbl[start];
        ev.k0 = k0; ev.k1 = k1; ev.k2 = k2;
        ev.order = order; ev.len = clen;
        std::memcpy(ev.cont, cont, clen * sizeof(int32_t));
    }

    const JacobiEntry* jac_find(uint8_t order, int32_t k0, int32_t k1, int32_t k2) const noexcept {
        const auto& tbl = (order == 3u) ? jac3 : (order == 2u) ? jac2 : jac1;
        if (tbl.empty()) return nullptr;
        const uint64_t h = (order == 3u) ? hash_ng3(k0, k1, k2)
                         : (order == 2u) ? hash_ng2(k0, k1)
                                         : hash_ng1(k0);
        size_t slot = static_cast<size_t>(h) & kJacobiMask;
        for (size_t probe = 0u; probe < kJacobiCap; ++probe) {
            const auto& e = tbl[slot];
            if (e.order == 0u) return nullptr;
            if (e.order == order && e.k0 == k0 && e.k1 == k1 && e.k2 == k2) return &e;
            slot = (slot + 1u) & kJacobiMask;
        }
        return nullptr;
    }

    void ng_rehash_if_needed(std::vector<Top4NgramEntry>& tbl, size_t used) {
        if (tbl.empty()) {
            tbl.assign(kNgInitCap, Top4NgramEntry{});
            return;
        }
        if ((used + 1u) * 10u < tbl.size() * 65u / 10u || tbl.size() >= kNgMaxCap) return;
        const size_t new_cap = tbl.size() << 1;
        const size_t new_mask = new_cap - 1u;
        std::vector<Top4NgramEntry> nt(new_cap, Top4NgramEntry{});
        for (const auto& e : tbl) {
            if (e.order == 0u || e.total == 0u) continue;
            const uint64_t h = (e.order == 3u) ? hash_ng3(e.k0, e.k1, e.k2) : hash_ng2(e.k0, e.k1);
            size_t slot = static_cast<size_t>(h) & new_mask;
            while (nt[slot].order != 0u) slot = (slot + 1u) & new_mask;
            nt[slot] = e;
        }
        tbl.swap(nt);
    }

    void ng_bump(std::vector<Top4NgramEntry>& tbl, size_t& used, uint8_t order,
                 int32_t k0, int32_t k1, int32_t k2, int32_t nxt) {
        ng_rehash_if_needed(tbl, used);
        const size_t mask = tbl.size() - 1u;
        const uint64_t h = (order == 3u) ? hash_ng3(k0, k1, k2) : hash_ng2(k0, k1);
        const size_t start = static_cast<size_t>(h) & mask;
        size_t slot = start;
        Top4NgramEntry* target = nullptr;
        for (size_t probe = 0u; probe < tbl.size(); ++probe) {
            auto& e = tbl[slot];
            if (e.order == 0u) {
                if (used * 10u >= tbl.size() * 8u) return;
                e.k0 = k0; e.k1 = k1; e.k2 = k2;
                e.order = order; e.total = 0u; e.used = 0u;
                ++used;
                target = &e;
                break;
            }
            if (e.order == order && e.k0 == k0 && e.k1 == k1 && e.k2 == k2) {
                target = &e;
                break;
            }
            slot = (slot + 1u) & mask;
        }
        if (!target) return;
        ++target->total;
        int found = -1;
        for (int j = 0; j < static_cast<int>(target->used); ++j) {
            if (target->tok[j] == nxt) { found = j; break; }
        }
        if (found >= 0) {
            ++target->cnt[found];
            while (found > 0 &&
                   (target->cnt[found] > target->cnt[found - 1] ||
                    (target->cnt[found] == target->cnt[found - 1] && target->tok[found] < target->tok[found - 1]))) {
                std::swap(target->cnt[found], target->cnt[found - 1]);
                std::swap(target->tok[found], target->tok[found - 1]);
                --found;
            }
        } else if (target->used < 4u) {
            int j = static_cast<int>(target->used++);
            target->tok[j] = nxt;
            target->cnt[j] = 1u;
            while (j > 0 && target->cnt[j] == target->cnt[j - 1] && target->tok[j] < target->tok[j - 1]) {
                std::swap(target->cnt[j], target->cnt[j - 1]);
                std::swap(target->tok[j], target->tok[j - 1]);
                --j;
            }
        } else {
            // Exact-safe Misra-Gries replacement: counts never exceed true occurrences.
            if (target->cnt[3] > 1u) {
                --target->cnt[3];
            } else {
                target->tok[3] = nxt;
                target->cnt[3] = 1u;
            }
        }
    }

    const Top4NgramEntry* ng_find(uint8_t order, int32_t k0, int32_t k1, int32_t k2) const noexcept {
        const auto& tbl = (order == 3u) ? ng3 : ng2;
        if (tbl.empty()) return nullptr;
        const size_t mask = tbl.size() - 1u;
        const uint64_t h = (order == 3u) ? hash_ng3(k0, k1, k2) : hash_ng2(k0, k1);
        size_t slot = static_cast<size_t>(h) & mask;
        for (size_t probe = 0u; probe < tbl.size(); ++probe) {
            const auto& e = tbl[slot];
            if (e.order == 0u) return nullptr;
            if (e.order == order && e.k0 == k0 && e.k1 == k1 && e.k2 == k2) return &e;
            slot = (slot + 1u) & mask;
        }
        return nullptr;
    }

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

    int32_t ht_find_slot(uint32_t state, int32_t tok, size_t& slot_out) const noexcept {
        const uint64_t k = pack_key(state, tok);
        size_t slot = static_cast<size_t>(mix64(k)) & ht_mask;
        while (true) {
            const uint64_t cur = ht_keys[slot];
            if (cur == k) {
                slot_out = slot;
                return ht_vals[slot];
            }
            if (cur == kEmptyKey) {
                slot_out = slot;
                return -1;
            }
            slot = (slot + 1u) & ht_mask;
        }
    }

    void ht_put_hint(uint32_t state, int32_t tok, int32_t to, size_t hint_slot) {
        if (!ht_keys.empty() && ((ht_size + 2u) * 10u < ht_keys.size() * 7u)) {
            const uint64_t k = pack_key(state, tok);
            const uint64_t cur = ht_keys[hint_slot];
            if (cur == kEmptyKey) {
                ht_keys[hint_slot] = k;
                ht_vals[hint_slot] = to;
                ++ht_size;
                return;
            }
            if (cur == k) {
                ht_vals[hint_slot] = to;
                return;
            }
        }
        ht_put(state, tok, to);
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

    void add_new_edge32_hint(int32_t state, int32_t tok, int32_t to, size_t hint_slot) {
        const int32_t e_idx = static_cast<int32_t>(edges.size());
        edges.push_back(EdgeNode{tok, to, edge_head[state]});
        edge_head[state] = e_idx;
        ht_put_hint(static_cast<uint32_t>(state), tok, to, hint_slot);
    }

    void update_edge32_hint(int32_t state, int32_t tok, int32_t to, size_t hint_slot) {
        ht_put_hint(static_cast<uint32_t>(state), tok, to, hint_slot);
        for (int32_t e = edge_head[state]; e != -1; e = edges[e].next) {
            if (edges[e].tok == tok) {
                edges[e].to = to;
                return;
            }
        }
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
        ensure_ht_cap(ht_size + 1u);
        const int32_t cur = new_state(length[last] + 1, 0, pos, -1);
        int32_t p = last;
        size_t slot = 0u;
        int32_t q = -1;
        while (p != -1) {
            q = ht_find_slot(static_cast<uint32_t>(p), tok_i, slot);
            if (q >= 0) break;
            add_new_edge32_hint(p, tok_i, cur, slot);
            p = link[p];
        }
        if (p == -1) {
            link[cur] = 0;
        } else {
            if (length[p] + 1 == length[q]) {
                link[cur] = q;
            } else {
                const int32_t clone = new_state(length[p] + 1, link[q], endpos[q], prev_endpos[q]);
                for (int32_t e = edge_head[q]; e != -1; e = edges[e].next) {
                    add_new_edge32(clone, edges[e].tok, edges[e].to);
                }
                while (p != -1) {
                    size_t uslot = 0u;
                    if (ht_find_slot(static_cast<uint32_t>(p), tok_i, uslot) != q) break;
                    update_edge32_hint(p, tok_i, clone, uslot);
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
        h->clear_jacobi();
        h->ng_prev_len = 0u;
        if (reset_rollovers != 0) {
            h->clear_ngrams();
        }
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
        if (!h->wide_mode) {
            const size_t cur_t = h->tokens32.size();
            const size_t cap_add = (h->max_tokens > 0u && cur_t < h->max_tokens)
                ? std::min<size_t>(count, static_cast<size_t>(h->max_tokens) - cur_t)
                : static_cast<size_t>(count);
            const size_t target_t = cur_t + cap_add;
            const size_t target_s = h->length.size() + 2u * cap_add;
            const size_t target_e = h->edges.size() + 3u * cap_add;
            if (h->tokens32.capacity() < target_t) h->tokens32.reserve(target_t);
            if (h->length.capacity() < target_s) h->length.reserve(target_s);
            if (h->link.capacity() < target_s) h->link.reserve(target_s);
            if (h->endpos.capacity() < target_s) h->endpos.reserve(target_s);
            if (h->prev_endpos.capacity() < target_s) h->prev_endpos.reserve(target_s);
            if (h->edge_head.capacity() < target_s) h->edge_head.reserve(target_s);
            if (h->edges.capacity() < target_e) h->edges.reserve(target_e);
            h->ensure_ht_cap(h->ht_size + 3u * cap_add);
        }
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

    const bool wide = h->wide_mode;
    const uint32_t n = wide ? static_cast<uint32_t>(h->tokens64.size())
                            : static_cast<uint32_t>(h->tokens32.size());
    const int32_t* t32 = wide ? nullptr : h->tokens32.data();
    const int64_t* t64 = wide ? h->tokens64.data() : nullptr;
    const uint32_t mm = std::max<uint32_t>(1u, min_match);
    const uint32_t ml = max_len;
    const bool live_flag = (is_live_tail != 0);

    uint32_t eff_suf_len = suffix_len;
    bool use_live_buf = false;
    if (!suffix_or_null || suffix_len == 0u) {
        if (!live_flag) return 0;
        eff_suf_len = std::min<uint32_t>(n, 32u);
        use_live_buf = true;
    }
    if (ml == 0u || n < mm + 1u || eff_suf_len == 0u) return 0;

    auto tok_at = [&](uint32_t idx) noexcept -> int64_t {
        return wide ? t64[idx] : static_cast<int64_t>(t32[idx]);
    };
    auto suf_at = [&](uint32_t idx) noexcept -> int64_t {
        if (use_live_buf) return tok_at((n - eff_suf_len) + idx);
        return suffix_or_null[idx];
    };

    const uint32_t tail_start = (eff_suf_len > 32u) ? (eff_suf_len - 32u) : 0u;
    const uint32_t tail_len = eff_suf_len - tail_start;

    uint32_t best_match_len = 0u;
    int32_t best_endpos = -1;
    int32_t best_prev_ep = -1;

    bool tail_matches_live = live_flag;
    if (!tail_matches_live && n >= tail_len) {
        const uint32_t base = n - tail_len;
        tail_matches_live = true;
        if (!wide) {
            for (uint32_t i = 0u; i < tail_len; ++i) {
                if (static_cast<int64_t>(t32[base + i]) != suffix_or_null[tail_start + i]) {
                    tail_matches_live = false;
                    break;
                }
            }
        } else {
            for (uint32_t i = 0u; i < tail_len; ++i) {
                if (t64[base + i] != suf_at(tail_start + i)) {
                    tail_matches_live = false;
                    break;
                }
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
    if (!wide) {
        for (uint32_t i = 0u; i < cont_len; ++i) {
            cont[i] = static_cast<int64_t>(t32[cont_start + i]);
        }
    } else {
        for (uint32_t i = 0u; i < cont_len; ++i) {
            cont[i] = t64[cont_start + i];
        }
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
        if (!tail_matches_live) {
            if (!wide) {
                for (uint32_t i = 0u; i < best_match_len; ++i) {
                    if (static_cast<int64_t>(t32[n_base + i]) != suffix_or_null[sf_base + i]) {
                        overlap_ok = false;
                        break;
                    }
                }
            } else {
                for (uint32_t i = 0u; i < best_match_len; ++i) {
                    if (t64[n_base + i] != suf_at(sf_base + i)) {
                        overlap_ok = false;
                        break;
                    }
                }
            }
        }
        if (overlap_ok) {
            if (!wide) {
                for (uint32_t i = 0u; i < best_match_len; ++i) {
                    if (t32[ep_base + i] != t32[n_base + i]) {
                        overlap_ok = false;
                        break;
                    }
                }
            } else {
                for (uint32_t i = 0u; i < best_match_len; ++i) {
                    if (t64[ep_base + i] != t64[n_base + i]) {
                        overlap_ok = false;
                        break;
                    }
                }
            }
        }
    }

    const uint32_t min_per_match = std::max<uint32_t>(4u, period);
    uint32_t period_out = (overlap_ok && best_match_len >= min_per_match) ? period : 0u;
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
            if (!wide) {
                for (uint32_t i = 0u; i < alt_len; ++i) {
                    cont[i] = static_cast<int64_t>(t32[alt_start + i]);
                }
            } else {
                for (uint32_t i = 0u; i < alt_len; ++i) {
                    cont[i] = t64[alt_start + i];
                }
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

static inline int32_t argmax_f32_exact(const float* row, uint32_t vocab) noexcept {
    uint32_t i = 0u;
    float best_v = row[0];
    int32_t best_i = 0;
    if (std::isnan(best_v)) return 0;

#if NEXUS_SAM_HAS_AVX2
    if (vocab >= 16u) {
        __m256 vbest = _mm256_set1_ps(best_v);
        uint32_t vec_end = vocab & ~7u;
        for (i = 0u; i < vec_end; i += 8u) {
            const __m256 v = _mm256_loadu_ps(row + i);
            const __m256 nan_m = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
            if (_mm256_movemask_ps(nan_m) != 0) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    if (std::isnan(row[i + j])) return static_cast<int32_t>(i + j);
                }
            }
            const __m256 gt_m = _mm256_cmp_ps(v, vbest, _CMP_GT_OQ);
            if (_mm256_movemask_ps(gt_m) != 0) {
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float val = row[i + j];
                    if (val > best_v) {
                        best_v = val;
                        best_i = static_cast<int32_t>(i + j);
                    }
                }
                vbest = _mm256_set1_ps(best_v);
            }
        }
    }
#endif
    for (; i < vocab; ++i) {
        const float val = row[i];
        if (std::isnan(val)) return static_cast<int32_t>(i);
        if (val > best_v) {
            best_v = val;
            best_i = static_cast<int32_t>(i);
        }
    }
    return best_i;
}

NEXUS_API int32_t nexus_spec_verify_tree_greedy_f32(
    const int32_t* parents,
    const int32_t* token_ids,
    uint32_t num_nodes,
    const float* logits_f32,
    uint32_t vocab,
    int32_t* out_emitted,
    uint32_t* out_emitted_len,
    int32_t* out_accepted_nodes,
    uint32_t* out_accepted_len
) {
    if (!parents || !token_ids || !logits_f32 || !out_emitted || !out_emitted_len ||
        !out_accepted_nodes || !out_accepted_len || num_nodes == 0u || vocab == 0u) {
        return -1;
    }

    int32_t s_head[64];
    int32_t s_tail[64];
    int32_t s_next[64];
    std::vector<int32_t> h_head, h_tail, h_next;
    int32_t* head = s_head;
    int32_t* tail = s_tail;
    int32_t* next_sib = s_next;
    if (num_nodes > 64u) {
        try {
            h_head.assign(num_nodes, -1);
            h_tail.assign(num_nodes, -1);
            h_next.assign(num_nodes, -1);
            head = h_head.data();
            tail = h_tail.data();
            next_sib = h_next.data();
        } catch (...) {
            return -2;
        }
    } else {
        for (uint32_t i = 0u; i < num_nodes; ++i) {
            head[i] = -1;
            tail[i] = -1;
            next_sib[i] = -1;
        }
    }

    // Build children adjacency preserving exact insertion order
    for (uint32_t i = 1u; i < num_nodes; ++i) {
        const int32_t p = parents[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) continue;
        if (head[p] < 0) {
            head[p] = static_cast<int32_t>(i);
            tail[p] = static_cast<int32_t>(i);
        } else {
            next_sib[tail[p]] = static_cast<int32_t>(i);
            tail[p] = static_cast<int32_t>(i);
        }
    }

    uint32_t acc_len = 0u;
    uint32_t em_len = 0u;
    int32_t cur = 0;
    out_accepted_nodes[acc_len++] = 0;

    while (em_len < num_nodes + 1u) {
        const float* row = logits_f32 + static_cast<size_t>(cur) * static_cast<size_t>(vocab);
        const int32_t t_star = argmax_f32_exact(row, vocab);
        out_emitted[em_len++] = t_star;
        int32_t matched = -1;
        for (int32_t ch = head[cur]; ch >= 0; ch = next_sib[ch]) {
            if (token_ids[ch] == t_star) {
                matched = ch;
                break;
            }
        }
        if (matched >= 0 && acc_len < num_nodes) {
            out_accepted_nodes[acc_len++] = matched;
            cur = matched;
            continue;
        }
        break;
    }

    *out_emitted_len = em_len;
    *out_accepted_len = acc_len;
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

NEXUS_API int32_t nexus_spec_jacobi_record(
    NexusSamHandle* h,
    const int64_t* toks,
    uint32_t count,
    uint32_t max_win
) {
    if (!h || (count > 0u && !toks)) return -1;
    if (count < 2u) return 0;
    try {
        const uint32_t win = std::max<uint32_t>(2u, std::min<uint32_t>(max_win == 0u ? 16u : max_win, 16u));
        const uint32_t max_seq = 4096u;
        const uint32_t start = (count > max_seq) ? (count - max_seq) : 0u;
        const uint32_t n = count - start;
        const int64_t* seq = toks + start;
        int32_t cont[kJacobiContMax];
        for (uint32_t i = 0u; i + 1u < n; ++i) {
            if (!fits_i32(seq[i])) continue;
            const uint32_t end = std::min<uint32_t>(n, i + win);
            const uint32_t span = end - i;
            if (span < 2u) continue;
            bool ok = true;
            for (uint32_t k = 1u; k < span; ++k) {
                if (!fits_i32(seq[i + k])) { ok = false; break; }
            }
            if (!ok) continue;
            const int32_t s0 = static_cast<int32_t>(seq[i]);
            const uint8_t c1_len = static_cast<uint8_t>(std::min<uint32_t>(span - 1u, static_cast<uint32_t>(kJacobiContMax)));
            for (uint8_t k = 0u; k < c1_len; ++k) cont[k] = static_cast<int32_t>(seq[i + 1u + k]);
            h->jac_put(h->jac1, h->jac1_used, 1u, s0, 0, 0, cont, c1_len);
            if (span >= 3u) {
                const int32_t s1 = static_cast<int32_t>(seq[i + 1u]);
                const uint8_t c2_len = static_cast<uint8_t>(std::min<uint32_t>(span - 2u, static_cast<uint32_t>(kJacobiContMax)));
                h->jac_put(h->jac2, h->jac2_used, 2u, s0, s1, 0, cont + 1u, c2_len);
                if (span >= 4u) {
                    const int32_t s2 = static_cast<int32_t>(seq[i + 2u]);
                    const uint8_t c3_len = static_cast<uint8_t>(std::min<uint32_t>(span - 3u, static_cast<uint32_t>(kJacobiContMax)));
                    h->jac_put(h->jac3, h->jac3_used, 3u, s0, s1, s2, cont + 2u, c3_len);
                }
            }
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

NEXUS_API int32_t nexus_spec_ngram_record(
    NexusSamHandle* h,
    const int64_t* toks,
    uint32_t count
) {
    if (!h || (count > 0u && !toks)) return -1;
    if (count == 0u) return 0;
    try {
        int32_t prev[3] = {h->ng_prev[0], h->ng_prev[1], h->ng_prev[2]};
        uint8_t plen = h->ng_prev_len;
        for (uint32_t i = 0u; i < count; ++i) {
            if (!fits_i32(toks[i])) {
                plen = 0u;
                continue;
            }
            const int32_t ti = static_cast<int32_t>(toks[i]);
            if (plen >= 2u) {
                h->ng_bump(h->ng2, h->ng2_used, 2u, prev[plen - 2u], prev[plen - 1u], 0, ti);
                if (plen >= 3u) {
                    h->ng_bump(h->ng3, h->ng3_used, 3u, prev[0], prev[1], prev[2], ti);
                }
            }
            if (plen < 3u) {
                prev[plen++] = ti;
            } else {
                prev[0] = prev[1];
                prev[1] = prev[2];
                prev[2] = ti;
            }
        }
        h->ng_prev[0] = prev[0];
        h->ng_prev[1] = prev[1];
        h->ng_prev[2] = prev[2];
        h->ng_prev_len = plen;
        return 0;
    } catch (...) {
        return -2;
    }
}

static bool has_sam_cycle_conflict_native(const NexusSamHandle* h,
                                          const int32_t* tail3,
                                          uint32_t tail3_len,
                                          const int64_t* cand,
                                          uint32_t cand_len,
                                          uint32_t period) noexcept {
    if (!cand || cand_len == 0u || period == 0u || h->ng3.empty()) return false;
    const uint32_t check_len = std::min<uint32_t>(std::max<uint32_t>(period, 3u), cand_len);
    int32_t ctx[3]{};
    uint32_t clen = 0u;
    for (uint32_t i = 0u; i < tail3_len && i < 3u; ++i) ctx[clen++] = tail3[i];
    for (uint32_t i = 0u; i < check_len; ++i) {
        if (!fits_i32(cand[i])) return false;
        const int32_t tok = static_cast<int32_t>(cand[i]);
        if (clen >= 3u) {
            const auto* e = h->ng_find(3u, ctx[0], ctx[1], ctx[2]);
            if (e && e->used > 0u && e->cnt[0] >= 2u &&
                static_cast<uint64_t>(e->cnt[0]) * 100ull >= static_cast<uint64_t>(e->total) * 65ull &&
                e->tok[0] != tok) {
                return true;
            }
        }
        if (clen < 3u) ctx[clen++] = tok;
        else { ctx[0] = ctx[1]; ctx[1] = ctx[2]; ctx[2] = tok; }
    }
    return false;
}

static uint32_t propose_ngram_chain_native(const NexusSamHandle* h,
                                           const int32_t* seq_tail,
                                           uint32_t tail_len,
                                           uint32_t max_len,
                                           int32_t* out_chain) noexcept {
    if (tail_len < 2u || max_len == 0u || (h->ng3.empty() && h->ng2.empty())) return 0u;
    int32_t ctx[3]{};
    uint32_t clen = std::min<uint32_t>(tail_len, 3u);
    for (uint32_t i = 0u; i < clen; ++i) ctx[i] = seq_tail[tail_len - clen + i];
    uint32_t out_len = 0u;
    for (uint32_t step = 0u; step < max_len; ++step) {
        bool found = false;
        int32_t nxt = 0;
        if (clen >= 3u) {
            const auto* e3 = h->ng_find(3u, ctx[0], ctx[1], ctx[2]);
            if (e3 && e3->used > 0u && e3->cnt[0] >= 2u &&
                static_cast<uint64_t>(e3->cnt[0]) * 100ull >= static_cast<uint64_t>(e3->total) * 55ull) {
                nxt = e3->tok[0];
                found = true;
            }
        }
        if (!found && clen >= 2u) {
            const auto* e2 = h->ng_find(2u, ctx[clen - 2u], ctx[clen - 1u], 0);
            if (e2 && e2->used > 0u && e2->cnt[0] >= 3u &&
                static_cast<uint64_t>(e2->cnt[0]) * 100ull >= static_cast<uint64_t>(e2->total) * 65ull) {
                nxt = e2->tok[0];
                found = true;
            }
        }
        if (!found) break;
        out_chain[out_len++] = nxt;
        if (clen < 3u) ctx[clen++] = nxt;
        else { ctx[0] = ctx[1]; ctx[1] = ctx[2]; ctx[2] = nxt; }
    }
    return out_len;
}

NEXUS_API int32_t nexus_spec_build_tree(
    const NexusSamHandle* h,
    int64_t root_tok,
    const int64_t* suffix_or_null,
    uint32_t suffix_len,
    int32_t is_live_tail,
    uint32_t max_nodes,
    uint32_t max_depth,
    uint32_t cyclic_jump_nodes,
    uint32_t cyclic_jump_depth,
    const int32_t* head_topk_ids_or_null,
    const float* head_topk_probs_or_null,
    uint32_t head_topk_len,
    NexusSpecTreeBuf* out_tree
) {
    if (!h || !out_tree || !fits_i32(root_tok)) return -1;
    std::memset(out_tree, 0, sizeof(NexusSpecTreeBuf));

    uint32_t budget = std::min<uint32_t>(std::max<uint32_t>(2u, max_nodes), 63u);
    uint32_t depth_lim = std::max<uint32_t>(1u, std::min<uint32_t>(max_depth, 62u));

    int32_t child_head[64];
    int32_t child_tail[64];
    int32_t next_sib[64];
    uint8_t child_cnt[64];
    for (int i = 0; i < 64; ++i) {
        child_head[i] = -1;
        child_tail[i] = -1;
        next_sib[i] = -1;
        child_cnt[i] = 0u;
    }

    out_tree->token_ids[0] = static_cast<int32_t>(root_tok);
    out_tree->parents[0] = -1;
    out_tree->depths[0] = 0u;
    out_tree->is_sam[0] = 0u;
    out_tree->src_mask[0] = 0u;
    out_tree->anc_masks[0] = 1ull;
    out_tree->node_probs[0] = 1.0f;
    out_tree->num_nodes = 1u;

    auto add_node = [&](int32_t parent, int32_t tok, uint8_t is_sam_flag,
                        uint8_t src_bit, float prob, uint32_t d_limit) noexcept -> int32_t {
        if (parent < 0 || static_cast<uint32_t>(parent) >= out_tree->num_nodes) return -1;
        for (int32_t ch = child_head[parent]; ch >= 0; ch = next_sib[ch]) {
            if (out_tree->token_ids[ch] == tok) {
                out_tree->src_mask[ch] |= src_bit;
                if (is_sam_flag) out_tree->is_sam[ch] = 1u;
                if (prob > out_tree->node_probs[ch]) out_tree->node_probs[ch] = prob;
                return ch;
            }
        }
        if (out_tree->num_nodes >= budget) return -1;
        if (static_cast<uint32_t>(out_tree->depths[parent]) + 1u > d_limit) return -1;
        const int32_t idx = static_cast<int32_t>(out_tree->num_nodes++);
        out_tree->token_ids[idx] = tok;
        out_tree->parents[idx] = parent;
        out_tree->depths[idx] = static_cast<uint8_t>(out_tree->depths[parent] + 1u);
        out_tree->is_sam[idx] = is_sam_flag;
        out_tree->src_mask[idx] = src_bit;
        out_tree->anc_masks[idx] = out_tree->anc_masks[parent] | (1ull << static_cast<unsigned>(idx));
        out_tree->node_probs[idx] = prob;
        if (child_head[parent] < 0) {
            child_head[parent] = idx;
            child_tail[parent] = idx;
        } else {
            next_sib[child_tail[parent]] = idx;
            child_tail[parent] = idx;
        }
        ++child_cnt[parent];
        return idx;
    };

    // Extract up to 16 tail tokens without heap allocation
    int32_t seq_tail[16]{};
    uint32_t tail_len = 0u;
    if (is_live_tail != 0 || !suffix_or_null || suffix_len == 0u) {
        const uint32_t n = h->tok_len();
        const uint32_t take = std::min<uint32_t>(n, 16u);
        const uint32_t st = n - take;
        for (uint32_t i = 0u; i < take; ++i) {
            const int64_t t = h->token_at(st + i);
            if (!fits_i32(t)) { tail_len = 0u; break; }
            seq_tail[tail_len++] = static_cast<int32_t>(t);
        }
    } else {
        const uint32_t take = std::min<uint32_t>(suffix_len, 16u);
        const uint32_t st = suffix_len - take;
        for (uint32_t i = 0u; i < take; ++i) {
            const int64_t t = suffix_or_null[st + i];
            if (!fits_i32(t)) { tail_len = 0u; break; }
            seq_tail[tail_len++] = static_cast<int32_t>(t);
        }
    }

    // 1. SAM proposal (zero-copy live tail fast path when is_live_tail != 0)
    const uint32_t probe_len = (cyclic_jump_depth > depth_lim)
        ? std::min<uint32_t>(62u, cyclic_jump_depth)
        : depth_lim;
    int64_t sam_raw[64]{};
    NexusSamProposal meta{};
    (void)nexus_sam_propose_with_period(
        h,
        (is_live_tail != 0) ? nullptr : suffix_or_null,
        (is_live_tail != 0) ? 0u : suffix_len,
        probe_len,
        2u,
        is_live_tail,
        sam_raw,
        &meta);

    const uint32_t t3_take = std::min<uint32_t>(tail_len, 3u);
    const int32_t* t3_ptr = (t3_take > 0u) ? (seq_tail + (tail_len - t3_take)) : seq_tail;
    bool sam_cycle_clean = (meta.period > 0u &&
                            meta.matched_len >= 2u * meta.period &&
                            meta.out_len > 0u &&
                            !has_sam_cycle_conflict_native(h, t3_ptr, t3_take, sam_raw, meta.out_len, meta.period));
    if (sam_cycle_clean && cyclic_jump_depth > depth_lim) {
        depth_lim = std::min<uint32_t>(62u, cyclic_jump_depth);
        const uint32_t jump_b = (cyclic_jump_nodes > 0u) ? cyclic_jump_nodes : (depth_lim + 1u);
        budget = std::min<uint32_t>(63u, std::max<uint32_t>(budget, jump_b));
    }
    uint32_t sam_raw_len = std::min<uint32_t>(meta.out_len, depth_lim);
    if (sam_raw_len == 0u) {
        (void)nexus_sam_propose_with_period(
            h,
            (is_live_tail != 0) ? nullptr : suffix_or_null,
            (is_live_tail != 0) ? 0u : suffix_len,
            depth_lim,
            1u,
            is_live_tail,
            sam_raw,
            &meta);
        sam_raw_len = std::min<uint32_t>(meta.out_len, depth_lim);
        sam_cycle_clean = false;
    }
    out_tree->sam_period = meta.period;
    out_tree->sam_match_len = meta.matched_len;

    int32_t sam_cand[64]{};
    uint32_t sam_len = 0u;
    bool sam_modified = false;
    if (sam_cycle_clean || h->ng3.empty()) {
        for (uint32_t i = 0u; i < sam_raw_len; ++i) {
            if (!fits_i32(sam_raw[i])) break;
            sam_cand[sam_len++] = static_cast<int32_t>(sam_raw[i]);
        }
    } else {
        int32_t ctx[3]{};
        uint32_t clen = std::min<uint32_t>(tail_len, 3u);
        for (uint32_t i = 0u; i < clen; ++i) ctx[i] = seq_tail[tail_len - clen + i];
        for (uint32_t i = 0u; i < sam_raw_len && sam_len < depth_lim; ++i) {
            if (!fits_i32(sam_raw[i])) break;
            int32_t tok = static_cast<int32_t>(sam_raw[i]);
            if (clen >= 3u) {
                const auto* e3 = h->ng_find(3u, ctx[0], ctx[1], ctx[2]);
                if (e3 && e3->used > 0u && e3->cnt[0] >= 2u &&
                    static_cast<uint64_t>(e3->cnt[0]) * 100ull >= static_cast<uint64_t>(e3->total) * 65ull &&
                    e3->tok[0] != tok) {
                    tok = e3->tok[0];
                    sam_modified = true;
                }
            }
            sam_cand[sam_len++] = tok;
            if (clen < 3u) ctx[clen++] = tok;
            else { ctx[0] = ctx[1]; ctx[1] = ctx[2]; ctx[2] = tok; }
        }
    }

    // Fast linear short-circuit when SAM fills budget or proves a conflict-free cycle (and no head_topk).
    const uint32_t chain_cap = std::min<uint32_t>(depth_lim, budget - 1u);
    if (!sam_modified && meta.matched_len >= 3u && sam_len >= chain_cap &&
        head_topk_len == 0u && ((1u + chain_cap) >= budget || sam_cycle_clean)) {
        int32_t parent = 0;
        float p_acc = 1.0f;
        for (uint32_t i = 0u; i < chain_cap; ++i) {
            p_acc *= 0.88f;
            parent = add_node(parent, sam_cand[i], 1u, NEXUS_TREE_SRC_SAM, p_acc, depth_lim);
            if (parent < 0) break;
        }
        return 0;
    }

    auto insert_chain = [&](const int32_t* chain, uint32_t len, uint8_t src_bit, float base_p) noexcept {
        int32_t parent = 0;
        float p_acc = 1.0f;
        for (uint32_t i = 0u; i < len && i < depth_lim && out_tree->num_nodes < budget; ++i) {
            p_acc *= base_p;
            const int32_t nxt = add_node(parent, chain[i], 1u, src_bit, p_acc, depth_lim);
            if (nxt < 0) break;
            parent = nxt;
            p_acc = out_tree->node_probs[parent];
        }
    };

    // Insert SAM (and raw SAM if modified)
    insert_chain(sam_cand, sam_len, NEXUS_TREE_SRC_SAM, 0.88f);
    if (sam_modified && sam_raw_len > 0u) {
        int32_t raw_i32[64]{};
        uint32_t rl = 0u;
        for (uint32_t i = 0u; i < sam_raw_len; ++i) {
            if (!fits_i32(sam_raw[i])) break;
            raw_i32[rl++] = static_cast<int32_t>(sam_raw[i]);
        }
        insert_chain(raw_i32, rl, NEXUS_TREE_SRC_SAM, 0.68f);
    }

    // 2. Hyper-NGram chain (deterministic, is_sam=1)
    int32_t hng_cand[64]{};
    const uint32_t hng_len = propose_ngram_chain_native(h, seq_tail, tail_len, depth_lim, hng_cand);
    insert_chain(hng_cand, hng_len, NEXUS_TREE_SRC_HYPER_NG, 0.65f);

    // 3. Jacobi 3/2/1-gram chain (deterministic, is_sam=1)
    if (tail_len > 0u) {
        const JacobiEntry* je = nullptr;
        if (tail_len >= 3u) je = h->jac_find(3u, seq_tail[tail_len - 3u], seq_tail[tail_len - 2u], seq_tail[tail_len - 1u]);
        if (!je && tail_len >= 2u) je = h->jac_find(2u, seq_tail[tail_len - 2u], seq_tail[tail_len - 1u], 0);
        if (!je) je = h->jac_find(1u, seq_tail[tail_len - 1u], 0, 0);
        if (je && je->len > 0u) {
            insert_chain(je->cont, std::min<uint32_t>(je->len, depth_lim), NEXUS_TREE_SRC_JACOBI, 0.55f);
        }
    }

    // 4. Optional head_topk candidates (no full draft prob vector -> is_sam=1 for strict KL == 0!)
    if (head_topk_ids_or_null && head_topk_len > 0u) {
        for (uint32_t i = 0u; i < head_topk_len && out_tree->num_nodes < budget; ++i) {
            const float p_v = (head_topk_probs_or_null && std::isfinite(head_topk_probs_or_null[i]))
                ? std::max(0.0f, std::min(1.0f, head_topk_probs_or_null[i]))
                : 0.25f;
            (void)add_node(0, head_topk_ids_or_null[i], 1u, NEXUS_TREE_SRC_HEAD_TOPK, p_v, depth_lim);
        }
    }

    // 5. Spare-budget top-4 ngram fork expansion along primary chain
    if (out_tree->num_nodes < budget && (!h->ng3.empty() || !h->ng2.empty())) {
        const int32_t* prim = (sam_len > 0u) ? sam_cand : hng_cand;
        const uint32_t prim_len = (sam_len > 0u) ? sam_len : hng_len;
        struct RunnerUp {
            float conf;
            int32_t parent;
            uint32_t depth;
            int32_t tok;
        };
        RunnerUp ups[256]{};
        uint32_t n_ups = 0u;
        int32_t wctx[16]{};
        uint32_t wlen = std::min<uint32_t>(tail_len, 16u);
        for (uint32_t i = 0u; i < wlen; ++i) wctx[i] = seq_tail[tail_len - wlen + i];
        int32_t parent = 0;
        for (uint32_t d = 0u; d < std::min<uint32_t>(depth_lim, prim_len + 1u); ++d) {
            if (out_tree->num_nodes >= budget) break;
            const Top4NgramEntry* e = nullptr;
            if (wlen >= 3u) e = h->ng_find(3u, wctx[wlen - 3u], wctx[wlen - 2u], wctx[wlen - 1u]);
            if (!e && wlen >= 2u) e = h->ng_find(2u, wctx[wlen - 2u], wctx[wlen - 1u], 0);
            if (e && e->total > 0u && child_cnt[parent] < 4u) {
                uint8_t added = 0u;
                const uint8_t room = static_cast<uint8_t>(4u - child_cnt[parent]);
                for (uint8_t j = 0u; j < e->used && added < room && n_ups < 256u; ++j) {
                    const int32_t ati = e->tok[j];
                    bool seen = false;
                    for (int32_t ch = child_head[parent]; ch >= 0; ch = next_sib[ch]) {
                        if (out_tree->token_ids[ch] == ati) { seen = true; break; }
                    }
                    if (seen) continue;
                    const float share = static_cast<float>(e->cnt[j]) / static_cast<float>(e->total);
                    ups[n_ups++] = RunnerUp{out_tree->node_probs[parent] * share, parent, d, ati};
                    ++added;
                }
            }
            if (d >= prim_len) break;
            int32_t nxt_nid = -1;
            for (int32_t ch = child_head[parent]; ch >= 0; ch = next_sib[ch]) {
                if (out_tree->token_ids[ch] == prim[d]) { nxt_nid = ch; break; }
            }
            if (nxt_nid < 0) break;
            if (wlen < 16u) wctx[wlen++] = prim[d];
            else { std::memmove(wctx, wctx + 1, 15u * sizeof(int32_t)); wctx[15] = prim[d]; }
            parent = nxt_nid;
        }
        std::sort(ups, ups + n_ups, [](const RunnerUp& a, const RunnerUp& b) noexcept {
            return a.conf > b.conf;
        });
        for (uint32_t i = 0u; i < n_ups && out_tree->num_nodes < budget; ++i) {
            if (ups[i].depth >= depth_lim || child_cnt[ups[i].parent] >= 4u) continue;
            const int32_t alt_nid = add_node(
                ups[i].parent, ups[i].tok, 1u, NEXUS_TREE_SRC_HYPER_NG, ups[i].conf, depth_lim);
            if (alt_nid < 0) continue;
            const uint32_t rem_d = (depth_lim > ups[i].depth + 1u) ? (depth_lim - ups[i].depth - 1u) : 0u;
            if (rem_d > 0u && out_tree->num_nodes < budget) {
                int32_t rev[16]{};
                uint32_t rlen = 0u;
                rev[rlen++] = ups[i].tok;
                int32_t pw = ups[i].parent;
                while (pw > 0 && rlen < 16u) {
                    rev[rlen++] = out_tree->token_ids[pw];
                    pw = out_tree->parents[pw];
                }
                int32_t ext_tail[16]{};
                uint32_t et_len = 0u;
                const uint32_t take_p = (rlen >= 16u) ? 0u : std::min<uint32_t>(tail_len, 16u - rlen);
                for (uint32_t k = 0u; k < take_p; ++k) ext_tail[et_len++] = seq_tail[tail_len - take_p + k];
                for (uint32_t k = 0u; k < rlen; ++k) ext_tail[et_len++] = rev[rlen - 1u - k];
                int32_t ext_toks[4]{};
                const uint32_t ext_n = propose_ngram_chain_native(
                    h, ext_tail, et_len, std::min<uint32_t>(rem_d, 4u), ext_toks);
                int32_t cp = alt_nid;
                float cp_prob = ups[i].conf;
                for (uint32_t k = 0u; k < ext_n && out_tree->num_nodes < budget; ++k) {
                    cp_prob *= 0.7f;
                    const int32_t nxt = add_node(cp, ext_toks[k], 1u, NEXUS_TREE_SRC_HYPER_NG, cp_prob, depth_lim);
                    if (nxt < 0) break;
                    cp = nxt;
                }
            }
        }
    }
    return 0;
}

NEXUS_API int32_t nexus_spec_verify_tree_exact_f32(
    const NexusSpecTreeBuf* tree,
    const float* logits_f32,
    uint32_t vocab,
    float temperature,
    uint64_t rng_seed,
    int32_t* out_emitted,
    uint32_t* out_emitted_len,
    int32_t* out_accepted_nodes,
    uint32_t* out_accepted_len
) {
    if (!tree || !logits_f32 || !out_emitted || !out_emitted_len ||
        !out_accepted_nodes || !out_accepted_len ||
        tree->num_nodes == 0u || tree->num_nodes > 64u || vocab == 0u) {
        return -1;
    }
    if (temperature <= 0.0f) {
        return nexus_spec_verify_tree_greedy_f32(
            tree->parents, tree->token_ids, tree->num_nodes,
            logits_f32, vocab,
            out_emitted, out_emitted_len,
            out_accepted_nodes, out_accepted_len);
    }

    int32_t head[64];
    int32_t tail[64];
    int32_t next_sib[64];
    for (uint32_t i = 0u; i < tree->num_nodes; ++i) {
        head[i] = -1;
        tail[i] = -1;
        next_sib[i] = -1;
    }
    for (uint32_t i = 1u; i < tree->num_nodes; ++i) {
        const int32_t p = tree->parents[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) return -1;
        if (head[p] < 0) {
            head[p] = static_cast<int32_t>(i);
            tail[p] = static_cast<int32_t>(i);
        } else {
            next_sib[tail[p]] = static_cast<int32_t>(i);
            tail[p] = static_cast<int32_t>(i);
        }
    }

    // Exact helper: find max(row[v] * inv_t), compute exp & normalize into probs[0..vocab-1].
    // Uses thread_local scratch (or stack buffer for vocab <= 4096) + AVX2 when available.
    double stack_probs[4096];
    double* probs = stack_probs;
    static thread_local std::vector<double> tls_probs;
    if (vocab > 4096u) {
        try {
            if (tls_probs.size() < vocab) tls_probs.resize(vocab);
            probs = tls_probs.data();
        } catch (...) {
            return -2;
        }
    }

    auto fill_softmax_row = [&](const float* row, double inv_t, double& out_max_z, double& out_sum_e) noexcept {
        double max_z = static_cast<double>(row[0]) * inv_t;
        uint32_t v = 0u;
#if NEXUS_SAM_HAS_AVX2
        const __m256d inv_tv = _mm256_set1_pd(inv_t);
        __m256d max_v = _mm256_set1_pd(max_z);
        for (; v + 4u <= vocab; v += 4u) {
            const __m128 xf = _mm_loadu_ps(row + v);
            const __m256d xd = _mm256_mul_pd(_mm256_cvtps_pd(xf), inv_tv);
            max_v = _mm256_max_pd(max_v, xd);
        }
        alignas(32) double tmp_max[4];
        _mm256_store_pd(tmp_max, max_v);
        max_z = std::max(std::max(tmp_max[0], tmp_max[1]), std::max(tmp_max[2], tmp_max[3]));
#endif
        for (; v < vocab; ++v) {
            const double z = static_cast<double>(row[v]) * inv_t;
            if (z > max_z) max_z = z;
        }
        out_max_z = max_z;

        double sum_e = 0.0;
        v = 0u;
#if NEXUS_SAM_HAS_AVX2
        const __m256d max_bv = _mm256_set1_pd(max_z);
        const __m256d floor_v = _mm256_set1_pd(-745.0);
        // Cephes-style vectorized double exp(x) for x in (-745, 0] (<= 2 ulp, zero NaN/Inf).
        const __m256d log2e = _mm256_set1_pd(1.44269504088896340736);
        const __m256d ln2_hi = _mm256_set1_pd(0.69314718036912381649);
        const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);
        const __m256d c1 = _mm256_set1_pd(1.0);
        const __m256d c2 = _mm256_set1_pd(0.5);
        const __m256d c3 = _mm256_set1_pd(1.66666666666666657415e-01);
        const __m256d c4 = _mm256_set1_pd(4.16666666666666643537e-02);
        const __m256d c5 = _mm256_set1_pd(8.33333333333333321769e-03);
        const __m256d c6 = _mm256_set1_pd(1.38888888888888894189e-03);
        const __m256d c7 = _mm256_set1_pd(1.98412698412698412698e-04);
        const __m256d c8 = _mm256_set1_pd(2.48015873015873015873e-05);
        const __m256d c9 = _mm256_set1_pd(2.75573192239858925074e-06);
        const __m256d c10 = _mm256_set1_pd(2.75573192239858882722e-07);
        const __m256d c11 = _mm256_set1_pd(2.50521083854417187751e-08);
        const __m256d c12 = _mm256_set1_pd(2.08767569878680989792e-09);
        const __m256i bias = _mm256_set1_epi64x(1023);
        __m256d sum_v = _mm256_setzero_pd();
        for (; v + 4u <= vocab; v += 4u) {
            const __m128 xf = _mm_loadu_ps(row + v);
            __m256d z = _mm256_sub_pd(_mm256_mul_pd(_mm256_cvtps_pd(xf), inv_tv), max_bv);
            const __m256d active = _mm256_cmp_pd(z, floor_v, _CMP_GT_OQ);
            z = _mm256_max_pd(z, _mm256_set1_pd(-708.0));
            const __m256d n_d = _mm256_round_pd(_mm256_mul_pd(z, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256d r = _mm256_sub_pd(_mm256_sub_pd(z, _mm256_mul_pd(n_d, ln2_hi)), _mm256_mul_pd(n_d, ln2_lo));
            __m256d p = c12;
            p = _mm256_fmadd_pd(p, r, c11);
            p = _mm256_fmadd_pd(p, r, c10);
            p = _mm256_fmadd_pd(p, r, c9);
            p = _mm256_fmadd_pd(p, r, c8);
            p = _mm256_fmadd_pd(p, r, c7);
            p = _mm256_fmadd_pd(p, r, c6);
            p = _mm256_fmadd_pd(p, r, c5);
            p = _mm256_fmadd_pd(p, r, c4);
            p = _mm256_fmadd_pd(p, r, c3);
            p = _mm256_fmadd_pd(p, r, c2);
            p = _mm256_fmadd_pd(p, r, c1);
            p = _mm256_fmadd_pd(p, r, c1);
            const __m128i ni32 = _mm256_cvtpd_epi32(n_d);
            const __m256i ni64 = _mm256_add_epi64(_mm256_cvtepi32_epi64(ni32), bias);
            const __m256d scale = _mm256_castsi256_pd(_mm256_slli_epi64(ni64, 52));
            __m256d e = _mm256_and_pd(_mm256_mul_pd(p, scale), active);
            _mm256_storeu_pd(probs + v, e);
            sum_v = _mm256_add_pd(sum_v, e);
        }
        alignas(32) double tmp_sum[4];
        _mm256_store_pd(tmp_sum, sum_v);
        sum_e = (tmp_sum[0] + tmp_sum[1]) + (tmp_sum[2] + tmp_sum[3]);
#endif
        for (; v < vocab; ++v) {
            const double z = static_cast<double>(row[v]) * inv_t - max_z;
            const double e = (z <= -745.0) ? 0.0 : std::exp(z);
            probs[v] = e;
            sum_e += e;
        }
        out_sum_e = sum_e;
        const double inv_sum = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
        v = 0u;
#if NEXUS_SAM_HAS_AVX2
        const __m256d inv_sv = _mm256_set1_pd(inv_sum);
        for (; v + 4u <= vocab; v += 4u) {
            _mm256_storeu_pd(probs + v, _mm256_mul_pd(_mm256_loadu_pd(probs + v), inv_sv));
        }
#endif
        for (; v < vocab; ++v) {
            probs[v] *= inv_sum;
        }
    };

    const double inv_t = 1.0 / std::max<double>(static_cast<double>(temperature), 1e-6);
    uint64_t rng_state = (rng_seed == 0ull) ? 0x243F6A8885A308D3ull : rng_seed;

    uint32_t acc_len = 0u;
    uint32_t em_len = 0u;
    int32_t cur = 0;
    out_accepted_nodes[acc_len++] = 0;

    while (em_len < tree->num_nodes + 1u) {
        const float* row = logits_f32 + static_cast<size_t>(cur) * static_cast<size_t>(vocab);
        double max_z = 0.0;
        double sum_e = 0.0;
        fill_softmax_row(row, inv_t, max_z, sum_e);

        double rem_mass = 1.0;
        int32_t accepted_child = -1;
        // Exact without-replacement point-mass rejection sampling (strict KL == 0).
        for (int32_t ch = head[cur]; ch >= 0; ch = next_sib[ch]) {
            const int32_t x = tree->token_ids[ch];
            if (x < 0 || static_cast<uint32_t>(x) >= vocab) continue;
            const double px = probs[static_cast<uint32_t>(x)];
            if (px <= 0.0) continue;
            const double qx = (rem_mass <= 1e-15) ? 1.0 : std::min<double>(1.0, px / rem_mass);
            if (rng_uniform_f64(rng_state) < qx) {
                accepted_child = ch;
                out_emitted[em_len++] = x;
                break;
            }
            rem_mass = std::max<double>(0.0, rem_mass - px);
            probs[static_cast<uint32_t>(x)] = 0.0;
            if (rem_mass <= 1e-15) break;
        }

        if (accepted_child >= 0 && acc_len < tree->num_nodes) {
            out_accepted_nodes[acc_len++] = accepted_child;
            cur = accepted_child;
            continue;
        }

        // Bonus draw from exact residual distribution probs / rem_mass
        int32_t bonus = 0;
        if (rem_mass <= 1e-15) {
            // Re-evaluate full target if numerical underflow exhausted rem_mass
            double target = rng_uniform_f64(rng_state) * sum_e;
            double cdf = 0.0;
            for (uint32_t v = 0u; v < vocab; ++v) {
                const double z = static_cast<double>(row[v]) * inv_t - max_z;
                const double e = (z <= -745.0) ? 0.0 : std::exp(z);
                cdf += e;
                bonus = static_cast<int32_t>(v);
                if (cdf >= target) break;
            }
        } else {
            const double target = rng_uniform_f64(rng_state) * rem_mass;
            double cdf = 0.0;
            for (uint32_t v = 0u; v < vocab; ++v) {
                const double pv = probs[v];
                if (pv <= 0.0) continue;
                cdf += pv;
                bonus = static_cast<int32_t>(v);
                if (cdf >= target) break;
            }
        }
        out_emitted[em_len++] = bonus;
        break;
    }

    *out_emitted_len = em_len;
    *out_accepted_len = acc_len;
    return 0;
}

NEXUS_API int32_t nexus_spec_ngram_load_kv(
    NexusSamHandle* h,
    const int64_t* keys_flat,
    uint32_t key_len,
    const int32_t* vals,
    const uint32_t* counts,
    uint32_t num_entries
) {
    if (!h) return -1;
    if (key_len != 2u && key_len != 3u) return -1;
    if (num_entries == 0u) return 0;
    if (!keys_flat || !vals || !counts) return -1;
    try {
        auto& tbl = (key_len == 3u) ? h->ng3 : h->ng2;
        size_t& used = (key_len == 3u) ? h->ng3_used : h->ng2_used;
        for (uint32_t i = 0u; i < num_entries; ++i) {
            const uint32_t c = counts[i];
            if (c == 0u) continue;
            const int64_t* kp = keys_flat + static_cast<size_t>(i) * static_cast<size_t>(key_len);
            if (!fits_i32(kp[0]) || !fits_i32(kp[1]) || (key_len == 3u && !fits_i32(kp[2]))) {
                continue;
            }
            const int32_t k0 = static_cast<int32_t>(kp[0]);
            const int32_t k1 = static_cast<int32_t>(kp[1]);
            const int32_t k2 = (key_len == 3u) ? static_cast<int32_t>(kp[2]) : 0;
            const int32_t nxt = vals[i];
            h->ng_rehash_if_needed(tbl, used);
            const size_t mask = tbl.size() - 1u;
            const uint64_t hh = (key_len == 3u) ? hash_ng3(k0, k1, k2) : hash_ng2(k0, k1);
            size_t slot = static_cast<size_t>(hh) & mask;
            Top4NgramEntry* target = nullptr;
            for (size_t probe = 0u; probe < tbl.size(); ++probe) {
                auto& e = tbl[slot];
                if (e.order == 0u) {
                    if (used * 10u >= tbl.size() * 8u) break;
                    e.k0 = k0; e.k1 = k1; e.k2 = k2;
                    e.order = static_cast<uint8_t>(key_len);
                    e.total = 0u; e.used = 0u;
                    ++used;
                    target = &e;
                    break;
                }
                if (e.order == key_len && e.k0 == k0 && e.k1 == k1 && e.k2 == k2) {
                    target = &e;
                    break;
                }
                slot = (slot + 1u) & mask;
            }
            if (!target) continue;
            target->total += c;
            int found = -1;
            for (int j = 0; j < static_cast<int>(target->used); ++j) {
                if (target->tok[j] == nxt) { found = j; break; }
            }
            if (found >= 0) {
                target->cnt[found] += c;
                while (found > 0 &&
                       (target->cnt[found] > target->cnt[found - 1] ||
                        (target->cnt[found] == target->cnt[found - 1] &&
                         target->tok[found] < target->tok[found - 1]))) {
                    std::swap(target->cnt[found], target->cnt[found - 1]);
                    std::swap(target->tok[found], target->tok[found - 1]);
                    --found;
                }
            } else if (target->used < 4u) {
                int j = static_cast<int>(target->used++);
                target->tok[j] = nxt;
                target->cnt[j] = c;
                while (j > 0 &&
                       (target->cnt[j] > target->cnt[j - 1] ||
                        (target->cnt[j] == target->cnt[j - 1] && target->tok[j] < target->tok[j - 1]))) {
                    std::swap(target->cnt[j], target->cnt[j - 1]);
                    std::swap(target->tok[j], target->tok[j - 1]);
                    --j;
                }
            } else if (c > target->cnt[3] || (c == target->cnt[3] && nxt < target->tok[3])) {
                target->tok[3] = nxt;
                target->cnt[3] = c;
                int j = 3;
                while (j > 0 &&
                       (target->cnt[j] > target->cnt[j - 1] ||
                        (target->cnt[j] == target->cnt[j - 1] && target->tok[j] < target->tok[j - 1]))) {
                    std::swap(target->cnt[j], target->cnt[j - 1]);
                    std::swap(target->tok[j], target->tok[j - 1]);
                    --j;
                }
            }
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

NEXUS_API int32_t nexus_spec_verify_tree_exact_batch_f32(
    const NexusSpecTreeBuf* const* trees,
    const float* const* logits_f32,
    uint32_t batch_size,
    uint32_t vocab,
    float temperature,
    const uint64_t* rng_seeds,
    int32_t* out_emitted_flat,
    uint32_t out_stride,
    uint32_t* out_emitted_lens,
    int32_t* out_accepted_flat,
    uint32_t* out_accepted_lens
) {
    if (batch_size == 0u) return 0;
    if (!trees || !logits_f32 || vocab == 0u || !out_emitted_flat ||
        !out_emitted_lens || !out_accepted_flat || !out_accepted_lens || out_stride == 0u) {
        return -1;
    }
    for (uint32_t b = 0u; b < batch_size; ++b) {
        const NexusSpecTreeBuf* tr = trees[b];
        const float* lg = logits_f32[b];
        if (!tr || !lg || tr->num_nodes == 0u || tr->num_nodes > 64u ||
            out_stride < tr->num_nodes + 1u) {
            return -1;
        }
        const uint64_t seed = rng_seeds ? rng_seeds[b] : 0ull;
        const int32_t rc = nexus_spec_verify_tree_exact_f32(
            tr, lg, vocab, temperature, seed,
            out_emitted_flat + static_cast<size_t>(b) * static_cast<size_t>(out_stride),
            &out_emitted_lens[b],
            out_accepted_flat + static_cast<size_t>(b) * 64u,
            &out_accepted_lens[b]);
        if (rc != 0) return rc;
    }
    return 0;
}

/* ============================================================================
 * NEXUS v41.0 TITAN: Self-Spec Layer Selector & Exact Verifier v2 (KL == 0)
 * ============================================================================ */

NEXUS_API int32_t nexus_spec_self_draft_select_layers(
    const float* layer_cos_drifts,
    uint32_t num_layers,
    float keep_ratio,
    uint32_t max_gap,
    uint32_t* out_selected_layers,
    uint32_t* out_count
) {
    if (!layer_cos_drifts || !out_selected_layers || !out_count || num_layers == 0u) return -1;
    if (num_layers == 1u) {
        out_selected_layers[0] = 0u;
        *out_count = 1u;
        return 0;
    }
    if (num_layers == 2u) {
        out_selected_layers[0] = 0u;
        out_selected_layers[1] = 1u;
        *out_count = 2u;
        return 0;
    }
    float kr = keep_ratio;
    if (!std::isfinite(kr) || kr < 0.0f) kr = 0.5f;
    if (kr > 1.0f) kr = 1.0f;
    uint32_t target = static_cast<uint32_t>(std::ceil(static_cast<double>(num_layers) * static_cast<double>(kr)));
    if (target < 2u) target = 2u;
    if (target > num_layers) target = num_layers;

    std::vector<uint8_t> sel(num_layers, 0u);
    sel[0] = 1u;
    sel[num_layers - 1u] = 1u;
    uint32_t cur_cnt = 2u;

    std::vector<uint32_t> interior;
    interior.reserve(num_layers - 2u);
    for (uint32_t l = 1u; l + 1u < num_layers; ++l) interior.push_back(l);
    std::sort(interior.begin(), interior.end(), [&](uint32_t a, uint32_t b) noexcept {
        if (layer_cos_drifts[a] != layer_cos_drifts[b]) return layer_cos_drifts[a] > layer_cos_drifts[b];
        return a < b;
    });
    for (uint32_t l : interior) {
        if (cur_cnt >= target) break;
        sel[l] = 1u;
        ++cur_cnt;
    }

    // Enforce max_gap between consecutive kept layers by inserting midpoints.
    if (max_gap > 0u) {
        bool inserted = true;
        while (inserted) {
            inserted = false;
            uint32_t prev = 0u;
            for (uint32_t l = 1u; l < num_layers; ++l) {
                if (!sel[l]) continue;
                if (l - prev > max_gap) {
                    const uint32_t mid = prev + (l - prev) / 2u;
                    if (!sel[mid]) {
                        sel[mid] = 1u;
                        ++cur_cnt;
                        inserted = true;
                    }
                }
                prev = l;
            }
        }
    }

    uint32_t out_n = 0u;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        if (sel[l]) out_selected_layers[out_n++] = l;
    }
    *out_count = out_n;
    return 0;
}

static inline void apply_sampling_trunc_exact_v2(
    double* probs,
    uint32_t vocab,
    uint32_t top_k,
    float top_p,
    float min_p
) noexcept {
    const bool do_k = (top_k > 0u && top_k < vocab);
    const bool do_p = (std::isfinite(top_p) && top_p > 0.0f && top_p < 1.0f);
    const bool do_m = (std::isfinite(min_p) && min_p > 0.0f);
    if (!do_k && !do_p && !do_m) return;

    if (do_k || do_p) {
        thread_local std::vector<uint32_t> tl_ord;
        tl_ord.clear();
        tl_ord.reserve(vocab);
        for (uint32_t v = 0u; v < vocab; ++v) {
            if (probs[v] > 0.0) tl_ord.push_back(v);
        }
        if (!tl_ord.empty()) {
            const size_t n_nz = tl_ord.size();
            const size_t keep_k = do_k ? (std::min)(static_cast<size_t>(top_k), n_nz) : n_nz;
            if (do_k && keep_k < n_nz) {
                std::partial_sort(tl_ord.begin(), tl_ord.begin() + keep_k, tl_ord.end(),
                                  [&](uint32_t a, uint32_t b) noexcept {
                                      return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
                                  });
                for (size_t i = keep_k; i < n_nz; ++i) probs[tl_ord[i]] = 0.0;
                tl_ord.resize(keep_k);
            }
            if (do_m) {
                double pmax = 0.0;
                for (uint32_t idx : tl_ord) {
                    if (probs[idx] > pmax) pmax = probs[idx];
                }
                const double thresh = static_cast<double>(min_p) * pmax;
                size_t w = 0u;
                for (uint32_t idx : tl_ord) {
                    if (probs[idx] < thresh) {
                        probs[idx] = 0.0;
                    } else {
                        tl_ord[w++] = idx;
                    }
                }
                tl_ord.resize(w);
            }
            if (do_p && !tl_ord.empty()) {
                std::sort(tl_ord.begin(), tl_ord.end(), [&](uint32_t a, uint32_t b) noexcept {
                    return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
                });
                double tot = 0.0;
                for (uint32_t idx : tl_ord) tot += probs[idx];
                const double cutoff = static_cast<double>(top_p) * tot;
                double cum = 0.0;
                size_t cut = tl_ord.size();
                for (size_t i = 0u; i < tl_ord.size(); ++i) {
                    cum += probs[tl_ord[i]];
                    if (cum >= cutoff) { cut = i + 1u; break; }
                }
                for (size_t i = cut; i < tl_ord.size(); ++i) probs[tl_ord[i]] = 0.0;
            }
        }
    } else if (do_m) {
        double pmax = 0.0;
        for (uint32_t v = 0u; v < vocab; ++v) {
            if (probs[v] > pmax) pmax = probs[v];
        }
        const double thresh = static_cast<double>(min_p) * pmax;
        for (uint32_t v = 0u; v < vocab; ++v) {
            if (probs[v] < thresh) probs[v] = 0.0;
        }
    }

    double sum = 0.0;
    for (uint32_t v = 0u; v < vocab; ++v) sum += probs[v];
    if (sum > 0.0) {
        const double inv = 1.0 / sum;
        for (uint32_t v = 0u; v < vocab; ++v) probs[v] *= inv;
    }
}

NEXUS_API int32_t nexus_spec_verify_tree_exact_v2_f32(
    const NexusSpecTreeV2Buf* tree,
    const float* logits_f32,
    uint32_t vocab,
    float temperature,
    uint64_t rng_seed,
    int32_t* out_emitted,
    uint32_t* out_emitted_len,
    int32_t* out_accepted_nodes,
    uint32_t* out_accepted_len
) {
    if (!tree || !logits_f32 || !out_emitted || !out_emitted_len ||
        !out_accepted_nodes || !out_accepted_len ||
        tree->base.num_nodes == 0u || tree->base.num_nodes > 64u || vocab == 0u) {
        return -1;
    }
    const NexusSpecTreeBuf& base = tree->base;
    if (temperature <= 0.0f) {
        return nexus_spec_verify_tree_greedy_f32(
            base.parents, base.token_ids, base.num_nodes,
            logits_f32, vocab,
            out_emitted, out_emitted_len,
            out_accepted_nodes, out_accepted_len);
    }

    int32_t head[64], tail[64], next_sib[64];
    for (uint32_t i = 0u; i < base.num_nodes; ++i) {
        head[i] = -1; tail[i] = -1; next_sib[i] = -1;
    }
    for (uint32_t i = 1u; i < base.num_nodes; ++i) {
        const int32_t p = base.parents[i];
        if (p < 0 || static_cast<uint32_t>(p) >= i) return -1;
        if (head[p] < 0) { head[p] = static_cast<int32_t>(i); tail[p] = static_cast<int32_t>(i); }
        else { next_sib[tail[p]] = static_cast<int32_t>(i); tail[p] = static_cast<int32_t>(i); }
    }

    double stack_probs[4096];
    double* probs = stack_probs;
    static thread_local std::vector<double> tls_probs;
    if (vocab > 4096u) {
        try {
            if (tls_probs.size() < vocab) tls_probs.resize(vocab);
            probs = tls_probs.data();
        } catch (...) {
            return -2;
        }
    }

    auto fill_target_row = [&](const float* row, double inv_t) noexcept -> double {
        double max_z = static_cast<double>(row[0]) * inv_t;
        for (uint32_t v = 1u; v < vocab; ++v) {
            const double z = static_cast<double>(row[v]) * inv_t;
            if (z > max_z) max_z = z;
        }
        double sum_e = 0.0;
        for (uint32_t v = 0u; v < vocab; ++v) {
            const double z = static_cast<double>(row[v]) * inv_t - max_z;
            const double e = (z <= -745.0) ? 0.0 : std::exp(z);
            probs[v] = e;
            sum_e += e;
        }
        const double inv_s = (sum_e > 0.0) ? (1.0 / sum_e) : 0.0;
        for (uint32_t v = 0u; v < vocab; ++v) probs[v] *= inv_s;
        apply_sampling_trunc_exact_v2(probs, vocab, tree->top_k, tree->top_p, tree->min_p);
        double norm_s = 0.0;
        for (uint32_t v = 0u; v < vocab; ++v) norm_s += probs[v];
        return norm_s;
    };

    const double inv_t = 1.0 / (std::max)(static_cast<double>(temperature), 1e-6);
    uint64_t rng_state = (rng_seed == 0ull) ? 0x243F6A8885A308D3ull : rng_seed;

    uint32_t acc_len = 0u;
    uint32_t em_len = 0u;
    int32_t cur = 0;
    out_accepted_nodes[acc_len++] = 0;

    while (em_len < base.num_nodes + 1u) {
        const float* row = logits_f32 + static_cast<size_t>(cur) * static_cast<size_t>(vocab);
        double total_mass = fill_target_row(row, inv_t);
        if (total_mass <= 0.0) {
            out_emitted[em_len++] = argmax_f32_exact(row, vocab);
            break;
        }

        // Exact O(S) running residual scale trick for mixed Type-1 (point-mass) & Type-2 (sparse top-S) children:
        // Draft distribution metadata is indexed by parent `cur`; Type-2 applies only to non-SAM children.
        // Without-replacement rejections per parent are tracked in rej_toks[0..n_rej-1] to preserve KL == 0.
        const bool parent_sparse = (tree->is_sparse_dist[cur] != 0u && tree->top_s[cur] > 0u);
        const uint32_t S_parent = parent_sparse ? (std::min)(static_cast<uint32_t>(tree->top_s[cur]), 64u) : 0u;
        const int32_t* d_ids_parent = tree->draft_top_ids + static_cast<size_t>(cur) * 64u;
        const float* d_pr_parent = tree->draft_top_probs + static_cast<size_t>(cur) * 64u;
        int32_t rej_toks[64];
        uint32_t n_rej = 0u;
        auto is_rejected = [&](int32_t tok) noexcept -> bool {
            for (uint32_t ri = 0u; ri < n_rej; ++ri) {
                if (rej_toks[ri] == tok) return true;
            }
            return false;
        };

        double rem_mass = total_mass;
        int32_t accepted_child = -1;
        bool need_fallback_residual_norm = false;

        for (int32_t ch = head[cur]; ch >= 0; ch = next_sib[ch]) {
            const int32_t x = base.token_ids[ch];
            if (x < 0 || static_cast<uint32_t>(x) >= vocab || is_rejected(x)) continue;
            if (parent_sparse && tree->base.is_sam[ch] == 0u) {
                double q_sum = 0.0;
                double q_x = 0.0;
                for (uint32_t si = 0u; si < S_parent; ++si) {
                    const int32_t tid = d_ids_parent[si];
                    const double qv = (std::isfinite(d_pr_parent[si]) && d_pr_parent[si] > 0.0f) ? static_cast<double>(d_pr_parent[si]) : 0.0;
                    if (tid < 0 || static_cast<uint32_t>(tid) >= vocab || qv <= 0.0 || is_rejected(tid)) continue;
                    q_sum += qv;
                    if (tid == x) q_x += qv;
                }
                if (q_sum <= 1e-15 || q_x <= 0.0) {
                    // Invalid/zero draft mass on x -> treat as point-mass check (strict KL == 0).
                    const double px = probs[static_cast<uint32_t>(x)];
                    if (px <= 0.0) continue;
                    const double alpha = (rem_mass <= 1e-15) ? 1.0 : (std::min)(1.0, px / rem_mass);
                    if (rng_uniform_f64(rng_state) < alpha) {
                        accepted_child = ch;
                        out_emitted[em_len++] = x;
                        break;
                    }
                    rem_mass = (std::max)(0.0, rem_mass - px);
                    probs[static_cast<uint32_t>(x)] = 0.0;
                    if (n_rej < 64u) rej_toks[n_rej++] = x;
                    if (rem_mass <= 1e-15) break;
                    continue;
                }

                // Exact sparse Type-2 verification against normalized residual target p_rem(v) = probs[v] / rem_mass:
                //   Accept probability = min(1, p_rem(x) / q_norm(x)).
                //   On reject: residual distribution is max(0, p_rem(v) - q_norm(v)), touching ONLY the <= 64 sparse IDs
                //   plus a single double factor `scale = rem_mass`!
                const double inv_q = 1.0 / q_sum;
                const double q_x_norm = q_x * inv_q;
                const double p_x_rem = (rem_mass > 1e-15) ? (probs[static_cast<uint32_t>(x)] / rem_mass) : 0.0;
                const double accept_p = (p_x_rem >= q_x_norm) ? 1.0 : (p_x_rem / q_x_norm);
                if (rng_uniform_f64(rng_state) < accept_p) {
                    accepted_child = ch;
                    out_emitted[em_len++] = x;
                    break;
                }
                // Update ONLY the <= 64 unrejected sparse entries in probs[] for exact residual max(0, p_rem - q_norm).
                double sub_total = 0.0;
                for (uint32_t si = 0u; si < S_parent; ++si) {
                    const int32_t tid = d_ids_parent[si];
                    const double qv = (std::isfinite(d_pr_parent[si]) && d_pr_parent[si] > 0.0f) ? (static_cast<double>(d_pr_parent[si]) * inv_q) : 0.0;
                    if (tid < 0 || static_cast<uint32_t>(tid) >= vocab || qv <= 0.0 || is_rejected(tid)) continue;
                    const double old_p = probs[static_cast<uint32_t>(tid)];
                    const double delta = (std::min)(old_p, qv * rem_mass);
                    probs[static_cast<uint32_t>(tid)] = old_p - delta;
                    sub_total += delta;
                }
                if (n_rej < 64u) rej_toks[n_rej++] = x;
                rem_mass = (std::max)(0.0, rem_mass - sub_total);
                need_fallback_residual_norm = true;
                if (rem_mass <= 1e-15) break;
            } else {
                // Type-1: exact without-replacement point-mass rejection sampling.
                const double px = probs[static_cast<uint32_t>(x)];
                if (px <= 0.0) continue;
                const double qx = (rem_mass <= 1e-15) ? 1.0 : (std::min)(1.0, px / rem_mass);
                if (rng_uniform_f64(rng_state) < qx) {
                    accepted_child = ch;
                    out_emitted[em_len++] = x;
                    break;
                }
                rem_mass = (std::max)(0.0, rem_mass - px);
                probs[static_cast<uint32_t>(x)] = 0.0;
                if (n_rej < 64u) rej_toks[n_rej++] = x;
                if (rem_mass <= 1e-15) break;
            }
        }

        if (accepted_child >= 0 && acc_len < base.num_nodes) {
            out_accepted_nodes[acc_len++] = accepted_child;
            cur = accepted_child;
            continue;
        }

        // Bonus draw from exact residual distribution probs / rem_mass
        (void)need_fallback_residual_norm;
        int32_t bonus = 0;
        if (rem_mass <= 1e-15) {
            (void)fill_target_row(row, inv_t);
            const double target = rng_uniform_f64(rng_state);
            double cdf = 0.0;
            for (uint32_t v = 0u; v < vocab; ++v) {
                cdf += probs[v];
                bonus = static_cast<int32_t>(v);
                if (cdf >= target) break;
            }
        } else {
            const double target = rng_uniform_f64(rng_state) * rem_mass;
            double cdf = 0.0;
            for (uint32_t v = 0u; v < vocab; ++v) {
                const double pv = probs[v];
                if (pv <= 0.0) continue;
                cdf += pv;
                bonus = static_cast<int32_t>(v);
                if (cdf >= target) break;
            }
        }
        out_emitted[em_len++] = bonus;
        break;
    }

    *out_emitted_len = em_len;
    *out_accepted_len = acc_len;
    return 0;
}

NEXUS_API int32_t nexus_spec_verify_tree_exact_v2_batch_f32(
    const NexusSpecTreeV2Buf* const* trees,
    const float* const* logits_f32,
    uint32_t batch_size,
    uint32_t vocab,
    float temperature,
    const uint64_t* rng_seeds,
    int32_t* out_emitted_flat,
    uint32_t out_stride,
    uint32_t* out_emitted_lens,
    int32_t* out_accepted_flat,
    uint32_t* out_accepted_lens
) {
    if (batch_size == 0u) return 0;
    if (!trees || !logits_f32 || vocab == 0u || !out_emitted_flat ||
        !out_emitted_lens || !out_accepted_flat || !out_accepted_lens || out_stride == 0u) {
        return -1;
    }
    for (uint32_t b = 0u; b < batch_size; ++b) {
        const NexusSpecTreeV2Buf* tr = trees[b];
        const float* lg = logits_f32[b];
        if (!tr || !lg || tr->base.num_nodes == 0u || tr->base.num_nodes > 64u ||
            out_stride < tr->base.num_nodes + 1u) {
            return -1;
        }
        const uint64_t seed = rng_seeds ? rng_seeds[b] : 0ull;
        const int32_t rc = nexus_spec_verify_tree_exact_v2_f32(
            tr, lg, vocab, temperature, seed,
            out_emitted_flat + static_cast<size_t>(b) * static_cast<size_t>(out_stride),
            &out_emitted_lens[b],
            out_accepted_flat + static_cast<size_t>(b) * 64u,
            &out_accepted_lens[b]);
        if (rc != 0) return rc;
    }
    return 0;
}

} // extern "C"

/* ============================================================================
 * NEXUS v42.0 OMEGA: L1/L2-Resident 4-Way Set-Associative NgramMapK4V Drafter
 * ============================================================================ */

namespace {

constexpr uint32_t kK4vDefaultSlots = 4096u;
constexpr uint32_t kK4vMinSlots = 4u;
constexpr uint32_t kK4vMaxSlots = 1u << 22;

inline void* k4v_aligned_alloc(size_t bytes, size_t alignment) noexcept {
    if (bytes == 0u) return nullptr;
    if (alignment < sizeof(void*)) alignment = sizeof(void*);
#if defined(_WIN32)
    return _aligned_malloc(bytes, alignment);
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, alignment, bytes) != 0) return nullptr;
    return ptr;
#endif
}

inline void k4v_aligned_free(void* ptr) noexcept {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

inline uint64_t k4v_hash_key4(const int32_t k[4]) noexcept {
    const uint64_t lo = (static_cast<uint64_t>(static_cast<uint32_t>(k[0])) << 32) |
                        static_cast<uint32_t>(k[1]);
    const uint64_t hi = (static_cast<uint64_t>(static_cast<uint32_t>(k[2])) << 32) |
                        static_cast<uint32_t>(k[3]);
    return mix64(lo ^ mix64(hi ^ 0x9E3779B97F4A7C15ull));
}

inline bool k4v_keys_equal(const int32_t slot_key[4], const int32_t q_key[4]) noexcept {
#if NEXUS_SAM_HAS_AVX2
    const __m128i va = _mm_load_si128(reinterpret_cast<const __m128i*>(slot_key));
    const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_key));
    const __m128i eq = _mm_cmpeq_epi32(va, vb);
    return _mm_movemask_epi8(eq) == 0xFFFF;
#elif defined(__aarch64__)
    const int32x4_t va = vld1q_s32(slot_key);
    const int32x4_t vb = vld1q_s32(q_key);
    const uint32x4_t eq = vceqq_s32(va, vb);
    return vminvq_u32(eq) == 0xFFFFFFFFu;
#elif NEXUS_SAM_HAS_NEON
    const int32x4_t va = vld1q_s32(slot_key);
    const int32x4_t vb = vld1q_s32(q_key);
    const uint32x4_t eq = vceqq_s32(va, vb);
    const uint32x2_t p = vand_u32(vget_low_u32(eq), vget_high_u32(eq));
    return (vget_lane_u32(p, 0) & vget_lane_u32(p, 1)) == 0xFFFFFFFFu;
#else
    return slot_key[0] == q_key[0] && slot_key[1] == q_key[1] &&
           slot_key[2] == q_key[2] && slot_key[3] == q_key[3];
#endif
}

struct alignas(64) NgramK4VSlot {
    int32_t  key[4];      // 16 B (off 0..15)
    int32_t  val[4];      // 16 B (off 16..31)
    uint16_t cnt[4];      //  8 B (off 32..39)
    uint32_t recency[4];  // 16 B (off 40..55)
    uint32_t last_seen;   //  4 B (off 56..59)
    uint16_t total_cnt;   //  2 B (off 60..61)
    uint8_t  used;        //  1 B (off 62)
    uint8_t  flags;       //  1 B (off 63) bit0=occupied
};

static_assert(sizeof(NgramK4VSlot) == 64, "NgramK4VSlot must be exactly 64 bytes");
static_assert(alignof(NgramK4VSlot) == 64, "NgramK4VSlot must be 64-byte aligned");

inline bool k4v_entry_beats(uint16_t ca, uint32_t ra, uint16_t cb, uint32_t rb) noexcept {
    return (ca > cb) || (ca == cb && ra > rb);
}

inline void k4v_sort_slot_desc(NgramK4VSlot& s) noexcept {
    for (uint8_t i = 1u; i < s.used; ++i) {
        uint8_t j = i;
        while (j > 0u && k4v_entry_beats(s.cnt[j], s.recency[j], s.cnt[j - 1u], s.recency[j - 1u])) {
            std::swap(s.val[j], s.val[j - 1u]);
            std::swap(s.cnt[j], s.cnt[j - 1u]);
            std::swap(s.recency[j], s.recency[j - 1u]);
            --j;
        }
    }
}

inline void k4v_halve_slot(NgramK4VSlot& s) noexcept {
    uint32_t sum = 0u;
    for (uint8_t j = 0u; j < s.used; ++j) {
        uint16_t nc = static_cast<uint16_t>(s.cnt[j] >> 1);
        if (nc == 0u && s.cnt[j] != 0u) nc = 1u;
        s.cnt[j] = nc;
        sum += nc;
    }
    const uint32_t halved_tot = static_cast<uint32_t>(s.total_cnt >> 1);
    const uint32_t new_tot = (sum > halved_tot) ? sum : halved_tot;
    s.total_cnt = static_cast<uint16_t>((new_tot > 0xFFFFu) ? 0xFFFFu : new_tot);
    k4v_sort_slot_desc(s);
}

} // anonymous namespace

struct NexusNgramK4VHandle {
    NgramK4VSlot* slots = nullptr;
    uint32_t num_slots = 0u;
    uint32_t set_mask = 0u;
    uint32_t slots_used = 0u;
    uint32_t clock = 0u;
    int32_t  tail4[4]{};
    uint8_t  tail_len = 0u;
    uint64_t updates = 0ull;
    mutable uint64_t lookups = 0ull;
    mutable uint64_t hits = 0ull;
    uint64_t evictions = 0ull;

    ~NexusNgramK4VHandle() {
        k4v_aligned_free(slots);
        slots = nullptr;
    }

    uint32_t next_tick() noexcept {
        ++clock;
        if (clock == 0u) {
            for (uint32_t i = 0u; i < num_slots; ++i) {
                slots[i].last_seen = 0u;
                for (uint8_t j = 0u; j < 4u; ++j) slots[i].recency[j] = 0u;
            }
            clock = 1u;
        }
        return clock;
    }

    const NgramK4VSlot* find_slot(const int32_t key[4]) const noexcept {
        const size_t base = static_cast<size_t>(k4v_hash_key4(key) & static_cast<uint64_t>(set_mask)) << 2;
        for (size_t w = 0u; w < 4u; ++w) {
            const NgramK4VSlot& s = slots[base + w];
            if ((s.flags & 1u) != 0u && k4v_keys_equal(s.key, key)) {
                return &s;
            }
        }
        return nullptr;
    }

    void update_key4(const int32_t key[4], int32_t nxt) noexcept {
        const uint32_t tick = next_tick();
        const size_t base = static_cast<size_t>(k4v_hash_key4(key) & static_cast<uint64_t>(set_mask)) << 2;
        int match_w = -1;
        int empty_w = -1;
        int lru_w = 0;
        uint32_t lru_seen = 0xFFFFFFFFu;
        for (int w = 0; w < 4; ++w) {
            const NgramK4VSlot& s = slots[base + static_cast<size_t>(w)];
            if ((s.flags & 1u) == 0u) {
                if (empty_w < 0) empty_w = w;
                continue;
            }
            if (k4v_keys_equal(s.key, key)) {
                match_w = w;
                break;
            }
            if (s.last_seen < lru_seen) {
                lru_seen = s.last_seen;
                lru_w = w;
            }
        }

        NgramK4VSlot* target = nullptr;
        if (match_w >= 0) {
            target = &slots[base + static_cast<size_t>(match_w)];
        } else if (empty_w >= 0) {
            target = &slots[base + static_cast<size_t>(empty_w)];
            std::memset(target, 0, sizeof(NgramK4VSlot));
            std::memcpy(target->key, key, 4u * sizeof(int32_t));
            target->flags = 1u;
            ++slots_used;
        } else {
            target = &slots[base + static_cast<size_t>(lru_w)];
            std::memset(target, 0, sizeof(NgramK4VSlot));
            std::memcpy(target->key, key, 4u * sizeof(int32_t));
            target->flags = 1u;
            ++evictions;
        }

        target->last_seen = tick;
        ++updates;

        int found = -1;
        for (int j = 0; j < static_cast<int>(target->used); ++j) {
            if (target->val[j] == nxt) {
                found = j;
                break;
            }
        }

        if (found >= 0) {
            if (target->cnt[found] == 0xFFFFu || target->total_cnt == 0xFFFFu) {
                k4v_halve_slot(*target);
                found = -1;
                for (int j = 0; j < static_cast<int>(target->used); ++j) {
                    if (target->val[j] == nxt) {
                        found = j;
                        break;
                    }
                }
            }
            if (found >= 0) {
                target->cnt[found] = static_cast<uint16_t>(target->cnt[found] + 1u);
                target->recency[found] = tick;
                target->total_cnt = static_cast<uint16_t>(target->total_cnt + 1u);
                int j = found;
                while (j > 0 && k4v_entry_beats(target->cnt[j], target->recency[j],
                                                target->cnt[j - 1], target->recency[j - 1])) {
                    std::swap(target->val[j], target->val[j - 1]);
                    std::swap(target->cnt[j], target->cnt[j - 1]);
                    std::swap(target->recency[j], target->recency[j - 1]);
                    --j;
                }
                return;
            }
        }

        if (target->total_cnt == 0xFFFFu) {
            k4v_halve_slot(*target);
        }

        if (target->used < 4u) {
            int j = static_cast<int>(target->used++);
            target->val[j] = nxt;
            target->cnt[j] = 1u;
            target->recency[j] = tick;
            target->total_cnt = static_cast<uint16_t>(target->total_cnt + 1u);
            while (j > 0 && k4v_entry_beats(target->cnt[j], target->recency[j],
                                            target->cnt[j - 1], target->recency[j - 1])) {
                std::swap(target->val[j], target->val[j - 1]);
                std::swap(target->cnt[j], target->cnt[j - 1]);
                std::swap(target->recency[j], target->recency[j - 1]);
                --j;
            }
        } else {
            // Exact-safe Misra-Gries replacement keeping winner sorted at idx 0
            target->total_cnt = static_cast<uint16_t>(target->total_cnt + 1u);
            if (target->cnt[3] > 1u) {
                target->cnt[3] = static_cast<uint16_t>(target->cnt[3] - 1u);
            } else {
                target->val[3] = nxt;
                target->cnt[3] = 1u;
                target->recency[3] = tick;
                int j = 3;
                while (j > 0 && k4v_entry_beats(target->cnt[j], target->recency[j],
                                                target->cnt[j - 1], target->recency[j - 1])) {
                    std::swap(target->val[j], target->val[j - 1]);
                    std::swap(target->cnt[j], target->cnt[j - 1]);
                    std::swap(target->recency[j], target->recency[j - 1]);
                    --j;
                }
            }
        }
    }
};

extern "C" {

NEXUS_API NexusNgramK4VHandle* nexus_ngram_k4v_create(uint32_t num_slots) {
    uint32_t req = (num_slots == 0u) ? kK4vDefaultSlots : num_slots;
    if (req < kK4vMinSlots) req = kK4vMinSlots;
    if (req > kK4vMaxSlots) return nullptr;
    const uint32_t cap = std::bit_ceil(req);
    if (cap < kK4vMinSlots || cap > kK4vMaxSlots) return nullptr;
    const size_t bytes = static_cast<size_t>(cap) * sizeof(NgramK4VSlot);
    auto* slots = static_cast<NgramK4VSlot*>(k4v_aligned_alloc(bytes, alignof(NgramK4VSlot)));
    if (!slots) return nullptr;
    std::memset(slots, 0, bytes);
    auto* h = new (std::nothrow) NexusNgramK4VHandle();
    if (!h) {
        k4v_aligned_free(slots);
        return nullptr;
    }
    h->slots = slots;
    h->num_slots = cap;
    h->set_mask = (cap >> 2) - 1u;
    return h;
}

NEXUS_API void nexus_ngram_k4v_free(NexusNgramK4VHandle* h) {
    delete h;
}

NEXUS_API void nexus_ngram_k4v_reset(NexusNgramK4VHandle* h, int32_t clear_table) {
    if (!h) return;
    h->tail_len = 0u;
    std::memset(h->tail4, 0, sizeof(h->tail4));
    if (clear_table != 0 && h->slots && h->num_slots > 0u) {
        std::memset(h->slots, 0, static_cast<size_t>(h->num_slots) * sizeof(NgramK4VSlot));
        h->slots_used = 0u;
        h->clock = 0u;
        h->updates = 0ull;
        h->lookups = 0ull;
        h->hits = 0ull;
        h->evictions = 0ull;
    }
}

NEXUS_API int32_t nexus_ngram_k4v_extend_one(NexusNgramK4VHandle* h, int64_t tok) {
    if (!h || !h->slots) return -1;
    if (!fits_i32(tok)) {
        h->tail_len = 0u;
        return 0;
    }
    const int32_t ti = static_cast<int32_t>(tok);
    if (h->tail_len == 4u) {
        h->update_key4(h->tail4, ti);
        h->tail4[0] = h->tail4[1];
        h->tail4[1] = h->tail4[2];
        h->tail4[2] = h->tail4[3];
        h->tail4[3] = ti;
    } else {
        h->tail4[h->tail_len++] = ti;
    }
    return 0;
}

NEXUS_API int32_t nexus_ngram_k4v_extend_batch(NexusNgramK4VHandle* h, const int64_t* toks, uint32_t count) {
    if (!h || !h->slots || (count > 0u && !toks)) return -1;
    for (uint32_t i = 0u; i < count; ++i) {
        const int32_t rc = nexus_ngram_k4v_extend_one(h, toks[i]);
        if (rc != 0) return rc;
    }
    return 0;
}

NEXUS_API int32_t nexus_ngram_k4v_lookup_top4(
    const NexusNgramK4VHandle* h,
    const int32_t* key4_or_null,
    NexusNgramK4VTop4* out_top4
) {
    if (!h || !h->slots || !out_top4) return -1;
    std::memset(out_top4, 0, sizeof(NexusNgramK4VTop4));
    ++h->lookups;
    const int32_t* kp = key4_or_null;
    if (!kp) {
        if (h->tail_len < 4u) return 0;
        kp = h->tail4;
    }
    const NgramK4VSlot* s = h->find_slot(kp);
    if (!s || s->used == 0u) return 0;
    ++h->hits;
    for (uint8_t j = 0u; j < s->used; ++j) {
        out_top4->tokens[j] = s->val[j];
        out_top4->counts[j] = s->cnt[j];
        out_top4->recency[j] = s->recency[j];
    }
    out_top4->total_cnt = s->total_cnt;
    out_top4->used = s->used;
    return 1;
}

NEXUS_API int32_t nexus_ngram_k4v_propose(
    const NexusNgramK4VHandle* h,
    const int64_t* suffix_or_null,
    uint32_t suffix_len,
    uint32_t max_len,
    uint32_t min_count,
    float    min_conf,
    int64_t* out_tokens,
    uint32_t* out_len
) {
    if (!h || !h->slots || !out_len || (max_len > 0u && !out_tokens)) return -1;
    *out_len = 0u;
    if (max_len == 0u) return 0;

    int32_t ctx[4]{};
    if (suffix_or_null && suffix_len > 0u) {
        if (suffix_len < 4u) return 0;
        const uint32_t base = suffix_len - 4u;
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (!fits_i32(suffix_or_null[base + i])) return 0;
            ctx[i] = static_cast<int32_t>(suffix_or_null[base + i]);
        }
    } else {
        if (h->tail_len < 4u) return 0;
        std::memcpy(ctx, h->tail4, 4u * sizeof(int32_t));
    }

    const uint32_t eff_min_cnt = (min_count == 0u) ? 1u : min_count;
    const float eff_min_conf = std::isfinite(min_conf) ? min_conf : 0.0f;
    uint32_t produced = 0u;
    for (uint32_t step = 0u; step < max_len; ++step) {
        ++h->lookups;
        const NgramK4VSlot* s = h->find_slot(ctx);
        if (!s || s->used == 0u || s->total_cnt == 0u) break;
        const uint16_t c0 = s->cnt[0];
        if (static_cast<uint32_t>(c0) < eff_min_cnt) break;
        const float conf = static_cast<float>(c0) / static_cast<float>(s->total_cnt);
        if (eff_min_conf > 0.0f && conf < eff_min_conf) break;
        ++h->hits;
        const int32_t nxt = s->val[0];
        out_tokens[produced++] = static_cast<int64_t>(nxt);
        ctx[0] = ctx[1];
        ctx[1] = ctx[2];
        ctx[2] = ctx[3];
        ctx[3] = nxt;
    }
    *out_len = produced;
    return 0;
}

NEXUS_API void nexus_ngram_k4v_stats(const NexusNgramK4VHandle* h, NexusNgramK4VStats* out_stats) {
    if (!h || !out_stats) return;
    out_stats->num_slots = h->num_slots;
    out_stats->slots_used = h->slots_used;
    out_stats->table_bytes = static_cast<uint64_t>(h->num_slots) * static_cast<uint64_t>(sizeof(NgramK4VSlot));
    out_stats->updates = h->updates;
    out_stats->lookups = h->lookups;
    out_stats->hits = h->hits;
    out_stats->evictions = h->evictions;
}

} // extern "C"
