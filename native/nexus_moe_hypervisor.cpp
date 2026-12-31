/*
 * NEXUS v41.0 TITAN - 3-Tier MoE Expert Hypervisor
 *
 * Portable C++20 implementation of all nexus_moe_* C-ABI entry points declared
 * in native/nexus_c_api.h:
 *   - Tier-0 VRAM via optional NexusMoeGpuHooks (hysteresis promotion + Clock-Pro evict)
 *   - Tier-1 4 KiB-aligned RAM slab (nexus::io::aligned_alloc_page / aligned_free_page)
 *            with permanent PIN_SHARED locking and zero-copy BF16_X12 matrix views
 *   - Tier-2 cold storage via NexusDirectFile (Win32 OVERLAPPED/NO_BUFFERING or POSIX pread)
 *            with independent per-worker read handles
 *   - Zipf-aware W-TinyLFU (4x4096 4-bit Count-Min Sketch + Doorkeeper Bloom + halving)
 *     paired with 10%/90% Window/Main Clock-Pro duel (strictly respecting pin_refs > 0)
 *   - Dedicated io_workers (2..4 std::thread, separate from NexusSpinPool) consuming an
 *     epoch-stamped lookahead queue with O(1) stale-epoch cancellation and single-flight
 *     NexusWaitWord coalescing (zero busy-spin)
 */

#ifndef NEXUS_BUILD_DLL
#define NEXUS_BUILD_DLL
#endif

#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint64_t kSlabAlign = 4096ull;
constexpr uint32_t kCmsRows = 4u;
constexpr uint32_t kCmsCols = 4096u;
constexpr uint32_t kCmsPackedCols = kCmsCols / 2u; // two 4-bit counters per byte
constexpr uint32_t kDoorkeeperBits = 8192u;
constexpr uint32_t kDoorkeeperBytes = kDoorkeeperBits / 8u;
constexpr uint64_t kCmsResetPeriod = 40960ull; // 10x table width

inline bool align_up_u64_checked(uint64_t val, uint64_t align, uint64_t& out) noexcept {
    if (align <= 1ull) {
        out = val;
        return true;
    }
    const uint64_t add = align - 1ull;
    if (val > std::numeric_limits<uint64_t>::max() - add) return false;
    out = (val + add) & ~add;
    return true;
}

inline uint64_t align_up_u64(uint64_t val, uint64_t align) noexcept {
    uint64_t out = 0ull;
    return align_up_u64_checked(val, align, out) ? out : std::numeric_limits<uint64_t>::max();
}

inline bool mul_u64_checked_moe(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline uint64_t make_slot_tid(uint32_t layer_id, uint32_t expert_id) noexcept {
    return (static_cast<uint64_t>(layer_id) << 32) | static_cast<uint64_t>(expert_id);
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

inline bool is_supported_moe_fmt(uint32_t fmt) noexcept {
    switch (fmt) {
        case NEXUS_MOE_FMT_Q4_0:
        case NEXUS_MOE_FMT_Q8_0:
        case NEXUS_MOE_FMT_Q2_K:
        case NEXUS_MOE_FMT_Q3_K:
        case NEXUS_MOE_FMT_Q4_K:
        case NEXUS_MOE_FMT_Q5_K:
        case NEXUS_MOE_FMT_Q6_K:
        case NEXUS_MOE_FMT_IQ2_XXS:
        case NEXUS_MOE_FMT_IQ2_XS:
        case NEXUS_MOE_FMT_IQ1_S:
        case NEXUS_MOE_FMT_IQ4_NL:
        case NEXUS_MOE_FMT_IQ3_S:
        case NEXUS_MOE_FMT_IQ2_S:
        case NEXUS_MOE_FMT_IQ4_XS:
        case NEXUS_MOE_FMT_NXQ4_H:
        case NEXUS_MOE_FMT_NXQ2_H:
        case NEXUS_MOE_FMT_NXQ2_E8:
        case NEXUS_MOE_FMT_Q4_0_4X4:
        case NEXUS_MOE_FMT_BF16_X12:
            return true;
        default:
            return false;
    }
}

inline bool compute_slice_len(
    uint64_t target_off,
    uint64_t off_a,
    uint64_t off_b,
    uint64_t off_c,
    uint64_t total_bytes,
    uint64_t& out_len
) noexcept {
    if (target_off >= total_bytes) return false;
    uint64_t end_off = total_bytes;
    if (off_a > target_off && off_a < end_off) end_off = off_a;
    if (off_b > target_off && off_b < end_off) end_off = off_b;
    if (off_c > target_off && off_c < end_off) end_off = off_c;
    if (end_off <= target_off) return false;
    out_len = end_off - target_off;
    return true;
}

// ============================================================================
// Zipf-Aware W-TinyLFU Sketch (4x4096 4-bit Count-Min + Doorkeeper Bloom)
// ============================================================================
struct WTinyLfuSketch {
    std::array<uint8_t, kCmsRows * kCmsPackedCols> cms{};
    std::array<uint8_t, kDoorkeeperBytes> doorkeeper{};
    uint64_t samples = 0ull;

    void reset() noexcept {
        cms.fill(0u);
        doorkeeper.fill(0u);
        samples = 0ull;
    }

    bool doorkeeper_test_and_set(uint64_t key) noexcept {
        const uint64_t h1 = splitmix64(key ^ 0xD1B54A32D192ED03ull);
        const uint64_t h2 = splitmix64(key ^ 0x94D049BB133111EBull);
        const uint32_t b1 = static_cast<uint32_t>(h1 & (kDoorkeeperBits - 1u));
        const uint32_t b2 = static_cast<uint32_t>(h2 & (kDoorkeeperBits - 1u));
        const uint8_t m1 = static_cast<uint8_t>(1u << (b1 & 7u));
        const uint8_t m2 = static_cast<uint8_t>(1u << (b2 & 7u));
        const bool present = ((doorkeeper[b1 >> 3] & m1) != 0u) && ((doorkeeper[b2 >> 3] & m2) != 0u);
        doorkeeper[b1 >> 3] |= m1;
        doorkeeper[b2 >> 3] |= m2;
        return present;
    }

    bool doorkeeper_test(uint64_t key) const noexcept {
        const uint64_t h1 = splitmix64(key ^ 0xD1B54A32D192ED03ull);
        const uint64_t h2 = splitmix64(key ^ 0x94D049BB133111EBull);
        const uint32_t b1 = static_cast<uint32_t>(h1 & (kDoorkeeperBits - 1u));
        const uint32_t b2 = static_cast<uint32_t>(h2 & (kDoorkeeperBits - 1u));
        return ((doorkeeper[b1 >> 3] & (1u << (b1 & 7u))) != 0u) &&
               ((doorkeeper[b2 >> 3] & (1u << (b2 & 7u))) != 0u);
    }

    void halve() noexcept {
        for (uint8_t& byte_val : cms) {
            byte_val = static_cast<uint8_t>((byte_val >> 1) & 0x77u);
        }
        doorkeeper.fill(0u);
        samples >>= 1;
    }

    void increment(uint64_t key) noexcept {
        static constexpr std::array<uint64_t, kCmsRows> kSeeds = {
            0x243F6A8885A308D3ull,
            0x13198A2E03707344ull,
            0xA4093822299F31D0ull,
            0x082EFA98EC4E6C89ull,
        };
        if (++samples >= kCmsResetPeriod) {
            halve();
        }
        if (!doorkeeper_test_and_set(key)) {
            return;
        }
        for (uint32_t r = 0u; r < kCmsRows; ++r) {
            const uint32_t col = static_cast<uint32_t>(splitmix64(key ^ kSeeds[r]) & (kCmsCols - 1u));
            uint8_t& cell = cms[r * kCmsPackedCols + (col >> 1)];
            if ((col & 1u) == 0u) {
                const uint8_t lo = cell & 0x0Fu;
                if (lo < 15u) cell = static_cast<uint8_t>((cell & 0xF0u) | (lo + 1u));
            } else {
                const uint8_t hi = (cell >> 4) & 0x0Fu;
                if (hi < 15u) cell = static_cast<uint8_t>((cell & 0x0Fu) | ((hi + 1u) << 4));
            }
        }
    }

    uint32_t estimate(uint64_t key) const noexcept {
        static constexpr std::array<uint64_t, kCmsRows> kSeeds = {
            0x243F6A8885A308D3ull,
            0x13198A2E03707344ull,
            0xA4093822299F31D0ull,
            0x082EFA98EC4E6C89ull,
        };
        uint32_t min_c = 15u;
        for (uint32_t r = 0u; r < kCmsRows; ++r) {
            const uint32_t col = static_cast<uint32_t>(splitmix64(key ^ kSeeds[r]) & (kCmsCols - 1u));
            const uint8_t cell = cms[r * kCmsPackedCols + (col >> 1)];
            const uint32_t val = ((col & 1u) == 0u) ? (cell & 0x0Fu) : ((cell >> 4) & 0x0Fu);
            if (val < min_c) min_c = val;
        }
        return min_c + (doorkeeper_test(key) ? 1u : 0u);
    }
};

enum class LoadState : uint32_t {
    Idle = 0u,
    Loading = 1u,
    Resident = 2u,
    Failed = 3u,
};

enum class CacheList : uint8_t {
    None = 0u,
    Pinned = 1u,
    Window = 2u,
    Main = 3u,
};

struct ExpertEntry {
    NexusMoeExpertDesc desc{};
    uint64_t tid = 0ull;
    uint64_t gate_len = 0ull;
    uint64_t up_len = 0ull;
    uint64_t down_len = 0ull;

    // Cache / slab state guarded by cache_mtx_ (except state/done_word/pin_refs atomics)
    LoadState state = LoadState::Idle;
    CacheList list = CacheList::None;
    bool permanently_pinned = false;
    bool ref_bit = false;
    bool prefetched_unused = false;
    bool vram_resident = false;
    bool vram_ref_bit = false;
    uint32_t ram_accesses = 0u;
    uint32_t pin_refs = 0u;
    int32_t slab_slot = -1;     // >= 0 when backed by fixed contiguous slab
    uint8_t* ram_ptr = nullptr; // non-null when resident in Tier-1 RAM (slab or dedicated aligned page)
    bool owns_ram_ptr = false;
    NexusMatrixHandle* bf16_gate = nullptr;
    NexusMatrixHandle* bf16_up = nullptr;
    NexusMatrixHandle* bf16_down = nullptr;

    nexus::io::NexusWaitWord done_word{};

    void free_bf16_views() noexcept {
        if (bf16_gate) { nexus_matrix_free(bf16_gate); bf16_gate = nullptr; }
        if (bf16_up)   { nexus_matrix_free(bf16_up);   bf16_up = nullptr; }
        if (bf16_down) { nexus_matrix_free(bf16_down); bf16_down = nullptr; }
    }
};

struct RouterState {
    bool registered = false;
    uint32_t hidden_dim = 0u;
    std::vector<float> w_router; // [num_experts, hidden_dim]
    std::vector<float> ffn_norm; // [hidden_dim] optional
    float rms_eps = 1e-6f;
};

struct PrefetchReq {
    uint32_t entry_idx = 0u;
    uint64_t step_id = 0ull;
};

} // namespace

struct NexusMoeHypervisor {
    NexusMoeConfig cfg{};
    NexusMoeGpuHooks gpu{};
    bool has_gpu = false;
    nexus::io::NexusDirectFile main_file;
    nexus::io::NexusDirectFile sync_file;

    std::vector<std::unique_ptr<ExpertEntry>> entries;
    std::unordered_map<uint64_t, uint32_t> tid_to_idx;
    std::vector<int32_t> shared_entry_idx; // per layer, -1 if none
    std::vector<RouterState> routers;

    // Fixed-slot contiguous 4 KiB-aligned Tier-1 RAM slab (when routed expert sizes are uniform)
    uint8_t* slab_base = nullptr;
    uint64_t slab_slot_bytes = 0ull;
    uint32_t slab_num_slots = 0u;
    std::vector<uint32_t> free_slab_slots;
    bool use_fixed_slab = false;

    // Guarded by cache_mtx_
    std::mutex cache_mtx;
    WTinyLfuSketch sketch;
    std::deque<uint32_t> window_ring;
    std::deque<uint32_t> main_ring;
    std::deque<uint32_t> vram_ring;
    uint64_t ram_budget_routed = 0ull;
    uint64_t window_budget_bytes = 0ull;
    uint64_t main_budget_bytes = 0ull;
    uint64_t window_bytes_used = 0ull;
    uint64_t main_bytes_used = 0ull;
    uint64_t pinned_bytes_used = 0ull;
    uint64_t vram_bytes_used = 0ull;

    // Dedicated I/O prefetch pool (separate from NexusSpinPool, zero busy-spin)
    std::mutex io_mtx;
    std::condition_variable io_cv;
    std::deque<PrefetchReq> io_queue;
    std::vector<std::thread> io_threads;
    bool io_stop = false;
    std::atomic<uint64_t> active_step_epoch{0ull};

    // Telemetry
    std::atomic<uint64_t> tier0_vram_hits{0ull};
    std::atomic<uint64_t> tier1_ram_hits{0ull};
    std::atomic<uint64_t> tier2_disk_faults{0ull};
    std::atomic<uint64_t> prefetch_submitted{0ull};
    std::atomic<uint64_t> prefetch_hits{0ull};
    std::atomic<uint64_t> prefetch_inflight_join{0ull};
    std::atomic<uint64_t> prefetch_cancelled{0ull};
    std::atomic<uint64_t> wtinylfu_rejections{0ull};
    std::atomic<uint64_t> vram_promotions{0ull};
    std::atomic<uint64_t> disk_bytes_read{0ull};
    std::mutex stall_mtx;
    double disk_stall_ms = 0.0;

    std::mutex router_mtx;

    ~NexusMoeHypervisor() {
        stop_io_workers();
        if (has_gpu && gpu.evict_expert) {
            for (auto& e : entries) {
                if (e->vram_resident) {
                    gpu.evict_expert(gpu.gpu_ctx, e->tid, e->desc.fmt);
                    e->vram_resident = false;
                }
            }
        }
        for (auto& e : entries) {
            e->free_bf16_views();
            if (e->owns_ram_ptr && e->ram_ptr) {
                nexus::io::aligned_free_page(e->ram_ptr);
            }
            e->ram_ptr = nullptr;
            e->owns_ram_ptr = false;
        }
        if (slab_base) {
            nexus::io::aligned_free_page(slab_base);
            slab_base = nullptr;
        }
        sync_file.close();
        main_file.close();
    }

    void add_stall_ms(double ms) noexcept {
        if (ms <= 0.0) return;
        std::lock_guard<std::mutex> lk(stall_mtx);
        disk_stall_ms += ms;
    }

    bool init_bf16_views_if_needed(ExpertEntry& e, uint8_t* ptr) noexcept {
        e.free_bf16_views();
        if (e.desc.fmt != NEXUS_MOE_FMT_BF16_X12) return true;
        if (!ptr) return false;
        e.bf16_gate = nexus_matrix_view_from_buf(ptr + e.desc.gate_rel_off, e.gate_len);
        e.bf16_up   = nexus_matrix_view_from_buf(ptr + e.desc.up_rel_off, e.up_len);
        e.bf16_down = nexus_matrix_view_from_buf(ptr + e.desc.down_rel_off, e.down_len);
        if (!e.bf16_gate || !e.bf16_up || !e.bf16_down) {
            e.free_bf16_views();
            return false;
        }
        return true;
    }

    void release_ram_locked(ExpertEntry& e) noexcept {
        e.free_bf16_views();
        const uint64_t b = align_up_u64(e.desc.total_bytes, kSlabAlign);
        if (e.list == CacheList::Window) {
            window_bytes_used = (window_bytes_used >= b) ? (window_bytes_used - b) : 0ull;
        } else if (e.list == CacheList::Main) {
            main_bytes_used = (main_bytes_used >= b) ? (main_bytes_used - b) : 0ull;
        } else if (e.list == CacheList::Pinned) {
            pinned_bytes_used = (pinned_bytes_used >= b) ? (pinned_bytes_used - b) : 0ull;
        }
        e.list = CacheList::None;
        e.ref_bit = false;
        e.prefetched_unused = false;
        e.ram_accesses = 0u;
        if (e.slab_slot >= 0) {
            free_slab_slots.push_back(static_cast<uint32_t>(e.slab_slot));
            e.slab_slot = -1;
            e.ram_ptr = nullptr;
            e.owns_ram_ptr = false;
        } else if (e.owns_ram_ptr && e.ram_ptr) {
            nexus::io::aligned_free_page(e.ram_ptr);
            e.ram_ptr = nullptr;
            e.owns_ram_ptr = false;
        } else {
            e.ram_ptr = nullptr;
        }
        e.state = LoadState::Idle;
    }

    void remove_from_ring(std::deque<uint32_t>& ring, uint32_t idx) noexcept {
        for (auto it = ring.begin(); it != ring.end(); ++it) {
            if (*it == idx) {
                ring.erase(it);
                return;
            }
        }
    }

    int32_t pick_clock_victim_locked(std::deque<uint32_t>& ring) noexcept {
        const size_t n = ring.size();
        if (n == 0u) return -1;
        // Two passes: clear ref_bit on first pass, pick first unpinned entry on second.
        for (size_t pass = 0u; pass < 2u; ++pass) {
            for (size_t i = 0u; i < n; ++i) {
                const uint32_t idx = ring.front();
                ring.pop_front();
                ExpertEntry& e = *entries[idx];
                if (e.state != LoadState::Resident || e.permanently_pinned || e.pin_refs > 0u) {
                    ring.push_back(idx);
                    continue;
                }
                if (e.ref_bit) {
                    e.ref_bit = false;
                    ring.push_back(idx);
                    continue;
                }
                return static_cast<int32_t>(idx);
            }
        }
        return -1;
    }

    int32_t peek_clock_victim_locked(const std::deque<uint32_t>& ring) const noexcept {
        for (uint32_t idx : ring) {
            const ExpertEntry& e = *entries[idx];
            if (e.state == LoadState::Resident && !e.permanently_pinned && e.pin_refs == 0u && !e.ref_bit) {
                return static_cast<int32_t>(idx);
            }
        }
        for (uint32_t idx : ring) {
            const ExpertEntry& e = *entries[idx];
            if (e.state == LoadState::Resident && !e.permanently_pinned && e.pin_refs == 0u) {
                return static_cast<int32_t>(idx);
            }
        }
        return -1;
    }

    bool alloc_ram_slot_locked(uint32_t cand_idx, bool is_prefetch, uint8_t*& out_ptr, int32_t& out_slot, bool& out_owns, CacheList& out_list) noexcept {
        ExpertEntry& cand = *entries[cand_idx];
        const uint64_t need_bytes = align_up_u64(cand.desc.total_bytes, kSlabAlign);
        out_ptr = nullptr;
        out_slot = -1;
        out_owns = false;
        out_list = CacheList::Window;

        if (cand.permanently_pinned) {
            uint8_t* p = static_cast<uint8_t*>(nexus::io::aligned_alloc_page(static_cast<size_t>(need_bytes), static_cast<size_t>(kSlabAlign)));
            if (!p) return false;
            out_ptr = p;
            out_owns = true;
            out_list = CacheList::Pinned;
            return true;
        }

        if (use_fixed_slab) {
            if (!free_slab_slots.empty()) {
                const uint32_t slot = free_slab_slots.back();
                free_slab_slots.pop_back();
                out_ptr = slab_base + static_cast<size_t>(slot) * static_cast<size_t>(slab_slot_bytes);
                out_slot = static_cast<int32_t>(slot);
                out_owns = false;
                out_list = (window_bytes_used < window_budget_bytes || main_budget_bytes == 0ull)
                    ? CacheList::Window : CacheList::Main;
                return true;
            }
            if (slab_num_slots == 0u) {
                if (is_prefetch) wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }
            // W-TinyLFU 10%/90% Window/Main Clock-Pro duel
            const uint32_t cand_est = sketch.estimate(cand.tid);
            const int32_t w_peek = peek_clock_victim_locked(window_ring);
            const int32_t m_peek = peek_clock_victim_locked(main_ring);
            int32_t victim_idx = -1;
            CacheList target_list = CacheList::Window;

            if (w_peek >= 0 && m_peek >= 0) {
                const uint32_t w_est = sketch.estimate(entries[w_peek]->tid);
                const uint32_t m_est = sketch.estimate(entries[m_peek]->tid);
                if (is_prefetch && cand_est < m_est && cand_est < w_est) {
                    wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                    return false;
                }
                if (cand_est >= m_est) {
                    victim_idx = pick_clock_victim_locked(main_ring);
                    target_list = CacheList::Main;
                } else if (w_est >= m_est) {
                    victim_idx = pick_clock_victim_locked(main_ring);
                    // Promote hot window survivor into Main when room opens
                    target_list = CacheList::Window;
                } else {
                    victim_idx = pick_clock_victim_locked(window_ring);
                    target_list = CacheList::Window;
                }
            } else if (w_peek >= 0) {
                const uint32_t w_est = sketch.estimate(entries[w_peek]->tid);
                if (is_prefetch && cand_est < w_est) {
                    wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                    return false;
                }
                victim_idx = pick_clock_victim_locked(window_ring);
                target_list = CacheList::Window;
            } else if (m_peek >= 0) {
                const uint32_t m_est = sketch.estimate(entries[m_peek]->tid);
                if (is_prefetch && cand_est < m_est) {
                    wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                    return false;
                }
                victim_idx = pick_clock_victim_locked(main_ring);
                target_list = CacheList::Main;
            } else {
                if (is_prefetch) wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }

            if (victim_idx < 0) {
                if (is_prefetch) wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }
            ExpertEntry& vic = *entries[victim_idx];
            const int32_t reused_slot = vic.slab_slot;
            release_ram_locked(vic);
            if (reused_slot >= 0) {
                // Pop the slot we just pushed back to reuse immediately
                free_slab_slots.pop_back();
                out_ptr = slab_base + static_cast<size_t>(reused_slot) * static_cast<size_t>(slab_slot_bytes);
                out_slot = reused_slot;
                out_owns = false;
                out_list = target_list;
                return true;
            }
            return false;
        }

        // Variable-size 4 KiB-aligned page pool within ram_budget_routed
        if (need_bytes > ram_budget_routed) {
            if (is_prefetch) wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
            return false;
        }
        const uint32_t cand_est = sketch.estimate(cand.tid);
        const uint64_t max_used = ram_budget_routed - need_bytes;
        while (window_bytes_used > max_used || main_bytes_used > max_used - window_bytes_used) {
            const int32_t w_peek = peek_clock_victim_locked(window_ring);
            const int32_t m_peek = peek_clock_victim_locked(main_ring);
            int32_t victim_idx = -1;
            if (w_peek >= 0 && m_peek >= 0) {
                const uint32_t w_est = sketch.estimate(entries[w_peek]->tid);
                const uint32_t m_est = sketch.estimate(entries[m_peek]->tid);
                if (is_prefetch && cand_est < w_est && cand_est < m_est) {
                    wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                    return false;
                }
                victim_idx = (w_est <= m_est) ? pick_clock_victim_locked(window_ring)
                                              : pick_clock_victim_locked(main_ring);
            } else if (w_peek >= 0) {
                if (is_prefetch && cand_est < sketch.estimate(entries[w_peek]->tid)) {
                    wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                    return false;
                }
                victim_idx = pick_clock_victim_locked(window_ring);
            } else if (m_peek >= 0) {
                if (is_prefetch && cand_est < sketch.estimate(entries[m_peek]->tid)) {
                    wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                    return false;
                }
                victim_idx = pick_clock_victim_locked(main_ring);
            } else {
                if (is_prefetch) wtinylfu_rejections.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }
            if (victim_idx < 0) return false;
            release_ram_locked(*entries[victim_idx]);
        }
        uint8_t* p = static_cast<uint8_t*>(nexus::io::aligned_alloc_page(static_cast<size_t>(need_bytes), static_cast<size_t>(kSlabAlign)));
        if (!p) return false;
        out_ptr = p;
        out_owns = true;
        out_list = (window_bytes_used + need_bytes <= window_budget_bytes || main_budget_bytes == 0ull)
            ? CacheList::Window : CacheList::Main;
        return true;
    }

    void maybe_try_vram_upload_locked(uint32_t entry_idx, bool force_pin) noexcept {
        if (!has_gpu || !gpu.upload_expert || !gpu.exec_swiglu_f32 || cfg.vram_budget_bytes == 0ull) return;
        ExpertEntry& e = *entries[entry_idx];
        if (e.vram_resident || !e.ram_ptr || e.state != LoadState::Resident) return;
        const uint64_t need = align_up_u64(e.desc.total_bytes, kSlabAlign);
        if (need > cfg.vram_budget_bytes) return;
        if (!force_pin) {
            const uint32_t thresh = std::max<uint32_t>(1u, cfg.vram_promo_hysteresis);
            if (e.ram_accesses < thresh) return;
        }
        // Evict cold unpinned VRAM entries until budget fits
        const uint64_t max_vram_used = cfg.vram_budget_bytes - need;
        while (vram_bytes_used > max_vram_used) {
            int32_t vic = -1;
            const size_t n = vram_ring.size();
            for (size_t pass = 0u; pass < 2u && vic < 0; ++pass) {
                for (size_t i = 0u; i < n; ++i) {
                    const uint32_t vi = vram_ring.front();
                    vram_ring.pop_front();
                    ExpertEntry& ve = *entries[vi];
                    if (!ve.vram_resident || ve.permanently_pinned || ve.pin_refs > 0u) {
                        vram_ring.push_back(vi);
                        continue;
                    }
                    if (ve.vram_ref_bit) {
                        ve.vram_ref_bit = false;
                        vram_ring.push_back(vi);
                        continue;
                    }
                    vic = static_cast<int32_t>(vi);
                    break;
                }
            }
            if (vic < 0) return;
            ExpertEntry& ve = *entries[vic];
            if (gpu.evict_expert) gpu.evict_expert(gpu.gpu_ctx, ve.tid, ve.desc.fmt);
            const uint64_t vb = align_up_u64(ve.desc.total_bytes, kSlabAlign);
            ve.vram_resident = false;
            ve.vram_ref_bit = false;
            vram_bytes_used = (vram_bytes_used >= vb) ? (vram_bytes_used - vb) : 0ull;
        }
        const int32_t rc = gpu.upload_expert(
            gpu.gpu_ctx,
            e.tid,
            e.desc.fmt,
            e.ram_ptr,
            e.desc.total_bytes,
            e.desc.gate_rel_off,
            e.desc.up_rel_off,
            e.desc.down_rel_off,
            e.desc.hidden_dim,
            e.desc.inter_dim);
        if (rc == 0) {
            e.vram_resident = true;
            e.vram_ref_bit = true;
            vram_bytes_used += need;
            vram_ring.push_back(entry_idx);
            vram_promotions.fetch_add(1ull, std::memory_order_relaxed);
        }
    }

    bool read_and_verify_expert(const nexus::io::NexusDirectFile& file, const NexusMoeExpertDesc& desc, uint8_t* dst) noexcept {
        if (!file.read_at(desc.file_offset, dst, desc.total_bytes, nullptr)) {
            return false;
        }
        disk_bytes_read.fetch_add(desc.total_bytes, std::memory_order_relaxed);
        if ((desc.flags & NEXUS_MOE_DESC_VERIFY_CRC32) != 0u) {
            const uint32_t actual = nexus_crc32_ieee_update_fast(0u, dst, desc.total_bytes);
            if (actual != desc.crc32) return false;
        }
        return true;
    }

    // Loads an expert into Tier-1 RAM (caller holds NO locks). Returns true if resident (and pin_refs++ when pin_on_ready=true).
    bool load_expert_into_ram(
        uint32_t entry_idx,
        const nexus::io::NexusDirectFile& file,
        bool is_prefetch,
        bool pin_on_ready,
        bool* out_joined_inflight = nullptr
    ) noexcept {
        if (out_joined_inflight) *out_joined_inflight = false;
        ExpertEntry& e = *entries[entry_idx];
        uint8_t* dst_ptr = nullptr;
        int32_t slot = -1;
        bool owns = false;
        CacheList target_list = CacheList::Window;

        for (;;) {
            uint32_t wait_val = 0u;
            {
                std::lock_guard<std::mutex> lk(cache_mtx);
                if (e.state == LoadState::Resident && e.ram_ptr) {
                    if (pin_on_ready) e.pin_refs += 1u;
                    return true;
                }
                if (e.state == LoadState::Loading) {
                    if (is_prefetch) return false;
                    if (out_joined_inflight) *out_joined_inflight = true;
                    wait_val = e.done_word.load(std::memory_order_acquire);
                } else {
                    if (!alloc_ram_slot_locked(entry_idx, is_prefetch, dst_ptr, slot, owns, target_list)) {
                        return false;
                    }
                    e.state = LoadState::Loading;
                    e.ram_ptr = dst_ptr;
                    e.slab_slot = slot;
                    e.owns_ram_ptr = owns;
                    e.list = target_list;
                    const uint64_t b = align_up_u64(e.desc.total_bytes, kSlabAlign);
                    if (target_list == CacheList::Pinned) pinned_bytes_used += b;
                    else if (target_list == CacheList::Window) window_bytes_used += b;
                    else if (target_list == CacheList::Main) main_bytes_used += b;
                    break;
                }
            }
            // Wait outside lock with futex / WaitOnAddress (zero busy-spin)
            e.done_word.wait(wait_val);
        }

        const auto t0 = std::chrono::steady_clock::now();
        const bool ok_io = read_and_verify_expert(file, e.desc, dst_ptr);
        const bool ok_view = ok_io && init_bf16_views_if_needed(e, dst_ptr);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!is_prefetch) add_stall_ms(ms);

        bool pushed_ok = ok_view;
        {
            std::lock_guard<std::mutex> lk(cache_mtx);
            if (pushed_ok) {
                try {
                    if (e.list == CacheList::Window) window_ring.push_back(entry_idx);
                    else if (e.list == CacheList::Main) main_ring.push_back(entry_idx);
                } catch (...) {
                    pushed_ok = false;
                }
            }
            if (pushed_ok) {
                e.state = LoadState::Resident;
                e.ref_bit = true;
                e.prefetched_unused = is_prefetch;
                e.ram_accesses = is_prefetch ? 0u : 1u;
                if (pin_on_ready) e.pin_refs += 1u;
                if (e.permanently_pinned) maybe_try_vram_upload_locked(entry_idx, true);
            } else {
                release_ram_locked(e);
                e.state = LoadState::Failed;
            }
        }
        e.done_word.fetch_add(1u, std::memory_order_release);
        e.done_word.wake_all();
        return pushed_ok;
    }

    void io_worker_loop() {
        nexus::io::NexusDirectFile worker_file;
        const bool cloned = main_file.open_read_clone(worker_file, nullptr);
        const nexus::io::NexusDirectFile& use_file = cloned ? worker_file : main_file;

        while (true) {
            PrefetchReq req{};
            {
                std::unique_lock<std::mutex> lk(io_mtx);
                io_cv.wait(lk, [&]() { return io_stop || !io_queue.empty(); });
                if (io_stop && io_queue.empty()) break;
                req = io_queue.front();
                io_queue.pop_front();
            }
            if (req.step_id < active_step_epoch.load(std::memory_order_acquire)) {
                prefetch_cancelled.fetch_add(1ull, std::memory_order_relaxed);
                continue;
            }
            if (req.entry_idx >= entries.size()) continue;
            (void)load_expert_into_ram(req.entry_idx, use_file, /*is_prefetch=*/true, /*pin_on_ready=*/false);
        }
    }

    void stop_io_workers() {
        {
            std::lock_guard<std::mutex> lk(io_mtx);
            io_stop = true;
            prefetch_cancelled.fetch_add(static_cast<uint64_t>(io_queue.size()), std::memory_order_relaxed);
            io_queue.clear();
        }
        io_cv.notify_all();
        for (auto& t : io_threads) {
            if (t.joinable()) t.join();
        }
        io_threads.clear();
    }

    void enqueue_prefetch(uint32_t entry_idx, uint64_t step_id) noexcept {
        {
            std::lock_guard<std::mutex> lk(cache_mtx);
            ExpertEntry& e = *entries[entry_idx];
            if (e.state == LoadState::Resident || e.state == LoadState::Loading || e.permanently_pinned) {
                return;
            }
        }
        try {
            std::lock_guard<std::mutex> lk(io_mtx);
            if (io_stop) return;
            io_queue.push_back(PrefetchReq{entry_idx, step_id});
            prefetch_submitted.fetch_add(1ull, std::memory_order_relaxed);
        } catch (...) {
            return;
        }
        io_cv.notify_one();
    }

    int32_t exec_single_cpu_expert(
        const ExpertEntry& e,
        const uint8_t* base_ptr,
        const float* x_sub,
        uint32_t k_tokens,
        const float* w_sub,
        float* y_sub
    ) const noexcept {
        std::vector<int32_t> ids(k_tokens, 0);
        if (e.desc.fmt == NEXUS_MOE_FMT_Q4_0_4X4) {
            const void* gp = base_ptr + e.desc.gate_rel_off;
            const void* up = base_ptr + e.desc.up_rel_off;
            const void* dp = base_ptr + e.desc.down_rel_off;
            return nexus_moe_grouped_gemm_q4_0_4x4_f32(
                &gp, &up, &dp, 1u, e.desc.inter_dim, e.desc.hidden_dim,
                x_sub, ids.data(), w_sub, k_tokens, 1u, NEXUS_MOE_FLAG_EXACT_SILU, y_sub, nullptr);
        }
        if (e.desc.fmt == NEXUS_MOE_FMT_BF16_X12) {
            NexusMatrixHandle* gh = e.bf16_gate;
            NexusMatrixHandle* uh = e.bf16_up;
            NexusMatrixHandle* dh = e.bf16_down;
            NexusMatrixHandle* tmp_g = nullptr;
            NexusMatrixHandle* tmp_u = nullptr;
            NexusMatrixHandle* tmp_d = nullptr;
            if (!gh || !uh || !dh) {
                tmp_g = nexus_matrix_view_from_buf(base_ptr + e.desc.gate_rel_off, e.gate_len);
                tmp_u = nexus_matrix_view_from_buf(base_ptr + e.desc.up_rel_off, e.up_len);
                tmp_d = nexus_matrix_view_from_buf(base_ptr + e.desc.down_rel_off, e.down_len);
                gh = tmp_g; uh = tmp_u; dh = tmp_d;
            }
            const int32_t rc = (gh && uh && dh)
                ? nexus_moe_grouped_gemm_bf16x_f32(
                      &gh, &uh, &dh, 1u, x_sub, ids.data(), w_sub, k_tokens, 1u, NEXUS_MOE_FLAG_EXACT_SILU, y_sub, nullptr)
                : -3;
            if (tmp_g) nexus_matrix_free(tmp_g);
            if (tmp_u) nexus_matrix_free(tmp_u);
            if (tmp_d) nexus_matrix_free(tmp_d);
            return rc;
        }
        if (e.desc.fmt == NEXUS_MOE_FMT_NXQ4_H ||
            e.desc.fmt == NEXUS_MOE_FMT_NXQ2_H ||
            e.desc.fmt == NEXUS_MOE_FMT_NXQ2_E8) {
            if (!base_ptr || !x_sub || !w_sub || !y_sub || k_tokens == 0u ||
                e.desc.inter_dim == 0u || e.desc.hidden_dim == 0u) {
                return -1;
            }
            const uint8_t* gp = base_ptr + e.desc.gate_rel_off;
            const uint8_t* up = base_ptr + e.desc.up_rel_off;
            const uint8_t* dp = base_ptr + e.desc.down_rel_off;
            const uint32_t I = e.desc.inter_dim;
            const uint32_t H = e.desc.hidden_dim;
            const uint64_t rb_h = nexus_quant_row_bytes(static_cast<int32_t>(e.desc.fmt), H);
            const uint64_t rb_i = nexus_quant_row_bytes(static_cast<int32_t>(e.desc.fmt), I);
            if (rb_h == 0ull || rb_i == 0ull ||
                e.gate_len < static_cast<uint64_t>(I) * rb_h ||
                e.up_len < static_cast<uint64_t>(I) * rb_h ||
                e.down_len < static_cast<uint64_t>(H) * rb_i) {
                return -1;
            }
            auto run_nxq_gemm = [&](const uint8_t* wq, uint32_t rows, uint32_t cols,
                                    const float* x, float* y) noexcept -> int32_t {
                if (e.desc.fmt == NEXUS_MOE_FMT_NXQ4_H) {
                    return nexus_nxq4_h_gemm_f32(wq, rows, cols, x, k_tokens, 0, nullptr, nullptr, y);
                }
                if (e.desc.fmt == NEXUS_MOE_FMT_NXQ2_H) {
                    return nexus_nxq2_h_gemm_f32(wq, rows, cols, x, k_tokens, 0, nullptr, nullptr, y);
                }
                return nexus_nxq2_e8_gemm_f32(wq, rows, cols, x, k_tokens, 0, nullptr, nullptr, y);
            };
            try {
                const size_t n_h = static_cast<size_t>(k_tokens) * I;
                std::vector<float> g_buf(n_h);
                std::vector<float> u_buf(n_h);
                std::vector<float> h_buf(n_h);
                int32_t rc = run_nxq_gemm(gp, I, H, x_sub, g_buf.data());
                if (rc == 0) rc = run_nxq_gemm(up, I, H, x_sub, u_buf.data());
                if (rc == 0) rc = nexus_swiglu_act_f32(g_buf.data(), u_buf.data(), n_h, h_buf.data());
                if (rc == 0) rc = run_nxq_gemm(dp, H, I, h_buf.data(), y_sub);
                if (rc != 0) return rc;
                for (uint32_t m = 0u; m < k_tokens; ++m) {
                    const float wm = w_sub[m];
                    float* ym = y_sub + static_cast<size_t>(m) * H;
                    for (uint32_t d = 0u; d < H; ++d) ym[d] *= wm;
                }
                return 0;
            } catch (...) {
                return -3;
            }
        }
        const void* gp = base_ptr + e.desc.gate_rel_off;
        const void* up = base_ptr + e.desc.up_rel_off;
        const void* dp = base_ptr + e.desc.down_rel_off;
        return nexus_moe_grouped_gemm_quant_f32(
            static_cast<int32_t>(e.desc.fmt),
            &gp, &up, &dp, 1u, e.desc.inter_dim, e.desc.hidden_dim,
            x_sub, ids.data(), w_sub, k_tokens, 1u, NEXUS_MOE_FLAG_EXACT_SILU, y_sub, nullptr);
    }
};

extern "C" {

NEXUS_API NexusMoeHypervisor* nexus_moe_hypervisor_create(
    const char* slab_path_utf8,
    const NexusMoeConfig* cfg,
    const NexusMoeExpertDesc* experts,
    uint32_t num_experts,
    const NexusMoeGpuHooks* gpu_hooks_or_null
) {
    if (!slab_path_utf8 || slab_path_utf8[0] == '\0' || !cfg || !experts || num_experts == 0u) {
        return nullptr;
    }
    if (cfg->num_layers == 0u) return nullptr;

    auto hv = std::make_unique<NexusMoeHypervisor>();
    hv->cfg = *cfg;
    if (gpu_hooks_or_null) {
        hv->gpu = *gpu_hooks_or_null;
        hv->has_gpu = (hv->gpu.exec_swiglu_f32 != nullptr);
    }

    const bool prefer_direct = (cfg->use_direct_io != 0u);
    if (!hv->main_file.open(std::string(slab_path_utf8), prefer_direct, nullptr)) {
        return nullptr;
    }
    if (!hv->main_file.open_read_clone(hv->sync_file, nullptr)) {
        // Fallback: open non-direct handle if clone fails
        if (!hv->sync_file.open(std::string(slab_path_utf8), false, nullptr)) {
            return nullptr;
        }
    }

    const uint64_t fsz = hv->main_file.file_size();
    hv->shared_entry_idx.assign(cfg->num_layers, -1);
    hv->routers.resize(cfg->num_layers);
    hv->entries.reserve(num_experts);

    uint64_t max_routed_bytes = 0ull;
    uint64_t min_routed_bytes = std::numeric_limits<uint64_t>::max();
    uint64_t pinned_total_bytes = 0ull;
    uint32_t routed_count = 0u;

    for (uint32_t i = 0u; i < num_experts; ++i) {
        const NexusMoeExpertDesc& d = experts[i];
        if (d.layer_id >= cfg->num_layers || d.hidden_dim == 0u || d.inter_dim == 0u || d.total_bytes == 0u) {
            return nullptr;
        }
        if (!is_supported_moe_fmt(d.fmt)) return nullptr;
        if (d.file_offset > fsz || static_cast<uint64_t>(d.total_bytes) > fsz - d.file_offset) {
            return nullptr;
        }
        auto e = std::make_unique<ExpertEntry>();
        e->desc = d;
        e->tid = make_slot_tid(d.layer_id, d.expert_id);
        if (!compute_slice_len(d.gate_rel_off, d.up_rel_off, d.down_rel_off, d.total_bytes, d.total_bytes, e->gate_len) ||
            !compute_slice_len(d.up_rel_off, d.gate_rel_off, d.down_rel_off, d.total_bytes, d.total_bytes, e->up_len) ||
            !compute_slice_len(d.down_rel_off, d.gate_rel_off, d.up_rel_off, d.total_bytes, d.total_bytes, e->down_len)) {
            return nullptr;
        }
        if (hv->tid_to_idx.find(e->tid) != hv->tid_to_idx.end()) {
            return nullptr;
        }
        e->permanently_pinned =
            ((d.flags & NEXUS_MOE_DESC_PIN_SHARED) != 0u) || (d.expert_id == NEXUS_MOE_SHARED_EXPERT_ID);
        uint64_t aligned_b = 0ull;
        if (!align_up_u64_checked(d.total_bytes, kSlabAlign, aligned_b) ||
            aligned_b > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return nullptr;
        }
        if (e->permanently_pinned) {
            if (pinned_total_bytes > std::numeric_limits<uint64_t>::max() - aligned_b) return nullptr;
            pinned_total_bytes += aligned_b;
            if (d.expert_id == NEXUS_MOE_SHARED_EXPERT_ID) {
                hv->shared_entry_idx[d.layer_id] = static_cast<int32_t>(i);
            }
        } else {
            routed_count += 1u;
            max_routed_bytes = std::max<uint64_t>(max_routed_bytes, aligned_b);
            min_routed_bytes = std::min<uint64_t>(min_routed_bytes, aligned_b);
        }
        hv->tid_to_idx[e->tid] = i;
        hv->entries.push_back(std::move(e));
    }

    hv->ram_budget_routed = (cfg->ram_budget_bytes > pinned_total_bytes)
        ? (cfg->ram_budget_bytes - pinned_total_bytes)
        : 0ull;
    const uint32_t win_pct = (cfg->wtinylfu_window_pct >= 1u && cfg->wtinylfu_window_pct <= 90u)
        ? cfg->wtinylfu_window_pct : 10u;

    // Carve contiguous fixed-slot 4 KiB-aligned slab when routed experts are nearly uniform
    if (routed_count > 0u && max_routed_bytes > 0ull && min_routed_bytes != std::numeric_limits<uint64_t>::max() &&
        min_routed_bytes <= std::numeric_limits<uint64_t>::max() / 2ull &&
        max_routed_bytes <= min_routed_bytes * 2ull) {
        const uint64_t max_slots_budget = hv->ram_budget_routed / max_routed_bytes;
        const uint64_t target_slots = std::min<uint64_t>(max_slots_budget, static_cast<uint64_t>(routed_count));
        uint64_t slab_bytes = 0ull;
        if (target_slots > 0ull &&
            mul_u64_checked_moe(target_slots, max_routed_bytes, slab_bytes) &&
            slab_bytes <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            void* mem = nexus::io::aligned_alloc_page(static_cast<size_t>(slab_bytes), static_cast<size_t>(kSlabAlign));
            if (mem) {
                hv->slab_base = static_cast<uint8_t*>(mem);
                hv->slab_slot_bytes = max_routed_bytes;
                hv->slab_num_slots = static_cast<uint32_t>(target_slots);
                hv->use_fixed_slab = true;
                hv->free_slab_slots.reserve(hv->slab_num_slots);
                for (uint32_t s = 0u; s < hv->slab_num_slots; ++s) {
                    hv->free_slab_slots.push_back(hv->slab_num_slots - 1u - s);
                }
                const uint32_t win_slots = std::max<uint32_t>(1u, static_cast<uint32_t>((static_cast<uint64_t>(hv->slab_num_slots) * win_pct) / 100ull));
                hv->window_budget_bytes = static_cast<uint64_t>(win_slots) * max_routed_bytes;
                hv->main_budget_bytes = (hv->slab_num_slots > win_slots)
                    ? static_cast<uint64_t>(hv->slab_num_slots - win_slots) * max_routed_bytes : 0ull;
            }
        }
    }
    if (!hv->use_fixed_slab) {
        hv->window_budget_bytes = (hv->ram_budget_routed * win_pct) / 100ull;
        hv->main_budget_bytes = hv->ram_budget_routed - hv->window_budget_bytes;
    }

    // Eagerly load & lock permanently pinned shared experts
    for (uint32_t i = 0u; i < num_experts; ++i) {
        if (hv->entries[i]->permanently_pinned) {
            if (!hv->load_expert_into_ram(i, hv->sync_file, /*is_prefetch=*/false, /*pin_on_ready=*/false)) {
                return nullptr;
            }
        }
    }

    // Start dedicated io_workers (2..4 default, clamped 1..8)
    const uint32_t n_io = (cfg->io_workers == 0u) ? 2u : std::min<uint32_t>(8u, cfg->io_workers);
    hv->io_threads.reserve(n_io);
    for (uint32_t w = 0u; w < n_io; ++w) {
        hv->io_threads.emplace_back([raw = hv.get()]() { raw->io_worker_loop(); });
    }

    return hv.release();
}

NEXUS_API void nexus_moe_hypervisor_destroy(NexusMoeHypervisor* h) {
    delete h;
}

NEXUS_API int32_t nexus_moe_register_router_f32(
    NexusMoeHypervisor* h,
    uint32_t layer_id,
    const float* w_router_f32,
    const float* ffn_norm_or_null,
    float rms_eps
) {
    if (!h || !w_router_f32 || layer_id >= h->cfg.num_layers || h->cfg.num_experts == 0u) {
        return -1;
    }
    uint32_t hidden = 0u;
    for (const auto& e : h->entries) {
        if (e->desc.layer_id == layer_id) {
            hidden = e->desc.hidden_dim;
            break;
        }
    }
    if (hidden == 0u) return -2;

    uint64_t w_cnt64 = 0ull;
    if (!mul_u64_checked_moe(static_cast<uint64_t>(h->cfg.num_experts), static_cast<uint64_t>(hidden), w_cnt64) ||
        w_cnt64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return -1;
    }
    try {
        std::lock_guard<std::mutex> lk(h->router_mtx);
        RouterState& rs = h->routers[layer_id];
        rs.hidden_dim = hidden;
        rs.rms_eps = (rms_eps > 0.0f) ? rms_eps : 1e-6f;
        const size_t w_cnt = static_cast<size_t>(w_cnt64);
        rs.w_router.assign(w_router_f32, w_router_f32 + w_cnt);
        if (ffn_norm_or_null) {
            rs.ffn_norm.assign(ffn_norm_or_null, ffn_norm_or_null + hidden);
        } else {
            rs.ffn_norm.clear();
        }
        rs.registered = true;
        return 0;
    } catch (...) {
        return -3;
    }
}

NEXUS_API int32_t nexus_moe_prefetch_experts(
    NexusMoeHypervisor* h,
    uint32_t layer_id,
    uint64_t step_id,
    const uint32_t* expert_ids,
    uint32_t count
) {
    if (!h || layer_id >= h->cfg.num_layers) return -1;
    if (count == 0u) return 0;
    if (!expert_ids) return -1;

    uint64_t cur_ep = h->active_step_epoch.load(std::memory_order_acquire);
    while (step_id > cur_ep &&
           !h->active_step_epoch.compare_exchange_weak(cur_ep, step_id, std::memory_order_acq_rel)) {
    }

    int32_t scheduled = 0;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint64_t tid = make_slot_tid(layer_id, expert_ids[i]);
        auto it = h->tid_to_idx.find(tid);
        if (it == h->tid_to_idx.end()) continue;
        h->enqueue_prefetch(it->second, step_id);
        scheduled += 1;
    }
    return scheduled;
}

NEXUS_API int32_t nexus_moe_prefetch_lookahead_f32(
    NexusMoeHypervisor* h,
    uint32_t target_layer,
    uint64_t step_id,
    const float* h_mid_f32,
    uint32_t M,
    uint32_t* out_predicted_ids_or_null,
    uint32_t* out_num_scheduled_or_null
) {
    if (out_num_scheduled_or_null) *out_num_scheduled_or_null = 0u;
    if (!h || !h_mid_f32 || M == 0u || target_layer >= h->cfg.num_layers) return -1;

    try {
        std::vector<float> w_copy;
        std::vector<float> norm_copy;
        uint32_t hidden = 0u;
        float eps = 1e-6f;
        {
            std::lock_guard<std::mutex> lk(h->router_mtx);
            const RouterState& rs = h->routers[target_layer];
            if (!rs.registered || rs.hidden_dim == 0u) return -2;
            hidden = rs.hidden_dim;
            eps = rs.rms_eps;
            w_copy = rs.w_router;
            norm_copy = rs.ffn_norm;
        }

        const uint32_t E = h->cfg.num_experts;
        uint64_t mh64 = 0ull;
        if (!mul_u64_checked_moe(static_cast<uint64_t>(M), static_cast<uint64_t>(hidden), mh64) ||
            mh64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return -1;
        }
        const float* x_in = h_mid_f32;
        std::vector<float> norm_buf;
        if (!norm_copy.empty()) {
            norm_buf.resize(static_cast<size_t>(mh64));
            const int32_t rrc = nexus_rmsnorm_f32(h_mid_f32, norm_copy.data(), M, hidden, eps, norm_buf.data());
            if (rrc == 0) {
                x_in = norm_buf.data();
            } else {
                for (uint32_t m = 0u; m < M; ++m) {
                    const float* row = h_mid_f32 + static_cast<size_t>(m) * hidden;
                    float* dst = norm_buf.data() + static_cast<size_t>(m) * hidden;
                    double ss = 0.0;
                    for (uint32_t d = 0u; d < hidden; ++d) ss += static_cast<double>(row[d]) * row[d];
                    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(hidden)) + eps);
                    for (uint32_t d = 0u; d < hidden; ++d) dst[d] = row[d] * inv * norm_copy[d];
                }
                x_in = norm_buf.data();
            }
        }

        std::vector<float> max_prob(E, 0.0f);
        std::vector<float> logits(E, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            const float* x_row = x_in + static_cast<size_t>(m) * hidden;
            float max_l = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0u; e < E; ++e) {
                const float* w_row = w_copy.data() + static_cast<size_t>(e) * hidden;
                float acc = 0.0f;
                for (uint32_t d = 0u; d < hidden; ++d) acc += x_row[d] * w_row[d];
                logits[e] = acc;
                if (acc > max_l) max_l = acc;
            }
            double sum_exp = 0.0;
            for (uint32_t e = 0u; e < E; ++e) {
                const float ex = std::exp(logits[e] - max_l);
                logits[e] = ex;
                sum_exp += static_cast<double>(ex);
            }
            const float inv_s = (sum_exp > 0.0) ? static_cast<float>(1.0 / sum_exp) : 0.0f;
            for (uint32_t e = 0u; e < E; ++e) {
                const float p = logits[e] * inv_s;
                if (p > max_prob[e]) max_prob[e] = p;
            }
        }

        std::vector<uint32_t> order(E);
        for (uint32_t e = 0u; e < E; ++e) order[e] = e;
        const uint64_t want64 = static_cast<uint64_t>(h->cfg.top_k) + static_cast<uint64_t>(h->cfg.lookahead_extra);
        const uint32_t want = static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(E), want64));
        std::partial_sort(order.begin(), order.begin() + want, order.end(),
                          [&](uint32_t a, uint32_t b) { return max_prob[a] > max_prob[b]; });

        uint64_t cur_ep = h->active_step_epoch.load(std::memory_order_acquire);
        while (step_id > cur_ep &&
               !h->active_step_epoch.compare_exchange_weak(cur_ep, step_id, std::memory_order_acq_rel)) {
        }

        uint32_t sched = 0u;
        const float min_p = h->cfg.lookahead_min_prob;
        for (uint32_t i = 0u; i < want; ++i) {
            const uint32_t eid = order[i];
            if (out_predicted_ids_or_null) out_predicted_ids_or_null[i] = eid;
            if (max_prob[eid] < min_p && i > 0u) continue;
            const uint64_t tid = make_slot_tid(target_layer, eid);
            auto it = h->tid_to_idx.find(tid);
            if (it == h->tid_to_idx.end()) continue;
            bool is_res = false;
            {
                std::lock_guard<std::mutex> lk(h->cache_mtx);
                const ExpertEntry& e = *h->entries[it->second];
                is_res = (e.state == LoadState::Resident || e.state == LoadState::Loading || e.permanently_pinned);
            }
            if (!is_res) {
                h->enqueue_prefetch(it->second, step_id);
                sched += 1u;
            }
        }
        if (out_num_scheduled_or_null) *out_num_scheduled_or_null = sched;
        return 0;
    } catch (...) {
        return -3;
    }
}

NEXUS_API int32_t nexus_moe_forward_layer_f32(
    NexusMoeHypervisor* h,
    uint32_t layer_id,
    uint64_t step_id,
    const float* x_f32,
    uint32_t M,
    const uint32_t* topk_ids,
    const float* topk_weights,
    uint32_t top_k,
    float* out_y_f32
) {
    if (!h || !x_f32 || !topk_ids || !topk_weights || !out_y_f32 || M == 0u || top_k == 0u ||
        layer_id >= h->cfg.num_layers) {
        return -1;
    }

    uint64_t cur_ep = h->active_step_epoch.load(std::memory_order_acquire);
    while (step_id > cur_ep &&
           !h->active_step_epoch.compare_exchange_weak(cur_ep, step_id, std::memory_order_acq_rel)) {
    }

    uint32_t hidden = 0u;
    for (const auto& e : h->entries) {
        if (e->desc.layer_id == layer_id) { hidden = e->desc.hidden_dim; break; }
    }
    if (hidden == 0u) return -2;

    uint64_t mh64 = 0ull, mtk64 = 0ull;
    if (!mul_u64_checked_moe(static_cast<uint64_t>(M), static_cast<uint64_t>(hidden), mh64) ||
        mh64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        !mul_u64_checked_moe(static_cast<uint64_t>(M), static_cast<uint64_t>(top_k), mtk64) ||
        mtk64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return -1;
    }

    try {
    std::memset(out_y_f32, 0, static_cast<size_t>(mh64) * sizeof(float));

    struct Group {
        uint32_t entry_idx = 0u;
        std::vector<uint32_t> tok_ids;
        std::vector<float> weights;
    };
    std::unordered_map<uint32_t, size_t> idx_to_g;
    std::vector<Group> groups;

    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const size_t slot = static_cast<size_t>(m) * top_k + k;
            const uint32_t eid = topk_ids[slot];
            const float w = topk_weights[slot];
            if (eid == NEXUS_MOE_SHARED_EXPERT_ID || w == 0.0f) continue;
            const uint64_t tid = make_slot_tid(layer_id, eid);
            auto it = h->tid_to_idx.find(tid);
            if (it == h->tid_to_idx.end()) return -2;
            const uint32_t e_idx = it->second;
            auto git = idx_to_g.find(e_idx);
            if (git == idx_to_g.end()) {
                idx_to_g[e_idx] = groups.size();
                Group g;
                g.entry_idx = e_idx;
                g.tok_ids.push_back(m);
                g.weights.push_back(w);
                groups.push_back(std::move(g));
            } else {
                groups[git->second].tok_ids.push_back(m);
                groups[git->second].weights.push_back(w);
            }
        }
    }

    std::vector<float> x_sub;
    std::vector<float> y_sub;

    for (const Group& g : groups) {
        ExpertEntry& e = *h->entries[g.entry_idx];
        const uint32_t k_tok = static_cast<uint32_t>(g.tok_ids.size());
        uint64_t kh64 = 0ull;
        if (!mul_u64_checked_moe(static_cast<uint64_t>(k_tok), static_cast<uint64_t>(hidden), kh64) ||
            kh64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return -1;
        }
        x_sub.resize(static_cast<size_t>(kh64));
        y_sub.assign(static_cast<size_t>(kh64), 0.0f);
        for (uint32_t i = 0u; i < k_tok; ++i) {
            std::memcpy(x_sub.data() + static_cast<size_t>(i) * hidden,
                        x_f32 + static_cast<size_t>(g.tok_ids[i]) * hidden,
                        static_cast<size_t>(hidden) * sizeof(float));
        }

        // Check Tier-0 VRAM / Tier-1 RAM hit under lock and pin slot during execution.
        bool hit_vram = false;
        bool hit_ram = false;
        uint8_t* exec_ptr = nullptr;
        bool joined = false;

        {
            std::lock_guard<std::mutex> lk(h->cache_mtx);
            h->sketch.increment(e.tid);
            if (e.vram_resident && h->has_gpu && h->gpu.exec_swiglu_f32) {
                e.pin_refs += 1u;
                e.vram_ref_bit = true;
                e.ref_bit = true;
                hit_vram = true;
                if (e.prefetched_unused) {
                    e.prefetched_unused = false;
                    h->prefetch_hits.fetch_add(1ull, std::memory_order_relaxed);
                }
            } else if (e.state == LoadState::Resident && e.ram_ptr) {
                e.pin_refs += 1u;
                e.ref_bit = true;
                e.ram_accesses += 1u;
                exec_ptr = e.ram_ptr;
                hit_ram = true;
                if (e.prefetched_unused) {
                    e.prefetched_unused = false;
                    h->prefetch_hits.fetch_add(1ull, std::memory_order_relaxed);
                }
                h->maybe_try_vram_upload_locked(g.entry_idx, false);
            }
        }

        int32_t rc = -1;
        if (hit_vram) {
            rc = h->gpu.exec_swiglu_f32(
                h->gpu.gpu_ctx, e.tid, e.desc.fmt,
                e.desc.hidden_dim, e.desc.inter_dim,
                x_sub.data(), k_tok, g.weights.data(), y_sub.data());
            if (rc == 0) {
                h->tier0_vram_hits.fetch_add(1ull, std::memory_order_relaxed);
            } else {
                // Fallback to CPU if GPU hook fails
                std::lock_guard<std::mutex> lk(h->cache_mtx);
                e.pin_refs = (e.pin_refs > 0u) ? (e.pin_refs - 1u) : 0u;
                hit_vram = false;
                if (e.state == LoadState::Resident && e.ram_ptr) {
                    e.pin_refs += 1u;
                    exec_ptr = e.ram_ptr;
                    hit_ram = true;
                }
            }
        }

        if (!hit_vram) {
            if (hit_ram) {
                h->tier1_ram_hits.fetch_add(1ull, std::memory_order_relaxed);
                rc = h->exec_single_cpu_expert(e, exec_ptr, x_sub.data(), k_tok, g.weights.data(), y_sub.data());
            } else {
                // Cold Tier-2 fault (or join in-flight prefetch)
                const bool loaded = h->load_expert_into_ram(
                    g.entry_idx, h->sync_file, /*is_prefetch=*/false, /*pin_on_ready=*/true, &joined);
                if (joined) {
                    h->prefetch_inflight_join.fetch_add(1ull, std::memory_order_relaxed);
                    bool was_pf = false;
                    {
                        std::lock_guard<std::mutex> lk(h->cache_mtx);
                        if (e.prefetched_unused) { e.prefetched_unused = false; was_pf = true; }
                    }
                    if (was_pf) h->prefetch_hits.fetch_add(1ull, std::memory_order_relaxed);
                } else {
                    h->tier2_disk_faults.fetch_add(1ull, std::memory_order_relaxed);
                }
                if (loaded) {
                    {
                        std::lock_guard<std::mutex> lk(h->cache_mtx);
                        exec_ptr = e.ram_ptr;
                    }
                    rc = h->exec_single_cpu_expert(e, exec_ptr, x_sub.data(), k_tok, g.weights.data(), y_sub.data());
                } else {
                    // Emergency uncached temp-buffer read so forward still completes if all slab slots are pinned
                    uint64_t tmp_b = 0ull;
                    if (!align_up_u64_checked(e.desc.total_bytes, kSlabAlign, tmp_b) ||
                        tmp_b > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                        return -3;
                    }
                    uint8_t* tmp_buf = static_cast<uint8_t*>(nexus::io::aligned_alloc_page(static_cast<size_t>(tmp_b), static_cast<size_t>(kSlabAlign)));
                    if (!tmp_buf) return -3;
                    const auto t0 = std::chrono::steady_clock::now();
                    const bool ok_io = h->read_and_verify_expert(h->sync_file, e.desc, tmp_buf);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    h->add_stall_ms(ms);
                    if (!ok_io) {
                        nexus::io::aligned_free_page(tmp_buf);
                        return -3;
                    }
                    rc = h->exec_single_cpu_expert(e, tmp_buf, x_sub.data(), k_tok, g.weights.data(), y_sub.data());
                    nexus::io::aligned_free_page(tmp_buf);
                }
            }
        }

        if (hit_vram || hit_ram || exec_ptr) {
            std::lock_guard<std::mutex> lk(h->cache_mtx);
            e.pin_refs = (e.pin_refs > 0u) ? (e.pin_refs - 1u) : 0u;
        }
        if (rc != 0) return rc;

        for (uint32_t i = 0u; i < k_tok; ++i) {
            const float* src = y_sub.data() + static_cast<size_t>(i) * hidden;
            float* dst = out_y_f32 + static_cast<size_t>(g.tok_ids[i]) * hidden;
            for (uint32_t d = 0u; d < hidden; ++d) dst[d] += src[d];
        }
    }

    // Add permanently pinned shared expert if registered for this layer
    const int32_t s_idx = h->shared_entry_idx[layer_id];
    if (s_idx >= 0) {
        ExpertEntry& se = *h->entries[static_cast<size_t>(s_idx)];
        std::vector<float> ones(M, 1.0f);
        y_sub.assign(static_cast<size_t>(mh64), 0.0f);
        bool se_vram = false;
        uint8_t* se_ptr = nullptr;
        {
            std::lock_guard<std::mutex> lk(h->cache_mtx);
            se_vram = se.vram_resident && h->has_gpu && h->gpu.exec_swiglu_f32;
            se_ptr = se.ram_ptr;
        }
        int32_t rc = -1;
        if (se_vram) {
            rc = h->gpu.exec_swiglu_f32(
                h->gpu.gpu_ctx, se.tid, se.desc.fmt,
                se.desc.hidden_dim, se.desc.inter_dim,
                x_f32, M, ones.data(), y_sub.data());
            if (rc == 0) h->tier0_vram_hits.fetch_add(1ull, std::memory_order_relaxed);
        }
        if (rc != 0) {
            if (!se_ptr) return -3;
            h->tier1_ram_hits.fetch_add(1ull, std::memory_order_relaxed);
            rc = h->exec_single_cpu_expert(se, se_ptr, x_f32, M, ones.data(), y_sub.data());
        }
        if (rc != 0) return rc;
        for (size_t i = 0u; i < static_cast<size_t>(mh64); ++i) out_y_f32[i] += y_sub[i];
    }

    return 0;
    } catch (...) {
        return -3;
    }
}

NEXUS_API void nexus_moe_get_stats(
    const NexusMoeHypervisor* h,
    NexusMoeHypervisorStats* out_stats
) {
    if (!out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (!h) return;
    auto* mut_h = const_cast<NexusMoeHypervisor*>(h);
    out_stats->tier0_vram_hits = h->tier0_vram_hits.load(std::memory_order_relaxed);
    out_stats->tier1_ram_hits = h->tier1_ram_hits.load(std::memory_order_relaxed);
    out_stats->tier2_disk_faults = h->tier2_disk_faults.load(std::memory_order_relaxed);
    out_stats->prefetch_submitted = h->prefetch_submitted.load(std::memory_order_relaxed);
    out_stats->prefetch_hits = h->prefetch_hits.load(std::memory_order_relaxed);
    out_stats->prefetch_inflight_join = h->prefetch_inflight_join.load(std::memory_order_relaxed);
    out_stats->prefetch_cancelled = h->prefetch_cancelled.load(std::memory_order_relaxed);
    out_stats->wtinylfu_rejections = h->wtinylfu_rejections.load(std::memory_order_relaxed);
    out_stats->vram_promotions = h->vram_promotions.load(std::memory_order_relaxed);
    out_stats->disk_bytes_read = h->disk_bytes_read.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mut_h->stall_mtx);
        out_stats->disk_stall_ms = mut_h->disk_stall_ms;
    }
    {
        std::lock_guard<std::mutex> lk(mut_h->cache_mtx);
        out_stats->tier0_bytes_used = mut_h->vram_bytes_used;
        out_stats->tier1_bytes_used = mut_h->pinned_bytes_used + mut_h->window_bytes_used + mut_h->main_bytes_used;
    }
}

} // extern "C"
