#include <algorithm>
#include <cstdint>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
using NexusSrvSock = SOCKET;
static constexpr NexusSrvSock kSrvInvalidSock = INVALID_SOCKET;
static inline void nexus_srv_close_sock(NexusSrvSock s) noexcept { ::closesocket(s); }
static inline void nexus_srv_shutdown_sock(NexusSrvSock s) noexcept { ::shutdown(s, SD_BOTH); }
static inline void nexus_srv_pause() noexcept { _mm_pause(); }
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
static inline void nexus_srv_pause() noexcept { _mm_pause(); }
#elif defined(__aarch64__) || defined(__arm__)
static inline void nexus_srv_pause() noexcept { asm volatile("yield" ::: "memory"); }
#else
static inline void nexus_srv_pause() noexcept {}
#endif
using NexusSrvSock = int;
static constexpr NexusSrvSock kSrvInvalidSock = -1;
static inline void nexus_srv_close_sock(NexusSrvSock s) noexcept { ::close(s); }
static inline void nexus_srv_shutdown_sock(NexusSrvSock s) noexcept { ::shutdown(s, SHUT_RDWR); }
#endif

#include "cloud/nexus_worker_server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "kernels/nexus_bf16_x12_moe_sm89.hpp"
#include "klt3/nexus_bf16_x12.hpp"

namespace nexus::cloud {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline float bf16_u16_to_f32_scalar(uint16_t u) noexcept {
    const uint32_t bits = static_cast<uint32_t>(u) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

bool recv_exact_sock(NexusSrvSock s, void* dst, size_t n) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const size_t want = std::min<size_t>(n - got, 1u << 20);
#ifdef _WIN32
        const int r = ::recv(s, reinterpret_cast<char*>(p + got), static_cast<int>(want), 0);
#else
        const ssize_t r = ::recv(s, p + got, want, 0);
#endif
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool send_exact_sock(NexusSrvSock s, const void* src, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        const size_t want = std::min<size_t>(n - sent, 1u << 20);
#ifdef _WIN32
        const int r = ::send(s, reinterpret_cast<const char*>(p + sent), static_cast<int>(want), 0);
#elif defined(MSG_NOSIGNAL)
        const ssize_t r = ::send(s, p + sent, want, MSG_NOSIGNAL);
#else
        const ssize_t r = ::send(s, p + sent, want, 0);
#endif
        if (r <= 0) return false;
        sent += static_cast<size_t>(r);
    }
    return true;
}

// Persistent spin-wake parallel-for worker pool for ultra-low-latency multi-core BF16-X12 SwiGLU.
class ComputePool {
public:
    void start(uint32_t n_threads) {
        stop();
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        total_threads_ = (n_threads > 0u) ? std::min<uint32_t>(n_threads, 64u) : hw;
        const uint32_t workers = (total_threads_ > 1u) ? (total_threads_ - 1u) : 0u;
        stopping_.store(false, std::memory_order_release);
        epoch_.store(0u, std::memory_order_release);
        threads_.reserve(workers);
        for (uint32_t i = 0; i < workers; ++i) {
            threads_.emplace_back([this, tid = i + 1u]() { worker_loop(tid); });
        }
    }

    void stop() noexcept {
        if (threads_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_.store(true, std::memory_order_release);
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
        threads_.clear();
    }

    ~ComputePool() { stop(); }

    uint32_t num_threads() const noexcept { return total_threads_; }

    template <typename Fn>
    void parallel_for(int count, Fn&& fn) noexcept {
        if (count <= 0) return;
        if (count == 1 || threads_.empty()) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        auto wrapper = [&](int idx) { fn(idx); };
        struct CallThunk {
            decltype(wrapper)* fn_ptr;
            static void invoke(void* ctx, int idx) noexcept {
                (*static_cast<decltype(wrapper)*>(ctx))(idx);
            }
        };
        cur_fn_ = &CallThunk::invoke;
        cur_ctx_ = &wrapper;
        cur_count_.store(count, std::memory_order_release);
        cur_next_.store(0, std::memory_order_release);
        done_workers_.store(0u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        cv_.notify_all();

        // Caller participates as thread 0!
        for (;;) {
            const int i = cur_next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }

        const uint32_t nw = static_cast<uint32_t>(threads_.size());
        while (done_workers_.load(std::memory_order_acquire) < nw) {
            nexus_srv_pause();
        }
        cur_fn_ = nullptr;
        cur_ctx_ = nullptr;
    }

private:
    void worker_loop(uint32_t /*tid*/) noexcept {
        uint64_t seen = 0;
        for (;;) {
            // Brief spin for sub-50us burst wakeup across consecutive layers
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int sp = 0; sp < 4000; ++sp) {
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                    nexus_srv_pause();
                }
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() noexcept {
                    return stopping_.load(std::memory_order_acquire) ||
                           epoch_.load(std::memory_order_acquire) != seen;
                });
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stopping_.load(std::memory_order_acquire)) return;
            seen = cur;

            const auto fn = cur_fn_;
            void* ctx = cur_ctx_;
            const int cnt = cur_count_.load(std::memory_order_acquire);
            if (fn != nullptr && cnt > 0) {
                for (;;) {
                    const int i = cur_next_.fetch_add(1, std::memory_order_relaxed);
                    if (i >= cnt) break;
                    fn(ctx, i);
                }
            }
            done_workers_.fetch_add(1u, std::memory_order_release);
        }
    }

    uint32_t total_threads_ = 1;
    std::vector<std::thread> threads_;
    std::mutex exec_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> epoch_{0};
    void (*cur_fn_)(void*, int) noexcept = nullptr;
    void* cur_ctx_ = nullptr;
    std::atomic<int> cur_count_{0};
    std::atomic<int> cur_next_{0};
    std::atomic<uint32_t> done_workers_{0};
};

}  // namespace

struct Nxc2WorkerServer::Impl {
    Nxc2WorkerConfig cfg{};
    uint32_t simd_level = 0;  // 0=scalar, 1=avx2, 2=avx512
    ComputePool pool;

    // Virtual Cloud RAM Expert Pool (Clock-LRU over aligned contiguous backing arena)
    mutable std::shared_mutex cache_mu;
    uint32_t capacity_slots = 0;
    uint32_t occupied_slots = 0;
    uint32_t clock_hand = 0;
    std::vector<uint8_t> arena;
    std::vector<uint32_t> slot_table;     // [n_layers * n_experts] -> slot_idx or UINT32_MAX
    std::vector<uint32_t> slot_key;       // [capacity_slots] -> flat key or UINT32_MAX
    std::unique_ptr<std::atomic<uint8_t>[]> slot_ref; // [capacity_slots] -> Clock reference bit (0..3)

    // Universal model-agnostic BF16-X12 tensor store (Dense LLMs, Video DiT/UNet, Image, Audio)
    struct UniversalTensorEntry {
        uint32_t rows = 0;
        uint32_t cols = 0;
        std::vector<uint8_t> nx12_blob;
    };
    std::unordered_map<uint64_t, UniversalTensorEntry> universal_tensors;
    size_t universal_bytes_used = 0;

    // Networking & SHM state
    std::atomic<bool> running{false};
    bool wsa_started = false;
    NexusSrvSock listen_sock = kSrvInvalidSock;
    uint16_t bound_port = 0;
    std::thread accept_thread;
    std::mutex client_mu;
    std::vector<NexusSrvSock> client_socks;
    std::vector<std::thread> client_threads;

#ifdef _WIN32
    HANDLE shm_map = nullptr;
    void* shm_view = nullptr;
    HANDLE shm_req_ev = nullptr;
    HANDLE shm_rsp_ev = nullptr;
#else
    int shm_fd = -1;
    std::string shm_posix_name;
    void* shm_view = nullptr;
    size_t shm_size = 0;
#endif
    std::thread shm_thread;

    // Telemetry
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> moe_batches{0};
    std::atomic<uint64_t> experts_computed{0};
    std::atomic<uint64_t> experts_stored{0};
    std::atomic<uint64_t> evictions{0};
    std::atomic<uint64_t> total_compute_us{0};

    uint32_t total_keys() const noexcept { return cfg.n_layers * cfg.n_experts; }

    bool insert_expert_locked(uint16_t layer, uint16_t eid, const uint8_t* raw_nx12, size_t bytes) noexcept {
        if (layer >= cfg.n_layers || eid >= cfg.n_experts || !raw_nx12 || bytes != cfg.expert_slot_bytes ||
            capacity_slots == 0u) {
            return false;
        }
        const uint32_t key = static_cast<uint32_t>(layer) * cfg.n_experts + static_cast<uint32_t>(eid);
        uint32_t slot = slot_table[key];
        if (slot == UINT32_MAX) {
            if (occupied_slots < capacity_slots) {
                slot = occupied_slots++;
            } else {
                // Clock-LRU eviction
                while (true) {
                    const uint32_t cand = clock_hand;
                    clock_hand = (clock_hand + 1u) % capacity_slots;
                    const uint8_t cur_ref = slot_ref[cand].load(std::memory_order_relaxed);
                    if (cur_ref == 0u) {
                        slot = cand;
                        const uint32_t old_key = slot_key[slot];
                        if (old_key < slot_table.size()) {
                            slot_table[old_key] = UINT32_MAX;
                        }
                        evictions.fetch_add(1u, std::memory_order_relaxed);
                        break;
                    }
                    slot_ref[cand].store(static_cast<uint8_t>(cur_ref - 1u), std::memory_order_relaxed);
                }
            }
            slot_table[key] = slot;
            slot_key[slot] = key;
        }
        slot_ref[slot].store(2u, std::memory_order_relaxed);
        std::memcpy(arena.data() + static_cast<size_t>(slot) * cfg.expert_slot_bytes, raw_nx12, bytes);
        experts_stored.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    void fill_caps_and_bitset_locked(std::vector<uint8_t>& out_buf) const {
        const size_t n_keys = static_cast<size_t>(total_keys());
        const size_t bitset_bytes = (n_keys + 7u) / 8u;
        out_buf.assign(sizeof(Nxc2WorkerCaps) + bitset_bytes, 0u);
        Nxc2WorkerCaps caps{};
        caps.n_layers = cfg.n_layers;
        caps.n_experts = cfg.n_experts;
        caps.slot_bytes = static_cast<uint32_t>(cfg.expert_slot_bytes);
        caps.capacity_slots = capacity_slots;
        caps.occupied_slots = occupied_slots;
        caps.cpu_threads = pool.num_threads();
        caps.simd_level = simd_level;
        caps.flags = 0u;
        std::memcpy(out_buf.data(), &caps, sizeof(caps));
        uint8_t* bits = out_buf.data() + sizeof(caps);
        for (size_t k = 0; k < n_keys; ++k) {
            if (slot_table[k] != UINT32_MAX) {
                bits[k >> 3u] |= static_cast<uint8_t>(1u << (k & 7u));
            }
        }
    }

    void run_expert_gate_up(const uint8_t* gate_p, const uint8_t* up_p,
                            const float* const* x_ptrs, float* const* inter_ptrs,
                            int n_toks, int H, int ffn_begin, int ffn_end) const noexcept {
#if defined(NEXUS_ENABLE_AVX512_KERNELS)
        if (simd_level >= 2u) {
            kernels::nexus_x12_expert_gate_up_swiglu_batch_avx512(
                gate_p, up_p, x_ptrs, inter_ptrs, n_toks, H, ffn_begin, ffn_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVX2_KERNELS) || defined(_WIN32)
        if (simd_level >= 1u) {
            kernels::nexus_x12_expert_gate_up_swiglu_batch_avx2(
                gate_p, up_p, x_ptrs, inter_ptrs, n_toks, H, ffn_begin, ffn_end);
            return;
        }
#endif
        kernels::nexus_x12_expert_gate_up_swiglu_batch_scalar(
            gate_p, up_p, x_ptrs, inter_ptrs, n_toks, H, ffn_begin, ffn_end);
    }

    void run_expert_down(const uint8_t* down_p, const float* const* inter_ptrs,
                         const float* w_ptrs, float* const* y_ptrs,
                         int n_toks, int ffn, int h_begin, int h_end, bool overwrite) const noexcept {
#if defined(NEXUS_ENABLE_AVX512_KERNELS)
        if (simd_level >= 2u) {
            kernels::nexus_x12_expert_down_batch_avx512(
                down_p, inter_ptrs, w_ptrs, y_ptrs, n_toks, ffn, h_begin, h_end, overwrite);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVX2_KERNELS) || defined(_WIN32)
        if (simd_level >= 1u) {
            kernels::nexus_x12_expert_down_batch_avx2(
                down_p, inter_ptrs, w_ptrs, y_ptrs, n_toks, ffn, h_begin, h_end, overwrite);
            return;
        }
#endif
        kernels::nexus_x12_expert_down_batch_scalar(
            down_p, inter_ptrs, w_ptrs, y_ptrs, n_toks, ffn, h_begin, h_end, overwrite);
    }

    void handle_packet(const Nxc2Header& req,
                       const uint8_t* req_payload,
                       Nxc2Header& rsp,
                       std::vector<uint8_t>& rsp_payload) {
        requests_total.fetch_add(1u, std::memory_order_relaxed);
        rsp = Nxc2Header{};
        rsp.magic = kNxc2MagicRsp;
        rsp.version = kNxc2Version;
        rsp.op = req.op;
        rsp.req_id = req.req_id;
        rsp.layer_id = req.layer_id;
        rsp.expert_id = req.expert_id;
        rsp.m_tokens = req.m_tokens;
        rsp.hidden_dim = req.hidden_dim;
        rsp.ffn_dim = req.ffn_dim;
        rsp.status = static_cast<uint16_t>(Nxc2Status::Ok);
        rsp_payload.clear();

        const auto op = static_cast<Nxc2Op>(req.op);
        if (op == Nxc2Op::Ping || op == Nxc2Op::StatusBitset) {
            std::shared_lock<std::shared_mutex> lk(cache_mu);
            fill_caps_and_bitset_locked(rsp_payload);
            rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
            return;
        }

        if (op == Nxc2Op::ExpertPut) {
            if (req.payload_bytes != cfg.expert_slot_bytes || req_payload == nullptr) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }
            bool ok = false;
            {
                std::unique_lock<std::shared_mutex> lk(cache_mu);
                ok = insert_expert_locked(static_cast<uint16_t>(req.layer_id),
                                          static_cast<uint16_t>(req.expert_id),
                                          req_payload, req.payload_bytes);
                rsp.aux_u64 = occupied_slots;
            }
            if (!ok) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            }
            return;
        }

        if (op == Nxc2Op::MoeBatch) {
            const auto t0 = SteadyClock::now();
            const uint32_t M = req.m_tokens;
            const uint32_t H = req.hidden_dim;
            const uint32_t F = req.ffn_dim;
            const uint32_t R = req.n_routes;
            const size_t routes_bytes = static_cast<size_t>(R) * sizeof(Nxc2Route);
            const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(uint16_t);
            if (M == 0u || H != cfg.hidden_dim || F != cfg.ffn_dim || R == 0u ||
                req.layer_id >= cfg.n_layers || req.payload_bytes != routes_bytes + x_bytes ||
                req_payload == nullptr) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }

            const auto* routes = reinterpret_cast<const Nxc2Route*>(req_payload);
            const auto* x_bf16 = reinterpret_cast<const uint16_t*>(req_payload + routes_bytes);

            // Convert BF16 wire activations -> exact FP32 (lossless bit shift << 16)
            std::vector<float> x_f32(static_cast<size_t>(M) * static_cast<size_t>(H));
            for (size_t i = 0; i < x_f32.size(); ++i) {
                x_f32[i] = bf16_u16_to_f32_scalar(x_bf16[i]);
            }

            // Group routes by unique expert_id (ascending order for deterministic FP32 reduction!)
            struct ExpGroup {
                uint16_t eid = 0;
                const uint8_t* blob = nullptr;
                std::vector<uint16_t> tok_slots;
                std::vector<float> weights;
            };
            std::vector<ExpGroup> groups;
            std::vector<uint16_t> missing_eids;

            std::shared_lock<std::shared_mutex> rlk(cache_mu);
            std::vector<int32_t> eid_to_grp(cfg.n_experts, -1);
            for (uint32_t r = 0; r < R; ++r) {
                const uint16_t tslot = routes[r].tok_slot;
                const uint16_t eid = routes[r].expert_id;
                if (tslot >= M || eid >= cfg.n_experts) {
                    rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                    return;
                }
                int32_t gi = eid_to_grp[eid];
                if (gi < 0) {
                    const uint32_t key = req.layer_id * cfg.n_experts + static_cast<uint32_t>(eid);
                    const uint32_t slot = slot_table[key];
                    if (slot == UINT32_MAX) {
                        eid_to_grp[eid] = -2;
                        missing_eids.push_back(eid);
                        continue;
                    }
                    // Refresh Clock-LRU recency bit (atomic relaxed write under shared_lock)
                    slot_ref[slot].store(3u, std::memory_order_relaxed);
                    gi = static_cast<int32_t>(groups.size());
                    eid_to_grp[eid] = gi;
                    ExpGroup g{};
                    g.eid = eid;
                    g.blob = arena.data() + static_cast<size_t>(slot) * cfg.expert_slot_bytes;
                    groups.push_back(std::move(g));
                } else if (gi == -2) {
                    continue;
                }
                groups[static_cast<size_t>(gi)].tok_slots.push_back(tslot);
                groups[static_cast<size_t>(gi)].weights.push_back(routes[r].weight);
            }

            if (!missing_eids.empty()) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::MissingShard);
                rsp.n_routes = static_cast<uint32_t>(missing_eids.size());
                rsp_payload.resize(missing_eids.size() * sizeof(uint16_t));
                std::memcpy(rsp_payload.data(), missing_eids.data(), rsp_payload.size());
                rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
                return;
            }

            // Compute each group into its own disjoint output slice -> parallel across experts,
            // then deterministic ascending-eid reduction into rsp_payload FP32 [M, H]!
            const size_t n_grp = groups.size();
            std::vector<std::vector<float>> grp_y(n_grp);
            for (size_t g = 0; g < n_grp; ++g) {
                grp_y[g].assign(groups[g].tok_slots.size() * static_cast<size_t>(H), 0.0f);
            }

            if (n_grp >= static_cast<size_t>(pool.num_threads()) || pool.num_threads() == 1u) {
                // Expert-level parallelism (zero false sharing, zero barriers per expert!)
                pool.parallel_for(static_cast<int>(n_grp), [&](int gi_i) {
                    const auto& g = groups[static_cast<size_t>(gi_i)];
                    const int nt = static_cast<int>(g.tok_slots.size());
                    const auto ptrs = klt3::make_coalesced_nexus_x12_expert(g.blob, static_cast<int>(H), static_cast<int>(F));
                    std::vector<const float*> x_ptrs(static_cast<size_t>(nt));
                    std::vector<float> inter(static_cast<size_t>(nt) * static_cast<size_t>(F));
                    std::vector<float*> inter_ptrs(static_cast<size_t>(nt));
                    std::vector<float*> y_ptrs(static_cast<size_t>(nt));
                    for (int k = 0; k < nt; ++k) {
                        x_ptrs[static_cast<size_t>(k)] = x_f32.data() + static_cast<size_t>(g.tok_slots[static_cast<size_t>(k)]) * H;
                        inter_ptrs[static_cast<size_t>(k)] = inter.data() + static_cast<size_t>(k) * F;
                        y_ptrs[static_cast<size_t>(k)] = grp_y[static_cast<size_t>(gi_i)].data() + static_cast<size_t>(k) * H;
                    }
                    run_expert_gate_up(ptrs.gate, ptrs.up, x_ptrs.data(), inter_ptrs.data(), nt, static_cast<int>(H), 0, static_cast<int>(F));
                    run_expert_down(ptrs.down, inter_ptrs.data(), g.weights.data(), y_ptrs.data(), nt, static_cast<int>(F), 0, static_cast<int>(H), true);
                });
            } else {
                // Row-tiled parallelism across ALL CPU cores even when a worker only has 1..3 experts!
                const int n_tiles_ffn = std::max<int>(1, static_cast<int>(pool.num_threads()) * 2);
                const int n_tiles_h = std::max<int>(1, static_cast<int>(pool.num_threads()) * 2);
                const int ffn_step = (static_cast<int>(F) + n_tiles_ffn - 1) / n_tiles_ffn;
                const int h_step = (static_cast<int>(H) + n_tiles_h - 1) / n_tiles_h;
                for (size_t gi = 0; gi < n_grp; ++gi) {
                    const auto& g = groups[gi];
                    const int nt = static_cast<int>(g.tok_slots.size());
                    const auto ptrs = klt3::make_coalesced_nexus_x12_expert(g.blob, static_cast<int>(H), static_cast<int>(F));
                    std::vector<const float*> x_ptrs(static_cast<size_t>(nt));
                    std::vector<float> inter(static_cast<size_t>(nt) * static_cast<size_t>(F));
                    std::vector<float*> inter_ptrs(static_cast<size_t>(nt));
                    std::vector<float*> y_ptrs(static_cast<size_t>(nt));
                    for (int k = 0; k < nt; ++k) {
                        x_ptrs[static_cast<size_t>(k)] = x_f32.data() + static_cast<size_t>(g.tok_slots[static_cast<size_t>(k)]) * H;
                        inter_ptrs[static_cast<size_t>(k)] = inter.data() + static_cast<size_t>(k) * F;
                        y_ptrs[static_cast<size_t>(k)] = grp_y[gi].data() + static_cast<size_t>(k) * H;
                    }
                    pool.parallel_for(n_tiles_ffn, [&](int ti) {
                        const int fb = ti * ffn_step;
                        const int fe = std::min<int>(static_cast<int>(F), fb + ffn_step);
                        if (fb < fe) {
                            run_expert_gate_up(ptrs.gate, ptrs.up, x_ptrs.data(), inter_ptrs.data(), nt, static_cast<int>(H), fb, fe);
                        }
                    });
                    pool.parallel_for(n_tiles_h, [&](int ti) {
                        const int hb = ti * h_step;
                        const int he = std::min<int>(static_cast<int>(H), hb + h_step);
                        if (hb < he) {
                            run_expert_down(ptrs.down, inter_ptrs.data(), g.weights.data(), y_ptrs.data(), nt, static_cast<int>(F), hb, he, true);
                        }
                    });
                }
            }

            // Deterministic reduction into FP32 output buffer [M, H]
            rsp_payload.assign(static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float), 0u);
            auto* out_f32 = reinterpret_cast<float*>(rsp_payload.data());
            for (size_t gi = 0; gi < n_grp; ++gi) {
                const auto& g = groups[gi];
                for (size_t k = 0; k < g.tok_slots.size(); ++k) {
                    const float* src = grp_y[gi].data() + k * H;
                    float* dst = out_f32 + static_cast<size_t>(g.tok_slots[k]) * H;
                    for (uint32_t d = 0; d < H; ++d) {
                        dst[d] += src[d];
                    }
                }
            }
            const double comp_ms =
                std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
            rsp.compute_ms = static_cast<float>(comp_ms);
            rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
            moe_batches.fetch_add(1u, std::memory_order_relaxed);
            experts_computed.fetch_add(static_cast<uint64_t>(n_grp), std::memory_order_relaxed);
            total_compute_us.fetch_add(static_cast<uint64_t>(comp_ms * 1000.0), std::memory_order_relaxed);
            return;
        }

        if (op == Nxc2Op::TensorPut) {
            const uint64_t tid = req.aux_u64;
            const uint32_t rows = req.ffn_dim;
            const uint32_t cols = req.hidden_dim;
            if (tid == 0u || rows == 0u || cols == 0u || (cols % 32u) != 0u ||
                req.payload_bytes == 0u || req_payload == nullptr ||
                !klt3::nexus_x12_validate_header(req_payload, req.payload_bytes)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }
            std::unique_lock<std::shared_mutex> lk(cache_mu);
            auto it = universal_tensors.find(tid);
            if (it != universal_tensors.end()) {
                universal_bytes_used -= it->second.nx12_blob.size();
            }
            UniversalTensorEntry entry{};
            entry.rows = rows;
            entry.cols = cols;
            entry.nx12_blob.assign(req_payload, req_payload + req.payload_bytes);
            universal_bytes_used += entry.nx12_blob.size();
            universal_tensors[tid] = std::move(entry);
            rsp.aux_u64 = universal_tensors.size();
            experts_stored.fetch_add(1u, std::memory_order_relaxed);
            return;
        }

        if (op == Nxc2Op::DenseLinear) {
            const auto t0 = SteadyClock::now();
            const uint64_t tid = req.aux_u64;
            const uint32_t M = req.m_tokens;
            const uint32_t K = req.hidden_dim;
            const uint32_t N = req.ffn_dim;
            const size_t x_bf16_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
            const size_t x_f32_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
            const bool is_f32 = (req.payload_bytes == x_f32_bytes);
            const bool is_bf16 = (req.payload_bytes == x_bf16_bytes);
            if (tid == 0u || M == 0u || K == 0u || N == 0u || (K % 32u) != 0u ||
                (!is_f32 && !is_bf16) || req_payload == nullptr) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }
            std::shared_lock<std::shared_mutex> rlk(cache_mu);
            auto it = universal_tensors.find(tid);
            if (it == universal_tensors.end() || it->second.rows != N || it->second.cols != K) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::MissingShard);
                return;
            }
            const uint8_t* blob = it->second.nx12_blob.data();
            std::vector<float> x_tmp;
            const float* x_f32_ptr = nullptr;
            if (is_f32) {
                x_f32_ptr = reinterpret_cast<const float*>(req_payload);
            } else {
                const auto* x_bf16 = reinterpret_cast<const uint16_t*>(req_payload);
                x_tmp.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
                for (size_t i = 0; i < x_tmp.size(); ++i) {
                    x_tmp[i] = bf16_u16_to_f32_scalar(x_bf16[i]);
                }
                x_f32_ptr = x_tmp.data();
            }
            rsp_payload.assign(static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float), 0u);
            auto* y_f32 = reinterpret_cast<float*>(rsp_payload.data());

            std::vector<const float*> x_ptrs(M);
            std::vector<float*> y_ptrs(M);
            std::vector<float> ones(M, 1.0f);
            for (uint32_t t = 0; t < M; ++t) {
                x_ptrs[t] = x_f32_ptr + static_cast<size_t>(t) * K;
                y_ptrs[t] = y_f32 + static_cast<size_t>(t) * N;
            }
            const int n_tiles = std::max<int>(1, static_cast<int>(pool.num_threads()) * 2);
            const int r_step = (static_cast<int>(N) + n_tiles - 1) / n_tiles;
            pool.parallel_for(n_tiles, [&](int ti) {
                const int rb = ti * r_step;
                const int re = std::min<int>(static_cast<int>(N), rb + r_step);
                if (rb < re) {
                    // Reuse bit-exact BF16-X12 down-projection kernel with weight=1.0 -> exact Y = X @ W^T!
                    run_expert_down(blob, x_ptrs.data(), ones.data(), y_ptrs.data(),
                                    static_cast<int>(M), static_cast<int>(K), rb, re, true);
                }
            });
            const double comp_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
            rsp.compute_ms = static_cast<float>(comp_ms);
            rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
            moe_batches.fetch_add(1u, std::memory_order_relaxed);
            experts_computed.fetch_add(1u, std::memory_order_relaxed);
            total_compute_us.fetch_add(static_cast<uint64_t>(comp_ms * 1000.0), std::memory_order_relaxed);
            return;
        }

        if (op == Nxc2Op::Shutdown) {
            running.store(false, std::memory_order_release);
            return;
        }

        rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
    }

    void handle_tcp_client(NexusSrvSock s) {
        const int one = 1;
        ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
        const int buf_sz = 4 * 1024 * 1024;
        ::setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf_sz), sizeof(buf_sz));
        ::setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf_sz), sizeof(buf_sz));

        std::vector<uint8_t> req_buf;
        std::vector<uint8_t> rsp_buf;
        while (running.load(std::memory_order_acquire)) {
            Nxc2Header req{};
            if (!recv_exact_sock(s, &req, sizeof(req))) break;
            if (req.magic != kNxc2MagicReq || req.version != kNxc2Version ||
                req.payload_bytes > 128u * 1024u * 1024u) {
                break;
            }
            req_buf.resize(req.payload_bytes);
            if (req.payload_bytes > 0u && !recv_exact_sock(s, req_buf.data(), req.payload_bytes)) {
                break;
            }
            Nxc2Header rsp{};
            handle_packet(req, req_buf.empty() ? nullptr : req_buf.data(), rsp, rsp_buf);
            if (!send_exact_sock(s, &rsp, sizeof(rsp))) break;
            if (!rsp_buf.empty() && !send_exact_sock(s, rsp_buf.data(), rsp_buf.size())) break;
        }
        nexus_srv_close_sock(s);
    }

    void accept_loop() {
        while (running.load(std::memory_order_acquire)) {
            sockaddr_in peer{};
#ifdef _WIN32
            int peer_len = sizeof(peer);
#else
            socklen_t peer_len = sizeof(peer);
#endif
            NexusSrvSock cs = ::accept(listen_sock, reinterpret_cast<sockaddr*>(&peer), &peer_len);
            if (cs == kSrvInvalidSock) {
                if (!running.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            std::lock_guard<std::mutex> lk(client_mu);
            client_socks.push_back(cs);
            client_threads.emplace_back([this, cs]() { handle_tcp_client(cs); });
        }
    }

    void shm_loop() {
        auto* ctrl = static_cast<Nxc2ShmControl*>(shm_view);
        auto* req_data = static_cast<uint8_t*>(shm_view) + sizeof(Nxc2ShmControl);
        auto* rsp_data = req_data + kNxc2ShmMaxPayloadBytes;
        ctrl->worker_alive.store(1u, std::memory_order_release);

        std::vector<uint8_t> rsp_buf;
        uint32_t last_seq = ctrl->req_seq.load(std::memory_order_acquire);
        while (running.load(std::memory_order_acquire)) {
            uint32_t cur = ctrl->req_seq.load(std::memory_order_acquire);
            if (cur == last_seq) {
                for (int sp = 0; sp < 4000; ++sp) {
                    cur = ctrl->req_seq.load(std::memory_order_acquire);
                    if (cur != last_seq || !running.load(std::memory_order_acquire)) break;
                    nexus_srv_pause();
                }
            }
            if (!running.load(std::memory_order_acquire)) break;
            if (cur == last_seq) {
#ifdef _WIN32
                WaitForSingleObject(shm_req_ev, 50);
#else
                std::this_thread::sleep_for(std::chrono::microseconds(100));
#endif
                continue;
            }
            last_seq = cur;
            Nxc2Header req = ctrl->req_hdr;
            Nxc2Header rsp{};
            if (req.magic != kNxc2MagicReq || req.version != kNxc2Version ||
                req.payload_bytes > kNxc2ShmMaxPayloadBytes) {
                rsp.magic = kNxc2MagicRsp;
                rsp.version = kNxc2Version;
                rsp.req_id = req.req_id;
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                rsp_buf.clear();
            } else {
                handle_packet(req, (req.payload_bytes > 0u) ? req_data : nullptr, rsp, rsp_buf);
                if (rsp_buf.size() > kNxc2ShmMaxPayloadBytes) {
                    rsp.status = static_cast<uint16_t>(Nxc2Status::InternalErr);
                    rsp.payload_bytes = 0u;
                    rsp_buf.clear();
                } else if (!rsp_buf.empty()) {
                    std::memcpy(rsp_data, rsp_buf.data(), rsp_buf.size());
                }
            }
            ctrl->rsp_hdr = rsp;
            ctrl->rsp_seq.store(cur, std::memory_order_release);
#ifdef _WIN32
            SetEvent(shm_rsp_ev);
#endif
        }
        ctrl->worker_alive.store(0u, std::memory_order_release);
    }
};

Nxc2WorkerServer::Nxc2WorkerServer() : impl_(std::make_unique<Impl>()) {}
Nxc2WorkerServer::~Nxc2WorkerServer() { stop(); }

bool Nxc2WorkerServer::start(const Nxc2WorkerConfig& cfg, std::string* err_out) {
    stop();
    impl_->cfg = cfg;
    if (cfg.n_layers == 0u || cfg.n_experts == 0u || cfg.expert_slot_bytes == 0u) {
        if (err_out) *err_out = "Nxc2WorkerServer: invalid model geometry";
        return false;
    }

    if (kernels::cpu_supports_avx512_nexus()) {
        impl_->simd_level = 2u;
    } else if (kernels::cpu_supports_avx2_fma()) {
        impl_->simd_level = 1u;
    } else {
        impl_->simd_level = 0u;
    }

    const size_t max_possible = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.n_experts);
    const size_t fit_slots = cfg.ram_budget_bytes / cfg.expert_slot_bytes;
    impl_->capacity_slots = static_cast<uint32_t>(std::min<size_t>(max_possible, std::max<size_t>(1u, fit_slots)));
    impl_->occupied_slots = 0u;
    impl_->clock_hand = 0u;

    try {
        impl_->arena.resize(static_cast<size_t>(impl_->capacity_slots) * cfg.expert_slot_bytes);
        impl_->slot_table.assign(max_possible, UINT32_MAX);
        impl_->slot_key.assign(impl_->capacity_slots, UINT32_MAX);
        impl_->slot_ref = std::make_unique<std::atomic<uint8_t>[]>(impl_->capacity_slots);
        for (uint32_t i = 0; i < impl_->capacity_slots; ++i) {
            impl_->slot_ref[i].store(0u, std::memory_order_relaxed);
        }
    } catch (const std::exception& e) {
        if (err_out) *err_out = std::string("Nxc2WorkerServer RAM arena alloc failed: ") + e.what();
        return false;
    }

    impl_->pool.start(cfg.compute_threads);
    impl_->running.store(true, std::memory_order_release);

    // Optional TCP listener
    if (cfg.tcp_port > 0u || cfg.tcp_ephemeral) {
#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            if (err_out) *err_out = "WSAStartup failed";
            stop();
            return false;
        }
        impl_->wsa_started = true;
#endif
        impl_->listen_sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (impl_->listen_sock == kSrvInvalidSock) {
            if (err_out) *err_out = "socket() failed";
            stop();
            return false;
        }
        const int reuse = 1;
        ::setsockopt(impl_->listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg.tcp_port);
        if (cfg.bind_host.empty() || cfg.bind_host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else {
            inet_pton(AF_INET, cfg.bind_host.c_str(), &addr.sin_addr);
        }
        if (::bind(impl_->listen_sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(impl_->listen_sock, 16) != 0) {
            if (err_out) *err_out = "bind()/listen() failed on port " + std::to_string(cfg.tcp_port);
            stop();
            return false;
        }
        sockaddr_in bound{};
#ifdef _WIN32
        int blen = sizeof(bound);
#else
        socklen_t blen = sizeof(bound);
#endif
        if (::getsockname(impl_->listen_sock, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            impl_->bound_port = ntohs(bound.sin_port);
        } else {
            impl_->bound_port = cfg.tcp_port;
        }
        impl_->accept_thread = std::thread([this]() { impl_->accept_loop(); });
    }

    // Optional Shared-Memory zero-copy mailbox
    if (!cfg.shm_name.empty()) {
        const size_t total_shm = sizeof(Nxc2ShmControl) + 2ull * kNxc2ShmMaxPayloadBytes;
#ifdef _WIN32
        const std::string map_name = "Local\\NexusCloudShm_" + cfg.shm_name;
        const std::string ev_req_name = "Local\\NexusCloudReq_" + cfg.shm_name;
        const std::string ev_rsp_name = "Local\\NexusCloudRsp_" + cfg.shm_name;
        impl_->shm_map = CreateFileMappingA(
            INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
            static_cast<DWORD>(total_shm >> 32u),
            static_cast<DWORD>(total_shm & 0xFFFFFFFFu),
            map_name.c_str());
        if (!impl_->shm_map) {
            if (err_out) *err_out = "CreateFileMappingA failed for " + map_name;
            stop();
            return false;
        }
        impl_->shm_view = MapViewOfFile(impl_->shm_map, FILE_MAP_ALL_ACCESS, 0, 0, total_shm);
        if (!impl_->shm_view) {
            if (err_out) *err_out = "MapViewOfFile failed for " + map_name;
            stop();
            return false;
        }
        std::memset(impl_->shm_view, 0, sizeof(Nxc2ShmControl));
        auto* ctrl = new (impl_->shm_view) Nxc2ShmControl();
        ctrl->magic = kNxc2ShmMagic;
        ctrl->version = kNxc2Version;
        ctrl->max_payload_bytes = kNxc2ShmMaxPayloadBytes;
        ctrl->worker_alive.store(1u, std::memory_order_release);
        impl_->shm_req_ev = CreateEventA(nullptr, FALSE, FALSE, ev_req_name.c_str());
        impl_->shm_rsp_ev = CreateEventA(nullptr, FALSE, FALSE, ev_rsp_name.c_str());
        if (!impl_->shm_req_ev || !impl_->shm_rsp_ev) {
            if (err_out) *err_out = "CreateEventA failed for SHM " + cfg.shm_name;
            stop();
            return false;
        }
#else
        const std::string map_name = "/nexus_shm_" + cfg.shm_name;
        impl_->shm_fd = ::shm_open(map_name.c_str(), O_CREAT | O_RDWR, 0600);
        if (impl_->shm_fd < 0) {
            if (err_out) *err_out = "shm_open failed for " + map_name;
            stop();
            return false;
        }
        impl_->shm_posix_name = map_name;
        if (::ftruncate(impl_->shm_fd, static_cast<off_t>(total_shm)) != 0) {
            if (err_out) *err_out = "ftruncate failed for " + map_name;
            stop();
            return false;
        }
        void* view = ::mmap(nullptr, total_shm, PROT_READ | PROT_WRITE, MAP_SHARED, impl_->shm_fd, 0);
        if (view == MAP_FAILED) {
            if (err_out) *err_out = "mmap failed for " + map_name;
            stop();
            return false;
        }
        impl_->shm_view = view;
        impl_->shm_size = total_shm;
        std::memset(impl_->shm_view, 0, sizeof(Nxc2ShmControl));
        auto* ctrl = new (impl_->shm_view) Nxc2ShmControl();
        ctrl->magic = kNxc2ShmMagic;
        ctrl->version = kNxc2Version;
        ctrl->max_payload_bytes = kNxc2ShmMaxPayloadBytes;
        ctrl->worker_alive.store(1u, std::memory_order_release);
#endif
        impl_->shm_thread = std::thread([this]() { impl_->shm_loop(); });
    }

    return true;
}

void Nxc2WorkerServer::stop() noexcept {
    impl_->running.store(false, std::memory_order_release);
    if (impl_->listen_sock != kSrvInvalidSock) {
        nexus_srv_close_sock(impl_->listen_sock);
        impl_->listen_sock = kSrvInvalidSock;
    }
    if (impl_->accept_thread.joinable()) {
        impl_->accept_thread.join();
    }
    {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(impl_->client_mu);
            for (NexusSrvSock cs : impl_->client_socks) {
                if (cs != kSrvInvalidSock) {
                    nexus_srv_shutdown_sock(cs);
                    nexus_srv_close_sock(cs);
                }
            }
            impl_->client_socks.clear();
            to_join.swap(impl_->client_threads);
        }
        for (auto& t : to_join) {
            if (t.joinable()) t.join();
        }
    }
#ifdef _WIN32
    if (impl_->shm_req_ev) {
        SetEvent(impl_->shm_req_ev);
    }
#endif
    if (impl_->shm_thread.joinable()) {
        impl_->shm_thread.join();
    }
#ifdef _WIN32
    if (impl_->shm_view) {
        UnmapViewOfFile(impl_->shm_view);
        impl_->shm_view = nullptr;
    }
    if (impl_->shm_map) {
        CloseHandle(impl_->shm_map);
        impl_->shm_map = nullptr;
    }
    if (impl_->shm_req_ev) {
        CloseHandle(impl_->shm_req_ev);
        impl_->shm_req_ev = nullptr;
    }
    if (impl_->shm_rsp_ev) {
        CloseHandle(impl_->shm_rsp_ev);
        impl_->shm_rsp_ev = nullptr;
    }
#else
    if (impl_->shm_view) {
        ::munmap(impl_->shm_view, impl_->shm_size);
        impl_->shm_view = nullptr;
        impl_->shm_size = 0;
    }
    if (impl_->shm_fd >= 0) {
        ::close(impl_->shm_fd);
        impl_->shm_fd = -1;
    }
    if (!impl_->shm_posix_name.empty()) {
        ::shm_unlink(impl_->shm_posix_name.c_str());
        impl_->shm_posix_name.clear();
    }
#endif
    impl_->pool.stop();
#ifdef _WIN32
    if (impl_->wsa_started) {
        WSACleanup();
        impl_->wsa_started = false;
    }
#endif
}

bool Nxc2WorkerServer::is_running() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

bool Nxc2WorkerServer::preload_expert(uint16_t layer, uint16_t eid, const uint8_t* raw_nx12, size_t bytes) noexcept {
    std::unique_lock<std::shared_mutex> lk(impl_->cache_mu);
    return impl_->insert_expert_locked(layer, eid, raw_nx12, bytes);
}

Nxc2WorkerRuntimeStats Nxc2WorkerServer::stats() const noexcept {
    Nxc2WorkerRuntimeStats st{};
    st.bound_tcp_port = impl_->bound_port;
    st.capacity_slots = impl_->capacity_slots;
    {
        std::shared_lock<std::shared_mutex> lk(impl_->cache_mu);
        st.occupied_slots = impl_->occupied_slots;
    }
    st.simd_level = impl_->simd_level;
    st.requests_total = impl_->requests_total.load(std::memory_order_relaxed);
    st.moe_batches = impl_->moe_batches.load(std::memory_order_relaxed);
    st.experts_computed = impl_->experts_computed.load(std::memory_order_relaxed);
    st.experts_stored = impl_->experts_stored.load(std::memory_order_relaxed);
    st.evictions = impl_->evictions.load(std::memory_order_relaxed);
    st.total_compute_ms = static_cast<double>(impl_->total_compute_us.load(std::memory_order_relaxed)) / 1000.0;
    return st;
}

}  // namespace nexus::cloud
