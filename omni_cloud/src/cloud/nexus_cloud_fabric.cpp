#include <algorithm>
#include <array>
#include <cstdint>

#include "cloud/nexus_sock_util.hpp"
#include "cloud/nexus_cloud_fabric.hpp"
#include "cloud/nexus_worker_server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#ifdef _MSC_VER
#pragma comment(lib, "Synchronization.lib")
#endif
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#endif
#endif

#include "kernels/nexus_bf16_x12_moe_sm89.hpp"
#include "klt3/crc32_sha256.hpp"
#include "klt3/nexus_bf16_x12.hpp"

namespace nexus::cloud {

namespace {

using SteadyClock = std::chrono::steady_clock;

#ifdef _WIN32
inline void cf_futex_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected, uint32_t timeout_ms) noexcept {
    uint32_t cmp = expected;
    const DWORD ms = (timeout_ms == 0u) ? 1u : timeout_ms;
    WaitOnAddress(addr, &cmp, sizeof(uint32_t), ms);
}
inline void cf_futex_wake_one_u32(std::atomic<uint32_t>* addr) noexcept {
    WakeByAddressSingle(addr);
}
inline void cf_futex_wake_all_u32(std::atomic<uint32_t>* addr) noexcept {
    WakeByAddressAll(addr);
}
#elif defined(__linux__)
inline void cf_futex_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected, uint32_t timeout_ms) noexcept {
    struct timespec ts{};
    ts.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
    ts.tv_nsec = static_cast<long>((timeout_ms % 1000u) * 1000000u);
    ::syscall(SYS_futex, static_cast<void*>(addr), FUTEX_WAIT_PRIVATE, expected, &ts, nullptr, 0);
}
inline void cf_futex_wake_one_u32(std::atomic<uint32_t>* addr) noexcept {
    ::syscall(SYS_futex, static_cast<void*>(addr), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
}
inline void cf_futex_wake_all_u32(std::atomic<uint32_t>* addr) noexcept {
    ::syscall(SYS_futex, static_cast<void*>(addr), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
}
#else
inline void cf_futex_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected, uint32_t /*timeout_ms*/) noexcept {
    if (addr->load(std::memory_order_acquire) == expected) {
        std::this_thread::yield();
    }
}
inline void cf_futex_wake_one_u32(std::atomic<uint32_t>* /*addr*/) noexcept {}
inline void cf_futex_wake_all_u32(std::atomic<uint32_t>* /*addr*/) noexcept {}
#endif

#pragma pack(push, 1)
struct CfAuthAad {
    uint32_t magic;
    uint8_t  op;
    uint64_t req_id;
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t m_tokens;
    uint32_t hidden_dim;
    uint32_t ffn_dim;
    uint32_t n_routes;
    uint16_t status;
    uint64_t aux_u64;
};
#pragma pack(pop)
static_assert(sizeof(CfAuthAad) == 47u, "CfAuthAad must be 47 bytes");

inline CfAuthAad cf_make_auth_aad(const Nxc2Header& h) noexcept {
    return CfAuthAad{h.magic, h.op, h.req_id, h.layer_id, h.expert_id,
                     h.m_tokens, h.hidden_dim, h.ffn_dim, h.n_routes, h.status, h.aux_u64};
}

inline std::array<uint8_t, 32> cf_sha256_bytes(const void* data, size_t len) noexcept {
    klt3::Sha256 h;
    if (data && len > 0u) h.update(data, len);
    return h.finalize();
}

inline std::array<uint8_t, 32> cf_hmac_sha256_2(const uint8_t* key, size_t key_len,
                                                const void* p1, size_t l1,
                                                const void* p2, size_t l2) noexcept {
    uint8_t kblock[64]{};
    if (key_len > 64u) {
        const auto hk = cf_sha256_bytes(key, key_len);
        std::memcpy(kblock, hk.data(), 32u);
    } else if (key && key_len > 0u) {
        std::memcpy(kblock, key, key_len);
    }
    uint8_t ipad[64], opad[64];
    for (size_t i = 0; i < 64u; ++i) {
        ipad[i] = static_cast<uint8_t>(kblock[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(kblock[i] ^ 0x5Cu);
    }
    klt3::Sha256 inner;
    inner.update(ipad, 64u);
    if (p1 && l1 > 0u) inner.update(p1, l1);
    if (p2 && l2 > 0u) inner.update(p2, l2);
    const auto ih = inner.finalize();
    klt3::Sha256 outer;
    outer.update(opad, 64u);
    outer.update(ih.data(), ih.size());
    return outer.finalize();
}

inline std::array<uint8_t, 32> cf_hmac_sha256(const uint8_t* key, size_t key_len,
                                              const void* data, size_t len) noexcept {
    return cf_hmac_sha256_2(key, key_len, data, len, nullptr, 0u);
}

inline std::array<uint8_t, 32> cf_hkdf_sha256_32(const uint8_t* ikm, size_t ikm_len,
                                                 const uint8_t* salt, size_t salt_len,
                                                 const uint8_t* info, size_t info_len) noexcept {
    const uint8_t zero_salt[32]{};
    const auto prk = cf_hmac_sha256(
        (salt && salt_len > 0u) ? salt : zero_salt,
        (salt && salt_len > 0u) ? salt_len : 32u,
        ikm, ikm_len);
    const uint8_t one = 1u;
    return cf_hmac_sha256_2(prk.data(), prk.size(), info, info_len, &one, 1u);
}

inline bool cf_consttime_eq(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
    uint8_t d = 0u;
    for (size_t i = 0; i < n; ++i) d |= static_cast<uint8_t>(a[i] ^ b[i]);
    return d == 0u;
}

inline bool cf_hex_to_bytes(const std::string& hex, std::vector<uint8_t>& out) {
    if ((hex.size() & 1u) != 0u) return false;
    out.resize(hex.size() / 2u);
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < out.size(); ++i) {
        const int hi = nib(hex[2u * i]);
        const int lo = nib(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

inline std::string cf_json_str(const std::string& js, const std::string& key) {
    const std::string pat = "\"" + key + "\":\"";
    const size_t p = js.find(pat);
    if (p == std::string::npos) return {};
    const size_t st = p + pat.size();
    const size_t en = js.find('"', st);
    return (en == std::string::npos) ? std::string{} : js.substr(st, en - st);
}

inline uint32_t cf_alloc_shm_session_id(Nxc2ShmRingControl* ring) noexcept {
    for (;;) {
        const uint32_t sid = ring->next_session_id.fetch_add(1u, std::memory_order_relaxed);
        if (sid != 0u) return sid;
    }
}

inline bool cf_acquire_req_slot(Nxc2ShmRingControl* ring,
                                uint32_t& slot_idx_out,
                                bool need_large,
                                uint32_t timeout_ms) noexcept {
    const auto dl = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        if (ring->worker_alive.load(std::memory_order_acquire) == 0u) return false;
        const uint32_t start = ring->req_head.fetch_add(1u, std::memory_order_relaxed);
        for (uint32_t k = 0; k < ring->n_slots; ++k) {
            const uint32_t idx = (start + k) & kNxc2ShmRingMask;
            uint32_t exp = kNxc2ShmRingSlotFree;
            if (ring->req_slots[idx].state.compare_exchange_strong(
                    exp, kNxc2ShmRingSlotInFlight, std::memory_order_acq_rel)) {
                slot_idx_out = idx;
                if (!need_large) return true;
                for (;;) {
                    uint32_t lexp = 0u;
                    if (ring->req_large_busy.compare_exchange_strong(
                            lexp, 1u, std::memory_order_acq_rel)) {
                        return true;
                    }
                    if (ring->worker_alive.load(std::memory_order_acquire) == 0u ||
                        SteadyClock::now() >= dl) {
                        ring->req_slots[idx].state.store(kNxc2ShmRingSlotFree, std::memory_order_release);
                        ring->req_slot_free_bell.fetch_add(1u, std::memory_order_acq_rel);
                        cf_futex_wake_all_u32(&ring->req_slot_free_bell);
                        return false;
                    }
                    cf_futex_wait_u32(&ring->req_large_busy, 1u, 1u);
                }
            }
        }
        if (SteadyClock::now() >= dl) return false;
        const uint32_t bell = ring->req_slot_free_bell.load(std::memory_order_acquire);
        for (int sp = 0; sp < 512; ++sp) {
            if (ring->req_slot_free_bell.load(std::memory_order_acquire) != bell) break;
            if (ring->worker_alive.load(std::memory_order_acquire) == 0u) return false;
            nexus_sock_pause();
        }
        if (ring->req_slot_free_bell.load(std::memory_order_acquire) == bell) {
            cf_futex_wait_u32(&ring->req_slot_free_bell, bell, 1u);
        }
    }
}

inline uint32_t cf_shm_req_payload_offset(uint32_t slot_idx, bool is_large, bool signed_hdr) noexcept {
    const uint32_t base = is_large
        ? kNxc2ShmRingLargeOffset
        : (slot_idx * kNxc2ShmRingSmallSliceBytes);
    // Shift signed frames by +31B so body (after 1B scheme + 32B tag = 33B) lands at 64B alignment.
    return base + (signed_hdr ? 31u : 0u);
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

struct ParsedEndpoint {
    bool is_shm = false;
    std::string host_or_shm;
    uint16_t port = 9100u;
    bool valid = false;
};

ParsedEndpoint parse_endpoint(const std::string& raw) {
    ParsedEndpoint out{};
    std::string s = raw;
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    if (s.empty()) return out;

    if (s.rfind("shm://", 0) == 0) {
        out.is_shm = true;
        out.host_or_shm = s.substr(6);
        out.valid = !out.host_or_shm.empty();
        return out;
    }
    if (s.rfind("tcp://", 0) == 0) {
        s = s.substr(6);
    }
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos) {
        out.host_or_shm = s;
        out.port = 9100u;
        out.valid = !out.host_or_shm.empty();
        return out;
    }
    out.host_or_shm = s.substr(0, colon);
    const int p = std::atoi(s.substr(colon + 1).c_str());
    if (p <= 0 || p > 65535 || out.host_or_shm.empty()) return out;
    out.port = static_cast<uint16_t>(p);
    out.valid = true;
    return out;
}

struct WorkerPeer {
    std::string endpoint_str;
    ParsedEndpoint parsed{};
    std::atomic<bool> alive{false};
    std::atomic<uint32_t> capacity_slots{0};
    std::atomic<uint32_t> occupied_slots{0};
    std::atomic<uint32_t> simd_level{0};

    // EWMA timing telemetry for physics cost gate (atomic uint64 bitcast of double or mutex-guarded)
    std::mutex io_mu;          // Serializes RPCs on this worker's persistent TCP socket / SHM mailbox
    NexusSock sock = kInvalidSock;
    bool shm_is_v3 = false;
    uint32_t shm_session_id = 0u;
    bool authenticated = false;
    std::array<uint8_t, 32> session_key{};
    std::atomic<uint64_t> auth_req_seq{1u};
    bool require_auth = false;
#ifdef _WIN32
    HANDLE shm_map = nullptr;
    void* shm_view = nullptr;
    HANDLE shm_req_ev = nullptr;
    HANDLE shm_rsp_ev = nullptr;
#else
    int shm_fd = -1;
    void* shm_view = nullptr;
    size_t shm_size = 0;
#endif

    double ewma_rtt_ms = 0.0;
    double ewma_comp_ms_per_exp = 0.35;
    uint64_t last_fail_ms = 0;

    // O(1) lock-free residency bitset (`[n_layers * n_experts]`, 1 bit per expert stored in atomic uint8)
    std::vector<std::atomic<uint8_t>> residency_bytes;

    void init_bitset(size_t n_keys) {
        const size_t nb = (n_keys + 7u) / 8u;
        residency_bytes = std::vector<std::atomic<uint8_t>>(nb);
        for (auto& b : residency_bytes) {
            b.store(0u, std::memory_order_relaxed);
        }
    }

    bool has_expert(uint32_t key) const noexcept {
        const size_t bi = static_cast<size_t>(key >> 3u);
        if (bi >= residency_bytes.size()) return false;
        const uint8_t mask = static_cast<uint8_t>(1u << (key & 7u));
        return (residency_bytes[bi].load(std::memory_order_relaxed) & mask) != 0u;
    }

    void set_expert(uint32_t key, bool present) noexcept {
        const size_t bi = static_cast<size_t>(key >> 3u);
        if (bi >= residency_bytes.size()) return;
        const uint8_t mask = static_cast<uint8_t>(1u << (key & 7u));
        if (present) {
            residency_bytes[bi].fetch_or(mask, std::memory_order_relaxed);
        } else {
            residency_bytes[bi].fetch_and(static_cast<uint8_t>(~mask), std::memory_order_relaxed);
        }
    }

    void replace_bitset(const uint8_t* src, size_t n_bytes) noexcept {
        const size_t n = std::min(n_bytes, residency_bytes.size());
        for (size_t i = 0; i < n; ++i) {
            residency_bytes[i].store(src[i], std::memory_order_relaxed);
        }
        for (size_t i = n; i < residency_bytes.size(); ++i) {
            residency_bytes[i].store(0u, std::memory_order_relaxed);
        }
    }

    void close_transport_locked() noexcept {
        if (sock != kInvalidSock) {
            nexus_close_sock(sock);
            sock = kInvalidSock;
        }
#ifdef _WIN32
        if (shm_view) {
            UnmapViewOfFile(shm_view);
            shm_view = nullptr;
        }
        if (shm_map) {
            CloseHandle(shm_map);
            shm_map = nullptr;
        }
        if (shm_req_ev) {
            CloseHandle(shm_req_ev);
            shm_req_ev = nullptr;
        }
        if (shm_rsp_ev) {
            CloseHandle(shm_rsp_ev);
            shm_rsp_ev = nullptr;
        }
#else
        if (shm_view) {
            ::munmap(shm_view, shm_size);
            shm_view = nullptr;
            shm_size = 0;
        }
        if (shm_fd >= 0) {
            ::close(shm_fd);
            shm_fd = -1;
        }
#endif
        shm_is_v3 = false;
        shm_session_id = 0u;
        authenticated = false;
        session_key.fill(0u);
        auth_req_seq.store(1u, std::memory_order_relaxed);
        alive.store(false, std::memory_order_release);
    }

    bool connect_transport_locked(uint32_t timeout_ms) noexcept {
        close_transport_locked();
        if (parsed.is_shm) {
#ifdef _WIN32
            const std::string map_name = "Local\\NexusCloudShm_" + parsed.host_or_shm;
            shm_map = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, map_name.c_str());
            if (!shm_map) return false;
            void* hdr_view = MapViewOfFile(shm_map, FILE_MAP_READ, 0, 0, sizeof(Nxc2ShmControl));
            if (!hdr_view) {
                close_transport_locked();
                return false;
            }
            uint32_t magic = 0u, version = 0u;
            std::memcpy(&magic, hdr_view, 4u);
            std::memcpy(&version, static_cast<const uint8_t*>(hdr_view) + 4u, 4u);
            UnmapViewOfFile(hdr_view);

            if (magic == kNxc2ShmRingMagic && version == kNxc2ShmRingVersion) {
                void* ring_hdr = MapViewOfFile(shm_map, FILE_MAP_READ, 0, 0, sizeof(Nxc2ShmRingControl));
                if (!ring_hdr) {
                    close_transport_locked();
                    return false;
                }
                const auto* rc = static_cast<const Nxc2ShmRingControl*>(ring_hdr);
                const uint32_t a_off = rc->arena_offset;
                const uint32_t a_bytes = rc->arena_bytes;
                const uint32_t alive_v = rc->worker_alive.load(std::memory_order_acquire);
                UnmapViewOfFile(ring_hdr);
                if (alive_v == 0u || a_off < sizeof(Nxc2ShmRingControl) ||
                    (a_off & (kNxc2ShmRingArenaAlign - 1u)) != 0u ||
                    a_bytes < 2u * kNxc2ShmRingSmallSliceBytes) {
                    close_transport_locked();
                    return false;
                }
                const size_t total_shm = static_cast<size_t>(a_off) + static_cast<size_t>(a_bytes);
                shm_view = MapViewOfFile(shm_map, FILE_MAP_ALL_ACCESS, 0, 0, total_shm);
                if (!shm_view) {
                    close_transport_locked();
                    return false;
                }
                auto* ring = static_cast<Nxc2ShmRingControl*>(shm_view);
                if (ring->worker_alive.load(std::memory_order_acquire) == 0u) {
                    close_transport_locked();
                    return false;
                }
                shm_is_v3 = true;
                shm_session_id = cf_alloc_shm_session_id(ring);
                return true;
            }
            if (magic == kNxc2ShmMagic && version == kNxc2Version) {
                const size_t total_shm = sizeof(Nxc2ShmControl) + 2ull * kNxc2ShmMaxPayloadBytes;
                const std::string ev_req_name = "Local\\NexusCloudReq_" + parsed.host_or_shm;
                const std::string ev_rsp_name = "Local\\NexusCloudRsp_" + parsed.host_or_shm;
                shm_view = MapViewOfFile(shm_map, FILE_MAP_ALL_ACCESS, 0, 0, total_shm);
                if (!shm_view) {
                    close_transport_locked();
                    return false;
                }
                const auto* ctrl = static_cast<const Nxc2ShmControl*>(shm_view);
                if (ctrl->worker_alive.load(std::memory_order_acquire) == 0u) {
                    close_transport_locked();
                    return false;
                }
                shm_req_ev = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, ev_req_name.c_str());
                shm_rsp_ev = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, ev_rsp_name.c_str());
                if (!shm_req_ev || !shm_rsp_ev) {
                    close_transport_locked();
                    return false;
                }
                return true;
            }
            close_transport_locked();
            return false;
#else
            const std::string map_name = "/nexus_shm_" + parsed.host_or_shm;
            shm_fd = ::shm_open(map_name.c_str(), O_RDWR, 0600);
            if (shm_fd < 0) return false;
            struct stat st{};
            if (::fstat(shm_fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Nxc2ShmControl))) {
                close_transport_locked();
                return false;
            }
            const size_t total_shm = static_cast<size_t>(st.st_size);
            void* view = ::mmap(nullptr, total_shm, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
            if (view == MAP_FAILED) {
                close_transport_locked();
                return false;
            }
            shm_view = view;
            shm_size = total_shm;
            uint32_t magic = 0u, version = 0u;
            std::memcpy(&magic, view, 4u);
            std::memcpy(&version, static_cast<const uint8_t*>(view) + 4u, 4u);
            if (magic == kNxc2ShmRingMagic && version == kNxc2ShmRingVersion &&
                total_shm >= sizeof(Nxc2ShmRingControl)) {
                auto* ring = static_cast<Nxc2ShmRingControl*>(shm_view);
                if (ring->worker_alive.load(std::memory_order_acquire) == 0u ||
                    ring->arena_offset < sizeof(Nxc2ShmRingControl) ||
                    static_cast<size_t>(ring->arena_offset) + static_cast<size_t>(ring->arena_bytes) > total_shm) {
                    close_transport_locked();
                    return false;
                }
                shm_is_v3 = true;
                shm_session_id = cf_alloc_shm_session_id(ring);
                return true;
            }
            if (magic == kNxc2ShmMagic && version == kNxc2Version) {
                const auto* ctrl = static_cast<const Nxc2ShmControl*>(shm_view);
                if (ctrl->worker_alive.load(std::memory_order_acquire) == 0u) {
                    close_transport_locked();
                    return false;
                }
                return true;
            }
            close_transport_locked();
            return false;
#endif
        }

        // TCP_NODELAY persistent connection with non-blocking connect timeout
        NexusSock s = nexus_tcp_connect_nodelay(parsed.host_or_shm, parsed.port, timeout_ms);
        if (s == kInvalidSock) return false;
        sock = s;
        return true;
    }

    bool auth_handshake_locked(const std::string& node_id,
                               const std::string& cluster_secret,
                               uint32_t timeout_ms) noexcept {
        if (cluster_secret.empty()) return false;
        const auto psk = cf_sha256_bytes(cluster_secret.data(), cluster_secret.size());
        uint64_t mix = static_cast<uint64_t>(SteadyClock::now().time_since_epoch().count()) ^
                       (static_cast<uint64_t>(nexus_get_pid()) << 17u) ^
                       (auth_req_seq.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull);
        uint8_t nbuf[16];
        for (size_t i = 0; i < 16u; ++i) {
            mix ^= mix << 13u; mix ^= mix >> 7u; mix ^= mix << 17u;
            nbuf[i] = static_cast<uint8_t>(mix & 0xFFu);
        }
        const std::string nonce = klt3::bytes_to_hex(nbuf, 16u);
        const double ts = std::chrono::duration<double>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        char ts_buf[64];
        std::snprintf(ts_buf, sizeof(ts_buf), "%.3f", ts);
        const std::string tx = node_id + "|" + nonce + "|" + ts_buf;
        const auto cmac = cf_hmac_sha256(psk.data(), psk.size(), tx.data(), tx.size());
        const std::string body = "{\"node_id\":\"" + node_id + "\",\"nonce\":\"" + nonce +
                                 "\",\"timestamp\":" + ts_buf +
                                 ",\"scopes\":[\"*\"],\"mac_scheme\":\"hmac_sha256\",\"client_mac\":\"" +
                                 klt3::bytes_to_hex(cmac.data(), cmac.size()) + "\"}";
        Nxc2Header req{};
        req.magic = kNxc2MagicReq;
        req.version = kNxc2Version;
        req.op = static_cast<uint8_t>(Nxc2Op::AuthHandshake);
        req.req_id = auth_req_seq.fetch_add(1u, std::memory_order_relaxed);
        req.payload_bytes = static_cast<uint32_t>(body.size());
        Nxc2Header rsp{};
        std::vector<uint8_t> rsp_buf;
        const bool prev_auth = authenticated;
        authenticated = false;
        const bool ok = rpc_locked(req, body.data(), rsp, rsp_buf, timeout_ms);
        if (!ok || rsp.status != static_cast<uint16_t>(Nxc2Status::Ok)) {
            authenticated = prev_auth;
            return false;
        }
        const std::string js(rsp_buf.begin(), rsp_buf.end());
        const std::string srv_node = cf_json_str(js, "node_id");
        const std::string srv_nonce = cf_json_str(js, "server_nonce");
        const std::string srv_mac_hex = cf_json_str(js, "server_mac");
        if (srv_nonce.empty() || srv_mac_hex.empty()) return false;
        const std::string salt = nonce + ":" + srv_nonce;
        const std::string info = "nxc2-session-v1";
        const auto skey = cf_hkdf_sha256_32(
            psk.data(), psk.size(),
            reinterpret_cast<const uint8_t*>(salt.data()), salt.size(),
            reinterpret_cast<const uint8_t*>(info.data()), info.size());
        const std::string srv_tx = srv_node + "|" + node_id + "|" + nonce + "|" + srv_nonce;
        const auto exp_smac = cf_hmac_sha256(skey.data(), skey.size(), srv_tx.data(), srv_tx.size());
        std::vector<uint8_t> got_smac;
        if (!cf_hex_to_bytes(srv_mac_hex, got_smac) || got_smac.size() != 32u ||
            !cf_consttime_eq(got_smac.data(), exp_smac.data(), 32u)) {
            return false;
        }
        session_key = skey;
        authenticated = true;
        auth_req_seq.store(1u, std::memory_order_relaxed);
        return true;
    }

    bool rpc_shm_v3_locked(Nxc2Header req,
                           const void* req_payload,
                           Nxc2Header& rsp,
                           std::vector<uint8_t>& rsp_payload,
                           uint32_t timeout_ms) noexcept {
        if (!shm_view) return false;
        auto* ring = static_cast<Nxc2ShmRingControl*>(shm_view);
        if (ring->worker_alive.load(std::memory_order_acquire) == 0u ||
            req.payload_bytes > kNxc2ShmMaxPayloadBytes) {
            return false;
        }
        const bool is_auth_op = (static_cast<Nxc2Op>(req.op) == Nxc2Op::AuthHandshake);
        const bool do_sign = (require_auth && authenticated && !is_auth_op);
        if (do_sign) {
            req.req_id = auth_req_seq.fetch_add(1u, std::memory_order_relaxed);
            req.reserved |= kNxc2FlagSigned;
        } else if (req.req_id == 0u) {
            req.req_id = auth_req_seq.fetch_add(1u, std::memory_order_relaxed);
        }
        const size_t body_len = req.payload_bytes;
        const size_t wire_len = do_sign ? (1u + kNxc2HmacTagBytes + body_len) : body_len;
        const size_t max_small = kNxc2ShmRingSmallSliceBytes - 64u;
        const bool need_large = (wire_len > max_small);
        if (wire_len > kNxc2ShmMaxPayloadBytes + (do_sign ? 33u : 0u)) return false;

        uint32_t req_idx = 0u;
        if (!cf_acquire_req_slot(ring, req_idx, need_large, timeout_ms)) return false;

        auto* arena_base = static_cast<uint8_t*>(shm_view) + ring->arena_offset;
        const uint32_t req_off = cf_shm_req_payload_offset(req_idx, need_large, do_sign);
        uint8_t* dst_ptr = arena_base + req_off;
        if (do_sign) {
            // In-place arena HMAC signing (zero wire_req copy!)
            const auto aad = cf_make_auth_aad(req);
            const auto tag = cf_hmac_sha256_2(
                session_key.data(), session_key.size(),
                &aad, sizeof(aad),
                req_payload, body_len);
            dst_ptr[0] = kNxc2SigSchemeHmacSha256;
            std::memcpy(dst_ptr + 1u, tag.data(), kNxc2HmacTagBytes);
            if (body_len > 0u && req_payload != nullptr) {
                std::memcpy(dst_ptr + 1u + kNxc2HmacTagBytes, req_payload, body_len);
            }
            req.payload_bytes = static_cast<uint32_t>(wire_len);
        } else if (body_len > 0u && req_payload != nullptr) {
            std::memcpy(dst_ptr, req_payload, body_len);
        }
        req.reserved |= kNxc2FlagShmRef;

        auto& rslot = ring->req_slots[req_idx];
        rslot.arena_offset = req_off;
        rslot.arena_len = static_cast<uint32_t>(wire_len);
        rslot.flags = shm_session_id;
        rslot.hdr = req;
        const uint64_t wait_req_id = req.req_id;
        rslot.state.store(kNxc2ShmRingSlotReady, std::memory_order_release);
        ring->req_bell.fetch_add(1u, std::memory_order_acq_rel);
        cf_futex_wake_one_u32(&ring->req_bell);

        // Wait on rsp_bell with short spin then WaitOnAddress / SYS_futex
        const auto dl = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);
        const uint32_t half_arena = ring->arena_bytes / 2u;
        ring->rsp_waiters.fetch_add(1u, std::memory_order_acq_rel);
        struct WaiterGuard {
            std::atomic<uint32_t>& w;
            ~WaiterGuard() noexcept { w.fetch_sub(1u, std::memory_order_acq_rel); }
        } wg{ring->rsp_waiters};

        for (;;) {
            const uint32_t bell_snap = ring->rsp_bell.load(std::memory_order_acquire);
            for (uint32_t i = 0; i < ring->n_slots; ++i) {
                auto& s = ring->rsp_slots[i];
                if (s.state.load(std::memory_order_acquire) == kNxc2ShmRingSlotReady &&
                    s.hdr.req_id == wait_req_id &&
                    s.flags == shm_session_id) {
                    rsp = s.hdr;
                    const uint32_t r_off = s.arena_offset;
                    const uint32_t r_len = s.arena_len;
                    const bool is_rsp_large = (r_off >= half_arena + kNxc2ShmRingLargeOffset);
                    bool ok = (rsp.magic == kNxc2MagicRsp &&
                               r_off >= half_arena &&
                               r_off + r_len <= ring->arena_bytes &&
                               r_len == rsp.payload_bytes);
                    if (ok && r_len > 0u) {
                        const uint8_t* rp = arena_base + r_off;
                        if (do_sign && (rsp.reserved & kNxc2FlagSigned)) {
                            if (r_len < 1u + kNxc2HmacTagBytes || rp[0] != kNxc2SigSchemeHmacSha256) {
                                ok = false;
                            } else {
                                const auto aad = cf_make_auth_aad(rsp);
                                const uint8_t* bp = rp + 1u + kNxc2HmacTagBytes;
                                const size_t bl = r_len - (1u + kNxc2HmacTagBytes);
                                const auto exp_tag = cf_hmac_sha256_2(
                                    session_key.data(), session_key.size(),
                                    &aad, sizeof(aad), bp, bl);
                                if (!cf_consttime_eq(rp + 1u, exp_tag.data(), kNxc2HmacTagBytes)) {
                                    ok = false;
                                } else {
                                    rsp_payload.assign(bp, bp + bl);
                                    rsp.payload_bytes = static_cast<uint32_t>(bl);
                                }
                            }
                        } else {
                            rsp_payload.assign(rp, rp + r_len);
                        }
                    } else if (ok) {
                        rsp_payload.clear();
                    }
                    s.hdr.req_id = 0u;
                    s.arena_offset = 0u;
                    s.arena_len = 0u;
                    s.flags = 0u;
                    if (is_rsp_large) {
                        ring->rsp_large_busy.store(0u, std::memory_order_release);
                        cf_futex_wake_one_u32(&ring->rsp_large_busy);
                    }
                    s.state.store(kNxc2ShmRingSlotFree, std::memory_order_release);
                    ring->rsp_slot_free_bell.fetch_add(1u, std::memory_order_acq_rel);
                    cf_futex_wake_all_u32(&ring->rsp_slot_free_bell);
                    return ok;
                }
            }
            if (ring->worker_alive.load(std::memory_order_acquire) == 0u) return false;
            for (int sp = 0; sp < 2000; ++sp) {
                if (ring->rsp_bell.load(std::memory_order_acquire) != bell_snap) break;
                if (ring->worker_alive.load(std::memory_order_acquire) == 0u) return false;
                nexus_sock_pause();
            }
            if (ring->rsp_bell.load(std::memory_order_acquire) == bell_snap) {
                const auto now = SteadyClock::now();
                if (now >= dl) return false;
                const uint32_t rem_ms = static_cast<uint32_t>(std::min<int64_t>(
                    2, std::chrono::duration_cast<std::chrono::milliseconds>(dl - now).count() + 1));
                cf_futex_wait_u32(&ring->rsp_bell, bell_snap, rem_ms);
            }
        }
    }

    bool rpc_locked(Nxc2Header req,
                    const void* req_payload,
                    Nxc2Header& rsp,
                    std::vector<uint8_t>& rsp_payload,
                    uint32_t timeout_ms) noexcept {
        if (parsed.is_shm) {
            if (shm_is_v3) {
                return rpc_shm_v3_locked(req, req_payload, rsp, rsp_payload, timeout_ms);
            }
#ifdef _WIN32
            if (!shm_view || !shm_req_ev || !shm_rsp_ev) return false;
#else
            if (!shm_view) return false;
#endif
            auto* ctrl = static_cast<Nxc2ShmControl*>(shm_view);
            if (ctrl->worker_alive.load(std::memory_order_acquire) == 0u ||
                req.payload_bytes > kNxc2ShmMaxPayloadBytes) {
                return false;
            }
            auto* req_data = static_cast<uint8_t*>(shm_view) + sizeof(Nxc2ShmControl);
            auto* rsp_data = req_data + kNxc2ShmMaxPayloadBytes;
            if (req.payload_bytes > 0u && req_payload != nullptr) {
                std::memcpy(req_data, req_payload, req.payload_bytes);
            }
            ctrl->req_hdr = req;
            const uint32_t seq = ctrl->req_seq.load(std::memory_order_relaxed) + 1u;
#ifdef _WIN32
            ctrl->req_seq.store(seq, std::memory_order_release);
            cf_futex_wake_one_u32(&ctrl->req_seq);
#else
            ctrl->req_seq.store(seq, std::memory_order_release);
            cf_futex_wake_one_u32(&ctrl->req_seq);
#endif

            // Spin briefly (<50 us) before WaitOnAddress / SYS_futex
            for (int sp = 0; sp < 4000; ++sp) {
                if (ctrl->rsp_seq.load(std::memory_order_acquire) == seq) break;
                if (ctrl->worker_alive.load(std::memory_order_acquire) == 0u) return false;
                nexus_sock_pause();
            }
            if (ctrl->rsp_seq.load(std::memory_order_acquire) != seq) {
                const auto dl = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);
                while (ctrl->rsp_seq.load(std::memory_order_acquire) != seq) {
                    if (ctrl->worker_alive.load(std::memory_order_acquire) == 0u) return false;
                    const auto now = SteadyClock::now();
                    if (now >= dl) return false;
                    const uint32_t rem = static_cast<uint32_t>(std::min<int64_t>(
                        2, std::chrono::duration_cast<std::chrono::milliseconds>(dl - now).count() + 1));
                    cf_futex_wait_u32(&ctrl->rsp_seq, ctrl->rsp_seq.load(std::memory_order_acquire), rem);
                }
            }
            rsp = ctrl->rsp_hdr;
            if (rsp.magic != kNxc2MagicRsp || rsp.payload_bytes > kNxc2ShmMaxPayloadBytes) {
                return false;
            }
            rsp_payload.resize(rsp.payload_bytes);
            if (rsp.payload_bytes > 0u) {
                std::memcpy(rsp_payload.data(), rsp_data, rsp.payload_bytes);
            }
            return true;
        }

        if (sock == kInvalidSock) return false;
        const bool is_auth_op = (static_cast<Nxc2Op>(req.op) == Nxc2Op::AuthHandshake);
        const bool do_sign = (require_auth && authenticated && !is_auth_op);
        std::vector<uint8_t> wire_req;
        const void* send_ptr = req_payload;
        size_t send_len = req.payload_bytes;
        if (do_sign) {
            req.req_id = auth_req_seq.fetch_add(1u, std::memory_order_relaxed);
            req.reserved |= kNxc2FlagSigned;
            const auto aad = cf_make_auth_aad(req);
            const auto tag = cf_hmac_sha256_2(
                session_key.data(), session_key.size(),
                &aad, sizeof(aad), req_payload, req.payload_bytes);
            wire_req.resize(1u + kNxc2HmacTagBytes + req.payload_bytes);
            wire_req[0] = kNxc2SigSchemeHmacSha256;
            std::memcpy(wire_req.data() + 1u, tag.data(), kNxc2HmacTagBytes);
            if (req.payload_bytes > 0u && req_payload != nullptr) {
                std::memcpy(wire_req.data() + 1u + kNxc2HmacTagBytes, req_payload, req.payload_bytes);
            }
            req.payload_bytes = static_cast<uint32_t>(wire_req.size());
            send_ptr = wire_req.data();
            send_len = wire_req.size();
        }
        if (!send_exact_to(sock, &req, sizeof(req))) return false;
        if (send_len > 0u && send_ptr != nullptr && !send_exact_to(sock, send_ptr, send_len)) {
            return false;
        }
        if (!recv_exact_to(sock, &rsp, sizeof(rsp))) return false;
        if (rsp.magic != kNxc2MagicRsp || rsp.payload_bytes > kNxc2MaxTcpPayloadBytes) {
            return false;
        }
        rsp_payload.resize(rsp.payload_bytes);
        if (rsp.payload_bytes > 0u && !recv_exact_to(sock, rsp_payload.data(), rsp.payload_bytes)) {
            return false;
        }
        if (do_sign && (rsp.reserved & kNxc2FlagSigned)) {
            if (rsp_payload.size() < 1u + kNxc2HmacTagBytes || rsp_payload[0] != kNxc2SigSchemeHmacSha256) {
                return false;
            }
            const auto aad = cf_make_auth_aad(rsp);
            const uint8_t* bp = rsp_payload.data() + 1u + kNxc2HmacTagBytes;
            const size_t bl = rsp_payload.size() - (1u + kNxc2HmacTagBytes);
            const auto exp_tag = cf_hmac_sha256_2(
                session_key.data(), session_key.size(), &aad, sizeof(aad), bp, bl);
            if (!cf_consttime_eq(rsp_payload.data() + 1u, exp_tag.data(), kNxc2HmacTagBytes)) {
                return false;
            }
            rsp_payload.erase(rsp_payload.begin(),
                              rsp_payload.begin() + static_cast<ptrdiff_t>(1u + kNxc2HmacTagBytes));
            rsp.payload_bytes = static_cast<uint32_t>(bl);
        }
        return true;
    }
};

struct ReplicateItem {
    uint16_t layer = 0;
    uint16_t eid = 0;
    std::vector<uint8_t> blob;
};

}  // namespace

struct NexusCloudFabric::AsyncTicket {
    uint16_t layer = 0;
    int32_t M = 0;
    uint32_t H = 0;
    struct SubResult {
        uint32_t worker_idx = 0;
        std::vector<uint16_t> eids;
        std::vector<float> y_f32;
        bool ok = false;
        double rpc_ms = 0.0;
        double comp_ms = 0.0;
    };
    std::vector<SubResult> results;
    std::vector<std::thread> threads;
};

struct NexusCloudFabric::Impl {
    NexusCloudConfig cfg{};
    bool initialized = false;
    bool wsa_started = false;
    std::atomic<bool> stopping{false};
    std::atomic<uint64_t> next_req_id{1};

    std::vector<std::unique_ptr<WorkerPeer>> peers;
    std::atomic<uint32_t> repl_rr{0};
    std::mutex uni_mu;
    std::unordered_map<uint64_t, uint32_t> uni_tensor_owner;  // tensor_id -> peer_idx

    // Non-blocking background virtual RAM replication thread (`OP_EXPERT_PUT`)
    std::mutex repl_mu;
    std::condition_variable repl_cv;
    std::deque<ReplicateItem> repl_q;
    std::thread repl_thread;

    // Telemetry
    std::atomic<uint64_t> cloud_expert_hits{0};
    std::atomic<uint64_t> cloud_dispatches{0};
    std::atomic<uint64_t> cloud_replications_sent{0};
    std::atomic<uint64_t> cloud_replications_dropped{0};
    std::atomic<uint64_t> cloud_failovers{0};
    std::atomic<uint64_t> bytes_saved_nvme{0};
    std::atomic<uint64_t> wire_bytes_tx{0};
    std::atomic<uint64_t> wire_bytes_rx{0};
    std::atomic<uint64_t> total_rpc_us{0};
    std::atomic<uint64_t> total_comp_us{0};

    bool probe_peer_locked(WorkerPeer& peer) noexcept {
        if (!peer.connect_transport_locked(cfg.rpc_timeout_ms)) {
            peer.alive.store(false, std::memory_order_release);
            return false;
        }
        const char* env_req = std::getenv("NEXUS_REQUIRE_AUTH");
        const bool need_auth = cfg.require_auth || (env_req != nullptr && env_req[0] == '1');
        std::string secret = cfg.cluster_secret;
        if (secret.empty()) {
            const char* env_sec = std::getenv("NEXUS_CLUSTER_SECRET");
            if (env_sec != nullptr) secret = env_sec;
        }
        peer.require_auth = need_auth;
        if (need_auth) {
            const std::string nid = cfg.node_id.empty() ? std::string("nx-coordinator") : cfg.node_id;
            if (!peer.auth_handshake_locked(nid, secret, cfg.rpc_timeout_ms)) {
                peer.close_transport_locked();
                return false;
            }
        }
        Nxc2Header req{};
        req.magic = kNxc2MagicReq;
        req.version = kNxc2Version;
        req.op = static_cast<uint8_t>(Nxc2Op::Ping);
        req.req_id = next_req_id.fetch_add(1u, std::memory_order_relaxed);
        Nxc2Header rsp{};
        std::vector<uint8_t> rsp_buf;
        const auto t0 = SteadyClock::now();
        if (!peer.rpc_locked(req, nullptr, rsp, rsp_buf, cfg.rpc_timeout_ms) ||
            rsp.status != static_cast<uint16_t>(Nxc2Status::Ok) ||
            rsp_buf.size() < sizeof(Nxc2WorkerCaps)) {
            peer.close_transport_locked();
            return false;
        }
        const double rtt_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
        Nxc2WorkerCaps caps{};
        std::memcpy(&caps, rsp_buf.data(), sizeof(caps));
        if (caps.n_layers != cfg.n_layers || caps.n_experts != cfg.n_experts ||
            caps.slot_bytes != static_cast<uint32_t>(cfg.expert_slot_bytes)) {
            peer.close_transport_locked();
            return false;
        }
        peer.capacity_slots.store(caps.capacity_slots, std::memory_order_relaxed);
        peer.occupied_slots.store(caps.occupied_slots, std::memory_order_relaxed);
        peer.simd_level.store(caps.simd_level, std::memory_order_relaxed);
        peer.ewma_rtt_ms = rtt_ms;
        peer.replace_bitset(rsp_buf.data() + sizeof(caps), rsp_buf.size() - sizeof(caps));
        peer.alive.store(true, std::memory_order_release);
        return true;
    }

    void replicate_loop() {
        while (!stopping.load(std::memory_order_acquire)) {
            ReplicateItem item{};
            {
                std::unique_lock<std::mutex> lk(repl_mu);
                repl_cv.wait_for(lk, std::chrono::milliseconds(100), [&]() noexcept {
                    return stopping.load(std::memory_order_acquire) || !repl_q.empty();
                });
                if (stopping.load(std::memory_order_acquire)) break;
                if (repl_q.empty()) continue;
                item = std::move(repl_q.front());
                repl_q.pop_front();
            }

            if (peers.empty()) continue;
            const uint32_t key = static_cast<uint32_t>(item.layer) * cfg.n_experts + static_cast<uint32_t>(item.eid);
            // Skip if already hosted on any alive peer
            bool already = false;
            for (const auto& p : peers) {
                if (p->alive.load(std::memory_order_acquire) && p->has_expert(key)) {
                    already = true;
                    break;
                }
            }
            if (already) continue;

            // Pick an alive peer with capacity (prefer lowest occupancy ratio, round-robin tie-break)
            int best_idx = -1;
            double best_fill = 2.0;
            const uint32_t start = repl_rr.fetch_add(1u, std::memory_order_relaxed);
            for (size_t k = 0; k < peers.size(); ++k) {
                const size_t idx = (start + k) % peers.size();
                auto& p = *peers[idx];
                if (!p.alive.load(std::memory_order_acquire)) continue;
                const uint32_t cap = p.capacity_slots.load(std::memory_order_relaxed);
                if (cap == 0u) continue;
                const double fill = static_cast<double>(p.occupied_slots.load(std::memory_order_relaxed)) /
                                    static_cast<double>(cap);
                if (fill < best_fill) {
                    best_fill = fill;
                    best_idx = static_cast<int>(idx);
                }
            }
            if (best_idx < 0) continue;

            auto& peer = *peers[static_cast<size_t>(best_idx)];
            std::unique_lock<std::mutex> iolk(peer.io_mu, std::try_to_lock);
            if (!iolk.owns_lock()) {
                // Never contend with active hot-path MoE RPCs; skip this replication cleanly.
                cloud_replications_dropped.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }
            if (!peer.alive.load(std::memory_order_acquire)) continue;

            Nxc2Header req{};
            req.magic = kNxc2MagicReq;
            req.version = kNxc2Version;
            req.op = static_cast<uint8_t>(Nxc2Op::ExpertPut);
            req.req_id = next_req_id.fetch_add(1u, std::memory_order_relaxed);
            req.layer_id = item.layer;
            req.expert_id = item.eid;
            req.payload_bytes = static_cast<uint32_t>(item.blob.size());
            Nxc2Header rsp{};
            std::vector<uint8_t> rsp_buf;
            if (peer.rpc_locked(req, item.blob.data(), rsp, rsp_buf, cfg.rpc_timeout_ms) &&
                rsp.status == static_cast<uint16_t>(Nxc2Status::Ok)) {
                peer.set_expert(key, true);
                peer.occupied_slots.store(static_cast<uint32_t>(rsp.aux_u64), std::memory_order_relaxed);
                cloud_replications_sent.fetch_add(1u, std::memory_order_relaxed);
                wire_bytes_tx.fetch_add(sizeof(req) + item.blob.size(), std::memory_order_relaxed);
                // If worker is full and evicting, refresh full bitset periodically every 32 inserts
                if (rsp.aux_u64 >= peer.capacity_slots.load(std::memory_order_relaxed) &&
                    (cloud_replications_sent.load(std::memory_order_relaxed) % 32u) == 0u) {
                    Nxc2Header st_req{};
                    st_req.magic = kNxc2MagicReq;
                    st_req.version = kNxc2Version;
                    st_req.op = static_cast<uint8_t>(Nxc2Op::StatusBitset);
                    st_req.req_id = next_req_id.fetch_add(1u, std::memory_order_relaxed);
                    Nxc2Header st_rsp{};
                    std::vector<uint8_t> st_buf;
                    if (peer.rpc_locked(st_req, nullptr, st_rsp, st_buf, cfg.rpc_timeout_ms) &&
                        st_rsp.status == static_cast<uint16_t>(Nxc2Status::Ok) &&
                        st_buf.size() >= sizeof(Nxc2WorkerCaps)) {
                        peer.replace_bitset(st_buf.data() + sizeof(Nxc2WorkerCaps),
                                            st_buf.size() - sizeof(Nxc2WorkerCaps));
                    }
                }
            } else {
                peer.close_transport_locked();
            }
        }
    }
};

NexusCloudFabric::NexusCloudFabric() : impl_(std::make_unique<Impl>()) {}
NexusCloudFabric::~NexusCloudFabric() { shutdown(); }

bool NexusCloudFabric::init(const NexusCloudConfig& cfg, std::string* err_out) {
    shutdown();
    impl_->cfg = cfg;
    if (cfg.endpoints.empty()) {
        if (err_out) *err_out = "NexusCloudFabric: empty endpoints";
        return false;
    }

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        if (err_out) *err_out = "NexusCloudFabric: WSAStartup failed";
        return false;
    }
    impl_->wsa_started = true;
#endif
    impl_->stopping.store(false, std::memory_order_release);

    const size_t n_keys = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.n_experts);
    uint32_t alive_cnt = 0;
    for (const auto& ep : cfg.endpoints) {
        const ParsedEndpoint pe = parse_endpoint(ep);
        if (!pe.valid) continue;
        auto peer = std::make_unique<WorkerPeer>();
        peer->endpoint_str = ep;
        peer->parsed = pe;
        peer->init_bitset(n_keys);
        {
            std::lock_guard<std::mutex> lk(peer->io_mu);
            if (impl_->probe_peer_locked(*peer)) {
                ++alive_cnt;
            }
        }
        impl_->peers.push_back(std::move(peer));
    }

    if (impl_->peers.empty()) {
        if (err_out) *err_out = "NexusCloudFabric: no valid endpoints parsed";
        shutdown();
        return false;
    }

    impl_->initialized = true;
    if (cfg.enable_async_replicate) {
        impl_->repl_thread = std::thread([this]() { impl_->replicate_loop(); });
    }
    if (alive_cnt == 0u && err_out) {
        *err_out = "NexusCloudFabric initialized with 0 currently reachable workers (will failover to local NVMe)";
    }
    return true;
}

void NexusCloudFabric::shutdown() noexcept {
    if (!impl_) return;
    impl_->stopping.store(true, std::memory_order_release);
    impl_->repl_cv.notify_all();
    if (impl_->repl_thread.joinable()) {
        impl_->repl_thread.join();
    }
    for (auto& p : impl_->peers) {
        if (p) {
            std::lock_guard<std::mutex> lk(p->io_mu);
            p->close_transport_locked();
        }
    }
    impl_->peers.clear();
    {
        std::lock_guard<std::mutex> lk(impl_->repl_mu);
        impl_->repl_q.clear();
    }
    impl_->initialized = false;
#ifdef _WIN32
    if (impl_->wsa_started) {
        WSACleanup();
        impl_->wsa_started = false;
    }
#endif
}

bool NexusCloudFabric::is_active() const noexcept {
    if (!impl_ || !impl_->initialized) return false;
    for (const auto& p : impl_->peers) {
        if (p && p->alive.load(std::memory_order_acquire)) return true;
    }
    return false;
}

const NexusCloudConfig& NexusCloudFabric::config() const noexcept {
    return impl_->cfg;
}

bool NexusCloudFabric::plan_layer_dispatch(uint16_t layer,
                                           const uint16_t* miss_eids,
                                           size_t n_miss,
                                           const int32_t* expert_ids_host,
                                           const float* expert_weights_host,
                                           int32_t M,
                                           int32_t top_k,
                                           CloudMoeDispatchPlan& plan_out) noexcept {
    plan_out.remote_eids.clear();
    plan_out.jobs.clear();
    if (!impl_ || !impl_->initialized || !miss_eids || n_miss == 0u || M <= 0 || top_k <= 0 ||
        layer >= impl_->cfg.n_layers) {
        return false;
    }

    const size_t n_peers = impl_->peers.size();
    std::vector<std::vector<uint16_t>> cand_eids(n_peers);
    std::vector<int32_t> eid_to_peer(impl_->cfg.n_experts, -1);

    for (size_t i = 0; i < n_miss; ++i) {
        const uint16_t eid = miss_eids[i];
        if (eid >= impl_->cfg.n_experts) continue;
        const uint32_t key = static_cast<uint32_t>(layer) * impl_->cfg.n_experts + static_cast<uint32_t>(eid);
        int best_p = -1;
        double best_score = 1e9;
        for (size_t pi = 0; pi < n_peers; ++pi) {
            const auto& p = *impl_->peers[pi];
            if (!p.alive.load(std::memory_order_acquire)) continue;
            if (!p.has_expert(key)) continue;
            // Prefer SHM (lowest RTT) and least-loaded peer
            const double sc = (p.parsed.is_shm ? 0.01 : p.ewma_rtt_ms) +
                              static_cast<double>(cand_eids[pi].size()) * p.ewma_comp_ms_per_exp;
            if (sc < best_score) {
                best_score = sc;
                best_p = static_cast<int>(pi);
            }
        }
        if (best_p >= 0) {
            cand_eids[static_cast<size_t>(best_p)].push_back(eid);
            eid_to_peer[eid] = best_p;
        }
    }

    // Physics-calibrated adaptive cost gate per worker:
    // Only dispatch remote experts if predicted remote RTT+wire+compute beats local NVMe read cost!
    bool any_accepted = false;
    for (size_t pi = 0; pi < n_peers; ++pi) {
        if (cand_eids[pi].empty()) continue;
        const auto& p = *impl_->peers[pi];
        const double local_nvme_est_ms =
            static_cast<double>(cand_eids[pi].size()) * impl_->cfg.local_nvme_ms_per_expert;
        const double remote_est_ms =
            p.parsed.is_shm
                ? (0.05 + static_cast<double>(cand_eids[pi].size()) * p.ewma_comp_ms_per_exp)
                : (p.ewma_rtt_ms + static_cast<double>(cand_eids[pi].size()) * p.ewma_comp_ms_per_exp * 0.5);
        const bool pass_gate = impl_->cfg.force_remote_always || p.parsed.is_shm ||
                               (remote_est_ms < local_nvme_est_ms * 1.15);
        if (!pass_gate) {
            for (uint16_t eid : cand_eids[pi]) {
                eid_to_peer[eid] = -1;
            }
            continue;
        }
        CloudMoeDispatchPlan::WorkerJob job{};
        job.worker_idx = static_cast<uint32_t>(pi);
        job.eids = std::move(cand_eids[pi]);
        for (uint16_t eid : job.eids) {
            plan_out.remote_eids.push_back(eid);
        }
        plan_out.jobs.push_back(std::move(job));
        any_accepted = true;
    }
    if (!any_accepted) {
        plan_out.remote_eids.clear();
        plan_out.jobs.clear();
        return false;
    }

    // Build compact route table per worker job
    std::vector<int32_t> peer_to_job(n_peers, -1);
    for (size_t ji = 0; ji < plan_out.jobs.size(); ++ji) {
        peer_to_job[plan_out.jobs[ji].worker_idx] = static_cast<int32_t>(ji);
    }
    for (int32_t t = 0; t < M; ++t) {
        for (int32_t k = 0; k < top_k; ++k) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(top_k) + static_cast<size_t>(k);
            const int32_t eid = expert_ids_host[idx];
            if (eid < 0 || static_cast<uint32_t>(eid) >= impl_->cfg.n_experts) continue;
            const int32_t pi = eid_to_peer[static_cast<size_t>(eid)];
            if (pi >= 0) {
                const int32_t ji = peer_to_job[static_cast<size_t>(pi)];
                if (ji >= 0) {
                    Nxc2Route r{};
                    r.tok_slot = static_cast<uint16_t>(t);
                    r.expert_id = static_cast<uint16_t>(eid);
                    r.weight = expert_weights_host[idx];
                    plan_out.jobs[static_cast<size_t>(ji)].routes.push_back(r);
                }
            }
        }
    }
    std::sort(plan_out.remote_eids.begin(), plan_out.remote_eids.end());
    return true;
}

std::shared_ptr<NexusCloudFabric::AsyncTicket> NexusCloudFabric::dispatch_async(
    uint16_t layer,
    const float* h_mixed_x,
    int32_t M,
    const CloudMoeDispatchPlan& plan) noexcept {
    auto ticket = std::make_shared<AsyncTicket>();
    ticket->layer = layer;
    ticket->M = M;
    ticket->H = impl_->cfg.hidden_dim;
    if (!impl_ || !impl_->initialized || !h_mixed_x || M <= 0 || plan.jobs.empty()) {
        return ticket;
    }

    const uint32_t H = impl_->cfg.hidden_dim;
    const uint32_t F = impl_->cfg.ffn_dim;
    // Pack BF16 wire activations ONCE (`4 KiB/token` vs `4.79 MiB/expert` = 1,169x compression!)
    auto x_bf16 = std::make_shared<std::vector<uint16_t>>(static_cast<size_t>(M) * static_cast<size_t>(H));
    for (size_t i = 0; i < x_bf16->size(); ++i) {
        (*x_bf16)[i] = f32_to_bf16_rne(h_mixed_x[i]);
    }

    ticket->results.resize(plan.jobs.size());
    ticket->threads.reserve(plan.jobs.size());

    for (size_t ji = 0; ji < plan.jobs.size(); ++ji) {
        const auto& job = plan.jobs[ji];
        ticket->results[ji].worker_idx = job.worker_idx;
        ticket->results[ji].eids = job.eids;
        auto routes_copy = job.routes;
        const uint32_t widx = job.worker_idx;

        ticket->threads.emplace_back([this, ticket, ji, widx, layer, M, H, F, x_bf16,
                                      routes = std::move(routes_copy)]() noexcept {
            auto& sr = ticket->results[ji];
            if (widx >= impl_->peers.size() || routes.empty()) {
                sr.ok = false;
                return;
            }
            auto& peer = *impl_->peers[widx];
            const size_t routes_b = routes.size() * sizeof(Nxc2Route);
            const size_t x_b = x_bf16->size() * sizeof(uint16_t);
            std::vector<uint8_t> payload(routes_b + x_b);
            std::memcpy(payload.data(), routes.data(), routes_b);
            std::memcpy(payload.data() + routes_b, x_bf16->data(), x_b);

            Nxc2Header req{};
            req.magic = kNxc2MagicReq;
            req.version = kNxc2Version;
            req.op = static_cast<uint8_t>(Nxc2Op::MoeBatch);
            req.req_id = impl_->next_req_id.fetch_add(1u, std::memory_order_relaxed);
            req.layer_id = layer;
            req.m_tokens = static_cast<uint32_t>(M);
            req.hidden_dim = H;
            req.ffn_dim = F;
            req.n_routes = static_cast<uint32_t>(routes.size());
            req.payload_bytes = static_cast<uint32_t>(payload.size());

            Nxc2Header rsp{};
            std::vector<uint8_t> rsp_buf;
            const auto t0 = SteadyClock::now();
            bool rpc_ok = false;
            {
                std::lock_guard<std::mutex> lk(peer.io_mu);
                if (peer.alive.load(std::memory_order_acquire)) {
                    rpc_ok = peer.rpc_locked(req, payload.data(), rsp, rsp_buf, impl_->cfg.rpc_timeout_ms);
                    if (!rpc_ok) {
                        peer.close_transport_locked();
                    }
                }
            }
            sr.rpc_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();

            if (!rpc_ok) {
                sr.ok = false;
                return;
            }
            impl_->wire_bytes_tx.fetch_add(sizeof(req) + payload.size(), std::memory_order_relaxed);
            impl_->wire_bytes_rx.fetch_add(sizeof(rsp) + rsp_buf.size(), std::memory_order_relaxed);

            if (rsp.status == static_cast<uint16_t>(Nxc2Status::MissingShard)) {
                // Worker evicted one or more experts; clear their residency bits immediately & trigger failover
                const size_t n_miss_r = rsp_buf.size() / sizeof(uint16_t);
                const auto* m_ids = reinterpret_cast<const uint16_t*>(rsp_buf.data());
                for (size_t mi = 0; mi < n_miss_r; ++mi) {
                    const uint32_t key = static_cast<uint32_t>(layer) * impl_->cfg.n_experts + m_ids[mi];
                    peer.set_expert(key, false);
                }
                sr.ok = false;
                return;
            }
            const size_t expect_y = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float);
            if (rsp.status != static_cast<uint16_t>(Nxc2Status::Ok) || rsp_buf.size() != expect_y) {
                sr.ok = false;
                return;
            }

            sr.y_f32.resize(static_cast<size_t>(M) * static_cast<size_t>(H));
            std::memcpy(sr.y_f32.data(), rsp_buf.data(), expect_y);
            sr.comp_ms = static_cast<double>(rsp.compute_ms);
            sr.ok = true;

            // Update peer EWMA RTT & compute cost
            const double wire_only = std::max(0.02, sr.rpc_ms - sr.comp_ms);
            peer.ewma_rtt_ms = 0.8 * peer.ewma_rtt_ms + 0.2 * wire_only;
            if (!sr.eids.empty()) {
                const double cpe = sr.comp_ms / static_cast<double>(sr.eids.size());
                peer.ewma_comp_ms_per_exp = 0.8 * peer.ewma_comp_ms_per_exp + 0.2 * cpe;
            }
        });
    }
    return ticket;
}

bool NexusCloudFabric::collect_and_accumulate(const std::shared_ptr<AsyncTicket>& ticket,
                                              float* h_y_out,
                                              int32_t M,
                                              bool& any_y_written_inout,
                                              std::vector<uint16_t>& failed_eids_out) noexcept {
    failed_eids_out.clear();
    if (!ticket) return true;
    for (auto& th : ticket->threads) {
        if (th.joinable()) th.join();
    }
    ticket->threads.clear();

    const size_t elems = static_cast<size_t>(M) * static_cast<size_t>(ticket->H);
    for (const auto& sr : ticket->results) {
        if (!sr.ok || sr.y_f32.size() != elems) {
            impl_->cloud_failovers.fetch_add(1u, std::memory_order_relaxed);
            for (uint16_t eid : sr.eids) {
                failed_eids_out.push_back(eid);
            }
            continue;
        }
        if (h_y_out != nullptr) {
            if (!any_y_written_inout) {
                std::memcpy(h_y_out, sr.y_f32.data(), elems * sizeof(float));
                any_y_written_inout = true;
            } else {
                for (size_t i = 0; i < elems; ++i) {
                    h_y_out[i] += sr.y_f32[i];
                }
            }
        }
        impl_->cloud_dispatches.fetch_add(1u, std::memory_order_relaxed);
        impl_->cloud_expert_hits.fetch_add(static_cast<uint64_t>(sr.eids.size()), std::memory_order_relaxed);
        impl_->bytes_saved_nvme.fetch_add(
            static_cast<uint64_t>(sr.eids.size()) * static_cast<uint64_t>(impl_->cfg.expert_slot_bytes),
            std::memory_order_relaxed);
        impl_->total_rpc_us.fetch_add(static_cast<uint64_t>(sr.rpc_ms * 1000.0), std::memory_order_relaxed);
        impl_->total_comp_us.fetch_add(static_cast<uint64_t>(sr.comp_ms * 1000.0), std::memory_order_relaxed);
    }
    return failed_eids_out.empty();
}

void NexusCloudFabric::enqueue_background_replicate(uint16_t layer,
                                                    uint16_t eid,
                                                    const uint8_t* raw_nx12_blob,
                                                    size_t blob_bytes) noexcept {
    if (!impl_ || !impl_->initialized || !impl_->cfg.enable_async_replicate ||
        !raw_nx12_blob || blob_bytes != impl_->cfg.expert_slot_bytes) {
        return;
    }
    if (!is_active()) return;
    const uint32_t key = static_cast<uint32_t>(layer) * impl_->cfg.n_experts + static_cast<uint32_t>(eid);
    for (const auto& p : impl_->peers) {
        if (p && p->alive.load(std::memory_order_acquire) && p->has_expert(key)) {
            return;  // Already resident in virtual cloud RAM!
        }
    }
    {
        std::lock_guard<std::mutex> lk(impl_->repl_mu);
        if (impl_->repl_q.size() >= impl_->cfg.replicate_queue_cap) {
            impl_->cloud_replications_dropped.fetch_add(1u, std::memory_order_relaxed);
            return;
        }
        ReplicateItem item{};
        item.layer = layer;
        item.eid = eid;
        item.blob.assign(raw_nx12_blob, raw_nx12_blob + blob_bytes);
        impl_->repl_q.push_back(std::move(item));
    }
    impl_->repl_cv.notify_one();
}

bool NexusCloudFabric::put_universal_tensor_bf16(uint64_t tensor_id,
                                                 const uint16_t* src_bf16,
                                                 uint32_t rows,
                                                 uint32_t cols,
                                                 std::string* err_out) noexcept {
    if (!impl_ || !impl_->initialized || tensor_id == 0u || !src_bf16 || rows == 0u || cols == 0u ||
        (cols % 32u) != 0u) {
        if (err_out) *err_out = "put_universal_tensor_bf16: invalid args (cols must be multiple of 32)";
        return false;
    }
    std::vector<uint8_t> blob;
    if (!klt3::nexus_x12_encode_bf16_compact(src_bf16, rows, cols, blob)) {
        if (err_out) *err_out = "put_universal_tensor_bf16: BF16-X12 encode failed";
        return false;
    }
    if (impl_->peers.empty()) {
        if (err_out) *err_out = "put_universal_tensor_bf16: no workers";
        return false;
    }
    // Round-robin placement across alive workers (shards huge Video/DiT/LLM models automatically across cloud nodes!)
    const uint32_t start = impl_->repl_rr.fetch_add(1u, std::memory_order_relaxed);
    for (size_t k = 0; k < impl_->peers.size(); ++k) {
        const uint32_t pi = static_cast<uint32_t>((start + k) % impl_->peers.size());
        auto& peer = *impl_->peers[pi];
        if (!peer.alive.load(std::memory_order_acquire)) continue;
        std::lock_guard<std::mutex> iolk(peer.io_mu);
        if (!peer.alive.load(std::memory_order_acquire)) continue;
        Nxc2Header req{};
        req.magic = kNxc2MagicReq;
        req.version = kNxc2Version;
        req.op = static_cast<uint8_t>(Nxc2Op::TensorPut);
        req.req_id = impl_->next_req_id.fetch_add(1u, std::memory_order_relaxed);
        req.hidden_dim = cols;
        req.ffn_dim = rows;
        req.aux_u64 = tensor_id;
        req.payload_bytes = static_cast<uint32_t>(blob.size());
        Nxc2Header rsp{};
        std::vector<uint8_t> rsp_buf;
        if (peer.rpc_locked(req, blob.data(), rsp, rsp_buf, impl_->cfg.rpc_timeout_ms) &&
            rsp.status == static_cast<uint16_t>(Nxc2Status::Ok)) {
            {
                std::lock_guard<std::mutex> ulk(impl_->uni_mu);
                impl_->uni_tensor_owner[tensor_id] = pi;
            }
            impl_->cloud_replications_sent.fetch_add(1u, std::memory_order_relaxed);
            impl_->wire_bytes_tx.fetch_add(sizeof(req) + blob.size(), std::memory_order_relaxed);
            return true;
        }
    }
    if (err_out) *err_out = "put_universal_tensor_bf16: no alive worker accepted TensorPut";
    return false;
}

bool NexusCloudFabric::dense_linear_universal(uint64_t tensor_id,
                                              const float* x_f32,
                                              float* y_f32,
                                              uint32_t M,
                                              uint32_t rows,
                                              uint32_t cols,
                                              std::string* err_out) noexcept {
    if (!impl_ || !impl_->initialized || tensor_id == 0u || !x_f32 || !y_f32 ||
        M == 0u || rows == 0u || cols == 0u || (cols % 32u) != 0u) {
        if (err_out) *err_out = "dense_linear_universal: invalid args";
        return false;
    }
    uint32_t pi = UINT32_MAX;
    {
        std::lock_guard<std::mutex> ulk(impl_->uni_mu);
        auto it = impl_->uni_tensor_owner.find(tensor_id);
        if (it != impl_->uni_tensor_owner.end()) pi = it->second;
    }
    if (pi >= impl_->peers.size()) {
        if (err_out) *err_out = "dense_linear_universal: unknown tensor_id";
        return false;
    }
    auto& peer = *impl_->peers[pi];
    const size_t x_f32_bytes = static_cast<size_t>(M) * static_cast<size_t>(cols) * sizeof(float);
    const bool send_f32 = (!peer.parsed.is_shm || x_f32_bytes <= kNxc2ShmMaxPayloadBytes) &&
                          (x_f32_bytes <= kNxc2MaxTcpPayloadBytes);
    std::vector<uint16_t> x_bf16;
    const void* payload_ptr = nullptr;
    uint32_t payload_sz = 0u;
    if (send_f32) {
        payload_ptr = x_f32;
        payload_sz = static_cast<uint32_t>(x_f32_bytes);
    } else {
        x_bf16.resize(static_cast<size_t>(M) * static_cast<size_t>(cols));
        for (size_t i = 0; i < x_bf16.size(); ++i) {
            x_bf16[i] = f32_to_bf16_rne(x_f32[i]);
        }
        payload_ptr = x_bf16.data();
        payload_sz = static_cast<uint32_t>(x_bf16.size() * sizeof(uint16_t));
    }
    Nxc2Header req{};
    req.magic = kNxc2MagicReq;
    req.version = kNxc2Version;
    req.op = static_cast<uint8_t>(Nxc2Op::DenseLinear);
    req.req_id = impl_->next_req_id.fetch_add(1u, std::memory_order_relaxed);
    req.m_tokens = M;
    req.hidden_dim = cols;
    req.ffn_dim = rows;
    req.aux_u64 = tensor_id;
    req.payload_bytes = payload_sz;
    Nxc2Header rsp{};
    std::vector<uint8_t> rsp_buf;
    const auto t0 = SteadyClock::now();
    bool ok = false;
    {
        std::lock_guard<std::mutex> iolk(peer.io_mu);
        if (peer.alive.load(std::memory_order_acquire)) {
            ok = peer.rpc_locked(req, payload_ptr, rsp, rsp_buf, impl_->cfg.rpc_timeout_ms);
            if (!ok) peer.close_transport_locked();
        }
    }
    const double rpc_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
    const size_t expect_y = static_cast<size_t>(M) * static_cast<size_t>(rows) * sizeof(float);
    if (!ok || rsp.status != static_cast<uint16_t>(Nxc2Status::Ok) || rsp_buf.size() != expect_y) {
        impl_->cloud_failovers.fetch_add(1u, std::memory_order_relaxed);
        if (err_out) *err_out = "dense_linear_universal: worker RPC failed or shard missing";
        return false;
    }
    std::memcpy(y_f32, rsp_buf.data(), expect_y);
    impl_->cloud_dispatches.fetch_add(1u, std::memory_order_relaxed);
    impl_->cloud_expert_hits.fetch_add(1u, std::memory_order_relaxed);
    impl_->wire_bytes_tx.fetch_add(sizeof(req) + req.payload_bytes, std::memory_order_relaxed);
    impl_->wire_bytes_rx.fetch_add(sizeof(rsp) + rsp_buf.size(), std::memory_order_relaxed);
    impl_->total_rpc_us.fetch_add(static_cast<uint64_t>(rpc_ms * 1000.0), std::memory_order_relaxed);
    impl_->total_comp_us.fetch_add(static_cast<uint64_t>(static_cast<double>(rsp.compute_ms) * 1000.0),
                                   std::memory_order_relaxed);
    return true;
}

void NexusCloudFabric::refresh_workers() noexcept {
    if (!impl_ || !impl_->initialized) return;
    for (auto& p : impl_->peers) {
        if (!p) continue;
        std::lock_guard<std::mutex> lk(p->io_mu);
        if (!p->alive.load(std::memory_order_acquire)) {
            (void)impl_->probe_peer_locked(*p);
        }
    }
}

NexusCloudStats NexusCloudFabric::stats() const noexcept {
    NexusCloudStats st{};
    if (!impl_) return st;
    st.workers_configured = static_cast<uint32_t>(impl_->peers.size());
    for (const auto& p : impl_->peers) {
        if (!p) continue;
        if (p->alive.load(std::memory_order_acquire)) {
            ++st.workers_alive;
            st.remote_capacity_slots += p->capacity_slots.load(std::memory_order_relaxed);
            st.remote_occupied_slots += p->occupied_slots.load(std::memory_order_relaxed);
        }
    }
    st.cloud_expert_hits = impl_->cloud_expert_hits.load(std::memory_order_relaxed);
    st.cloud_dispatches = impl_->cloud_dispatches.load(std::memory_order_relaxed);
    st.cloud_replications_sent = impl_->cloud_replications_sent.load(std::memory_order_relaxed);
    st.cloud_replications_dropped = impl_->cloud_replications_dropped.load(std::memory_order_relaxed);
    st.cloud_failovers = impl_->cloud_failovers.load(std::memory_order_relaxed);
    st.bytes_saved_nvme = impl_->bytes_saved_nvme.load(std::memory_order_relaxed);
    st.wire_bytes_tx = impl_->wire_bytes_tx.load(std::memory_order_relaxed);
    st.wire_bytes_rx = impl_->wire_bytes_rx.load(std::memory_order_relaxed);
    if (st.cloud_dispatches > 0u) {
        st.avg_rpc_ms = (static_cast<double>(impl_->total_rpc_us.load(std::memory_order_relaxed)) / 1000.0) /
                        static_cast<double>(st.cloud_dispatches);
        st.avg_worker_compute_ms =
            (static_cast<double>(impl_->total_comp_us.load(std::memory_order_relaxed)) / 1000.0) /
            static_cast<double>(st.cloud_dispatches);
    }
    return st;
}

// ============================================================================
// Exhaustive C++20 Unit Test Suite (AVX2 Parity + TCP + Win32 SHM + Failover)
// ============================================================================

bool run_nexus_cloud_fabric_cpu_tests(std::string* report_out) {
    std::ostringstream oss;
    bool all_ok = true;
    auto check = [&](const char* name, bool ok, const std::string& detail = {}) {
        oss << "  [" << (ok ? "PASS" : "FAIL") << "] " << name;
        if (!detail.empty()) oss << " (" << detail << ")";
        oss << "\n";
        if (!ok) all_ok = false;
    };

    constexpr uint32_t H = 64u;
    constexpr uint32_t F = 32u;
    constexpr uint32_t L = 2u;
    constexpr uint32_t E = 8u;
    constexpr int32_t M = 5;
    constexpr int32_t TOPK = 2;
    const size_t gb = klt3::nexus_x12_gate_bytes(H, F);
    const size_t db = klt3::nexus_x12_down_bytes(H, F);
    const size_t slot_b = klt3::nexus_x12_expert_total_bytes(H, F);

    auto make_synthetic_expert = [&](uint32_t seed) -> std::vector<uint8_t> {
        std::vector<uint8_t> blob(slot_b, 0u);
        auto fill_bf16 = [&](size_t n, uint32_t s) {
            std::vector<uint16_t> w(n);
            uint32_t x = s * 2654435761u + 12345u;
            for (size_t i = 0; i < n; ++i) {
                x = x * 1664525u + 1013904223u;
                const float fv = (static_cast<float>(static_cast<int32_t>(x >> 16) - 32768) / 32768.0f) * 0.25f;
                w[i] = f32_to_bf16_rne(fv);
            }
            return w;
        };
        const auto wg = fill_bf16(static_cast<size_t>(F) * H, seed * 3u + 1u);
        const auto wu = fill_bf16(static_cast<size_t>(F) * H, seed * 3u + 2u);
        const auto wd = fill_bf16(static_cast<size_t>(H) * F, seed * 3u + 3u);
        (void)klt3::nexus_x12_encode_bf16_fixed(wg.data(), F, H, blob.data(), gb);
        (void)klt3::nexus_x12_encode_bf16_fixed(wu.data(), F, H, blob.data() + gb, gb);
        (void)klt3::nexus_x12_encode_bf16_fixed(wd.data(), H, F, blob.data() + gb * 2u, db);
        return blob;
    };

    const auto exp2 = make_synthetic_expert(2u);
    const auto exp5 = make_synthetic_expert(5u);

    std::vector<float> X(static_cast<size_t>(M) * H);
    for (size_t i = 0; i < X.size(); ++i) {
        // Exact BF16-representable inputs so wire BF16 conversion has 0 rounding error!
        const float raw = std::sin(static_cast<float>(i) * 0.137f) * 0.7f;
        const uint16_t b = f32_to_bf16_rne(raw);
        const uint32_t bits = static_cast<uint32_t>(b) << 16u;
        std::memcpy(&X[i], &bits, sizeof(float));
    }

    // 1. AVX2 vs Scalar BF16-X12 SwiGLU parity test
    {
        const auto ptrs = klt3::make_coalesced_nexus_x12_expert(exp2.data(), static_cast<int>(H), static_cast<int>(F));
        std::vector<const float*> xp(M);
        std::vector<float> inter_sc(static_cast<size_t>(M) * F, 0.0f);
        std::vector<float> inter_av(static_cast<size_t>(M) * F, 0.0f);
        std::vector<float*> ip_sc(M), ip_av(M);
        std::vector<float> y_sc(static_cast<size_t>(M) * H, 0.0f);
        std::vector<float> y_av(static_cast<size_t>(M) * H, 0.0f);
        std::vector<float*> yp_sc(M), yp_av(M);
        std::vector<float> ws(M, 0.65f);
        for (int t = 0; t < M; ++t) {
            xp[t] = X.data() + static_cast<size_t>(t) * H;
            ip_sc[t] = inter_sc.data() + static_cast<size_t>(t) * F;
            ip_av[t] = inter_av.data() + static_cast<size_t>(t) * F;
            yp_sc[t] = y_sc.data() + static_cast<size_t>(t) * H;
            yp_av[t] = y_av.data() + static_cast<size_t>(t) * H;
        }
        kernels::nexus_x12_expert_gate_up_swiglu_batch_scalar(ptrs.gate, ptrs.up, xp.data(), ip_sc.data(), M, H, 0, F);
        kernels::nexus_x12_expert_down_batch_scalar(ptrs.down, ip_sc.data(), ws.data(), yp_sc.data(), M, F, 0, H, true);
        if (kernels::cpu_supports_avx2_fma()) {
            kernels::nexus_x12_expert_gate_up_swiglu_batch_avx2(ptrs.gate, ptrs.up, xp.data(), ip_av.data(), M, H, 0, F);
            kernels::nexus_x12_expert_down_batch_avx2(ptrs.down, ip_av.data(), ws.data(), yp_av.data(), M, F, 0, H, true);
            float max_diff = 0.0f;
            for (size_t i = 0; i < y_sc.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(y_sc[i] - y_av[i]));
            }
            check("nexus_x12_avx2_vs_scalar_parity", max_diff < 1e-5f, "max_diff=" + std::to_string(max_diff));
        } else {
            check("nexus_x12_avx2_vs_scalar_parity", true, "no AVX2 on host, skipped");
        }
    }

    // Reference output for layer=1, experts={2, 5}
    std::vector<int32_t> eids_host(static_cast<size_t>(M) * TOPK);
    std::vector<float> ew_host(static_cast<size_t>(M) * TOPK);
    for (int t = 0; t < M; ++t) {
        eids_host[static_cast<size_t>(t) * TOPK + 0] = 2;
        ew_host[static_cast<size_t>(t) * TOPK + 0] = 0.6f;
        eids_host[static_cast<size_t>(t) * TOPK + 1] = 5;
        ew_host[static_cast<size_t>(t) * TOPK + 1] = 0.4f;
    }
    std::vector<float> y_ref(static_cast<size_t>(M) * H, 0.0f);
    auto run_ref_expert = [&](const std::vector<uint8_t>& blob, float w, bool ovw) {
        const auto ptrs = klt3::make_coalesced_nexus_x12_expert(blob.data(), static_cast<int>(H), static_cast<int>(F));
        std::vector<const float*> xp(M);
        std::vector<float> inter(static_cast<size_t>(M) * F, 0.0f);
        std::vector<float*> ip(M), yp(M);
        std::vector<float> ws(M, w);
        for (int t = 0; t < M; ++t) {
            xp[t] = X.data() + static_cast<size_t>(t) * H;
            ip[t] = inter.data() + static_cast<size_t>(t) * F;
            yp[t] = y_ref.data() + static_cast<size_t>(t) * H;
        }
        kernels::nexus_x12_expert_gate_up_swiglu_batch_scalar(ptrs.gate, ptrs.up, xp.data(), ip.data(), M, H, 0, F);
        kernels::nexus_x12_expert_down_batch_scalar(ptrs.down, ip.data(), ws.data(), yp.data(), M, F, 0, H, ovw);
    };
    run_ref_expert(exp2, 0.6f, true);
    run_ref_expert(exp5, 0.4f, false);

    // 2. Live TCP + Win32 SHM Dual-Worker Local Cloud parity + async replication + failover test!
    Nxc2WorkerServer tcp_worker;
    Nxc2WorkerServer shm_worker;
    Nxc2WorkerConfig wcfg_tcp{};
    wcfg_tcp.bind_host = "127.0.0.1";
    wcfg_tcp.tcp_port = 0;
    wcfg_tcp.tcp_ephemeral = true;
    wcfg_tcp.n_layers = L;
    wcfg_tcp.n_experts = E;
    wcfg_tcp.hidden_dim = H;
    wcfg_tcp.ffn_dim = F;
    wcfg_tcp.expert_slot_bytes = slot_b;
    wcfg_tcp.ram_budget_bytes = slot_b * 16u;
    wcfg_tcp.compute_threads = 2u;

    const std::string shm_tag = "UnitTest_" + std::to_string(nexus_get_pid());
    Nxc2WorkerConfig wcfg_shm = wcfg_tcp;
    wcfg_shm.tcp_ephemeral = false;
    wcfg_shm.shm_name = shm_tag;

    std::string werr;
    const bool started_both = tcp_worker.start(wcfg_tcp, &werr) && shm_worker.start(wcfg_shm, &werr);
    check("nexus_cloud_dual_worker_start", started_both, werr);

    if (started_both) {
        const uint16_t port = tcp_worker.stats().bound_tcp_port;
        // Preload expert 2 on TCP worker, expert 5 on SHM worker -> tests parallel hybrid TCP + SHM split!
        const bool pre_ok =
            tcp_worker.preload_expert(1u, 2u, exp2.data(), exp2.size()) &&
            shm_worker.preload_expert(1u, 5u, exp5.data(), exp5.size());
        check("nexus_cloud_preload_experts", pre_ok);

        NexusCloudFabric fabric;
        NexusCloudConfig fcfg{};
        fcfg.endpoints = {"tcp://127.0.0.1:" + std::to_string(port), "shm://" + shm_tag};
        fcfg.n_layers = L;
        fcfg.n_experts = E;
        fcfg.hidden_dim = H;
        fcfg.ffn_dim = F;
        fcfg.expert_slot_bytes = slot_b;
        fcfg.force_remote_always = true;
        fcfg.rpc_timeout_ms = 1000u;

        std::string ferr;
        const bool finit = fabric.init(fcfg, &ferr);
        check("nexus_cloud_fabric_init", finit && fabric.stats().workers_alive == 2u, ferr);

        if (finit) {
            const uint16_t misses[2] = {2u, 5u};
            CloudMoeDispatchPlan plan{};
            const bool planned = fabric.plan_layer_dispatch(
                1u, misses, 2u, eids_host.data(), ew_host.data(), M, TOPK, plan);
            auto tk = fabric.dispatch_async(1u, X.data(), M, plan);
            std::vector<float> y_cloud(static_cast<size_t>(M) * H, 0.0f);
            bool any_w = false;
            std::vector<uint16_t> failed_eids;
            const bool col_ok = fabric.collect_and_accumulate(tk, y_cloud.data(), M, any_w, failed_eids);
            float max_diff = 0.0f;
            for (size_t i = 0; i < y_ref.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(y_ref[i] - y_cloud[i]));
            }
            check("nexus_cloud_tcp_plus_shm_exact_parity",
                  planned && col_ok && any_w && failed_eids.empty() && max_diff < 1e-4f,
                  "max_diff=" + std::to_string(max_diff) + " hits=" + std::to_string(fabric.stats().cloud_expert_hits));

            // 3. Background async virtual RAM replication (`OP_EXPERT_PUT`)
            const auto exp7 = make_synthetic_expert(7u);
            fabric.enqueue_background_replicate(0u, 7u, exp7.data(), exp7.size());
            for (int w = 0; w < 40 && fabric.stats().cloud_replications_sent == 0u; ++w) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            check("nexus_cloud_async_virtual_ram_replicate",
                  fabric.stats().cloud_replications_sent >= 1u,
                  "sent=" + std::to_string(fabric.stats().cloud_replications_sent));

            // 4. Universal Model-Agnostic Dense Linear test (e.g. Video Diffusion DiT / Flux / Dense LLM)
            {
                constexpr uint32_t U_M = 4u, U_N = 48u, U_K = 64u;
                std::vector<uint16_t> w_bf16(static_cast<size_t>(U_N) * U_K);
                uint32_t sx = 0x51A7BEEFu;
                for (size_t i = 0; i < w_bf16.size(); ++i) {
                    sx = sx * 1664525u + 1013904223u;
                    w_bf16[i] = f32_to_bf16_rne(((static_cast<float>(sx >> 16) / 65535.0f) - 0.5f) * 0.4f);
                }
                std::vector<float> ux(static_cast<size_t>(U_M) * U_K);
                for (size_t i = 0; i < ux.size(); ++i) {
                    const uint16_t b = f32_to_bf16_rne(std::cos(static_cast<float>(i) * 0.21f) * 0.8f);
                    const uint32_t bits = static_cast<uint32_t>(b) << 16u;
                    std::memcpy(&ux[i], &bits, sizeof(float));
                }
                std::vector<float> uy_ref(static_cast<size_t>(U_M) * U_N, 0.0f);
                for (uint32_t t = 0; t < U_M; ++t) {
                    for (uint32_t n = 0; n < U_N; ++n) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < U_K; ++k) {
                            const uint32_t wb = static_cast<uint32_t>(w_bf16[static_cast<size_t>(n) * U_K + k]) << 16u;
                            float wf = 0.0f;
                            std::memcpy(&wf, &wb, sizeof(float));
                            acc += ux[static_cast<size_t>(t) * U_K + k] * wf;
                        }
                        uy_ref[static_cast<size_t>(t) * U_N + n] = acc;
                    }
                }
                std::vector<float> uy_cloud(static_cast<size_t>(U_M) * U_N, 0.0f);
                std::string uerr;
                const bool u_ok =
                    fabric.put_universal_tensor_bf16(0xD1700001ULL, w_bf16.data(), U_N, U_K, &uerr) &&
                    fabric.dense_linear_universal(0xD1700001ULL, ux.data(), uy_cloud.data(), U_M, U_N, U_K, &uerr);
                float u_diff = 0.0f;
                for (size_t i = 0; i < uy_ref.size(); ++i) {
                    u_diff = std::max(u_diff, std::fabs(uy_ref[i] - uy_cloud[i]));
                }
                check("nexus_cloud_universal_dense_video_dit_parity", u_ok && u_diff < 1e-4f,
                      "max_diff=" + std::to_string(u_diff) + (uerr.empty() ? "" : (" " + uerr)));
            }

            // 5. Live Failover: stop TCP worker mid-session -> verify clean failover reporting of expert 2!
            tcp_worker.stop();
            CloudMoeDispatchPlan plan2{};
            (void)fabric.plan_layer_dispatch(1u, misses, 2u, eids_host.data(), ew_host.data(), M, TOPK, plan2);
            auto tk2 = fabric.dispatch_async(1u, X.data(), M, plan2);
            std::vector<float> y_fail(static_cast<size_t>(M) * H, 0.0f);
            bool any_w2 = false;
            std::vector<uint16_t> failed2;
            (void)fabric.collect_and_accumulate(tk2, y_fail.data(), M, any_w2, failed2);
            const bool failover_ok =
                any_w2 && (failed2.size() == 1u) && (failed2[0] == 2u) &&
                (fabric.stats().cloud_failovers >= 1u);
            check("nexus_cloud_transparent_failover", failover_ok,
                  "failed_eids=" + std::to_string(failed2.size()));
        }
        fabric.shutdown();
    }
    tcp_worker.stop();
    shm_worker.stop();

    // 6. Zero-trust NXC2 0x10..0x18 E2E self-test (AuthHandshake, NxarPut/Get, CrdtGossip, NexterJob, PipelineForward)
    {
        auto st_sha256 = [](const void* data, size_t len) -> std::array<uint8_t, 32> {
            klt3::Sha256 h;
            if (data && len > 0u) h.update(data, len);
            return h.finalize();
        };
        auto st_hmac2 = [&](const uint8_t* key, size_t key_len,
                            const void* p1, size_t l1, const void* p2, size_t l2) -> std::array<uint8_t, 32> {
            uint8_t kb[64]{};
            if (key_len > 64u) {
                const auto hk = st_sha256(key, key_len);
                std::memcpy(kb, hk.data(), 32u);
            } else if (key && key_len > 0u) {
                std::memcpy(kb, key, key_len);
            }
            uint8_t ip[64], op[64];
            for (size_t i = 0; i < 64u; ++i) {
                ip[i] = static_cast<uint8_t>(kb[i] ^ 0x36u);
                op[i] = static_cast<uint8_t>(kb[i] ^ 0x5Cu);
            }
            klt3::Sha256 in;
            in.update(ip, 64u);
            if (p1 && l1 > 0u) in.update(p1, l1);
            if (p2 && l2 > 0u) in.update(p2, l2);
            const auto ih = in.finalize();
            klt3::Sha256 out;
            out.update(op, 64u);
            out.update(ih.data(), ih.size());
            return out.finalize();
        };
        auto st_hkdf = [&](const uint8_t* ikm, size_t ikm_len,
                           const std::string& salt, const std::string& info) -> std::array<uint8_t, 32> {
            const auto prk = st_hmac2(reinterpret_cast<const uint8_t*>(salt.data()), salt.size(), ikm, ikm_len, nullptr, 0u);
            const uint8_t one = 1u;
            return st_hmac2(prk.data(), prk.size(), info.data(), info.size(), &one, 1u);
        };
        auto extract_json_str = [](const std::string& js, const std::string& key) -> std::string {
            const std::string pat = "\"" + key + "\":\"";
            const size_t p = js.find(pat);
            if (p == std::string::npos) return {};
            const size_t st = p + pat.size();
            const size_t en = js.find('"', st);
            return (en == std::string::npos) ? std::string{} : js.substr(st, en - st);
        };

#pragma pack(push, 1)
        struct StAad {
            uint32_t magic;
            uint8_t op;
            uint64_t req_id;
            uint32_t layer_id, expert_id, m_tokens, hidden_dim, ffn_dim, n_routes;
            uint16_t status;
            uint64_t aux_u64;
        };
#pragma pack(pop)
        auto make_aad = [](const Nxc2Header& h) -> StAad {
            return StAad{h.magic, h.op, h.req_id, h.layer_id, h.expert_id,
                         h.m_tokens, h.hidden_dim, h.ffn_dim, h.n_routes, h.status, h.aux_u64};
        };

        struct AuthClient {
            NexusSock sock = kInvalidSock;
            std::array<uint8_t, 32> skey{};
            uint64_t rid = 1u;

            ~AuthClient() {
                if (sock != kInvalidSock) nexus_close_sock(sock);
            }
            bool connect_auth(uint16_t port, const std::string& cid, const std::string& secret,
                              const decltype(st_sha256)& sha_fn,
                              const decltype(st_hmac2)& hm_fn,
                              const decltype(st_hkdf)& hk_fn,
                              const decltype(extract_json_str)& jstr) {
                sock = nexus_tcp_connect_nodelay("127.0.0.1", port, 2000u);
                if (sock == kInvalidSock) return false;
                const auto psk = sha_fn(secret.data(), secret.size());
                const std::string nonce = "0102030405060708" + cid;
                const double ts = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
                char tb[64];
                std::snprintf(tb, sizeof(tb), "%.3f", ts);
                const std::string tx = cid + "|" + nonce + "|" + tb;
                const auto cmac = hm_fn(psk.data(), psk.size(), tx.data(), tx.size(), nullptr, 0u);
                const std::string body = "{\"node_id\":\"" + cid + "\",\"nonce\":\"" + nonce +
                                         "\",\"timestamp\":" + tb +
                                         ",\"scopes\":[\"*\"],\"mac_scheme\":\"hmac_sha256\",\"client_mac\":\"" +
                                         klt3::bytes_to_hex(cmac.data(), cmac.size()) + "\"}";
                Nxc2Header req{};
                req.magic = kNxc2MagicReq;
                req.version = kNxc2Version;
                req.op = static_cast<uint8_t>(Nxc2Op::AuthHandshake);
                req.req_id = rid++;
                req.payload_bytes = static_cast<uint32_t>(body.size());
                Nxc2Header rsp{};
                if (!send_exact_to(sock, &req, sizeof(req)) ||
                    !send_exact_to(sock, body.data(), body.size()) ||
                    !recv_exact_to(sock, &rsp, sizeof(rsp)) ||
                    rsp.status != static_cast<uint16_t>(Nxc2Status::Ok)) {
                    return false;
                }
                std::string rbuf(rsp.payload_bytes, '\0');
                if (rsp.payload_bytes > 0u && !recv_exact_to(sock, rbuf.data(), rsp.payload_bytes)) return false;
                const std::string sn = jstr(rbuf, "server_nonce");
                if (sn.empty()) return false;
                skey = hk_fn(psk.data(), psk.size(), nonce + ":" + sn, "nxc2-session-v1");
                return true;
            }
            bool rpc(Nxc2Op op, Nxc2Header req, const uint8_t* p, size_t n,
                     Nxc2Header& rsp, std::vector<uint8_t>& out,
                     const decltype(st_hmac2)& hm_fn, const decltype(make_aad)& aad_fn) {
                req.magic = kNxc2MagicReq;
                req.version = kNxc2Version;
                req.op = static_cast<uint8_t>(op);
                req.req_id = rid++;
                req.reserved |= kNxc2FlagSigned;
                const auto aad = aad_fn(req);
                const auto tag = hm_fn(skey.data(), skey.size(), &aad, sizeof(aad), p, n);
                std::vector<uint8_t> wire(1u + kNxc2HmacTagBytes + n);
                wire[0] = kNxc2SigSchemeHmacSha256;
                std::memcpy(wire.data() + 1u, tag.data(), kNxc2HmacTagBytes);
                if (p && n > 0u) std::memcpy(wire.data() + 1u + kNxc2HmacTagBytes, p, n);
                req.payload_bytes = static_cast<uint32_t>(wire.size());
                if (!send_exact_to(sock, &req, sizeof(req)) || !send_exact_to(sock, wire.data(), wire.size()) ||
                    !recv_exact_to(sock, &rsp, sizeof(rsp))) {
                    return false;
                }
                std::vector<uint8_t> raw(rsp.payload_bytes);
                if (rsp.payload_bytes > 0u && !recv_exact_to(sock, raw.data(), rsp.payload_bytes)) return false;
                if ((rsp.reserved & kNxc2FlagSigned) && raw.size() >= 1u + kNxc2HmacTagBytes) {
                    out.assign(raw.begin() + static_cast<ptrdiff_t>(1u + kNxc2HmacTagBytes), raw.end());
                } else {
                    out.swap(raw);
                }
                return true;
            }
        };

        const std::string sec = "nexus-v38-selftest-psk";
        Nxc2WorkerServer wA, wB;
        Nxc2WorkerConfig cfgA{};
        cfgA.bind_host = "127.0.0.1";
        cfgA.tcp_port = 0u;
        cfgA.tcp_ephemeral = true;
        cfgA.n_layers = L;
        cfgA.n_experts = E;
        cfgA.hidden_dim = H;
        cfgA.ffn_dim = F;
        cfgA.expert_slot_bytes = slot_b;
        cfgA.ram_budget_bytes = slot_b * 16u;
        cfgA.compute_threads = 2u;
        cfgA.require_auth = true;
        cfgA.cluster_secret = sec;
        cfgA.node_id = "auth-A";
        Nxc2WorkerConfig cfgB = cfgA;
        cfgB.node_id = "auth-B";

        std::string aerr;
        const bool ok_ab = wA.start(cfgA, &aerr) && wB.start(cfgB, &aerr);
        check("nxc2_v38_auth_workers_start", ok_ab, aerr);
        if (ok_ab) {
            AuthClient cA, cB;
            const bool h_ok = cA.connect_auth(wA.stats().bound_tcp_port, "cliA", sec, st_sha256, st_hmac2, st_hkdf, extract_json_str) &&
                              cB.connect_auth(wB.stats().bound_tcp_port, "cliB", sec, st_sha256, st_hmac2, st_hkdf, extract_json_str);
            check("nxc2_0x10_auth_handshake", h_ok);

            if (h_ok) {
                Nxc2Header rsp{};
                std::vector<uint8_t> out;

                // Compact OP_PING (bit 13)
                Nxc2Header preq{};
                preq.reserved = static_cast<uint16_t>(1u << 13u);
                const bool ping_ok = cA.rpc(Nxc2Op::Ping, preq, nullptr, 0u, rsp, out, st_hmac2, make_aad) &&
                                     rsp.status == static_cast<uint16_t>(Nxc2Status::Ok) &&
                                     std::string(out.begin(), out.end()).find("\"ok\":1") != std::string::npos;
                check("nxc2_ping_compact", ping_ok);

                // 0x14 / 0x15 NxarPut + NxarGet round-trip
                const std::string nk = "st_blob_0";
                const std::string nd = "DESC";
                const std::string nb = "NEXUS_V38_NXAR_PAYLOAD";
                std::vector<uint8_t> nput(8u + nk.size() + nd.size() + nb.size());
                const uint16_t kl = static_cast<uint16_t>(nk.size()), dl = static_cast<uint16_t>(nd.size());
                const uint32_t bl = static_cast<uint32_t>(nb.size());
                std::memcpy(nput.data(), &kl, 2u);
                std::memcpy(nput.data() + 2u, &dl, 2u);
                std::memcpy(nput.data() + 4u, &bl, 4u);
                std::memcpy(nput.data() + 8u, nk.data(), nk.size());
                std::memcpy(nput.data() + 8u + nk.size(), nd.data(), nd.size());
                std::memcpy(nput.data() + 8u + nk.size() + nd.size(), nb.data(), nb.size());
                const bool np_ok = cA.rpc(Nxc2Op::NxarPut, Nxc2Header{}, nput.data(), nput.size(), rsp, out, st_hmac2, make_aad) &&
                                   rsp.status == static_cast<uint16_t>(Nxc2Status::Ok);
                const bool ng_ok = cA.rpc(Nxc2Op::NxarGet, Nxc2Header{}, reinterpret_cast<const uint8_t*>(nk.data()), nk.size(), rsp, out, st_hmac2, make_aad) &&
                                   rsp.status == static_cast<uint16_t>(Nxc2Status::Ok) &&
                                   out.size() == 8u + nd.size() + nb.size() &&
                                   std::memcmp(out.data() + 8u + nd.size(), nb.data(), nb.size()) == 0;
                check("nxc2_0x14_0x15_nxar_put_get", np_ok && ng_ok);

                // 0x12 CrdtGossip merge + digest short-circuit
                const std::string cmsg = "{\"entries\":{\"k1\":{\"value\":42,\"ts\":100.0,\"node_id\":\"cliA\"}}}";
                bool crdt_ok = cA.rpc(Nxc2Op::CrdtGossip, Nxc2Header{}, reinterpret_cast<const uint8_t*>(cmsg.data()), cmsg.size(), rsp, out, st_hmac2, make_aad) &&
                               rsp.status == static_cast<uint16_t>(Nxc2Status::Ok);
                const std::string cdig = extract_json_str(std::string(out.begin(), out.end()), "digest");
                const std::string cchk = "{\"digest\":\"" + cdig + "\"}";
                crdt_ok = crdt_ok && !cdig.empty() &&
                          cA.rpc(Nxc2Op::CrdtGossip, Nxc2Header{}, reinterpret_cast<const uint8_t*>(cchk.data()), cchk.size(), rsp, out, st_hmac2, make_aad) &&
                          std::string(out.begin(), out.end()).find("\"in_sync\":true") != std::string::npos;
                check("nxc2_0x12_crdt_gossip", crdt_ok);

                // 0x17 NexterJob LSD radix sort
                const std::string jmsg = "{\"job\":\"lsd_radix_sort\",\"args\":{\"values\":[9,-3,5,0,2]}}";
                const bool job_ok = cA.rpc(Nxc2Op::NexterJob, Nxc2Header{}, reinterpret_cast<const uint8_t*>(jmsg.data()), jmsg.size(), rsp, out, st_hmac2, make_aad) &&
                                    rsp.status == static_cast<uint16_t>(Nxc2Status::Ok) &&
                                    std::string(out.begin(), out.end()).find("[-3,0,2,5,9]") != std::string::npos;
                check("nxc2_0x17_nexter_job", job_ok);

                // 0x18 2-hop PipelineForward with BF16 hop & residual_add (rsv[0]=3) + N=0 DenseLinear infer
                constexpr uint32_t PD = 32u, PM = 2u;
                std::vector<uint16_t> w_id(static_cast<size_t>(PD) * PD, 0u);
                for (uint32_t r = 0; r < PD; ++r) w_id[static_cast<size_t>(r) * PD + r] = f32_to_bf16_rne(1.0f);
                std::vector<uint8_t> w_blob;
                (void)klt3::nexus_x12_encode_bf16_compact(w_id.data(), PD, PD, w_blob);
                Nxc2Header treq{};
                treq.aux_u64 = 0x51A00001ULL;
                treq.ffn_dim = PD;
                treq.hidden_dim = PD;
                const bool up_a = cA.rpc(Nxc2Op::TensorPut, treq, w_blob.data(), w_blob.size(), rsp, out, st_hmac2, make_aad) &&
                                  rsp.status == static_cast<uint16_t>(Nxc2Status::Ok);
                treq.aux_u64 = 0x51A00002ULL;
                const bool up_b = cB.rpc(Nxc2Op::TensorPut, treq, w_blob.data(), w_blob.size(), rsp, out, st_hmac2, make_aad) &&
                                  rsp.status == static_cast<uint16_t>(Nxc2Status::Ok);

                // Verify DenseLinear ffn_dim==0 auto-inference + kNxc2FlagFp32Y
                std::vector<float> px(static_cast<size_t>(PM) * PD, 1.0f);
                Nxc2Header dl0{};
                dl0.aux_u64 = 0x51A00001ULL;
                dl0.m_tokens = PM;
                dl0.hidden_dim = PD;
                dl0.ffn_dim = 0u;
                const bool infer_n_ok = cA.rpc(Nxc2Op::DenseLinear, dl0, reinterpret_cast<const uint8_t*>(px.data()), px.size() * sizeof(float), rsp, out, st_hmac2, make_aad) &&
                                        rsp.status == static_cast<uint16_t>(Nxc2Status::Ok) &&
                                        (rsp.flags & kNxc2FlagFp32Y) != 0u &&
                                        out.size() == px.size() * sizeof(float);
                check("nxc2_dense_linear_infer_n0", infer_n_ok);

                // 2-hop BF16 pipeline: stage0 (I*x + x = 2x), stage1 (I*2x + 2x = 4x)
                std::vector<uint16_t> px_bf(static_cast<size_t>(PM) * PD, f32_to_bf16_rne(1.0f));
                Nxc2StageDesc sd[2]{};
                std::snprintf(sd[0].host_port, sizeof(sd[0].host_port), "127.0.0.1:%u", wA.stats().bound_tcp_port);
                sd[0].tensor_id = 0x51A00001ULL; sd[0].rows = PD; sd[0].cols = PD; sd[0].op = static_cast<uint8_t>(Nxc2Op::DenseLinear); sd[0].rsv[0] = 3u;
                std::snprintf(sd[1].host_port, sizeof(sd[1].host_port), "127.0.0.1:%u", wB.stats().bound_tcp_port);
                sd[1].tensor_id = 0x51A00002ULL; sd[1].rows = PD; sd[1].cols = PD; sd[1].op = static_cast<uint8_t>(Nxc2Op::DenseLinear); sd[1].rsv[0] = 3u;
                const size_t raw_m = sizeof(Nxc2PipelineMeta) + 2u * sizeof(Nxc2StageDesc);
                const size_t act_off = (raw_m + 63u) & ~size_t(63u);
                Nxc2PipelineMeta pmeta{};
                pmeta.cur_stage = 0u;
                pmeta.n_stages = 2u;
                pmeta.ttl_hops = 8u;
                pmeta.act_dtype = 0u;  // BF16 preserved hop
                pmeta.act_bytes = static_cast<uint32_t>(px_bf.size() * sizeof(uint16_t));
                std::vector<uint8_t> pf_buf(act_off + pmeta.act_bytes, 0u);
                std::memcpy(pf_buf.data(), &pmeta, sizeof(pmeta));
                std::memcpy(pf_buf.data() + sizeof(pmeta), sd, sizeof(sd));
                std::memcpy(pf_buf.data() + act_off, px_bf.data(), pmeta.act_bytes);
                Nxc2Header pfreq{};
                pfreq.flags = kNxc2FlagFp32Y;
                pfreq.m_tokens = PM;
                pfreq.hidden_dim = PD;
                pfreq.ffn_dim = PD;
                bool pipe_ok = up_a && up_b &&
                               cA.rpc(Nxc2Op::PipelineForward, pfreq, pf_buf.data(), pf_buf.size(), rsp, out, st_hmac2, make_aad) &&
                               rsp.status == static_cast<uint16_t>(Nxc2Status::Ok) &&
                               out.size() == px.size() * sizeof(float);
                if (pipe_ok) {
                    const auto* yf = reinterpret_cast<const float*>(out.data());
                    for (size_t i = 0; i < px.size(); ++i) {
                        if (std::fabs(yf[i] - 4.0f) > 1e-4f) { pipe_ok = false; break; }
                    }
                }
                check("nxc2_0x18_pipeline_forward_2hop_bf16_residual", pipe_ok);
            }
        }
        wA.stop();
        wB.stop();
    }

    // 7. SHM v3 dual-ring zero-copy roundtrip + 0x10 Auth + 0x18 multi-hop boomerang & self-hop streaming
    {
        const std::string sec = "nexus-v39-shm-ring-psk";
        const std::string tagA = "V3A_" + std::to_string(nexus_get_pid());
        const std::string tagB = "V3B_" + std::to_string(nexus_get_pid());
        Nxc2WorkerServer sA, sB;
        Nxc2WorkerConfig cA{};
        cA.bind_host = "127.0.0.1";
        cA.tcp_port = 0u;
        cA.tcp_ephemeral = false;
        cA.shm_name = tagA;
        cA.n_layers = L;
        cA.n_experts = E;
        cA.hidden_dim = H;
        cA.ffn_dim = F;
        cA.expert_slot_bytes = slot_b;
        cA.ram_budget_bytes = slot_b * 16u;
        cA.compute_threads = 2u;
        cA.require_auth = true;
        cA.cluster_secret = sec;
        cA.node_id = "shm-v3-A";
        Nxc2WorkerConfig cB = cA;
        cB.shm_name = tagB;
        cB.node_id = "shm-v3-B";

        std::string serr;
        const bool ok_s = sA.start(cA, &serr) && sB.start(cB, &serr);
        check("nxc2_shmv3_workers_start", ok_s, serr);
        if (ok_s) {
            const bool pre_ok = sA.preload_expert(1u, 2u, exp2.data(), exp2.size()) &&
                                sB.preload_expert(1u, 5u, exp5.data(), exp5.size());
            NexusCloudFabric f3;
            NexusCloudConfig f3cfg{};
            f3cfg.endpoints = {"shm://" + tagA, "shm://" + tagB};
            f3cfg.n_layers = L;
            f3cfg.n_experts = E;
            f3cfg.hidden_dim = H;
            f3cfg.ffn_dim = F;
            f3cfg.expert_slot_bytes = slot_b;
            f3cfg.force_remote_always = true;
            f3cfg.rpc_timeout_ms = 2000u;
            f3cfg.require_auth = true;
            f3cfg.cluster_secret = sec;
            f3cfg.node_id = "shm-v3-coord";
            std::string f3err;
            const bool f3_ok = f3.init(f3cfg, &f3err) && f3.stats().workers_alive == 2u;
            check("nxc2_shmv3_auth_fabric_init", pre_ok && f3_ok, f3err);
            if (f3_ok) {
                const uint16_t misses[2] = {2u, 5u};
                CloudMoeDispatchPlan p3{};
                const bool planned = f3.plan_layer_dispatch(1u, misses, 2u, eids_host.data(), ew_host.data(), M, TOPK, p3);
                auto tk = f3.dispatch_async(1u, X.data(), M, p3);
                std::vector<float> y3(static_cast<size_t>(M) * H, 0.0f);
                bool any_w = false;
                std::vector<uint16_t> failed;
                const bool col_ok = f3.collect_and_accumulate(tk, y3.data(), M, any_w, failed);
                float max_d = 0.0f;
                for (size_t i = 0; i < y_ref.size(); ++i) max_d = std::max(max_d, std::fabs(y_ref[i] - y3[i]));
                check("nxc2_shmv3_auth_moe_roundtrip", planned && col_ok && any_w && failed.empty() && max_d < 1e-4f,
                      "max_diff=" + std::to_string(max_d));

                // Upload identity matrices for 0x18 SHM boomerang (A -> B -> A) and self-hop (A -> A)
                constexpr uint32_t PD = 32u, PM = 2u;
                std::vector<uint16_t> w_id(static_cast<size_t>(PD) * PD, 0u);
                for (uint32_t r = 0; r < PD; ++r) w_id[static_cast<size_t>(r) * PD + r] = f32_to_bf16_rne(1.0f);
                std::string uerr;
                const bool up_ok =
                    f3.put_universal_tensor_bf16(0x52000001ULL, w_id.data(), PD, PD, &uerr) &&
                    f3.put_universal_tensor_bf16(0x52000002ULL, w_id.data(), PD, PD, &uerr);
                // Put 0x52000001 on A and 0x52000002 on B directly via raw Peer RPC to guarantee placement.
                std::vector<uint8_t> w_blob;
                (void)klt3::nexus_x12_encode_bf16_compact(w_id.data(), PD, PD, w_blob);
                for (size_t pi = 0; pi < 2u; ++pi) {
                    auto& peer = *f3.impl_->peers[pi];
                    std::lock_guard<std::mutex> iolk(peer.io_mu);
                    Nxc2Header treq{};
                    treq.magic = kNxc2MagicReq;
                    treq.version = kNxc2Version;
                    treq.op = static_cast<uint8_t>(Nxc2Op::TensorPut);
                    treq.hidden_dim = PD;
                    treq.ffn_dim = PD;
                    treq.aux_u64 = (pi == 0u) ? 0x52000001ULL : 0x52000002ULL;
                    treq.payload_bytes = static_cast<uint32_t>(w_blob.size());
                    Nxc2Header trsp{};
                    std::vector<uint8_t> tb;
                    (void)peer.rpc_locked(treq, w_blob.data(), trsp, tb, 2000u);
                }

                // 3-hop streaming boomerang: shm://A -> shm://B -> shm://A (I*x + x repeated 3x => 8.0f)
                std::vector<uint16_t> px_bf(static_cast<size_t>(PM) * PD, f32_to_bf16_rne(1.0f));
                Nxc2StageDesc sd[3]{};
                std::snprintf(sd[0].host_port, sizeof(sd[0].host_port), "shm://%s", tagA.c_str());
                sd[0].tensor_id = 0x52000001ULL; sd[0].rows = PD; sd[0].cols = PD; sd[0].op = static_cast<uint8_t>(Nxc2Op::DenseLinear); sd[0].rsv[0] = 3u;
                std::snprintf(sd[1].host_port, sizeof(sd[1].host_port), "shm://%s", tagB.c_str());
                sd[1].tensor_id = 0x52000002ULL; sd[1].rows = PD; sd[1].cols = PD; sd[1].op = static_cast<uint8_t>(Nxc2Op::DenseLinear); sd[1].rsv[0] = 3u;
                std::snprintf(sd[2].host_port, sizeof(sd[2].host_port), "shm://%s", tagA.c_str());
                sd[2].tensor_id = 0x52000001ULL; sd[2].rows = PD; sd[2].cols = PD; sd[2].op = static_cast<uint8_t>(Nxc2Op::DenseLinear); sd[2].rsv[0] = 3u;
                const size_t raw_m3 = sizeof(Nxc2PipelineMeta) + 3u * sizeof(Nxc2StageDesc);
                const size_t act_off3 = (raw_m3 + 63u) & ~size_t(63u);
                Nxc2PipelineMeta pm3{};
                pm3.cur_stage = 0u;
                pm3.n_stages = 3u;
                pm3.ttl_hops = 8u;
                pm3.act_dtype = 0u;
                pm3.rsv0 = kNxc2PipeFlagStream | kNxc2PipeFlagCredits | kNxc2PipeFlagShmZeroCopy;
                pm3.act_bytes = static_cast<uint32_t>(px_bf.size() * sizeof(uint16_t));
                pm3.rsv = pack_pipe_stream_mb(7u, 3u);
                std::vector<uint8_t> pf3(act_off3 + pm3.act_bytes, 0u);
                std::memcpy(pf3.data(), &pm3, sizeof(pm3));
                std::memcpy(pf3.data() + sizeof(pm3), sd, sizeof(sd));
                std::memcpy(pf3.data() + act_off3, px_bf.data(), pm3.act_bytes);
                Nxc2Header pfreq{};
                pfreq.magic = kNxc2MagicReq;
                pfreq.version = kNxc2Version;
                pfreq.op = static_cast<uint8_t>(Nxc2Op::PipelineForward);
                pfreq.flags = kNxc2FlagFp32Y;
                pfreq.m_tokens = PM;
                pfreq.hidden_dim = PD;
                pfreq.ffn_dim = PD;
                pfreq.payload_bytes = static_cast<uint32_t>(pf3.size());
                Nxc2Header pfrsp{};
                std::vector<uint8_t> pfout;
                bool boom_ok = false;
                {
                    auto& peerA = *f3.impl_->peers[0];
                    std::lock_guard<std::mutex> iolk(peerA.io_mu);
                    boom_ok = up_ok && peerA.rpc_locked(pfreq, pf3.data(), pfrsp, pfout, 3000u) &&
                              pfrsp.status == static_cast<uint16_t>(Nxc2Status::Ok) &&
                              ((pfrsp.reserved & kNxc2FlagShmRef) != 0u) &&
                              pfout.size() == static_cast<size_t>(PM) * PD * sizeof(float);
                }
                if (boom_ok) {
                    const auto* yf = reinterpret_cast<const float*>(pfout.data());
                    for (size_t i = 0; i < static_cast<size_t>(PM) * PD; ++i) {
                        if (std::fabs(yf[i] - 8.0f) > 1e-4f) { boom_ok = false; break; }
                    }
                }
                check("nxc2_shmv3_0x18_boomerang_A_B_A", boom_ok);

                // 2-hop self-hop: shm://A -> shm://A (I*x + x repeated 2x => 4.0f)
                Nxc2StageDesc sd_self[2]{sd[0], sd[0]};
                const size_t raw_m2 = sizeof(Nxc2PipelineMeta) + 2u * sizeof(Nxc2StageDesc);
                const size_t act_off2 = (raw_m2 + 63u) & ~size_t(63u);
                Nxc2PipelineMeta pm2 = pm3;
                pm2.n_stages = 2u;
                std::vector<uint8_t> pf2(act_off2 + pm2.act_bytes, 0u);
                std::memcpy(pf2.data(), &pm2, sizeof(pm2));
                std::memcpy(pf2.data() + sizeof(pm2), sd_self, sizeof(sd_self));
                std::memcpy(pf2.data() + act_off2, px_bf.data(), pm2.act_bytes);
                pfreq.payload_bytes = static_cast<uint32_t>(pf2.size());
                pfout.clear();
                bool self_ok = false;
                {
                    auto& peerA = *f3.impl_->peers[0];
                    std::lock_guard<std::mutex> iolk(peerA.io_mu);
                    self_ok = peerA.rpc_locked(pfreq, pf2.data(), pfrsp, pfout, 3000u) &&
                              pfrsp.status == static_cast<uint16_t>(Nxc2Status::Ok) &&
                              pfout.size() == static_cast<size_t>(PM) * PD * sizeof(float);
                }
                if (self_ok) {
                    const auto* yf = reinterpret_cast<const float*>(pfout.data());
                    for (size_t i = 0; i < static_cast<size_t>(PM) * PD; ++i) {
                        if (std::fabs(yf[i] - 4.0f) > 1e-4f) { self_ok = false; break; }
                    }
                }
                check("nxc2_shmv3_0x18_self_hop_A_A", self_ok);
            }
            f3.shutdown();
        }
        sA.stop();
        sB.stop();
    }

    if (report_out) *report_out = oss.str();
    return all_ok;
}

}  // namespace nexus::cloud
