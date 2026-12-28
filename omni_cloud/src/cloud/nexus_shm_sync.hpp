#pragma once

// NEXUS v40.0 CHRONOS — Cross-Process SHM v3 Zero-Polling Synchronization
//
// Deduplicates Wait/Wake across WorkerPeer, Nxc2WorkerServer, and PeerForwardPool::Conn.
//   - Linux / Android (Bionic): shared FUTEX_WAIT / FUTEX_WAKE (NOT _PRIVATE) on all 6 atomics.
//   - Windows: same-process (owner_pid == GetCurrentProcessId()) stays on WaitOnAddress fast path;
//              cross-process uses named auto-reset Win32 Events with zero PulseEvent and
//              waiter-count gating so SetEvent is skipped when zero cross-process waiters sleep.
//   - Other POSIX: acquire-check + yield fallback.
//
// Never include this header from public ABI headers (keeps <windows.h> contained to .cpp files).

#include "cloud/nexus_cloud_fabric.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef _MSC_VER
#pragma comment(lib, "Synchronization.lib")
#endif
#elif defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace nexus::cloud {

// Bit-packed cross-process waiter counters inside Nxc2ShmRingControl::req_waiters / rsp_waiters.
// Preserves sizeof(Nxc2ShmRingControl) == 4416u and zero kernel syscalls when count == 0.
inline constexpr uint32_t kShmReqBellWaitUnit  = 1u;
inline constexpr uint32_t kShmReqBellWaitMask  = 0x000000FFu;  // [7:0]   worker waiting on req_bell
inline constexpr uint32_t kShmRspFreeWaitUnit  = 1u << 8u;
inline constexpr uint32_t kShmRspFreeWaitMask  = 0x0000FF00u;  // [15:8]  worker waiting on rsp_slot_free_bell
inline constexpr uint32_t kShmRspLargeWaitUnit = 1u << 16u;
inline constexpr uint32_t kShmRspLargeWaitMask = 0x00FF0000u;  // [23:16] worker waiting on rsp_large_busy

inline constexpr uint32_t kShmRspBellWaitUnit  = 1u;
inline constexpr uint32_t kShmRspBellWaitMask  = 0x00000FFFu;  // [11:0]  clients waiting on rsp_bell
inline constexpr uint32_t kShmReqFreeWaitUnit  = 1u << 12u;
inline constexpr uint32_t kShmReqFreeWaitMask  = 0x000FF000u;  // [19:12] clients waiting on req_slot_free_bell
inline constexpr uint32_t kShmReqLargeWaitUnit = 1u << 20u;
inline constexpr uint32_t kShmReqLargeWaitMask = 0x0FF00000u;  // [27:20] clients waiting on req_large_busy

inline uint32_t shm_remaining_ms(std::chrono::steady_clock::time_point deadline) noexcept {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) return 0u;
    const int64_t rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count() + 1;
    if (rem <= 0) return 1u;
    if (rem > static_cast<int64_t>(0x7FFFFFFFu)) return 0x7FFFFFFFu;
    return static_cast<uint32_t>(rem);
}

inline uint32_t shm_current_pid() noexcept {
#ifdef _WIN32
    return static_cast<uint32_t>(GetCurrentProcessId());
#else
    return static_cast<uint32_t>(::getpid());
#endif
}

inline std::string shm_sanitize_name(const std::string& raw) {
    std::string out;
    out.reserve(std::min<size_t>(raw.size(), 96u));
    for (unsigned char c : raw) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "default";
    if (out.size() > 96u) {
        uint64_t h = 0xCBF29CE484222325ull;
        for (unsigned char c : raw) {
            h ^= static_cast<uint64_t>(c);
            h *= 0x100000001B3ull;
        }
        char suf[20];
        std::snprintf(suf, sizeof(suf), "_%016llx", static_cast<unsigned long long>(h));
        out.resize(78u);
        out += suf;
    }
    return out;
}

inline std::string shm_ev_req_name(const std::string& san) {
    return "Local\\NexusCloudReqV3_" + san;
}
inline std::string shm_ev_req_free_name(const std::string& san) {
    return "Local\\NexusCloudReqFreeV3_" + san;
}
inline std::string shm_ev_rsp_free_name(const std::string& san) {
    return "Local\\NexusCloudRspFreeV3_" + san;
}
inline std::string shm_ev_req_large_name(const std::string& san) {
    return "Local\\NexusCloudReqLargeV3_" + san;
}
inline std::string shm_ev_rsp_large_name(const std::string& san) {
    return "Local\\NexusCloudRspLargeV3_" + san;
}
inline std::string shm_ev_stop_name(const std::string& san) {
    return "Local\\NexusCloudStopV3_" + san;
}
inline std::string shm_ev_rsp_sess_name(const std::string& san, uint32_t sid) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "_%u", sid);
    return "Local\\NexusCloudRspV3_" + san + buf;
}

#if defined(__linux__)
inline void shm_futex_wait_shared(std::atomic<uint32_t>* addr, uint32_t expected, uint32_t timeout_ms) noexcept {
    if (timeout_ms == 0u) return;
    struct timespec ts{};
    ts.tv_sec = static_cast<time_t>(timeout_ms / 1000u);
    ts.tv_nsec = static_cast<long>((timeout_ms % 1000u) * 1000000u);
    ::syscall(SYS_futex, static_cast<void*>(addr), FUTEX_WAIT, expected, &ts, nullptr, 0);
}
inline void shm_futex_wake_shared(std::atomic<uint32_t>* addr, bool wake_all) noexcept {
    ::syscall(SYS_futex, static_cast<void*>(addr), FUTEX_WAKE,
              wake_all ? INT32_MAX : 1, nullptr, nullptr, 0);
}
#endif

// Legacy v2 / generic fallback wait-wake (shared futex on Linux/Android, WaitOnAddress on Windows).
inline void shm_local_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected, uint32_t timeout_ms) noexcept {
#ifdef _WIN32
    uint32_t cmp = expected;
    const DWORD ms = (timeout_ms == 0u) ? 1u : static_cast<DWORD>(std::min<uint32_t>(timeout_ms, 0x7FFFFFFFu));
    WaitOnAddress(addr, &cmp, sizeof(uint32_t), ms);
#elif defined(__linux__)
    shm_futex_wait_shared(addr, expected, timeout_ms);
#else
    (void)timeout_ms;
    if (addr->load(std::memory_order_acquire) == expected) {
        std::this_thread::yield();
    }
#endif
}

inline void shm_local_wake_one_u32(std::atomic<uint32_t>* addr) noexcept {
#ifdef _WIN32
    WakeByAddressSingle(addr);
#elif defined(__linux__)
    shm_futex_wake_shared(addr, false);
#else
    (void)addr;
#endif
}

inline void shm_local_wake_all_u32(std::atomic<uint32_t>* addr) noexcept {
#ifdef _WIN32
    WakeByAddressAll(addr);
#elif defined(__linux__)
    shm_futex_wake_shared(addr, true);
#else
    (void)addr;
#endif
}

#ifdef _WIN32
inline void shm_win32_wait_bell(std::atomic<uint32_t>* addr,
                                uint32_t expected,
                                uint32_t timeout_ms,
                                std::atomic<uint32_t>* waiter_word,
                                uint32_t waiter_unit,
                                uint32_t waiter_mask,
                                HANDLE ev,
                                HANDLE stop_ev,
                                const std::atomic<uint32_t>* alive_flag) noexcept {
    if (timeout_ms == 0u) return;
    const DWORD ms = static_cast<DWORD>(std::min<uint32_t>(timeout_ms, 0x7FFFFFFFu));
    if (!ev) {
        if (addr->load(std::memory_order_acquire) == expected) {
            Sleep(std::min<DWORD>(ms, 1u));
        }
        return;
    }
    waiter_word->fetch_add(waiter_unit, std::memory_order_seq_cst);
    if (addr->load(std::memory_order_seq_cst) == expected &&
        (!alive_flag || alive_flag->load(std::memory_order_acquire) != 0u)) {
        if (stop_ev) {
            HANDLE hs[2] = {ev, stop_ev};
            (void)WaitForMultipleObjects(2u, hs, FALSE, ms);
        } else {
            (void)WaitForSingleObject(ev, ms);
        }
    }
    const uint32_t prev = waiter_word->fetch_sub(waiter_unit, std::memory_order_acq_rel);
    // Daisy-chain auto-reset wakeup so every sleeping waiter observes state changes or shutdown.
    if (((prev - waiter_unit) & waiter_mask) != 0u &&
        (addr->load(std::memory_order_acquire) != expected ||
         (alive_flag && alive_flag->load(std::memory_order_acquire) == 0u))) {
        SetEvent(ev);
    }
}

inline void shm_win32_wake_bell(std::atomic<uint32_t>* waiter_word,
                                uint32_t waiter_mask,
                                HANDLE ev) noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (ev && (waiter_word->load(std::memory_order_seq_cst) & waiter_mask) != 0u) {
        SetEvent(ev);
    }
}
#endif

// Per-client / forward-pool SHM v3 sync helper (RAII closes Win32 handles).
class ShmClientSync {
public:
    ShmClientSync() = default;
    ~ShmClientSync() { close(); }
    ShmClientSync(const ShmClientSync&) = delete;
    ShmClientSync& operator=(const ShmClientSync&) = delete;

    void open(const std::string& raw_name, uint32_t session_id, uint32_t owner_pid) noexcept {
        close();
        owner_pid_ = owner_pid;
        session_id_ = session_id;
#ifdef _WIN32
        const uint32_t my_pid = shm_current_pid();
        cross_proc_ = (owner_pid == 0u || owner_pid != my_pid);
        const std::string san = shm_sanitize_name(raw_name);
        // WaitOnAddress keys on process virtual address rather than the section object, so
        // separate MapViewOfFile views (even in the same process) must always use named Events.
        req_ev_ = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, shm_ev_req_name(san).c_str());
        rsp_free_ev_ = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, shm_ev_rsp_free_name(san).c_str());
        rsp_large_ev_ = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, shm_ev_rsp_large_name(san).c_str());
        req_free_ev_ = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, shm_ev_req_free_name(san).c_str());
        req_large_ev_ = OpenEventA(EVENT_MODIFY_STATE | SYNCHRONIZE, FALSE, shm_ev_req_large_name(san).c_str());
        stop_ev_ = OpenEventA(SYNCHRONIZE, FALSE, shm_ev_stop_name(san).c_str());
        rsp_ev_ = CreateEventA(nullptr, FALSE, FALSE, shm_ev_rsp_sess_name(san, session_id).c_str());
#else
        (void)raw_name;
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        auto ch = [](HANDLE& h) noexcept {
            if (h) {
                CloseHandle(h);
                h = nullptr;
            }
        };
        ch(req_ev_);
        ch(rsp_ev_);
        ch(req_free_ev_);
        ch(rsp_free_ev_);
        ch(req_large_ev_);
        ch(rsp_large_ev_);
        ch(stop_ev_);
        cross_proc_ = false;
#endif
        owner_pid_ = 0u;
        session_id_ = 0u;
    }

    void wake_req(Nxc2ShmRingControl* ring) noexcept {
#ifdef _WIN32
        shm_win32_wake_bell(&ring->req_waiters, kShmReqBellWaitMask, req_ev_);
#else
        shm_local_wake_one_u32(&ring->req_bell);
#endif
    }

    void wake_req_free(Nxc2ShmRingControl* ring) noexcept {
#ifdef _WIN32
        shm_win32_wake_bell(&ring->rsp_waiters, kShmReqFreeWaitMask, req_free_ev_);
#else
        shm_local_wake_all_u32(&ring->req_slot_free_bell);
#endif
    }

    void wake_rsp_free(Nxc2ShmRingControl* ring) noexcept {
#ifdef _WIN32
        shm_win32_wake_bell(&ring->req_waiters, kShmRspFreeWaitMask, rsp_free_ev_);
#else
        shm_local_wake_all_u32(&ring->rsp_slot_free_bell);
#endif
    }

    void wake_rsp_large(Nxc2ShmRingControl* ring) noexcept {
#ifdef _WIN32
        shm_win32_wake_bell(&ring->req_waiters, kShmRspLargeWaitMask, rsp_large_ev_);
#else
        shm_local_wake_one_u32(&ring->rsp_large_busy);
#endif
    }

    void wait_rsp(Nxc2ShmRingControl* ring, uint32_t expected_bell, uint32_t timeout_ms) noexcept {
#ifdef _WIN32
        shm_win32_wait_bell(&ring->rsp_bell, expected_bell, timeout_ms,
                            &ring->rsp_waiters, kShmRspBellWaitUnit, kShmRspBellWaitMask,
                            rsp_ev_, stop_ev_, &ring->worker_alive);
#else
        shm_local_wait_u32(&ring->rsp_bell, expected_bell, timeout_ms);
#endif
    }

    void wait_req_free(Nxc2ShmRingControl* ring, uint32_t expected_bell, uint32_t timeout_ms) noexcept {
#ifdef _WIN32
        shm_win32_wait_bell(&ring->req_slot_free_bell, expected_bell, timeout_ms,
                            &ring->rsp_waiters, kShmReqFreeWaitUnit, kShmReqFreeWaitMask,
                            req_free_ev_, stop_ev_, &ring->worker_alive);
#else
        shm_local_wait_u32(&ring->req_slot_free_bell, expected_bell, timeout_ms);
#endif
    }

    void wait_req_large(Nxc2ShmRingControl* ring, uint32_t expected_val, uint32_t timeout_ms) noexcept {
#ifdef _WIN32
        shm_win32_wait_bell(&ring->req_large_busy, expected_val, timeout_ms,
                            &ring->rsp_waiters, kShmReqLargeWaitUnit, kShmReqLargeWaitMask,
                            req_large_ev_, stop_ev_, &ring->worker_alive);
#else
        shm_local_wait_u32(&ring->req_large_busy, expected_val, timeout_ms);
#endif
    }

    bool is_cross_process() const noexcept {
#ifdef _WIN32
        return cross_proc_;
#else
        return true;
#endif
    }

private:
    uint32_t owner_pid_ = 0u;
    uint32_t session_id_ = 0u;
#ifdef _WIN32
    bool cross_proc_ = false;
    HANDLE req_ev_ = nullptr;
    HANDLE rsp_ev_ = nullptr;
    HANDLE req_free_ev_ = nullptr;
    HANDLE rsp_free_ev_ = nullptr;
    HANDLE req_large_ev_ = nullptr;
    HANDLE rsp_large_ev_ = nullptr;
    HANDLE stop_ev_ = nullptr;
#endif
};

// Server-side SHM v3 sync helper (owns server Win32 events + per-session response handle cache).
class ShmServerSync {
public:
    ShmServerSync() = default;
    ~ShmServerSync() { close(); }
    ShmServerSync(const ShmServerSync&) = delete;
    ShmServerSync& operator=(const ShmServerSync&) = delete;

    bool init(const std::string& raw_name) noexcept {
        close();
#ifdef _WIN32
        san_name_ = shm_sanitize_name(raw_name);
        req_ev_ = CreateEventA(nullptr, FALSE, FALSE, shm_ev_req_name(san_name_).c_str());
        req_free_ev_ = CreateEventA(nullptr, FALSE, FALSE, shm_ev_req_free_name(san_name_).c_str());
        rsp_free_ev_ = CreateEventA(nullptr, FALSE, FALSE, shm_ev_rsp_free_name(san_name_).c_str());
        req_large_ev_ = CreateEventA(nullptr, FALSE, FALSE, shm_ev_req_large_name(san_name_).c_str());
        rsp_large_ev_ = CreateEventA(nullptr, FALSE, FALSE, shm_ev_rsp_large_name(san_name_).c_str());
        stop_ev_ = CreateEventA(nullptr, TRUE, FALSE, shm_ev_stop_name(san_name_).c_str());
        if (stop_ev_) ResetEvent(stop_ev_);
        return req_ev_ && req_free_ev_ && rsp_free_ev_ && req_large_ev_ && rsp_large_ev_ && stop_ev_;
#else
        (void)raw_name;
        return true;
#endif
    }

    void wake_all_for_stop(Nxc2ShmRingControl* ring) noexcept {
        if (!ring) return;
        ring->worker_alive.store(0u, std::memory_order_release);
        ring->req_bell.fetch_add(1u, std::memory_order_seq_cst);
        ring->rsp_bell.fetch_add(1u, std::memory_order_seq_cst);
        ring->req_slot_free_bell.fetch_add(1u, std::memory_order_seq_cst);
        ring->rsp_slot_free_bell.fetch_add(1u, std::memory_order_seq_cst);
        ring->req_large_busy.store(0u, std::memory_order_seq_cst);
        ring->rsp_large_busy.store(0u, std::memory_order_seq_cst);
#ifdef _WIN32
        if (stop_ev_) SetEvent(stop_ev_);
        if (req_ev_) SetEvent(req_ev_);
        if (req_free_ev_) SetEvent(req_free_ev_);
        if (rsp_free_ev_) SetEvent(rsp_free_ev_);
        if (req_large_ev_) SetEvent(req_large_ev_);
        if (rsp_large_ev_) SetEvent(rsp_large_ev_);
        std::lock_guard<std::mutex> lk(rsp_ev_mu_);
        for (auto& kv : rsp_session_evs_) {
            if (kv.second) SetEvent(kv.second);
        }
#else
        shm_local_wake_all_u32(&ring->req_bell);
        shm_local_wake_all_u32(&ring->rsp_bell);
        shm_local_wake_all_u32(&ring->req_slot_free_bell);
        shm_local_wake_all_u32(&ring->rsp_slot_free_bell);
        shm_local_wake_all_u32(&ring->req_large_busy);
        shm_local_wake_all_u32(&ring->rsp_large_busy);
#endif
    }

    void close() noexcept {
#ifdef _WIN32
        {
            std::lock_guard<std::mutex> lk(rsp_ev_mu_);
            for (auto& kv : rsp_session_evs_) {
                if (kv.second) CloseHandle(kv.second);
            }
            rsp_session_evs_.clear();
        }
        auto ch = [](HANDLE& h) noexcept {
            if (h) {
                CloseHandle(h);
                h = nullptr;
            }
        };
        ch(req_ev_);
        ch(req_free_ev_);
        ch(rsp_free_ev_);
        ch(req_large_ev_);
        ch(rsp_large_ev_);
        ch(stop_ev_);
        san_name_.clear();
#endif
    }

    // Worker waits for req_bell (supports both same-process WaitOnAddress and cross-process Event).
    void wait_req(Nxc2ShmRingControl* ring,
                  uint32_t expected_bell,
                  uint32_t timeout_ms,
                  const std::atomic<bool>& running) noexcept {
#ifdef _WIN32
        if (timeout_ms == 0u || !running.load(std::memory_order_acquire)) return;
        const DWORD ms = static_cast<DWORD>(std::min<uint32_t>(timeout_ms, 0x7FFFFFFFu));
        if (!req_ev_) {
            uint32_t cmp = expected_bell;
            WaitOnAddress(&ring->req_bell, &cmp, sizeof(uint32_t), ms);
            return;
        }
        ring->req_waiters.fetch_add(kShmReqBellWaitUnit, std::memory_order_seq_cst);
        if (ring->req_bell.load(std::memory_order_seq_cst) == expected_bell &&
            running.load(std::memory_order_acquire)) {
            (void)WaitForSingleObject(req_ev_, ms);
        }
        const uint32_t prev = ring->req_waiters.fetch_sub(kShmReqBellWaitUnit, std::memory_order_acq_rel);
        if (!running.load(std::memory_order_acquire) && ((prev - kShmReqBellWaitUnit) & kShmReqBellWaitMask) != 0u) {
            SetEvent(req_ev_);
        }
#else
        (void)running;
        shm_local_wait_u32(&ring->req_bell, expected_bell, timeout_ms);
#endif
    }

    void wait_rsp_free(Nxc2ShmRingControl* ring, uint32_t expected_bell, uint32_t timeout_ms) noexcept {
#ifdef _WIN32
        if (timeout_ms == 0u) return;
        const DWORD ms = static_cast<DWORD>(std::min<uint32_t>(timeout_ms, 0x7FFFFFFFu));
        if (!rsp_free_ev_) {
            uint32_t cmp = expected_bell;
            WaitOnAddress(&ring->rsp_slot_free_bell, &cmp, sizeof(uint32_t), ms);
            return;
        }
        ring->req_waiters.fetch_add(kShmRspFreeWaitUnit, std::memory_order_seq_cst);
        if (ring->rsp_slot_free_bell.load(std::memory_order_seq_cst) == expected_bell) {
            (void)WaitForSingleObject(rsp_free_ev_, ms);
        }
        ring->req_waiters.fetch_sub(kShmRspFreeWaitUnit, std::memory_order_acq_rel);
#else
        shm_local_wait_u32(&ring->rsp_slot_free_bell, expected_bell, timeout_ms);
#endif
    }

    void wait_rsp_large(Nxc2ShmRingControl* ring, uint32_t expected_val, uint32_t timeout_ms) noexcept {
#ifdef _WIN32
        if (timeout_ms == 0u) return;
        const DWORD ms = static_cast<DWORD>(std::min<uint32_t>(timeout_ms, 0x7FFFFFFFu));
        if (!rsp_large_ev_) {
            uint32_t cmp = expected_val;
            WaitOnAddress(&ring->rsp_large_busy, &cmp, sizeof(uint32_t), ms);
            return;
        }
        ring->req_waiters.fetch_add(kShmRspLargeWaitUnit, std::memory_order_seq_cst);
        if (ring->rsp_large_busy.load(std::memory_order_seq_cst) == expected_val) {
            (void)WaitForSingleObject(rsp_large_ev_, ms);
        }
        ring->req_waiters.fetch_sub(kShmRspLargeWaitUnit, std::memory_order_acq_rel);
#else
        shm_local_wait_u32(&ring->rsp_large_busy, expected_val, timeout_ms);
#endif
    }

    void wake_req_local_on_stop() noexcept {
#ifdef _WIN32
        if (req_ev_) SetEvent(req_ev_);
#endif
    }

    void wake_req_free(Nxc2ShmRingControl* ring) noexcept {
#ifdef _WIN32
        shm_win32_wake_bell(&ring->rsp_waiters, kShmReqFreeWaitMask, req_free_ev_);
#else
        shm_local_wake_all_u32(&ring->req_slot_free_bell);
#endif
    }

    void wake_req_large(Nxc2ShmRingControl* ring) noexcept {
#ifdef _WIN32
        shm_win32_wake_bell(&ring->rsp_waiters, kShmReqLargeWaitMask, req_large_ev_);
#else
        shm_local_wake_one_u32(&ring->req_large_busy);
#endif
    }

    void wake_rsp(Nxc2ShmRingControl* ring, uint32_t session_id, bool wake_all_xproc = false) noexcept {
#ifdef _WIN32
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (wake_all_xproc && stop_ev_) SetEvent(stop_ev_);
        const uint32_t w = ring->rsp_waiters.load(std::memory_order_seq_cst);
        if ((w & kShmRspBellWaitMask) == 0u && !wake_all_xproc) return;
        std::lock_guard<std::mutex> lk(rsp_ev_mu_);
        if (wake_all_xproc) {
            for (auto& kv : rsp_session_evs_) {
                if (kv.second) SetEvent(kv.second);
            }
            return;
        }
        auto it = rsp_session_evs_.find(session_id);
        HANDLE ev = (it != rsp_session_evs_.end()) ? it->second : nullptr;
        if (!ev && !san_name_.empty()) {
            ev = OpenEventA(EVENT_MODIFY_STATE, FALSE, shm_ev_rsp_sess_name(san_name_, session_id).c_str());
            if (ev) {
                if (rsp_session_evs_.size() >= 256u) {
                    auto old = rsp_session_evs_.begin();
                    if (old->second) CloseHandle(old->second);
                    rsp_session_evs_.erase(old);
                }
                rsp_session_evs_.emplace(session_id, ev);
            }
        }
        if (ev) SetEvent(ev);
#else
        (void)session_id;
        (void)wake_all_xproc;
        shm_local_wake_all_u32(&ring->rsp_bell);
#endif
    }

private:
#ifdef _WIN32
    std::string san_name_;
    HANDLE req_ev_ = nullptr;
    HANDLE req_free_ev_ = nullptr;
    HANDLE rsp_free_ev_ = nullptr;
    HANDLE req_large_ev_ = nullptr;
    HANDLE rsp_large_ev_ = nullptr;
    HANDLE stop_ev_ = nullptr;
    std::mutex rsp_ev_mu_;
    std::unordered_map<uint32_t, HANDLE> rsp_session_evs_;
#endif
};

}  // namespace nexus::cloud
