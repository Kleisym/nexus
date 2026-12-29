#pragma once
/*
 * NEXUS v25.0 OMNI-CORE Portable I/O & Hybrid Spin-Wait Thread Pool
 *
 * Cross-platform C++20 zero-dependency utilities:
 *   - NexusDirectFile:
 *       * Win32: CreateFileA(..., FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED)
 *                with transparent sector-alignment handling for arbitrary slices.
 *       * POSIX / Linux / Android / macOS: open(..., O_RDONLY) + pread().
 *   - nexus_cpu_pause():
 *       * x86 / x86_64: _mm_pause()
 *       * ARM64: asm volatile("yield" ::: "memory")
 *       * Other: std::this_thread::yield()
 *   - NexusSpinPool:
 *       * Hybrid spin-then-sleep persistent thread pool (< 1 us burst dispatch,
 *         zero busy-burn when idle).
 */

#include <algorithm>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <synchapi.h>
  #include <malloc.h>
  #if defined(_MSC_VER)
    #include <intrin.h>
    #pragma comment(lib, "Synchronization.lib")
  #endif
#else
  #include <cerrno>
  #include <fcntl.h>
  #include <sys/stat.h>
  #include <unistd.h>
  #if defined(__linux__)
    #include <linux/futex.h>
    #include <sched.h>
    #include <sys/syscall.h>
  #elif defined(__APPLE__)
    #include <pthread.h>
    #include <sys/sysctl.h>
  #endif
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #include <emmintrin.h>
  #define NEXUS_PORTABLE_X86 1
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_PORTABLE_ARM64 1
#endif

namespace nexus::io {

inline void nexus_cpu_pause() noexcept {
#if defined(NEXUS_PORTABLE_X86)
    _mm_pause();
#elif defined(NEXUS_PORTABLE_ARM64) && defined(_MSC_VER)
    __yield();
#elif defined(NEXUS_PORTABLE_ARM64)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline std::string read_env_portable(const char* name) {
    if (!name || name[0] == '\0') return {};
#if defined(_WIN32)
    char buf[128];
    const DWORD n = ::GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0u) return {};
    if (n < sizeof(buf)) return std::string(buf, n);
    std::string out(n, '\0');
    const DWORD n2 = ::GetEnvironmentVariableA(name, out.data(), n);
    if (n2 == 0u || n2 >= n) return {};
    out.resize(n2);
    return out;
#else
    const char* val = std::getenv(name);
    return val ? std::string(val) : std::string();
#endif
}

inline uint32_t parse_initial_decode_max_m() noexcept {
    const std::string s = read_env_portable("NEXUS_DECODE_MAX_M");
    if (!s.empty()) {
        const char* val = s.c_str();
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(val, &endp, 10);
        if (endp != val) {
            while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
            if (*endp == '\0') {
                if (parsed < 1ul) return 1u;
                if (parsed > 64ul) return 64u;
                return static_cast<uint32_t>(parsed);
            }
        }
    }
    return 8u;
}

inline uint64_t parse_env_spin_us(const char* name, uint64_t default_us) noexcept {
    const std::string s = read_env_portable(name);
    if (!s.empty()) {
        const char* val = s.c_str();
        char* endp = nullptr;
        const unsigned long long parsed = std::strtoull(val, &endp, 10);
        if (endp != val) {
            while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
            if (*endp == '\0') {
                return std::min<uint64_t>(static_cast<uint64_t>(parsed), 1000000ull);
            }
        }
    }
    return default_us;
}

inline uint64_t parse_initial_idle_spin_us(uint64_t default_us) noexcept {
    const std::string s1 = read_env_portable("NEXUS_IDLE_SPIN_US");
    if (!s1.empty()) return parse_env_spin_us("NEXUS_IDLE_SPIN_US", default_us);
    return parse_env_spin_us("NEXUS_SPIN_US", default_us);
}

// ============================================================================
// Portable Low-Latency Futex / WaitOnAddress Primitive
// ============================================================================
struct alignas(64) NexusWaitWord {
    std::atomic<uint32_t> val{0u};
#if !defined(_WIN32) && !defined(__linux__)
    std::mutex mtx;
    std::condition_variable cv;
#endif

    uint32_t load(std::memory_order order = std::memory_order_acquire) const noexcept {
        return val.load(order);
    }

    uint32_t fetch_add(uint32_t delta, std::memory_order order = std::memory_order_seq_cst) noexcept {
        return val.fetch_add(delta, order);
    }

    void wait(uint32_t expected) noexcept {
#if defined(_WIN32)
        static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "atomic<uint32_t> size mismatch");
        (void)::WaitOnAddress(
            const_cast<void*>(reinterpret_cast<const volatile void*>(&val)),
            &expected,
            sizeof(uint32_t),
            INFINITE);
#elif defined(__linux__)
        static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t), "atomic<uint32_t> size mismatch");
        (void)::syscall(
            SYS_futex,
            reinterpret_cast<uint32_t*>(&val),
            FUTEX_WAIT_PRIVATE,
            expected,
            nullptr,
            nullptr,
            0);
#else
        std::unique_lock<std::mutex> lk(mtx);
        if (val.load(std::memory_order_seq_cst) == expected) {
            cv.wait(lk);
        }
#endif
    }

    void wake_one() noexcept {
#if defined(_WIN32)
        ::WakeByAddressSingle(reinterpret_cast<void*>(&val));
#elif defined(__linux__)
        (void)::syscall(
            SYS_futex,
            reinterpret_cast<uint32_t*>(&val),
            FUTEX_WAKE_PRIVATE,
            1,
            nullptr,
            nullptr,
            0);
#else
        std::lock_guard<std::mutex> lk(mtx);
        cv.notify_one();
#endif
    }

    void wake_all() noexcept {
#if defined(_WIN32)
        ::WakeByAddressAll(reinterpret_cast<void*>(&val));
#elif defined(__linux__)
        (void)::syscall(
            SYS_futex,
            reinterpret_cast<uint32_t*>(&val),
            FUTEX_WAKE_PRIVATE,
            INT_MAX,
            nullptr,
            nullptr,
            0);
#else
        std::lock_guard<std::mutex> lk(mtx);
        cv.notify_all();
#endif
    }
};

inline std::atomic<uint32_t>& decode_max_m_state() noexcept {
    static std::atomic<uint32_t> val{parse_initial_decode_max_m()};
    return val;
}

inline uint32_t get_decode_max_m() noexcept {
    return decode_max_m_state().load(std::memory_order_acquire);
}

inline int32_t set_decode_max_m(uint32_t max_m) noexcept {
    if (max_m < 1u || max_m > 64u) return -1;
    decode_max_m_state().store(max_m, std::memory_order_release);
    return 0;
}

inline void* aligned_alloc_page(size_t bytes, size_t alignment = 4096u) noexcept {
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

inline void aligned_free_page(void* ptr) noexcept {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// ============================================================================
// Cross-Platform Direct / Positional Read-Only File Handle
// ============================================================================
class NexusDirectFile {
public:
    static constexpr uint64_t kSectorAlign = 4096u;

    NexusDirectFile() = default;
    ~NexusDirectFile() { close(); }

    NexusDirectFile(const NexusDirectFile&) = delete;
    NexusDirectFile& operator=(const NexusDirectFile&) = delete;

    NexusDirectFile(NexusDirectFile&& other) noexcept { move_from(std::move(other)); }
    NexusDirectFile& operator=(NexusDirectFile&& other) noexcept {
        if (this != &other) {
            close();
            move_from(std::move(other));
        }
        return *this;
    }

    bool open(const std::string& path, bool prefer_direct = true, std::string* err = nullptr) {
        close();
#if defined(_WIN32)
        // Convert UTF-8 path to UTF-16 so non-ASCII slab paths open reliably on Windows.
        std::wstring wpath;
        if (!path.empty()) {
            const int wlen = ::MultiByteToWideChar(
                CP_UTF8, 0, path.data(), static_cast<int>(path.size()), nullptr, 0);
            if (wlen > 0) {
                wpath.resize(static_cast<size_t>(wlen));
                ::MultiByteToWideChar(
                    CP_UTF8, 0, path.data(), static_cast<int>(path.size()), wpath.data(), wlen);
            }
        }
        auto open_with_flags = [&](DWORD fl) -> HANDLE {
            constexpr DWORD kShareAll = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
            if (!wpath.empty()) {
                return ::CreateFileW(
                    wpath.c_str(), GENERIC_READ, kShareAll, nullptr, OPEN_EXISTING, fl, nullptr);
            }
            return ::CreateFileA(
                path.c_str(), GENERIC_READ, kShareAll, nullptr, OPEN_EXISTING, fl, nullptr);
        };
        DWORD flags = FILE_FLAG_OVERLAPPED;
        if (prefer_direct) flags |= FILE_FLAG_NO_BUFFERING;
        HANDLE h = open_with_flags(flags);
        if (h == INVALID_HANDLE_VALUE && prefer_direct) {
            // Fallback to overlapped buffered I/O (e.g. filesystem does not support NO_BUFFERING)
            prefer_direct = false;
            h = open_with_flags(FILE_FLAG_OVERLAPPED);
        }
        if (h == INVALID_HANDLE_VALUE) {
            if (err) *err = "Failed to open file: " + path + " (win32 err " + std::to_string(::GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER li{};
        if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
            if (err) *err = "GetFileSizeEx failed: " + path;
            ::CloseHandle(h);
            return false;
        }
        handle_ = h;
        path_ = path;
        direct_io_ = prefer_direct;
        file_size_ = static_cast<uint64_t>(li.QuadPart);
        return true;
#else
        (void)prefer_direct;
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "Failed to open file: " + path + " (errno " + std::to_string(errno) + ")";
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            if (err) *err = "fstat failed: " + path;
            ::close(fd);
            return false;
        }
        fd_ = fd;
        path_ = path;
        direct_io_ = false;
        file_size_ = static_cast<uint64_t>(st.st_size);
        return true;
#endif
    }

    // Opens an independent read handle to the same file path (eliminates Windows
    // single-HANDLE ReadFile contention across worker threads).
    bool open_read_clone(NexusDirectFile& out, std::string* err = nullptr) const {
        if (!is_open() || path_.empty()) {
            if (err) *err = "Source file is not open";
            return false;
        }
        return out.open(path_, direct_io_, err);
    }

    void close() noexcept {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        path_.clear();
        direct_io_ = false;
        file_size_ = 0;
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    bool is_direct_io() const noexcept { return direct_io_; }
    uint64_t file_size() const noexcept { return file_size_; }

    bool read_at(uint64_t offset, void* dst, size_t len, std::string* err = nullptr) const {
        if (!is_open()) {
            if (err) *err = "File is not open";
            return false;
        }
        if (len == 0) return true;
        if (offset > file_size_ || len > file_size_ - offset) {
            // Refresh cached file size once on slow path to stay safe across live appends.
#if defined(_WIN32)
            LARGE_INTEGER li{};
            if (::GetFileSizeEx(handle_, &li) && li.QuadPart >= 0) {
                file_size_ = static_cast<uint64_t>(li.QuadPart);
            }
#else
            struct stat st{};
            if (::fstat(fd_, &st) == 0 && st.st_size >= 0) {
                file_size_ = static_cast<uint64_t>(st.st_size);
            }
#endif
            if (offset > file_size_ || len > file_size_ - offset) {
                if (err) *err = "Read slice exceeds file bounds";
                return false;
            }
        }
        if (!dst) {
            if (err) *err = "Null destination buffer";
            return false;
        }

#if defined(_WIN32)
        const bool aligned_req =
            ((offset % kSectorAlign) == 0u) &&
            ((len % kSectorAlign) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst) % kSectorAlign) == 0u);

        if (!direct_io_ || aligned_req) {
            return win32_pread_overlapped(offset, dst, len, err);
        }

        // Transparent sector-aligned staging for unaligned FILE_FLAG_NO_BUFFERING reads
        // using a persistent TLS 1 MiB sector-aligned buffer (avoids per-read alloc/free churn).
        const uint64_t aligned_off = offset & ~(kSectorAlign - 1u);
        const uint64_t end_off = offset + len;
        const uint64_t aligned_end = (end_off + kSectorAlign - 1u) & ~(kSectorAlign - 1u);
        const uint64_t stage_bytes = aligned_end - aligned_off;
        static constexpr size_t kMaxStageChunk = 1u << 20; // 1 MiB chunk
        struct TlStageBuf {
            uint8_t* ptr = nullptr;
            TlStageBuf() noexcept
                : ptr(static_cast<uint8_t*>(aligned_alloc_page(kMaxStageChunk, static_cast<size_t>(kSectorAlign)))) {}
            ~TlStageBuf() noexcept { aligned_free_page(ptr); }
        };
        thread_local TlStageBuf tl_stage;
        uint8_t* stage = tl_stage.ptr;
        if (!stage) {
            if (err) *err = "aligned_alloc_page failed";
            return false;
        }
        const size_t alloc_sz = static_cast<size_t>(std::min<uint64_t>(stage_bytes, kMaxStageChunk));

        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t copied = 0;
        uint64_t cur_off = aligned_off;
        bool ok = true;
        while (copied < len) {
            const uint64_t rem_stage = aligned_end - cur_off;
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem_stage, alloc_sz));
            if (!win32_pread_overlapped(cur_off, stage, chunk, err)) {
                ok = false;
                break;
            }
            const uint64_t file_pos = offset + copied;
            const size_t in_off = static_cast<size_t>(file_pos - cur_off);
            const size_t avail = (chunk > in_off) ? (chunk - in_off) : 0u;
            const size_t take = std::min<size_t>(avail, len - copied);
            if (take > 0) {
                std::memcpy(out + copied, stage + in_off, take);
                copied += take;
            }
            cur_off += chunk;
        }
        return ok;
#else
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < len) {
            ssize_t got = ::pread(fd_, out + done, len - done, static_cast<off_t>(offset + done));
            if (got < 0) {
                if (errno == EINTR) continue;
                if (err) *err = "pread failed (errno " + std::to_string(errno) + ")";
                return false;
            }
            if (got == 0) {
                if (err) *err = "Unexpected EOF during pread";
                return false;
            }
            done += static_cast<size_t>(got);
        }
        return true;
#endif
    }

private:
    void move_from(NexusDirectFile&& other) noexcept {
#if defined(_WIN32)
        handle_ = other.handle_;
        other.handle_ = INVALID_HANDLE_VALUE;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
        path_ = std::move(other.path_);
        direct_io_ = other.direct_io_;
        file_size_ = other.file_size_;
        other.direct_io_ = false;
        other.file_size_ = 0;
    }

#if defined(_WIN32)
    bool win32_pread_overlapped(uint64_t offset, void* dst, size_t len, std::string* err) const {
        struct TlEvent {
            HANDLE ev = nullptr;
            TlEvent() noexcept : ev(::CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}
            ~TlEvent() noexcept {
                if (ev) ::CloseHandle(ev);
            }
        };
        thread_local TlEvent tl_ev;
        HANDLE ev = tl_ev.ev;
        if (!ev) {
            if (err) *err = "CreateEventW failed";
            return false;
        }
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        bool ok = true;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - done, 16u << 20));
            const uint64_t pos = offset + done;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFu);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ov.hEvent = ev;
            ::ResetEvent(ev);

            DWORD got = 0;
            BOOL res = ::ReadFile(handle_, out + done, chunk, &got, &ov);
            if (!res) {
                DWORD gle = ::GetLastError();
                if (gle == ERROR_IO_PENDING) {
                    if (!::GetOverlappedResult(handle_, &ov, &got, TRUE)) {
                        gle = ::GetLastError();
                        if (gle == ERROR_HANDLE_EOF && got > 0) {
                            done += got;
                            break;
                        }
                        if (err) *err = "GetOverlappedResult failed (win32 err " + std::to_string(gle) + ")";
                        ok = false;
                        break;
                    }
                } else if (gle == ERROR_HANDLE_EOF && got > 0) {
                    done += got;
                    break;
                } else {
                    if (err) *err = "ReadFile failed (win32 err " + std::to_string(gle) + ")";
                    ok = false;
                    break;
                }
            }
            if (got == 0) {
                if (err) *err = "Unexpected EOF during ReadFile";
                ok = false;
                break;
            }
            done += got;
        }
        return ok && done == len;
    }

    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    std::string path_;
    bool direct_io_ = false;
    mutable uint64_t file_size_ = 0;
};

// ============================================================================
// CPU Topology Detection (Big.LITTLE / Hybrid P-core vs E-core)
// ============================================================================
struct CpuTopologyInfo {
    uint32_t total_cores = 1u;
    uint32_t big_cores = 1u;
    uint32_t little_cores = 0u;
    uint32_t is_heterogeneous = 0u;
    uint32_t max_freq_mhz = 0u;
    uint32_t min_freq_mhz = 0u;
    int32_t  active_policy = 0;
    uint32_t decode_threads = 1u;
};

struct WinCpuGroupSlot {
    uint16_t group = 0u;
    uint64_t mask = 0ull;
};

struct DetectedCpuTopology {
    CpuTopologyInfo info;
    uint32_t phys_cores = 1u;
    std::vector<int32_t> big_cpu_ids;
    std::vector<int32_t> little_cpu_ids;
    std::vector<int32_t> phys_cpu_ids;
    std::vector<WinCpuGroupSlot> big_win_slots;
    std::vector<WinCpuGroupSlot> little_win_slots;
    std::vector<WinCpuGroupSlot> phys_win_slots;
    std::vector<WinCpuGroupSlot> all_win_groups;
};

#if defined(__linux__)
inline uint64_t read_sysfs_u64(const char* path) noexcept {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return 0ull;
    char buf[64];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1u);
    ::close(fd);
    if (n <= 0) return 0ull;
    buf[n] = '\0';
    char* endp = nullptr;
    const unsigned long long val = std::strtoull(buf, &endp, 10);
    return (endp != buf) ? static_cast<uint64_t>(val) : 0ull;
}

inline int32_t read_sysfs_min_sibling(const char* path, int32_t fallback_cpu) noexcept {
    const int fd = ::open(path, O_RDONLY);
    if (fd < 0) return fallback_cpu;
    char buf[256];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1u);
    ::close(fd);
    if (n <= 0) return fallback_cpu;
    buf[n] = '\0';
    int32_t min_id = fallback_cpu;
    bool found = false;
    const char* p = buf;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r' || *p == '\n') ++p;
        if (*p < '0' || *p > '9') {
            if (*p == '\0') break;
            ++p;
            continue;
        }
        char* endp = nullptr;
        const long v = std::strtol(p, &endp, 10);
        if (endp == p) break;
        const int32_t id = static_cast<int32_t>(v);
        if (!found || id < min_id) {
            min_id = id;
            found = true;
        }
        p = endp;
        if (*p == '-') {
            ++p;
            (void)std::strtol(p, &endp, 10);
            if (endp != p) p = endp;
        }
    }
    return found ? min_id : fallback_cpu;
}
#endif

inline DetectedCpuTopology detect_cpu_topology() noexcept {
    DetectedCpuTopology out;
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    out.info.total_cores = hw;
    out.info.big_cores = hw;
    out.info.little_cores = 0u;
    out.info.is_heterogeneous = 0u;
    out.info.max_freq_mhz = 0u;
    out.info.min_freq_mhz = 0u;
    out.info.active_policy = 0;
    out.info.decode_threads = hw;
    out.phys_cores = hw;

#if defined(_WIN32)
    DWORD req_bytes = 0u;
    ::GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &req_bytes);
    if (req_bytes > 0u) {
        std::vector<uint8_t> buf(req_bytes);
        if (::GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &req_bytes)) {
            struct CoreRec {
                uint8_t eff;
                uint32_t logical;
                WinCpuGroupSlot primary;
                std::vector<WinCpuGroupSlot> slots;
            };
            std::vector<CoreRec> recs;
            recs.reserve(64u);
            uint8_t min_eff = 255u;
            uint8_t max_eff = 0u;
            uint32_t total_logical = 0u;
            std::vector<WinCpuGroupSlot> all_groups;
            size_t off = 0u;
            while (off + sizeof(DWORD) * 2u <= req_bytes) {
                const auto* item = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (item->Size == 0u || off + item->Size > req_bytes) break;
                if (item->Relationship == RelationProcessorCore) {
                    const uint8_t eff = static_cast<uint8_t>(item->Processor.EfficiencyClass);
                    uint32_t cnt = 0u;
                    std::vector<WinCpuGroupSlot> slots;
                    for (WORD gi = 0u; gi < item->Processor.GroupCount; ++gi) {
                        const uint16_t grp = static_cast<uint16_t>(item->Processor.GroupMask[gi].Group);
                        uint64_t gmask = static_cast<uint64_t>(item->Processor.GroupMask[gi].Mask);
                        if (gmask == 0ull) continue;
                        bool found_g = false;
                        for (auto& ag : all_groups) {
                            if (ag.group == grp) { ag.mask |= gmask; found_g = true; break; }
                        }
                        if (!found_g) all_groups.push_back({grp, gmask});
                        cnt += static_cast<uint32_t>(std::popcount(gmask));
                        while (gmask != 0ull) {
                            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(gmask));
                            slots.push_back({grp, 1ull << bit});
                            gmask &= (gmask - 1ull);
                        }
                    }
                    if (cnt == 0u) cnt = 1u;
                    std::sort(slots.begin(), slots.end(),
                              [](const WinCpuGroupSlot& a, const WinCpuGroupSlot& b) {
                                  if (a.group != b.group) return a.group < b.group;
                                  return a.mask < b.mask;
                              });
                    const WinCpuGroupSlot primary = slots.empty() ? WinCpuGroupSlot{} : slots[0];
                    recs.push_back({eff, cnt, primary, std::move(slots)});
                    total_logical += cnt;
                    if (eff < min_eff) min_eff = eff;
                    if (eff > max_eff) max_eff = eff;
                }
                off += item->Size;
            }
            out.all_win_groups = std::move(all_groups);
            if (!recs.empty() && total_logical > 0u) {
                out.info.total_cores = total_logical;
                out.phys_cores = static_cast<uint32_t>(recs.size());
                out.phys_win_slots.reserve(recs.size());
                for (const auto& cr : recs) {
                    if (cr.primary.mask != 0ull) {
                        out.phys_win_slots.push_back(cr.primary);
                        if (cr.primary.group == 0u) {
                            out.phys_cpu_ids.push_back(static_cast<int32_t>(std::countr_zero(cr.primary.mask)));
                        }
                    }
                }
                std::sort(out.phys_cpu_ids.begin(), out.phys_cpu_ids.end());
                std::sort(out.phys_win_slots.begin(), out.phys_win_slots.end(),
                          [](const WinCpuGroupSlot& a, const WinCpuGroupSlot& b) {
                              if (a.group != b.group) return a.group < b.group;
                              return a.mask < b.mask;
                          });
                if (max_eff > min_eff) {
                    uint32_t big_cnt = 0u;
                    for (const auto& cr : recs) {
                        if (cr.eff == max_eff) {
                            big_cnt += cr.logical;
                            for (const auto& sl : cr.slots) {
                                out.big_win_slots.push_back(sl);
                                if (sl.group == 0u && sl.mask != 0ull) {
                                    out.big_cpu_ids.push_back(static_cast<int32_t>(std::countr_zero(sl.mask)));
                                }
                            }
                        } else {
                            for (const auto& sl : cr.slots) {
                                out.little_win_slots.push_back(sl);
                                if (sl.group == 0u && sl.mask != 0ull) {
                                    out.little_cpu_ids.push_back(static_cast<int32_t>(std::countr_zero(sl.mask)));
                                }
                            }
                        }
                    }
                    std::sort(out.big_cpu_ids.begin(), out.big_cpu_ids.end());
                    std::sort(out.little_cpu_ids.begin(), out.little_cpu_ids.end());
                    std::sort(out.big_win_slots.begin(), out.big_win_slots.end(),
                              [](const WinCpuGroupSlot& a, const WinCpuGroupSlot& b) {
                                  if (a.group != b.group) return a.group < b.group;
                                  return a.mask < b.mask;
                              });
                    std::sort(out.little_win_slots.begin(), out.little_win_slots.end(),
                              [](const WinCpuGroupSlot& a, const WinCpuGroupSlot& b) {
                                  if (a.group != b.group) return a.group < b.group;
                                  return a.mask < b.mask;
                              });
                    if (big_cnt >= 1u && big_cnt < total_logical) {
                        out.info.big_cores = big_cnt;
                        out.info.little_cores = total_logical - big_cnt;
                        out.info.is_heterogeneous = 1u;
                        out.info.decode_threads = big_cnt;
                    } else {
                        out.info.big_cores = total_logical;
                        out.info.little_cores = 0u;
                        out.info.decode_threads = out.phys_cores;
                        out.little_cpu_ids.clear();
                        out.little_win_slots.clear();
                    }
                } else {
                    out.info.big_cores = total_logical;
                    out.info.little_cores = 0u;
                    out.info.decode_threads = out.phys_cores;
                }
            }
        }
    }
#elif defined(__linux__)
    const uint32_t scan_limit = std::min<uint32_t>(256u, std::max<uint32_t>(hw, 64u));
    std::vector<std::pair<int32_t, uint64_t>> freqs;
    std::vector<std::pair<int32_t, uint64_t>> caps;
    std::vector<int32_t> primary_ids;
    freqs.reserve(hw);
    caps.reserve(hw);
    primary_ids.reserve(hw);
    char path_buf[128];
    for (uint32_t cpu = 0u; cpu < scan_limit; ++cpu) {
        std::snprintf(path_buf, sizeof(path_buf),
                      "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list", cpu);
        const int fd_sib = ::open(path_buf, O_RDONLY);
        if (fd_sib >= 0) {
            ::close(fd_sib);
            const int32_t prim = read_sysfs_min_sibling(path_buf, static_cast<int32_t>(cpu));
            if (prim == static_cast<int32_t>(cpu)) {
                primary_ids.push_back(prim);
            }
        }
        std::snprintf(path_buf, sizeof(path_buf),
                      "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", cpu);
        const uint64_t fkhz = read_sysfs_u64(path_buf);
        if (fkhz > 0ull) freqs.emplace_back(static_cast<int32_t>(cpu), fkhz);
        std::snprintf(path_buf, sizeof(path_buf),
                      "/sys/devices/system/cpu/cpu%u/cpu_capacity", cpu);
        const uint64_t cap = read_sysfs_u64(path_buf);
        if (cap > 0ull) caps.emplace_back(static_cast<int32_t>(cpu), cap);
    }
    if (!primary_ids.empty()) {
        std::sort(primary_ids.begin(), primary_ids.end());
        primary_ids.erase(std::unique(primary_ids.begin(), primary_ids.end()), primary_ids.end());
        out.phys_cores = static_cast<uint32_t>(primary_ids.size());
        out.phys_cpu_ids = std::move(primary_ids);
    }
    const bool use_freq = (freqs.size() >= 2u);
    const auto& metric = use_freq ? freqs : caps;
    if (metric.size() >= 2u) {
        uint64_t peak = 0ull;
        uint64_t lo = ~0ull;
        for (const auto& kv : metric) {
            if (kv.second > peak) peak = kv.second;
            if (kv.second < lo) lo = kv.second;
        }
        if (peak > 0ull) {
            uint32_t big_cnt = 0u;
            const uint64_t pct = (lo * 100ull < peak * 65ull) ? 65ull : 85ull;
            for (const auto& kv : metric) {
                if (kv.second * 100ull >= peak * pct) {
                    out.big_cpu_ids.push_back(kv.first);
                    ++big_cnt;
                } else {
                    out.little_cpu_ids.push_back(kv.first);
                }
            }
            const uint32_t total_det = static_cast<uint32_t>(metric.size());
            out.info.total_cores = total_det;
            if (out.phys_cores == 0u || out.phys_cores > total_det) {
                out.phys_cores = total_det;
            }
            if (big_cnt >= 1u && big_cnt < total_det) {
                out.info.big_cores = big_cnt;
                out.info.little_cores = total_det - big_cnt;
                out.info.is_heterogeneous = 1u;
                out.info.decode_threads = big_cnt;
            } else {
                out.info.big_cores = total_det;
                out.info.little_cores = 0u;
                out.info.decode_threads = out.phys_cores;
                out.little_cpu_ids.clear();
            }
            if (use_freq) {
                out.info.max_freq_mhz = static_cast<uint32_t>(peak / 1000ull);
                out.info.min_freq_mhz = static_cast<uint32_t>(lo / 1000ull);
            }
        }
    } else if (out.phys_cores >= 1u && out.phys_cores < out.info.total_cores) {
        out.info.decode_threads = out.phys_cores;
    }
#elif defined(__APPLE__)
    int phys = 0;
    size_t psz = sizeof(phys);
    if (::sysctlbyname("hw.physicalcpu", &phys, &psz, nullptr, 0) == 0 && phys > 0) {
        out.phys_cores = static_cast<uint32_t>(phys);
    }
    int p_cores = 0, e_cores = 0;
    size_t sz = sizeof(p_cores);
    if (::sysctlbyname("hw.perflevel0.logicalcpu", &p_cores, &sz, nullptr, 0) == 0 && p_cores > 0) {
        sz = sizeof(e_cores);
        if (::sysctlbyname("hw.perflevel1.logicalcpu", &e_cores, &sz, nullptr, 0) != 0 || e_cores < 0) {
            e_cores = 0;
        }
        const uint32_t tot = static_cast<uint32_t>(p_cores + e_cores);
        out.info.total_cores = tot;
        out.info.big_cores = static_cast<uint32_t>(p_cores);
        out.info.little_cores = static_cast<uint32_t>(e_cores);
        out.info.is_heterogeneous = (e_cores > 0) ? 1u : 0u;
        out.info.decode_threads = (e_cores > 0) ? static_cast<uint32_t>(p_cores) : std::min<uint32_t>(tot, out.phys_cores);
    } else if (out.phys_cores >= 1u && out.phys_cores < out.info.total_cores) {
        out.info.decode_threads = out.phys_cores;
    }
#endif
    return out;
}

// ============================================================================
// Hybrid Spin-Then-Sleep Persistent Thread Pool (Epoch-Guarded Work Stealing)
// ============================================================================
class NexusSpinPool {
public:
    static constexpr int32_t kMaxThreads = 256;
    static constexpr uint64_t kDefaultBarrierSpinUs = 200ull;
    static constexpr uint64_t kDefaultIdleSpinUs = 300ull;
    static constexpr int64_t kCooldownThreshUs = 500;
    static constexpr uint32_t kSpinSampleMask = 63u; // sample steady_clock every 64 pauses
    static constexpr uint64_t kInFlightMask = 0xFFFFull;
    static constexpr uint32_t kPoolFlagDecode = 1u;
    static constexpr uint32_t kPoolFlagGuided = 2u;
    static constexpr uint32_t kPoolFlagAllowSteal = 4u;
    static constexpr uint32_t kPoolFlagTailFetchAdd = 8u;

    using TaskFn = void(*)(void* ctx, int32_t tid, int32_t nt, uint32_t beg, uint32_t end);

    struct alignas(64) DispatchDesc {
        std::atomic<TaskFn>   fn{nullptr};
        std::atomic<void*>    ctx{nullptr};
        std::atomic<uint32_t> total{0u};
        std::atomic<int32_t>  active_workers{0};
        std::atomic<uint32_t> chunk{0u};
        std::atomic<uint32_t> grain{1u};
        std::atomic<uint32_t> is_steal{0u};
        std::atomic<uint32_t> is_guided{0u};
        std::atomic<uint32_t> is_tail_fetchadd{0u};
    };

    NexusSpinPool()
        : barrier_spin_us_(parse_env_spin_us("NEXUS_BARRIER_SPIN_US", kDefaultBarrierSpinUs)),
          idle_spin_us_(parse_initial_idle_spin_us(kDefaultIdleSpinUs)) {
        DetectedCpuTopology det = detect_cpu_topology();
        topo_ = det.info;
#if defined(_WIN32)
        if (topo_.is_heterogeneous == 0u && topo_.total_cores >= 4u && topo_.total_cores <= 8u) {
            cooldown_enabled_.store(true, std::memory_order_relaxed);
        }
#endif
        phys_cores_ = std::max<uint32_t>(1u, det.phys_cores);
        big_cpu_ids_ = std::move(det.big_cpu_ids);
        little_cpu_ids_ = std::move(det.little_cpu_ids);
        phys_cpu_ids_ = std::move(det.phys_cpu_ids);
        big_win_slots_ = std::move(det.big_win_slots);
        little_win_slots_ = std::move(det.little_win_slots);
        phys_win_slots_ = std::move(det.phys_win_slots);
        all_win_groups_ = std::move(det.all_win_groups);

        uint32_t hw = topo_.total_cores;
        if (hw == 0u) hw = 4u;
        if (hw > static_cast<uint32_t>(kMaxThreads)) hw = static_cast<uint32_t>(kMaxThreads);
        int32_t target = static_cast<int32_t>(hw);

        const std::string env_threads = read_env_portable("NEXUS_CPU_THREADS");
        if (!env_threads.empty()) {
            const char* val = env_threads.c_str();
            char* endp = nullptr;
            long parsed = std::strtol(val, &endp, 10);
            if (endp != val && parsed > 0) {
                while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
                if (*endp == '\0') {
                    if (parsed > kMaxThreads) parsed = kMaxThreads;
                    target = static_cast<int32_t>(parsed);
                    explicit_env_threads_ = true;
                }
            }
        }

        int32_t init_policy = 0; // AUTO
        const std::string env_pol = read_env_portable("NEXUS_CORE_POLICY");
        if (!env_pol.empty()) {
            std::string s;
            for (char ch : env_pol) {
                if (ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n') {
                    s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
                }
            }
            if (s == "0" || s == "auto") {
                init_policy = 0;
                explicit_env_policy_ = true;
            } else if (s == "1" || s == "big_only" || s == "big") {
                init_policy = 1;
                explicit_env_policy_ = true;
            } else if (s == "2" || s == "all") {
                init_policy = 2;
                explicit_env_policy_ = true;
            }
        }
        core_policy_.store(init_policy, std::memory_order_relaxed);
        resize(target);
        {
            std::lock_guard<std::mutex> lk(api_mtx_);
            recompute_decode_threads_locked();
            affinity_gen_.fetch_add(1u, std::memory_order_seq_cst);
            wake_idle_workers(false);
        }
    }

    ~NexusSpinPool() { stop_workers(); }

    NexusSpinPool(const NexusSpinPool&) = delete;
    NexusSpinPool& operator=(const NexusSpinPool&) = delete;

    void resize(int32_t n) {
        if (n < 1) n = 1;
        if (n > kMaxThreads) n = kMaxThreads;
        std::lock_guard<std::mutex> lk(api_mtx_);
        if (n == num_threads_) {
            recompute_decode_threads_locked();
            return;
        }
        stop_workers();
        num_threads_ = n;
        static_cooldown_dispatches_.store(0u, std::memory_order_relaxed);
        consec_stall_count_.store(0u, std::memory_order_relaxed);
        recompute_decode_threads_locked();
        stop_.store(false, std::memory_order_release);
        // Ensure start_epoch is always even (CLOSED state, in_flight == 0).
        uint64_t start_ep = job_state_.load(std::memory_order_relaxed) >> 16;
        if ((start_ep & 1ull) != 0ull) ++start_ep;
        job_state_.store(start_ep << 16, std::memory_order_relaxed);
        static_remaining_.store(0, std::memory_order_relaxed);
        const int32_t nw = num_threads_ - 1;
        workers_.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 1; tid <= nw; ++tid) {
            workers_.emplace_back([this, tid, start_ep]() { worker_loop(tid, start_ep); });
        }
    }

    void set_idle_spin_us(uint64_t spin_us) noexcept {
        idle_spin_us_.store(std::min<uint64_t>(spin_us, 1000000ull), std::memory_order_release);
    }

    uint64_t get_idle_spin_us() const noexcept {
        return idle_spin_us_.load(std::memory_order_acquire);
    }

    void set_barrier_spin_us(uint64_t spin_us) noexcept {
        barrier_spin_us_.store(std::min<uint64_t>(spin_us, 100000ull), std::memory_order_release);
    }

    uint64_t get_barrier_spin_us() const noexcept {
        return barrier_spin_us_.load(std::memory_order_acquire);
    }

    void set_cooldown_enabled(bool enabled) noexcept {
        cooldown_enabled_.store(enabled, std::memory_order_release);
        if (!enabled) {
            consec_stall_count_.store(0u, std::memory_order_relaxed);
            static_cooldown_dispatches_.store(0u, std::memory_order_relaxed);
        }
    }

    bool get_cooldown_enabled() const noexcept {
        return cooldown_enabled_.load(std::memory_order_acquire);
    }

    void park_workers() noexcept {
        park_gen_.fetch_add(1ull, std::memory_order_seq_cst);
        wake_idle_workers(false);
    }

    int32_t set_core_policy(int32_t policy) {
        if (policy < 0 || policy > 2) return -1;
        std::lock_guard<std::mutex> lk(api_mtx_);
        core_policy_.store(policy, std::memory_order_release);
        explicit_env_policy_ = true;
        recompute_decode_threads_locked();
        affinity_gen_.fetch_add(1u, std::memory_order_seq_cst);
        wake_idle_workers(false);
        return 0;
    }

    int32_t get_core_policy() const noexcept {
        return core_policy_.load(std::memory_order_acquire);
    }

    CpuTopologyInfo topology() const {
        std::lock_guard<std::mutex> lk(api_mtx_);
        CpuTopologyInfo snap = topo_;
        snap.active_policy = core_policy_.load(std::memory_order_acquire);
        snap.decode_threads = static_cast<uint32_t>(std::max<int32_t>(1, decode_threads_.load(std::memory_order_acquire)));
        return snap;
    }

    int32_t num_threads() const noexcept { return num_threads_; }

    int32_t decode_threads() const noexcept {
        return decode_threads_.load(std::memory_order_acquire);
    }

    // Strictly 1-call-per-tid static dispatch (required by internal barriers, crc32, radix_sort, kv_kernels).
    template <typename Fn>
    void parallel_for_tid_min(uint32_t total_items, uint32_t min_par_items, Fn&& fn) {
        using F = std::remove_reference_t<Fn>;
        auto tramp = [](void* ctx, int32_t tid, int32_t nt, uint32_t beg, uint32_t end) {
            (*static_cast<F*>(ctx))(tid, nt, beg, end);
        };
        parallel_for_tid_cap(total_items, min_par_items, num_threads_, false, 0u, false, false, tramp, &fn, false, false);
    }

    // Straggler-immune lock-free epoch-guarded work-stealing dispatch.
    template <typename Fn>
    void parallel_for_steal_min(uint32_t total_items, uint32_t min_par_items, uint32_t grain, Fn&& fn) {
        using F = std::remove_reference_t<Fn>;
        auto tramp = [](void* ctx, int32_t tid, int32_t nt, uint32_t beg, uint32_t end) {
            if constexpr (std::is_invocable_v<F&, int32_t, int32_t, uint32_t, uint32_t>) {
                (*static_cast<F*>(ctx))(tid, nt, beg, end);
            } else {
                (*static_cast<F*>(ctx))(beg, end);
            }
        };
        parallel_for_tid_cap(total_items, min_par_items, num_threads_, true, grain, false, false, tramp, &fn);
    }

    // Decode-tuned straggler-immune work-stealing dispatch.
    template <typename Fn>
    void parallel_for_decode_steal_min(uint32_t total_items, uint32_t min_par_items, uint32_t grain, Fn&& fn) {
        const int32_t cap = decode_threads_.load(std::memory_order_acquire);
        using F = std::remove_reference_t<Fn>;
        auto tramp = [](void* ctx, int32_t tid, int32_t nt, uint32_t beg, uint32_t end) {
            if constexpr (std::is_invocable_v<F&, int32_t, int32_t, uint32_t, uint32_t>) {
                (*static_cast<F*>(ctx))(tid, nt, beg, end);
            } else {
                (*static_cast<F*>(ctx))(beg, end);
            }
        };
        parallel_for_tid_cap(total_items, min_par_items, cap, true, grain, true, false, tramp, &fn);
    }

    // Guided/dynamic/decode v2 work-stealing dispatch.
    template <typename Fn>
    void parallel_for_steal_v2(
        uint32_t total_items,
        uint32_t min_par_items,
        uint32_t grain,
        uint32_t max_threads,
        uint32_t flags,
        Fn&& fn
    ) {
        const bool is_decode = (flags & kPoolFlagDecode) != 0u;
        const bool is_guided = (flags & kPoolFlagGuided) != 0u;
        const bool is_steal = is_guided || ((flags & kPoolFlagAllowSteal) != 0u);
        const bool is_tail_fa = is_guided && ((flags & kPoolFlagTailFetchAdd) != 0u);
        int32_t cap = is_decode ? decode_threads_.load(std::memory_order_acquire) : num_threads_;
        if (max_threads > 0u) {
            const uint32_t clamped = std::min<uint32_t>(max_threads, static_cast<uint32_t>(kMaxThreads));
            cap = std::min<int32_t>(cap, static_cast<int32_t>(clamped));
        }
        using F = std::remove_reference_t<Fn>;
        auto tramp = [](void* ctx, int32_t tid, int32_t nt, uint32_t beg, uint32_t end) {
            if constexpr (std::is_invocable_v<F&, int32_t, int32_t, uint32_t, uint32_t>) {
                (*static_cast<F*>(ctx))(tid, nt, beg, end);
            } else {
                (*static_cast<F*>(ctx))(beg, end);
            }
        };
        parallel_for_tid_cap(total_items, min_par_items, cap, is_steal, grain, is_decode, is_guided, tramp, &fn, is_tail_fa);
    }

    // Opt-in dynamic stealing dispatch for variable-cost sparse/pruned loops.
    template <typename Fn>
    void parallel_for_dynamic_tid_min(uint32_t total_items, uint32_t min_par_items, Fn&& fn) {
        using F = std::remove_reference_t<Fn>;
        auto tramp = [](void* ctx, int32_t tid, int32_t nt, uint32_t beg, uint32_t end) {
            (*static_cast<F*>(ctx))(tid, nt, beg, end);
        };
        parallel_for_tid_cap(total_items, min_par_items, num_threads_, true, 8u, false, true, tramp, &fn);
    }

    // Decode-tuned strictly 1-call-per-tid static dispatch.
    template <typename Fn>
    void parallel_for_decode_tid_min(uint32_t total_items, uint32_t min_par_items, Fn&& fn) {
        const int32_t cap = decode_threads_.load(std::memory_order_acquire);
        using F = std::remove_reference_t<Fn>;
        auto tramp = [](void* ctx, int32_t tid, int32_t nt, uint32_t beg, uint32_t end) {
            (*static_cast<F*>(ctx))(tid, nt, beg, end);
        };
        parallel_for_tid_cap(total_items, min_par_items, cap, false, 0u, true, false, tramp, &fn, false, false);
    }

    // Static contiguous slice per tid (safe for callers relying on single call per tid).
    template <typename Fn>
    void parallel_for_tid(uint32_t total_items, Fn&& fn) {
        parallel_for_tid_min(total_items, 32u, std::forward<Fn>(fn));
    }

    template <typename Fn>
    void parallel_for_min(uint32_t total_items, uint32_t min_par_items, Fn&& fn) {
        using F = std::remove_reference_t<Fn>;
        auto tramp = [](void* ctx, int32_t, int32_t, uint32_t beg, uint32_t end) {
            (*static_cast<F*>(ctx))(beg, end);
        };
        parallel_for_tid_cap(total_items, min_par_items, num_threads_, false, 0u, false, false, tramp, &fn);
    }

    template <typename Fn>
    void parallel_for(uint32_t total_items, Fn&& fn) {
        parallel_for_min(total_items, 32u, std::forward<Fn>(fn));
    }

private:
    void wake_idle_workers(bool big_only) noexcept {
        // Dekker publish-side protocol: release sequence bump(s), single seq_cst fence,
        // then inspect sleeping counters paired with seq_cst fence on worker sleep entry.
        big_work_seq_.fetch_add(1u, std::memory_order_release);
        if (!big_only) {
            work_seq_.fetch_add(1u, std::memory_order_release);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (big_work_sleeping_.load(std::memory_order_acquire) > 0) {
            big_work_seq_.wake_all();
        }
        if (!big_only && work_sleeping_.load(std::memory_order_acquire) > 0) {
            work_seq_.wake_all();
        }
    }

    void wake_barrier_waiter() noexcept {
        barrier_wait_.fetch_add(1u, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (barrier_sleeping_.load(std::memory_order_acquire) > 0) {
            barrier_wait_.wake_one();
        }
    }

    void recompute_decode_threads_locked() noexcept {
        const int32_t pol = core_policy_.load(std::memory_order_relaxed);
        int32_t dt = num_threads_;
        if (topo_.is_heterogeneous != 0u && topo_.big_cores >= 1u) {
            if (pol == 1 || (pol == 0 && (explicit_env_policy_ || !explicit_env_threads_))) {
                dt = std::min<int32_t>(num_threads_, static_cast<int32_t>(topo_.big_cores));
            }
        } else if (pol == 0 && (explicit_env_policy_ || !explicit_env_threads_) &&
                   phys_cores_ >= 1u && phys_cores_ < topo_.total_cores) {
            // Under AUTO on homogeneous SMT CPUs, cap decode threads to physical cores.
            dt = std::min<int32_t>(num_threads_, static_cast<int32_t>(phys_cores_));
        }
        if (dt < 1) dt = 1;
        decode_threads_.store(dt, std::memory_order_release);
        topo_.active_policy = pol;
        topo_.decode_threads = static_cast<uint32_t>(dt);
    }

    struct ScopedCallerAffinity {
        bool active = false;
#if defined(_WIN32)
        GROUP_AFFINITY prev_ga{};
#elif defined(__linux__) && defined(CPU_SETSIZE)
        cpu_set_t prev_set{};
#elif defined(__APPLE__)
        qos_class_t prev_qc = QOS_CLASS_DEFAULT;
        int prev_rel = 0;
#endif
        ScopedCallerAffinity(const NexusSpinPool& pool, bool enable) noexcept {
            if (!enable || pool.topo_.is_heterogeneous == 0u) return;
#if defined(_WIN32)
            if (pool.big_win_slots_.empty()) return;
            const auto& sl = pool.big_win_slots_[0];
            if (sl.mask == 0ull) return;
            GROUP_AFFINITY ga{};
            ga.Group = static_cast<WORD>(sl.group);
            ga.Mask = static_cast<KAFFINITY>(sl.mask);
            if (::SetThreadGroupAffinity(::GetCurrentThread(), &ga, &prev_ga)) {
                active = true;
            }
#elif defined(__linux__) && defined(CPU_SETSIZE)
            if (pool.big_cpu_ids_.empty()) return;
            const int32_t cid = pool.big_cpu_ids_[0];
            if (cid < 0 || cid >= CPU_SETSIZE) return;
            CPU_ZERO(&prev_set);
            if (::sched_getaffinity(0, sizeof(prev_set), &prev_set) != 0) return;
            cpu_set_t next_set;
            CPU_ZERO(&next_set);
            CPU_SET(cid, &next_set);
            if (::sched_setaffinity(0, sizeof(next_set), &next_set) == 0) {
                active = true;
            }
#elif defined(__APPLE__)
            if (::pthread_get_qos_class_np(::pthread_self(), &prev_qc, &prev_rel) == 0) {
                if (::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0) {
                    active = true;
                }
            }
#else
            (void)pool;
#endif
        }
        ~ScopedCallerAffinity() noexcept {
            if (!active) return;
#if defined(_WIN32)
            (void)::SetThreadGroupAffinity(::GetCurrentThread(), &prev_ga, nullptr);
#elif defined(__linux__) && defined(CPU_SETSIZE)
            (void)::sched_setaffinity(0, sizeof(prev_set), &prev_set);
#elif defined(__APPLE__)
            (void)::pthread_set_qos_class_self_np(prev_qc, prev_rel);
#endif
        }
        ScopedCallerAffinity(const ScopedCallerAffinity&) = delete;
        ScopedCallerAffinity& operator=(const ScopedCallerAffinity&) = delete;
    };

    void apply_worker_affinity(int32_t tid) const noexcept {
#if defined(__linux__) && defined(CPU_SETSIZE)
        if (topo_.is_heterogeneous == 0u || big_cpu_ids_.empty()) return;
        const int32_t pol = core_policy_.load(std::memory_order_acquire);
        cpu_set_t set;
        CPU_ZERO(&set);
        if (pol == 1) {
            if (tid >= 0 && static_cast<size_t>(tid) < big_cpu_ids_.size()) {
                const int32_t cid = big_cpu_ids_[static_cast<size_t>(tid)];
                if (cid >= 0 && cid < CPU_SETSIZE) CPU_SET(cid, &set);
            } else {
                for (int32_t cid : big_cpu_ids_) {
                    if (cid >= 0 && cid < CPU_SETSIZE) CPU_SET(cid, &set);
                }
            }
        } else if (pol == 0) {
            if (tid >= 0 && static_cast<size_t>(tid) < big_cpu_ids_.size()) {
                const int32_t cid = big_cpu_ids_[static_cast<size_t>(tid)];
                if (cid >= 0 && cid < CPU_SETSIZE) CPU_SET(cid, &set);
            } else if (!little_cpu_ids_.empty()) {
                const size_t lidx = static_cast<size_t>(tid - static_cast<int32_t>(big_cpu_ids_.size())) % little_cpu_ids_.size();
                const int32_t cid = little_cpu_ids_[lidx];
                if (cid >= 0 && cid < CPU_SETSIZE) CPU_SET(cid, &set);
            } else {
                const uint32_t lim = std::min<uint32_t>(topo_.total_cores, static_cast<uint32_t>(CPU_SETSIZE));
                for (uint32_t cid = 0u; cid < lim; ++cid) CPU_SET(static_cast<int>(cid), &set);
            }
        } else {
            const uint32_t lim = std::min<uint32_t>(topo_.total_cores, static_cast<uint32_t>(CPU_SETSIZE));
            for (uint32_t cid = 0u; cid < lim; ++cid) CPU_SET(static_cast<int>(cid), &set);
        }
        (void)::sched_setaffinity(0, sizeof(set), &set); // best-effort; ignore EPERM silently
#elif defined(__APPLE__)
        if (topo_.is_heterogeneous == 0u) return;
        const int32_t pol = core_policy_.load(std::memory_order_acquire);
        const qos_class_t qc = (pol == 2)
            ? QOS_CLASS_USER_INITIATED
            : ((pol == 0 && tid >= static_cast<int32_t>(topo_.big_cores))
                ? QOS_CLASS_USER_INITIATED
                : QOS_CLASS_USER_INTERACTIVE);
        (void)::pthread_set_qos_class_self_np(qc, 0);
#elif defined(_WIN32)
        if (topo_.is_heterogeneous == 0u && all_win_groups_.size() <= 1u) return;
        const int32_t pol = core_policy_.load(std::memory_order_acquire);
        if (pol == 1) {
            if (topo_.is_heterogeneous == 0u || big_win_slots_.empty()) return;
            GROUP_AFFINITY ga{};
            if (tid >= 0 && static_cast<size_t>(tid) < big_win_slots_.size()) {
                const auto& sl = big_win_slots_[static_cast<size_t>(tid)];
                ga.Group = static_cast<WORD>(sl.group);
                ga.Mask = static_cast<KAFFINITY>(sl.mask);
            } else {
                const uint16_t grp0 = big_win_slots_[0].group;
                bool single_group = true;
                uint64_t gmask = 0ull;
                for (const auto& sl : big_win_slots_) {
                    if (sl.group != grp0) { single_group = false; break; }
                    gmask |= sl.mask;
                }
                if (single_group && gmask != 0ull) {
                    ga.Group = static_cast<WORD>(grp0);
                    ga.Mask = static_cast<KAFFINITY>(gmask);
                } else {
                    const auto& sl = big_win_slots_[static_cast<size_t>(std::max<int32_t>(0, tid)) % big_win_slots_.size()];
                    ga.Group = static_cast<WORD>(sl.group);
                    ga.Mask = static_cast<KAFFINITY>(sl.mask);
                }
            }
            if (ga.Mask != 0) {
                (void)::SetThreadGroupAffinity(::GetCurrentThread(), &ga, nullptr);
            }
        } else if (pol == 0 && topo_.is_heterogeneous != 0u && !big_win_slots_.empty()) {
            GROUP_AFFINITY ga{};
            if (tid >= 0 && static_cast<size_t>(tid) < big_win_slots_.size()) {
                const auto& sl = big_win_slots_[static_cast<size_t>(tid)];
                ga.Group = static_cast<WORD>(sl.group);
                ga.Mask = static_cast<KAFFINITY>(sl.mask);
            } else if (!little_win_slots_.empty()) {
                const size_t lidx = static_cast<size_t>(tid - static_cast<int32_t>(big_win_slots_.size())) % little_win_slots_.size();
                const auto& sl = little_win_slots_[lidx];
                ga.Group = static_cast<WORD>(sl.group);
                ga.Mask = static_cast<KAFFINITY>(sl.mask);
            } else if (!all_win_groups_.empty()) {
                const auto& grp = all_win_groups_[static_cast<size_t>(std::max<int32_t>(0, tid)) % all_win_groups_.size()];
                ga.Group = static_cast<WORD>(grp.group);
                ga.Mask = static_cast<KAFFINITY>(grp.mask);
            }
            if (ga.Mask != 0) {
                (void)::SetThreadGroupAffinity(::GetCurrentThread(), &ga, nullptr);
            }
        } else if (!all_win_groups_.empty()) {
            const auto& grp = all_win_groups_[static_cast<size_t>(std::max<int32_t>(0, tid)) % all_win_groups_.size()];
            if (grp.mask != 0ull) {
                GROUP_AFFINITY ga{};
                ga.Group = static_cast<WORD>(grp.group);
                ga.Mask = static_cast<KAFFINITY>(grp.mask);
                (void)::SetThreadGroupAffinity(::GetCurrentThread(), &ga, nullptr);
            }
        }
#else
        (void)tid;
#endif
    }

    static uint32_t compute_steal_chunk(uint32_t total_items, int32_t nt, uint32_t grain) noexcept {
        const uint32_t g = (grain == 0u) ? 1u : grain;
        const uint32_t denom = static_cast<uint32_t>(nt) * 6u;
        const uint32_t target = total_items / denom;
        const uint32_t base = (target > g) ? target : g;
        const uint32_t rem = base % g;
        if (rem == 0u) return base;
        const uint32_t add = g - rem;
        return (base <= 0xFFFFFFFFu - add) ? (base + add) : base;
    }

    void wait_in_flight_zero() noexcept {
        using clk = std::chrono::steady_clock;
        if ((job_state_.load(std::memory_order_acquire) & kInFlightMask) == 0ull) return;
#if defined(_WIN32)
        const bool track_contention =
            cooldown_enabled_.load(std::memory_order_relaxed) &&
            (topo_.is_heterogeneous == 0u && topo_.total_cores >= 4u && topo_.total_cores <= 8u);
        const clk::time_point t_wait_start = track_contention ? clk::now() : clk::time_point{};
#endif
        for (uint32_t s = 0u; s < 32u; ++s) {
            if ((job_state_.load(std::memory_order_acquire) & kInFlightMask) == 0ull) goto inf_done;
            nexus_cpu_pause();
        }
        {
            const uint64_t bspin_us = barrier_spin_us_.load(std::memory_order_relaxed);
            if (bspin_us > 0ull) {
                const clk::time_point deadline = clk::now() + std::chrono::microseconds(bspin_us);
                uint32_t spins = 0u;
                while ((job_state_.load(std::memory_order_acquire) & kInFlightMask) != 0ull) {
                    if ((++spins & kSpinSampleMask) == 0u && clk::now() >= deadline) break;
                    nexus_cpu_pause();
                }
            }
            while ((job_state_.load(std::memory_order_acquire) & kInFlightMask) != 0ull) {
                const uint32_t bw = barrier_wait_.load(std::memory_order_acquire);
                barrier_sleeping_.fetch_add(1, std::memory_order_release);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if ((job_state_.load(std::memory_order_acquire) & kInFlightMask) != 0ull &&
                    barrier_wait_.load(std::memory_order_acquire) == bw) {
                    barrier_wait_.wait(bw);
                }
                barrier_sleeping_.fetch_sub(1, std::memory_order_release);
            }
        }
    inf_done:
#if defined(_WIN32)
        if (track_contention) {
            const auto wait_us = std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t_wait_start).count();
            if (wait_us > kCooldownThreshUs) {
                const uint32_t c = consec_stall_count_.fetch_add(1u, std::memory_order_relaxed) + 1u;
                if (c >= 2u) {
                    static_cooldown_dispatches_.store(8u, std::memory_order_relaxed);
                    consec_stall_count_.store(0u, std::memory_order_relaxed);
                }
            } else {
                consec_stall_count_.store(0u, std::memory_order_relaxed);
            }
        }
#endif
        return;
    }

    void wait_static_zero() noexcept {
        using clk = std::chrono::steady_clock;
        if (static_remaining_.load(std::memory_order_acquire) <= 0) return;
#if defined(_WIN32)
        const bool track_contention =
            cooldown_enabled_.load(std::memory_order_relaxed) &&
            (topo_.is_heterogeneous == 0u && topo_.total_cores >= 4u && topo_.total_cores <= 8u);
        const clk::time_point t_wait_start = track_contention ? clk::now() : clk::time_point{};
#endif
        for (uint32_t s = 0u; s < 32u; ++s) {
            if (static_remaining_.load(std::memory_order_acquire) <= 0) goto static_done;
            nexus_cpu_pause();
        }
        {
            const uint64_t bspin_us = barrier_spin_us_.load(std::memory_order_relaxed);
            if (bspin_us > 0ull) {
                const clk::time_point deadline = clk::now() + std::chrono::microseconds(bspin_us);
                uint32_t spins = 0u;
                while (static_remaining_.load(std::memory_order_acquire) > 0) {
                    if ((++spins & kSpinSampleMask) == 0u && clk::now() >= deadline) break;
                    nexus_cpu_pause();
                }
            }
            while (static_remaining_.load(std::memory_order_acquire) > 0) {
                const uint32_t bw = barrier_wait_.load(std::memory_order_acquire);
                barrier_sleeping_.fetch_add(1, std::memory_order_release);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (static_remaining_.load(std::memory_order_acquire) > 0 &&
                    barrier_wait_.load(std::memory_order_acquire) == bw) {
                    barrier_wait_.wait(bw);
                }
                barrier_sleeping_.fetch_sub(1, std::memory_order_release);
            }
        }
    static_done:
#if defined(_WIN32)
        if (track_contention) {
            const auto wait_us = std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t_wait_start).count();
            if (wait_us > kCooldownThreshUs) {
                const uint32_t c = consec_stall_count_.fetch_add(1u, std::memory_order_relaxed) + 1u;
                if (c >= 2u) {
                    static_cooldown_dispatches_.store(8u, std::memory_order_relaxed);
                    consec_stall_count_.store(0u, std::memory_order_relaxed);
                }
            } else {
                consec_stall_count_.store(0u, std::memory_order_relaxed);
            }
        }
#endif
        return;
    }

    void parallel_for_tid_cap(
        uint32_t total_items,
        uint32_t min_par_items,
        int32_t max_nt,
        bool is_steal,
        uint32_t grain,
        bool is_decode_dispatch,
        bool is_guided,
        TaskFn fn,
        void* ctx,
        bool is_tail_fetchadd = false,
        bool allow_cooldown = true
    ) {
        if (total_items == 0u || !fn) return;
        const uint32_t min_par = (min_par_items == 0u) ? 1u : min_par_items;
        const int32_t eff_cap_raw = std::max<int32_t>(1, std::min<int32_t>(num_threads_, max_nt));
        if (eff_cap_raw <= 1 || total_items < min_par) {
            fn(ctx, 0, 1, 0u, total_items);
            return;
        }
        const int32_t pol = core_policy_.load(std::memory_order_acquire);
        const bool pin_caller = (pol == 1) || (is_decode_dispatch && pol == 0 && topo_.is_heterogeneous != 0u);
        ScopedCallerAffinity caller_aff(*this, pin_caller);
        std::lock_guard<std::mutex> lk(api_mtx_);
        int32_t eff_cap = std::max<int32_t>(1, std::min<int32_t>(num_threads_, max_nt));
        if (!is_steal && allow_cooldown && cooldown_enabled_.load(std::memory_order_relaxed)) {
            const uint32_t cd = static_cooldown_dispatches_.load(std::memory_order_relaxed);
            if (cd > 1u) {
                static_cooldown_dispatches_.store(cd - 1u, std::memory_order_relaxed);
                eff_cap = std::min<int32_t>(eff_cap, std::max<int32_t>(1, num_threads_ - 1));
            } else if (cd == 1u) {
                // 1-dispatch full-width recovery probe.
                static_cooldown_dispatches_.store(0u, std::memory_order_relaxed);
            }
        }
        const int32_t nt = std::min<int32_t>(eff_cap, static_cast<int32_t>(total_items));
        if (nt <= 1) {
            fn(ctx, 0, 1, 0u, total_items);
            return;
        }

        const uint32_t eff_grain = (grain == 0u) ? 1u : grain;
        const uint32_t chunk = (is_steal && !is_guided) ? compute_steal_chunk(total_items, nt, eff_grain) : 0u;
        const bool eff_tail_fa = is_steal && is_guided && is_tail_fetchadd;
        // job_state_ is guaranteed even (CLOSED) and in_flight == 0 while api_mtx_ is held after previous return.
        const uint64_t closed_ep = job_state_.load(std::memory_order_relaxed) >> 16;
        const uint64_t open_ep = closed_ep + 1ull; // odd = OPEN

        dispatch_.fn.store(fn, std::memory_order_relaxed);
        dispatch_.ctx.store(ctx, std::memory_order_relaxed);
        dispatch_.total.store(total_items, std::memory_order_relaxed);
        dispatch_.active_workers.store(nt, std::memory_order_relaxed);
        dispatch_.chunk.store(chunk, std::memory_order_relaxed);
        dispatch_.grain.store(eff_grain, std::memory_order_relaxed);
        dispatch_.is_steal.store(is_steal ? 1u : 0u, std::memory_order_relaxed);
        dispatch_.is_guided.store((is_steal && is_guided) ? 1u : 0u, std::memory_order_relaxed);
        dispatch_.is_tail_fetchadd.store(eff_tail_fa ? 1u : 0u, std::memory_order_relaxed);
        next_item_.store(0ull, std::memory_order_relaxed);
        static_remaining_.store(is_steal ? 0 : (nt - 1), std::memory_order_relaxed);

        // Publish odd OPEN epoch with release ordering; wake_idle_workers executes the Dekker seq_cst fence.
        job_state_.store(open_ep << 16, std::memory_order_release);
        const bool wake_big_only = is_decode_dispatch &&
                                   (topo_.is_heterogeneous != 0u) &&
                                   (nt <= static_cast<int32_t>(topo_.big_cores));
        wake_idle_workers(wake_big_only);

        run_chunk(0, nt, total_items, chunk, eff_grain, is_steal, is_steal && is_guided, eff_tail_fa, fn, ctx);

        if (is_steal) {
            // Immediately close epoch once next_item_ >= total so preempted unstarted workers never stall!
            (void)job_state_.fetch_add(1ull << 16, std::memory_order_acq_rel);
            wait_in_flight_zero();
        } else {
            // Static 1-call-per-tid mode MUST keep epoch open until all (nt - 1) workers finish fn().
            wait_static_zero();
            (void)job_state_.fetch_add(1ull << 16, std::memory_order_acq_rel);
            wait_in_flight_zero();
        }
    }

    void run_chunk(
        int32_t tid,
        int32_t nt,
        uint32_t total,
        uint32_t chunk,
        uint32_t grain,
        bool is_steal,
        bool is_guided,
        bool is_tail_fetchadd,
        TaskFn fn,
        void* ctx
    ) {
        if (is_steal && is_guided) {
            const uint64_t total64 = static_cast<uint64_t>(total);
            const uint64_t g64 = (grain == 0u) ? 1ull : static_cast<uint64_t>(grain);
            const uint64_t nt64 = static_cast<uint64_t>(std::max<int32_t>(1, nt));
            const uint64_t denom64 = nt64 * 6ull;
            const uint64_t tail_thresh64 = is_tail_fetchadd ? (nt64 * 4ull * g64) : 0ull;
            while (true) {
                uint64_t cur = next_item_.load(std::memory_order_relaxed);
                if (cur >= total64) break;
                const uint64_t rem = total64 - cur;
                if (is_tail_fetchadd && rem <= tail_thresh64) {
                    while (true) {
                        const uint64_t beg64 = next_item_.fetch_add(g64, std::memory_order_relaxed);
                        if (beg64 >= total64) return;
                        const uint64_t end64 = std::min<uint64_t>(total64, beg64 + g64);
                        fn(ctx, tid, nt, static_cast<uint32_t>(beg64), static_cast<uint32_t>(end64));
                        if (end64 >= total64) return;
                    }
                }
                uint64_t raw = rem / denom64;
                if (raw < g64) {
                    raw = g64;
                } else {
                    const uint64_t rem_g = raw % g64;
                    if (rem_g != 0ull) raw += (g64 - rem_g);
                }
                const uint64_t end64 = std::min<uint64_t>(total64, cur + raw);
                if (next_item_.compare_exchange_weak(
                        cur, end64, std::memory_order_relaxed, std::memory_order_relaxed)) {
                    fn(ctx, tid, nt, static_cast<uint32_t>(cur), static_cast<uint32_t>(end64));
                    if (end64 >= total64) break;
                }
            }
            return;
        }
        if (is_steal && chunk > 0u) {
            const uint64_t total64 = static_cast<uint64_t>(total);
            const uint64_t chunk64 = static_cast<uint64_t>(chunk);
            while (true) {
                const uint64_t beg64 = next_item_.fetch_add(chunk64, std::memory_order_relaxed);
                if (beg64 >= total64) break;
                const uint64_t end64 = std::min<uint64_t>(total64, beg64 + chunk64);
                fn(ctx, tid, nt, static_cast<uint32_t>(beg64), static_cast<uint32_t>(end64));
                if (end64 >= total64) break;
            }
            return;
        }
        const uint32_t beg = static_cast<uint32_t>((static_cast<uint64_t>(total) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
        const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(total) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
        if (beg < end) fn(ctx, tid, nt, beg, end);
    }

    void worker_loop(int32_t tid, uint64_t seen_ep) {
        using clk = std::chrono::steady_clock;
        uint64_t seen_aff = affinity_gen_.load(std::memory_order_acquire);
        uint64_t seen_park = park_gen_.load(std::memory_order_acquire);
        bool was_active = false;
        apply_worker_affinity(tid);

        auto has_dispatch_or_ctl = [&](uint64_t st) noexcept -> bool {
            const uint64_t ep = st >> 16;
            return stop_.load(std::memory_order_acquire) ||
                   ((ep & 1ull) != 0ull && ep != seen_ep) ||
                   affinity_gen_.load(std::memory_order_acquire) != seen_aff;
        };

        const bool is_little_tier = (topo_.is_heterogeneous != 0u) && (tid >= static_cast<int32_t>(topo_.big_cores));
        NexusWaitWord& my_seq = is_little_tier ? work_seq_ : big_work_seq_;
        std::atomic<int32_t>& my_sleep = is_little_tier ? work_sleeping_ : big_work_sleeping_;

        while (true) {
            if (was_active) {
                const uint64_t spin_us = idle_spin_us_.load(std::memory_order_relaxed);
                const bool spin_enabled = (spin_us > 0ull);
                const clk::time_point deadline = spin_enabled
                    ? (clk::now() + std::chrono::microseconds(spin_us))
                    : clk::time_point::min();
                uint32_t spins = 0u;
                bool expired = !spin_enabled;
                while (!stop_.load(std::memory_order_acquire)) {
                    const uint64_t st = job_state_.load(std::memory_order_acquire);
                    if (has_dispatch_or_ctl(st)) break;
                    if (park_gen_.load(std::memory_order_acquire) != seen_park) {
                        seen_park = park_gen_.load(std::memory_order_acquire);
                        was_active = false;
                        break;
                    }
                    if (!expired && ((++spins & kSpinSampleMask) != 0u || clk::now() < deadline)) {
                        nexus_cpu_pause();
                    } else {
                        expired = true;
                        was_active = false;
                        break;
                    }
                }
            }

            if (!was_active) {
                while (!stop_.load(std::memory_order_acquire)) {
                    seen_park = park_gen_.load(std::memory_order_acquire);
                    const uint64_t st = job_state_.load(std::memory_order_acquire);
                    if (has_dispatch_or_ctl(st)) break;
                    const uint32_t ws = my_seq.load(std::memory_order_acquire);
                    my_sleep.fetch_add(1, std::memory_order_release);
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (!has_dispatch_or_ctl(job_state_.load(std::memory_order_acquire)) &&
                        my_seq.load(std::memory_order_acquire) == ws) {
                        my_seq.wait(ws);
                    }
                    my_sleep.fetch_sub(1, std::memory_order_release);
                }
            }

            if (stop_.load(std::memory_order_acquire)) return;
            const uint64_t cur_aff = affinity_gen_.load(std::memory_order_acquire);
            if (cur_aff != seen_aff) {
                seen_aff = cur_aff;
                apply_worker_affinity(tid);
            }

            // CAS-increment in_flight on odd OPEN epoch BEFORE reading dispatch_.ctx (zero UAF!).
            uint64_t st = job_state_.load(std::memory_order_acquire);
            uint64_t ep = st >> 16;
            if ((ep & 1ull) == 0ull || ep == seen_ep) {
                if (ep > seen_ep &&
                    tid < dispatch_.active_workers.load(std::memory_order_relaxed) &&
                    park_gen_.load(std::memory_order_acquire) == seen_park) {
                    seen_ep = ep;
                    was_active = true;
                } else {
                    was_active = false;
                }
                continue;
            }
            bool joined = false;
            while ((ep & 1ull) != 0ull && ep != seen_ep) {
                if ((st & kInFlightMask) >= static_cast<uint64_t>(kMaxThreads)) break;
                if (job_state_.compare_exchange_weak(
                        st, st + 1ull,
                        std::memory_order_acq_rel, std::memory_order_acquire)) {
                    joined = true;
                    break;
                }
                ep = st >> 16;
            }
            if (!joined) {
                const uint64_t cur_ep = job_state_.load(std::memory_order_acquire) >> 16;
                if (cur_ep > seen_ep &&
                    tid < dispatch_.active_workers.load(std::memory_order_relaxed) &&
                    park_gen_.load(std::memory_order_acquire) == seen_park) {
                    if ((cur_ep & 1ull) == 0ull) seen_ep = cur_ep;
                    was_active = true;
                } else {
                    was_active = false;
                }
                continue;
            }

            // Safe to read published descriptor while holding in_flight reference.
            const TaskFn d_fn = dispatch_.fn.load(std::memory_order_relaxed);
            void* const d_ctx = dispatch_.ctx.load(std::memory_order_relaxed);
            const uint32_t d_total = dispatch_.total.load(std::memory_order_relaxed);
            const int32_t d_active = dispatch_.active_workers.load(std::memory_order_relaxed);
            const uint32_t d_chunk = dispatch_.chunk.load(std::memory_order_relaxed);
            const uint32_t d_grain = dispatch_.grain.load(std::memory_order_relaxed);
            const bool d_is_steal = (dispatch_.is_steal.load(std::memory_order_relaxed) != 0u);
            const bool d_is_guided = (dispatch_.is_guided.load(std::memory_order_relaxed) != 0u);
            const bool d_tail_fa = (dispatch_.is_tail_fetchadd.load(std::memory_order_relaxed) != 0u);
            seen_ep = ep;

            if (tid < d_active && d_fn != nullptr) {
                run_chunk(tid, d_active, d_total, d_chunk, d_grain, d_is_steal, d_is_guided, d_tail_fa, d_fn, d_ctx);
                if (!d_is_steal) {
                    if (static_remaining_.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                        wake_barrier_waiter();
                    }
                }
                was_active = true;
            } else {
                // Unassigned worker (tid >= d_active): skip idle spin and park immediately!
                was_active = false;
            }

            // Release in_flight reference; last finishing worker on closed epoch wakes tid=0.
            const uint64_t prev_st = job_state_.fetch_sub(1ull, std::memory_order_seq_cst);
            const uint64_t after_ep = prev_st >> 16;
            const uint32_t after_inf = static_cast<uint32_t>(prev_st & kInFlightMask) - 1u;
            if ((after_ep & 1ull) == 0ull && after_inf == 0u) {
                wake_barrier_waiter();
            }
        }
    }

    void stop_workers() {
        if (workers_.empty()) return;
        stop_.store(true, std::memory_order_seq_cst);
        wake_idle_workers(false);
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    mutable std::mutex api_mtx_;
    std::vector<std::thread> workers_;
    CpuTopologyInfo topo_{};
    uint32_t phys_cores_ = 1u;
    std::vector<int32_t> big_cpu_ids_;
    std::vector<int32_t> little_cpu_ids_;
    std::vector<int32_t> phys_cpu_ids_;
    std::vector<WinCpuGroupSlot> big_win_slots_;
    std::vector<WinCpuGroupSlot> little_win_slots_;
    std::vector<WinCpuGroupSlot> phys_win_slots_;
    std::vector<WinCpuGroupSlot> all_win_groups_;
    bool explicit_env_threads_ = false;
    bool explicit_env_policy_ = false;
    std::atomic<bool> cooldown_enabled_{false};
    std::atomic<uint32_t> consec_stall_count_{0u};
    std::atomic<uint32_t> static_cooldown_dispatches_{0u};
    alignas(64) std::atomic<uint64_t> barrier_spin_us_{kDefaultBarrierSpinUs};
    alignas(64) std::atomic<uint64_t> idle_spin_us_{kDefaultIdleSpinUs};
    alignas(64) std::atomic<int32_t> core_policy_{0};
    alignas(64) std::atomic<int32_t> decode_threads_{1};
    alignas(64) int32_t num_threads_ = 1;
    alignas(64) std::atomic<bool> stop_{false};
    DispatchDesc dispatch_{};
    alignas(64) std::atomic<uint64_t> job_state_{0ull}; // (epoch << 16) | in_flight, odd=OPEN, even=CLOSED
    alignas(64) std::atomic<uint64_t> next_item_{0ull};
    alignas(64) std::atomic<int32_t> static_remaining_{0};
    alignas(64) std::atomic<uint64_t> affinity_gen_{0ull};
    alignas(64) std::atomic<uint64_t> park_gen_{0ull};
    alignas(64) std::atomic<int32_t> work_sleeping_{0};
    alignas(64) std::atomic<int32_t> big_work_sleeping_{0};
    alignas(64) std::atomic<int32_t> barrier_sleeping_{0};
    NexusWaitWord work_seq_{};
    NexusWaitWord big_work_seq_{};
    NexusWaitWord barrier_wait_{};
};

// Shared process-wide spin pool inside the nexus_core binary.
inline NexusSpinPool& nexus_global_spin_pool() {
    static NexusSpinPool pool;
    return pool;
}

inline uint32_t pool_num_threads_v1() noexcept {
    return static_cast<uint32_t>(std::max<int32_t>(1, nexus_global_spin_pool().num_threads()));
}

inline uint64_t pool_get_idle_spin_us_v1() noexcept {
    return nexus_global_spin_pool().get_idle_spin_us();
}

inline void pool_set_barrier_spin_us_v2(uint64_t spin_us) noexcept {
    nexus_global_spin_pool().set_barrier_spin_us(spin_us);
}

inline void pool_set_cooldown_enabled_v2(int32_t enabled) noexcept {
    nexus_global_spin_pool().set_cooldown_enabled(enabled != 0);
}

inline uint32_t pool_decode_threads_v2() noexcept {
    return static_cast<uint32_t>(std::max<int32_t>(1, nexus_global_spin_pool().decode_threads()));
}

inline void pool_parallel_for_v1(
    uint32_t total,
    uint32_t min_chunk,
    void (*fn)(void* ctx, uint32_t begin, uint32_t end, uint32_t tid),
    void* ctx
) {
    if (total == 0u || !fn) return;
    const uint32_t min_par = (min_chunk == 0u) ? 1u : min_chunk;
    nexus_global_spin_pool().parallel_for_tid_min(
        total, min_par,
        [fn, ctx](int32_t tid, int32_t, uint32_t beg, uint32_t end) {
            fn(ctx, beg, end, static_cast<uint32_t>(tid));
        });
}

inline void pool_parallel_for_steal_v2(
    uint32_t total,
    uint32_t min_par_items,
    uint32_t grain,
    uint32_t max_threads,
    uint32_t flags,
    void (*fn)(void* ctx, uint32_t begin, uint32_t end, uint32_t tid, uint32_t nt),
    void* ctx
) {
    if (total == 0u || !fn) return;
    const uint32_t min_par = (min_par_items == 0u) ? 1u : min_par_items;
    nexus_global_spin_pool().parallel_for_steal_v2(
        total, min_par, grain, max_threads, flags,
        [fn, ctx](int32_t tid, int32_t nt, uint32_t beg, uint32_t end) {
            fn(ctx, beg, end, static_cast<uint32_t>(tid), static_cast<uint32_t>(nt));
        });
}

}  // namespace nexus::io
