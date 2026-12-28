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
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
  #include <malloc.h>
#else
  #include <cerrno>
  #include <fcntl.h>
  #include <sys/stat.h>
  #include <unistd.h>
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
#elif defined(NEXUS_PORTABLE_ARM64) && !defined(_MSC_VER)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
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
        direct_io_ = false;
        file_size_ = static_cast<uint64_t>(st.st_size);
        return true;
#endif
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
        const uint64_t aligned_off = offset & ~(kSectorAlign - 1u);
        const uint64_t end_off = offset + len;
        const uint64_t aligned_end = (end_off + kSectorAlign - 1u) & ~(kSectorAlign - 1u);
        const uint64_t stage_bytes = aligned_end - aligned_off;
        const size_t max_chunk = 1u << 20; // 1 MiB chunk
        const size_t alloc_sz = static_cast<size_t>(std::min<uint64_t>(stage_bytes, max_chunk));

        uint8_t* stage = static_cast<uint8_t*>(aligned_alloc_page(alloc_sz, static_cast<size_t>(kSectorAlign)));
        if (!stage) {
            if (err) *err = "aligned_alloc_page failed";
            return false;
        }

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
        aligned_free_page(stage);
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
    bool direct_io_ = false;
    mutable uint64_t file_size_ = 0;
};

// ============================================================================
// Hybrid Spin-Then-Sleep Persistent Thread Pool
// ============================================================================
class NexusSpinPool {
public:
    static constexpr int32_t kMaxThreads = 64;
    static constexpr uint32_t kBarrierSpinIters = 4096u;
    static constexpr uint32_t kIdleSpinIters = 16384u;

    NexusSpinPool() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 4u;
        if (hw > static_cast<unsigned>(kMaxThreads)) hw = static_cast<unsigned>(kMaxThreads);
        int32_t target = static_cast<int32_t>(hw);
        auto parse_env_threads = [&](const char* val) noexcept {
            if (!val || val[0] == '\0') return;
            char* endp = nullptr;
            long parsed = std::strtol(val, &endp, 10);
            if (endp != val && parsed > 0) {
                while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
                if (*endp == '\0') {
                    if (parsed > kMaxThreads) parsed = kMaxThreads;
                    target = static_cast<int32_t>(parsed);
                }
            }
        };
#if defined(_MSC_VER)
        char* env_buf = nullptr;
        size_t env_len = 0u;
        if (_dupenv_s(&env_buf, &env_len, "NEXUS_CPU_THREADS") == 0 && env_buf != nullptr) {
            parse_env_threads(env_buf);
            std::free(env_buf);
        }
#else
        parse_env_threads(std::getenv("NEXUS_CPU_THREADS"));
#endif
        resize(target);
    }

    ~NexusSpinPool() { stop_workers(); }

    NexusSpinPool(const NexusSpinPool&) = delete;
    NexusSpinPool& operator=(const NexusSpinPool&) = delete;

    void resize(int32_t n) {
        if (n < 1) n = 1;
        if (n > kMaxThreads) n = kMaxThreads;
        std::lock_guard<std::mutex> lk(api_mtx_);
        if (n == num_threads_) return;
        stop_workers();
        num_threads_ = n;
        stop_.store(false, std::memory_order_release);
        const uint64_t start_gen = gen_.load(std::memory_order_relaxed);
        const int32_t nw = num_threads_ - 1;
        workers_.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 1; tid <= nw; ++tid) {
            workers_.emplace_back([this, tid, start_gen]() { worker_loop(tid, start_gen); });
        }
    }

    int32_t num_threads() const noexcept { return num_threads_; }

    // Dispatches [0, total_items) across threads when total_items >= min_par_items.
    // Callback receives (tid, active_nt, beg, end). Uses no dummy padding.
    void parallel_for_tid_min(
        uint32_t total_items,
        uint32_t min_par_items,
        const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>& fn
    ) {
        if (total_items == 0u) return;
        const uint32_t min_par = (min_par_items == 0u) ? 1u : min_par_items;
        if (num_threads_ <= 1 || total_items < min_par) {
            fn(0, 1, 0u, total_items);
            return;
        }
        std::lock_guard<std::mutex> lk(api_mtx_);
        const int32_t nt = std::min<int32_t>(num_threads_, static_cast<int32_t>(total_items));
        if (nt <= 1) {
            fn(0, 1, 0u, total_items);
            return;
        }
        current_fn_ = &fn;
        current_total_ = total_items;
        active_workers_ = nt;
        pending_.store(nt - 1, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> wlk(wake_mtx_);
            wake_cv_.notify_all();
        }

        run_chunk(0, nt, total_items, fn);

        uint32_t spins = 0u;
        while (pending_.load(std::memory_order_acquire) > 0) {
            if (++spins < kBarrierSpinIters) {
                nexus_cpu_pause();
            } else {
                std::this_thread::yield();
            }
        }
        current_fn_ = nullptr;
    }

    // Dispatches [0, total_items) across threads; callback receives (tid, active_nt, beg, end).
    void parallel_for_tid(
        uint32_t total_items,
        const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>& fn
    ) {
        parallel_for_tid_min(total_items, 32u, fn);
    }

    template <typename Fn>
    void parallel_for_min(uint32_t total_items, uint32_t min_par_items, Fn&& fn) {
        parallel_for_tid_min(total_items, min_par_items, [&](int32_t, int32_t, uint32_t beg, uint32_t end) {
            fn(beg, end);
        });
    }

    void parallel_for(uint32_t total_items, const std::function<void(uint32_t, uint32_t)>& fn) {
        parallel_for_tid_min(total_items, 32u, [&](int32_t, int32_t, uint32_t beg, uint32_t end) {
            fn(beg, end);
        });
    }

private:
    static void run_chunk(
        int32_t tid,
        int32_t nt,
        uint32_t total,
        const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>& fn
    ) {
        const uint32_t beg = static_cast<uint32_t>((static_cast<uint64_t>(total) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
        const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(total) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
        if (beg < end) fn(tid, nt, beg, end);
    }

    void worker_loop(int32_t tid, uint64_t seen_gen) {
        while (true) {
            // Brief spin for ultra-low burst dispatch latency, then sleep on CV to save CPU/battery.
            uint32_t spins = 0u;
            while (gen_.load(std::memory_order_acquire) == seen_gen &&
                   !stop_.load(std::memory_order_acquire)) {
                if (++spins < kIdleSpinIters) {
                    nexus_cpu_pause();
                } else {
                    std::unique_lock<std::mutex> wlk(wake_mtx_);
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    wake_cv_.wait(wlk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               gen_.load(std::memory_order_seq_cst) != seen_gen;
                    });
                    sleeping_.fetch_sub(1, std::memory_order_release);
                    break;
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            const uint64_t cur_gen = gen_.load(std::memory_order_acquire);
            if (cur_gen == seen_gen) continue;
            seen_gen = cur_gen;

            if (tid < active_workers_ && current_fn_ != nullptr) {
                run_chunk(tid, active_workers_, current_total_, *current_fn_);
                pending_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    void stop_workers() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> wlk(wake_mtx_);
            stop_.store(true, std::memory_order_release);
        }
        wake_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    std::mutex api_mtx_;
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    std::vector<std::thread> workers_;
    int32_t num_threads_ = 1;
    std::atomic<bool> stop_{false};
    const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>* current_fn_ = nullptr;
    uint32_t current_total_ = 0;
    int32_t active_workers_ = 0;
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<int32_t> pending_{0};
    alignas(64) std::atomic<int32_t> sleeping_{0};
};

// Shared process-wide spin pool inside the nexus_core binary.
inline NexusSpinPool& nexus_global_spin_pool() {
    static NexusSpinPool pool;
    return pool;
}

}  // namespace nexus::io
