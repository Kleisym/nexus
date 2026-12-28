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
#include <condition_variable>
#include <cstdint>
#include <cstdio>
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
  #if defined(__linux__)
    #include <sched.h>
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

struct DetectedCpuTopology {
    CpuTopologyInfo info;
    std::vector<int32_t> big_cpu_ids;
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

#if defined(_WIN32)
    DWORD req_bytes = 0u;
    ::GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &req_bytes);
    if (req_bytes > 0u) {
        std::vector<uint8_t> buf(req_bytes);
        if (::GetLogicalProcessorInformationEx(
                RelationProcessorCore,
                reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                &req_bytes)) {
            struct CoreRec { uint8_t eff; uint32_t logical; std::vector<int32_t> g0_cpus; };
            std::vector<CoreRec> recs;
            recs.reserve(64u);
            uint8_t min_eff = 255u;
            uint8_t max_eff = 0u;
            uint32_t total_logical = 0u;
            size_t off = 0u;
            while (off + sizeof(DWORD) * 2u <= req_bytes) {
                const auto* item = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                if (item->Size == 0u || off + item->Size > req_bytes) break;
                if (item->Relationship == RelationProcessorCore) {
                    const uint8_t eff = static_cast<uint8_t>(item->Processor.EfficiencyClass);
                    uint32_t cnt = 0u;
                    std::vector<int32_t> g0_cpus;
                    for (WORD gi = 0u; gi < item->Processor.GroupCount; ++gi) {
                        uint64_t gmask = static_cast<uint64_t>(item->Processor.GroupMask[gi].Mask);
                        cnt += static_cast<uint32_t>(std::popcount(gmask));
                        if (gi == 0u && item->Processor.GroupMask[gi].Group == 0u) {
                            while (gmask != 0ull) {
                                const int32_t cid = static_cast<int32_t>(std::countr_zero(gmask));
                                g0_cpus.push_back(cid);
                                gmask &= (gmask - 1ull);
                            }
                        }
                    }
                    if (cnt == 0u) cnt = 1u;
                    recs.push_back({eff, cnt, std::move(g0_cpus)});
                    total_logical += cnt;
                    if (eff < min_eff) min_eff = eff;
                    if (eff > max_eff) max_eff = eff;
                }
                off += item->Size;
            }
            if (!recs.empty() && total_logical > 0u) {
                out.info.total_cores = total_logical;
                if (max_eff > min_eff) {
                    uint32_t big_cnt = 0u;
                    for (const auto& cr : recs) {
                        if (cr.eff == max_eff) {
                            big_cnt += cr.logical;
                            for (int32_t cid : cr.g0_cpus) out.big_cpu_ids.push_back(cid);
                        }
                    }
                    std::sort(out.big_cpu_ids.begin(), out.big_cpu_ids.end());
                    if (big_cnt >= 1u && big_cnt < total_logical) {
                        out.info.big_cores = big_cnt;
                        out.info.little_cores = total_logical - big_cnt;
                        out.info.is_heterogeneous = 1u;
                        out.info.decode_threads = big_cnt;
                    } else {
                        out.info.big_cores = total_logical;
                        out.info.little_cores = 0u;
                        out.info.decode_threads = total_logical;
                    }
                } else {
                    out.info.big_cores = total_logical;
                    out.info.little_cores = 0u;
                    out.info.decode_threads = total_logical;
                }
            }
        }
    }
#elif defined(__linux__)
    const uint32_t scan_limit = std::min<uint32_t>(256u, std::max<uint32_t>(hw, 64u));
    std::vector<std::pair<int32_t, uint64_t>> freqs;
    std::vector<std::pair<int32_t, uint64_t>> caps;
    freqs.reserve(hw);
    caps.reserve(hw);
    char path_buf[128];
    for (uint32_t cpu = 0u; cpu < scan_limit; ++cpu) {
        std::snprintf(path_buf, sizeof(path_buf),
                      "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", cpu);
        const uint64_t fkhz = read_sysfs_u64(path_buf);
        if (fkhz > 0ull) freqs.emplace_back(static_cast<int32_t>(cpu), fkhz);
        std::snprintf(path_buf, sizeof(path_buf),
                      "/sys/devices/system/cpu/cpu%u/cpu_capacity", cpu);
        const uint64_t cap = read_sysfs_u64(path_buf);
        if (cap > 0ull) caps.emplace_back(static_cast<int32_t>(cpu), cap);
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
            for (const auto& kv : metric) {
                if (kv.second * 100ull >= peak * 85ull) {
                    out.big_cpu_ids.push_back(kv.first);
                    ++big_cnt;
                }
            }
            const uint32_t total_det = static_cast<uint32_t>(metric.size());
            out.info.total_cores = total_det;
            if (big_cnt >= 1u && big_cnt < total_det) {
                out.info.big_cores = big_cnt;
                out.info.little_cores = total_det - big_cnt;
                out.info.is_heterogeneous = 1u;
                out.info.decode_threads = big_cnt;
            } else {
                out.info.big_cores = total_det;
                out.info.little_cores = 0u;
                out.info.decode_threads = total_det;
            }
            if (use_freq) {
                out.info.max_freq_mhz = static_cast<uint32_t>(peak / 1000ull);
                out.info.min_freq_mhz = static_cast<uint32_t>(lo / 1000ull);
            }
        }
    }
#endif
    return out;
}

// ============================================================================
// Hybrid Spin-Then-Sleep Persistent Thread Pool
// ============================================================================
class NexusSpinPool {
public:
    static constexpr int32_t kMaxThreads = 64;
    static constexpr uint32_t kBarrierSpinIters = 4096u;
    static constexpr uint32_t kIdleSpinIters = 16384u;

    NexusSpinPool() {
        DetectedCpuTopology det = detect_cpu_topology();
        topo_ = det.info;
        big_cpu_ids_ = std::move(det.big_cpu_ids);

        uint32_t hw = topo_.total_cores;
        if (hw == 0u) hw = 4u;
        if (hw > static_cast<uint32_t>(kMaxThreads)) hw = static_cast<uint32_t>(kMaxThreads);
        int32_t target = static_cast<int32_t>(hw);

        auto read_env_str = [](const char* name) -> std::string {
#if defined(_MSC_VER)
            char* env_buf = nullptr;
            size_t env_len = 0u;
            std::string res;
            if (_dupenv_s(&env_buf, &env_len, name) == 0 && env_buf != nullptr) {
                res.assign(env_buf);
                std::free(env_buf);
            }
            return res;
#else
            const char* val = std::getenv(name);
            return val ? std::string(val) : std::string();
#endif
        };

        const std::string env_threads = read_env_str("NEXUS_CPU_THREADS");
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
        const std::string env_pol = read_env_str("NEXUS_CORE_POLICY");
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
            affinity_gen_.fetch_add(1u, std::memory_order_release);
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
        recompute_decode_threads_locked();
        stop_.store(false, std::memory_order_release);
        const uint64_t start_gen = gen_.load(std::memory_order_relaxed);
        const int32_t nw = num_threads_ - 1;
        workers_.reserve(static_cast<size_t>(nw));
        for (int32_t tid = 1; tid <= nw; ++tid) {
            workers_.emplace_back([this, tid, start_gen]() { worker_loop(tid, start_gen); });
        }
    }

    int32_t set_core_policy(int32_t policy) {
        if (policy < 0 || policy > 2) return -1;
        std::lock_guard<std::mutex> lk(api_mtx_);
        core_policy_.store(policy, std::memory_order_release);
        explicit_env_policy_ = true;
        recompute_decode_threads_locked();
        affinity_gen_.fetch_add(1u, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> wlk(wake_mtx_);
            wake_cv_.notify_all();
        }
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

    // Dispatches [0, total_items) across threads when total_items >= min_par_items.
    // Callback receives (tid, active_nt, beg, end). Static contiguous slice per tid.
    void parallel_for_tid_min(
        uint32_t total_items,
        uint32_t min_par_items,
        const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>& fn
    ) {
        parallel_for_tid_cap(total_items, min_par_items, num_threads_, false, fn);
    }

    // Decode-tuned dispatch: under AUTO or BIG_ONLY on heterogeneous big.LITTLE SoCs,
    // caps active threads to decode_threads (big_cores when heterogeneous).
    void parallel_for_decode_tid_min(
        uint32_t total_items,
        uint32_t min_par_items,
        const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>& fn
    ) {
        const int32_t cap = decode_threads_.load(std::memory_order_acquire);
        parallel_for_tid_cap(total_items, min_par_items, cap, false, fn);
    }

    // Dispatches [0, total_items) across threads; callback receives (tid, active_nt, beg, end).
    // Static contiguous slice per tid (safe for callers relying on single call per tid).
    void parallel_for_tid(
        uint32_t total_items,
        const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>& fn
    ) {
        parallel_for_tid_min(total_items, 32u, fn);
    }

    template <typename Fn>
    void parallel_for_min(uint32_t total_items, uint32_t min_par_items, Fn&& fn) {
        parallel_for_tid_cap(total_items, min_par_items, num_threads_, false, [&](int32_t, int32_t, uint32_t beg, uint32_t end) {
            fn(beg, end);
        });
    }

    void parallel_for(uint32_t total_items, const std::function<void(uint32_t, uint32_t)>& fn) {
        parallel_for_tid_cap(total_items, 32u, num_threads_, false, [&](int32_t, int32_t, uint32_t beg, uint32_t end) {
            fn(beg, end);
        });
    }

private:
    void recompute_decode_threads_locked() noexcept {
        const int32_t pol = core_policy_.load(std::memory_order_relaxed);
        int32_t dt = num_threads_;
        if (topo_.is_heterogeneous != 0u && topo_.big_cores >= 1u) {
            if (pol == 1 || (pol == 0 && (explicit_env_policy_ || !explicit_env_threads_))) {
                dt = std::min<int32_t>(num_threads_, static_cast<int32_t>(topo_.big_cores));
            }
        }
        if (dt < 1) dt = 1;
        decode_threads_.store(dt, std::memory_order_release);
        topo_.active_policy = pol;
        topo_.decode_threads = static_cast<uint32_t>(dt);
    }

    void apply_worker_affinity(int32_t tid) const noexcept {
#if defined(__linux__) && defined(CPU_SETSIZE)
        if (topo_.is_heterogeneous == 0u || big_cpu_ids_.empty()) return;
        const int32_t pol = core_policy_.load(std::memory_order_acquire);
        cpu_set_t set;
        CPU_ZERO(&set);
        if (pol == 0 || pol == 1) {
            if (tid >= 0 && static_cast<size_t>(tid) < big_cpu_ids_.size()) {
                const int32_t cid = big_cpu_ids_[static_cast<size_t>(tid)];
                if (cid >= 0 && cid < CPU_SETSIZE) CPU_SET(cid, &set);
            } else {
                for (int32_t cid : big_cpu_ids_) {
                    if (cid >= 0 && cid < CPU_SETSIZE) CPU_SET(cid, &set);
                }
            }
        } else {
            const uint32_t lim = std::min<uint32_t>(topo_.total_cores, static_cast<uint32_t>(CPU_SETSIZE));
            for (uint32_t cid = 0u; cid < lim; ++cid) CPU_SET(static_cast<int>(cid), &set);
        }
        (void)::sched_setaffinity(0, sizeof(set), &set); // best-effort; ignore EPERM silently
#elif defined(_WIN32)
        if (topo_.is_heterogeneous == 0u || big_cpu_ids_.empty()) return;
        const int32_t pol = core_policy_.load(std::memory_order_acquire);
        const uint32_t max_bits = static_cast<uint32_t>(sizeof(DWORD_PTR) * 8u);
        DWORD_PTR mask = 0;
        if (pol == 0 || pol == 1) {
            if (tid >= 0 && static_cast<size_t>(tid) < big_cpu_ids_.size()) {
                const int32_t cid = big_cpu_ids_[static_cast<size_t>(tid)];
                if (cid >= 0 && static_cast<uint32_t>(cid) < max_bits) {
                    mask = (static_cast<DWORD_PTR>(1) << cid);
                }
            } else {
                for (int32_t cid : big_cpu_ids_) {
                    if (cid >= 0 && static_cast<uint32_t>(cid) < max_bits) {
                        mask |= (static_cast<DWORD_PTR>(1) << cid);
                    }
                }
            }
        } else {
            const uint32_t lim = std::min<uint32_t>(topo_.total_cores, max_bits);
            mask = (lim >= max_bits) ? (~static_cast<DWORD_PTR>(0)) : ((static_cast<DWORD_PTR>(1) << lim) - 1u);
        }
        if (mask != 0) {
            (void)::SetThreadAffinityMask(::GetCurrentThread(), mask);
        }
#else
        (void)tid;
#endif
    }

    void parallel_for_tid_cap(
        uint32_t total_items,
        uint32_t min_par_items,
        int32_t max_nt,
        bool dynamic_chunks,
        const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>& fn
    ) {
        if (total_items == 0u) return;
        const uint32_t min_par = (min_par_items == 0u) ? 1u : min_par_items;
        const int32_t eff_cap = std::max<int32_t>(1, std::min<int32_t>(num_threads_, max_nt));
        if (eff_cap <= 1 || total_items < min_par) {
            fn(0, 1, 0u, total_items);
            return;
        }
        std::lock_guard<std::mutex> lk(api_mtx_);
        const int32_t nt = std::min<int32_t>(eff_cap, static_cast<int32_t>(total_items));
        if (nt <= 1) {
            fn(0, 1, 0u, total_items);
            return;
        }
        const uint32_t chunk = (dynamic_chunks && total_items >= 64u && total_items <= 0xC0000000u)
            ? std::max<uint32_t>(8u, total_items / static_cast<uint32_t>(nt * 8))
            : 0u;
        current_fn_ = &fn;
        current_total_ = total_items;
        active_workers_ = nt;
        chunk_size_ = chunk;
        next_tile_.store(0u, std::memory_order_relaxed);
        pending_.store(nt - 1, std::memory_order_release);
        gen_.fetch_add(1u, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> wlk(wake_mtx_);
            wake_cv_.notify_all();
        }

        run_chunk(0, nt, total_items, chunk, fn);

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

    void run_chunk(
        int32_t tid,
        int32_t nt,
        uint32_t total,
        uint32_t chunk,
        const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>& fn
    ) {
        if (chunk > 0u) {
            while (true) {
                const uint32_t beg = next_tile_.fetch_add(chunk, std::memory_order_relaxed);
                if (beg >= total) break;
                const uint32_t end = (total - beg > chunk) ? (beg + chunk) : total;
                fn(tid, nt, beg, end);
            }
            return;
        }
        const uint32_t beg = static_cast<uint32_t>((static_cast<uint64_t>(total) * static_cast<uint64_t>(tid)) / static_cast<uint64_t>(nt));
        const uint32_t end = static_cast<uint32_t>((static_cast<uint64_t>(total) * static_cast<uint64_t>(tid + 1)) / static_cast<uint64_t>(nt));
        if (beg < end) fn(tid, nt, beg, end);
    }

    void worker_loop(int32_t tid, uint64_t seen_gen) {
        uint64_t seen_aff = affinity_gen_.load(std::memory_order_acquire);
        apply_worker_affinity(tid);
        while (true) {
            // Brief spin for ultra-low burst dispatch latency, then sleep on CV to save CPU/battery.
            uint32_t spins = 0u;
            while (gen_.load(std::memory_order_acquire) == seen_gen &&
                   affinity_gen_.load(std::memory_order_acquire) == seen_aff &&
                   !stop_.load(std::memory_order_acquire)) {
                if (++spins < kIdleSpinIters) {
                    nexus_cpu_pause();
                } else {
                    std::unique_lock<std::mutex> wlk(wake_mtx_);
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    wake_cv_.wait(wlk, [&]() {
                        return stop_.load(std::memory_order_acquire) ||
                               gen_.load(std::memory_order_seq_cst) != seen_gen ||
                               affinity_gen_.load(std::memory_order_seq_cst) != seen_aff;
                    });
                    sleeping_.fetch_sub(1, std::memory_order_release);
                    break;
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            const uint64_t cur_aff = affinity_gen_.load(std::memory_order_acquire);
            if (cur_aff != seen_aff) {
                seen_aff = cur_aff;
                apply_worker_affinity(tid);
            }
            const uint64_t cur_gen = gen_.load(std::memory_order_acquire);
            if (cur_gen == seen_gen) continue;
            seen_gen = cur_gen;

            if (tid < active_workers_ && current_fn_ != nullptr) {
                run_chunk(tid, active_workers_, current_total_, chunk_size_, *current_fn_);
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

    mutable std::mutex api_mtx_;
    std::mutex wake_mtx_;
    std::condition_variable wake_cv_;
    std::vector<std::thread> workers_;
    CpuTopologyInfo topo_{};
    std::vector<int32_t> big_cpu_ids_;
    bool explicit_env_threads_ = false;
    bool explicit_env_policy_ = false;
    alignas(64) std::atomic<int32_t> core_policy_{0};
    alignas(64) std::atomic<int32_t> decode_threads_{1};
    alignas(64) int32_t num_threads_ = 1;
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) const std::function<void(int32_t, int32_t, uint32_t, uint32_t)>* current_fn_ = nullptr;
    alignas(64) uint32_t current_total_ = 0;
    alignas(64) int32_t active_workers_ = 0;
    alignas(64) uint32_t chunk_size_ = 0;
    alignas(64) std::atomic<uint32_t> next_tile_{0};
    alignas(64) std::atomic<uint64_t> gen_{0};
    alignas(64) std::atomic<uint64_t> affinity_gen_{0};
    alignas(64) std::atomic<int32_t> pending_{0};
    alignas(64) std::atomic<int32_t> sleeping_{0};
};

// Shared process-wide spin pool inside the nexus_core binary.
inline NexusSpinPool& nexus_global_spin_pool() {
    static NexusSpinPool pool;
    return pool;
}

}  // namespace nexus::io
