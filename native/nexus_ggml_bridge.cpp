/*
 * NEXUS v33.0 NOVA llama.cpp / ggml Bridge, Async State Vault & Speculative Auto-Gate
 *
 * Portable C++20 implementation for:
 *   - Windows MSVC x64
 *   - Linux / macOS GCC & Clang
 *   - Android ARM64 NDK (API 28+)
 *
 * Provides:
 *   - Drop-in ggml tensor compute dispatch with clean fallback codes (1=ok, 0=fallback, <0=err)
 *   - Bounded L1 hot-RAM LRU + single background writer state vault (zero disk I/O or fsync
 *     on the inference critical path, atomic .tmp + replace writes, strong read-after-write)
 *   - Hardware & architecture-aware speculative decoding draft-length gate
 */

#ifndef NEXUS_STATIC
  #ifndef NEXUS_BUILD_DLL
    #define NEXUS_BUILD_DLL
  #endif
#endif
#include "nexus_c_api.h"
#include "nexus_io_portable.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <windows.h>
#else
  #include <cerrno>
  #include <fcntl.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace {

constexpr uint8_t kStateCodecMagic[8] = {'N', 'X', 'S', 'T', '3', '3', '0', '1'};
constexpr uint8_t kVaultRawMagic[8]   = {'N', 'X', 'V', 'R', '3', '3', '0', '1'};
constexpr size_t  kHeaderBytes        = 24u;
constexpr uint64_t kSsmMaxStateBytes  = 1048576ull; // 1 MiB
constexpr uint32_t kMaxDraftLenCap    = 32u;

inline std::filesystem::path path_from_utf8(const std::string& utf8) {
    std::u8string u8;
    u8.reserve(utf8.size());
    for (unsigned char c : utf8) {
        u8.push_back(static_cast<char8_t>(c));
    }
    return std::filesystem::path(u8);
}

inline void parallel_memcpy_fast(uint8_t* dst, const uint8_t* src, size_t len) noexcept {
    constexpr size_t kParallelThreshold = 1u << 20; // 1 MiB
    constexpr size_t kStripeAlign = 64u;
    if (len == 0u || !dst || !src) {
        return;
    }
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint64_t n_stripes_u64 = (static_cast<uint64_t>(len) + (kStripeAlign - 1u)) / kStripeAlign;
    if (len < kParallelThreshold || pool.num_threads() <= 1 ||
        n_stripes_u64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        std::memcpy(dst, src, len);
        return;
    }
    const uint32_t n_stripes = static_cast<uint32_t>(n_stripes_u64);
    pool.parallel_for_steal_min(
        n_stripes, 16384u, 4096u,
        [dst, src, len](uint32_t s_beg, uint32_t s_end) noexcept {
            const size_t off = static_cast<size_t>(s_beg) * kStripeAlign;
            const size_t end = std::min<size_t>(len, static_cast<size_t>(s_end) * kStripeAlign);
            if (end > off) {
                std::memcpy(dst + off, src + off, end - off);
            }
        });
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
    for (size_t i = 0; i < 8u; ++i) {
        p[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFull);
    }
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0ull;
    for (size_t i = 0; i < 8u; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8u);
    }
    return v;
}

inline std::filesystem::path make_key_path(const std::filesystem::path& dir, uint64_t key_id) {
    char name[48];
    std::snprintf(name, sizeof(name), "key_%016llx.nxst", static_cast<unsigned long long>(key_id));
    return dir / name;
}

inline std::filesystem::path make_tmp_path(const std::filesystem::path& dir, uint64_t key_id) {
    char name[56];
    std::snprintf(name, sizeof(name), "key_%016llx.nxst.tmp", static_cast<unsigned long long>(key_id));
    return dir / name;
}

bool write_file_atomic_2vec(
    const std::filesystem::path& dst_path,
    const std::filesystem::path& tmp_path,
    const uint8_t* p0,
    size_t len0,
    const uint8_t* p1,
    size_t len1
) noexcept {
#if defined(_WIN32)
    HANDLE h = ::CreateFileW(
        tmp_path.c_str(),
        GENERIC_WRITE,
        0,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }

    auto write_span = [h](const uint8_t* ptr, size_t len) noexcept -> bool {
        size_t done = 0u;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - done, 16u << 20));
            DWORD written = 0u;
            if (!::WriteFile(h, ptr + done, chunk, &written, nullptr) || written == 0u) {
                return false;
            }
            done += static_cast<size_t>(written);
        }
        return true;
    };

    bool ok = true;
    if (len0 > 0u) {
        ok = (p0 != nullptr) && write_span(p0, len0);
    }
    if (ok && len1 > 0u) {
        ok = (p1 != nullptr) && write_span(p1, len1);
    }
    if (!::CloseHandle(h)) {
        ok = false;
    }
    if (!ok) {
        ::DeleteFileW(tmp_path.c_str());
        return false;
    }
    if (!::MoveFileExW(tmp_path.c_str(), dst_path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        ::DeleteFileW(tmp_path.c_str());
        return false;
    }
    return true;
#else
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        return false;
    }

    auto write_span = [fd](const uint8_t* ptr, size_t len) noexcept -> bool {
        size_t done = 0u;
        while (done < len) {
            const ssize_t n = ::write(fd, ptr + done, len - done);
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                return false;
            }
            if (n == 0) {
                return false;
            }
            done += static_cast<size_t>(n);
        }
        return true;
    };

    bool ok = true;
    if (len0 > 0u) {
        ok = (p0 != nullptr) && write_span(p0, len0);
    }
    if (ok && len1 > 0u) {
        ok = (p1 != nullptr) && write_span(p1, len1);
    }
    if (::close(fd) != 0) {
        ok = false;
    }
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
#endif
}

bool write_file_atomic(
    const std::filesystem::path& dst_path,
    const std::filesystem::path& tmp_path,
    const uint8_t* data,
    size_t len
) noexcept {
    return write_file_atomic_2vec(dst_path, tmp_path, data, len, nullptr, 0u);
}

bool should_probe_compress_bf16(const uint8_t* src, uint64_t src_len, uint32_t min_gain_pct) noexcept {
    if (min_gain_pct == 0u || !src || src_len < 256u || (src_len & 1u) != 0u) {
        return false;
    }
    const uint64_t probe_elems = std::min<uint64_t>(src_len >> 1, 4096ull);
    uint32_t exp_h[256] = {}, sm_h[256] = {};
    for (uint64_t i = 0u; i < probe_elems; ++i) {
        uint16_t w = 0u;
        std::memcpy(&w, src + (i << 1), 2u);
        exp_h[(w >> 7) & 0xFFu] += 1u;
        sm_h[((w >> 8) & 0x80u) | (w & 0x7Fu)] += 1u;
    }
    auto shan = [](const uint32_t h[256], uint64_t n) noexcept -> double {
        const double inv = 1.0 / static_cast<double>(n);
        double e = 0.0;
        for (int c = 0; c < 256; ++c) {
            if (h[c] == 0u) {
                continue;
            }
            const double p = static_cast<double>(h[c]) * inv;
            e -= p * std::log2(p);
        }
        return std::max(0.0, e);
    };
    const double proj_bpb = 0.5 * (shan(exp_h, probe_elems) + std::min(8.0, shan(sm_h, probe_elems)));
    const double proj_gain = 100.0 * (1.0 - proj_bpb / 8.0);
    return proj_gain >= static_cast<double>(min_gain_pct);
}

bool read_entire_file(
    const std::filesystem::path& path,
    std::vector<uint8_t>& out,
    bool* out_not_found
) noexcept {
    if (out_not_found) {
        *out_not_found = false;
    }
    out.clear();
#if defined(_WIN32)
    HANDLE h = ::CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD gle = ::GetLastError();
        if (out_not_found && (gle == ERROR_FILE_NOT_FOUND || gle == ERROR_PATH_NOT_FOUND)) {
            *out_not_found = true;
        }
        return false;
    }
    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
        ::CloseHandle(h);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(li.QuadPart);
    if (fsz > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        ::CloseHandle(h);
        return false;
    }
    try {
        out.resize(static_cast<size_t>(fsz));
    } catch (...) {
        ::CloseHandle(h);
        return false;
    }
    size_t done = 0u;
    bool ok = true;
    while (done < out.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(out.size() - done, 16u << 20));
        DWORD got = 0u;
        if (!::ReadFile(h, out.data() + done, chunk, &got, nullptr) || got == 0u) {
            ok = false;
            break;
        }
        done += static_cast<size_t>(got);
    }
    ::CloseHandle(h);
    return ok && done == out.size();
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (out_not_found && errno == ENOENT) {
            *out_not_found = true;
        }
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    if (fsz > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        ::close(fd);
        return false;
    }
    try {
        out.resize(static_cast<size_t>(fsz));
    } catch (...) {
        ::close(fd);
        return false;
    }
    size_t done = 0u;
    bool ok = true;
    while (done < out.size()) {
        const ssize_t got = ::read(fd, out.data() + done, out.size() - done);
        if (got < 0) {
            if (errno == EINTR) {
                continue;
            }
            ok = false;
            break;
        }
        if (got == 0) {
            ok = false;
            break;
        }
        done += static_cast<size_t>(got);
    }
    ::close(fd);
    return ok && done == out.size();
#endif
}

bool fsync_file_best_effort(const std::filesystem::path& path) noexcept {
#if defined(_WIN32)
    HANDLE h = ::CreateFileW(
        path.c_str(),
        GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    const BOOL ok = ::FlushFileBuffers(h);
    ::CloseHandle(h);
    return ok != 0;
#else
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        return false;
    }
    const int rc = ::fsync(fd);
    ::close(fd);
    return rc == 0;
#endif
}

void fsync_dir_best_effort(const std::filesystem::path& dir) noexcept {
#if defined(_WIN32)
    (void)dir;
#else
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (fd >= 0) {
        (void)::fsync(fd);
        ::close(fd);
    }
#endif
}

struct PooledBuffer {
    std::unique_ptr<uint8_t[]> buf;
    size_t cap = 0u;
};

struct BlobPool {
    static constexpr size_t kMaxBlobs = 8u;
    static constexpr size_t kMaxTotalBytes = 256ull * 1024ull * 1024ull;

    std::mutex mtx;
    std::vector<PooledBuffer> free_list;
    size_t free_bytes = 0u;
    std::atomic<bool> closed{false};

    PooledBuffer acquire(size_t needed) {
        if (needed == 0u) {
            return PooledBuffer{};
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            size_t best_idx = free_list.size();
            size_t best_cap = (std::numeric_limits<size_t>::max)();
            for (size_t i = 0u; i < free_list.size(); ++i) {
                const size_t c = free_list[i].cap;
                if (c >= needed && c < best_cap &&
                    (c <= needed + (needed >> 1) + 4096u || c <= 65536u)) {
                    best_cap = c;
                    best_idx = i;
                }
            }
            if (best_idx < free_list.size()) {
                PooledBuffer out = std::move(free_list[best_idx]);
                if (best_idx + 1u < free_list.size()) {
                    free_list[best_idx] = std::move(free_list.back());
                }
                free_list.pop_back();
                free_bytes -= out.cap;
                return out;
            }
        }
        return PooledBuffer{std::unique_ptr<uint8_t[]>(new uint8_t[needed]), needed};
    }

    void recycle(std::unique_ptr<uint8_t[]> buf, size_t cap) noexcept {
        if (!buf || cap == 0u || cap > kMaxTotalBytes || closed.load(std::memory_order_relaxed)) {
            return;
        }
        try {
            std::lock_guard<std::mutex> lk(mtx);
            if (closed.load(std::memory_order_relaxed) ||
                free_list.size() >= kMaxBlobs ||
                free_bytes + cap > kMaxTotalBytes) {
                return;
            }
            free_bytes += cap;
            free_list.push_back(PooledBuffer{std::move(buf), cap});
        } catch (...) {
            // Drop cleanly on OOM inside shared_ptr deleter
        }
    }

    void shutdown() noexcept {
        closed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(mtx);
        free_list.clear();
        free_bytes = 0u;
    }
};

struct RawBlob {
    std::unique_ptr<uint8_t[]> buf;
    size_t len = 0u;
    size_t cap = 0u;

    RawBlob() = default;
    RawBlob(std::unique_ptr<uint8_t[]> b, size_t n, size_t c) noexcept
        : buf(std::move(b)), len(n), cap(c) {}
    explicit RawBlob(size_t n) : buf(n > 0u ? new uint8_t[n] : nullptr), len(n), cap(n) {}

    const uint8_t* data() const noexcept { return buf.get(); }
    uint8_t* data() noexcept { return buf.get(); }
    size_t size() const noexcept { return len; }
    bool empty() const noexcept { return len == 0u; }
};

using BlobPtr = std::shared_ptr<const RawBlob>;

inline std::shared_ptr<RawBlob> make_pooled_blob(const std::shared_ptr<BlobPool>& pool, size_t len) {
    if (len == 0u || !pool) {
        return std::make_shared<RawBlob>(len);
    }
    PooledBuffer pb = pool->acquire(len);
    RawBlob* raw = new RawBlob(std::move(pb.buf), len, pb.cap);
    return std::shared_ptr<RawBlob>(raw, [pool](RawBlob* p) noexcept {
        if (p) {
            if (p->buf && p->cap > 0u) {
                pool->recycle(std::move(p->buf), p->cap);
            }
            delete p;
        }
    });
}

struct LruEntry {
    uint64_t key_id = 0ull;
    BlobPtr  data;
};

struct WriteJob {
    uint64_t key_id = 0ull;
    BlobPtr  data;
};

} // namespace

struct NexusAsyncVaultHandle {
    std::filesystem::path dir;
    uint64_t l1_budget_bytes = 0ull;
    uint32_t min_compress_gain_pct = 0u;
    std::shared_ptr<BlobPool> blob_pool = std::make_shared<BlobPool>();

    mutable std::mutex mtx;
    std::condition_variable work_cv;
    std::condition_variable flush_cv;

    // L1 Hot-RAM LRU (front = most recently used, back = least recently used)
    std::list<LruEntry> lru_list;
    std::unordered_map<uint64_t, std::list<LruEntry>::iterator> lru_map;
    uint64_t l1_bytes_used = 0ull;

    // FIFO background write queue + in-flight slot for strong read-after-write consistency
    std::deque<WriteJob> write_queue;
    bool has_inflight = false;
    uint64_t inflight_key = 0ull;
    BlobPtr inflight_data;

    // Monotonic write counter used to avoid inserting stale disk reads into L1
    uint64_t put_epoch = 0ull;
    std::unordered_set<uint64_t> unfsynced_keys;

    // Counters
    uint64_t l1_hits = 0ull;
    uint64_t disk_hits = 0ull;
    uint64_t misses = 0ull;
    uint64_t async_writes_queued = 0ull;
    uint64_t async_writes_completed = 0ull;
    uint64_t raw_bypass_count = 0ull;
    uint64_t compressed_count = 0ull;
    bool write_error_seen = false;

    bool stop = false;
    std::thread writer;

    void lru_erase_locked(std::unordered_map<uint64_t, std::list<LruEntry>::iterator>::iterator it) noexcept {
        const uint64_t sz = it->second->data ? static_cast<uint64_t>(it->second->data->size()) : 0ull;
        if (l1_bytes_used >= sz) {
            l1_bytes_used -= sz;
        } else {
            l1_bytes_used = 0ull;
        }
        lru_list.erase(it->second);
        lru_map.erase(it);
    }

    void lru_put_locked(uint64_t key_id, const BlobPtr& blob) {
        if (!blob) {
            return;
        }
        const uint64_t len = static_cast<uint64_t>(blob->size());
        auto existing = lru_map.find(key_id);
        if (existing != lru_map.end()) {
            lru_erase_locked(existing);
        }
        if (l1_budget_bytes == 0ull || len > l1_budget_bytes) {
            return;
        }
        while (!lru_list.empty() && (l1_bytes_used + len > l1_budget_bytes)) {
            const uint64_t old_key = lru_list.back().key_id;
            auto old_it = lru_map.find(old_key);
            if (old_it != lru_map.end()) {
                lru_erase_locked(old_it);
            } else {
                lru_list.pop_back();
            }
        }
        lru_list.push_front(LruEntry{key_id, blob});
        lru_map[key_id] = lru_list.begin();
        l1_bytes_used += len;
    }

    bool is_pending_locked(uint64_t key_id) const noexcept {
        if (has_inflight && inflight_key == key_id) {
            return true;
        }
        for (const auto& j : write_queue) {
            if (j.key_id == key_id) {
                return true;
            }
        }
        return false;
    }

    BlobPtr find_pending_locked(uint64_t key_id) const noexcept {
        for (auto it = write_queue.rbegin(); it != write_queue.rend(); ++it) {
            if (it->key_id == key_id) {
                return it->data;
            }
        }
        if (has_inflight && inflight_key == key_id) {
            return inflight_data;
        }
        return {};
    }

    void writer_loop() {
        std::vector<uint8_t> comp_buf;

        while (true) {
            WriteJob job;
            {
                std::unique_lock<std::mutex> lk(mtx);
                work_cv.wait(lk, [&]() { return stop || !write_queue.empty(); });
                if (stop && write_queue.empty()) {
                    return;
                }
                job = std::move(write_queue.front());
                write_queue.pop_front();
                has_inflight = true;
                inflight_key = job.key_id;
                inflight_data = job.data;
            }

            const std::filesystem::path dst_path = make_key_path(dir, job.key_id);
            const std::filesystem::path tmp_path = make_tmp_path(dir, job.key_id);
            const uint8_t* src_ptr = (job.data && !job.data->empty()) ? job.data->data() : nullptr;
            const uint64_t src_len = job.data ? static_cast<uint64_t>(job.data->size()) : 0ull;

            bool encoded_as_nxst = false;
            bool used_compressed = false;
            bool have_precomp_crc = false;
            uint32_t precomp_crc = 0u;
            const uint8_t* out_ptr = nullptr;
            size_t out_len = 0u;

            if (should_probe_compress_bf16(src_ptr, src_len, min_compress_gain_pct) &&
                src_len <= (std::numeric_limits<uint64_t>::max)() - 4096ull) {
                const uint64_t cap = src_len + 4096ull;
                if (cap <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                    try {
                        if (comp_buf.size() < static_cast<size_t>(cap)) {
                            comp_buf.resize(static_cast<size_t>(cap));
                        }
                        uint64_t comp_bytes = 0ull;
                        const int64_t rc = nexus_state_compress_fast(
                            src_ptr, src_len, comp_buf.data(), cap, min_compress_gain_pct, &comp_bytes);
                        if (rc > 0 && comp_bytes >= kHeaderBytes && comp_bytes <= cap) {
                            if (comp_buf[8] == 0u) {
                                // ROI-bypass (flags == 0): reuse CRC32 & write 24B NXVR3301 + blob->data() directly
                                precomp_crc = read_u32_le(comp_buf.data() + 20u);
                                have_precomp_crc = true;
                                encoded_as_nxst = false;
                            } else {
                                encoded_as_nxst = true;
                                used_compressed = (comp_bytes < src_len + kHeaderBytes);
                                out_ptr = comp_buf.data();
                                out_len = static_cast<size_t>(comp_bytes);
                            }
                        }
                    } catch (...) {
                        encoded_as_nxst = false;
                    }
                }
            }

            bool write_ok = false;
            if (encoded_as_nxst) {
                write_ok = write_file_atomic(dst_path, tmp_path, out_ptr, out_len);
            } else if (src_len <= (std::numeric_limits<uint64_t>::max)() - kHeaderBytes &&
                       (src_len + kHeaderBytes) <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                // Zero-copy ROI-bypass: two sequential writes (24B NXVR3301 header + blob->data())
                uint8_t hdr[kHeaderBytes];
                std::memcpy(hdr, kVaultRawMagic, 8u);
                write_u64_le(hdr + 8u, src_len);
                const uint32_t crc = have_precomp_crc
                    ? precomp_crc
                    : ((src_len > 0u && src_ptr != nullptr)
                        ? nexus_crc32_ieee_update_fast(0u, src_ptr, static_cast<size_t>(src_len))
                        : 0u);
                write_u32_le(hdr + 16u, crc);
                write_u32_le(hdr + 20u, 0u);
                write_ok = write_file_atomic_2vec(
                    dst_path, tmp_path, hdr, kHeaderBytes, src_ptr, static_cast<size_t>(src_len));
                used_compressed = false;
            }

            {
                std::lock_guard<std::mutex> lk(mtx);
                if (write_ok) {
                    if (used_compressed) {
                        ++compressed_count;
                    } else {
                        ++raw_bypass_count;
                    }
                    unfsynced_keys.insert(job.key_id);
                } else {
                    write_error_seen = true;
                }
                has_inflight = false;
                inflight_key = 0ull;
                inflight_data.reset();
                ++async_writes_completed;
                if (write_queue.empty()) {
                    flush_cv.notify_all();
                }
            }
        }
    }
};

/* ============================================================================
 * C-ABI: llama.cpp / ggml Compute Bridge
 * ============================================================================ */

extern "C" {

NEXUS_API int32_t nexus_ggml_supports_type(int32_t ggml_w_type) {
    switch (ggml_w_type) {
        case NEXUS_GGML_TYPE_F32:
        case NEXUS_GGML_TYPE_Q4_0:
        case NEXUS_GGML_TYPE_Q8_0:
        case NEXUS_GGML_TYPE_Q4_K:
        case NEXUS_GGML_TYPE_IQ4_XS:
        case NEXUS_GGML_TYPE_BF16:
        case NEXUS_GGML_TYPE_Q4_0_4X4:
            return 1;
        default:
            return 0;
    }
}

NEXUS_API int32_t nexus_ggml_try_mul_mat_f32(
    int32_t ggml_w_type,
    const void* w_data,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t M,
    float* y_f32
) {
    if (!nexus_ggml_supports_type(ggml_w_type)) {
        return 0;
    }
    if (!w_data || !x_f32 || !y_f32 || N == 0u || K == 0u || M == 0u) {
        return -1;
    }

    int32_t rc = -1;
    switch (ggml_w_type) {
        case NEXUS_GGML_TYPE_F32:
            rc = nexus_gemm_f32(
                static_cast<const float*>(w_data), N, K, x_f32, M, y_f32);
            break;
        case NEXUS_GGML_TYPE_BF16:
            rc = nexus_gemm_raw_bf16_f32(
                static_cast<const uint16_t*>(w_data), N, K, x_f32, y_f32, M);
            break;
        case NEXUS_GGML_TYPE_Q4_0:
        case NEXUS_GGML_TYPE_Q4_0_4X4:
        case NEXUS_GGML_TYPE_Q8_0:
            if ((K % 32u) != 0u) {
                return 0;
            }
            rc = nexus_quant_gemm_f32(
                ggml_w_type, static_cast<const uint8_t*>(w_data), N, K, x_f32, y_f32, M);
            break;
        case NEXUS_GGML_TYPE_Q4_K:
        case NEXUS_GGML_TYPE_IQ4_XS:
            if ((K % 256u) != 0u) {
                return 0;
            }
            rc = nexus_quant_gemm_f32(
                ggml_w_type, static_cast<const uint8_t*>(w_data), N, K, x_f32, y_f32, M);
            break;
        default:
            return 0;
    }
    return (rc < 0) ? rc : 1;
}

NEXUS_API int32_t nexus_ggml_try_rms_norm_f32(
    const float* x_f32,
    const float* weight_or_null,
    uint32_t M,
    uint32_t dim,
    float eps,
    float* out_f32
) {
    if (!x_f32 || !out_f32 || M == 0u || dim == 0u) {
        return -1;
    }
    const int32_t rc = nexus_rmsnorm_f32(x_f32, weight_or_null, M, dim, eps, out_f32);
    return (rc < 0) ? rc : 1;
}

NEXUS_API int32_t nexus_ggml_try_head_topk_bf16x(
    const NexusMatrixHandle* lm_head,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
) {
    if (!lm_head || !x_f32 || !out_ids || !out_scores || M == 0u || topk == 0u) {
        return -1;
    }
    const int32_t rc = nexus_head_certified_topk(
        lm_head, x_f32, M, topk, out_ids, out_scores, out_stats_or_null);
    if (rc == -2) {
        return 0; // Encoded without 8-group Cauchy-Schwarz norms -> clean fallback.
    }
    return (rc < 0) ? rc : 1;
}

NEXUS_API int32_t nexus_ggml_try_head_topk_q4_0(
    const void* w_q4_0,
    uint32_t vocab_size,
    uint32_t cols,
    const NexusQ4HeadIndex* idx_or_null,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
) {
    if (!w_q4_0 || !x_f32 || !out_ids || !out_scores ||
        vocab_size == 0u || cols == 0u || (cols % 32u) != 0u ||
        M == 0u || topk == 0u) {
        return 0;
    }
    const int32_t rc = nexus_head_q4_0_certified_topk(
        w_q4_0, vocab_size, cols, idx_or_null, x_f32, M, topk,
        out_ids, out_scores, out_stats_or_null);
    if (rc == -2) {
        return 0;
    }
    return (rc < 0) ? rc : 1;
}

NEXUS_API int32_t nexus_ggml_try_head_topk_q4_0_4x4(
    const void* w_q4_0_4x4,
    uint32_t vocab_size,
    uint32_t cols,
    const float* x_f32,
    uint32_t M,
    uint32_t topk,
    int32_t* out_ids,
    float* out_scores,
    NexusHeadStats* out_stats_or_null
) {
    if (!w_q4_0_4x4 || !x_f32 || !out_ids || !out_scores ||
        vocab_size == 0u || cols == 0u || (cols % 32u) != 0u ||
        M == 0u || topk == 0u) {
        return 0;
    }
    const int32_t rc = nexus_head_q4_0_4x4_certified_topk(
        w_q4_0_4x4, vocab_size, cols, x_f32, M, topk,
        out_ids, out_scores, out_stats_or_null);
    if (rc == -2) {
        return 0;
    }
    return (rc < 0) ? rc : 1;
}

NEXUS_API int32_t nexus_ggml_try_swiglu_f32(
    const float* gate_f32,
    const float* up_f32,
    size_t n,
    float* out_f32
) {
    if (!gate_f32 || !up_f32 || !out_f32) {
        return -1;
    }
    if (n == 0u) {
        return 1;
    }
    const int32_t rc = nexus_swiglu_act_f32(gate_f32, up_f32, n, out_f32);
    return (rc < 0) ? rc : 1;
}

NEXUS_API int32_t nexus_ggml_try_sparse_ffn_q4_0_f32(
    const void* w_gate_q4,
    const void* w_up_q4,
    const void* w_down_cols_q4,
    const float* up_row_norms_or_null,
    uint32_t hidden,
    uint32_t inter,
    const float* x_f32,
    uint32_t M,
    float tau_gate,
    float tau_out,
    float* y_f32,
    uint64_t* out_active_neurons_or_null
) {
    if (hidden == 0u || (hidden % 32u) != 0u) {
        return 0;
    }
    if (!w_gate_q4 || !w_up_q4 || !w_down_cols_q4 || !x_f32 || !y_f32 || inter == 0u || M == 0u) {
        return -1;
    }
    const int32_t rc = nexus_sparse_ffn_q4_0_v2(
        static_cast<const uint8_t*>(w_gate_q4),
        static_cast<const uint8_t*>(w_up_q4),
        static_cast<const uint8_t*>(w_down_cols_q4),
        up_row_norms_or_null,
        hidden,
        inter,
        x_f32,
        y_f32,
        M,
        tau_gate,
        tau_out,
        nullptr,
        out_active_neurons_or_null);
    return (rc < 0) ? rc : 1;
}

/* ============================================================================
 * C-ABI: Async L1-RAM + Background State Vault
 * ============================================================================ */

NEXUS_API NexusAsyncVaultHandle* nexus_async_vault_open(
    const char* dir_utf8,
    uint64_t l1_budget_bytes,
    uint32_t min_compress_gain_pct
) {
    if (!dir_utf8 || dir_utf8[0] == '\0') {
        return nullptr;
    }
    try {
        std::filesystem::path dir_path = path_from_utf8(std::string(dir_utf8));
        std::error_code ec;
        std::filesystem::create_directories(dir_path, ec);
        if (ec) {
            return nullptr;
        }
        auto h = std::make_unique<NexusAsyncVaultHandle>();
        h->dir = std::move(dir_path);
        h->l1_budget_bytes = l1_budget_bytes;
        h->min_compress_gain_pct = min_compress_gain_pct;
        h->writer = std::thread([ptr = h.get()]() { ptr->writer_loop(); });
        return h.release();
    } catch (...) {
        return nullptr;
    }
}

NEXUS_API void nexus_async_vault_close(NexusAsyncVaultHandle* h) {
    if (!h) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(h->mtx);
        h->stop = true;
    }
    h->work_cv.notify_all();
    if (h->writer.joinable()) {
        h->writer.join();
    }
    if (h->blob_pool) {
        h->blob_pool->shutdown();
    }
    delete h;
}

NEXUS_API int32_t nexus_async_vault_put_async(
    NexusAsyncVaultHandle* h,
    uint64_t key_id,
    const uint8_t* data,
    uint64_t len
) {
    if (!h || (len > 0ull && !data)) {
        return -1;
    }
    if (len > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return -1;
    }

    BlobPtr blob;
    try {
        auto raw = make_pooled_blob(h->blob_pool, static_cast<size_t>(len));
        if (len > 0ull) {
            parallel_memcpy_fast(raw->data(), data, static_cast<size_t>(len));
        }
        blob = std::move(raw);
    } catch (...) {
        return -1;
    }

    {
        std::lock_guard<std::mutex> lk(h->mtx);
        if (h->stop) {
            return -1;
        }
        ++h->put_epoch;
        h->lru_put_locked(key_id, blob);
        h->write_queue.push_back(WriteJob{key_id, std::move(blob)});
        ++h->async_writes_queued;
    }
    h->work_cv.notify_one();
    return 0;
}

NEXUS_API int64_t nexus_async_vault_get(
    NexusAsyncVaultHandle* h,
    uint64_t key_id,
    uint8_t* dst,
    uint64_t dst_cap,
    int32_t* out_from_l1_or_null
) {
    if (!h) {
        return -1;
    }

    BlobPtr ram_blob;
    uint64_t epoch_snapshot = 0ull;
    {
        std::lock_guard<std::mutex> lk(h->mtx);
        epoch_snapshot = h->put_epoch;
        auto it = h->lru_map.find(key_id);
        if (it != h->lru_map.end()) {
            h->lru_list.splice(h->lru_list.begin(), h->lru_list, it->second);
            ram_blob = it->second->data;
            ++h->l1_hits;
        } else {
            ram_blob = h->find_pending_locked(key_id);
            if (ram_blob) {
                ++h->l1_hits;
            }
        }
    }

    if (ram_blob) {
        const uint64_t len = static_cast<uint64_t>(ram_blob->size());
        if (out_from_l1_or_null) {
            *out_from_l1_or_null = 1;
        }
        if (!dst) {
            return (dst_cap == 0ull) ? static_cast<int64_t>(len) : -1;
        }
        if (dst_cap < len) {
            return -2;
        }
        if (len > 0ull) {
            parallel_memcpy_fast(dst, ram_blob->data(), static_cast<size_t>(len));
        }
        return static_cast<int64_t>(len);
    }

    // Slow path: read from disk outside lock
    const std::filesystem::path p = make_key_path(h->dir, key_id);
    std::vector<uint8_t> file_buf;
    bool not_found = false;
    if (!read_entire_file(p, file_buf, &not_found)) {
        if (not_found) {
            std::lock_guard<std::mutex> lk(h->mtx);
            ++h->misses;
        }
        return -1;
    }

    uint64_t decoded_len = 0ull;
    if (file_buf.size() >= 8u && std::memcmp(file_buf.data(), kStateCodecMagic, 8u) == 0) {
        if (!dst) {
            return -1;
        }
        const int32_t rc = nexus_state_decompress_fast(
            file_buf.data(),
            static_cast<uint64_t>(file_buf.size()),
            dst,
            dst_cap,
            &decoded_len,
            1);
        if (rc != 0) {
            return (rc < 0) ? static_cast<int64_t>(rc) : -3;
        }
        if (decoded_len > dst_cap) {
            return -2;
        }
    } else if (file_buf.size() >= kHeaderBytes && std::memcmp(file_buf.data(), kVaultRawMagic, 8u) == 0) {
        const uint64_t raw_len = read_u64_le(file_buf.data() + 8u);
        const uint32_t expected_crc = read_u32_le(file_buf.data() + 16u);
        if (raw_len > static_cast<uint64_t>(file_buf.size() - kHeaderBytes) ||
            (kHeaderBytes + raw_len) != static_cast<uint64_t>(file_buf.size())) {
            return -3;
        }
        if (!dst) {
            return (dst_cap == 0ull) ? static_cast<int64_t>(raw_len) : -1;
        }
        if (dst_cap < raw_len) {
            return -2;
        }
        const uint8_t* payload = file_buf.data() + kHeaderBytes;
        const uint32_t actual_crc = (raw_len > 0ull)
            ? nexus_crc32_ieee_update_fast(0u, payload, static_cast<size_t>(raw_len))
            : 0u;
        if (actual_crc != expected_crc) {
            return -3;
        }
        if (raw_len > 0ull) {
            parallel_memcpy_fast(dst, payload, static_cast<size_t>(raw_len));
        }
        decoded_len = raw_len;
    } else {
        // Unframed raw fallback
        const uint64_t raw_len = static_cast<uint64_t>(file_buf.size());
        if (!dst) {
            return (dst_cap == 0ull) ? static_cast<int64_t>(raw_len) : -1;
        }
        if (dst_cap < raw_len) {
            return -2;
        }
        if (raw_len > 0ull) {
            parallel_memcpy_fast(dst, file_buf.data(), static_cast<size_t>(raw_len));
        }
        decoded_len = raw_len;
    }

    if (out_from_l1_or_null) {
        *out_from_l1_or_null = 0;
    }

    BlobPtr promote;
    if (h->l1_budget_bytes > 0ull && decoded_len <= h->l1_budget_bytes) {
        try {
            auto raw = make_pooled_blob(h->blob_pool, static_cast<size_t>(decoded_len));
            if (decoded_len > 0ull) {
                parallel_memcpy_fast(raw->data(), dst, static_cast<size_t>(decoded_len));
            }
            promote = std::move(raw);
        } catch (...) {
            promote.reset();
        }
    }

    {
        std::lock_guard<std::mutex> lk(h->mtx);
        ++h->disk_hits;
        if (promote && h->put_epoch == epoch_snapshot &&
            h->lru_map.find(key_id) == h->lru_map.end() &&
            !h->is_pending_locked(key_id)) {
            h->lru_put_locked(key_id, promote);
        }
    }

    return static_cast<int64_t>(decoded_len);
}

NEXUS_API int32_t nexus_async_vault_flush(NexusAsyncVaultHandle* h, int32_t do_fsync) {
    if (!h) {
        return -1;
    }

    std::unordered_set<uint64_t> to_sync;
    bool had_err = false;
    {
        std::unique_lock<std::mutex> lk(h->mtx);
        h->flush_cv.wait(lk, [&]() { return h->write_queue.empty() && !h->has_inflight; });
        had_err = h->write_error_seen;
        h->write_error_seen = false;
        if (do_fsync != 0) {
            to_sync.swap(h->unfsynced_keys);
        }
    }

    if (do_fsync != 0) {
        for (uint64_t key_id : to_sync) {
            (void)fsync_file_best_effort(make_key_path(h->dir, key_id));
        }
        fsync_dir_best_effort(h->dir);
    }

    return had_err ? -1 : 0;
}

NEXUS_API void nexus_async_vault_stats(const NexusAsyncVaultHandle* h, NexusAsyncVaultStats* out) {
    if (!out) {
        return;
    }
    std::memset(out, 0, sizeof(*out));
    if (!h) {
        return;
    }
    std::lock_guard<std::mutex> lk(h->mtx);
    out->l1_hits = h->l1_hits;
    out->disk_hits = h->disk_hits;
    out->misses = h->misses;
    out->async_writes_queued = h->async_writes_queued;
    out->async_writes_completed = h->async_writes_completed;
    out->l1_bytes_used = h->l1_bytes_used;
    out->l1_budget_bytes = h->l1_budget_bytes;
    out->raw_bypass_count = h->raw_bypass_count;
    out->compressed_count = h->compressed_count;
}

/* ============================================================================
 * C-ABI: Hardware & Architecture-Aware Speculative Auto-Gate
 * ============================================================================ */

NEXUS_API int32_t nexus_spec_recommend_draft_len(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens
) {
    if (!cfg || cfg->max_draft_len == 0u ||
        cfg->has_recurrent_state != 0u ||
        cfg->ssm_state_bytes > kSsmMaxStateBytes) {
        return 0;
    }
    const float min_sp = (cfg->min_net_speedup > 0.5f) ? cfg->min_net_speedup : 1.04f;
    if (ema_m1_ms > 0.0f && ema_verify_ms > 0.0f && ema_emitted_tokens > 0.0f &&
        std::isfinite(ema_m1_ms) && std::isfinite(ema_verify_ms) && std::isfinite(ema_emitted_tokens)) {
        if ((ema_verify_ms / ema_emitted_tokens) > (ema_m1_ms * min_sp)) {
            return 0;
        }
    }
    return static_cast<int32_t>(std::min<uint32_t>(cfg->max_draft_len, kMaxDraftLenCap));
}

/* ============================================================================
 * NEXUS v41.0 TITAN: ggml Bridge Extensions & 3-Regime Spec Guard
 * ============================================================================ */

NEXUS_API int32_t nexus_spec_recommend_regime_v2(
    const NexusSpecGateConfig* cfg,
    float ema_m1_ms,
    float ema_verify_ms,
    float ema_emitted_tokens,
    int32_t is_ssm_rollback_capable
) {
    if (!cfg || cfg->max_draft_len == 0u) {
        return NEXUS_SPEC_REGIME_BYPASS;
    }
    const bool has_rec = (cfg->has_recurrent_state != 0u || cfg->ssm_state_bytes > kSsmMaxStateBytes);
    if (has_rec && is_ssm_rollback_capable == 0) {
        return NEXUS_SPEC_REGIME_BYPASS;
    }
    const float min_sp = (cfg->min_net_speedup > 0.5f) ? cfg->min_net_speedup : 1.04f;
    if (ema_m1_ms > 0.0f && ema_verify_ms > 0.0f && ema_emitted_tokens > 0.0f &&
        std::isfinite(ema_m1_ms) && std::isfinite(ema_verify_ms) && std::isfinite(ema_emitted_tokens)) {
        if ((ema_verify_ms / ema_emitted_tokens) > (ema_m1_ms * min_sp)) {
            return NEXUS_SPEC_REGIME_BYPASS;
        }
    }
    if (has_rec && is_ssm_rollback_capable != 0) {
        return NEXUS_SPEC_REGIME_LINEAR_ONLY;
    }
    return (cfg->max_draft_len >= 2u) ? NEXUS_SPEC_REGIME_FULL_TREE : NEXUS_SPEC_REGIME_LINEAR_ONLY;
}

NEXUS_API int32_t nexus_ggml_try_q4_0_4x4_ffn_full_f32(
    const void* w_gate_4x4,
    const void* w_up_4x4,
    const void* w_down_4x4,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    uint32_t M,
    uint32_t act_flags,
    float* out_y_f32
) {
    if (hidden == 0u || inter == 0u || (hidden % 32u) != 0u || (inter % 32u) != 0u) {
        return 0;
    }
    if (!w_gate_4x4 || !w_up_4x4 || !w_down_4x4 || !x_f32 || !out_y_f32 || M == 0u) {
        return -1;
    }
    const int32_t rc = nexus_q4_0_4x4_ffn_full_f32(
        w_gate_4x4, w_up_4x4, w_down_4x4, inter, hidden, x_f32, M, act_flags, out_y_f32);
    return (rc < 0) ? rc : 1;
}

NEXUS_API int32_t nexus_ggml_try_moe_grouped_f32(
    int32_t ggml_w_type,
    const void* w_gate_3d,
    uint64_t gate_expert_stride_bytes,
    const void* w_up_3d,
    uint64_t up_expert_stride_bytes,
    const void* w_down_3d,
    uint64_t down_expert_stride_bytes,
    uint32_t num_experts,
    uint32_t inter,
    uint32_t hidden,
    const float* x_f32,
    const int32_t* expert_ids,
    const float* expert_weights,
    uint32_t M,
    uint32_t top_k,
    uint32_t flags,
    float* out_y_f32,
    NexusMoeGemmStats* out_stats_or_null
) {
    if (ggml_w_type != NEXUS_GGML_TYPE_Q4_0 &&
        ggml_w_type != NEXUS_GGML_TYPE_Q8_0 &&
        ggml_w_type != NEXUS_GGML_TYPE_Q4_K &&
        ggml_w_type != NEXUS_GGML_TYPE_IQ4_XS &&
        ggml_w_type != NEXUS_GGML_TYPE_Q4_0_4X4) {
        return 0;
    }
    const uint32_t align_k = (ggml_w_type == NEXUS_GGML_TYPE_Q4_K || ggml_w_type == NEXUS_GGML_TYPE_IQ4_XS) ? 256u : 32u;
    if (hidden == 0u || inter == 0u || (hidden % align_k) != 0u || (inter % align_k) != 0u) {
        return 0;
    }
    if (!w_gate_3d || !w_up_3d || !w_down_3d || !x_f32 || !expert_ids || !expert_weights || !out_y_f32 ||
        num_experts == 0u || M == 0u || top_k == 0u ||
        gate_expert_stride_bytes == 0ull || up_expert_stride_bytes == 0ull || down_expert_stride_bytes == 0ull) {
        return -1;
    }
    std::vector<const void*> g_ptrs(num_experts), u_ptrs(num_experts), d_ptrs(num_experts);
    const auto* gb = static_cast<const uint8_t*>(w_gate_3d);
    const auto* ub = static_cast<const uint8_t*>(w_up_3d);
    const auto* db = static_cast<const uint8_t*>(w_down_3d);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        g_ptrs[e] = gb + static_cast<uint64_t>(e) * gate_expert_stride_bytes;
        u_ptrs[e] = ub + static_cast<uint64_t>(e) * up_expert_stride_bytes;
        d_ptrs[e] = db + static_cast<uint64_t>(e) * down_expert_stride_bytes;
    }
    const int32_t rc = (ggml_w_type == NEXUS_GGML_TYPE_Q4_0_4X4)
        ? nexus_moe_grouped_gemm_q4_0_4x4_f32(
            g_ptrs.data(), u_ptrs.data(), d_ptrs.data(), num_experts, inter, hidden,
            x_f32, expert_ids, expert_weights, M, top_k, flags, out_y_f32, out_stats_or_null)
        : nexus_moe_grouped_gemm_quant_f32(
            ggml_w_type, g_ptrs.data(), u_ptrs.data(), d_ptrs.data(), num_experts, inter, hidden,
            x_f32, expert_ids, expert_weights, M, top_k, flags, out_y_f32, out_stats_or_null);
    return (rc < 0) ? rc : 1;
}

NEXUS_API int32_t nexus_ggml_try_mla_absorbed_attn_f32(
    int32_t kv_dtype,
    const float* q_nope_f32,
    const float* q_pe_f32_or_null,
    const void* c_kv,
    const void* k_pe_or_null,
    uint32_t num_heads,
    uint32_t M,
    uint32_t seq_len,
    uint32_t d_c,
    uint32_t d_rope,
    float scale,
    int32_t mask_mode,
    const int64_t* q_positions_or_null,
    uint32_t tree_prefix_len,
    const uint64_t* tree_anc_masks_or_null,
    float* out_lat_f32
) {
    if (kv_dtype != NEXUS_KV_F32 && kv_dtype != NEXUS_KV_BF16) {
        return 0;
    }
    if (!q_nope_f32 || !c_kv || !out_lat_f32 || num_heads == 0u || M == 0u || d_c == 0u) {
        return -1;
    }
    const int32_t rc = (kv_dtype == NEXUS_KV_BF16)
        ? nexus_mla_absorbed_attn_bf16_f32(
            q_nope_f32, q_pe_f32_or_null,
            static_cast<const uint16_t*>(c_kv), static_cast<const uint16_t*>(k_pe_or_null),
            num_heads, M, seq_len, d_c, d_rope, scale, mask_mode,
            q_positions_or_null, tree_prefix_len, tree_anc_masks_or_null, out_lat_f32)
        : nexus_mla_absorbed_attn_f32(
            q_nope_f32, q_pe_f32_or_null,
            static_cast<const float*>(c_kv), static_cast<const float*>(k_pe_or_null),
            num_heads, M, seq_len, d_c, d_rope, scale, mask_mode,
            q_positions_or_null, tree_prefix_len, tree_anc_masks_or_null, out_lat_f32);
    return (rc < 0) ? rc : 1;
}

} // extern "C"
