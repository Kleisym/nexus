/*
 * NEXUS v43.0 SUPERNOVA — Native AsyncLayerStreamer & NXLS4300 Slab Container
 *
 * Portable C++20 implementation (Windows x64, Linux/macOS, Android ARM64 API 26+):
 *   - Binary slab container "NXLS4300" (64B header + 64B-aligned payloads + 64B index)
 *   - Reuses real repo IEEE CRC32 (nexus_crc32_ieee_update_fast) and lossless
 *     NXAR v9 BF16 codec (nexus_rans_lohi_encode_bf16_ex / decode_bf16_ex, 0 bit flips)
 *   - Double-buffered 2-slot streaming ring + single reusable compressed read scratch
 *     (omitted when all records are RAW) + optional pinned_hint-priority LRU hot cache
 *   - Strict zero-OOM RAM ceiling: ram_bytes_peak <= max_ram_bytes at all times
 *   - Background I/O + decode worker std::thread (positional ReadFile OVERLAPPED on Win32,
 *     positional pread loop on POSIX/Linux/macOS/Android; zero io_uring / preadv2 / glibc-only)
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
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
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

#ifndef NEXUS_LAYER_STREAMER_ABI_DEFINED
#define NEXUS_LAYER_STREAMER_ABI_DEFINED

#define NEXUS_LAYER_SLAB_MAGIC       "NXLS4300"
#define NEXUS_LAYER_SLAB_VERSION     1u
#define NEXUS_LAYER_SLAB_ALIGN       64u

#define NEXUS_LAYER_CODEC_RAW        0u
#define NEXUS_LAYER_CODEC_NXAR_V9    1u

#define NEXUS_LAYER_DTYPE_FP32       0u
#define NEXUS_LAYER_DTYPE_BF16       1u
#define NEXUS_LAYER_DTYPE_BF16_X12   2u
#define NEXUS_LAYER_DTYPE_Q4_0       3u
#define NEXUS_LAYER_DTYPE_Q4_0_4X4   4u
#define NEXUS_LAYER_DTYPE_Q8_0       5u
#define NEXUS_LAYER_DTYPE_Q6_K       6u
#define NEXUS_LAYER_DTYPE_IQ3_S      7u
#define NEXUS_LAYER_DTYPE_IQ2_XXS    8u
#define NEXUS_LAYER_DTYPE_IQ2_XS     9u
#define NEXUS_LAYER_DTYPE_IQ1_S      10u
#define NEXUS_LAYER_DTYPE_RAW_BYTES  11u

#define NEXUS_LAYER_REC_FLAG_PINNED_HINT  (1u << 0)
#define NEXUS_LAYER_REC_FLAG_RAW_FALLBACK (1u << 1)

#define NEXUS_LAYER_OK               0
#define NEXUS_LAYER_ERR_INVALID_ARG  (-1)
#define NEXUS_LAYER_ERR_IO           (-2)
#define NEXUS_LAYER_ERR_NOT_FOUND    (-3)
#define NEXUS_LAYER_ERR_OOM_BUDGET   (-4)
#define NEXUS_LAYER_ERR_CRC          (-5)
#define NEXUS_LAYER_ERR_CODEC        (-6)

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NexusLayerRecordDesc {
    uint64_t record_id;
    uint32_t codec;
    uint32_t dtype_tag;
    uint32_t rows;
    uint32_t cols;
    uint64_t file_offset;
    uint64_t disk_bytes;
    uint64_t raw_bytes;
    uint32_t crc32;
    uint32_t flags;
    uint64_t reserved;
} NexusLayerRecordDesc;

typedef struct NexusLayerStreamerStats {
    uint64_t ram_bytes_current;
    uint64_t ram_bytes_peak;
    uint64_t ram_budget_bytes;
    uint64_t slab_disk_bytes;
    uint64_t slab_raw_bytes;
    uint64_t num_records;
    uint64_t disk_bytes_read;
    uint64_t raw_bytes_served;
    uint64_t prefetch_submitted;
    uint64_t prefetch_hits;
    uint64_t hot_hits;
    uint64_t cold_faults;
    uint64_t crc_checks;
    uint64_t crc_errors;
    double   io_wait_ms;
    double   nxar_decode_ms;
} NexusLayerStreamerStats;

typedef struct NexusLayerSlabWriter NexusLayerSlabWriter;
typedef struct NexusLayerStreamer   NexusLayerStreamer;

NEXUS_API NexusLayerSlabWriter* nexus_layer_slab_writer_create(const char* path_utf8);
NEXUS_API int32_t nexus_layer_slab_writer_append(
    NexusLayerSlabWriter* w,
    uint64_t record_id,
    uint32_t codec,
    uint32_t dtype_tag,
    uint32_t rows,
    uint32_t cols,
    const void* raw_data,
    uint64_t raw_bytes,
    uint32_t flags
);
NEXUS_API int32_t nexus_layer_slab_writer_finalize(
    NexusLayerSlabWriter* w,
    uint64_t* out_total_disk_bytes_or_null,
    uint64_t* out_total_raw_bytes_or_null
);
NEXUS_API void nexus_layer_slab_writer_free(NexusLayerSlabWriter* w);

NEXUS_API NexusLayerStreamer* nexus_layer_streamer_open(
    const char* slab_path_utf8,
    uint64_t max_ram_bytes,
    int32_t enable_hot_cache
);
NEXUS_API int32_t nexus_layer_streamer_prefetch(NexusLayerStreamer* h, uint64_t record_id);
NEXUS_API int32_t nexus_layer_streamer_prefetch_batch(
    NexusLayerStreamer* h,
    const uint64_t* record_ids,
    uint32_t count
);
NEXUS_API int32_t nexus_layer_streamer_acquire(
    NexusLayerStreamer* h,
    uint64_t record_id,
    const void** out_ptr,
    uint64_t* out_raw_bytes,
    uint32_t* out_dtype_tag,
    uint32_t* out_rows,
    uint32_t* out_cols
);
NEXUS_API int32_t nexus_layer_streamer_release(NexusLayerStreamer* h, uint64_t record_id);
NEXUS_API int32_t nexus_layer_streamer_record_count(const NexusLayerStreamer* h);
NEXUS_API int32_t nexus_layer_streamer_get_record_desc(
    const NexusLayerStreamer* h,
    uint32_t index,
    NexusLayerRecordDesc* out_desc
);
NEXUS_API void nexus_layer_streamer_stats(
    const NexusLayerStreamer* h,
    NexusLayerStreamerStats* out_stats
);
NEXUS_API void nexus_layer_streamer_close(NexusLayerStreamer* h);

#ifdef __cplusplus
}
#endif
#endif /* NEXUS_LAYER_STREAMER_ABI_DEFINED */

namespace {

constexpr uint64_t kSlabAlign = 64ull;
constexpr size_t   kMaxPrefetchQueue = 1024u;
constexpr uint64_t kMinNxarEncodeBytes = 64ull;
constexpr size_t   kCrcChunkMax = (static_cast<size_t>(1u) << 30);

#pragma pack(push, 1)
struct NexusLayerSlabHeader {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t num_records;
    uint64_t index_offset;
    uint64_t total_disk_bytes;
    uint64_t total_raw_bytes;
    uint32_t index_crc32;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t header_crc32;
};
#pragma pack(pop)

static_assert(sizeof(NexusLayerSlabHeader) == 64u, "NexusLayerSlabHeader must be exactly 64 bytes");
static_assert(offsetof(NexusLayerSlabHeader, header_crc32) == 60u, "header_crc32 must be at offset 60");
static_assert(sizeof(NexusLayerRecordDesc) == 64u, "NexusLayerRecordDesc must be exactly 64 bytes");

inline uint32_t compute_crc32(const void* data, uint64_t len) noexcept {
    if (!data || len == 0ull) return 0u;
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0u;
    uint64_t rem = len;
    while (rem > 0ull) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, static_cast<uint64_t>(kCrcChunkMax)));
        crc = nexus_crc32_ieee_update_fast(crc, p, chunk);
        p += chunk;
        rem -= static_cast<uint64_t>(chunk);
    }
    return crc;
}

inline uint64_t pad_for_align64(uint64_t pos) noexcept {
    return (kSlabAlign - (pos & (kSlabAlign - 1ull))) & (kSlabAlign - 1ull);
}

inline bool add_overflow_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return true;
    out = a + b;
    return false;
}

inline double elapsed_ms(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

#if defined(_WIN32)
bool utf8_to_wide(const char* utf8, std::wstring& out) {
    out.clear();
    if (!utf8 || utf8[0] == '\0') return false;
    const int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, nullptr, 0);
    if (n <= 1) return false;
    out.resize(static_cast<size_t>(n - 1));
    const int got = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, out.data(), n);
    return got == n;
}

struct LsWinEventTl {
    HANDLE ev = nullptr;
    LsWinEventTl() noexcept : ev(::CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}
    ~LsWinEventTl() noexcept { if (ev) ::CloseHandle(ev); }
};
static HANDLE ls_win_tls_event() noexcept {
    static thread_local LsWinEventTl tl_ev;
    return tl_ev.ev;
}
#endif

// ============================================================================
// Portable Positional File Reader (Win32 OVERLAPPED / POSIX pread)
// Zero hidden sector-staging buffers so RAM strictly stays within budget.
// ============================================================================
class PositionalReader {
public:
    PositionalReader() = default;
    ~PositionalReader() { close(); }
    PositionalReader(const PositionalReader&) = delete;
    PositionalReader& operator=(const PositionalReader&) = delete;

    bool open(const char* path_utf8) {
        close();
        if (!path_utf8 || path_utf8[0] == '\0') return false;
#if defined(_WIN32)
        std::wstring wpath;
        if (!utf8_to_wide(path_utf8, wpath)) return false;
        constexpr DWORD kShare = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        HANDLE h = ::CreateFileW(
            wpath.c_str(), GENERIC_READ, kShare, nullptr, OPEN_EXISTING,
            FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (!::GetFileSizeEx(h, &li) || li.QuadPart < 0) {
            ::CloseHandle(h);
            return false;
        }
        handle_ = h;
        file_size_ = static_cast<uint64_t>(li.QuadPart);
        return true;
#else
        int fd = ::open(path_utf8, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            ::close(fd);
            return false;
        }
        fd_ = fd;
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
        file_size_ = 0ull;
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    uint64_t file_size() const noexcept { return file_size_; }

    bool read_at(uint64_t offset, void* dst, uint64_t len) const noexcept {
        if (!is_open()) return false;
        if (len == 0ull) return true;
        if (!dst || offset > file_size_ || len > file_size_ - offset) return false;
#if defined(_WIN32)
        HANDLE ev = ls_win_tls_event();
        if (!ev) return false;

        auto* out = static_cast<uint8_t*>(dst);
        uint64_t done = 0ull;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(len - done, 16ull << 20));
            const uint64_t pos = offset + done;
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
            ov.hEvent = ev;
            ::ResetEvent(ev);

            DWORD got = 0u;
            const BOOL ok = ::ReadFile(handle_, out + done, chunk, &got, &ov);
            if (!ok) {
                const DWORD gle = ::GetLastError();
                if (gle == ERROR_IO_PENDING) {
                    if (!::GetOverlappedResult(handle_, &ov, &got, TRUE)) return false;
                } else if (gle == ERROR_HANDLE_EOF && got > 0u) {
                    done += static_cast<uint64_t>(got);
                    break;
                } else {
                    return false;
                }
            }
            if (got == 0u) return false;
            done += static_cast<uint64_t>(got);
        }
        return done == len;
#else
        if (offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) return false;
        auto* out = static_cast<uint8_t*>(dst);
        uint64_t done = 0ull;
        while (done < len) {
            const uint64_t rem = len - done;
            const uint64_t pos = offset + done;
            if (pos > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) return false;
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, 16ull << 20));
            const ssize_t got = ::pread(fd_, out + done, chunk, static_cast<off_t>(pos));
            if (got < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (got == 0) return false;
            done += static_cast<uint64_t>(got);
        }
        return true;
#endif
    }

private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    uint64_t file_size_ = 0ull;
};

// ============================================================================
// Portable Positional File Writer (Win32 CreateFileW/WriteFile / POSIX pwrite)
// ============================================================================
class PositionalWriter {
public:
    PositionalWriter() = default;
    ~PositionalWriter() { close(); }
    PositionalWriter(const PositionalWriter&) = delete;
    PositionalWriter& operator=(const PositionalWriter&) = delete;

    bool open(const char* path_utf8) {
        close();
        if (!path_utf8 || path_utf8[0] == '\0') return false;
#if defined(_WIN32)
        std::wstring wpath;
        if (!utf8_to_wide(path_utf8, wpath)) return false;
        HANDLE h = ::CreateFileW(
            wpath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        handle_ = h;
        return true;
#else
        int fd = ::open(path_utf8, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return false;
        fd_ = fd;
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
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    bool write_at(uint64_t offset, const void* src, uint64_t len) noexcept {
        if (!is_open()) return false;
        if (len == 0ull) return true;
        if (!src) return false;
#if defined(_WIN32)
        LARGE_INTEGER pos{};
        pos.QuadPart = static_cast<LONGLONG>(offset);
        if (!::SetFilePointerEx(handle_, pos, nullptr, FILE_BEGIN)) return false;
        const auto* p = static_cast<const uint8_t*>(src);
        uint64_t done = 0ull;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(len - done, 16ull << 20));
            DWORD wrote = 0u;
            if (!::WriteFile(handle_, p + done, chunk, &wrote, nullptr) || wrote == 0u) {
                return false;
            }
            done += static_cast<uint64_t>(wrote);
        }
        return true;
#else
        const auto* p = static_cast<const uint8_t*>(src);
        uint64_t done = 0ull;
        while (done < len) {
            const uint64_t pos = offset + done;
            if (pos > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) return false;
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(len - done, 16ull << 20));
            const ssize_t wrote = ::pwrite(fd_, p + done, chunk, static_cast<off_t>(pos));
            if (wrote < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (wrote == 0) return false;
            done += static_cast<uint64_t>(wrote);
        }
        return true;
#endif
    }

    bool flush() noexcept {
        if (!is_open()) return false;
#if defined(_WIN32)
        return ::FlushFileBuffers(handle_) != 0;
#else
        return true;
#endif
    }

private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

inline bool write_zero_pad(PositionalWriter& wf, uint64_t& pos, uint64_t pad_bytes) noexcept {
    if (pad_bytes == 0ull) return true;
    static const uint8_t kZeros[64] = {};
    uint64_t rem = pad_bytes;
    while (rem > 0ull) {
        const uint64_t n = std::min<uint64_t>(rem, sizeof(kZeros));
        if (!wf.write_at(pos, kZeros, n)) return false;
        pos += n;
        rem -= n;
    }
    return true;
}

inline bool is_valid_dtype_tag(uint32_t tag) noexcept {
    return tag <= NEXUS_LAYER_DTYPE_RAW_BYTES ||
           tag == NEXUS_LAYER_DTYPE_Q4_K ||
           tag == NEXUS_LAYER_DTYPE_Q5_K ||
           tag == NEXUS_LAYER_DTYPE_IQ4_NL ||
           tag == NEXUS_LAYER_DTYPE_IQ2_S ||
           tag == NEXUS_LAYER_DTYPE_IQ4_XS ||
           tag == NEXUS_LAYER_DTYPE_Q2_K ||
           tag == NEXUS_LAYER_DTYPE_Q3_K ||
           tag == NEXUS_LAYER_DTYPE_NXQ4_H ||
           tag == NEXUS_LAYER_DTYPE_NXQ2_H ||
           tag == NEXUS_LAYER_DTYPE_NXQ2_E8 ||
           tag == NEXUS_LAYER_DTYPE_NXQ_MIX;
}

inline bool is_valid_codec(uint32_t codec) noexcept {
    return codec == NEXUS_LAYER_CODEC_RAW || codec == NEXUS_LAYER_CODEC_NXAR_V9;
}

}  // namespace

struct NexusLayerSlabWriter {
    PositionalWriter wf;
    std::vector<NexusLayerRecordDesc> records;
    std::unordered_map<uint64_t, uint32_t> seen_ids;
    uint64_t write_pos = 0ull;
    uint64_t total_disk_bytes = 0ull;
    uint64_t total_raw_bytes = 0ull;
    bool finalized = false;
    bool failed = false;
};

struct NexusLayerStreamer {
    enum class SlotState : uint8_t {
        Empty   = 0,
        Loading = 1,
        Ready   = 2,
        Error   = 3,
    };

    struct RingSlot {
        uint8_t*  buf = nullptr;
        uint64_t  record_id = 0ull;
        uint32_t  record_index = std::numeric_limits<uint32_t>::max();
        uint64_t  raw_bytes = 0ull;
        uint32_t  dtype_tag = 0u;
        uint32_t  rows = 0u;
        uint32_t  cols = 0u;
        SlotState state = SlotState::Empty;
        int32_t   last_error = NEXUS_LAYER_OK;
        uint32_t  refcount = 0u;
        uint32_t  waiters = 0u;
        uint64_t  last_access_seq = 0ull;
        bool      is_prefetch = false;
    };

    struct HotEntry {
        uint8_t* buf = nullptr;
        uint64_t record_id = 0ull;
        uint32_t record_index = 0u;
        uint64_t raw_bytes = 0ull;
        uint64_t alloc_bytes = 0ull;  // actual heap allocation size (ring_slot_bytes on O(1) swap, else raw_bytes)
        uint32_t dtype_tag = 0u;
        uint32_t rows = 0u;
        uint32_t cols = 0u;
        uint32_t refcount = 0u;
        uint64_t last_access_seq = 0ull;
        bool     pinned_hint = false;
    };

    PositionalReader rf;
    std::vector<NexusLayerRecordDesc> records;
    std::unordered_map<uint64_t, uint32_t> id_to_index;
    std::unique_ptr<std::atomic<uint8_t>[]> crc_verified;

    uint64_t max_ram_bytes = 0ull;
    uint64_t ring_slot_bytes = 0ull;
    uint64_t comp_scratch_bytes = 0ull;
    uint64_t ring_total_bytes = 0ull;
    uint64_t hot_budget_bytes = 0ull;
    uint64_t hot_bytes_used = 0ull;
    uint32_t num_slots = 2u;
    uint32_t io_threads = 1u;
    bool     verify_crc = true;
    bool     enable_hot_cache = false;

    std::vector<RingSlot> slots;
    std::vector<uint8_t*> comp_scratches;
    std::vector<uint8_t>  comp_scratch_busy;

    std::unordered_map<uint64_t, HotEntry> hot_cache;

    std::deque<uint32_t> prefetch_queue;
    std::unordered_map<uint64_t, uint8_t> queued_ids;

    mutable std::mutex state_mtx;
    std::condition_variable cv;
    bool closing = false;
    uint64_t access_seq = 1ull;

    NexusLayerStreamerStats stats{};
    std::vector<std::thread> workers;

    ~NexusLayerStreamer() {
        stop_and_free();
    }

    void stop_and_free() noexcept {
        {
            std::lock_guard<std::mutex> lk(state_mtx);
            closing = true;
            cv.notify_all();
        }
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
        workers.clear();
        for (auto& kv : hot_cache) {
            if (kv.second.buf) {
                nexus::io::aligned_free_page(kv.second.buf);
                kv.second.buf = nullptr;
            }
        }
        hot_cache.clear();
        hot_bytes_used = 0ull;
        for (auto& sl : slots) {
            if (sl.buf) {
                nexus::io::aligned_free_page(sl.buf);
                sl.buf = nullptr;
            }
        }
        slots.clear();
        for (uint8_t* p : comp_scratches) {
            if (p) nexus::io::aligned_free_page(p);
        }
        comp_scratches.clear();
        comp_scratch_busy.clear();
        stats.ram_bytes_current = 0ull;
        rf.close();
    }

    void update_ram_locked(uint64_t new_hot_used) noexcept {
        hot_bytes_used = new_hot_used;
        const uint64_t cur = ring_total_bytes + hot_bytes_used;
        stats.ram_bytes_current = cur;
        if (cur > stats.ram_bytes_peak) {
            stats.ram_bytes_peak = cur;
        }
    }

    int find_slot_by_id_locked(uint64_t record_id) const noexcept {
        for (size_t i = 0u; i < slots.size(); ++i) {
            if (slots[i].state != SlotState::Empty && slots[i].record_id == record_id) {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    int pick_victim_slot_locked() const noexcept {
        int best = -1;
        uint64_t best_seq = std::numeric_limits<uint64_t>::max();
        for (size_t i = 0u; i < slots.size(); ++i) {
            if (slots[i].state == SlotState::Loading) continue;
            if (slots[i].refcount != 0u) continue;
            if (slots[i].waiters != 0u) continue;
            if (slots[i].state == SlotState::Empty) return static_cast<int>(i);
            if (slots[i].last_access_seq < best_seq) {
                best_seq = slots[i].last_access_seq;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    void remove_from_prefetch_queue_locked(uint64_t record_id, uint32_t rec_idx) {
        auto qit = queued_ids.find(record_id);
        if (qit == queued_ids.end()) return;
        queued_ids.erase(qit);
        for (auto it = prefetch_queue.begin(); it != prefetch_queue.end(); ++it) {
            if (*it == rec_idx) {
                prefetch_queue.erase(it);
                break;
            }
        }
    }

    bool evict_hot_for_locked(
        uint64_t need_bytes,
        bool allow_evict_pinned,
        uint64_t prefer_recycle_bytes = 0ull,
        uint8_t** out_recycled_buf = nullptr
    ) {
        if (out_recycled_buf) *out_recycled_buf = nullptr;
        if (need_bytes > hot_budget_bytes) return false;
        while (need_bytes > hot_budget_bytes - hot_bytes_used) {
            auto victim = hot_cache.end();
            uint64_t best_seq = std::numeric_limits<uint64_t>::max();
            // Pass 1: evict unpinned non-pinned_hint entries first (LRU).
            for (auto it = hot_cache.begin(); it != hot_cache.end(); ++it) {
                if (it->second.refcount != 0u || it->second.pinned_hint) continue;
                if (it->second.last_access_seq < best_seq) {
                    best_seq = it->second.last_access_seq;
                    victim = it;
                }
            }
            // Pass 2: only pinned_hint incoming records may evict unpinned pinned_hint entries.
            if (victim == hot_cache.end() && allow_evict_pinned) {
                for (auto it = hot_cache.begin(); it != hot_cache.end(); ++it) {
                    if (it->second.refcount != 0u) continue;
                    if (it->second.last_access_seq < best_seq) {
                        best_seq = it->second.last_access_seq;
                        victim = it;
                    }
                }
            }
            if (victim == hot_cache.end()) {
                return false;
            }
            const uint64_t freed = victim->second.alloc_bytes;
            if (out_recycled_buf && !*out_recycled_buf && prefer_recycle_bytes > 0ull &&
                freed == prefer_recycle_bytes && victim->second.buf) {
                *out_recycled_buf = victim->second.buf;
                victim->second.buf = nullptr;
            } else if (victim->second.buf) {
                nexus::io::aligned_free_page(victim->second.buf);
            }
            hot_cache.erase(victim);
            update_ram_locked((freed <= hot_bytes_used) ? (hot_bytes_used - freed) : 0ull);
        }
        return true;
    }

    // Performs disk I/O + CRC32 (always on first read, optional skip when verify_crc==0)
    // + optional NXAR decode outside state_mtx.
    int32_t load_record_into_slot(
        int slot_idx,
        uint32_t rec_idx,
        double& out_io_ms,
        double& out_dec_ms,
        uint64_t& out_bytes_read,
        uint64_t& out_crc_checks,
        uint64_t& out_crc_errors
    ) {
        out_io_ms = 0.0;
        out_dec_ms = 0.0;
        out_bytes_read = 0ull;
        out_crc_checks = 0ull;
        out_crc_errors = 0ull;

        const NexusLayerRecordDesc& desc = records[rec_idx];
        uint8_t* const dst_buf = slots[slot_idx].buf;
        const bool need_crc = verify_crc || (crc_verified[rec_idx].load(std::memory_order_acquire) == 0u);

        if (desc.raw_bytes == 0ull) {
            if (need_crc) {
                out_crc_checks = 1ull;
                if (desc.disk_bytes != 0ull || desc.crc32 != 0u) {
                    out_crc_errors = 1ull;
                    return NEXUS_LAYER_ERR_CRC;
                }
                crc_verified[rec_idx].store(1u, std::memory_order_release);
            }
            return NEXUS_LAYER_OK;
        }
        if (!dst_buf) return NEXUS_LAYER_ERR_OOM_BUDGET;

        if (desc.codec == NEXUS_LAYER_CODEC_RAW) {
            if (desc.disk_bytes != desc.raw_bytes) return NEXUS_LAYER_ERR_CODEC;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = rf.read_at(desc.file_offset, dst_buf, desc.disk_bytes);
            const auto t1 = std::chrono::steady_clock::now();
            out_io_ms = elapsed_ms(t0, t1);
            if (!ok) return NEXUS_LAYER_ERR_IO;
            out_bytes_read = desc.disk_bytes;
            if (need_crc) {
                const uint32_t got_crc = compute_crc32(dst_buf, desc.disk_bytes);
                out_crc_checks = 1ull;
                if (got_crc != desc.crc32) {
                    out_crc_errors = 1ull;
                    return NEXUS_LAYER_ERR_CRC;
                }
                crc_verified[rec_idx].store(1u, std::memory_order_release);
            }
            return NEXUS_LAYER_OK;
        }

        if (desc.codec != NEXUS_LAYER_CODEC_NXAR_V9) {
            return NEXUS_LAYER_ERR_CODEC;
        }
        if ((desc.raw_bytes & 1ull) != 0ull || desc.disk_bytes < 29ull || desc.disk_bytes > comp_scratch_bytes) {
            return NEXUS_LAYER_ERR_CODEC;
        }

        // Acquire an idle compressed scratch buffer from the bounded pool.
        size_t s_idx = 0u;
        {
            std::unique_lock<std::mutex> lk(state_mtx);
            cv.wait(lk, [&]() {
                for (size_t k = 0u; k < comp_scratch_busy.size(); ++k) {
                    if (comp_scratch_busy[k] == 0u) {
                        s_idx = k;
                        return true;
                    }
                }
                return false;
            });
            comp_scratch_busy[s_idx] = 1u;
        }
        uint8_t* const scratch = comp_scratches[s_idx];

        int32_t rc = NEXUS_LAYER_OK;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = rf.read_at(desc.file_offset, scratch, desc.disk_bytes);
        const auto t1 = std::chrono::steady_clock::now();
        out_io_ms = elapsed_ms(t0, t1);
        if (!ok) {
            rc = NEXUS_LAYER_ERR_IO;
        } else {
            out_bytes_read = desc.disk_bytes;
            bool crc_ok = true;
            if (need_crc) {
                const uint32_t got_crc = compute_crc32(scratch, desc.disk_bytes);
                out_crc_checks = 1ull;
                if (got_crc != desc.crc32) {
                    out_crc_errors = 1ull;
                    rc = NEXUS_LAYER_ERR_CRC;
                    crc_ok = false;
                } else {
                    crc_verified[rec_idx].store(1u, std::memory_order_release);
                }
            }
            if (crc_ok) {
                const uint64_t expected_elems = desc.raw_bytes >> 1;
                uint64_t got_elems = 0ull;
                const auto d0 = std::chrono::steady_clock::now();
                const int32_t dec_rc = nexus_rans_lohi_decode_bf16_ex(
                    scratch,
                    desc.disk_bytes,
                    reinterpret_cast<uint16_t*>(dst_buf),
                    expected_elems,
                    &got_elems,
                    /*verify_crc=*/0,
                    /*single_thread=*/1);
                const auto d1 = std::chrono::steady_clock::now();
                out_dec_ms = elapsed_ms(d0, d1);
                if (dec_rc != 0 || got_elems != expected_elems) {
                    rc = NEXUS_LAYER_ERR_CODEC;
                }
            }
        }

        {
            std::lock_guard<std::mutex> lk(state_mtx);
            comp_scratch_busy[s_idx] = 0u;
            cv.notify_all();
        }
        return rc;
    }

    void worker_loop() {
        while (true) {
            uint32_t rec_idx = 0u;
            int slot_idx = -1;
            {
                std::unique_lock<std::mutex> lk(state_mtx);
                cv.wait(lk, [&]() {
                    if (closing) return true;
                    if (prefetch_queue.empty()) return false;
                    return pick_victim_slot_locked() >= 0;
                });
                if (closing) break;
                rec_idx = prefetch_queue.front();
                prefetch_queue.pop_front();
                const NexusLayerRecordDesc& desc = records[rec_idx];
                queued_ids.erase(desc.record_id);

                if (hot_cache.find(desc.record_id) != hot_cache.end() ||
                    find_slot_by_id_locked(desc.record_id) >= 0) {
                    continue;
                }

                slot_idx = pick_victim_slot_locked();
                if (slot_idx < 0) continue;

                RingSlot& sl = slots[slot_idx];
                sl.record_id = desc.record_id;
                sl.record_index = rec_idx;
                sl.raw_bytes = desc.raw_bytes;
                sl.dtype_tag = desc.dtype_tag;
                sl.rows = desc.rows;
                sl.cols = desc.cols;
                sl.state = SlotState::Loading;
                sl.last_error = NEXUS_LAYER_OK;
                sl.refcount = 0u;
                sl.is_prefetch = true;
                sl.last_access_seq = access_seq++;
            }

            double io_ms = 0.0;
            double dec_ms = 0.0;
            uint64_t bytes_read = 0ull;
            uint64_t crc_checks = 0ull;
            uint64_t crc_errors = 0ull;
            const int32_t rc = load_record_into_slot(
                slot_idx, rec_idx, io_ms, dec_ms, bytes_read, crc_checks, crc_errors);

            {
                std::lock_guard<std::mutex> lk(state_mtx);
                stats.io_wait_ms += io_ms;
                stats.nxar_decode_ms += dec_ms;
                stats.disk_bytes_read += bytes_read;
                stats.crc_checks += crc_checks;
                stats.crc_errors += crc_errors;

                RingSlot& sl = slots[slot_idx];
                if (rc == NEXUS_LAYER_OK) {
                    sl.state = SlotState::Ready;
                    sl.last_error = NEXUS_LAYER_OK;
                } else if (sl.waiters > 0u) {
                    sl.state = SlotState::Error;
                    sl.last_error = rc;
                } else {
                    sl.state = SlotState::Empty;
                    sl.last_error = NEXUS_LAYER_OK;
                    sl.record_id = 0ull;
                    sl.record_index = std::numeric_limits<uint32_t>::max();
                    sl.is_prefetch = false;
                }
                cv.notify_all();
            }
        }
    }
};

// ============================================================================
// Writer C-ABI
// ============================================================================

NEXUS_API NexusLayerSlabWriter* nexus_layer_slab_writer_create(const char* path_utf8) {
    if (!path_utf8 || path_utf8[0] == '\0') return nullptr;
    auto* w = new (std::nothrow) NexusLayerSlabWriter();
    if (!w) return nullptr;
    if (!w->wf.open(path_utf8)) {
        delete w;
        return nullptr;
    }
    const NexusLayerSlabHeader placeholder{};
    if (!w->wf.write_at(0ull, &placeholder, sizeof(placeholder))) {
        delete w;
        return nullptr;
    }
    w->write_pos = sizeof(placeholder);
    return w;
}

NEXUS_API int32_t nexus_layer_slab_writer_append(
    NexusLayerSlabWriter* w,
    uint64_t record_id,
    uint32_t codec,
    uint32_t dtype_tag,
    uint32_t rows,
    uint32_t cols,
    const void* raw_data,
    uint64_t raw_bytes,
    uint32_t flags
) {
    if (!w || w->finalized || w->failed || !w->wf.is_open()) return NEXUS_LAYER_ERR_INVALID_ARG;
    if (!is_valid_codec(codec) || !is_valid_dtype_tag(dtype_tag)) return NEXUS_LAYER_ERR_INVALID_ARG;
    if (raw_bytes > 0ull && !raw_data) return NEXUS_LAYER_ERR_INVALID_ARG;
    if (w->seen_ids.find(record_id) != w->seen_ids.end()) return NEXUS_LAYER_ERR_INVALID_ARG;

    const uint64_t pad = pad_for_align64(w->write_pos);
    if (!write_zero_pad(w->wf, w->write_pos, pad)) {
        w->failed = true;
        return NEXUS_LAYER_ERR_IO;
    }

    uint32_t actual_codec = NEXUS_LAYER_CODEC_RAW;
    uint32_t rec_flags = flags & NEXUS_LAYER_REC_FLAG_PINNED_HINT;
    const uint8_t* payload_ptr = static_cast<const uint8_t*>(raw_data);
    uint64_t payload_bytes = raw_bytes;

    std::vector<uint8_t> comp_buf;
    std::vector<uint16_t> aligned_u16;

    if (codec == NEXUS_LAYER_CODEC_NXAR_V9) {
        bool compressed = false;
        if (raw_bytes > kMinNxarEncodeBytes && (raw_bytes & 1ull) == 0ull &&
            raw_bytes <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            try {
                const uint64_t elem_count = raw_bytes >> 1;
                const uint16_t* src_u16 = nullptr;
                if ((reinterpret_cast<uintptr_t>(raw_data) & (alignof(uint16_t) - 1u)) == 0u) {
                    src_u16 = static_cast<const uint16_t*>(raw_data);
                } else {
                    aligned_u16.resize(static_cast<size_t>(elem_count));
                    std::memcpy(aligned_u16.data(), raw_data, static_cast<size_t>(raw_bytes));
                    src_u16 = aligned_u16.data();
                }

                const uint64_t cap = raw_bytes - 1ull;
                comp_buf.resize(static_cast<size_t>(cap));
                const int64_t enc_len = nexus_rans_lohi_encode_bf16_ex(
                    src_u16,
                    elem_count,
                    comp_buf.data(),
                    cap,
                    NEXUS_NXAR_ENC_FORCE_V9 | NEXUS_NXAR_ENC_FAST_HIST);
                if (enc_len > 0 && static_cast<uint64_t>(enc_len) >= 29ull &&
                    static_cast<uint64_t>(enc_len) < raw_bytes) {
                    actual_codec = NEXUS_LAYER_CODEC_NXAR_V9;
                    payload_ptr = comp_buf.data();
                    payload_bytes = static_cast<uint64_t>(enc_len);
                    compressed = true;
                }
            } catch (...) {
                return NEXUS_LAYER_ERR_OOM_BUDGET;
            }
        }
        if (!compressed) {
            actual_codec = NEXUS_LAYER_CODEC_RAW;
            rec_flags |= NEXUS_LAYER_REC_FLAG_RAW_FALLBACK;
        }
    }

    uint64_t next_disk = 0ull;
    uint64_t next_raw = 0ull;
    if (w->records.size() >= static_cast<size_t>(std::numeric_limits<uint32_t>::max()) ||
        add_overflow_u64(w->total_disk_bytes, payload_bytes, next_disk) ||
        add_overflow_u64(w->total_raw_bytes, raw_bytes, next_raw)) {
        return NEXUS_LAYER_ERR_OOM_BUDGET;
    }

    const uint64_t file_offset = w->write_pos;
    if (payload_bytes > 0ull) {
        if (!w->wf.write_at(file_offset, payload_ptr, payload_bytes)) {
            w->failed = true;
            return NEXUS_LAYER_ERR_IO;
        }
        w->write_pos += payload_bytes;
    }

    const uint32_t crc = (payload_bytes > 0ull) ? compute_crc32(payload_ptr, payload_bytes) : 0u;

    NexusLayerRecordDesc desc{};
    desc.record_id = record_id;
    desc.codec = actual_codec;
    desc.dtype_tag = dtype_tag;
    desc.rows = rows;
    desc.cols = cols;
    desc.file_offset = file_offset;
    desc.disk_bytes = payload_bytes;
    desc.raw_bytes = raw_bytes;
    desc.crc32 = crc;
    desc.flags = rec_flags;
    desc.reserved = 0ull;

    try {
        const uint32_t idx = static_cast<uint32_t>(w->records.size());
        w->records.push_back(desc);
        try {
            w->seen_ids.emplace(record_id, idx);
        } catch (...) {
            w->records.pop_back();
            throw;
        }
    } catch (...) {
        w->failed = true;
        return NEXUS_LAYER_ERR_OOM_BUDGET;
    }
    w->total_disk_bytes = next_disk;
    w->total_raw_bytes = next_raw;
    return NEXUS_LAYER_OK;
}

NEXUS_API int32_t nexus_layer_slab_writer_finalize(
    NexusLayerSlabWriter* w,
    uint64_t* out_total_disk_bytes_or_null,
    uint64_t* out_total_raw_bytes_or_null
) {
    if (!w || w->finalized || w->failed || !w->wf.is_open()) return NEXUS_LAYER_ERR_INVALID_ARG;

    const uint64_t pad = pad_for_align64(w->write_pos);
    if (!write_zero_pad(w->wf, w->write_pos, pad)) {
        w->failed = true;
        return NEXUS_LAYER_ERR_IO;
    }

    const uint64_t index_offset = w->write_pos;
    const uint64_t num_records = static_cast<uint64_t>(w->records.size());
    if (num_records > std::numeric_limits<uint64_t>::max() / sizeof(NexusLayerRecordDesc)) {
        w->failed = true;
        return NEXUS_LAYER_ERR_OOM_BUDGET;
    }
    const uint64_t index_bytes = num_records * sizeof(NexusLayerRecordDesc);
    uint32_t index_crc = 0u;
    if (index_bytes > 0ull) {
        if (!w->wf.write_at(index_offset, w->records.data(), index_bytes)) {
            w->failed = true;
            return NEXUS_LAYER_ERR_IO;
        }
        index_crc = compute_crc32(w->records.data(), index_bytes);
        w->write_pos += index_bytes;
    }

    NexusLayerSlabHeader hdr{};
    std::memcpy(hdr.magic, NEXUS_LAYER_SLAB_MAGIC, 8u);
    hdr.version = NEXUS_LAYER_SLAB_VERSION;
    hdr.flags = 0u;
    hdr.num_records = num_records;
    hdr.index_offset = index_offset;
    hdr.total_disk_bytes = w->total_disk_bytes;
    hdr.total_raw_bytes = w->total_raw_bytes;
    hdr.index_crc32 = index_crc;
    hdr.reserved0 = 0u;
    hdr.reserved1 = 0u;
    hdr.header_crc32 = compute_crc32(&hdr, offsetof(NexusLayerSlabHeader, header_crc32));

    if (!w->wf.write_at(0ull, &hdr, sizeof(hdr)) || !w->wf.flush()) {
        w->failed = true;
        return NEXUS_LAYER_ERR_IO;
    }

    w->wf.close();
    w->finalized = true;
    if (out_total_disk_bytes_or_null) *out_total_disk_bytes_or_null = w->total_disk_bytes;
    if (out_total_raw_bytes_or_null) *out_total_raw_bytes_or_null = w->total_raw_bytes;
    return NEXUS_LAYER_OK;
}

NEXUS_API void nexus_layer_slab_writer_free(NexusLayerSlabWriter* w) {
    if (!w) return;
    w->wf.close();
    delete w;
}

// ============================================================================
// Multi-Slot Zero-OOM Zero-Copy Async Streamer C-ABI
// ============================================================================

namespace {

NexusLayerStreamer* open_streamer_impl(
    const char* slab_path_utf8,
    uint64_t max_ram_bytes,
    uint32_t num_slots_req,
    uint32_t io_threads_req,
    int32_t verify_crc,
    bool enable_hot_cache
) {
    if (!slab_path_utf8 || slab_path_utf8[0] == '\0') return nullptr;
    const uint32_t num_slots = (num_slots_req == 0u) ? 2u : std::clamp<uint32_t>(num_slots_req, 2u, 8u);
    const uint32_t io_threads = (io_threads_req == 0u) ? 1u : std::clamp<uint32_t>(io_threads_req, 1u, 4u);

    auto* h = new (std::nothrow) NexusLayerStreamer();
    if (!h) return nullptr;

    if (!h->rf.open(slab_path_utf8)) {
        delete h;
        return nullptr;
    }
    const uint64_t fsize = h->rf.file_size();
    if (fsize < sizeof(NexusLayerSlabHeader)) {
        delete h;
        return nullptr;
    }

    NexusLayerSlabHeader hdr{};
    if (!h->rf.read_at(0ull, &hdr, sizeof(hdr))) {
        delete h;
        return nullptr;
    }
    if (std::memcmp(hdr.magic, NEXUS_LAYER_SLAB_MAGIC, 8u) != 0 ||
        hdr.version != NEXUS_LAYER_SLAB_VERSION) {
        delete h;
        return nullptr;
    }
    const uint32_t exp_hdr_crc = compute_crc32(&hdr, offsetof(NexusLayerSlabHeader, header_crc32));
    if (exp_hdr_crc != hdr.header_crc32) {
        delete h;
        return nullptr;
    }
    if (hdr.index_offset < sizeof(NexusLayerSlabHeader) ||
        (hdr.index_offset & (kSlabAlign - 1ull)) != 0ull ||
        hdr.index_offset > fsize) {
        delete h;
        return nullptr;
    }
    const uint64_t rem_index = fsize - hdr.index_offset;
    if (hdr.num_records > rem_index / sizeof(NexusLayerRecordDesc)) {
        delete h;
        return nullptr;
    }
    if (hdr.num_records > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        delete h;
        return nullptr;
    }

    const uint64_t index_bytes = hdr.num_records * sizeof(NexusLayerRecordDesc);
    if (hdr.num_records > 0ull) {
        h->records.resize(static_cast<size_t>(hdr.num_records));
        if (!h->rf.read_at(hdr.index_offset, h->records.data(), index_bytes)) {
            delete h;
            return nullptr;
        }
    }
    const uint32_t got_idx_crc = (index_bytes > 0ull) ? compute_crc32(h->records.data(), index_bytes) : 0u;
    if (got_idx_crc != hdr.index_crc32) {
        delete h;
        return nullptr;
    }

    uint64_t max_raw = 0ull;
    uint64_t max_comp_disk = 0ull;
    uint64_t sum_disk = 0ull;
    uint64_t sum_raw = 0ull;
    h->id_to_index.reserve(h->records.size());

    for (uint32_t i = 0u; i < static_cast<uint32_t>(h->records.size()); ++i) {
        const NexusLayerRecordDesc& d = h->records[i];
        if (!is_valid_codec(d.codec) || !is_valid_dtype_tag(d.dtype_tag)) {
            delete h;
            return nullptr;
        }
        if (d.file_offset < sizeof(NexusLayerSlabHeader) ||
            (d.file_offset & (kSlabAlign - 1ull)) != 0ull ||
            d.file_offset > hdr.index_offset ||
            d.disk_bytes > hdr.index_offset - d.file_offset) {
            delete h;
            return nullptr;
        }
        if (d.codec == NEXUS_LAYER_CODEC_RAW) {
            if (d.disk_bytes != d.raw_bytes) {
                delete h;
                return nullptr;
            }
        } else {
            if (d.raw_bytes < 2ull || (d.raw_bytes & 1ull) != 0ull || d.disk_bytes < 29ull) {
                delete h;
                return nullptr;
            }
            if (d.disk_bytes > max_comp_disk) max_comp_disk = d.disk_bytes;
        }
        if (d.raw_bytes > max_raw) max_raw = d.raw_bytes;
        if (add_overflow_u64(sum_disk, d.disk_bytes, sum_disk) ||
            add_overflow_u64(sum_raw, d.raw_bytes, sum_raw)) {
            delete h;
            return nullptr;
        }
        if (!h->id_to_index.emplace(d.record_id, i).second) {
            delete h;
            return nullptr;
        }
    }
    if (sum_disk != hdr.total_disk_bytes || sum_raw != hdr.total_raw_bytes) {
        delete h;
        return nullptr;
    }

    // Exact minimum RAM budget formula (zero-OOM):
    //   min_ram_bytes = num_slots * max_record_raw_bytes + max_compressed_disk_bytes
    uint64_t slots_bytes = 0ull;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        if (add_overflow_u64(slots_bytes, max_raw, slots_bytes)) {
            delete h;
            return nullptr;
        }
    }
    uint64_t min_ram = 0ull;
    if (add_overflow_u64(slots_bytes, max_comp_disk, min_ram)) {
        delete h;
        return nullptr;
    }
    if (max_ram_bytes < min_ram) {
        delete h;
        return nullptr;
    }

    // Allocate extra per-worker compressed scratch buffers only if they fit within budget.
    uint32_t num_scratches = (max_comp_disk > 0ull) ? 1u : 0u;
    uint64_t ring_total = min_ram;
    if (max_comp_disk > 0ull && io_threads > 1u) {
        while (num_scratches < io_threads) {
            uint64_t next_total = 0ull;
            if (add_overflow_u64(ring_total, max_comp_disk, next_total) || next_total > max_ram_bytes) {
                break;
            }
            ring_total = next_total;
            ++num_scratches;
        }
    }

    if (max_raw > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        max_comp_disk > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        delete h;
        return nullptr;
    }

    h->max_ram_bytes = max_ram_bytes;
    h->ring_slot_bytes = max_raw;
    h->comp_scratch_bytes = max_comp_disk;
    h->ring_total_bytes = ring_total;
    h->num_slots = num_slots;
    h->io_threads = io_threads;
    h->verify_crc = (verify_crc != 0);
    h->enable_hot_cache = enable_hot_cache;
    h->hot_budget_bytes = h->enable_hot_cache ? (max_ram_bytes - ring_total) : 0ull;

    try {
        h->slots.resize(num_slots);
        if (!h->records.empty()) {
            h->crc_verified.reset(new std::atomic<uint8_t>[h->records.size()]);
            for (size_t i = 0u; i < h->records.size(); ++i) {
                h->crc_verified[i].store(0u, std::memory_order_relaxed);
            }
        }
        if (max_raw > 0ull) {
            for (uint32_t s = 0u; s < num_slots; ++s) {
                h->slots[s].buf = static_cast<uint8_t*>(nexus::io::aligned_alloc_page(static_cast<size_t>(max_raw), 64u));
                if (!h->slots[s].buf) {
                    delete h;
                    return nullptr;
                }
            }
        }
        if (num_scratches > 0u) {
            h->comp_scratches.assign(num_scratches, nullptr);
            h->comp_scratch_busy.assign(num_scratches, 0u);
            for (uint32_t k = 0u; k < num_scratches; ++k) {
                h->comp_scratches[k] = static_cast<uint8_t*>(nexus::io::aligned_alloc_page(static_cast<size_t>(max_comp_disk), 64u));
                if (!h->comp_scratches[k]) {
                    delete h;
                    return nullptr;
                }
            }
        }
        h->stats.ram_bytes_current = ring_total;
        h->stats.ram_bytes_peak = ring_total;
        h->stats.ram_budget_bytes = max_ram_bytes;
        h->stats.slab_disk_bytes = sum_disk;
        h->stats.slab_raw_bytes = sum_raw;
        h->stats.num_records = hdr.num_records;

        h->workers.reserve(io_threads);
        for (uint32_t t = 0u; t < io_threads; ++t) {
            h->workers.emplace_back([h]() { h->worker_loop(); });
        }
    } catch (...) {
        delete h;
        return nullptr;
    }
    return h;
}

}  // namespace

NEXUS_API NexusLayerStreamer* nexus_layer_streamer_open(
    const char* slab_path_utf8,
    uint64_t max_ram_bytes,
    int32_t enable_hot_cache
) {
    return open_streamer_impl(slab_path_utf8, max_ram_bytes, 2u, 1u, 1, enable_hot_cache != 0);
}

NEXUS_API NexusLayerStreamer* nexus_layer_streamer_open_ex(
    const char* path,
    uint64_t ram_budget_bytes,
    uint32_t num_slots,
    uint32_t io_threads,
    int32_t verify_crc
) {
    return open_streamer_impl(path, ram_budget_bytes, num_slots, io_threads, verify_crc, true);
}

NEXUS_API int32_t nexus_layer_streamer_prefetch(NexusLayerStreamer* h, uint64_t record_id) {
    if (!h) return NEXUS_LAYER_ERR_INVALID_ARG;
    auto it = h->id_to_index.find(record_id);
    if (it == h->id_to_index.end()) return NEXUS_LAYER_ERR_NOT_FOUND;
    const uint32_t rec_idx = it->second;

    try {
        std::lock_guard<std::mutex> lk(h->state_mtx);
        if (h->closing) return NEXUS_LAYER_ERR_INVALID_ARG;
        if (h->hot_cache.find(record_id) != h->hot_cache.end()) return NEXUS_LAYER_OK;
        if (h->find_slot_by_id_locked(record_id) >= 0) return NEXUS_LAYER_OK;
        if (h->queued_ids.find(record_id) != h->queued_ids.end()) return NEXUS_LAYER_OK;
        if (h->prefetch_queue.size() >= kMaxPrefetchQueue) return NEXUS_LAYER_ERR_OOM_BUDGET;

        h->prefetch_queue.push_back(rec_idx);
        try {
            h->queued_ids.emplace(record_id, 1u);
        } catch (...) {
            h->prefetch_queue.pop_back();
            throw;
        }
        h->stats.prefetch_submitted += 1ull;
        h->cv.notify_all();
        return NEXUS_LAYER_OK;
    } catch (...) {
        return NEXUS_LAYER_ERR_OOM_BUDGET;
    }
}

NEXUS_API int32_t nexus_layer_streamer_prefetch_batch(
    NexusLayerStreamer* h,
    const uint64_t* record_ids,
    uint32_t count
) {
    if (!h) return NEXUS_LAYER_ERR_INVALID_ARG;
    if (count == 0u) return NEXUS_LAYER_OK;
    if (!record_ids) return NEXUS_LAYER_ERR_INVALID_ARG;

    try {
        std::vector<uint32_t> indices;
        indices.reserve(count);
        for (uint32_t i = 0u; i < count; ++i) {
            auto it = h->id_to_index.find(record_ids[i]);
            if (it == h->id_to_index.end()) return NEXUS_LAYER_ERR_NOT_FOUND;
            indices.push_back(it->second);
        }

        std::lock_guard<std::mutex> lk(h->state_mtx);
        if (h->closing) return NEXUS_LAYER_ERR_INVALID_ARG;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint64_t rid = record_ids[i];
            if (h->hot_cache.find(rid) != h->hot_cache.end()) continue;
            if (h->find_slot_by_id_locked(rid) >= 0) continue;
            if (h->queued_ids.find(rid) != h->queued_ids.end()) continue;
            if (h->prefetch_queue.size() >= kMaxPrefetchQueue) {
                h->cv.notify_all();
                return NEXUS_LAYER_ERR_OOM_BUDGET;
            }
            h->prefetch_queue.push_back(indices[i]);
            try {
                h->queued_ids.emplace(rid, 1u);
            } catch (...) {
                h->prefetch_queue.pop_back();
                throw;
            }
            h->stats.prefetch_submitted += 1ull;
        }
        h->cv.notify_all();
        return NEXUS_LAYER_OK;
    } catch (...) {
        return NEXUS_LAYER_ERR_OOM_BUDGET;
    }
}

NEXUS_API int32_t nexus_layer_streamer_acquire(
    NexusLayerStreamer* h,
    uint64_t record_id,
    const void** out_ptr,
    uint64_t* out_raw_bytes,
    uint32_t* out_dtype_tag,
    uint32_t* out_rows,
    uint32_t* out_cols
) {
    if (!h || !out_ptr) return NEXUS_LAYER_ERR_INVALID_ARG;
    *out_ptr = nullptr;

    auto id_it = h->id_to_index.find(record_id);
    if (id_it == h->id_to_index.end()) return NEXUS_LAYER_ERR_NOT_FOUND;
    const uint32_t rec_idx = id_it->second;
    const NexusLayerRecordDesc& desc = h->records[rec_idx];

    auto fill_meta = [&](const void* ptr) noexcept {
        *out_ptr = ptr;
        if (out_raw_bytes) *out_raw_bytes = desc.raw_bytes;
        if (out_dtype_tag) *out_dtype_tag = desc.dtype_tag;
        if (out_rows) *out_rows = desc.rows;
        if (out_cols) *out_cols = desc.cols;
    };

    auto try_promote_locked = [&](int slot_idx) -> const void* {
        using RingSlot = NexusLayerStreamer::RingSlot;
        RingSlot& sl = h->slots[slot_idx];
        if (!h->enable_hot_cache || desc.raw_bytes == 0ull || desc.raw_bytes > h->hot_budget_bytes) {
            return nullptr;
        }
        // Only promote when no other caller holds this ring slot, avoiding split refcounts.
        if (sl.refcount != 0u) return nullptr;
        if (h->hot_cache.find(record_id) != h->hot_cache.end()) return nullptr;
        const bool is_pinned = (desc.flags & NEXUS_LAYER_REC_FLAG_PINNED_HINT) != 0u;

        // O(1) pointer swap (zero memcpy!) when ring_slot_bytes fits in hot_budget_bytes.
        if (h->ring_slot_bytes > 0ull && h->ring_slot_bytes <= h->hot_budget_bytes) {
            uint8_t* recycled_buf = nullptr;
            if (h->evict_hot_for_locked(h->ring_slot_bytes, is_pinned, h->ring_slot_bytes, &recycled_buf)) {
                uint8_t* replacement = recycled_buf
                    ? recycled_buf
                    : static_cast<uint8_t*>(nexus::io::aligned_alloc_page(static_cast<size_t>(h->ring_slot_bytes), 64u));
                if (replacement) {
                    uint8_t* hbuf = sl.buf;
                    NexusLayerStreamer::HotEntry entry{};
                    entry.buf = hbuf;
                    entry.record_id = record_id;
                    entry.record_index = rec_idx;
                    entry.raw_bytes = desc.raw_bytes;
                    entry.alloc_bytes = h->ring_slot_bytes;
                    entry.dtype_tag = desc.dtype_tag;
                    entry.rows = desc.rows;
                    entry.cols = desc.cols;
                    entry.refcount = 1u;
                    entry.last_access_seq = h->access_seq++;
                    entry.pinned_hint = is_pinned;
                    try {
                        h->hot_cache.emplace(record_id, entry);
                    } catch (...) {
                        nexus::io::aligned_free_page(replacement);
                        return nullptr;
                    }
                    sl.buf = replacement;
                    // Clear ring slot ownership since HotEntry now owns hbuf.
                    sl.state = NexusLayerStreamer::SlotState::Empty;
                    sl.last_error = NEXUS_LAYER_OK;
                    sl.record_id = 0ull;
                    sl.record_index = std::numeric_limits<uint32_t>::max();
                    sl.is_prefetch = false;
                    sl.last_access_seq = h->access_seq++;
                    h->update_ram_locked(h->hot_bytes_used + h->ring_slot_bytes);
                    return hbuf;
                }
            }
        }

        // Heterogeneous tight-budget fallback (only when raw_bytes fits but ring_slot_bytes does not).
        if (!h->evict_hot_for_locked(desc.raw_bytes, is_pinned)) {
            return nullptr;
        }
        auto* hbuf = static_cast<uint8_t*>(nexus::io::aligned_alloc_page(static_cast<size_t>(desc.raw_bytes), 64u));
        if (!hbuf) return nullptr;
        std::memcpy(hbuf, sl.buf, static_cast<size_t>(desc.raw_bytes));

        NexusLayerStreamer::HotEntry entry{};
        entry.buf = hbuf;
        entry.record_id = record_id;
        entry.record_index = rec_idx;
        entry.raw_bytes = desc.raw_bytes;
        entry.alloc_bytes = desc.raw_bytes;
        entry.dtype_tag = desc.dtype_tag;
        entry.rows = desc.rows;
        entry.cols = desc.cols;
        entry.refcount = 1u;
        entry.last_access_seq = h->access_seq++;
        entry.pinned_hint = is_pinned;
        try {
            h->hot_cache.emplace(record_id, entry);
        } catch (...) {
            nexus::io::aligned_free_page(hbuf);
            return nullptr;
        }
        h->update_ram_locked(h->hot_bytes_used + desc.raw_bytes);
        sl.is_prefetch = false;
        sl.last_access_seq = h->access_seq++;
        return hbuf;
    };

    int slot_idx = -1;

    {
        std::unique_lock<std::mutex> lk(h->state_mtx);
        while (true) {
            if (h->closing) return NEXUS_LAYER_ERR_INVALID_ARG;

            // 1. Hot cache hit.
            auto hit = h->hot_cache.find(record_id);
            if (hit != h->hot_cache.end()) {
                hit->second.refcount += 1u;
                hit->second.last_access_seq = h->access_seq++;
                h->stats.hot_hits += 1ull;
                h->stats.raw_bytes_served += desc.raw_bytes;
                fill_meta(hit->second.buf);
                return NEXUS_LAYER_OK;
            }

            // 2. Ring slot hit (ready or in-flight prefetch).
            slot_idx = h->find_slot_by_id_locked(record_id);
            if (slot_idx >= 0) {
                NexusLayerStreamer::RingSlot& sl = h->slots[slot_idx];
                if (sl.state == NexusLayerStreamer::SlotState::Ready) {
                    sl.last_access_seq = h->access_seq++;
                    if (const void* promoted = try_promote_locked(slot_idx)) {
                        h->stats.prefetch_hits += 1ull;
                        h->stats.raw_bytes_served += desc.raw_bytes;
                        fill_meta(promoted);
                        return NEXUS_LAYER_OK;
                    }
                    sl.refcount += 1u;
                    sl.is_prefetch = false;
                    h->stats.prefetch_hits += 1ull;
                    h->stats.raw_bytes_served += desc.raw_bytes;
                    fill_meta((desc.raw_bytes == 0ull) ? static_cast<const void*>("") : sl.buf);
                    return NEXUS_LAYER_OK;
                }
                if (sl.state == NexusLayerStreamer::SlotState::Loading) {
                    sl.waiters += 1u;
                    h->cv.wait(lk, [&]() {
                        return h->closing ||
                               sl.record_id != record_id ||
                               sl.state != NexusLayerStreamer::SlotState::Loading;
                    });
                    if (sl.waiters > 0u) sl.waiters -= 1u;
                    if (h->closing) return NEXUS_LAYER_ERR_INVALID_ARG;
                    if (sl.record_id == record_id && sl.state == NexusLayerStreamer::SlotState::Error) {
                        const int32_t err_rc = sl.last_error;
                        if (sl.waiters == 0u) {
                            sl.state = NexusLayerStreamer::SlotState::Empty;
                            sl.last_error = NEXUS_LAYER_OK;
                            sl.record_id = 0ull;
                            sl.record_index = std::numeric_limits<uint32_t>::max();
                            sl.is_prefetch = false;
                            h->cv.notify_all();
                        }
                        return err_rc;
                    }
                    continue;
                }
                if (sl.state == NexusLayerStreamer::SlotState::Error) {
                    const int32_t err_rc = sl.last_error;
                    if (sl.waiters == 0u) {
                        sl.state = NexusLayerStreamer::SlotState::Empty;
                        sl.last_error = NEXUS_LAYER_OK;
                        sl.record_id = 0ull;
                        sl.record_index = std::numeric_limits<uint32_t>::max();
                        sl.is_prefetch = false;
                        h->cv.notify_all();
                    }
                    return err_rc;
                }
            }

            // 3. Cold fault: remove any queued duplicate and reserve an unpinned ring slot.
            h->remove_from_prefetch_queue_locked(record_id, rec_idx);
            slot_idx = h->pick_victim_slot_locked();
            if (slot_idx < 0) {
                bool any_loading = false;
                for (const auto& s_item : h->slots) {
                    if (s_item.state == NexusLayerStreamer::SlotState::Loading && s_item.refcount == 0u) {
                        any_loading = true;
                        break;
                    }
                }
                if (any_loading) {
                    h->cv.wait(lk, [&]() {
                        if (h->closing) return true;
                        if (h->hot_cache.find(record_id) != h->hot_cache.end()) return true;
                        if (h->find_slot_by_id_locked(record_id) >= 0) return true;
                        if (h->pick_victim_slot_locked() >= 0) return true;
                        for (const auto& s_item : h->slots) {
                            if (s_item.state == NexusLayerStreamer::SlotState::Loading && s_item.refcount == 0u) {
                                return false;
                            }
                        }
                        return true;
                    });
                    continue;
                }
                return NEXUS_LAYER_ERR_OOM_BUDGET;
            }
            NexusLayerStreamer::RingSlot& sl = h->slots[slot_idx];
            sl.record_id = record_id;
            sl.record_index = rec_idx;
            sl.raw_bytes = desc.raw_bytes;
            sl.dtype_tag = desc.dtype_tag;
            sl.rows = desc.rows;
            sl.cols = desc.cols;
            sl.state = NexusLayerStreamer::SlotState::Loading;
            sl.last_error = NEXUS_LAYER_OK;
            sl.refcount = 0u;
            sl.is_prefetch = false;
            sl.last_access_seq = h->access_seq++;
            break;
        }
    }

    double io_ms = 0.0;
    double dec_ms = 0.0;
    uint64_t bytes_read = 0ull;
    uint64_t crc_checks = 0ull;
    uint64_t crc_errors = 0ull;
    const int32_t rc = h->load_record_into_slot(
        slot_idx, rec_idx, io_ms, dec_ms, bytes_read, crc_checks, crc_errors);

    std::lock_guard<std::mutex> lk(h->state_mtx);
    h->stats.io_wait_ms += io_ms;
    h->stats.nxar_decode_ms += dec_ms;
    h->stats.disk_bytes_read += bytes_read;
    h->stats.crc_checks += crc_checks;
    h->stats.crc_errors += crc_errors;

    NexusLayerStreamer::RingSlot& sl = h->slots[slot_idx];
    if (rc != NEXUS_LAYER_OK) {
        if (sl.waiters > 0u) {
            sl.state = NexusLayerStreamer::SlotState::Error;
            sl.last_error = rc;
        } else {
            sl.state = NexusLayerStreamer::SlotState::Empty;
            sl.last_error = NEXUS_LAYER_OK;
            sl.record_id = 0ull;
            sl.record_index = std::numeric_limits<uint32_t>::max();
            sl.is_prefetch = false;
        }
        h->cv.notify_all();
        return rc;
    }

    sl.state = NexusLayerStreamer::SlotState::Ready;
    sl.last_error = NEXUS_LAYER_OK;
    sl.last_access_seq = h->access_seq++;
    h->stats.cold_faults += 1ull;
    h->stats.raw_bytes_served += desc.raw_bytes;

    if (const void* promoted = try_promote_locked(slot_idx)) {
        fill_meta(promoted);
        h->cv.notify_all();
        return NEXUS_LAYER_OK;
    }

    sl.refcount += 1u;
    fill_meta((desc.raw_bytes == 0ull) ? static_cast<const void*>("") : sl.buf);
    h->cv.notify_all();
    return NEXUS_LAYER_OK;
}

NEXUS_API int32_t nexus_layer_streamer_acquire_ptr(
    NexusLayerStreamer* h,
    uint64_t record_id,
    const uint8_t** out_ptr,
    uint64_t* out_bytes,
    int32_t* out_dtype
) {
    if (!h || !out_ptr) return NEXUS_LAYER_ERR_INVALID_ARG;
    const void* raw_p = nullptr;
    uint64_t raw_b = 0ull;
    uint32_t dtype_u = 0u;
    const int32_t rc = nexus_layer_streamer_acquire(h, record_id, &raw_p, &raw_b, &dtype_u, nullptr, nullptr);
    if (rc != NEXUS_LAYER_OK) {
        *out_ptr = nullptr;
        if (out_bytes) *out_bytes = 0ull;
        if (out_dtype) *out_dtype = 0;
        return rc;
    }
    *out_ptr = static_cast<const uint8_t*>(raw_p);
    if (out_bytes) *out_bytes = raw_b;
    if (out_dtype) *out_dtype = static_cast<int32_t>(dtype_u);
    return NEXUS_LAYER_OK;
}

NEXUS_API int32_t nexus_layer_streamer_release(NexusLayerStreamer* h, uint64_t record_id) {
    if (!h) return NEXUS_LAYER_ERR_INVALID_ARG;
    if (h->id_to_index.find(record_id) == h->id_to_index.end()) return NEXUS_LAYER_ERR_NOT_FOUND;

    std::lock_guard<std::mutex> lk(h->state_mtx);
    auto hit = h->hot_cache.find(record_id);
    if (hit != h->hot_cache.end() && hit->second.refcount > 0u) {
        hit->second.refcount -= 1u;
        h->cv.notify_all();
        return NEXUS_LAYER_OK;
    }
    const int slot_idx = h->find_slot_by_id_locked(record_id);
    if (slot_idx >= 0 && h->slots[slot_idx].refcount > 0u) {
        h->slots[slot_idx].refcount -= 1u;
        h->cv.notify_all();
        return NEXUS_LAYER_OK;
    }
    return NEXUS_LAYER_ERR_INVALID_ARG;
}

NEXUS_API int32_t nexus_layer_streamer_record_count(const NexusLayerStreamer* h) {
    if (!h) return NEXUS_LAYER_ERR_INVALID_ARG;
    return static_cast<int32_t>(h->records.size());
}

NEXUS_API int32_t nexus_layer_streamer_get_record_desc(
    const NexusLayerStreamer* h,
    uint32_t index,
    NexusLayerRecordDesc* out_desc
) {
    if (!h || !out_desc) return NEXUS_LAYER_ERR_INVALID_ARG;
    if (index >= static_cast<uint32_t>(h->records.size())) return NEXUS_LAYER_ERR_NOT_FOUND;
    *out_desc = h->records[index];
    return NEXUS_LAYER_OK;
}

NEXUS_API void nexus_layer_streamer_stats(
    const NexusLayerStreamer* h,
    NexusLayerStreamerStats* out_stats
) {
    if (!h || !out_stats) return;
    std::lock_guard<std::mutex> lk(h->state_mtx);
    *out_stats = h->stats;
}

NEXUS_API void nexus_layer_streamer_close(NexusLayerStreamer* h) {
    if (!h) return;
    h->stop_and_free();
    delete h;
}
