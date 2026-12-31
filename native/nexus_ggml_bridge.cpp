/*
 * NEXUS v33.0 NOVA ggml Tensor Compute Bridge, Async State Vault & Speculative Auto-Gate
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

#if defined(__AVX2__)
  #define NEXUS_BRIDGE_AVX2 1
  #include <immintrin.h>
  #if defined(__F16C__) || (defined(_MSC_VER) && !defined(__clang__))
    #define NEXUS_BRIDGE_F16C 1
  #else
    #define NEXUS_BRIDGE_F16C 0
  #endif
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
  #define NEXUS_BRIDGE_NEON 1
  #include <arm_neon.h>
  #if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
    #define NEXUS_BRIDGE_NEON_FP16 1
  #else
    #define NEXUS_BRIDGE_NEON_FP16 0
  #endif
#endif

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

inline uint32_t ggml_type_k_align(int32_t ggml_w_type) noexcept {
    switch (ggml_w_type) {
        case NEXUS_GGML_TYPE_F32:
        case NEXUS_GGML_TYPE_F16:
        case NEXUS_GGML_TYPE_BF16:
            return 1u;
        case NEXUS_GGML_TYPE_Q4_0:
        case NEXUS_GGML_TYPE_Q4_0_4X4:
        case NEXUS_GGML_TYPE_Q8_0:
        case NEXUS_GGML_TYPE_IQ4_NL:
        case NEXUS_GGML_TYPE_NXQ4_H:
        case NEXUS_GGML_TYPE_NXQ2_H:
        case NEXUS_GGML_TYPE_NXQ2_E8:
            return 32u;
        case NEXUS_QTYPE_Q2_K:
        case NEXUS_QTYPE_Q3_K:
        case NEXUS_GGML_TYPE_Q4_K:
        case NEXUS_GGML_TYPE_Q5_K:
        case NEXUS_GGML_TYPE_Q6_K:
        case NEXUS_GGML_TYPE_IQ2_XXS:
        case NEXUS_GGML_TYPE_IQ2_XS:
        case NEXUS_GGML_TYPE_IQ1_S:
        case NEXUS_GGML_TYPE_IQ3_S:
        case NEXUS_GGML_TYPE_IQ2_S:
        case NEXUS_GGML_TYPE_IQ4_XS:
            return 256u;
        default:
            return 0u;
    }
}

inline float bridge_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline float bridge_f16_to_f32_scalar(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant       = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e32 = 113u; // 127 - 14
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e32;
            }
            mant &= 0x03FFu;
            bits = sign | (e32 << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float bridge_f16_to_f32(uint16_t h) noexcept {
#if defined(NEXUS_BRIDGE_AVX2) && NEXUS_BRIDGE_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#elif defined(NEXUS_BRIDGE_NEON) && NEXUS_BRIDGE_NEON_FP16
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
#else
    return bridge_f16_to_f32_scalar(h);
#endif
}

#if defined(NEXUS_BRIDGE_AVX2)
inline __m256 bridge_fmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

inline __m256 bridge_load_bf16x8_ps(const uint16_t* p) noexcept {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

inline __m256 bridge_load_f16x8_ps(const uint16_t* p) noexcept {
#if NEXUS_BRIDGE_F16C
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
#else
    return _mm256_setr_ps(
        bridge_f16_to_f32_scalar(p[0]), bridge_f16_to_f32_scalar(p[1]),
        bridge_f16_to_f32_scalar(p[2]), bridge_f16_to_f32_scalar(p[3]),
        bridge_f16_to_f32_scalar(p[4]), bridge_f16_to_f32_scalar(p[5]),
        bridge_f16_to_f32_scalar(p[6]), bridge_f16_to_f32_scalar(p[7]));
#endif
}

inline float bridge_hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#elif defined(NEXUS_BRIDGE_NEON)
inline float32x4_t bridge_load_bf16x4_ps(const uint16_t* p) noexcept {
    const uint16x4_t raw = vld1_u16(p);
    return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(raw), 16));
}

inline float32x4_t bridge_load_f16x4_ps(const uint16_t* p) noexcept {
#if NEXUS_BRIDGE_NEON_FP16
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p)));
#else
    alignas(16) const float tmp[4] = {
        bridge_f16_to_f32_scalar(p[0]), bridge_f16_to_f32_scalar(p[1]),
        bridge_f16_to_f32_scalar(p[2]), bridge_f16_to_f32_scalar(p[3])
    };
    return vld1q_f32(tmp);
#endif
}
#endif

void bridge_gemv_raw_bf16_range(
    const uint16_t* __restrict w_bf16,
    uint32_t cols,
    const float* __restrict x_f32,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
#if defined(NEXUS_BRIDGE_AVX2)
    const uint32_t cols8 = cols & ~7u;
    for (; r + 4u <= r_end; r += 4u) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        const uint16_t* w2 = w1 + cols;
        const uint16_t* w3 = w2 + cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (uint32_t c = 0u; c < cols8; c += 8u) {
            const __m256 xv = _mm256_loadu_ps(x_f32 + c);
            a0 = bridge_fmadd_ps(bridge_load_bf16x8_ps(w0 + c), xv, a0);
            a1 = bridge_fmadd_ps(bridge_load_bf16x8_ps(w1 + c), xv, a1);
            a2 = bridge_fmadd_ps(bridge_load_bf16x8_ps(w2 + c), xv, a2);
            a3 = bridge_fmadd_ps(bridge_load_bf16x8_ps(w3 + c), xv, a3);
        }
        float s0 = bridge_hsum256_ps(a0);
        float s1 = bridge_hsum256_ps(a1);
        float s2 = bridge_hsum256_ps(a2);
        float s3 = bridge_hsum256_ps(a3);
        for (uint32_t c = cols8; c < cols; ++c) {
            const float xv = x_f32[c];
            s0 += bridge_bf16_to_f32(w0[c]) * xv;
            s1 += bridge_bf16_to_f32(w1[c]) * xv;
            s2 += bridge_bf16_to_f32(w2[c]) * xv;
            s3 += bridge_bf16_to_f32(w3[c]) * xv;
        }
        y_f32[r + 0u] = s0;
        y_f32[r + 1u] = s1;
        y_f32[r + 2u] = s2;
        y_f32[r + 3u] = s3;
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        __m256 a0 = _mm256_setzero_ps();
        for (uint32_t c = 0u; c < cols8; c += 8u) {
            a0 = bridge_fmadd_ps(bridge_load_bf16x8_ps(w0 + c), _mm256_loadu_ps(x_f32 + c), a0);
        }
        float s0 = bridge_hsum256_ps(a0);
        for (uint32_t c = cols8; c < cols; ++c) {
            s0 += bridge_bf16_to_f32(w0[c]) * x_f32[c];
        }
        y_f32[r] = s0;
    }
#elif defined(NEXUS_BRIDGE_NEON)
    const uint32_t cols4 = cols & ~3u;
    for (; r + 4u <= r_end; r += 4u) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        const uint16_t* w2 = w1 + cols;
        const uint16_t* w3 = w2 + cols;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (uint32_t c = 0u; c < cols4; c += 4u) {
            const float32x4_t xv = vld1q_f32(x_f32 + c);
            a0 = vfmaq_f32(a0, bridge_load_bf16x4_ps(w0 + c), xv);
            a1 = vfmaq_f32(a1, bridge_load_bf16x4_ps(w1 + c), xv);
            a2 = vfmaq_f32(a2, bridge_load_bf16x4_ps(w2 + c), xv);
            a3 = vfmaq_f32(a3, bridge_load_bf16x4_ps(w3 + c), xv);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (uint32_t c = cols4; c < cols; ++c) {
            const float xv = x_f32[c];
            s0 += bridge_bf16_to_f32(w0[c]) * xv;
            s1 += bridge_bf16_to_f32(w1[c]) * xv;
            s2 += bridge_bf16_to_f32(w2[c]) * xv;
            s3 += bridge_bf16_to_f32(w3[c]) * xv;
        }
        y_f32[r + 0u] = s0;
        y_f32[r + 1u] = s1;
        y_f32[r + 2u] = s2;
        y_f32[r + 3u] = s3;
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        for (uint32_t c = 0u; c < cols4; c += 4u) {
            a0 = vfmaq_f32(a0, bridge_load_bf16x4_ps(w0 + c), vld1q_f32(x_f32 + c));
        }
        float s0 = vaddvq_f32(a0);
        for (uint32_t c = cols4; c < cols; ++c) {
            s0 += bridge_bf16_to_f32(w0[c]) * x_f32[c];
        }
        y_f32[r] = s0;
    }
#else
    for (; r + 4u <= r_end; r += 4u) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        const uint16_t* w2 = w1 + cols;
        const uint16_t* w3 = w2 + cols;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            const float xv = x_f32[c];
            s0 += bridge_bf16_to_f32(w0[c]) * xv;
            s1 += bridge_bf16_to_f32(w1[c]) * xv;
            s2 += bridge_bf16_to_f32(w2[c]) * xv;
            s3 += bridge_bf16_to_f32(w3[c]) * xv;
        }
        y_f32[r + 0u] = s0;
        y_f32[r + 1u] = s1;
        y_f32[r + 2u] = s2;
        y_f32[r + 3u] = s3;
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        float s0 = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            s0 += bridge_bf16_to_f32(w0[c]) * x_f32[c];
        }
        y_f32[r] = s0;
    }
#endif
}

void bridge_gemm_raw_bf16_tiled_range(
    const uint16_t* __restrict w_bf16,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict x_f32,
    uint32_t M,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
#if defined(NEXUS_BRIDGE_AVX2)
    const uint32_t cols8 = cols & ~7u;
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t mc = (std::min)(4u, M - m0);
            __m256 a0[4], a1[4];
            for (uint32_t j = 0u; j < mc; ++j) {
                a0[j] = _mm256_setzero_ps();
                a1[j] = _mm256_setzero_ps();
            }
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_bf16x8_ps(w1 + c);
                for (uint32_t j = 0u; j < mc; ++j) {
                    const __m256 xv = _mm256_loadu_ps(x_f32 + static_cast<size_t>(m0 + j) * cols + c);
                    a0[j] = bridge_fmadd_ps(rw0, xv, a0[j]);
                    a1[j] = bridge_fmadd_ps(rw1, xv, a1[j]);
                }
            }
            for (uint32_t j = 0u; j < mc; ++j) {
                float s0 = bridge_hsum256_ps(a0[j]);
                float s1 = bridge_hsum256_ps(a1[j]);
                const float* xm = x_f32 + static_cast<size_t>(m0 + j) * cols;
                for (uint32_t c = cols8; c < cols; ++c) {
                    const float xv = xm[c];
                    s0 += bridge_bf16_to_f32(w0[c]) * xv;
                    s1 += bridge_bf16_to_f32(w1[c]) * xv;
                }
                float* yd = y_f32 + static_cast<size_t>(m0 + j) * rows + r;
                yd[0] = s0;
                yd[1] = s1;
            }
        }
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t mc = (std::min)(4u, M - m0);
            __m256 a0[4];
            for (uint32_t j = 0u; j < mc; ++j) a0[j] = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                for (uint32_t j = 0u; j < mc; ++j) {
                    const __m256 xv = _mm256_loadu_ps(x_f32 + static_cast<size_t>(m0 + j) * cols + c);
                    a0[j] = bridge_fmadd_ps(rw0, xv, a0[j]);
                }
            }
            for (uint32_t j = 0u; j < mc; ++j) {
                float s0 = bridge_hsum256_ps(a0[j]);
                const float* xm = x_f32 + static_cast<size_t>(m0 + j) * cols;
                for (uint32_t c = cols8; c < cols; ++c) {
                    s0 += bridge_bf16_to_f32(w0[c]) * xm[c];
                }
                y_f32[static_cast<size_t>(m0 + j) * rows + r] = s0;
            }
        }
    }
#elif defined(NEXUS_BRIDGE_NEON)
    const uint32_t cols4 = cols & ~3u;
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t mc = (std::min)(4u, M - m0);
            float32x4_t a0[4], a1[4];
            for (uint32_t j = 0u; j < mc; ++j) {
                a0[j] = vdupq_n_f32(0.0f);
                a1[j] = vdupq_n_f32(0.0f);
            }
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_bf16x4_ps(w0 + c);
                const float32x4_t rw1 = bridge_load_bf16x4_ps(w1 + c);
                for (uint32_t j = 0u; j < mc; ++j) {
                    const float32x4_t xv = vld1q_f32(x_f32 + static_cast<size_t>(m0 + j) * cols + c);
                    a0[j] = vfmaq_f32(a0[j], rw0, xv);
                    a1[j] = vfmaq_f32(a1[j], rw1, xv);
                }
            }
            for (uint32_t j = 0u; j < mc; ++j) {
                float s0 = vaddvq_f32(a0[j]);
                float s1 = vaddvq_f32(a1[j]);
                const float* xm = x_f32 + static_cast<size_t>(m0 + j) * cols;
                for (uint32_t c = cols4; c < cols; ++c) {
                    const float xv = xm[c];
                    s0 += bridge_bf16_to_f32(w0[c]) * xv;
                    s1 += bridge_bf16_to_f32(w1[c]) * xv;
                }
                float* yd = y_f32 + static_cast<size_t>(m0 + j) * rows + r;
                yd[0] = s0;
                yd[1] = s1;
            }
        }
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < M; m0 += 4u) {
            const uint32_t mc = (std::min)(4u, M - m0);
            float32x4_t a0[4];
            for (uint32_t j = 0u; j < mc; ++j) a0[j] = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_bf16x4_ps(w0 + c);
                for (uint32_t j = 0u; j < mc; ++j) {
                    const float32x4_t xv = vld1q_f32(x_f32 + static_cast<size_t>(m0 + j) * cols + c);
                    a0[j] = vfmaq_f32(a0[j], rw0, xv);
                }
            }
            for (uint32_t j = 0u; j < mc; ++j) {
                float s0 = vaddvq_f32(a0[j]);
                const float* xm = x_f32 + static_cast<size_t>(m0 + j) * cols;
                for (uint32_t c = cols4; c < cols; ++c) {
                    s0 += bridge_bf16_to_f32(w0[c]) * xm[c];
                }
                y_f32[static_cast<size_t>(m0 + j) * rows + r] = s0;
            }
        }
    }
#else
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        for (uint32_t m = 0u; m < M; ++m) {
            const float* xm = x_f32 + static_cast<size_t>(m) * cols;
            float s0 = 0.0f;
            for (uint32_t c = 0u; c < cols; ++c) {
                s0 += bridge_bf16_to_f32(w0[c]) * xm[c];
            }
            y_f32[static_cast<size_t>(m) * rows + r] = s0;
        }
    }
#endif
}

void bridge_gemm_raw_bf16_mr4_range(
    const uint16_t* __restrict w_bf16,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict x_f32,
    uint32_t M,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint32_t m_full = M & ~3u;
    const uint32_t m_rem = M - m_full;
#if defined(NEXUS_BRIDGE_AVX2)
    const uint32_t cols8 = cols & ~7u;
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_bf16x8_ps(w1 + c);
                const __m256 xv0 = _mm256_loadu_ps(x0 + c);
                a00 = bridge_fmadd_ps(rw0, xv0, a00);
                a10 = bridge_fmadd_ps(rw1, xv0, a10);
                const __m256 xv1 = _mm256_loadu_ps(x1 + c);
                a01 = bridge_fmadd_ps(rw0, xv1, a01);
                a11 = bridge_fmadd_ps(rw1, xv1, a11);
                const __m256 xv2 = _mm256_loadu_ps(x2 + c);
                a02 = bridge_fmadd_ps(rw0, xv2, a02);
                a12 = bridge_fmadd_ps(rw1, xv2, a12);
                const __m256 xv3 = _mm256_loadu_ps(x3 + c);
                a03 = bridge_fmadd_ps(rw0, xv3, a03);
                a13 = bridge_fmadd_ps(rw1, xv3, a13);
            }
            float s00 = bridge_hsum256_ps(a00), s10 = bridge_hsum256_ps(a10);
            float s01 = bridge_hsum256_ps(a01), s11 = bridge_hsum256_ps(a11);
            float s02 = bridge_hsum256_ps(a02), s12 = bridge_hsum256_ps(a12);
            float s03 = bridge_hsum256_ps(a03), s13 = bridge_hsum256_ps(a13);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                const float fw1 = bridge_bf16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c], fx2 = x2[c], fx3 = x3[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
                s02 += fw0 * fx2; s12 += fw1 * fx2;
                s03 += fw0 * fx3; s13 += fw1 * fx3;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            float* y2 = y1 + rows;
            float* y3 = y2 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            y2[0] = s02; y2[1] = s12;
            y3[0] = s03; y3[1] = s13;
        }
        if (m_rem > 0u) {
            __m256 a0[3] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            __m256 a1[3] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_bf16x8_ps(w1 + c);
                for (uint32_t j = 0u; j < m_rem; ++j) {
                    const __m256 xv = _mm256_loadu_ps(x_f32 + static_cast<size_t>(m_full + j) * cols + c);
                    a0[j] = bridge_fmadd_ps(rw0, xv, a0[j]);
                    a1[j] = bridge_fmadd_ps(rw1, xv, a1[j]);
                }
            }
            for (uint32_t j = 0u; j < m_rem; ++j) {
                float s0 = bridge_hsum256_ps(a0[j]);
                float s1 = bridge_hsum256_ps(a1[j]);
                const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
                for (uint32_t c = cols8; c < cols; ++c) {
                    const float xv = xm[c];
                    s0 += bridge_bf16_to_f32(w0[c]) * xv;
                    s1 += bridge_bf16_to_f32(w1[c]) * xv;
                }
                float* yd = y_f32 + static_cast<size_t>(m_full + j) * rows + r;
                yd[0] = s0;
                yd[1] = s1;
            }
        }
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                a0 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), a0);
                a1 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), a1);
                a2 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x2 + c), a2);
                a3 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x3 + c), a3);
            }
            float s0 = bridge_hsum256_ps(a0), s1 = bridge_hsum256_ps(a1);
            float s2 = bridge_hsum256_ps(a2), s3 = bridge_hsum256_ps(a3);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                s0 += fw0 * x0[c];
                s1 += fw0 * x1[c];
                s2 += fw0 * x2[c];
                s3 += fw0 * x3[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s0;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s1;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s2;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s3;
        }
        if (m_rem > 0u) {
            __m256 a0[3] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                for (uint32_t j = 0u; j < m_rem; ++j) {
                    const __m256 xv = _mm256_loadu_ps(x_f32 + static_cast<size_t>(m_full + j) * cols + c);
                    a0[j] = bridge_fmadd_ps(rw0, xv, a0[j]);
                }
            }
            for (uint32_t j = 0u; j < m_rem; ++j) {
                float s0 = bridge_hsum256_ps(a0[j]);
                const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
                for (uint32_t c = cols8; c < cols; ++c) {
                    s0 += bridge_bf16_to_f32(w0[c]) * xm[c];
                }
                y_f32[static_cast<size_t>(m_full + j) * rows + r] = s0;
            }
        }
    }
#elif defined(NEXUS_BRIDGE_NEON)
    const uint32_t cols4 = cols & ~3u;
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
            float32x4_t a02 = vdupq_n_f32(0.0f), a03 = vdupq_n_f32(0.0f);
            float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
            float32x4_t a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_bf16x4_ps(w0 + c);
                const float32x4_t rw1 = bridge_load_bf16x4_ps(w1 + c);
                const float32x4_t xv0 = vld1q_f32(x0 + c);
                a00 = vfmaq_f32(a00, rw0, xv0);
                a10 = vfmaq_f32(a10, rw1, xv0);
                const float32x4_t xv1 = vld1q_f32(x1 + c);
                a01 = vfmaq_f32(a01, rw0, xv1);
                a11 = vfmaq_f32(a11, rw1, xv1);
                const float32x4_t xv2 = vld1q_f32(x2 + c);
                a02 = vfmaq_f32(a02, rw0, xv2);
                a12 = vfmaq_f32(a12, rw1, xv2);
                const float32x4_t xv3 = vld1q_f32(x3 + c);
                a03 = vfmaq_f32(a03, rw0, xv3);
                a13 = vfmaq_f32(a13, rw1, xv3);
            }
            float s00 = vaddvq_f32(a00), s10 = vaddvq_f32(a10);
            float s01 = vaddvq_f32(a01), s11 = vaddvq_f32(a11);
            float s02 = vaddvq_f32(a02), s12 = vaddvq_f32(a12);
            float s03 = vaddvq_f32(a03), s13 = vaddvq_f32(a13);
            for (uint32_t c = cols4; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                const float fw1 = bridge_bf16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c], fx2 = x2[c], fx3 = x3[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
                s02 += fw0 * fx2; s12 += fw1 * fx2;
                s03 += fw0 * fx3; s13 += fw1 * fx3;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            float* y2 = y1 + rows;
            float* y3 = y2 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            y2[0] = s02; y2[1] = s12;
            y3[0] = s03; y3[1] = s13;
        }
        if (m_rem > 0u) {
            float32x4_t a0[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t a1[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_bf16x4_ps(w0 + c);
                const float32x4_t rw1 = bridge_load_bf16x4_ps(w1 + c);
                for (uint32_t j = 0u; j < m_rem; ++j) {
                    const float32x4_t xv = vld1q_f32(x_f32 + static_cast<size_t>(m_full + j) * cols + c);
                    a0[j] = vfmaq_f32(a0[j], rw0, xv);
                    a1[j] = vfmaq_f32(a1[j], rw1, xv);
                }
            }
            for (uint32_t j = 0u; j < m_rem; ++j) {
                float s0 = vaddvq_f32(a0[j]);
                float s1 = vaddvq_f32(a1[j]);
                const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
                for (uint32_t c = cols4; c < cols; ++c) {
                    const float xv = xm[c];
                    s0 += bridge_bf16_to_f32(w0[c]) * xv;
                    s1 += bridge_bf16_to_f32(w1[c]) * xv;
                }
                float* yd = y_f32 + static_cast<size_t>(m_full + j) * rows + r;
                yd[0] = s0;
                yd[1] = s1;
            }
        }
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_bf16x4_ps(w0 + c);
                a0 = vfmaq_f32(a0, rw0, vld1q_f32(x0 + c));
                a1 = vfmaq_f32(a1, rw0, vld1q_f32(x1 + c));
                a2 = vfmaq_f32(a2, rw0, vld1q_f32(x2 + c));
                a3 = vfmaq_f32(a3, rw0, vld1q_f32(x3 + c));
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1);
            float s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (uint32_t c = cols4; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                s0 += fw0 * x0[c];
                s1 += fw0 * x1[c];
                s2 += fw0 * x2[c];
                s3 += fw0 * x3[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s0;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s1;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s2;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s3;
        }
        if (m_rem > 0u) {
            float32x4_t a0[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_bf16x4_ps(w0 + c);
                for (uint32_t j = 0u; j < m_rem; ++j) {
                    const float32x4_t xv = vld1q_f32(x_f32 + static_cast<size_t>(m_full + j) * cols + c);
                    a0[j] = vfmaq_f32(a0[j], rw0, xv);
                }
            }
            for (uint32_t j = 0u; j < m_rem; ++j) {
                float s0 = vaddvq_f32(a0[j]);
                const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
                for (uint32_t c = cols4; c < cols; ++c) {
                    s0 += bridge_bf16_to_f32(w0[c]) * xm[c];
                }
                y_f32[static_cast<size_t>(m_full + j) * rows + r] = s0;
            }
        }
    }
#else
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                s0 += fw0 * x0[c];
                s1 += fw0 * x1[c];
                s2 += fw0 * x2[c];
                s3 += fw0 * x3[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s0;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s1;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s2;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s3;
        }
        for (uint32_t j = 0u; j < m_rem; ++j) {
            const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
            float s0 = 0.0f;
            for (uint32_t c = 0u; c < cols; ++c) {
                s0 += bridge_bf16_to_f32(w0[c]) * xm[c];
            }
            y_f32[static_cast<size_t>(m_full + j) * rows + r] = s0;
        }
    }
#endif
}

#if defined(NEXUS_BRIDGE_AVX2) && (defined(__FMA__) || defined(_MSC_VER))
void bridge_gemm_raw_bf16_mr8_range(
    const uint16_t* __restrict w_bf16,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict x_f32,
    uint32_t M,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint32_t cols8 = cols & ~7u;
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        uint32_t m0 = 0u;
        for (; m0 + 8u <= M; m0 += 8u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            const float* x4 = x3 + cols;
            const float* x5 = x4 + cols;
            const float* x6 = x5 + cols;
            const float* x7 = x6 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
            __m256 acc04 = _mm256_setzero_ps(), acc05 = _mm256_setzero_ps();
            __m256 acc06 = _mm256_setzero_ps(), acc07 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
            __m256 acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
            __m256 acc14 = _mm256_setzero_ps(), acc15 = _mm256_setzero_ps();
            __m256 acc16 = _mm256_setzero_ps(), acc17 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                {
                    const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                    acc00 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), acc00);
                    acc01 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), acc01);
                    acc02 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x2 + c), acc02);
                    acc03 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x3 + c), acc03);
                    acc04 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x4 + c), acc04);
                    acc05 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x5 + c), acc05);
                    acc06 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x6 + c), acc06);
                    acc07 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x7 + c), acc07);
                }
                {
                    const __m256 rw1 = bridge_load_bf16x8_ps(w1 + c);
                    acc10 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x0 + c), acc10);
                    acc11 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x1 + c), acc11);
                    acc12 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x2 + c), acc12);
                    acc13 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x3 + c), acc13);
                    acc14 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x4 + c), acc14);
                    acc15 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x5 + c), acc15);
                    acc16 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x6 + c), acc16);
                    acc17 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x7 + c), acc17);
                }
            }
            float s00 = bridge_hsum256_ps(acc00), s10 = bridge_hsum256_ps(acc10);
            float s01 = bridge_hsum256_ps(acc01), s11 = bridge_hsum256_ps(acc11);
            float s02 = bridge_hsum256_ps(acc02), s12 = bridge_hsum256_ps(acc12);
            float s03 = bridge_hsum256_ps(acc03), s13 = bridge_hsum256_ps(acc13);
            float s04 = bridge_hsum256_ps(acc04), s14 = bridge_hsum256_ps(acc14);
            float s05 = bridge_hsum256_ps(acc05), s15 = bridge_hsum256_ps(acc15);
            float s06 = bridge_hsum256_ps(acc06), s16 = bridge_hsum256_ps(acc16);
            float s07 = bridge_hsum256_ps(acc07), s17 = bridge_hsum256_ps(acc17);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                const float fw1 = bridge_bf16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c], fx2 = x2[c], fx3 = x3[c];
                const float fx4 = x4[c], fx5 = x5[c], fx6 = x6[c], fx7 = x7[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
                s02 += fw0 * fx2; s12 += fw1 * fx2;
                s03 += fw0 * fx3; s13 += fw1 * fx3;
                s04 += fw0 * fx4; s14 += fw1 * fx4;
                s05 += fw0 * fx5; s15 += fw1 * fx5;
                s06 += fw0 * fx6; s16 += fw1 * fx6;
                s07 += fw0 * fx7; s17 += fw1 * fx7;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            float* y2 = y1 + rows;
            float* y3 = y2 + rows;
            float* y4 = y3 + rows;
            float* y5 = y4 + rows;
            float* y6 = y5 + rows;
            float* y7 = y6 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            y2[0] = s02; y2[1] = s12;
            y3[0] = s03; y3[1] = s13;
            y4[0] = s04; y4[1] = s14;
            y5[0] = s05; y5[1] = s15;
            y6[0] = s06; y6[1] = s16;
            y7[0] = s07; y7[1] = s17;
        }
        if (m0 + 4u <= M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
            __m256 acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_bf16x8_ps(w1 + c);
                const __m256 xv0 = _mm256_loadu_ps(x0 + c);
                acc00 = bridge_fmadd_ps(rw0, xv0, acc00);
                acc10 = bridge_fmadd_ps(rw1, xv0, acc10);
                const __m256 xv1 = _mm256_loadu_ps(x1 + c);
                acc01 = bridge_fmadd_ps(rw0, xv1, acc01);
                acc11 = bridge_fmadd_ps(rw1, xv1, acc11);
                const __m256 xv2 = _mm256_loadu_ps(x2 + c);
                acc02 = bridge_fmadd_ps(rw0, xv2, acc02);
                acc12 = bridge_fmadd_ps(rw1, xv2, acc12);
                const __m256 xv3 = _mm256_loadu_ps(x3 + c);
                acc03 = bridge_fmadd_ps(rw0, xv3, acc03);
                acc13 = bridge_fmadd_ps(rw1, xv3, acc13);
            }
            float s00 = bridge_hsum256_ps(acc00), s10 = bridge_hsum256_ps(acc10);
            float s01 = bridge_hsum256_ps(acc01), s11 = bridge_hsum256_ps(acc11);
            float s02 = bridge_hsum256_ps(acc02), s12 = bridge_hsum256_ps(acc12);
            float s03 = bridge_hsum256_ps(acc03), s13 = bridge_hsum256_ps(acc13);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                const float fw1 = bridge_bf16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c], fx2 = x2[c], fx3 = x3[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
                s02 += fw0 * fx2; s12 += fw1 * fx2;
                s03 += fw0 * fx3; s13 += fw1 * fx3;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            float* y2 = y1 + rows;
            float* y3 = y2 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            y2[0] = s02; y2[1] = s12;
            y3[0] = s03; y3[1] = s13;
            m0 += 4u;
        }
        if (m0 + 2u <= M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_bf16x8_ps(w1 + c);
                const __m256 xv0 = _mm256_loadu_ps(x0 + c);
                acc00 = bridge_fmadd_ps(rw0, xv0, acc00);
                acc10 = bridge_fmadd_ps(rw1, xv0, acc10);
                const __m256 xv1 = _mm256_loadu_ps(x1 + c);
                acc01 = bridge_fmadd_ps(rw0, xv1, acc01);
                acc11 = bridge_fmadd_ps(rw1, xv1, acc11);
            }
            float s00 = bridge_hsum256_ps(acc00), s10 = bridge_hsum256_ps(acc10);
            float s01 = bridge_hsum256_ps(acc01), s11 = bridge_hsum256_ps(acc11);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                const float fw1 = bridge_bf16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            m0 += 2u;
        }
        if (m0 < M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0) * cols;
            __m256 acc00 = _mm256_setzero_ps(), acc10 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 xv0 = _mm256_loadu_ps(x0 + c);
                acc00 = bridge_fmadd_ps(bridge_load_bf16x8_ps(w0 + c), xv0, acc00);
                acc10 = bridge_fmadd_ps(bridge_load_bf16x8_ps(w1 + c), xv0, acc10);
            }
            float s00 = bridge_hsum256_ps(acc00), s10 = bridge_hsum256_ps(acc10);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fx0 = x0[c];
                s00 += bridge_bf16_to_f32(w0[c]) * fx0;
                s10 += bridge_bf16_to_f32(w1[c]) * fx0;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0) * rows + r;
            y0[0] = s00; y0[1] = s10;
        }
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_bf16 + static_cast<size_t>(r) * cols;
        uint32_t m0 = 0u;
        for (; m0 + 8u <= M; m0 += 8u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            const float* x4 = x3 + cols;
            const float* x5 = x4 + cols;
            const float* x6 = x5 + cols;
            const float* x7 = x6 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
            __m256 acc04 = _mm256_setzero_ps(), acc05 = _mm256_setzero_ps();
            __m256 acc06 = _mm256_setzero_ps(), acc07 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                acc00 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), acc00);
                acc01 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), acc01);
                acc02 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x2 + c), acc02);
                acc03 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x3 + c), acc03);
                acc04 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x4 + c), acc04);
                acc05 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x5 + c), acc05);
                acc06 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x6 + c), acc06);
                acc07 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x7 + c), acc07);
            }
            float s00 = bridge_hsum256_ps(acc00), s01 = bridge_hsum256_ps(acc01);
            float s02 = bridge_hsum256_ps(acc02), s03 = bridge_hsum256_ps(acc03);
            float s04 = bridge_hsum256_ps(acc04), s05 = bridge_hsum256_ps(acc05);
            float s06 = bridge_hsum256_ps(acc06), s07 = bridge_hsum256_ps(acc07);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                s00 += fw0 * x0[c]; s01 += fw0 * x1[c];
                s02 += fw0 * x2[c]; s03 += fw0 * x3[c];
                s04 += fw0 * x4[c]; s05 += fw0 * x5[c];
                s06 += fw0 * x6[c]; s07 += fw0 * x7[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s00;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s01;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s02;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s03;
            y_f32[static_cast<size_t>(m0 + 4u) * rows + r] = s04;
            y_f32[static_cast<size_t>(m0 + 5u) * rows + r] = s05;
            y_f32[static_cast<size_t>(m0 + 6u) * rows + r] = s06;
            y_f32[static_cast<size_t>(m0 + 7u) * rows + r] = s07;
        }
        if (m0 + 4u <= M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                acc00 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), acc00);
                acc01 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), acc01);
                acc02 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x2 + c), acc02);
                acc03 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x3 + c), acc03);
            }
            float s00 = bridge_hsum256_ps(acc00), s01 = bridge_hsum256_ps(acc01);
            float s02 = bridge_hsum256_ps(acc02), s03 = bridge_hsum256_ps(acc03);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                s00 += fw0 * x0[c]; s01 += fw0 * x1[c];
                s02 += fw0 * x2[c]; s03 += fw0 * x3[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s00;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s01;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s02;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s03;
            m0 += 4u;
        }
        if (m0 + 2u <= M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_bf16x8_ps(w0 + c);
                acc00 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), acc00);
                acc01 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), acc01);
            }
            float s00 = bridge_hsum256_ps(acc00), s01 = bridge_hsum256_ps(acc01);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_bf16_to_f32(w0[c]);
                s00 += fw0 * x0[c]; s01 += fw0 * x1[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s00;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s01;
            m0 += 2u;
        }
        if (m0 < M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0) * cols;
            __m256 acc00 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                acc00 = bridge_fmadd_ps(bridge_load_bf16x8_ps(w0 + c), _mm256_loadu_ps(x0 + c), acc00);
            }
            float s00 = bridge_hsum256_ps(acc00);
            for (uint32_t c = cols8; c < cols; ++c) {
                s00 += bridge_bf16_to_f32(w0[c]) * x0[c];
            }
            y_f32[static_cast<size_t>(m0) * rows + r] = s00;
        }
    }
}
#endif

int32_t bridge_gemm_raw_bf16_f32(
    const uint16_t* w_bf16,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) noexcept {
    if (!w_bf16 || !x_f32 || !y_f32 || rows == 0u || cols == 0u || M == 0u) {
        return -1;
    }
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint64_t work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const bool use_par = (work >= 65536ull && pool.num_threads() > 1);
    if (M == 1u) {
        if (use_par) {
            pool.parallel_for_decode_steal_min(rows, 16u, 4u,
                [w_bf16, cols, x_f32, y_f32](uint32_t r_beg, uint32_t r_end) noexcept {
                    bridge_gemv_raw_bf16_range(w_bf16, cols, x_f32, y_f32, r_beg, r_end);
                });
        } else {
            bridge_gemv_raw_bf16_range(w_bf16, cols, x_f32, y_f32, 0u, rows);
        }
        return 0;
    }
#if defined(NEXUS_BRIDGE_AVX2) && (defined(__FMA__) || defined(_MSC_VER))
    if (M >= 8u) {
        if (use_par) {
            pool.parallel_for_steal_min(rows, 16u, 4u,
                [w_bf16, rows, cols, x_f32, M, y_f32](uint32_t r_beg, uint32_t r_end) noexcept {
                    bridge_gemm_raw_bf16_mr8_range(w_bf16, rows, cols, x_f32, M, y_f32, r_beg, r_end);
                });
        } else {
            bridge_gemm_raw_bf16_mr8_range(w_bf16, rows, cols, x_f32, M, y_f32, 0u, rows);
        }
        return 0;
    }
#endif
    if (M >= 4u) {
        if (use_par) {
            pool.parallel_for_steal_min(rows, 16u, 4u,
                [w_bf16, rows, cols, x_f32, M, y_f32](uint32_t r_beg, uint32_t r_end) noexcept {
                    bridge_gemm_raw_bf16_mr4_range(w_bf16, rows, cols, x_f32, M, y_f32, r_beg, r_end);
                });
        } else {
            bridge_gemm_raw_bf16_mr4_range(w_bf16, rows, cols, x_f32, M, y_f32, 0u, rows);
        }
        return 0;
    }
    if (use_par) {
        pool.parallel_for_steal_min(rows, 16u, 4u,
            [w_bf16, rows, cols, x_f32, M, y_f32](uint32_t r_beg, uint32_t r_end) noexcept {
                bridge_gemm_raw_bf16_tiled_range(w_bf16, rows, cols, x_f32, M, y_f32, r_beg, r_end);
            });
    } else {
        bridge_gemm_raw_bf16_tiled_range(w_bf16, rows, cols, x_f32, M, y_f32, 0u, rows);
    }
    return 0;
}

void bridge_gemv_raw_f16_range(
    const uint16_t* __restrict w_f16,
    uint32_t cols,
    const float* __restrict x_f32,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    uint32_t r = r_beg;
#if defined(NEXUS_BRIDGE_AVX2)
    const uint32_t cols8 = cols & ~7u;
    for (; r + 4u <= r_end; r += 4u) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        const uint16_t* w2 = w1 + cols;
        const uint16_t* w3 = w2 + cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        for (uint32_t c = 0u; c < cols8; c += 8u) {
            const __m256 xv = _mm256_loadu_ps(x_f32 + c);
            a0 = bridge_fmadd_ps(bridge_load_f16x8_ps(w0 + c), xv, a0);
            a1 = bridge_fmadd_ps(bridge_load_f16x8_ps(w1 + c), xv, a1);
            a2 = bridge_fmadd_ps(bridge_load_f16x8_ps(w2 + c), xv, a2);
            a3 = bridge_fmadd_ps(bridge_load_f16x8_ps(w3 + c), xv, a3);
        }
        float s0 = bridge_hsum256_ps(a0);
        float s1 = bridge_hsum256_ps(a1);
        float s2 = bridge_hsum256_ps(a2);
        float s3 = bridge_hsum256_ps(a3);
        for (uint32_t c = cols8; c < cols; ++c) {
            const float xv = x_f32[c];
            s0 += bridge_f16_to_f32(w0[c]) * xv;
            s1 += bridge_f16_to_f32(w1[c]) * xv;
            s2 += bridge_f16_to_f32(w2[c]) * xv;
            s3 += bridge_f16_to_f32(w3[c]) * xv;
        }
        y_f32[r + 0u] = s0;
        y_f32[r + 1u] = s1;
        y_f32[r + 2u] = s2;
        y_f32[r + 3u] = s3;
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r) * cols;
        __m256 a0 = _mm256_setzero_ps();
        for (uint32_t c = 0u; c < cols8; c += 8u) {
            a0 = bridge_fmadd_ps(bridge_load_f16x8_ps(w0 + c), _mm256_loadu_ps(x_f32 + c), a0);
        }
        float s0 = bridge_hsum256_ps(a0);
        for (uint32_t c = cols8; c < cols; ++c) {
            s0 += bridge_f16_to_f32(w0[c]) * x_f32[c];
        }
        y_f32[r] = s0;
    }
#elif defined(NEXUS_BRIDGE_NEON)
    const uint32_t cols4 = cols & ~3u;
    for (; r + 4u <= r_end; r += 4u) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        const uint16_t* w2 = w1 + cols;
        const uint16_t* w3 = w2 + cols;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        for (uint32_t c = 0u; c < cols4; c += 4u) {
            const float32x4_t xv = vld1q_f32(x_f32 + c);
            a0 = vfmaq_f32(a0, bridge_load_f16x4_ps(w0 + c), xv);
            a1 = vfmaq_f32(a1, bridge_load_f16x4_ps(w1 + c), xv);
            a2 = vfmaq_f32(a2, bridge_load_f16x4_ps(w2 + c), xv);
            a3 = vfmaq_f32(a3, bridge_load_f16x4_ps(w3 + c), xv);
        }
        float s0 = vaddvq_f32(a0);
        float s1 = vaddvq_f32(a1);
        float s2 = vaddvq_f32(a2);
        float s3 = vaddvq_f32(a3);
        for (uint32_t c = cols4; c < cols; ++c) {
            const float xv = x_f32[c];
            s0 += bridge_f16_to_f32(w0[c]) * xv;
            s1 += bridge_f16_to_f32(w1[c]) * xv;
            s2 += bridge_f16_to_f32(w2[c]) * xv;
            s3 += bridge_f16_to_f32(w3[c]) * xv;
        }
        y_f32[r + 0u] = s0;
        y_f32[r + 1u] = s1;
        y_f32[r + 2u] = s2;
        y_f32[r + 3u] = s3;
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r) * cols;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        for (uint32_t c = 0u; c < cols4; c += 4u) {
            a0 = vfmaq_f32(a0, bridge_load_f16x4_ps(w0 + c), vld1q_f32(x_f32 + c));
        }
        float s0 = vaddvq_f32(a0);
        for (uint32_t c = cols4; c < cols; ++c) {
            s0 += bridge_f16_to_f32(w0[c]) * x_f32[c];
        }
        y_f32[r] = s0;
    }
#else
    for (; r + 4u <= r_end; r += 4u) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        const uint16_t* w2 = w1 + cols;
        const uint16_t* w3 = w2 + cols;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            const float xv = x_f32[c];
            s0 += bridge_f16_to_f32_scalar(w0[c]) * xv;
            s1 += bridge_f16_to_f32_scalar(w1[c]) * xv;
            s2 += bridge_f16_to_f32_scalar(w2[c]) * xv;
            s3 += bridge_f16_to_f32_scalar(w3[c]) * xv;
        }
        y_f32[r + 0u] = s0;
        y_f32[r + 1u] = s1;
        y_f32[r + 2u] = s2;
        y_f32[r + 3u] = s3;
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r) * cols;
        float s0 = 0.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            s0 += bridge_f16_to_f32_scalar(w0[c]) * x_f32[c];
        }
        y_f32[r] = s0;
    }
#endif
}

void bridge_gemm_raw_f16_mr4_range(
    const uint16_t* __restrict w_f16,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict x_f32,
    uint32_t M,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint32_t m_full = M & ~3u;
    const uint32_t m_rem = M - m_full;
#if defined(NEXUS_BRIDGE_AVX2)
    const uint32_t cols8 = cols & ~7u;
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_f16x8_ps(w1 + c);
                const __m256 xv0 = _mm256_loadu_ps(x0 + c);
                a00 = bridge_fmadd_ps(rw0, xv0, a00);
                a10 = bridge_fmadd_ps(rw1, xv0, a10);
                const __m256 xv1 = _mm256_loadu_ps(x1 + c);
                a01 = bridge_fmadd_ps(rw0, xv1, a01);
                a11 = bridge_fmadd_ps(rw1, xv1, a11);
                const __m256 xv2 = _mm256_loadu_ps(x2 + c);
                a02 = bridge_fmadd_ps(rw0, xv2, a02);
                a12 = bridge_fmadd_ps(rw1, xv2, a12);
                const __m256 xv3 = _mm256_loadu_ps(x3 + c);
                a03 = bridge_fmadd_ps(rw0, xv3, a03);
                a13 = bridge_fmadd_ps(rw1, xv3, a13);
            }
            float s00 = bridge_hsum256_ps(a00), s10 = bridge_hsum256_ps(a10);
            float s01 = bridge_hsum256_ps(a01), s11 = bridge_hsum256_ps(a11);
            float s02 = bridge_hsum256_ps(a02), s12 = bridge_hsum256_ps(a12);
            float s03 = bridge_hsum256_ps(a03), s13 = bridge_hsum256_ps(a13);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                const float fw1 = bridge_f16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c], fx2 = x2[c], fx3 = x3[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
                s02 += fw0 * fx2; s12 += fw1 * fx2;
                s03 += fw0 * fx3; s13 += fw1 * fx3;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            float* y2 = y1 + rows;
            float* y3 = y2 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            y2[0] = s02; y2[1] = s12;
            y3[0] = s03; y3[1] = s13;
        }
        if (m_rem > 0u) {
            __m256 a0[3] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            __m256 a1[3] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_f16x8_ps(w1 + c);
                for (uint32_t j = 0u; j < m_rem; ++j) {
                    const __m256 xv = _mm256_loadu_ps(x_f32 + static_cast<size_t>(m_full + j) * cols + c);
                    a0[j] = bridge_fmadd_ps(rw0, xv, a0[j]);
                    a1[j] = bridge_fmadd_ps(rw1, xv, a1[j]);
                }
            }
            for (uint32_t j = 0u; j < m_rem; ++j) {
                float s0 = bridge_hsum256_ps(a0[j]);
                float s1 = bridge_hsum256_ps(a1[j]);
                const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
                for (uint32_t c = cols8; c < cols; ++c) {
                    const float xv = xm[c];
                    s0 += bridge_f16_to_f32(w0[c]) * xv;
                    s1 += bridge_f16_to_f32(w1[c]) * xv;
                }
                float* yd = y_f32 + static_cast<size_t>(m_full + j) * rows + r;
                yd[0] = s0;
                yd[1] = s1;
            }
        }
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                a0 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), a0);
                a1 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), a1);
                a2 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x2 + c), a2);
                a3 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x3 + c), a3);
            }
            float s0 = bridge_hsum256_ps(a0), s1 = bridge_hsum256_ps(a1);
            float s2 = bridge_hsum256_ps(a2), s3 = bridge_hsum256_ps(a3);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                s0 += fw0 * x0[c];
                s1 += fw0 * x1[c];
                s2 += fw0 * x2[c];
                s3 += fw0 * x3[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s0;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s1;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s2;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s3;
        }
        if (m_rem > 0u) {
            __m256 a0[3] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                for (uint32_t j = 0u; j < m_rem; ++j) {
                    const __m256 xv = _mm256_loadu_ps(x_f32 + static_cast<size_t>(m_full + j) * cols + c);
                    a0[j] = bridge_fmadd_ps(rw0, xv, a0[j]);
                }
            }
            for (uint32_t j = 0u; j < m_rem; ++j) {
                float s0 = bridge_hsum256_ps(a0[j]);
                const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
                for (uint32_t c = cols8; c < cols; ++c) {
                    s0 += bridge_f16_to_f32(w0[c]) * xm[c];
                }
                y_f32[static_cast<size_t>(m_full + j) * rows + r] = s0;
            }
        }
    }
#elif defined(NEXUS_BRIDGE_NEON)
    const uint32_t cols4 = cols & ~3u;
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
            float32x4_t a02 = vdupq_n_f32(0.0f), a03 = vdupq_n_f32(0.0f);
            float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
            float32x4_t a12 = vdupq_n_f32(0.0f), a13 = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_f16x4_ps(w0 + c);
                const float32x4_t rw1 = bridge_load_f16x4_ps(w1 + c);
                const float32x4_t xv0 = vld1q_f32(x0 + c);
                a00 = vfmaq_f32(a00, rw0, xv0);
                a10 = vfmaq_f32(a10, rw1, xv0);
                const float32x4_t xv1 = vld1q_f32(x1 + c);
                a01 = vfmaq_f32(a01, rw0, xv1);
                a11 = vfmaq_f32(a11, rw1, xv1);
                const float32x4_t xv2 = vld1q_f32(x2 + c);
                a02 = vfmaq_f32(a02, rw0, xv2);
                a12 = vfmaq_f32(a12, rw1, xv2);
                const float32x4_t xv3 = vld1q_f32(x3 + c);
                a03 = vfmaq_f32(a03, rw0, xv3);
                a13 = vfmaq_f32(a13, rw1, xv3);
            }
            float s00 = vaddvq_f32(a00), s10 = vaddvq_f32(a10);
            float s01 = vaddvq_f32(a01), s11 = vaddvq_f32(a11);
            float s02 = vaddvq_f32(a02), s12 = vaddvq_f32(a12);
            float s03 = vaddvq_f32(a03), s13 = vaddvq_f32(a13);
            for (uint32_t c = cols4; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                const float fw1 = bridge_f16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c], fx2 = x2[c], fx3 = x3[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
                s02 += fw0 * fx2; s12 += fw1 * fx2;
                s03 += fw0 * fx3; s13 += fw1 * fx3;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            float* y2 = y1 + rows;
            float* y3 = y2 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            y2[0] = s02; y2[1] = s12;
            y3[0] = s03; y3[1] = s13;
        }
        if (m_rem > 0u) {
            float32x4_t a0[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            float32x4_t a1[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_f16x4_ps(w0 + c);
                const float32x4_t rw1 = bridge_load_f16x4_ps(w1 + c);
                for (uint32_t j = 0u; j < m_rem; ++j) {
                    const float32x4_t xv = vld1q_f32(x_f32 + static_cast<size_t>(m_full + j) * cols + c);
                    a0[j] = vfmaq_f32(a0[j], rw0, xv);
                    a1[j] = vfmaq_f32(a1[j], rw1, xv);
                }
            }
            for (uint32_t j = 0u; j < m_rem; ++j) {
                float s0 = vaddvq_f32(a0[j]);
                float s1 = vaddvq_f32(a1[j]);
                const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
                for (uint32_t c = cols4; c < cols; ++c) {
                    const float xv = xm[c];
                    s0 += bridge_f16_to_f32(w0[c]) * xv;
                    s1 += bridge_f16_to_f32(w1[c]) * xv;
                }
                float* yd = y_f32 + static_cast<size_t>(m_full + j) * rows + r;
                yd[0] = s0;
                yd[1] = s1;
            }
        }
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_f16x4_ps(w0 + c);
                a0 = vfmaq_f32(a0, rw0, vld1q_f32(x0 + c));
                a1 = vfmaq_f32(a1, rw0, vld1q_f32(x1 + c));
                a2 = vfmaq_f32(a2, rw0, vld1q_f32(x2 + c));
                a3 = vfmaq_f32(a3, rw0, vld1q_f32(x3 + c));
            }
            float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1);
            float s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
            for (uint32_t c = cols4; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                s0 += fw0 * x0[c];
                s1 += fw0 * x1[c];
                s2 += fw0 * x2[c];
                s3 += fw0 * x3[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s0;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s1;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s2;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s3;
        }
        if (m_rem > 0u) {
            float32x4_t a0[3] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
            for (uint32_t c = 0u; c < cols4; c += 4u) {
                const float32x4_t rw0 = bridge_load_f16x4_ps(w0 + c);
                for (uint32_t j = 0u; j < m_rem; ++j) {
                    const float32x4_t xv = vld1q_f32(x_f32 + static_cast<size_t>(m_full + j) * cols + c);
                    a0[j] = vfmaq_f32(a0[j], rw0, xv);
                }
            }
            for (uint32_t j = 0u; j < m_rem; ++j) {
                float s0 = vaddvq_f32(a0[j]);
                const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
                for (uint32_t c = cols4; c < cols; ++c) {
                    s0 += bridge_f16_to_f32(w0[c]) * xm[c];
                }
                y_f32[static_cast<size_t>(m_full + j) * rows + r] = s0;
            }
        }
    }
#else
    for (uint32_t r = r_beg; r < r_end; ++r) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r) * cols;
        for (uint32_t m0 = 0u; m0 < m_full; m0 += 4u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t c = 0u; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32_scalar(w0[c]);
                s0 += fw0 * x0[c];
                s1 += fw0 * x1[c];
                s2 += fw0 * x2[c];
                s3 += fw0 * x3[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s0;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s1;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s2;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s3;
        }
        for (uint32_t j = 0u; j < m_rem; ++j) {
            const float* xm = x_f32 + static_cast<size_t>(m_full + j) * cols;
            float s0 = 0.0f;
            for (uint32_t c = 0u; c < cols; ++c) {
                s0 += bridge_f16_to_f32_scalar(w0[c]) * xm[c];
            }
            y_f32[static_cast<size_t>(m_full + j) * rows + r] = s0;
        }
    }
#endif
}

#if defined(NEXUS_BRIDGE_AVX2) && (defined(__FMA__) || defined(_MSC_VER))
void bridge_gemm_raw_f16_mr8_range(
    const uint16_t* __restrict w_f16,
    uint32_t rows,
    uint32_t cols,
    const float* __restrict x_f32,
    uint32_t M,
    float* __restrict y_f32,
    uint32_t r_beg,
    uint32_t r_end
) noexcept {
    const uint32_t cols8 = cols & ~7u;
    uint32_t r = r_beg;
    for (; r + 2u <= r_end; r += 2u) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r + 0u) * cols;
        const uint16_t* w1 = w0 + cols;
        uint32_t m0 = 0u;
        for (; m0 + 8u <= M; m0 += 8u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            const float* x4 = x3 + cols;
            const float* x5 = x4 + cols;
            const float* x6 = x5 + cols;
            const float* x7 = x6 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
            __m256 acc04 = _mm256_setzero_ps(), acc05 = _mm256_setzero_ps();
            __m256 acc06 = _mm256_setzero_ps(), acc07 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
            __m256 acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
            __m256 acc14 = _mm256_setzero_ps(), acc15 = _mm256_setzero_ps();
            __m256 acc16 = _mm256_setzero_ps(), acc17 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                {
                    const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                    acc00 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), acc00);
                    acc01 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), acc01);
                    acc02 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x2 + c), acc02);
                    acc03 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x3 + c), acc03);
                    acc04 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x4 + c), acc04);
                    acc05 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x5 + c), acc05);
                    acc06 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x6 + c), acc06);
                    acc07 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x7 + c), acc07);
                }
                {
                    const __m256 rw1 = bridge_load_f16x8_ps(w1 + c);
                    acc10 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x0 + c), acc10);
                    acc11 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x1 + c), acc11);
                    acc12 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x2 + c), acc12);
                    acc13 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x3 + c), acc13);
                    acc14 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x4 + c), acc14);
                    acc15 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x5 + c), acc15);
                    acc16 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x6 + c), acc16);
                    acc17 = bridge_fmadd_ps(rw1, _mm256_loadu_ps(x7 + c), acc17);
                }
            }
            float s00 = bridge_hsum256_ps(acc00), s10 = bridge_hsum256_ps(acc10);
            float s01 = bridge_hsum256_ps(acc01), s11 = bridge_hsum256_ps(acc11);
            float s02 = bridge_hsum256_ps(acc02), s12 = bridge_hsum256_ps(acc12);
            float s03 = bridge_hsum256_ps(acc03), s13 = bridge_hsum256_ps(acc13);
            float s04 = bridge_hsum256_ps(acc04), s14 = bridge_hsum256_ps(acc14);
            float s05 = bridge_hsum256_ps(acc05), s15 = bridge_hsum256_ps(acc15);
            float s06 = bridge_hsum256_ps(acc06), s16 = bridge_hsum256_ps(acc16);
            float s07 = bridge_hsum256_ps(acc07), s17 = bridge_hsum256_ps(acc17);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                const float fw1 = bridge_f16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c], fx2 = x2[c], fx3 = x3[c];
                const float fx4 = x4[c], fx5 = x5[c], fx6 = x6[c], fx7 = x7[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
                s02 += fw0 * fx2; s12 += fw1 * fx2;
                s03 += fw0 * fx3; s13 += fw1 * fx3;
                s04 += fw0 * fx4; s14 += fw1 * fx4;
                s05 += fw0 * fx5; s15 += fw1 * fx5;
                s06 += fw0 * fx6; s16 += fw1 * fx6;
                s07 += fw0 * fx7; s17 += fw1 * fx7;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            float* y2 = y1 + rows;
            float* y3 = y2 + rows;
            float* y4 = y3 + rows;
            float* y5 = y4 + rows;
            float* y6 = y5 + rows;
            float* y7 = y6 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            y2[0] = s02; y2[1] = s12;
            y3[0] = s03; y3[1] = s13;
            y4[0] = s04; y4[1] = s14;
            y5[0] = s05; y5[1] = s15;
            y6[0] = s06; y6[1] = s16;
            y7[0] = s07; y7[1] = s17;
        }
        if (m0 + 4u <= M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
            __m256 acc12 = _mm256_setzero_ps(), acc13 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_f16x8_ps(w1 + c);
                const __m256 xv0 = _mm256_loadu_ps(x0 + c);
                acc00 = bridge_fmadd_ps(rw0, xv0, acc00);
                acc10 = bridge_fmadd_ps(rw1, xv0, acc10);
                const __m256 xv1 = _mm256_loadu_ps(x1 + c);
                acc01 = bridge_fmadd_ps(rw0, xv1, acc01);
                acc11 = bridge_fmadd_ps(rw1, xv1, acc11);
                const __m256 xv2 = _mm256_loadu_ps(x2 + c);
                acc02 = bridge_fmadd_ps(rw0, xv2, acc02);
                acc12 = bridge_fmadd_ps(rw1, xv2, acc12);
                const __m256 xv3 = _mm256_loadu_ps(x3 + c);
                acc03 = bridge_fmadd_ps(rw0, xv3, acc03);
                acc13 = bridge_fmadd_ps(rw1, xv3, acc13);
            }
            float s00 = bridge_hsum256_ps(acc00), s10 = bridge_hsum256_ps(acc10);
            float s01 = bridge_hsum256_ps(acc01), s11 = bridge_hsum256_ps(acc11);
            float s02 = bridge_hsum256_ps(acc02), s12 = bridge_hsum256_ps(acc12);
            float s03 = bridge_hsum256_ps(acc03), s13 = bridge_hsum256_ps(acc13);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                const float fw1 = bridge_f16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c], fx2 = x2[c], fx3 = x3[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
                s02 += fw0 * fx2; s12 += fw1 * fx2;
                s03 += fw0 * fx3; s13 += fw1 * fx3;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            float* y2 = y1 + rows;
            float* y3 = y2 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            y2[0] = s02; y2[1] = s12;
            y3[0] = s03; y3[1] = s13;
            m0 += 4u;
        }
        if (m0 + 2u <= M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc10 = _mm256_setzero_ps(), acc11 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                const __m256 rw1 = bridge_load_f16x8_ps(w1 + c);
                const __m256 xv0 = _mm256_loadu_ps(x0 + c);
                acc00 = bridge_fmadd_ps(rw0, xv0, acc00);
                acc10 = bridge_fmadd_ps(rw1, xv0, acc10);
                const __m256 xv1 = _mm256_loadu_ps(x1 + c);
                acc01 = bridge_fmadd_ps(rw0, xv1, acc01);
                acc11 = bridge_fmadd_ps(rw1, xv1, acc11);
            }
            float s00 = bridge_hsum256_ps(acc00), s10 = bridge_hsum256_ps(acc10);
            float s01 = bridge_hsum256_ps(acc01), s11 = bridge_hsum256_ps(acc11);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                const float fw1 = bridge_f16_to_f32(w1[c]);
                const float fx0 = x0[c], fx1 = x1[c];
                s00 += fw0 * fx0; s10 += fw1 * fx0;
                s01 += fw0 * fx1; s11 += fw1 * fx1;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0 + 0u) * rows + r;
            float* y1 = y0 + rows;
            y0[0] = s00; y0[1] = s10;
            y1[0] = s01; y1[1] = s11;
            m0 += 2u;
        }
        if (m0 < M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0) * cols;
            __m256 acc00 = _mm256_setzero_ps(), acc10 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 xv0 = _mm256_loadu_ps(x0 + c);
                acc00 = bridge_fmadd_ps(bridge_load_f16x8_ps(w0 + c), xv0, acc00);
                acc10 = bridge_fmadd_ps(bridge_load_f16x8_ps(w1 + c), xv0, acc10);
            }
            float s00 = bridge_hsum256_ps(acc00), s10 = bridge_hsum256_ps(acc10);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fx0 = x0[c];
                s00 += bridge_f16_to_f32(w0[c]) * fx0;
                s10 += bridge_f16_to_f32(w1[c]) * fx0;
            }
            float* y0 = y_f32 + static_cast<size_t>(m0) * rows + r;
            y0[0] = s00; y0[1] = s10;
        }
    }
    for (; r < r_end; ++r) {
        const uint16_t* w0 = w_f16 + static_cast<size_t>(r) * cols;
        uint32_t m0 = 0u;
        for (; m0 + 8u <= M; m0 += 8u) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            const float* x4 = x3 + cols;
            const float* x5 = x4 + cols;
            const float* x6 = x5 + cols;
            const float* x7 = x6 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
            __m256 acc04 = _mm256_setzero_ps(), acc05 = _mm256_setzero_ps();
            __m256 acc06 = _mm256_setzero_ps(), acc07 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                acc00 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), acc00);
                acc01 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), acc01);
                acc02 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x2 + c), acc02);
                acc03 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x3 + c), acc03);
                acc04 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x4 + c), acc04);
                acc05 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x5 + c), acc05);
                acc06 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x6 + c), acc06);
                acc07 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x7 + c), acc07);
            }
            float s00 = bridge_hsum256_ps(acc00), s01 = bridge_hsum256_ps(acc01);
            float s02 = bridge_hsum256_ps(acc02), s03 = bridge_hsum256_ps(acc03);
            float s04 = bridge_hsum256_ps(acc04), s05 = bridge_hsum256_ps(acc05);
            float s06 = bridge_hsum256_ps(acc06), s07 = bridge_hsum256_ps(acc07);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                s00 += fw0 * x0[c]; s01 += fw0 * x1[c];
                s02 += fw0 * x2[c]; s03 += fw0 * x3[c];
                s04 += fw0 * x4[c]; s05 += fw0 * x5[c];
                s06 += fw0 * x6[c]; s07 += fw0 * x7[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s00;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s01;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s02;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s03;
            y_f32[static_cast<size_t>(m0 + 4u) * rows + r] = s04;
            y_f32[static_cast<size_t>(m0 + 5u) * rows + r] = s05;
            y_f32[static_cast<size_t>(m0 + 6u) * rows + r] = s06;
            y_f32[static_cast<size_t>(m0 + 7u) * rows + r] = s07;
        }
        if (m0 + 4u <= M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            const float* x2 = x1 + cols;
            const float* x3 = x2 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            __m256 acc02 = _mm256_setzero_ps(), acc03 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                acc00 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), acc00);
                acc01 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), acc01);
                acc02 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x2 + c), acc02);
                acc03 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x3 + c), acc03);
            }
            float s00 = bridge_hsum256_ps(acc00), s01 = bridge_hsum256_ps(acc01);
            float s02 = bridge_hsum256_ps(acc02), s03 = bridge_hsum256_ps(acc03);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                s00 += fw0 * x0[c]; s01 += fw0 * x1[c];
                s02 += fw0 * x2[c]; s03 += fw0 * x3[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s00;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s01;
            y_f32[static_cast<size_t>(m0 + 2u) * rows + r] = s02;
            y_f32[static_cast<size_t>(m0 + 3u) * rows + r] = s03;
            m0 += 4u;
        }
        if (m0 + 2u <= M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0 + 0u) * cols;
            const float* x1 = x0 + cols;
            __m256 acc00 = _mm256_setzero_ps(), acc01 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                const __m256 rw0 = bridge_load_f16x8_ps(w0 + c);
                acc00 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x0 + c), acc00);
                acc01 = bridge_fmadd_ps(rw0, _mm256_loadu_ps(x1 + c), acc01);
            }
            float s00 = bridge_hsum256_ps(acc00), s01 = bridge_hsum256_ps(acc01);
            for (uint32_t c = cols8; c < cols; ++c) {
                const float fw0 = bridge_f16_to_f32(w0[c]);
                s00 += fw0 * x0[c]; s01 += fw0 * x1[c];
            }
            y_f32[static_cast<size_t>(m0 + 0u) * rows + r] = s00;
            y_f32[static_cast<size_t>(m0 + 1u) * rows + r] = s01;
            m0 += 2u;
        }
        if (m0 < M) {
            const float* x0 = x_f32 + static_cast<size_t>(m0) * cols;
            __m256 acc00 = _mm256_setzero_ps();
            for (uint32_t c = 0u; c < cols8; c += 8u) {
                acc00 = bridge_fmadd_ps(bridge_load_f16x8_ps(w0 + c), _mm256_loadu_ps(x0 + c), acc00);
            }
            float s00 = bridge_hsum256_ps(acc00);
            for (uint32_t c = cols8; c < cols; ++c) {
                s00 += bridge_f16_to_f32(w0[c]) * x0[c];
            }
            y_f32[static_cast<size_t>(m0) * rows + r] = s00;
        }
    }
}
#endif

int32_t bridge_gemm_raw_f16_f32(
    const uint16_t* w_f16,
    uint32_t rows,
    uint32_t cols,
    const float* x_f32,
    float* y_f32,
    uint32_t M
) noexcept {
    if (!w_f16 || !x_f32 || !y_f32 || rows == 0u || cols == 0u || M == 0u) {
        return -1;
    }
    auto& pool = nexus::io::nexus_global_spin_pool();
    const uint64_t work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const bool use_par = (work >= 65536ull && pool.num_threads() > 1);
    if (M == 1u) {
        if (use_par) {
            pool.parallel_for_decode_steal_min(rows, 16u, 4u,
                [w_f16, cols, x_f32, y_f32](uint32_t r_beg, uint32_t r_end) noexcept {
                    bridge_gemv_raw_f16_range(w_f16, cols, x_f32, y_f32, r_beg, r_end);
                });
        } else {
            bridge_gemv_raw_f16_range(w_f16, cols, x_f32, y_f32, 0u, rows);
        }
        return 0;
    }
#if defined(NEXUS_BRIDGE_AVX2) && (defined(__FMA__) || defined(_MSC_VER))
    if (M >= 8u) {
        if (use_par) {
            pool.parallel_for_steal_min(rows, 16u, 4u,
                [w_f16, rows, cols, x_f32, M, y_f32](uint32_t r_beg, uint32_t r_end) noexcept {
                    bridge_gemm_raw_f16_mr8_range(w_f16, rows, cols, x_f32, M, y_f32, r_beg, r_end);
                });
        } else {
            bridge_gemm_raw_f16_mr8_range(w_f16, rows, cols, x_f32, M, y_f32, 0u, rows);
        }
        return 0;
    }
#endif
    if (use_par) {
        pool.parallel_for_steal_min(rows, 16u, 4u,
            [w_f16, rows, cols, x_f32, M, y_f32](uint32_t r_beg, uint32_t r_end) noexcept {
                bridge_gemm_raw_f16_mr4_range(w_f16, rows, cols, x_f32, M, y_f32, r_beg, r_end);
            });
    } else {
        bridge_gemm_raw_f16_mr4_range(w_f16, rows, cols, x_f32, M, y_f32, 0u, rows);
    }
    return 0;
}

inline uint64_t ggml_mat_min_bytes(int32_t ggml_w_type, uint32_t rows, uint32_t cols) noexcept {
    if (ggml_w_type == NEXUS_GGML_TYPE_F32) {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 4ull;
    }
    if (ggml_w_type == NEXUS_GGML_TYPE_F16 || ggml_w_type == NEXUS_GGML_TYPE_BF16) {
        return static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols) * 2ull;
    }
    return static_cast<uint64_t>(nexus_quant_mat_bytes(ggml_w_type, rows, cols));
}

inline void transpose_hq_nq_d_to_nq_hq_d(
    const float* src,
    uint32_t num_q_heads,
    uint32_t num_q_tokens,
    uint32_t dim,
    float* dst
) noexcept {
    const size_t row_bytes = static_cast<size_t>(dim) * sizeof(float);
    for (uint32_t qt = 0u; qt < num_q_tokens; ++qt) {
        for (uint32_t h = 0u; h < num_q_heads; ++h) {
            const float* s = src + (static_cast<size_t>(h) * num_q_tokens + qt) * dim;
            float* d = dst + (static_cast<size_t>(qt) * num_q_heads + h) * dim;
            std::memcpy(d, s, row_bytes);
        }
    }
}

int32_t moe_grouped_dense_f32_or_bf16(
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
    if (out_stats_or_null) {
        std::memset(out_stats_or_null, 0, sizeof(*out_stats_or_null));
    }
    const uint64_t min_gu = ggml_mat_min_bytes(ggml_w_type, inter, hidden);
    const uint64_t min_d = ggml_mat_min_bytes(ggml_w_type, hidden, inter);
    if (gate_expert_stride_bytes < min_gu || up_expert_stride_bytes < min_gu || down_expert_stride_bytes < min_d) {
        return -1;
    }
    const uint64_t total_slots64 = static_cast<uint64_t>(M) * static_cast<uint64_t>(top_k);
    if (total_slots64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return -1;
    }

    thread_local std::vector<uint32_t> tl_counts, tl_offsets, tl_cursor, tl_slot_tok, tl_active;
    thread_local std::vector<float> tl_slot_wt, tl_xb, tl_gb, tl_ub, tl_hb, tl_db;

    if (tl_counts.size() < num_experts) tl_counts.resize(num_experts);
    std::memset(tl_counts.data(), 0, static_cast<size_t>(num_experts) * sizeof(uint32_t));
    uint32_t valid_slots = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = expert_ids[base + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            ++tl_counts[static_cast<uint32_t>(eid)];
            ++valid_slots;
        }
    }

    const bool accumulate = (flags & NEXUS_MOE_FLAG_ACCUMULATE) != 0u;
    if (!accumulate) {
        std::memset(out_y_f32, 0, static_cast<size_t>(M) * hidden * sizeof(float));
    }
    if (valid_slots == 0u) {
        return 1;
    }

    if (tl_offsets.size() < static_cast<size_t>(num_experts) + 1u) {
        tl_offsets.resize(static_cast<size_t>(num_experts) + 1u);
    }
    if (tl_cursor.size() < num_experts) tl_cursor.resize(num_experts);
    tl_active.clear();
    tl_offsets[0] = 0u;
    uint32_t max_toks = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint32_t c = tl_counts[e];
        tl_cursor[e] = tl_offsets[e];
        tl_offsets[e + 1u] = tl_offsets[e] + c;
        if (c > 0u) {
            tl_active.push_back(e);
            if (c > max_toks) max_toks = c;
        }
    }
    if (tl_slot_tok.size() < valid_slots) tl_slot_tok.resize(valid_slots);
    if (tl_slot_wt.size() < valid_slots) tl_slot_wt.resize(valid_slots);
    for (uint32_t m = 0u; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = expert_ids[base + k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            const uint32_t pos = tl_cursor[static_cast<uint32_t>(eid)]++;
            tl_slot_tok[pos] = m;
            tl_slot_wt[pos] = expert_weights[base + k];
        }
    }

    const size_t need_xh = static_cast<size_t>(max_toks) * hidden;
    const size_t need_i = static_cast<size_t>(max_toks) * inter;
    if (tl_xb.size() < need_xh) tl_xb.resize(need_xh);
    if (tl_gb.size() < need_i) tl_gb.resize(need_i);
    if (tl_ub.size() < need_i) tl_ub.resize(need_i);
    if (tl_hb.size() < need_i) tl_hb.resize(need_i);
    if (tl_db.size() < need_xh) tl_db.resize(need_xh);

    const auto* gb = static_cast<const uint8_t*>(w_gate_3d);
    const auto* ub = static_cast<const uint8_t*>(w_up_3d);
    const auto* db = static_cast<const uint8_t*>(w_down_3d);

    for (uint32_t e : tl_active) {
        const uint32_t beg = tl_offsets[e];
        const uint32_t cnt = tl_offsets[e + 1u] - beg;
        for (uint32_t j = 0u; j < cnt; ++j) {
            std::memcpy(
                tl_xb.data() + static_cast<size_t>(j) * hidden,
                x_f32 + static_cast<size_t>(tl_slot_tok[beg + j]) * hidden,
                static_cast<size_t>(hidden) * sizeof(float));
        }
        const void* wg = gb + static_cast<uint64_t>(e) * gate_expert_stride_bytes;
        const void* wu = ub + static_cast<uint64_t>(e) * up_expert_stride_bytes;
        const void* wd = db + static_cast<uint64_t>(e) * down_expert_stride_bytes;

        int32_t rc = nexus_ggml_try_mul_mat_f32(ggml_w_type, wg, inter, hidden, tl_xb.data(), cnt, tl_gb.data());
        if (rc <= 0) return rc;
        rc = nexus_ggml_try_mul_mat_f32(ggml_w_type, wu, inter, hidden, tl_xb.data(), cnt, tl_ub.data());
        if (rc <= 0) return rc;
        rc = nexus_swiglu_act_f32(tl_gb.data(), tl_ub.data(), static_cast<size_t>(cnt) * inter, tl_hb.data());
        if (rc < 0) return rc;
        rc = nexus_ggml_try_mul_mat_f32(ggml_w_type, wd, hidden, inter, tl_hb.data(), cnt, tl_db.data());
        if (rc <= 0) return rc;

        for (uint32_t j = 0u; j < cnt; ++j) {
            const float wt = tl_slot_wt[beg + j];
            float* dst = out_y_f32 + static_cast<size_t>(tl_slot_tok[beg + j]) * hidden;
            const float* src = tl_db.data() + static_cast<size_t>(j) * hidden;
            for (uint32_t d = 0u; d < hidden; ++d) {
                dst[d] += wt * src[d];
            }
        }
    }

    if (out_stats_or_null) {
        out_stats_or_null->active_experts = static_cast<uint32_t>(tl_active.size());
        out_stats_or_null->total_slots = valid_slots;
        out_stats_or_null->max_tokens_expert = max_toks;
        out_stats_or_null->outer_parallel = 0u;
        out_stats_or_null->weight_bytes_read =
            static_cast<uint64_t>(tl_active.size()) * (min_gu * 2ull + min_d);
    }
    return 1;
}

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

struct BridgeMoePtrsTls {
    std::vector<const void*> g, u, d;
};

static BridgeMoePtrsTls& tls_bridge_moe_ptrs() {
    static thread_local BridgeMoePtrsTls s;
    return s;
}

struct BridgeMulMatIdTls {
    std::vector<uint32_t> counts, offsets, cursor, slot_m, slot_k, active;
    std::vector<float> x_buf, y_buf;
};

static BridgeMulMatIdTls& tls_bridge_mul_mat_id() {
    static thread_local BridgeMulMatIdTls s;
    return s;
}

static std::vector<float>& tls_bridge_fa_tmp_disk_kv() {
    static thread_local std::vector<float> s;
    return s;
}

static std::vector<float>& tls_bridge_fa_tmp_disk_mla() {
    static thread_local std::vector<float> s;
    return s;
}

static std::vector<float>& tls_bridge_fa_tmp_paged() {
    static thread_local std::vector<float> s;
    return s;
}

/* ============================================================================
 * C-ABI: ggml Tensor Compute Bridge
 * ============================================================================ */

extern "C" {

NEXUS_API int32_t nexus_ggml_supports_type(int32_t ggml_w_type) {
    return (ggml_type_k_align(ggml_w_type) != 0u) ? 1 : 0;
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
    const uint32_t align_k = ggml_type_k_align(ggml_w_type);
    if (align_k == 0u) {
        return 0;
    }
    if (!w_data || !x_f32 || !y_f32 || N == 0u || K == 0u || M == 0u) {
        return -1;
    }
    if ((K % align_k) != 0u) {
        return 0;
    }

    int32_t rc = -1;
    switch (ggml_w_type) {
        case NEXUS_GGML_TYPE_F32:
            rc = nexus_gemm_f32(
                static_cast<const float*>(w_data), N, K, x_f32, M, y_f32);
            break;
        case NEXUS_GGML_TYPE_F16:
            rc = bridge_gemm_raw_f16_f32(
                static_cast<const uint16_t*>(w_data), N, K, x_f32, y_f32, M);
            break;
        case NEXUS_GGML_TYPE_BF16:
            rc = bridge_gemm_raw_bf16_f32(
                static_cast<const uint16_t*>(w_data), N, K, x_f32, y_f32, M);
            break;
        case NEXUS_GGML_TYPE_Q4_0:
        case NEXUS_GGML_TYPE_Q4_0_4X4:
        case NEXUS_GGML_TYPE_Q8_0:
        case NEXUS_QTYPE_Q2_K:
        case NEXUS_QTYPE_Q3_K:
        case NEXUS_GGML_TYPE_Q4_K:
        case NEXUS_GGML_TYPE_Q5_K:
        case NEXUS_GGML_TYPE_Q6_K:
        case NEXUS_GGML_TYPE_IQ2_XXS:
        case NEXUS_GGML_TYPE_IQ2_XS:
        case NEXUS_GGML_TYPE_IQ1_S:
        case NEXUS_GGML_TYPE_IQ4_NL:
        case NEXUS_GGML_TYPE_IQ3_S:
        case NEXUS_GGML_TYPE_IQ2_S:
        case NEXUS_GGML_TYPE_IQ4_XS:
        case NEXUS_GGML_TYPE_NXQ4_H:
        case NEXUS_GGML_TYPE_NXQ2_H:
        case NEXUS_GGML_TYPE_NXQ2_E8:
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
        if ((ema_verify_ms * min_sp) > (ema_m1_ms * ema_emitted_tokens)) {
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
        if ((ema_verify_ms * min_sp) > (ema_m1_ms * ema_emitted_tokens)) {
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
    const uint32_t align_k = ggml_type_k_align(ggml_w_type);
    if (align_k == 0u ||
        ggml_w_type == NEXUS_GGML_TYPE_NXQ4_H ||
        ggml_w_type == NEXUS_GGML_TYPE_NXQ2_H ||
        ggml_w_type == NEXUS_GGML_TYPE_NXQ2_E8) {
        return 0;
    }
    if (hidden == 0u || inter == 0u || (hidden % align_k) != 0u || (inter % align_k) != 0u) {
        return 0;
    }
    if (!w_gate_3d || !w_up_3d || !w_down_3d || !x_f32 || !expert_ids || !expert_weights || !out_y_f32 ||
        num_experts == 0u || M == 0u || top_k == 0u ||
        gate_expert_stride_bytes == 0ull || up_expert_stride_bytes == 0ull || down_expert_stride_bytes == 0ull) {
        return -1;
    }
    if (ggml_w_type == NEXUS_GGML_TYPE_F32 ||
        ggml_w_type == NEXUS_GGML_TYPE_F16 ||
        ggml_w_type == NEXUS_GGML_TYPE_BF16) {
        return moe_grouped_dense_f32_or_bf16(
            ggml_w_type, w_gate_3d, gate_expert_stride_bytes,
            w_up_3d, up_expert_stride_bytes, w_down_3d, down_expert_stride_bytes,
            num_experts, inter, hidden, x_f32, expert_ids, expert_weights,
            M, top_k, flags, out_y_f32, out_stats_or_null);
    }
    const void* stack_g[256];
    const void* stack_u[256];
    const void* stack_d[256];
    auto& tls_mp = tls_bridge_moe_ptrs();
    auto& tl_g = tls_mp.g;
    auto& tl_u = tls_mp.u;
    auto& tl_d = tls_mp.d;
    const void** g_ptrs = stack_g;
    const void** u_ptrs = stack_u;
    const void** d_ptrs = stack_d;
    if (num_experts > 256u) {
        if (tl_g.size() < num_experts) tl_g.resize(num_experts);
        if (tl_u.size() < num_experts) tl_u.resize(num_experts);
        if (tl_d.size() < num_experts) tl_d.resize(num_experts);
        g_ptrs = tl_g.data();
        u_ptrs = tl_u.data();
        d_ptrs = tl_d.data();
    }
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
            g_ptrs, u_ptrs, d_ptrs, num_experts, inter, hidden,
            x_f32, expert_ids, expert_weights, M, top_k, flags, out_y_f32, out_stats_or_null)
        : nexus_moe_grouped_gemm_quant_f32(
            ggml_w_type, g_ptrs, u_ptrs, d_ptrs, num_experts, inter, hidden,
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

/* ============================================================================
 * NEXUS v42.0 OMEGA: Direct GGML MUL_MAT_ID & Paged/SSD Disk-KV/Disk-MLA FA
 * ============================================================================ */

NEXUS_API int32_t nexus_ggml_try_mul_mat_id_f32(
    int32_t ggml_w_type,
    const void* w_3d,
    uint64_t expert_stride_bytes,
    uint32_t num_experts,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t x_n_expert,
    uint32_t M,
    const int32_t* ids,
    uint32_t top_k,
    uint32_t ids_row_stride_i32,
    float* out_f32
) {
    const uint32_t align_k = ggml_type_k_align(ggml_w_type);
    if (align_k == 0u) {
        return 0;
    }
    if (!w_3d || !x_f32 || !ids || !out_f32 ||
        num_experts == 0u || N == 0u || K == 0u || M == 0u || top_k == 0u ||
        expert_stride_bytes == 0ull) {
        return -1;
    }
    if ((K % align_k) != 0u) {
        return 0;
    }
    if (x_n_expert != 1u && x_n_expert != top_k) {
        return 0;
    }
    const uint32_t ids_stride = (ids_row_stride_i32 == 0u) ? top_k : ids_row_stride_i32;
    if (ids_stride < top_k) {
        return -1;
    }
    const uint64_t min_mat = ggml_mat_min_bytes(ggml_w_type, N, K);
    if (expert_stride_bytes < min_mat) {
        return -1;
    }
    const uint64_t total_slots64 = static_cast<uint64_t>(M) * static_cast<uint64_t>(top_k);
    if (total_slots64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return -1;
    }

    auto& tls_mm = tls_bridge_mul_mat_id();
    auto& tl_counts = tls_mm.counts;
    auto& tl_offsets = tls_mm.offsets;
    auto& tl_cursor = tls_mm.cursor;
    auto& tl_slot_m = tls_mm.slot_m;
    auto& tl_slot_k = tls_mm.slot_k;
    auto& tl_active = tls_mm.active;
    auto& tl_x_buf = tls_mm.x_buf;
    auto& tl_y_buf = tls_mm.y_buf;

    if (tl_counts.size() < num_experts) tl_counts.resize(num_experts);
    std::memset(tl_counts.data(), 0, static_cast<size_t>(num_experts) * sizeof(uint32_t));
    uint32_t valid_slots = 0u;
    for (uint32_t m = 0u; m < M; ++m) {
        const int32_t* id_row = ids + static_cast<size_t>(m) * ids_stride;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = id_row[k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
                std::memset(
                    out_f32 + (static_cast<size_t>(m) * top_k + k) * N,
                    0,
                    static_cast<size_t>(N) * sizeof(float));
                continue;
            }
            ++tl_counts[static_cast<uint32_t>(eid)];
            ++valid_slots;
        }
    }
    if (valid_slots == 0u) {
        return 1;
    }

    if (tl_offsets.size() < static_cast<size_t>(num_experts) + 1u) {
        tl_offsets.resize(static_cast<size_t>(num_experts) + 1u);
    }
    if (tl_cursor.size() < num_experts) tl_cursor.resize(num_experts);
    tl_active.clear();
    tl_offsets[0] = 0u;
    uint32_t max_cnt = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint32_t c = tl_counts[e];
        tl_cursor[e] = tl_offsets[e];
        tl_offsets[e + 1u] = tl_offsets[e] + c;
        if (c > 0u) {
            tl_active.push_back(e);
            if (c > max_cnt) max_cnt = c;
        }
    }
    if (tl_slot_m.size() < valid_slots) tl_slot_m.resize(valid_slots);
    if (tl_slot_k.size() < valid_slots) tl_slot_k.resize(valid_slots);
    for (uint32_t m = 0u; m < M; ++m) {
        const int32_t* id_row = ids + static_cast<size_t>(m) * ids_stride;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = id_row[k];
            if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) continue;
            const uint32_t pos = tl_cursor[static_cast<uint32_t>(eid)]++;
            tl_slot_m[pos] = m;
            tl_slot_k[pos] = k;
        }
    }

    if (max_cnt > 1u) {
        const size_t need_x = static_cast<size_t>(max_cnt) * K;
        const size_t need_y = static_cast<size_t>(max_cnt) * N;
        if (tl_x_buf.size() < need_x) tl_x_buf.resize(need_x);
        if (tl_y_buf.size() < need_y) tl_y_buf.resize(need_y);
    }

    const auto* wb = static_cast<const uint8_t*>(w_3d);
    const size_t k_bytes = static_cast<size_t>(K) * sizeof(float);
    const size_t n_bytes = static_cast<size_t>(N) * sizeof(float);
    const bool broadcast_x = (x_n_expert == 1u);

    for (uint32_t e : tl_active) {
        const uint32_t beg = tl_offsets[e];
        const uint32_t cnt = tl_offsets[e + 1u] - beg;
        const void* w_e = wb + static_cast<uint64_t>(e) * expert_stride_bytes;
        if (cnt == 1u) {
            const uint32_t m = tl_slot_m[beg];
            const uint32_t k = tl_slot_k[beg];
            const size_t x_row = broadcast_x ? static_cast<size_t>(m) : (static_cast<size_t>(m) * top_k + k);
            const size_t y_row = static_cast<size_t>(m) * top_k + k;
            const int32_t rc = nexus_ggml_try_mul_mat_f32(
                ggml_w_type, w_e, N, K, x_f32 + x_row * K, 1u, out_f32 + y_row * N);
            if (rc <= 0) {
                return rc;
            }
            continue;
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t m = tl_slot_m[beg + i];
            const uint32_t k = tl_slot_k[beg + i];
            const size_t x_row = broadcast_x ? static_cast<size_t>(m) : (static_cast<size_t>(m) * top_k + k);
            std::memcpy(tl_x_buf.data() + static_cast<size_t>(i) * K, x_f32 + x_row * K, k_bytes);
        }
        const int32_t rc = nexus_ggml_try_mul_mat_f32(
            ggml_w_type, w_e, N, K, tl_x_buf.data(), cnt, tl_y_buf.data());
        if (rc <= 0) {
            return rc;
        }
        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t m = tl_slot_m[beg + i];
            const uint32_t k = tl_slot_k[beg + i];
            const size_t y_row = static_cast<size_t>(m) * top_k + k;
            std::memcpy(out_f32 + y_row * N, tl_y_buf.data() + static_cast<size_t>(i) * N, n_bytes);
        }
    }
    return 1;
}

NEXUS_API int32_t nexus_ggml_try_flash_attn_disk_kv_f32(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc64* pages,
    uint32_t num_pages,
    const uint64_t* page_q_mask_or_null,
    const float* q_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t head_dim,
    float scale,
    float max_bias,
    float logit_softcap,
    int32_t causal,
    uint32_t out_layout,
    float* out_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
) {
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return 0;
    }
    if (out_layout != NEXUS_FA_OUT_LAYOUT_HQ_NQ_D && out_layout != NEXUS_FA_OUT_LAYOUT_NQ_HQ_D) {
        return 0;
    }
    if (!slab || !q_f32 || !out_f32 ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u || head_dim == 0u) {
        return -1;
    }
    const bool need_transpose =
        (out_layout == NEXUS_FA_OUT_LAYOUT_NQ_HQ_D && num_q_tokens > 1u && num_q_heads > 1u);
    float* dst = out_f32;
    auto& tl_fa_tmp = tls_bridge_fa_tmp_disk_kv();
    if (need_transpose) {
        const size_t total = static_cast<size_t>(num_q_heads) * num_q_tokens * head_dim;
        if (tl_fa_tmp.size() < total) tl_fa_tmp.resize(total);
        dst = tl_fa_tmp.data();
    }
    const int32_t rc = nexus_disk_kv_attend64_masked_f32(
        slab, pages, num_pages, page_q_mask_or_null, q_f32, q_positions_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, head_dim, scale, causal, dst,
        out_bytes_read_or_null, out_crc_checks_or_null, out_crc_fail_page_or_null);
    if (rc == 0) {
        if (need_transpose) {
            transpose_hq_nq_d_to_nq_hq_d(dst, num_q_heads, num_q_tokens, head_dim, out_f32);
        }
        return 1;
    }
    if (rc == -4) {
        return 0;
    }
    return rc;
}

NEXUS_API int32_t nexus_ggml_try_flash_attn_disk_mla_f32(
    const NexusDiskSlabHandle* slab,
    const NexusDiskPageDesc64* pages,
    uint32_t num_pages,
    const uint64_t* page_q_mask_or_null,
    const float* q_abs_f32,
    const int64_t* q_positions_or_null,
    uint32_t num_q_heads,
    uint32_t num_q_tokens,
    uint32_t d_c,
    uint32_t d_rope,
    float scale,
    float max_bias,
    float logit_softcap,
    int32_t causal,
    uint32_t out_layout,
    float* out_lat_f32,
    uint64_t* out_bytes_read_or_null,
    uint64_t* out_crc_checks_or_null,
    uint64_t* out_crc_fail_page_or_null
) {
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return 0;
    }
    if (out_layout != NEXUS_FA_OUT_LAYOUT_HQ_NQ_D && out_layout != NEXUS_FA_OUT_LAYOUT_NQ_HQ_D) {
        return 0;
    }
    if (!slab || !q_abs_f32 || !out_lat_f32 ||
        num_q_heads == 0u || num_q_tokens == 0u || d_c == 0u) {
        return -1;
    }
    const bool need_transpose =
        (out_layout == NEXUS_FA_OUT_LAYOUT_NQ_HQ_D && num_q_tokens > 1u && num_q_heads > 1u);
    float* dst = out_lat_f32;
    auto& tl_fa_tmp = tls_bridge_fa_tmp_disk_mla();
    if (need_transpose) {
        const size_t total = static_cast<size_t>(num_q_heads) * num_q_tokens * d_c;
        if (tl_fa_tmp.size() < total) tl_fa_tmp.resize(total);
        dst = tl_fa_tmp.data();
    }
    const int32_t rc = nexus_disk_mla_attend64_masked_f32(
        slab, pages, num_pages, page_q_mask_or_null, q_abs_f32, q_positions_or_null,
        num_q_heads, num_q_tokens, d_c, d_rope, scale, causal, dst,
        out_bytes_read_or_null, out_crc_checks_or_null, out_crc_fail_page_or_null);
    if (rc == 0) {
        if (need_transpose) {
            transpose_hq_nq_d_to_nq_hq_d(dst, num_q_heads, num_q_tokens, d_c, out_lat_f32);
        }
        return 1;
    }
    if (rc == -4) {
        return 0;
    }
    return rc;
}

NEXUS_API int32_t nexus_ggml_try_flash_attn_paged_f32(
    const float* q_f32,
    const void* k_pool,
    const uint16_t* k_scales_f16_or_null,
    const void* v_pool,
    const uint16_t* v_scales_f16_or_null,
    int32_t kv_dtype,
    int32_t is_fwht,
    const uint32_t* page_table_or_null,
    const float* k_means_or_null,
    const float* r_pages_or_null,
    const float* k_mins_or_null,
    const float* k_maxs_or_null,
    const uint32_t* page_lens_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t num_pages,
    uint32_t num_phys_pages,
    uint32_t page_size,
    uint32_t head_dim,
    float scale,
    float max_bias,
    float logit_softcap,
    float eps_mass,
    const int64_t* q_positions_or_null,
    int32_t causal,
    uint32_t out_layout,
    float* out_f32,
    uint64_t* out_total_kept_pages_or_null
) {
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return 0;
    }
    if (out_layout != NEXUS_FA_OUT_LAYOUT_HQ_NQ_D && out_layout != NEXUS_FA_OUT_LAYOUT_NQ_HQ_D) {
        return 0;
    }
    if (!q_f32 || !k_pool || !v_pool || !out_f32 ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u ||
        num_pages == 0u || num_phys_pages == 0u || page_size == 0u || head_dim == 0u) {
        return -1;
    }
    const bool need_transpose =
        (out_layout == NEXUS_FA_OUT_LAYOUT_NQ_HQ_D && num_q_tokens > 1u && num_q_heads > 1u);
    float* dst = out_f32;
    auto& tl_fa_tmp = tls_bridge_fa_tmp_paged();
    if (need_transpose) {
        const size_t total = static_cast<size_t>(num_q_heads) * num_q_tokens * head_dim;
        if (tl_fa_tmp.size() < total) tl_fa_tmp.resize(total);
        dst = tl_fa_tmp.data();
    }
    const int32_t rc = nexus_kv_paged_attn_multihead_ex_f32(
        q_f32, k_pool, k_scales_f16_or_null, v_pool, v_scales_f16_or_null,
        kv_dtype, is_fwht, page_table_or_null,
        k_means_or_null, r_pages_or_null, k_mins_or_null, k_maxs_or_null, page_lens_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, num_pages, num_phys_pages, page_size, head_dim,
        scale, eps_mass, q_positions_or_null, causal, dst, out_total_kept_pages_or_null);
    if (rc == 0) {
        if (need_transpose) {
            transpose_hq_nq_d_to_nq_hq_d(dst, num_q_heads, num_q_tokens, head_dim, out_f32);
        }
        return 1;
    }
    if (rc == -4) {
        return 0;
    }
    return rc;
}

/* ============================================================================
 * NEXUS v43.0 SUPERNOVA: Direct GGML 2D-Tiled Causal FlashAttention-2 Prefill
 * ============================================================================ */

NEXUS_API int32_t nexus_kv_prefill_flash_causal_f32(
    const float* q_f32,
    const void* k_data,
    const void* v_data,
    int32_t kv_dtype,
    const uint16_t* k_scales_f16_or_null,
    const uint16_t* v_scales_f16_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t pos_offset,
    const int64_t* q_positions_or_null,
    float scale,
    float logit_softcap,
    int32_t causal,
    float eps_mass,
    const float* k_block_means_or_null,
    const float* k_block_radii_or_null,
    float* out_f32,
    uint64_t* out_blocks_total_or_null,
    uint64_t* out_blocks_kept_or_null);

NEXUS_API int32_t nexus_ggml_try_flash_attn_prefill_f32(
    const float* q_f32,
    const void* k_data,
    const void* v_data,
    int32_t kv_dtype,
    const uint16_t* k_scales_f16_or_null,
    const uint16_t* v_scales_f16_or_null,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t num_q_tokens,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t pos_offset,
    const int64_t* q_positions_or_null,
    float scale,
    float logit_softcap,
    int32_t causal,
    float eps_mass,
    const float* k_block_means_or_null,
    const float* k_block_radii_or_null,
    float* out_f32,
    uint64_t* out_blocks_total_or_null,
    uint64_t* out_blocks_kept_or_null
) {
    if (kv_dtype < 0 || kv_dtype > 2) {
        return 0;
    }
    if (kv_dtype == 2 && (head_dim % 32u) != 0u) {
        return 0;
    }
    if (!q_f32 || !k_data || !v_data || !out_f32 ||
        num_q_heads == 0u || num_kv_heads == 0u || num_q_tokens == 0u || head_dim == 0u ||
        num_q_heads < num_kv_heads || (num_q_heads % num_kv_heads) != 0u ||
        ((k_scales_f16_or_null == nullptr) != (v_scales_f16_or_null == nullptr)) ||
        ((k_block_means_or_null == nullptr) != (k_block_radii_or_null == nullptr)) ||
        !std::isfinite(scale) || !std::isfinite(logit_softcap) || logit_softcap < 0.0f) {
        return -1;
    }
    const int32_t rc = nexus_kv_prefill_flash_causal_f32(
        q_f32, k_data, v_data, kv_dtype,
        k_scales_f16_or_null, v_scales_f16_or_null,
        num_q_heads, num_kv_heads, num_q_tokens, seq_len, head_dim,
        pos_offset, q_positions_or_null, scale, logit_softcap, causal,
        eps_mass, k_block_means_or_null, k_block_radii_or_null,
        out_f32, out_blocks_total_or_null, out_blocks_kept_or_null);
    return (rc < 0) ? rc : 1;
}

/* ============================================================================
 * NEXUS v45.0 HYPERNOVA: Direct GGML NXQ4_H / NXQ2_H Bridge
 * ============================================================================ */

NEXUS_API int32_t nexus_ggml_try_mul_mat_nxq_f32(
    int32_t ggml_w_type,
    const void* w_data,
    uint32_t N,
    uint32_t K,
    const float* x_f32,
    uint32_t M,
    int32_t x_is_rotated,
    const NexusSparseOutliers* outliers_or_null,
    const float* x_unrot_or_null,
    float* y_f32
) {
    if (ggml_w_type != NEXUS_GGML_TYPE_NXQ4_H &&
        ggml_w_type != NEXUS_GGML_TYPE_NXQ2_H &&
        ggml_w_type != NEXUS_GGML_TYPE_NXQ2_E8) {
        return 0;
    }
    if (!w_data || !x_f32 || !y_f32 || N == 0u || K == 0u || M == 0u) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    if ((K % 32u) != 0u) {
        return 0;
    }
    int32_t rc = 0;
    if (ggml_w_type == NEXUS_GGML_TYPE_NXQ4_H) {
        rc = nexus_nxq4_h_gemm_f32(
            static_cast<const uint8_t*>(w_data), N, K, x_f32, M,
            x_is_rotated, outliers_or_null, x_unrot_or_null, y_f32);
    } else if (ggml_w_type == NEXUS_GGML_TYPE_NXQ2_H) {
        rc = nexus_nxq2_h_gemm_f32(
            static_cast<const uint8_t*>(w_data), N, K, x_f32, M,
            x_is_rotated, outliers_or_null, x_unrot_or_null, y_f32);
    } else {
        rc = nexus_nxq2_e8_gemm_f32(
            static_cast<const uint8_t*>(w_data), N, K, x_f32, M,
            x_is_rotated, outliers_or_null, x_unrot_or_null, y_f32);
    }
    return (rc < 0) ? rc : 1;
}

/* ============================================================================
 * NEXUS v47.0 APOTHEOSIS: Direct GGML Fused NXQ Gate+Up+SwiGLU Bridge
 * ============================================================================ */

NEXUS_API int32_t nexus_ggml_try_ffn_swiglu_nxq_f32(
    const uint8_t* wgate_q,
    const uint8_t* wup_q,
    uint32_t inter_dim,
    uint32_t hidden_dim,
    int32_t ggml_type,
    const float* x_f32,
    uint32_t M,
    float gate_threshold,
    const NexusSparseOutliers* ogate_or_null,
    const NexusSparseOutliers* oup_or_null,
    float* out_f32,
    uint32_t* out_active_count_or_null
) {
    if (out_active_count_or_null) *out_active_count_or_null = 0u;
    if (ggml_type != NEXUS_GGML_TYPE_NXQ4_H &&
        ggml_type != NEXUS_GGML_TYPE_NXQ2_H &&
        ggml_type != NEXUS_GGML_TYPE_NXQ2_E8) {
        return 0;
    }
    if (hidden_dim == 0u || (hidden_dim % 32u) != 0u) {
        return 0;
    }
    if (!wgate_q || !wup_q || !x_f32 || !out_f32 || inter_dim == 0u || M == 0u ||
        !std::isfinite(gate_threshold) || gate_threshold < 0.0f) {
        return NEXUS_NXQ_ERR_INVALID_ARG;
    }
    const int32_t rc = nexus_nxq_ffn_swiglu_f32(
        wgate_q, wup_q, inter_dim, hidden_dim, ggml_type,
        x_f32, M, gate_threshold, ogate_or_null, oup_or_null,
        out_f32, out_active_count_or_null);
    return (rc < 0) ? rc : 1;
}

/* ============================================================================
 * NEXUS v48.0 OMNISCIENCE: Deep GGML RoPE (Normal/NeoX/YaRN/M-RoPE/Vision)
 * & Fused NXQ QKV Bridge
 * ============================================================================ */

static inline float yarn_ramp(float low, float high, uint32_t i0) noexcept {
    const float y = (static_cast<float>(i0) * 0.5f - low) / (std::max)(0.001f, high - low);
    return 1.0f - (std::min)(1.0f, (std::max)(0.0f, y));
}

static inline float yarn_corr_dim(uint32_t n_dims, uint32_t n_ctx_orig, float n_rot, float base) noexcept {
    return static_cast<float>(n_dims) *
           std::log(static_cast<float>(n_ctx_orig) / (n_rot * 6.28318530717958647692f)) /
           (2.0f * std::log(base));
}

NEXUS_API int32_t nexus_ggml_try_rope_f32(
    const float* x_in,
    const int32_t* pos,
    const float* freq_factors_or_null,
    uint32_t M,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t n_dims,
    int32_t mode,
    float freq_base,
    float freq_scale,
    float ext_factor,
    float attn_factor,
    float beta_fast,
    float beta_slow,
    float* out
) {
    if (!x_in || !pos || !out || M == 0u || n_heads == 0u || head_dim == 0u) {
        return -1;
    }
    if (!std::isfinite(freq_base) || freq_base <= 0.0f ||
        !std::isfinite(freq_scale) || !std::isfinite(ext_factor) ||
        !std::isfinite(attn_factor) || !std::isfinite(beta_fast) || !std::isfinite(beta_slow)) {
        return -1;
    }
    const bool is_neox   = (mode & 2) != 0;
    const bool is_mrope  = (mode & 8) != 0;
    const bool is_vision = (mode == 24);
    if (mode != 0 && mode != 2 && mode != 8 && mode != 10 && mode != 24) {
        return 0;
    }
    const uint32_t eff_dims = (n_dims == 0u) ? head_dim : n_dims;
    if (eff_dims > head_dim || (eff_dims & 1u) != 0u) {
        return 0;
    }
    const uint32_t half = eff_dims / 2u;
    const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(eff_dims));
    const float corr_scale = (ext_factor != 0.0f) ? attn_factor : attn_factor;
    const float n_ctx_ref = 2048.0f;
    float corr_low = 0.0f, corr_high = 0.0f;
    float mscale = corr_scale;
    if (ext_factor != 0.0f) {
        const float d0 = yarn_corr_dim(eff_dims, static_cast<uint32_t>(n_ctx_ref), beta_fast, freq_base);
        const float d1 = yarn_corr_dim(eff_dims, static_cast<uint32_t>(n_ctx_ref), beta_slow, freq_base);
        corr_low  = (std::max)(0.0f, std::floor(d0));
        corr_high = (std::min)(static_cast<float>(eff_dims - 1u), std::ceil(d1));
        if (freq_scale > 0.0f && freq_scale < 1.0f) {
            mscale = attn_factor * (1.0f + 0.1f * std::log(1.0f / freq_scale));
        }
    }

    auto run_tokens = [=](uint32_t m_beg, uint32_t m_end) noexcept {
        for (uint32_t m = m_beg; m < m_end; ++m) {
            const float p0 = static_cast<float>(pos[m]);
            for (uint32_t h = 0u; h < n_heads; ++h) {
                const float* src = x_in + (static_cast<size_t>(m) * n_heads + h) * head_dim;
                float* dst = out + (static_cast<size_t>(m) * n_heads + h) * head_dim;

                float theta_base = p0;
                if (is_mrope || is_vision) {
                    theta_base = p0;
                }
                if (ext_factor == 0.0f && !is_neox && !freq_factors_or_null) {
                    float theta = theta_base;
                    for (uint32_t i = 0u; i < eff_dims; i += 2u) {
                        const float ang = theta * freq_scale;
                        const float c = std::cos(ang) * mscale;
                        const float s = std::sin(ang) * mscale;
                        const float x0 = src[i];
                        const float x1 = src[i + 1u];
                        dst[i]      = x0 * c - x1 * s;
                        dst[i + 1u] = x0 * s + x1 * c;
                        theta *= theta_scale;
                    }
                } else {
                    float theta_extrap = theta_base;
                    for (uint32_t i = 0u; i < eff_dims; i += 2u) {
                        const float ff = freq_factors_or_null ? freq_factors_or_null[i / 2u] : 1.0f;
                        const float inv_ff = (ff != 0.0f) ? (1.0f / ff) : 1.0f;
                        const float f_extrap = theta_extrap * inv_ff;
                        float ang = f_extrap * freq_scale;
                        if (ext_factor != 0.0f) {
                            const float f_interp = freq_scale * f_extrap;
                            const float ramp = yarn_ramp(corr_low, corr_high, i) * ext_factor;
                            ang = f_interp * (1.0f - ramp) + f_extrap * ramp;
                        }
                        const float c = std::cos(ang) * mscale;
                        const float s = std::sin(ang) * mscale;
                        if (is_neox || is_vision) {
                            const uint32_t i0 = i / 2u;
                            const uint32_t i1 = i0 + half;
                            const float x0 = src[i0];
                            const float x1 = src[i1];
                            dst[i0] = x0 * c - x1 * s;
                            dst[i1] = x0 * s + x1 * c;
                        } else {
                            const float x0 = src[i];
                            const float x1 = src[i + 1u];
                            dst[i]      = x0 * c - x1 * s;
                            dst[i + 1u] = x0 * s + x1 * c;
                        }
                        theta_extrap *= theta_scale;
                    }
                }
                if (eff_dims < head_dim) {
                    std::memcpy(dst + eff_dims, src + eff_dims, static_cast<size_t>(head_dim - eff_dims) * sizeof(float));
                }
            }
        }
    };

    auto& pool = nexus::io::nexus_global_spin_pool();
    if (M >= 4u && static_cast<uint64_t>(M) * n_heads >= 32ull && pool.num_threads() > 1) {
        pool.parallel_for_steal_min(M, 4u, 2u, run_tokens);
    } else {
        run_tokens(0u, M);
    }
    return 1;
}

NEXUS_API int32_t nexus_ggml_try_qkv_nxq_f32(
    const uint8_t* wq,
    const uint8_t* wk,
    const uint8_t* wv,
    uint32_t q_rows,
    uint32_t k_rows,
    uint32_t v_rows,
    uint32_t cols,
    int32_t qtype,
    const NexusSparseOutliers* oq,
    const NexusSparseOutliers* ok,
    const NexusSparseOutliers* ov,
    const float* x_f32,
    uint32_t M,
    float* out_q,
    float* out_k,
    float* out_v
) {
    if (qtype != NEXUS_GGML_TYPE_NXQ4_H &&
        qtype != NEXUS_GGML_TYPE_NXQ2_H &&
        qtype != NEXUS_GGML_TYPE_NXQ2_E8) {
        return 0;
    }
    if (cols == 0u || (cols % 32u) != 0u) {
        return 0;
    }
    if (!x_f32 || M == 0u || (q_rows == 0u && k_rows == 0u && v_rows == 0u)) {
        return -1;
    }
    const int32_t rc = nexus_nxq_qkv_proj_f32(
        wq, wk, wv, q_rows, k_rows, v_rows, cols, qtype,
        x_f32, M, oq, ok, ov, out_q, out_k, out_v);
    return (rc < 0) ? rc : 1;
}

} // extern "C"
