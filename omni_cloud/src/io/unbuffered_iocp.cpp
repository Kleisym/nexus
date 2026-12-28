#include "io/unbuffered_iocp.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace nexus::io {

#ifdef _WIN32
namespace {

std::string format_win32_error(const char* op, DWORD err) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s failed (Win32 error %lu)", op, static_cast<unsigned long>(err));
    return std::string(buf);
}

struct BatchOpContext {
    OVERLAPPED ov;
    uint32_t slot_idx;
    size_t req_idx;
    uint32_t head_skip;
    uint32_t copy_len;
    bool direct_dst;
    SectorBuffer bounce;
};

}  // namespace

struct UnbufferedIocpReader::BatchPool {
    static constexpr uint32_t kMaxSlots = 64u;
    std::vector<BatchOpContext> slots;
    std::vector<uint32_t> free_slots;
};

SectorBuffer::SectorBuffer(size_t min_bytes) {
    ensure_capacity(min_bytes);
}

SectorBuffer::~SectorBuffer() {
    reset();
}

SectorBuffer::SectorBuffer(SectorBuffer&& other) noexcept
    : ptr_(other.ptr_), cap_(other.cap_) {
    other.ptr_ = nullptr;
    other.cap_ = 0;
}

SectorBuffer& SectorBuffer::operator=(SectorBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = other.ptr_;
        cap_ = other.cap_;
        other.ptr_ = nullptr;
        other.cap_ = 0;
    }
    return *this;
}

bool SectorBuffer::ensure_capacity(size_t min_bytes) noexcept {
    if (min_bytes == 0) {
        return true;
    }
    const size_t aligned = static_cast<size_t>(klt3::align_up(min_bytes, klt3::kSectorSize));
    if (ptr_ != nullptr && cap_ >= aligned) {
        return true;
    }
    void* mem = VirtualAlloc(nullptr, aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!mem) {
        return false;
    }
    reset();
    ptr_ = static_cast<uint8_t*>(mem);
    cap_ = aligned;
    return true;
}

void SectorBuffer::reset() noexcept {
    if (ptr_ != nullptr) {
        VirtualFree(ptr_, 0, MEM_RELEASE);
        ptr_ = nullptr;
        cap_ = 0;
    }
}

UnbufferedIocpReader::UnbufferedIocpReader() noexcept = default;

UnbufferedIocpReader::~UnbufferedIocpReader() {
    close();
}

std::wstring UnbufferedIocpReader::utf8_to_wide(const std::string& s) {
    if (s.empty()) {
        return {};
    }
    const int needed = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (needed <= 0) {
        return {};
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), needed);
    return out;
}

bool UnbufferedIocpReader::open_utf8(const std::string& path, std::string* err_out) {
    path_utf8_ = path;
    const std::wstring wpath = utf8_to_wide(path);
    if (wpath.empty()) {
        if (err_out) *err_out = "Empty or invalid UTF-8 file path";
        return false;
    }
    return open_wide(wpath, err_out);
}

bool UnbufferedIocpReader::open_wide(const std::wstring& path, std::string* err_out) {
    close();

    // Ironclad unbuffered overlapped Direct-I/O handle (ZERO OS file cache, ZERO mmap).
    HANDLE hf = CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
        nullptr);
    if (hf == INVALID_HANDLE_VALUE) {
        if (err_out) *err_out = format_win32_error("CreateFileW(NO_BUFFERING|OVERLAPPED)", GetLastError());
        return false;
    }

    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(hf, &sz)) {
        const DWORD e = GetLastError();
        CloseHandle(hf);
        if (err_out) *err_out = format_win32_error("GetFileSizeEx", e);
        return false;
    }

    HANDLE iocp = CreateIoCompletionPort(hf, nullptr, 1, 0);
    if (!iocp) {
        const DWORD e = GetLastError();
        CloseHandle(hf);
        if (err_out) *err_out = format_win32_error("CreateIoCompletionPort", e);
        return false;
    }

    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) {
        const DWORD e = GetLastError();
        CloseHandle(iocp);
        CloseHandle(hf);
        if (err_out) *err_out = format_win32_error("CreateEventW", e);
        return false;
    }

    file_handle_ = hf;
    iocp_handle_ = iocp;
    sync_event_ = ev;
    file_size_ = static_cast<uint64_t>(sz.QuadPart);
    return true;
}

void UnbufferedIocpReader::close() noexcept {
    if (sync_event_) {
        CloseHandle(static_cast<HANDLE>(sync_event_));
        sync_event_ = nullptr;
    }
    if (iocp_handle_) {
        CloseHandle(static_cast<HANDLE>(iocp_handle_));
        iocp_handle_ = nullptr;
    }
    if (file_handle_) {
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
    file_size_ = 0;
    {
        std::lock_guard<std::mutex> lock(sync_mu_);
        sync_bounce_.reset();
    }
    {
        std::lock_guard<std::mutex> lock(batch_mu_);
        batch_pool_.reset();
    }
}

bool UnbufferedIocpReader::read_exact(uint64_t offset, void* dst, size_t nbytes, std::string* err_out) const {
    if (nbytes == 0) {
        return true;
    }
    if (!file_handle_ || !dst) {
        if (err_out) *err_out = "UnbufferedIocpReader not open or null destination";
        return false;
    }
    if (offset > file_size_ || nbytes > (file_size_ - offset)) {
        if (err_out) *err_out = "Read out of bounds of file_size";
        return false;
    }

    std::lock_guard<std::mutex> lock(sync_mu_);

    constexpr size_t kMaxChunk = 8u * 1024u * 1024u;  // 8 MiB sector-aligned chunks
    auto* out_ptr = static_cast<uint8_t*>(dst);
    uint64_t cur_off = offset;
    size_t remaining = nbytes;

    while (remaining > 0) {
        const uint64_t aligned_off = klt3::align_down(cur_off, klt3::kSectorSize);
        const size_t head_skip = static_cast<size_t>(cur_off - aligned_off);
        const size_t max_payload = kMaxChunk - head_skip;
        const size_t step = std::min(remaining, max_payload);
        const size_t aligned_len = static_cast<size_t>(klt3::align_up(head_skip + step, klt3::kSectorSize));

        if (!sync_bounce_.ensure_capacity(aligned_len)) {
            if (err_out) *err_out = "VirtualAlloc failed for sync bounce buffer";
            return false;
        }

        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
        // Low bit set on hEvent suppresses IOCP posting for this synchronous helper call.
        ResetEvent(static_cast<HANDLE>(sync_event_));
        ov.hEvent = reinterpret_cast<HANDLE>(reinterpret_cast<uintptr_t>(sync_event_) | 1ull);

        DWORD transferred = 0;
        const BOOL ok = ReadFile(
            static_cast<HANDLE>(file_handle_),
            sync_bounce_.data(),
            static_cast<DWORD>(aligned_len),
            nullptr,
            &ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                if (err_out) *err_out = format_win32_error("ReadFile(sync_unbuffered)", err);
                return false;
            }
        }
        if (!GetOverlappedResult(static_cast<HANDLE>(file_handle_), &ov, &transferred, TRUE)) {
            const DWORD err = GetLastError();
            if (err_out) *err_out = format_win32_error("GetOverlappedResult", err);
            return false;
        }
        if (transferred < head_skip + step) {
            if (err_out) *err_out = "Short unbuffered read before EOF";
            return false;
        }

        std::memcpy(out_ptr, sync_bounce_.data() + head_skip, step);
        out_ptr += step;
        cur_off += step;
        remaining -= step;
    }

    return true;
}

bool UnbufferedIocpReader::read_batch(const IoReadReq* reqs, size_t count, uint32_t max_qd,
                                      std::string* err_out) const {
    if (count == 0) {
        return true;
    }
    std::lock_guard<std::mutex> batch_lock(batch_mu_);
    if (!file_handle_ || !iocp_handle_ || !reqs) {
        if (err_out) *err_out = "UnbufferedIocpReader not open or null request array";
        return false;
    }

    const uint32_t qd = std::clamp<uint32_t>(max_qd == 0 ? 32u : max_qd, 1u, BatchPool::kMaxSlots);
    const uint32_t n_slots = static_cast<uint32_t>(std::min<size_t>(qd, count));

    if (!batch_pool_) {
        batch_pool_ = std::make_unique<BatchPool>();
        batch_pool_->slots.reserve(BatchPool::kMaxSlots);
        batch_pool_->free_slots.reserve(BatchPool::kMaxSlots);
    }
    if (batch_pool_->slots.size() < n_slots) {
        batch_pool_->slots.resize(n_slots);
    }
    auto& slots = batch_pool_->slots;
    auto& free_slots = batch_pool_->free_slots;
    free_slots.clear();
    for (uint32_t i = 0; i < n_slots; ++i) {
        slots[i].slot_idx = i;
        free_slots.push_back(i);
    }

    size_t next_req = 0;
    size_t inflight = 0;
    bool failed = false;
    std::string first_err;

    auto submit_one = [&](uint32_t sidx, size_t ridx) -> bool {
        const IoReadReq& r = reqs[ridx];
        if (r.length == 0) {
            return true;
        }
        if (!r.dst || r.offset > file_size_ || r.length > (file_size_ - r.offset)) {
            first_err = "Batch read request out of bounds or null dst";
            return false;
        }
        const uint64_t aligned_off = klt3::align_down(r.offset, klt3::kSectorSize);
        const uint32_t head_skip = static_cast<uint32_t>(r.offset - aligned_off);
        const size_t aligned_len = static_cast<size_t>(klt3::align_up(static_cast<uint64_t>(head_skip) + r.length, klt3::kSectorSize));
        if (aligned_len > 0x7FFFF000u) {
            first_err = "Single batch read exceeds 2 GiB";
            return false;
        }

        BatchOpContext& ctx = slots[sidx];
        std::memset(&ctx.ov, 0, sizeof(ctx.ov));
        ctx.ov.Offset = static_cast<DWORD>(aligned_off & 0xFFFFFFFFull);
        ctx.ov.OffsetHigh = static_cast<DWORD>(aligned_off >> 32);
        ctx.req_idx = ridx;
        ctx.head_skip = head_skip;
        ctx.copy_len = r.length;

        const bool can_direct =
            (head_skip == 0) &&
            ((reinterpret_cast<uintptr_t>(r.dst) & (klt3::kSectorSize - 1)) == 0) &&
            (r.dst_cap >= aligned_len);

        uint8_t* io_dst = nullptr;
        if (can_direct) {
            ctx.direct_dst = true;
            io_dst = r.dst;
        } else {
            ctx.direct_dst = false;
            if (!ctx.bounce.ensure_capacity(aligned_len)) {
                first_err = "VirtualAlloc failed for IOCP batch bounce slot";
                return false;
            }
            io_dst = ctx.bounce.data();
        }

        const BOOL ok = ReadFile(
            static_cast<HANDLE>(file_handle_),
            io_dst,
            static_cast<DWORD>(aligned_len),
            nullptr,
            &ctx.ov);
        if (!ok) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                first_err = format_win32_error("ReadFile(IOCP batch)", err);
                return false;
            }
        }
        ++inflight;
        return true;
    };

    OVERLAPPED_ENTRY entries[BatchPool::kMaxSlots];
    while ((next_req < count && !failed) || inflight > 0) {
        while (!failed && next_req < count && !free_slots.empty()) {
            const uint32_t sidx = free_slots.back();
            free_slots.pop_back();
            const size_t ridx = next_req++;
            if (reqs[ridx].length == 0) {
                free_slots.push_back(sidx);
                continue;
            }
            if (!submit_one(sidx, ridx)) {
                free_slots.push_back(sidx);
                failed = true;
                break;
            }
        }

        if (inflight == 0) {
            break;
        }

        ULONG removed = 0;
        const BOOL got = GetQueuedCompletionStatusEx(
            static_cast<HANDLE>(iocp_handle_),
            entries,
            static_cast<ULONG>(std::min<size_t>(BatchPool::kMaxSlots, inflight)),
            &removed,
            INFINITE,
            FALSE);
        if (!got) {
            if (!failed) {
                first_err = format_win32_error("GetQueuedCompletionStatusEx", GetLastError());
                failed = true;
            }
            CancelIoEx(static_cast<HANDLE>(file_handle_), nullptr);
            break;
        }

        for (ULONG i = 0; i < removed; ++i) {
            auto* ctx = reinterpret_cast<BatchOpContext*>(entries[i].lpOverlapped);
            if (!ctx) {
                continue;
            }
            --inflight;
            const DWORD xfer = entries[i].dwNumberOfBytesTransferred;
            if (!failed) {
                if (ctx->ov.Internal != 0 && xfer < ctx->head_skip + ctx->copy_len) {
                    first_err = "IOCP read failed with NTSTATUS error";
                    failed = true;
                } else if (xfer < ctx->head_skip + ctx->copy_len) {
                    first_err = "IOCP short read";
                    failed = true;
                } else if (!ctx->direct_dst) {
                    std::memcpy(reqs[ctx->req_idx].dst, ctx->bounce.data() + ctx->head_skip, ctx->copy_len);
                }
            }
            free_slots.push_back(ctx->slot_idx);
        }
    }

    if (failed && err_out) {
        *err_out = first_err;
    }
    return !failed;
}

#else

struct UnbufferedIocpReader::BatchPool {};

SectorBuffer::SectorBuffer(size_t min_bytes) {
    ensure_capacity(min_bytes);
}

SectorBuffer::~SectorBuffer() {
    reset();
}

SectorBuffer::SectorBuffer(SectorBuffer&& other) noexcept
    : ptr_(other.ptr_), cap_(other.cap_) {
    other.ptr_ = nullptr;
    other.cap_ = 0;
}

SectorBuffer& SectorBuffer::operator=(SectorBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_ = other.ptr_;
        cap_ = other.cap_;
        other.ptr_ = nullptr;
        other.cap_ = 0;
    }
    return *this;
}

bool SectorBuffer::ensure_capacity(size_t min_bytes) noexcept {
    if (min_bytes == 0) return true;
    const size_t aligned = static_cast<size_t>(klt3::align_up(min_bytes, klt3::kSectorSize));
    if (ptr_ != nullptr && cap_ >= aligned) return true;
    void* mem = nullptr;
    if (posix_memalign(&mem, klt3::kSectorSize, aligned) != 0 || !mem) return false;
    reset();
    ptr_ = static_cast<uint8_t*>(mem);
    cap_ = aligned;
    return true;
}

void SectorBuffer::reset() noexcept {
    if (ptr_ != nullptr) {
        std::free(ptr_);
        ptr_ = nullptr;
        cap_ = 0;
    }
}

UnbufferedIocpReader::UnbufferedIocpReader() noexcept = default;

UnbufferedIocpReader::~UnbufferedIocpReader() {
    close();
}

std::wstring UnbufferedIocpReader::utf8_to_wide(const std::string& s) {
    std::wstring out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<wchar_t>(c));
    return out;
}

bool UnbufferedIocpReader::open_utf8(const std::string& path, std::string* err_out) {
    close();
    path_utf8_ = path;
    if (path.empty()) {
        if (err_out) *err_out = "Empty file path";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err_out) *err_out = std::string("open failed: ") + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        ::close(fd);
        if (err_out) *err_out = std::string("fstat failed: ") + std::strerror(e);
        return false;
    }
    file_handle_ = reinterpret_cast<void*>(static_cast<intptr_t>(fd + 1));
    file_size_ = static_cast<uint64_t>(st.st_size);
    return true;
}

bool UnbufferedIocpReader::open_wide(const std::wstring& path, std::string* err_out) {
    std::string utf8;
    utf8.reserve(path.size());
    for (wchar_t ch : path) utf8.push_back(static_cast<char>(ch));
    return open_utf8(utf8, err_out);
}

void UnbufferedIocpReader::close() noexcept {
    if (file_handle_) {
        const int fd = static_cast<int>(reinterpret_cast<intptr_t>(file_handle_) - 1);
        if (fd >= 0) ::close(fd);
        file_handle_ = nullptr;
    }
    iocp_handle_ = nullptr;
    sync_event_ = nullptr;
    file_size_ = 0;
    std::lock_guard<std::mutex> lock(sync_mu_);
    sync_bounce_.reset();
}

bool UnbufferedIocpReader::read_exact(uint64_t offset, void* dst, size_t nbytes, std::string* err_out) const {
    if (nbytes == 0) return true;
    if (!file_handle_ || !dst) {
        if (err_out) *err_out = "UnbufferedIocpReader not open or null destination";
        return false;
    }
    if (offset > file_size_ || nbytes > (file_size_ - offset)) {
        if (err_out) *err_out = "Read out of bounds of file_size";
        return false;
    }
    const int fd = static_cast<int>(reinterpret_cast<intptr_t>(file_handle_) - 1);
    auto* out_ptr = static_cast<uint8_t*>(dst);
    uint64_t cur_off = offset;
    size_t remaining = nbytes;
    while (remaining > 0) {
        const ssize_t got = ::pread(fd, out_ptr, remaining, static_cast<off_t>(cur_off));
        if (got < 0) {
            if (errno == EINTR) continue;
            if (err_out) *err_out = std::string("pread failed: ") + std::strerror(errno);
            return false;
        }
        if (got == 0) {
            if (err_out) *err_out = "Short pread before EOF";
            return false;
        }
        out_ptr += got;
        cur_off += static_cast<uint64_t>(got);
        remaining -= static_cast<size_t>(got);
    }
    return true;
}

bool UnbufferedIocpReader::read_batch(const IoReadReq* reqs, size_t count, uint32_t /*max_qd*/,
                                      std::string* err_out) const {
    if (count == 0) return true;
    if (!reqs) {
        if (err_out) *err_out = "Null request array";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (reqs[i].length == 0) continue;
        if (!read_exact(reqs[i].offset, reqs[i].dst, reqs[i].length, err_out)) return false;
    }
    return true;
}

#endif

UnbufferedSeqReader::UnbufferedSeqReader(const UnbufferedIocpReader& reader,
                                         uint64_t base_offset,
                                         uint64_t span_length,
                                         size_t chunk_bytes)
    : reader_(reader),
      base_offset_(base_offset),
      span_len_(span_length),
      rel_pos_(0),
      chunk_bytes_(static_cast<size_t>(klt3::align_up(std::max<size_t>(chunk_bytes, klt3::kSectorSize), klt3::kSectorSize))),
      buf_(chunk_bytes_) {}

bool UnbufferedSeqReader::seek(uint64_t rel_offset) noexcept {
    if (rel_offset > span_len_) {
        return false;
    }
    rel_pos_ = rel_offset;
    return true;
}

bool UnbufferedSeqReader::skip(uint64_t delta) noexcept {
    if (delta > remaining()) {
        return false;
    }
    rel_pos_ += delta;
    return true;
}

bool UnbufferedSeqReader::refill(std::string* err_out) {
    if (rel_pos_ >= span_len_) {
        buf_valid_ = 0;
        return true;
    }
    const uint64_t abs_pos = base_offset_ + rel_pos_;
    const uint64_t aligned_off = klt3::align_down(abs_pos, klt3::kSectorSize);
    const uint64_t max_avail = (reader_.file_size() > aligned_off) ? (reader_.file_size() - aligned_off) : 0;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(chunk_bytes_, max_avail));
    if (want == 0) {
        if (err_out) *err_out = "Unexpected EOF in UnbufferedSeqReader::refill";
        return false;
    }
    if (!buf_.ensure_capacity(want)) {
        if (err_out) *err_out = "VirtualAlloc failed in UnbufferedSeqReader";
        return false;
    }
    if (!reader_.read_exact(aligned_off, buf_.data(), want, err_out)) {
        return false;
    }
    buf_file_off_ = aligned_off;
    buf_valid_ = want;
    return true;
}

bool UnbufferedSeqReader::next_chunk(const uint8_t*& out_ptr, size_t& out_len, std::string* err_out) {
    out_ptr = nullptr;
    out_len = 0;
    if (rel_pos_ >= span_len_) {
        return true;
    }
    const uint64_t abs_pos = base_offset_ + rel_pos_;
    if (buf_valid_ == 0 || abs_pos < buf_file_off_ || abs_pos >= buf_file_off_ + buf_valid_) {
        if (!refill(err_out)) {
            return false;
        }
    }
    const size_t off_in_buf = static_cast<size_t>(abs_pos - buf_file_off_);
    const size_t avail_in_buf = buf_valid_ - off_in_buf;
    const size_t take = static_cast<size_t>(std::min<uint64_t>(avail_in_buf, remaining()));
    out_ptr = buf_.data() + off_in_buf;
    out_len = take;
    rel_pos_ += take;
    return true;
}

bool UnbufferedSeqReader::read(void* dst, size_t nbytes, std::string* err_out) {
    if (nbytes == 0) {
        return true;
    }
    if (nbytes > remaining()) {
        if (err_out) *err_out = "UnbufferedSeqReader::read past end of section";
        return false;
    }
    auto* out = static_cast<uint8_t*>(dst);
    size_t left = nbytes;
    while (left > 0) {
        const uint64_t abs_pos = base_offset_ + rel_pos_;
        if (buf_valid_ == 0 || abs_pos < buf_file_off_ || abs_pos >= buf_file_off_ + buf_valid_) {
            if (!refill(err_out)) {
                return false;
            }
        }
        const size_t off_in_buf = static_cast<size_t>(abs_pos - buf_file_off_);
        const size_t avail = buf_valid_ - off_in_buf;
        const size_t take = std::min(left, avail);
        std::memcpy(out, buf_.data() + off_in_buf, take);
        out += take;
        rel_pos_ += take;
        left -= take;
    }
    return true;
}

}  // namespace nexus::io
