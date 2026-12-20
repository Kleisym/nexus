#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "klt3/klt3_format.hpp"

namespace koliti::io {

// RAII 4 KiB-page-aligned buffer backed by VirtualAlloc for Win32 FILE_FLAG_NO_BUFFERING DMA.
class SectorBuffer {
public:
    SectorBuffer() noexcept = default;
    explicit SectorBuffer(size_t min_bytes);
    ~SectorBuffer();

    SectorBuffer(const SectorBuffer&) = delete;
    SectorBuffer& operator=(const SectorBuffer&) = delete;

    SectorBuffer(SectorBuffer&& other) noexcept;
    SectorBuffer& operator=(SectorBuffer&& other) noexcept;

    bool ensure_capacity(size_t min_bytes) noexcept;
    void reset() noexcept;

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t capacity() const noexcept { return cap_; }
    bool empty() const noexcept { return ptr_ == nullptr || cap_ == 0; }

private:
    uint8_t* ptr_ = nullptr;
    size_t cap_ = 0;
};

struct IoReadReq {
    uint64_t offset = 0;
    uint32_t length = 0;
    uint8_t* dst = nullptr;
    // If true and offset/dst/dst_cap are 4 KiB-aligned with dst_cap >= align_up(length, 4096),
    // ReadFile writes directly into dst without a bounce copy.
    size_t dst_cap = 0;
};

// Ironclad Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED reader.
// ZERO fopen, ZERO CreateFileMapping, ZERO OS page-cache pollution.
class UnbufferedIocpReader {
public:
    UnbufferedIocpReader() noexcept;
    ~UnbufferedIocpReader();

    UnbufferedIocpReader(const UnbufferedIocpReader&) = delete;
    UnbufferedIocpReader& operator=(const UnbufferedIocpReader&) = delete;

    bool open_utf8(const std::string& path, std::string* err_out = nullptr);
    bool open_wide(const std::wstring& path, std::string* err_out = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return file_handle_ != nullptr; }
    uint64_t file_size() const noexcept { return file_size_; }
    const std::string& path_utf8() const noexcept { return path_utf8_; }

    // Arbitrary-offset unbuffered read using an internal 4 KiB-aligned bounce buffer.
    // Safe to call concurrently; serializes bounce-buffer access internally.
    bool read_exact(uint64_t offset, void* dst, size_t nbytes, std::string* err_out = nullptr) const;

    // Concurrent QD32 overlapped IOCP batch read.
    bool read_batch(const IoReadReq* reqs, size_t count, uint32_t max_qd = 32,
                    std::string* err_out = nullptr) const;

    bool read_batch(const std::vector<IoReadReq>& reqs, uint32_t max_qd = 32,
                    std::string* err_out = nullptr) const {
        return read_batch(reqs.data(), reqs.size(), max_qd, err_out);
    }

    // Raw Win32 HANDLE access for DmaRing / advanced IOCP pipelines (void* avoids leaking windows.h).
    void* native_file_handle() const noexcept { return file_handle_; }

    static std::wstring utf8_to_wide(const std::string& s);

private:
    struct BatchPool;

    void* file_handle_ = nullptr;
    void* iocp_handle_ = nullptr;
    void* sync_event_ = nullptr;
    uint64_t file_size_ = 0;
    std::string path_utf8_;
    mutable std::mutex sync_mu_;
    mutable SectorBuffer sync_bounce_;
    mutable std::mutex batch_mu_;
    mutable std::unique_ptr<BatchPool> batch_pool_;
};

// Bounded-RAM sequential unbuffered reader over a byte range [start_offset, start_offset + length).
// Uses a single 4 KiB-aligned bounce buffer (default 4 MiB) for streaming CRC32 / SHA-256 / GGUF parsing.
class UnbufferedSeqReader {
public:
    UnbufferedSeqReader(const UnbufferedIocpReader& reader,
                        uint64_t base_offset,
                        uint64_t span_length,
                        size_t chunk_bytes = 4 * 1024 * 1024);

    uint64_t pos() const noexcept { return rel_pos_; }
    uint64_t remaining() const noexcept { return (rel_pos_ <= span_len_) ? (span_len_ - rel_pos_) : 0; }
    uint64_t size() const noexcept { return span_len_; }

    bool seek(uint64_t rel_offset) noexcept;
    bool skip(uint64_t delta) noexcept;
    bool read(void* dst, size_t nbytes, std::string* err_out = nullptr);

    // Zero-copy view into next buffered chunk (up to chunk_bytes) for fast streaming hashes.
    bool next_chunk(const uint8_t*& out_ptr, size_t& out_len, std::string* err_out = nullptr);

private:
    bool refill(std::string* err_out);

    const UnbufferedIocpReader& reader_;
    uint64_t base_offset_ = 0;
    uint64_t span_len_ = 0;
    uint64_t rel_pos_ = 0;
    size_t chunk_bytes_ = 0;

    SectorBuffer buf_;
    uint64_t buf_file_off_ = 0;
    size_t buf_valid_ = 0;
};

}  // namespace koliti::io
