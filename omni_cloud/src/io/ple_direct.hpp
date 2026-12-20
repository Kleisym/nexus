#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "io/unbuffered_iocp.hpp"

namespace koliti::io {

struct PleGeometry {
    uint64_t section_offset = 0;  // 4 KiB-aligned SEC_PLE start offset in .klt file
    uint64_t section_size = 0;    // Exact byte size of SEC_PLE
    uint32_t n_rows = 0;          // Vocabulary/hash-bucket rows (e.g. 320,001,536 for Qwen3.8 N-gram PLE)
    uint32_t row_bytes = 0;       // Byte stride per row (e.g. 90 B IQ4_NL packed row)
    uint32_t ggml_type = 20;      // GGML_TYPE_IQ4_NL = 20
};

// Clean-room O(1) Direct-I/O IQ4_NL Per-Layer Embedding (PLE) row reader
// with a bounded (~24 MiB) bit-exact direct-mapped RAM cache to eliminate repeated NVMe reads.
class PleDirectReader {
public:
    PleDirectReader() noexcept = default;
    PleDirectReader(const PleDirectReader&) = delete;
    PleDirectReader& operator=(const PleDirectReader&) = delete;

    bool init(const UnbufferedIocpReader* reader, const PleGeometry& geom, std::string* err_out = nullptr);

    bool is_ready() const noexcept { return reader_ != nullptr && geom_.n_rows > 0 && geom_.row_bytes > 0; }
    const PleGeometry& geometry() const noexcept { return geom_; }

    // O(1) cached/Direct-I/O read of a single token row into dst (>= row_bytes).
    bool read_row(uint32_t token_id, uint8_t* dst, std::string* err_out = nullptr) const;

    // Concurrent QD32 Direct-I/O batch read of N token rows into contiguous dst (count * row_bytes).
    // Resolves hot rows from RAM cache in O(1) and submits Direct-I/O ONLY for cache misses.
    bool read_rows_batch(const uint32_t* token_ids, size_t count, uint8_t* dst_contiguous,
                         uint32_t max_qd = 32, std::string* err_out = nullptr) const;

    uint64_t cache_hits() const noexcept { return cache_hits_.load(std::memory_order_relaxed); }
    uint64_t cache_misses() const noexcept { return cache_misses_.load(std::memory_order_relaxed); }
    uint32_t cache_slots() const noexcept { return cache_slots_; }

    // Clean-room IQ4_NL dequantization (18 bytes per 32 weights -> FP32).
    static void dequantize_iq4_nl_row(const uint8_t* src, float* dst, size_t n_elements) noexcept;
    static float fp16_to_fp32(uint16_t h) noexcept;

private:
    static constexpr uint32_t kEmptyTag = UINT32_MAX;
    static constexpr size_t kMaxCacheBytes = 24u * 1024u * 1024u;  // 24 MiB cap (~262K x 90 B N-gram rows)

    uint32_t slot_for(uint32_t token_id) const noexcept {
        return (token_id * 2654435761u) & cache_mask_;
    }

    const UnbufferedIocpReader* reader_ = nullptr;
    PleGeometry geom_{};

    uint32_t cache_slots_ = 0;
    uint32_t cache_mask_ = 0;
    mutable std::mutex cache_mu_;
    mutable std::vector<uint32_t> cache_tags_;
    mutable std::vector<uint8_t> cache_data_;
    mutable std::atomic<uint64_t> cache_hits_{0};
    mutable std::atomic<uint64_t> cache_misses_{0};
};

}  // namespace koliti::io
