#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace koliti::klt3 {

// IEEE 802.3 / ISO 3309 CRC32 (matches Python zlib.crc32(data, init) & 0xFFFFFFFF).
// Implemented with clean-room slice-by-8 lookup tables.
uint32_t crc32_update(uint32_t prev_crc, const void* data, size_t len) noexcept;
uint32_t crc32_compute(const void* data, size_t len) noexcept;
uint32_t fast_crc32c_hw(const void* data, size_t len) noexcept;

// Clean-room FIPS 180-4 SHA-256 streaming hasher.
class Sha256 {
public:
    Sha256() noexcept;

    void reset() noexcept;
    void update(const void* data, size_t len) noexcept;
    std::array<uint8_t, 32> finalize() noexcept;
    std::string finalize_hex();

private:
    void transform(const uint8_t block[64]) noexcept;

    uint32_t state_[8];
    uint64_t bit_count_;
    uint8_t buffer_[64];
    size_t buffer_len_;
};

std::string sha256_hex(const void* data, size_t len);
std::string bytes_to_hex(const uint8_t* data, size_t len);

}  // namespace koliti::klt3
