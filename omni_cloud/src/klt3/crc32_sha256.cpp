#include "klt3/crc32_sha256.hpp"

#include <cstring>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace koliti::klt3 {

namespace {

struct Crc32Tables {
    uint32_t t[8][256];

    constexpr Crc32Tables() noexcept : t{} {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = t[0][i];
            for (int slice = 1; slice < 8; ++slice) {
                c = t[0][c & 0xFFu] ^ (c >> 8);
                t[slice][i] = c;
            }
        }
    }
};

constexpr Crc32Tables kCrc32Tables{};

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32_be(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

}  // namespace

uint32_t crc32_update(uint32_t prev_crc, const void* data, size_t len) noexcept {
    if (!data || len == 0) {
        return prev_crc;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~prev_crc;

    // Align pointer to 8-byte boundary for slice-by-8 bulk loop
    while (len > 0 && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        crc = kCrc32Tables.t[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
        --len;
    }

    while (len >= 8) {
        const uint32_t lo = crc ^ load_u32_le(p);
        const uint32_t hi = load_u32_le(p + 4);
        crc = kCrc32Tables.t[7][lo & 0xFFu] ^
              kCrc32Tables.t[6][(lo >> 8) & 0xFFu] ^
              kCrc32Tables.t[5][(lo >> 16) & 0xFFu] ^
              kCrc32Tables.t[4][(lo >> 24) & 0xFFu] ^
              kCrc32Tables.t[3][hi & 0xFFu] ^
              kCrc32Tables.t[2][(hi >> 8) & 0xFFu] ^
              kCrc32Tables.t[1][(hi >> 16) & 0xFFu] ^
              kCrc32Tables.t[0][(hi >> 24) & 0xFFu];
        p += 8;
        len -= 8;
    }

    while (len > 0) {
        crc = kCrc32Tables.t[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
        --len;
    }

    return ~crc;
}

uint32_t crc32_compute(const void* data, size_t len) noexcept {
    return crc32_update(0u, data, len);
}

Sha256::Sha256() noexcept {
    reset();
}

void Sha256::reset() noexcept {
    state_[0] = 0x6a09e667u;
    state_[1] = 0xbb67ae85u;
    state_[2] = 0x3c6ef372u;
    state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu;
    state_[5] = 0x9b05688cu;
    state_[6] = 0x1f83d9abu;
    state_[7] = 0x5be0cd19u;
    bit_count_ = 0;
    buffer_len_ = 0;
}

void Sha256::transform(const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = load_u32_be(block + i * 4);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const void* data, size_t len) noexcept {
    if (!data || len == 0) {
        return;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    bit_count_ += static_cast<uint64_t>(len) * 8ull;

    if (buffer_len_ > 0) {
        const size_t take = (64u - buffer_len_ < len) ? (64u - buffer_len_) : len;
        std::memcpy(buffer_ + buffer_len_, p, take);
        buffer_len_ += take;
        p += take;
        len -= take;
        if (buffer_len_ == 64u) {
            transform(buffer_);
            buffer_len_ = 0;
        }
    }

    while (len >= 64u) {
        transform(p);
        p += 64u;
        len -= 64u;
    }

    if (len > 0) {
        std::memcpy(buffer_, p, len);
        buffer_len_ = len;
    }
}

std::array<uint8_t, 32> Sha256::finalize() noexcept {
    buffer_[buffer_len_++] = 0x80u;
    if (buffer_len_ > 56u) {
        std::memset(buffer_ + buffer_len_, 0, 64u - buffer_len_);
        transform(buffer_);
        buffer_len_ = 0;
    }
    std::memset(buffer_ + buffer_len_, 0, 56u - buffer_len_);
    for (int i = 0; i < 8; ++i) {
        buffer_[56 + i] = static_cast<uint8_t>((bit_count_ >> (56 - i * 8)) & 0xFFu);
    }
    transform(buffer_);

    std::array<uint8_t, 32> digest{};
    for (int i = 0; i < 8; ++i) {
        digest[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
    }
    reset();
    return digest;
}

std::string bytes_to_hex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2] = kHex[data[i] >> 4];
        out[i * 2 + 1] = kHex[data[i] & 0x0Fu];
    }
    return out;
}

std::string Sha256::finalize_hex() {
    const auto digest = finalize();
    return bytes_to_hex(digest.data(), digest.size());
}

std::string sha256_hex(const void* data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.finalize_hex();
}

namespace {

struct Crc32cTable {
    uint32_t t[256];

    constexpr Crc32cTable() noexcept : t{} {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
    }
};

constexpr Crc32cTable kCrc32cTable{};

inline bool cpu_has_sse42_crc32c() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    static const bool kSupported = []() noexcept {
        int info[4]{};
        __cpuid(info, 1);
        return (info[2] & (1 << 20)) != 0;
    }();
    return kSupported;
#else
    return false;
#endif
}

}  // namespace

uint32_t fast_crc32c_hw(const void* data, size_t len) noexcept {
    if (!data || len == 0u) return 0u;
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = 0xFFFFFFFFu;

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    if (cpu_has_sse42_crc32c()) {
#if defined(_M_X64)
        while (len >= 8u && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
            crc = _mm_crc32_u8(crc, *p++);
            --len;
        }
        uint64_t crc64 = crc;
        while (len >= 32u) {
            uint64_t v0, v1, v2, v3;
            std::memcpy(&v0, p, 8);
            std::memcpy(&v1, p + 8, 8);
            std::memcpy(&v2, p + 16, 8);
            std::memcpy(&v3, p + 24, 8);
            crc64 = _mm_crc32_u64(crc64, v0);
            crc64 = _mm_crc32_u64(crc64, v1);
            crc64 = _mm_crc32_u64(crc64, v2);
            crc64 = _mm_crc32_u64(crc64, v3);
            p += 32u;
            len -= 32u;
        }
        while (len >= 8u) {
            uint64_t v = 0;
            std::memcpy(&v, p, 8);
            crc64 = _mm_crc32_u64(crc64, v);
            p += 8u;
            len -= 8u;
        }
        crc = static_cast<uint32_t>(crc64);
#endif
        while (len >= 4u) {
            uint32_t v = 0;
            std::memcpy(&v, p, 4);
            crc = _mm_crc32_u32(crc, v);
            p += 4u;
            len -= 4u;
        }
        while (len > 0u) {
            crc = _mm_crc32_u8(crc, *p++);
            --len;
        }
        return ~crc;
    }
#endif

    for (size_t i = 0; i < len; ++i) {
        crc = kCrc32cTable.t[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
}

}  // namespace koliti::klt3
