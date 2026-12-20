#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace koliti::klt3 {

inline constexpr uint64_t kSectorSize = 4096;
inline constexpr uint32_t kKlt3Version = 3;
inline constexpr uint32_t kKlt3NumSections = 12;
inline constexpr char kKlt3Magic[8] = {'K', 'L', 'T', '3', '\0', '\0', '\0', '\0'};

inline constexpr uint32_t kQ2_0BlockBytes = 18;
inline constexpr uint32_t kQ2_0WeightsPerBlock = 64;
inline constexpr uint32_t kIq4NlBlockBytes = 18;
inline constexpr uint32_t kIq4NlWeightsPerBlock = 32;

inline constexpr char kKtzbMagic[4] = {'K', 'T', 'Z', 'B'};
inline constexpr char kDf2pMagic[4] = {'D', 'F', '2', 'P'};
inline constexpr char kGgufMagic[4] = {'G', 'G', 'U', 'F'};

constexpr uint64_t align_up(uint64_t value, uint64_t alignment = kSectorSize) noexcept {
    const uint64_t rem = value % alignment;
    return rem == 0 ? value : value + (alignment - rem);
}

constexpr uint64_t align_down(uint64_t value, uint64_t alignment = kSectorSize) noexcept {
    return value - (value % alignment);
}

constexpr bool is_sector_aligned(uint64_t value) noexcept {
    return (value & (kSectorSize - 1)) == 0;
}

enum class CodecId : uint8_t {
    RAW_COALESCED = 0,
    SPLIT_RANS_Q2_0 = 1,
    SPLIT_ZLIB_Q2_0 = 2,
    KOLITI_HADA_Q2_OUTLIER = 3,
    KLT3_LOSSLESS = 4,
    KOLITI_SUB1BIT = 5,
    KOLITI_TERNARY5 = 6,
    KLT7_QCE = 7,
    KLT8_Q3 = 8,
    KLT8_Q4 = 9,
    KLT9_SCQ_LM4_H64 = 10,
    KLT9_SCQ_LM3_H64 = 11,
    KLT9_SCQ_LM2_H64 = 12,
    KLT12_E8_256 = 13,
    KLT12_E8_256_64 = 14,
    KLT12_E8_16 = 15,
    KLT13_SPECTRAL = 16,
    NEXUS_BF16_X12 = 17,
};

inline constexpr bool is_nexus_x12_codec(CodecId c) noexcept {
    return c == CodecId::NEXUS_BF16_X12;
}

inline constexpr bool is_klt12_codec(CodecId c) noexcept {
    return c == CodecId::KLT12_E8_256 ||
           c == CodecId::KLT12_E8_256_64 ||
           c == CodecId::KLT12_E8_16;
}

inline constexpr bool is_klt13_codec(CodecId c) noexcept {
    return c == CodecId::KLT13_SPECTRAL;
}

inline const char* codec_name(CodecId c) noexcept {
    switch (c) {
        case CodecId::RAW_COALESCED: return "RAW_COALESCED";
        case CodecId::SPLIT_RANS_Q2_0: return "SPLIT_RANS_Q2_0";
        case CodecId::SPLIT_ZLIB_Q2_0: return "SPLIT_ZLIB_Q2_0";
        case CodecId::KOLITI_HADA_Q2_OUTLIER: return "KOLITI_HADA_Q2_OUTLIER";
        case CodecId::KLT3_LOSSLESS: return "KLT3_LOSSLESS";
        case CodecId::KOLITI_SUB1BIT: return "KOLITI_SUB1BIT";
        case CodecId::KOLITI_TERNARY5: return "KOLITI_TERNARY5";
        case CodecId::KLT7_QCE: return "KLT7_QCE";
        case CodecId::KLT8_Q3: return "KLT8_Q3";
        case CodecId::KLT8_Q4: return "KLT8_Q4";
        case CodecId::KLT9_SCQ_LM4_H64: return "KLT9_SCQ_LM4_H64";
        case CodecId::KLT9_SCQ_LM3_H64: return "KLT9_SCQ_LM3_H64";
        case CodecId::KLT9_SCQ_LM2_H64: return "KLT9_SCQ_LM2_H64";
        case CodecId::KLT12_E8_256: return "KLT12_E8_256";
        case CodecId::KLT12_E8_256_64: return "KLT12_E8_256_64";
        case CodecId::KLT12_E8_16: return "KLT12_E8_16";
        case CodecId::KLT13_SPECTRAL: return "KLT13_SPECTRAL";
        case CodecId::NEXUS_BF16_X12: return "NEXUS_BF16_X12";
        default: return "UNKNOWN";
    }
}

enum Klt3Flags : uint32_t {
    KLT3_FLAG_NONE = 0,
    KLT3_FLAG_LOSSLESS = 1u << 0,
    KLT3_FLAG_HAS_PLE = 1u << 1,
    KLT3_FLAG_HAS_DRAFTER = 1u << 2,
    KLT3_FLAG_HAS_VISION = 1u << 3,
    KLT3_FLAG_HAS_TOKENIZER = 1u << 4,
    KLT3_FLAG_HAS_PROFILE = 1u << 5,
    KLT3_FLAG_HAS_KOLITI_NEURAL = 1u << 6,
};

enum class Klt3SectionId : uint32_t {
    METADATA = 0,
    INDEX_TXT = 1,
    DENSE_BIN = 2,
    NATIVE_GGUF = 3,
    EXPERT_IDX = 4,
    EXPERTS = 5,
    PLE = 6,
    DRAFTER = 7,
    TOKENIZER = 8,
    PROFILE = 9,
    VISION = 10,
    KOLITI_NEURAL = 11,
};

inline const char* section_name(Klt3SectionId id) noexcept {
    switch (id) {
        case Klt3SectionId::METADATA: return "METADATA";
        case Klt3SectionId::INDEX_TXT: return "INDEX_TXT";
        case Klt3SectionId::DENSE_BIN: return "DENSE_BIN";
        case Klt3SectionId::NATIVE_GGUF: return "NATIVE_GGUF";
        case Klt3SectionId::EXPERT_IDX: return "EXPERT_IDX";
        case Klt3SectionId::EXPERTS: return "EXPERTS";
        case Klt3SectionId::PLE: return "PLE";
        case Klt3SectionId::DRAFTER: return "DRAFTER";
        case Klt3SectionId::TOKENIZER: return "TOKENIZER";
        case Klt3SectionId::PROFILE: return "PROFILE";
        case Klt3SectionId::VISION: return "VISION";
        case Klt3SectionId::KOLITI_NEURAL: return "KOLITI_NEURAL";
        default: return "UNKNOWN";
    }
}

#pragma pack(push, 4)

struct Klt3SectionEntry {
    uint64_t file_offset;
    uint64_t byte_length;
    uint32_t crc32;
    uint32_t flags;
};

struct Klt3Header {
    char magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t expert_used;
    uint32_t num_sections;
    Klt3SectionEntry sections[kKlt3NumSections];
    uint32_t header_crc32;
};

struct Klt3ExpertIndexEntry {
    uint16_t layer;
    uint16_t expert_id;
    uint8_t gu_type;
    uint8_t d_type;
    uint8_t codec_id;
    uint8_t flags;
    uint64_t file_offset;
    uint64_t disk_bytes;
    uint32_t raw_bytes;
    uint32_t raw_crc32;
    uint32_t disk_crc32;
    float static_heat;
    uint32_t gate_bytes;
    uint32_t up_bytes;
};

struct Klt3LosslessHeader {
    char magic[4];       // "KLT3"
    uint16_t version;    // 1
    uint16_t flags;      // 1 = RANS16
    uint32_t n_blocks;
    uint32_t crc32_raw;
    uint32_t len_plane_a;
    uint32_t len_plane_b;
    uint32_t len_plane_c;
    uint32_t reserved;
    uint16_t freq_exp5[32];
    uint16_t freq_qpair[16];
};

struct KtzbHeader {
    char magic[4];       // "KTZB"
    uint32_t count;
};

struct KtzbItemHeader {
    uint32_t name_len;
    uint32_t data_len;
    uint32_t crc32;
};

#pragma pack(pop)

// Exact wire-format verification against koliti_klt/spec.py & koliti_platform/klt3_codec.py
static_assert(sizeof(Klt3SectionEntry) == 24, "Klt3SectionEntry must be 24 bytes");
static_assert(offsetof(Klt3SectionEntry, file_offset) == 0);
static_assert(offsetof(Klt3SectionEntry, byte_length) == 8);
static_assert(offsetof(Klt3SectionEntry, crc32) == 16);
static_assert(offsetof(Klt3SectionEntry, flags) == 20);

static_assert(sizeof(Klt3Header) == 324, "Klt3Header must be 324 bytes");
static_assert(offsetof(Klt3Header, magic) == 0);
static_assert(offsetof(Klt3Header, version) == 8);
static_assert(offsetof(Klt3Header, flags) == 12);
static_assert(offsetof(Klt3Header, n_layers) == 16);
static_assert(offsetof(Klt3Header, n_experts) == 20);
static_assert(offsetof(Klt3Header, expert_used) == 24);
static_assert(offsetof(Klt3Header, num_sections) == 28);
static_assert(offsetof(Klt3Header, sections) == 32);
static_assert(offsetof(Klt3Header, header_crc32) == 320);

static_assert(sizeof(Klt3ExpertIndexEntry) == 48, "Klt3ExpertIndexEntry must be 48 bytes");
static_assert(offsetof(Klt3ExpertIndexEntry, layer) == 0);
static_assert(offsetof(Klt3ExpertIndexEntry, expert_id) == 2);
static_assert(offsetof(Klt3ExpertIndexEntry, gu_type) == 4);
static_assert(offsetof(Klt3ExpertIndexEntry, d_type) == 5);
static_assert(offsetof(Klt3ExpertIndexEntry, codec_id) == 6);
static_assert(offsetof(Klt3ExpertIndexEntry, flags) == 7);
static_assert(offsetof(Klt3ExpertIndexEntry, file_offset) == 8);
static_assert(offsetof(Klt3ExpertIndexEntry, disk_bytes) == 16);
static_assert(offsetof(Klt3ExpertIndexEntry, raw_bytes) == 24);
static_assert(offsetof(Klt3ExpertIndexEntry, raw_crc32) == 28);
static_assert(offsetof(Klt3ExpertIndexEntry, disk_crc32) == 32);
static_assert(offsetof(Klt3ExpertIndexEntry, static_heat) == 36);
static_assert(offsetof(Klt3ExpertIndexEntry, gate_bytes) == 40);
static_assert(offsetof(Klt3ExpertIndexEntry, up_bytes) == 44);

static_assert(sizeof(Klt3LosslessHeader) == 128, "Klt3LosslessHeader must be 128 bytes");
static_assert(offsetof(Klt3LosslessHeader, freq_exp5) == 32);
static_assert(offsetof(Klt3LosslessHeader, freq_qpair) == 96);

static_assert(sizeof(KtzbHeader) == 8);
static_assert(sizeof(KtzbItemHeader) == 12);

inline bool header_magic_ok(const Klt3Header& h) noexcept {
    return std::memcmp(h.magic, kKlt3Magic, 8) == 0;
}

}  // namespace koliti::klt3
