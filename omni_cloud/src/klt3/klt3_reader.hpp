#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "io/ple_direct.hpp"
#include "io/unbuffered_iocp.hpp"
#include "klt3/klt3_format.hpp"

namespace koliti::klt3 {

struct DenseIndexEntry {
    std::string name;
    int file_idx = 0;
    int kind = 0;
    uint64_t src_off = 0;
    uint64_t src_bytes = 0;
    uint64_t dst_off = 0;
    uint64_t dst_bytes = 0;
};

struct GgufTensorDesc {
    std::string name;
    uint32_t ndims = 0;
    uint64_t dims[4] = {0, 0, 0, 0};
    uint32_t ggml_type = 0;
    uint64_t rel_offset = 0;
    uint64_t nbytes = 0;
};

struct GgufSummary {
    bool parsed = false;
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    uint32_t alignment = 32;
    uint64_t data_start_rel = 0;
    std::string architecture;
    std::unordered_map<std::string, std::string> kv_strings;
    std::unordered_map<std::string, uint64_t> kv_uints;
    std::unordered_map<std::string, int64_t> kv_ints;
    std::unordered_map<std::string, double> kv_floats;
    std::unordered_map<std::string, std::vector<uint64_t>> kv_uint_arrays;
    std::vector<GgufTensorDesc> tensors;
};

struct KtzbMemberInfo {
    std::string name;
    uint64_t data_offset_in_section = 0;
    uint32_t data_len = 0;
    uint32_t expected_crc32 = 0;
    bool crc_ok = false;
};

struct DrafterHeaderInfo {
    bool present = false;
    std::string magic;
    uint32_t version = 0;
    uint32_t index_len = 0;
    uint64_t total_bytes = 0;
};

struct ProfileInfo {
    bool present = false;
    std::string magic;
    uint64_t total_bytes = 0;
};

struct SectionVerifyResult {
    Klt3SectionId id = Klt3SectionId::METADATA;
    bool present = false;
    uint64_t offset = 0;
    uint64_t size = 0;
    bool aligned_4k = true;
    uint32_t expected_crc32 = 0;
    uint32_t actual_crc32 = 0;
    bool crc_ok = true;
    std::string expected_sha256;
    std::string actual_sha256;
    bool sha_ok = true;
    bool ok = true;
};

// Clean-room unbuffered KLT3 single-file container reader.
// All I/O goes strictly through Win32 FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED.
class Klt3Reader {
public:
    Klt3Reader() = default;

    bool open(const std::string& path_utf8, std::string* err_out = nullptr);
    void close() noexcept;

    bool is_open() const noexcept { return io_.is_open(); }
    const io::UnbufferedIocpReader& io_reader() const noexcept { return io_; }
    const Klt3Header& header() const noexcept { return header_; }
    const Klt3SectionEntry& section(Klt3SectionId id) const noexcept {
        return header_.sections[static_cast<uint32_t>(id)];
    }

    const std::string& metadata_json() const noexcept { return metadata_json_; }
    const std::map<std::string, std::string>& expected_section_sha256() const noexcept {
        return section_sha256_;
    }
    const std::vector<DenseIndexEntry>& dense_index() const noexcept { return dense_index_; }
    const GgufSummary& native_gguf() const noexcept { return gguf_; }
    const std::vector<Klt3ExpertIndexEntry>& experts() const noexcept { return experts_; }
    const std::vector<KtzbMemberInfo>& tokenizer_members() const noexcept { return ktzb_members_; }
    const DrafterHeaderInfo& drafter_info() const noexcept { return drafter_; }
    const ProfileInfo& profile_info() const noexcept { return profile_; }

    // O(1) lookup of (layer, expert_id) -> pointer into dense index table, or nullptr if absent.
    const Klt3ExpertIndexEntry* lookup_expert(uint32_t layer, uint32_t expert_id) const noexcept;

    // Replaces expert index table with a `.klt12` KLT12-SINGULAR-CLOUD expert sidecar (leaves dense/PLE/tokenizer intact).
    bool load_klt12_experts_sidecar(const std::string& sidecar_path_utf8, std::string* err_out = nullptr);

    // Infer PLE Direct-I/O geometry from SEC_PLE + SEC_METADATA ple_info.
    bool build_ple_geometry(io::PleGeometry& out, uint32_t fallback_row_bytes = 512) const noexcept;

    // Bounded-RAM streaming unbuffered CRC32 + SHA-256 verification of any section.
    SectionVerifyResult verify_section_streaming(Klt3SectionId id, std::string* err_out = nullptr) const;

    // Read a slice of a tensor inside SEC_NATIVE_GGUF via unbuffered I/O.
    bool read_gguf_tensor_slice(const GgufTensorDesc& tensor, uint64_t rel_offset,
                                void* dst, size_t nbytes, std::string* err_out = nullptr) const;

    // Read an entire tokenizer member payload from SEC_TOKENIZER via unbuffered I/O.
    bool read_tokenizer_member(const KtzbMemberInfo& member, std::vector<uint8_t>& out,
                               bool verify_crc = true, std::string* err_out = nullptr) const;

    // Inspect / read embedded native vision model payload from SEC_VISION (`KLT10APX`).
    bool has_vision() const noexcept { return section(Klt3SectionId::VISION).byte_length > 0; }
    bool read_vision_section(std::vector<uint8_t>& out,
                             bool verify_crc = true,
                             std::string* err_out = nullptr) const;

private:
    bool parse_metadata(std::string* err_out);
    bool parse_index_txt(std::string* err_out);
    bool parse_native_gguf(std::string* err_out);
    bool parse_expert_index(std::string* err_out);
    bool parse_tokenizer_ktzb(std::string* err_out);
    bool parse_drafter_header(std::string* err_out);
    bool parse_profile_header(std::string* err_out);

    io::UnbufferedIocpReader io_;
    Klt3Header header_{};
    std::string metadata_json_;
    std::map<std::string, std::string> section_sha256_;
    uint64_t meta_ple_n_rows_ = 0;
    uint64_t meta_ple_nbytes_ = 0;
    uint32_t meta_ple_ggml_type_ = 20;

    std::vector<DenseIndexEntry> dense_index_;
    GgufSummary gguf_;
    std::vector<Klt3ExpertIndexEntry> experts_;
    std::vector<int32_t> expert_slot_map_;  // flat [layer * n_experts + eid] -> index in experts_ or -1
    std::vector<KtzbMemberInfo> ktzb_members_;
    DrafterHeaderInfo drafter_;
    ProfileInfo profile_;
};

}  // namespace koliti::klt3
