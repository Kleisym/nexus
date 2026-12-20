#include "klt3/klt3_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <sstream>

#include "klt3/crc32_sha256.hpp"
#include "klt3/klt12_scq.hpp"

namespace koliti::klt3 {

namespace {

// Minimal clean-room JSON helpers for extracting flat maps & integer fields from SEC_METADATA.
void skip_ws(const std::string& s, size_t& i) noexcept {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) {
        ++i;
    }
}

bool parse_json_string(const std::string& s, size_t& i, std::string& out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') {
        return false;
    }
    ++i;
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') {
            return true;
        }
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char esc = s[i++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u':
                    if (i + 4 <= s.size()) {
                        out.push_back('?');
                        i += 4;
                    }
                    break;
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool find_json_object_span(const std::string& json, const std::string& key, size_t& obj_start, size_t& obj_end) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    while (pos != std::string::npos) {
        size_t i = pos + needle.size();
        skip_ws(json, i);
        if (i < json.size() && json[i] == ':') {
            ++i;
            skip_ws(json, i);
            if (i < json.size() && json[i] == '{') {
                obj_start = i;
                int depth = 0;
                bool in_str = false;
                for (size_t j = i; j < json.size(); ++j) {
                    const char c = json[j];
                    if (in_str) {
                        if (c == '\\') {
                            ++j;
                        } else if (c == '"') {
                            in_str = false;
                        }
                    } else {
                        if (c == '"') {
                            in_str = true;
                        } else if (c == '{') {
                            ++depth;
                        } else if (c == '}') {
                            --depth;
                            if (depth == 0) {
                                obj_end = j + 1;
                                return true;
                            }
                        }
                    }
                }
            }
        }
        pos = json.find(needle, pos + needle.size());
    }
    return false;
}

void parse_flat_string_map(const std::string& obj, std::map<std::string, std::string>& out) {
    size_t i = 0;
    skip_ws(obj, i);
    if (i >= obj.size() || obj[i] != '{') return;
    ++i;
    while (i < obj.size()) {
        skip_ws(obj, i);
        if (i >= obj.size() || obj[i] == '}') break;
        std::string k;
        if (!parse_json_string(obj, i, k)) break;
        skip_ws(obj, i);
        if (i >= obj.size() || obj[i] != ':') break;
        ++i;
        std::string v;
        if (!parse_json_string(obj, i, v)) break;
        out[k] = v;
        skip_ws(obj, i);
        if (i < obj.size() && obj[i] == ',') {
            ++i;
        }
    }
}

bool extract_json_u64(const std::string& obj, const std::string& key, uint64_t& val_out) {
    const std::string needle = "\"" + key + "\"";
    const size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t i = pos + needle.size();
    skip_ws(obj, i);
    if (i >= obj.size() || obj[i] != ':') return false;
    ++i;
    skip_ws(obj, i);
    if (i >= obj.size() || !std::isdigit(static_cast<unsigned char>(obj[i]))) return false;
    uint64_t v = 0;
    while (i < obj.size() && std::isdigit(static_cast<unsigned char>(obj[i]))) {
        v = v * 10ull + static_cast<uint64_t>(obj[i] - '0');
        ++i;
    }
    val_out = v;
    return true;
}

size_t gguf_scalar_size(uint32_t vtype) noexcept {
    switch (vtype) {
        case 0: case 1: case 7: return 1;       // UINT8, INT8, BOOL
        case 2: case 3: return 2;               // UINT16, INT16
        case 4: case 5: case 6: return 4;       // UINT32, INT32, FLOAT32
        case 10: case 11: case 12: return 8;    // UINT64, INT64, FLOAT64
        default: return 0;
    }
}

template <typename T>
bool seq_read_pod(io::UnbufferedSeqReader& seq, T& out, std::string* err) {
    return seq.read(&out, sizeof(T), err);
}

bool seq_read_gguf_string(io::UnbufferedSeqReader& seq, std::string& out, std::string* err) {
    uint64_t len = 0;
    if (!seq_read_pod(seq, len, err)) {
        return false;
    }
    if (len > 64ull * 1024ull * 1024ull) {
        if (err) *err = "GGUF string exceeds 64 MiB sanity bound";
        return false;
    }
    out.resize(static_cast<size_t>(len));
    if (len > 0 && !seq.read(out.data(), static_cast<size_t>(len), err)) {
        return false;
    }
    return true;
}

bool seq_skip_gguf_value(io::UnbufferedSeqReader& seq, uint32_t vtype, std::string* err) {
    if (vtype == 8u) {
        uint64_t len = 0;
        if (!seq_read_pod(seq, len, err)) return false;
        return seq.skip(len);
    }
    if (vtype == 9u) {
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!seq_read_pod(seq, elem_type, err) || !seq_read_pod(seq, count, err)) {
            return false;
        }
        const size_t fixed = gguf_scalar_size(elem_type);
        if (fixed > 0) {
            return seq.skip(count * fixed);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!seq_skip_gguf_value(seq, elem_type, err)) return false;
        }
        return true;
    }
    const size_t fixed = gguf_scalar_size(vtype);
    if (fixed == 0) {
        if (err) *err = "Unknown GGUF KV value type";
        return false;
    }
    return seq.skip(fixed);
}

}  // namespace

bool Klt3Reader::open(const std::string& path_utf8, std::string* err_out) {
    close();
    if (!io_.open_utf8(path_utf8, err_out)) {
        return false;
    }
    if (io_.file_size() < kSectorSize) {
        if (err_out) *err_out = "KLT3 file smaller than 4 KiB header sector";
        close();
        return false;
    }

    uint8_t hdr_sector[kSectorSize];
    if (!io_.read_exact(0, hdr_sector, kSectorSize, err_out)) {
        close();
        return false;
    }

    std::memcpy(&header_, hdr_sector, sizeof(Klt3Header));
    if (!header_magic_ok(header_)) {
        if (err_out) *err_out = "Invalid KLT3 magic (expected KLT3\\0\\0\\0\\0)";
        close();
        return false;
    }
    const uint32_t actual_crc = crc32_compute(hdr_sector, sizeof(Klt3Header) - sizeof(uint32_t));
    if (actual_crc != header_.header_crc32) {
        if (err_out) *err_out = "KLT3 header CRC32 mismatch";
        close();
        return false;
    }
    if (header_.version != kKlt3Version || header_.num_sections != kKlt3NumSections) {
        if (err_out) *err_out = "Unsupported KLT3 version or section count";
        close();
        return false;
    }

    if (!parse_metadata(err_out) ||
        !parse_index_txt(err_out) ||
        !parse_native_gguf(err_out) ||
        !parse_expert_index(err_out) ||
        !parse_tokenizer_ktzb(err_out) ||
        !parse_drafter_header(err_out) ||
        !parse_profile_header(err_out)) {
        close();
        return false;
    }
    return true;
}

void Klt3Reader::close() noexcept {
    io_.close();
    header_ = {};
    metadata_json_.clear();
    section_sha256_.clear();
    meta_ple_n_rows_ = 0;
    meta_ple_nbytes_ = 0;
    meta_ple_ggml_type_ = 20;
    dense_index_.clear();
    gguf_ = {};
    experts_.clear();
    expert_slot_map_.clear();
    ktzb_members_.clear();
    drafter_ = {};
    profile_ = {};
}

bool Klt3Reader::parse_metadata(std::string* err_out) {
    const auto& sp = section(Klt3SectionId::METADATA);
    if (sp.byte_length == 0) {
        return true;
    }
    if (!is_sector_aligned(sp.file_offset) || sp.byte_length > 64ull * 1024ull * 1024ull) {
        if (err_out) *err_out = "SEC_METADATA unaligned or exceeds 64 MiB";
        return false;
    }
    std::string raw(static_cast<size_t>(sp.byte_length), '\0');
    if (!io_.read_exact(sp.file_offset, raw.data(), raw.size(), err_out)) {
        return false;
    }
    if (crc32_compute(raw.data(), raw.size()) != sp.crc32) {
        if (err_out) *err_out = "SEC_METADATA CRC32 mismatch";
        return false;
    }
    while (!raw.empty() && raw.back() == '\0') {
        raw.pop_back();
    }
    metadata_json_ = std::move(raw);

    size_t s = 0, e = 0;
    if (find_json_object_span(metadata_json_, "section_sha256", s, e)) {
        parse_flat_string_map(metadata_json_.substr(s, e - s), section_sha256_);
    }
    if (find_json_object_span(metadata_json_, "ple_info", s, e)) {
        const std::string ple_obj = metadata_json_.substr(s, e - s);
        extract_json_u64(ple_obj, "n_rows", meta_ple_n_rows_);
        extract_json_u64(ple_obj, "nbytes", meta_ple_nbytes_);
        uint64_t gtype = 20;
        if (extract_json_u64(ple_obj, "ggml_type", gtype)) {
            meta_ple_ggml_type_ = static_cast<uint32_t>(gtype);
        }
    }
    return true;
}

bool Klt3Reader::parse_index_txt(std::string* err_out) {
    const auto& sp = section(Klt3SectionId::INDEX_TXT);
    if (sp.byte_length == 0) {
        return true;
    }
    if (!is_sector_aligned(sp.file_offset) || sp.byte_length > 16ull * 1024ull * 1024ull) {
        if (err_out) *err_out = "SEC_INDEX_TXT unaligned or exceeds 16 MiB";
        return false;
    }
    std::string txt(static_cast<size_t>(sp.byte_length), '\0');
    if (!io_.read_exact(sp.file_offset, txt.data(), txt.size(), err_out)) {
        return false;
    }
    if (crc32_compute(txt.data(), txt.size()) != sp.crc32) {
        if (err_out) *err_out = "SEC_INDEX_TXT CRC32 mismatch";
        return false;
    }

    std::istringstream iss(txt);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        DenseIndexEntry e{};
        if (ls >> e.name >> e.file_idx >> e.kind >> e.src_off >> e.src_bytes >> e.dst_off >> e.dst_bytes) {
            dense_index_.push_back(std::move(e));
        }
    }
    return true;
}

bool Klt3Reader::parse_native_gguf(std::string* err_out) {
    const auto& sp = section(Klt3SectionId::NATIVE_GGUF);
    if (sp.byte_length == 0) {
        return true;
    }
    if (!is_sector_aligned(sp.file_offset)) {
        if (err_out) *err_out = "SEC_NATIVE_GGUF offset not 4 KiB-aligned";
        return false;
    }

    // Parse header & tensor directory via bounded-RAM unbuffered sequential reader (works on 4+ GiB GGUF!).
    io::UnbufferedSeqReader seq(io_, sp.file_offset, sp.byte_length, 1024u * 1024u);
    char magic[4]{};
    if (!seq.read(magic, 4, err_out)) {
        return false;
    }
    if (std::memcmp(magic, kGgufMagic, 4) != 0) {
        if (err_out) *err_out = "SEC_NATIVE_GGUF invalid GGUF magic";
        return false;
    }

    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!seq_read_pod(seq, version, err_out) ||
        !seq_read_pod(seq, n_tensors, err_out) ||
        !seq_read_pod(seq, n_kv, err_out)) {
        return false;
    }
    if (version != 2u && version != 3u) {
        if (err_out) *err_out = "SEC_NATIVE_GGUF unsupported GGUF version";
        return false;
    }

    gguf_.version = version;
    gguf_.n_tensors = n_tensors;
    gguf_.n_kv = n_kv;
    gguf_.alignment = 32;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!seq_read_gguf_string(seq, key, err_out) || !seq_read_pod(seq, vtype, err_out)) {
            return false;
        }
        switch (vtype) {
            case 0: { uint8_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_uints[key] = v; break; }
            case 1: { int8_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_ints[key] = v; break; }
            case 2: { uint16_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_uints[key] = v; break; }
            case 3: { int16_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_ints[key] = v; break; }
            case 4: { uint32_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_uints[key] = v; break; }
            case 5: { int32_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_ints[key] = v; break; }
            case 6: { float v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_floats[key] = v; break; }
            case 7: { uint8_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_uints[key] = v; break; }
            case 8: {
                std::string val;
                if (!seq_read_gguf_string(seq, val, err_out)) return false;
                if (key == "general.architecture") {
                    gguf_.architecture = val;
                }
                gguf_.kv_strings[key] = std::move(val);
                break;
            }
            case 9: {
                uint32_t elem_type = 0;
                uint64_t count = 0;
                if (!seq_read_pod(seq, elem_type, err_out) || !seq_read_pod(seq, count, err_out)) {
                    return false;
                }
                if (count <= 65536ull &&
                    (elem_type == 4u || elem_type == 5u || elem_type == 10u || elem_type == 11u)) {
                    std::vector<uint64_t> arr;
                    arr.reserve(static_cast<size_t>(count));
                    for (uint64_t idx = 0; idx < count; ++idx) {
                        uint64_t u = 0;
                        if (elem_type == 4u) {
                            uint32_t v = 0;
                            if (!seq_read_pod(seq, v, err_out)) return false;
                            u = static_cast<uint64_t>(v);
                        } else if (elem_type == 5u) {
                            int32_t v = 0;
                            if (!seq_read_pod(seq, v, err_out)) return false;
                            u = static_cast<uint64_t>(static_cast<int64_t>(v));
                        } else if (elem_type == 10u) {
                            if (!seq_read_pod(seq, u, err_out)) return false;
                        } else {
                            int64_t v = 0;
                            if (!seq_read_pod(seq, v, err_out)) return false;
                            u = static_cast<uint64_t>(v);
                        }
                        arr.push_back(u);
                    }
                    gguf_.kv_uint_arrays[key] = std::move(arr);
                } else {
                    const size_t fixed = gguf_scalar_size(elem_type);
                    if (fixed > 0) {
                        if (!seq.skip(count * fixed)) return false;
                    } else {
                        for (uint64_t idx = 0; idx < count; ++idx) {
                            if (!seq_skip_gguf_value(seq, elem_type, err_out)) return false;
                        }
                    }
                }
                break;
            }
            case 10: { uint64_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_uints[key] = v; break; }
            case 11: { int64_t v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_ints[key] = v; break; }
            case 12: { double v = 0; if (!seq_read_pod(seq, v, err_out)) return false; gguf_.kv_floats[key] = v; break; }
            default:
                if (err_out) *err_out = "SEC_NATIVE_GGUF unknown KV type";
                return false;
        }
    }

    if (auto it = gguf_.kv_uints.find("general.alignment"); it != gguf_.kv_uints.end() && it->second > 0) {
        gguf_.alignment = static_cast<uint32_t>(it->second);
    }

    gguf_.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorDesc t{};
        if (!seq_read_gguf_string(seq, t.name, err_out) || !seq_read_pod(seq, t.ndims, err_out)) {
            return false;
        }
        if (t.ndims > 4u) {
            if (err_out) *err_out = "SEC_NATIVE_GGUF tensor ndims > 4";
            return false;
        }
        for (uint32_t d = 0; d < t.ndims; ++d) {
            if (!seq_read_pod(seq, t.dims[d], err_out)) return false;
        }
        if (!seq_read_pod(seq, t.ggml_type, err_out) || !seq_read_pod(seq, t.rel_offset, err_out)) {
            return false;
        }
        gguf_.tensors.push_back(std::move(t));
    }

    gguf_.data_start_rel = align_up(seq.pos(), gguf_.alignment);
    if (gguf_.data_start_rel > sp.byte_length) {
        if (err_out) *err_out = "SEC_NATIVE_GGUF data_start exceeds section length";
        return false;
    }

    // Compute exact byte size per tensor from sorted relative offsets
    std::vector<size_t> order(gguf_.tensors.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return gguf_.tensors[a].rel_offset < gguf_.tensors[b].rel_offset;
    });
    const uint64_t data_bytes = sp.byte_length - gguf_.data_start_rel;
    for (size_t k = 0; k < order.size(); ++k) {
        auto& cur = gguf_.tensors[order[k]];
        const uint64_t next_off = (k + 1 < order.size()) ? gguf_.tensors[order[k + 1]].rel_offset : data_bytes;
        cur.nbytes = (next_off >= cur.rel_offset) ? (next_off - cur.rel_offset) : 0;
    }

    gguf_.parsed = true;
    return true;
}

bool Klt3Reader::parse_expert_index(std::string* err_out) {
    const auto& sp = section(Klt3SectionId::EXPERT_IDX);
    if (sp.byte_length == 0) {
        return true;
    }
    if (!is_sector_aligned(sp.file_offset) || (sp.byte_length % sizeof(Klt3ExpertIndexEntry)) != 0) {
        if (err_out) *err_out = "SEC_EXPERT_IDX unaligned or not a multiple of 48 bytes";
        return false;
    }
    const size_t count = static_cast<size_t>(sp.byte_length / sizeof(Klt3ExpertIndexEntry));
    experts_.resize(count);
    if (!io_.read_exact(sp.file_offset, experts_.data(), static_cast<size_t>(sp.byte_length), err_out)) {
        return false;
    }
    if (crc32_compute(experts_.data(), static_cast<size_t>(sp.byte_length)) != sp.crc32) {
        if (err_out) *err_out = "SEC_EXPERT_IDX CRC32 mismatch";
        return false;
    }

    const uint64_t total_slots = static_cast<uint64_t>(header_.n_layers) * static_cast<uint64_t>(header_.n_experts);
    if (total_slots > 0 && total_slots <= 16ull * 1024ull * 1024ull) {
        expert_slot_map_.assign(static_cast<size_t>(total_slots), -1);
        for (size_t i = 0; i < experts_.size(); ++i) {
            const auto& e = experts_[i];
            if (e.layer < header_.n_layers && e.expert_id < header_.n_experts) {
                const size_t flat = static_cast<size_t>(e.layer) * header_.n_experts + e.expert_id;
                expert_slot_map_[flat] = static_cast<int32_t>(i);
            }
        }
    }
    return true;
}

bool Klt3Reader::parse_tokenizer_ktzb(std::string* err_out) {
    const auto& sp = section(Klt3SectionId::TOKENIZER);
    if (sp.byte_length == 0) {
        return true;
    }
    if (!is_sector_aligned(sp.file_offset) || sp.byte_length > 256ull * 1024ull * 1024ull) {
        if (err_out) *err_out = "SEC_TOKENIZER unaligned or exceeds 256 MiB";
        return false;
    }

    std::vector<uint8_t> raw(static_cast<size_t>(sp.byte_length));
    if (!io_.read_exact(sp.file_offset, raw.data(), raw.size(), err_out)) {
        return false;
    }
    if (crc32_compute(raw.data(), raw.size()) != sp.crc32) {
        if (err_out) *err_out = "SEC_TOKENIZER section CRC32 mismatch";
        return false;
    }
    if (raw.size() < sizeof(KtzbHeader)) {
        if (err_out) *err_out = "SEC_TOKENIZER too small for KTZB header";
        return false;
    }

    KtzbHeader kh{};
    std::memcpy(&kh, raw.data(), sizeof(kh));
    if (std::memcmp(kh.magic, kKtzbMagic, 4) != 0) {
        if (err_out) *err_out = "SEC_TOKENIZER invalid KTZB magic";
        return false;
    }

    size_t pos = sizeof(KtzbHeader);
    ktzb_members_.reserve(kh.count);
    for (uint32_t i = 0; i < kh.count; ++i) {
        if (pos + sizeof(KtzbItemHeader) > raw.size()) {
            if (err_out) *err_out = "Truncated KTZB item header";
            return false;
        }
        KtzbItemHeader ih{};
        std::memcpy(&ih, raw.data() + pos, sizeof(ih));
        pos += sizeof(ih);
        if (pos + ih.name_len + ih.data_len > raw.size()) {
            if (err_out) *err_out = "Truncated KTZB item payload";
            return false;
        }
        KtzbMemberInfo m{};
        m.name.assign(reinterpret_cast<const char*>(raw.data() + pos), ih.name_len);
        pos += ih.name_len;
        m.data_offset_in_section = pos;
        m.data_len = ih.data_len;
        m.expected_crc32 = ih.crc32;
        const uint32_t got = crc32_compute(raw.data() + pos, ih.data_len);
        m.crc_ok = (got == ih.crc32);
        pos += ih.data_len;
        if (!m.crc_ok) {
            if (err_out) *err_out = "KTZB member CRC32 mismatch: " + m.name;
            return false;
        }
        ktzb_members_.push_back(std::move(m));
    }
    return true;
}

bool Klt3Reader::parse_drafter_header(std::string* err_out) {
    const auto& sp = section(Klt3SectionId::DRAFTER);
    if (sp.byte_length == 0) {
        return true;
    }
    if (!is_sector_aligned(sp.file_offset)) {
        if (err_out) *err_out = "SEC_DRAFTER unaligned";
        return false;
    }
    drafter_.present = true;
    drafter_.total_bytes = sp.byte_length;
    uint8_t head[16]{};
    const size_t n = static_cast<size_t>(std::min<uint64_t>(sizeof(head), sp.byte_length));
    if (!io_.read_exact(sp.file_offset, head, n, err_out)) {
        return false;
    }
    if (n >= 4) {
        drafter_.magic.assign(reinterpret_cast<const char*>(head), 4);
    }
    if (n >= 12 && std::memcmp(head, kDf2pMagic, 4) == 0) {
        std::memcpy(&drafter_.version, head + 4, sizeof(uint32_t));
        std::memcpy(&drafter_.index_len, head + 8, sizeof(uint32_t));
    }
    return true;
}

bool Klt3Reader::parse_profile_header(std::string* err_out) {
    const auto& sp = section(Klt3SectionId::PROFILE);
    if (sp.byte_length == 0) {
        return true;
    }
    if (!is_sector_aligned(sp.file_offset)) {
        if (err_out) *err_out = "SEC_PROFILE unaligned";
        return false;
    }
    profile_.present = true;
    profile_.total_bytes = sp.byte_length;
    uint8_t head[8]{};
    const size_t n = static_cast<size_t>(std::min<uint64_t>(sizeof(head), sp.byte_length));
    if (!io_.read_exact(sp.file_offset, head, n, err_out)) {
        return false;
    }
    if (n >= 4) {
        profile_.magic.assign(reinterpret_cast<const char*>(head), 4);
    }
    return true;
}

const Klt3ExpertIndexEntry* Klt3Reader::lookup_expert(uint32_t layer, uint32_t expert_id) const noexcept {
    if (layer < header_.n_layers && expert_id < header_.n_experts) {
        const size_t flat = static_cast<size_t>(layer) * header_.n_experts + expert_id;
        if (flat < expert_slot_map_.size()) {
            const int32_t idx = expert_slot_map_[flat];
            if (idx >= 0 && static_cast<size_t>(idx) < experts_.size()) {
                return &experts_[static_cast<size_t>(idx)];
            }
        }
    }
    for (const auto& e : experts_) {
        if (e.layer == layer && e.expert_id == expert_id) {
            return &e;
        }
    }
    return nullptr;
}

bool Klt3Reader::build_ple_geometry(io::PleGeometry& out, uint32_t fallback_row_bytes) const noexcept {
    const auto& sp = section(Klt3SectionId::PLE);
    if (sp.byte_length == 0 || !is_sector_aligned(sp.file_offset)) {
        return false;
    }
    out.section_offset = sp.file_offset;
    out.section_size = sp.byte_length;
    out.ggml_type = meta_ple_ggml_type_;

    if (meta_ple_n_rows_ > 0 && meta_ple_nbytes_ >= meta_ple_n_rows_ &&
        (meta_ple_nbytes_ % meta_ple_n_rows_) == 0 && meta_ple_nbytes_ <= sp.byte_length) {
        out.n_rows = static_cast<uint32_t>(meta_ple_n_rows_);
        out.row_bytes = static_cast<uint32_t>(meta_ple_nbytes_ / meta_ple_n_rows_);
        return true;
    }

    uint32_t rb = fallback_row_bytes > 0 ? fallback_row_bytes : 512u;
    if (rb > sp.byte_length) {
        rb = static_cast<uint32_t>(sp.byte_length);
    }
    out.row_bytes = rb;
    out.n_rows = static_cast<uint32_t>(sp.byte_length / rb);
    return out.n_rows > 0;
}

SectionVerifyResult Klt3Reader::verify_section_streaming(Klt3SectionId id, std::string* err_out) const {
    SectionVerifyResult res{};
    res.id = id;
    const auto& sp = section(id);
    res.offset = sp.file_offset;
    res.size = sp.byte_length;
    res.aligned_4k = is_sector_aligned(sp.file_offset);
    res.expected_crc32 = sp.crc32;

    if (sp.byte_length == 0) {
        res.present = false;
        res.crc_ok = true;
        res.sha_ok = true;
        res.ok = res.aligned_4k;
        return res;
    }

    res.present = true;
    if (!res.aligned_4k) {
        res.crc_ok = false;
        res.sha_ok = false;
        res.ok = false;
        return res;
    }

    io::UnbufferedSeqReader seq(io_, sp.file_offset, sp.byte_length, 8u * 1024u * 1024u);
    uint32_t crc = 0;
    Sha256 sha;
    const uint8_t* ptr = nullptr;
    size_t len = 0;
    while (seq.remaining() > 0) {
        if (!seq.next_chunk(ptr, len, err_out) || len == 0) {
            res.crc_ok = false;
            res.sha_ok = false;
            res.ok = false;
            return res;
        }
        crc = crc32_update(crc, ptr, len);
        sha.update(ptr, len);
    }

    res.actual_crc32 = crc;
    res.crc_ok = (crc == sp.crc32);
    res.actual_sha256 = sha.finalize_hex();

    if (auto it = section_sha256_.find(section_name(id)); it != section_sha256_.end()) {
        res.expected_sha256 = it->second;
        res.sha_ok = (res.actual_sha256 == res.expected_sha256);
    } else {
        res.sha_ok = true;
    }

    res.ok = res.aligned_4k && res.crc_ok && res.sha_ok;
    return res;
}

bool Klt3Reader::read_gguf_tensor_slice(const GgufTensorDesc& tensor, uint64_t rel_offset,
                                        void* dst, size_t nbytes, std::string* err_out) const {
    if (!gguf_.parsed) {
        if (err_out) *err_out = "SEC_NATIVE_GGUF not parsed";
        return false;
    }
    if (rel_offset > tensor.nbytes || nbytes > (tensor.nbytes - rel_offset)) {
        if (err_out) *err_out = "GGUF tensor slice out of bounds";
        return false;
    }
    const auto& sp = section(Klt3SectionId::NATIVE_GGUF);
    const uint64_t abs_off = sp.file_offset + gguf_.data_start_rel + tensor.rel_offset + rel_offset;
    return io_.read_exact(abs_off, dst, nbytes, err_out);
}

bool Klt3Reader::read_tokenizer_member(const KtzbMemberInfo& member, std::vector<uint8_t>& out,
                                       bool verify_crc, std::string* err_out) const {
    const auto& sp = section(Klt3SectionId::TOKENIZER);
    if (sp.byte_length == 0 || member.data_offset_in_section + member.data_len > sp.byte_length) {
        if (err_out) *err_out = "Invalid KTZB member range";
        return false;
    }
    out.resize(member.data_len);
    if (member.data_len > 0) {
        if (!io_.read_exact(sp.file_offset + member.data_offset_in_section, out.data(), out.size(), err_out)) {
            return false;
        }
    }
    if (verify_crc && crc32_compute(out.data(), out.size()) != member.expected_crc32) {
        if (err_out) *err_out = "KTZB member CRC32 mismatch on read";
        return false;
    }
    return true;
}

bool Klt3Reader::read_vision_section(std::vector<uint8_t>& out,
                                     bool verify_crc,
                                     std::string* err_out) const {
    const auto& sp = section(Klt3SectionId::VISION);
    if (sp.byte_length == 0 || !is_sector_aligned(sp.file_offset) || sp.byte_length > (2ull * 1024ull * 1024ull * 1024ull)) {
        if (err_out) *err_out = "SEC_VISION missing or invalid";
        return false;
    }
    out.resize(static_cast<size_t>(sp.byte_length));
    if (!io_.read_exact(sp.file_offset, out.data(), out.size(), err_out)) {
        out.clear();
        return false;
    }
    if (verify_crc && sp.crc32 != 0u && crc32_compute(out.data(), out.size()) != sp.crc32) {
        if (err_out) *err_out = "SEC_VISION CRC32 mismatch on read";
        out.clear();
        return false;
    }
    return true;
}

bool Klt3Reader::load_klt12_experts_sidecar(const std::string& sidecar_path_utf8, std::string* err_out) {
    io::UnbufferedIocpReader sc_io;
    if (!sc_io.open_utf8(sidecar_path_utf8, err_out)) {
        return false;
    }
    Klt12SidecarHeader hdr{};
    if (!sc_io.read_exact(0u, &hdr, sizeof(hdr), err_out)) {
        return false;
    }
    // Full KLT3 container as experts sidecar (e.g. exact-BF16 dense/PLE/LM-cert + KLT8_Q4 experts!)
    if (std::memcmp(hdr.magic, kKlt3Magic, 8u) == 0) {
        sc_io.close();
        Klt3Reader sc_reader;
        if (!sc_reader.open(sidecar_path_utf8, err_out)) {
            return false;
        }
        if (sc_reader.experts().empty() ||
            sc_reader.header().n_layers != header_.n_layers ||
            sc_reader.header().n_experts != header_.n_experts) {
            if (err_out) *err_out = "KLT3 experts sidecar geometry mismatch or empty experts";
            return false;
        }
        const uint32_t nl = sc_reader.header().n_layers;
        const uint32_t ne = sc_reader.header().n_experts;
        std::vector<Klt3ExpertIndexEntry> new_experts = sc_reader.experts();
        std::vector<int32_t> new_map(static_cast<size_t>(nl) * ne, -1);
        for (size_t i = 0; i < new_experts.size(); ++i) {
            const auto& e = new_experts[i];
            if (e.layer < nl && e.expert_id < ne) {
                new_map[static_cast<size_t>(e.layer) * ne + e.expert_id] = static_cast<int32_t>(i);
            }
        }
        sc_reader.close();
        experts_ = std::move(new_experts);
        expert_slot_map_ = std::move(new_map);
        return true;
    }
    if (std::memcmp(hdr.magic, kKlt12SidecarMagic, 8u) != 0 ||
        hdr.version != kKlt12SidecarVersion ||
        !is_klt12_codec(static_cast<CodecId>(hdr.codec_id)) ||
        hdr.n_layers == 0u || hdr.n_experts == 0u || hdr.idx_bytes == 0u ||
        (hdr.idx_bytes % sizeof(Klt3ExpertIndexEntry)) != 0u) {
        if (err_out) *err_out = "Invalid KLT12 sidecar header";
        return false;
    }
    const size_t n_entries = static_cast<size_t>(hdr.idx_bytes / sizeof(Klt3ExpertIndexEntry));
    std::vector<Klt3ExpertIndexEntry> new_experts(n_entries);
    if (!sc_io.read_exact(hdr.idx_offset, new_experts.data(), static_cast<size_t>(hdr.idx_bytes), err_out)) {
        return false;
    }
    const uint32_t actual_crc = crc32_compute(new_experts.data(), static_cast<size_t>(hdr.idx_bytes));
    if (hdr.idx_crc32 != 0u && actual_crc != hdr.idx_crc32) {
        if (err_out) *err_out = "KLT12 sidecar index CRC32 mismatch";
        return false;
    }
    const uint64_t total_slots = static_cast<uint64_t>(hdr.n_layers) * static_cast<uint64_t>(hdr.n_experts);
    std::vector<int32_t> new_map;
    if (total_slots > 0u && total_slots <= 16ull * 1024ull * 1024ull) {
        new_map.assign(static_cast<size_t>(total_slots), -1);
        for (size_t i = 0; i < new_experts.size(); ++i) {
            const auto& e = new_experts[i];
            if (e.layer < hdr.n_layers && e.expert_id < hdr.n_experts) {
                new_map[static_cast<size_t>(e.layer) * hdr.n_experts + e.expert_id] = static_cast<int32_t>(i);
            }
        }
    }
    header_.n_layers = hdr.n_layers;
    header_.n_experts = hdr.n_experts;
    experts_ = std::move(new_experts);
    expert_slot_map_ = std::move(new_map);
    return true;
}

}  // namespace koliti::klt3
