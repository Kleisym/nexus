#pragma once
/*
 * NEXUS v25.0 OMNI-CORE Zero-Dependency Header-Only GGUF v2/v3 Reader
 *
 * Parses GGUF v2 and v3 headers, all metadata KV types (including recursive arrays),
 * and the aligned tensor directory from either memory buffers (`parse_memory`) or
 * disk files (`open_file` + positional `read_tensor_slice`).
 */

#include "nexus_io_portable.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nexus::gguf {

enum class GgufValueType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12
};

enum class GgufGgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
    FP8_E4M3 = 38,
    MXFP4   = 39,
    NXQ4_H  = 40,
    NXQ2_H  = 41,
    Q2_0    = 42,
    NXQ2_E8 = 43,
    NXQ_MIX = 44,
    I2_S    = 45,
    NVFP4   = 46
};

inline bool ggml_type_layout(uint32_t t, uint32_t& block_elems, uint32_t& block_bytes) noexcept {
    switch (static_cast<GgufGgmlType>(t)) {
        case GgufGgmlType::F32:     block_elems = 1;   block_bytes = 4;   return true;
        case GgufGgmlType::F16:     block_elems = 1;   block_bytes = 2;   return true;
        case GgufGgmlType::BF16:    block_elems = 1;   block_bytes = 2;   return true;
        case GgufGgmlType::I8:      block_elems = 1;   block_bytes = 1;   return true;
        case GgufGgmlType::I16:     block_elems = 1;   block_bytes = 2;   return true;
        case GgufGgmlType::I32:     block_elems = 1;   block_bytes = 4;   return true;
        case GgufGgmlType::I64:     block_elems = 1;   block_bytes = 8;   return true;
        case GgufGgmlType::F64:     block_elems = 1;   block_bytes = 8;   return true;
        case GgufGgmlType::Q4_0:    block_elems = 32;  block_bytes = 18;  return true;
        case GgufGgmlType::Q4_1:    block_elems = 32;  block_bytes = 20;  return true;
        case GgufGgmlType::Q5_0:    block_elems = 32;  block_bytes = 22;  return true;
        case GgufGgmlType::Q5_1:    block_elems = 32;  block_bytes = 24;  return true;
        case GgufGgmlType::Q8_0:    block_elems = 32;  block_bytes = 34;  return true;
        case GgufGgmlType::Q8_1:    block_elems = 32;  block_bytes = 36;  return true;
        case GgufGgmlType::Q2_0:    block_elems = 64;  block_bytes = 18;  return true;
        case GgufGgmlType::NXQ4_H:  block_elems = 32;  block_bytes = 18;  return true;
        case GgufGgmlType::NXQ2_H:  block_elems = 32;  block_bytes = 10;  return true;
        case GgufGgmlType::NXQ2_E8: block_elems = 32;  block_bytes = 10;  return true;
        case GgufGgmlType::NXQ_MIX: block_elems = 32;  block_bytes = 10;  return true;
        case GgufGgmlType::Q2_K:    block_elems = 256; block_bytes = 84;  return true;
        case GgufGgmlType::Q3_K:    block_elems = 256; block_bytes = 110; return true;
        case GgufGgmlType::Q4_K:    block_elems = 256; block_bytes = 144; return true;
        case GgufGgmlType::Q5_K:    block_elems = 256; block_bytes = 176; return true;
        case GgufGgmlType::Q6_K:    block_elems = 256; block_bytes = 210; return true;
        case GgufGgmlType::Q8_K:    block_elems = 256; block_bytes = 292; return true;
        case GgufGgmlType::IQ2_XXS: block_elems = 256; block_bytes = 66;  return true;
        case GgufGgmlType::IQ2_XS:  block_elems = 256; block_bytes = 74;  return true;
        case GgufGgmlType::IQ2_S:   block_elems = 256; block_bytes = 82;  return true;
        case GgufGgmlType::IQ3_XXS: block_elems = 256; block_bytes = 98;  return true;
        case GgufGgmlType::IQ3_S:   block_elems = 256; block_bytes = 110; return true;
        case GgufGgmlType::IQ1_S:   block_elems = 256; block_bytes = 50;  return true;
        case GgufGgmlType::IQ1_M:   block_elems = 256; block_bytes = 56;  return true;
        case GgufGgmlType::IQ4_NL:  block_elems = 32;  block_bytes = 18;  return true;
        case GgufGgmlType::IQ4_XS:  block_elems = 256; block_bytes = 136; return true;
        case GgufGgmlType::MXFP4:   block_elems = 32;  block_bytes = 17;  return true;
        case GgufGgmlType::FP8_E4M3: block_elems = 1;  block_bytes = 1;   return true;
        case GgufGgmlType::I2_S:    block_elems = 128; block_bytes = 36;  return true;
        case GgufGgmlType::NVFP4:   block_elems = 16;  block_bytes = 9;   return true;
        default:                    block_elems = 0;   block_bytes = 0;   return false;
    }
}

struct GgufValue {
    GgufValueType type = GgufValueType::UINT32;
    GgufValueType array_elem_type = GgufValueType::UINT32;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    std::vector<GgufValue> arr;

    bool as_u64(uint64_t& out) const noexcept {
        switch (type) {
            case GgufValueType::UINT8:
            case GgufValueType::UINT16:
            case GgufValueType::UINT32:
            case GgufValueType::UINT64:
                out = u64;
                return true;
            case GgufValueType::INT8:
            case GgufValueType::INT16:
            case GgufValueType::INT32:
            case GgufValueType::INT64:
                if (i64 < 0) return false;
                out = static_cast<uint64_t>(i64);
                return true;
            default:
                return false;
        }
    }

    bool as_i64(int64_t& out) const noexcept {
        switch (type) {
            case GgufValueType::INT8:
            case GgufValueType::INT16:
            case GgufValueType::INT32:
            case GgufValueType::INT64:
                out = i64;
                return true;
            case GgufValueType::UINT8:
            case GgufValueType::UINT16:
            case GgufValueType::UINT32:
            case GgufValueType::UINT64:
                if (u64 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
                out = static_cast<int64_t>(u64);
                return true;
            default:
                return false;
        }
    }

    bool as_f64(double& out) const noexcept {
        if (type == GgufValueType::FLOAT32 || type == GgufValueType::FLOAT64) {
            out = f64;
            return true;
        }
        return false;
    }

    bool as_bool(bool& out) const noexcept {
        if (type == GgufValueType::BOOL) {
            out = b;
            return true;
        }
        return false;
    }

    const std::string& as_str() const noexcept { return str; }
    const std::vector<GgufValue>& as_array() const noexcept { return arr; }
};

inline bool extract_string_array(const GgufValue* v, std::vector<std::string>& out_vec) {
    out_vec.clear();
    if (!v || v->type != GgufValueType::ARRAY) return false;
    out_vec.reserve(v->arr.size());
    for (const auto& el : v->arr) {
        if (el.type != GgufValueType::STRING) {
            out_vec.clear();
            return false;
        }
        out_vec.push_back(el.str);
    }
    return true;
}

inline bool extract_f32_array(const GgufValue* v, std::vector<float>& out_vec) {
    out_vec.clear();
    if (!v || v->type != GgufValueType::ARRAY) return false;
    out_vec.reserve(v->arr.size());
    for (const auto& el : v->arr) {
        double d = 0.0;
        if (!el.as_f64(d)) {
            out_vec.clear();
            return false;
        }
        out_vec.push_back(static_cast<float>(d));
    }
    return true;
}

inline bool extract_i32_array(const GgufValue* v, std::vector<int32_t>& out_vec) {
    out_vec.clear();
    if (!v || v->type != GgufValueType::ARRAY) return false;
    out_vec.reserve(v->arr.size());
    for (const auto& el : v->arr) {
        int64_t val = 0;
        if (!el.as_i64(val) ||
            val < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
            val > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            out_vec.clear();
            return false;
        }
        out_vec.push_back(static_cast<int32_t>(val));
    }
    return true;
}

inline bool gguf_min_value_bytes(GgufValueType t, uint64_t& out_bytes) noexcept {
    switch (t) {
        case GgufValueType::UINT8:
        case GgufValueType::INT8:
        case GgufValueType::BOOL:
            out_bytes = 1u;
            return true;
        case GgufValueType::UINT16:
        case GgufValueType::INT16:
            out_bytes = 2u;
            return true;
        case GgufValueType::UINT32:
        case GgufValueType::INT32:
        case GgufValueType::FLOAT32:
            out_bytes = 4u;
            return true;
        case GgufValueType::UINT64:
        case GgufValueType::INT64:
        case GgufValueType::FLOAT64:
        case GgufValueType::STRING:
            out_bytes = 8u;
            return true;
        case GgufValueType::ARRAY:
            out_bytes = 12u;
            return true;
        default:
            out_bytes = 0u;
            return false;
    }
}

struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0;
    uint64_t relative_offset = 0;
    uint64_t file_offset = 0;
    uint64_t n_elements = 0;
    uint64_t byte_size = 0;
};

class NexusGgufReader {
public:
    static constexpr uint32_t kDefaultAlignment = 32u;
    static constexpr uint32_t kMaxArrayDepth = 16u;
    static constexpr uint64_t kMaxStringBytes = 64u << 20;
    static constexpr uint64_t kMaxArrayLen = 16u << 20;
    static constexpr uint64_t kMaxTotalArrayElems = 32u << 20;
    static constexpr uint64_t kMaxAlignmentBytes = 16u << 20;
    static constexpr uint32_t kMaxDims = 8u;

    void reset() noexcept {
        version_ = 0;
        alignment_ = kDefaultAlignment;
        data_offset_ = 0;
        mem_ptr_ = nullptr;
        mem_size_ = 0;
        file_.close();
        metadata_.clear();
        tensors_.clear();
        tensor_index_.clear();
    }

    bool parse_memory(const uint8_t* data, size_t size, std::string* err = nullptr) {
        reset();
        if (!data || size < 24u) {
            if (err) *err = "GGUF buffer is null or smaller than 24-byte header";
            return false;
        }
        MemoryCursor cur{data, size, 0u};
        if (!parse_from_cursor(cur, static_cast<uint64_t>(size), err)) {
            reset();
            return false;
        }
        mem_ptr_ = data;
        mem_size_ = size;
        return true;
    }

    bool open_file(const std::string& path, std::string* err = nullptr) {
        reset();
        if (!file_.open(path, false, err)) {
            return false;
        }
        FileCursor cur{file_, file_.file_size(), 0u};
        if (!parse_from_cursor(cur, file_.file_size(), err)) {
            reset();
            return false;
        }
        return true;
    }

    uint32_t version() const noexcept { return version_; }
    uint64_t alignment() const noexcept { return alignment_; }
    uint64_t data_offset() const noexcept { return data_offset_; }
    size_t kv_count() const noexcept { return metadata_.size(); }
    size_t tensor_count() const noexcept { return tensors_.size(); }

    const std::unordered_map<std::string, GgufValue>& metadata() const noexcept { return metadata_; }
    const std::vector<GgufTensorInfo>& tensors() const noexcept { return tensors_; }

    const GgufValue* find_kv(const std::string& key) const noexcept {
        auto it = metadata_.find(key);
        return (it != metadata_.end()) ? &it->second : nullptr;
    }

    uint32_t get_u32(const std::string& key, uint32_t default_val = 0u) const noexcept {
        const GgufValue* v = find_kv(key);
        if (!v) return default_val;
        uint64_t u = 0;
        if (v->as_u64(u) && u <= std::numeric_limits<uint32_t>::max()) {
            return static_cast<uint32_t>(u);
        }
        return default_val;
    }

    int32_t get_i32(const std::string& key, int32_t default_val = 0) const noexcept {
        const GgufValue* v = find_kv(key);
        if (!v) return default_val;
        int64_t i = 0;
        if (v->as_i64(i) && i >= std::numeric_limits<int32_t>::min() && i <= std::numeric_limits<int32_t>::max()) {
            return static_cast<int32_t>(i);
        }
        return default_val;
    }

    float get_f32(const std::string& key, float default_val = 0.0f) const noexcept {
        const GgufValue* v = find_kv(key);
        if (!v) return default_val;
        double d = 0.0;
        if (v->as_f64(d)) return static_cast<float>(d);
        return default_val;
    }

    std::string get_str(const std::string& key, const std::string& default_val = "") const {
        const GgufValue* v = find_kv(key);
        if (!v || v->type != GgufValueType::STRING) return default_val;
        return v->str;
    }

    bool get_string_array(const std::string& key, std::vector<std::string>& out_vec) const {
        return extract_string_array(find_kv(key), out_vec);
    }

    bool get_f32_array(const std::string& key, std::vector<float>& out_vec) const {
        return extract_f32_array(find_kv(key), out_vec);
    }

    bool get_i32_array(const std::string& key, std::vector<int32_t>& out_vec) const {
        return extract_i32_array(find_kv(key), out_vec);
    }

    const GgufTensorInfo* find_tensor(const std::string& name) const noexcept {
        auto it = tensor_index_.find(name);
        return (it != tensor_index_.end()) ? &tensors_[it->second] : nullptr;
    }

    bool read_tensor_slice(
        const GgufTensorInfo& info,
        uint64_t offset_bytes,
        uint64_t len_bytes,
        void* dst,
        std::string* err = nullptr
    ) const {
        if (len_bytes == 0u) return true;
        if (!dst) {
            if (err) *err = "Null destination buffer";
            return false;
        }
        if (offset_bytes > info.byte_size || len_bytes > info.byte_size - offset_bytes) {
            if (err) *err = "Tensor slice exceeds tensor byte_size";
            return false;
        }
        if (len_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            if (err) *err = "Tensor slice exceeds addressable size_t";
            return false;
        }
        if (info.file_offset > std::numeric_limits<uint64_t>::max() - offset_bytes) {
            if (err) *err = "Tensor slice file offset overflow";
            return false;
        }
        const uint64_t abs_off = info.file_offset + offset_bytes;
        if (mem_ptr_ != nullptr) {
            const uint64_t mem_sz_u64 = static_cast<uint64_t>(mem_size_);
            if (abs_off > mem_sz_u64 || len_bytes > mem_sz_u64 - abs_off) {
                if (err) *err = "Tensor slice exceeds memory buffer";
                return false;
            }
            std::memcpy(dst, mem_ptr_ + static_cast<size_t>(abs_off), static_cast<size_t>(len_bytes));
            return true;
        }
        if (file_.is_open()) {
            return file_.read_at(abs_off, dst, static_cast<size_t>(len_bytes), err);
        }
        if (err) *err = "GGUF reader is not initialized";
        return false;
    }

    bool read_tensor_slice(
        const std::string& name,
        uint64_t offset_bytes,
        uint64_t len_bytes,
        void* dst,
        std::string* err = nullptr
    ) const {
        const GgufTensorInfo* info = find_tensor(name);
        if (!info) {
            if (err) *err = "Tensor not found: " + name;
            return false;
        }
        return read_tensor_slice(*info, offset_bytes, len_bytes, dst, err);
    }

private:
    struct MemoryCursor {
        const uint8_t* data = nullptr;
        size_t size = 0;
        uint64_t pos = 0;

        uint64_t remaining() const noexcept {
            const uint64_t sz = static_cast<uint64_t>(size);
            return (pos <= sz) ? (sz - pos) : 0u;
        }

        bool read(void* dst, size_t n) noexcept {
            if (static_cast<uint64_t>(n) > remaining()) return false;
            if (n > 0) std::memcpy(dst, data + static_cast<size_t>(pos), n);
            pos += static_cast<uint64_t>(n);
            return true;
        }
    };

    struct FileCursor {
        const nexus::io::NexusDirectFile& file;
        uint64_t total_size = 0;
        uint64_t pos = 0;
        uint64_t buf_base = 0;
        size_t buf_len = 0;
        std::vector<uint8_t> buf = std::vector<uint8_t>(256u << 10);

        uint64_t remaining() const noexcept {
            return (pos <= total_size) ? (total_size - pos) : 0u;
        }

        bool read(void* dst, size_t n) {
            if (static_cast<uint64_t>(n) > remaining()) return false;
            uint8_t* out = static_cast<uint8_t*>(dst);
            size_t done = 0;
            while (done < n) {
                if (pos >= buf_base && pos - buf_base < static_cast<uint64_t>(buf_len)) {
                    const size_t off = static_cast<size_t>(pos - buf_base);
                    const size_t take = std::min<size_t>(buf_len - off, n - done);
                    std::memcpy(out + done, buf.data() + off, take);
                    pos += static_cast<uint64_t>(take);
                    done += take;
                    continue;
                }
                const uint64_t rem_file = remaining();
                if (n - done >= buf.size()) {
                    const size_t direct_n = n - done;
                    if (!file.read_at(pos, out + done, direct_n)) return false;
                    pos += static_cast<uint64_t>(direct_n);
                    done += direct_n;
                    continue;
                }
                const size_t fill = static_cast<size_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(buf.size()), rem_file));
                if (!file.read_at(pos, buf.data(), fill)) return false;
                buf_base = pos;
                buf_len = fill;
            }
            return true;
        }
    };

    template <typename Cursor>
    static bool read_le_u16(Cursor& c, uint16_t& out) {
        uint8_t b[2];
        if (!c.read(b, 2)) return false;
        out = static_cast<uint16_t>(b[0] | (static_cast<uint16_t>(b[1]) << 8));
        return true;
    }

    template <typename Cursor>
    static bool read_le_u32(Cursor& c, uint32_t& out) {
        uint8_t b[4];
        if (!c.read(b, 4)) return false;
        out = static_cast<uint32_t>(b[0]) |
              (static_cast<uint32_t>(b[1]) << 8) |
              (static_cast<uint32_t>(b[2]) << 16) |
              (static_cast<uint32_t>(b[3]) << 24);
        return true;
    }

    template <typename Cursor>
    static bool read_le_u64(Cursor& c, uint64_t& out) {
        uint8_t b[8];
        if (!c.read(b, 8)) return false;
        out = static_cast<uint64_t>(b[0]) |
              (static_cast<uint64_t>(b[1]) << 8) |
              (static_cast<uint64_t>(b[2]) << 16) |
              (static_cast<uint64_t>(b[3]) << 24) |
              (static_cast<uint64_t>(b[4]) << 32) |
              (static_cast<uint64_t>(b[5]) << 40) |
              (static_cast<uint64_t>(b[6]) << 48) |
              (static_cast<uint64_t>(b[7]) << 56);
        return true;
    }

    template <typename Cursor>
    static bool read_gguf_string(Cursor& c, std::string& out, std::string* err) {
        uint64_t len = 0;
        if (!read_le_u64(c, len)) {
            if (err) *err = "Truncated GGUF string length";
            return false;
        }
        if (len > kMaxStringBytes || len > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            if (err) *err = "GGUF string exceeds safety limit";
            return false;
        }
        if (len > c.remaining()) {
            if (err) *err = "Truncated GGUF string payload";
            return false;
        }
        out.resize(static_cast<size_t>(len));
        if (len > 0 && !c.read(out.data(), static_cast<size_t>(len))) {
            if (err) *err = "Truncated GGUF string payload";
            return false;
        }
        return true;
    }

    template <typename Cursor>
    static bool read_gguf_value(
        Cursor& c,
        GgufValueType vtype,
        uint32_t depth,
        uint64_t& total_arr_elems,
        GgufValue& out,
        std::string* err
    ) {
        out = GgufValue{};
        out.type = vtype;
        switch (vtype) {
            case GgufValueType::UINT8: {
                uint8_t v = 0;
                if (!c.read(&v, 1)) return false;
                out.u64 = v;
                return true;
            }
            case GgufValueType::INT8: {
                int8_t v = 0;
                if (!c.read(&v, 1)) return false;
                out.i64 = v;
                return true;
            }
            case GgufValueType::UINT16: {
                uint16_t v = 0;
                if (!read_le_u16(c, v)) return false;
                out.u64 = v;
                return true;
            }
            case GgufValueType::INT16: {
                uint16_t raw = 0;
                if (!read_le_u16(c, raw)) return false;
                int16_t v = 0;
                std::memcpy(&v, &raw, 2);
                out.i64 = v;
                return true;
            }
            case GgufValueType::UINT32: {
                uint32_t v = 0;
                if (!read_le_u32(c, v)) return false;
                out.u64 = v;
                return true;
            }
            case GgufValueType::INT32: {
                uint32_t raw = 0;
                if (!read_le_u32(c, raw)) return false;
                int32_t v = 0;
                std::memcpy(&v, &raw, 4);
                out.i64 = v;
                return true;
            }
            case GgufValueType::FLOAT32: {
                uint32_t raw = 0;
                if (!read_le_u32(c, raw)) return false;
                float f = 0.0f;
                std::memcpy(&f, &raw, 4);
                out.f64 = static_cast<double>(f);
                return true;
            }
            case GgufValueType::BOOL: {
                uint8_t v = 0;
                if (!c.read(&v, 1)) return false;
                out.b = (v != 0u);
                return true;
            }
            case GgufValueType::STRING:
                return read_gguf_string(c, out.str, err);
            case GgufValueType::UINT64:
                return read_le_u64(c, out.u64);
            case GgufValueType::INT64: {
                uint64_t raw = 0;
                if (!read_le_u64(c, raw)) return false;
                int64_t v = 0;
                std::memcpy(&v, &raw, 8);
                out.i64 = v;
                return true;
            }
            case GgufValueType::FLOAT64: {
                uint64_t raw = 0;
                if (!read_le_u64(c, raw)) return false;
                std::memcpy(&out.f64, &raw, 8);
                return true;
            }
            case GgufValueType::ARRAY: {
                if (depth >= kMaxArrayDepth) {
                    if (err) *err = "GGUF array nesting exceeds maximum depth";
                    return false;
                }
                uint32_t elem_type_raw = 0;
                uint64_t count = 0;
                if (!read_le_u32(c, elem_type_raw) || !read_le_u64(c, count)) {
                    if (err) *err = "Truncated GGUF array header";
                    return false;
                }
                const auto elem_type = static_cast<GgufValueType>(elem_type_raw);
                uint64_t min_elem_bytes = 0u;
                if (!gguf_min_value_bytes(elem_type, min_elem_bytes)) {
                    if (err) *err = "Unknown GGUF array element type: " + std::to_string(elem_type_raw);
                    return false;
                }
                if (count > kMaxArrayLen || count > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                    if (err) *err = "GGUF array length exceeds safety limit";
                    return false;
                }
                if (count > c.remaining() / min_elem_bytes) {
                    if (err) *err = "GGUF array length exceeds remaining file bytes";
                    return false;
                }
                if (count > kMaxTotalArrayElems - std::min<uint64_t>(total_arr_elems, kMaxTotalArrayElems)) {
                    if (err) *err = "GGUF cumulative array elements exceed safety limit";
                    return false;
                }
                total_arr_elems += count;
                out.array_elem_type = elem_type;
                out.arr.resize(static_cast<size_t>(count));
                for (uint64_t i = 0; i < count; ++i) {
                    if (!read_gguf_value(c, out.array_elem_type, depth + 1u, total_arr_elems, out.arr[static_cast<size_t>(i)], err)) {
                        if (err && err->empty()) *err = "Invalid or truncated GGUF array element";
                        return false;
                    }
                }
                return true;
            }
            default:
                if (err) *err = "Unknown GGUF metadata value type: " + std::to_string(static_cast<uint32_t>(vtype));
                return false;
        }
    }

    template <typename Cursor>
    bool parse_from_cursor(Cursor& cur, uint64_t total_size, std::string* err) {
        char magic[4] = {};
        if (!cur.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            if (err) *err = "Invalid GGUF magic header";
            return false;
        }
        if (!read_le_u32(cur, version_) || (version_ != 2u && version_ != 3u)) {
            if (err) *err = "Unsupported GGUF version (expected 2 or 3)";
            return false;
        }
        uint64_t n_tensors = 0;
        uint64_t n_kv = 0;
        if (!read_le_u64(cur, n_tensors) || !read_le_u64(cur, n_kv)) {
            if (err) *err = "Truncated GGUF header counts";
            return false;
        }
        if (n_tensors > (1u << 22) || n_kv > (1u << 22)) {
            if (err) *err = "GGUF header counts exceed safety limit";
            return false;
        }
        // Minimum encoded entry sizes: KV >= 8(key_len)+4(type)+1(val)=13B, tensor >= 8+4+4+8=24B.
        if (n_kv > cur.remaining() / 13u || n_tensors > cur.remaining() / 24u) {
            if (err) *err = "GGUF header counts exceed remaining file bytes";
            return false;
        }

        uint64_t total_arr_elems = 0u;
        metadata_.reserve(static_cast<size_t>(std::min<uint64_t>(n_kv, 65536u)));
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            if (!read_gguf_string(cur, key, err)) return false;
            uint32_t vtype_raw = 0;
            if (!read_le_u32(cur, vtype_raw)) {
                if (err) *err = "Truncated GGUF KV type for key: " + key;
                return false;
            }
            GgufValue val;
            if (!read_gguf_value(cur, static_cast<GgufValueType>(vtype_raw), 0u, total_arr_elems, val, err)) {
                if (err && err->empty()) *err = "Failed to parse GGUF KV value for key: " + key;
                return false;
            }
            metadata_[std::move(key)] = std::move(val);
        }

        alignment_ = kDefaultAlignment;
        if (const GgufValue* al = find_kv("general.alignment")) {
            uint64_t a = 0;
            if (!al->as_u64(a) || a == 0u || a > kMaxAlignmentBytes || (a & (a - 1u)) != 0u) {
                if (err) *err = "Invalid general.alignment metadata value";
                return false;
            }
            alignment_ = a;
        }

        tensors_.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 65536u)));
        tensor_index_.reserve(static_cast<size_t>(std::min<uint64_t>(n_tensors, 65536u)));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorInfo ti;
            if (!read_gguf_string(cur, ti.name, err)) return false;
            if (tensor_index_.find(ti.name) != tensor_index_.end()) {
                if (err) *err = "Duplicate GGUF tensor name: " + ti.name;
                return false;
            }
            uint32_t n_dims = 0;
            if (!read_le_u32(cur, n_dims) || n_dims > kMaxDims) {
                if (err) *err = "Invalid GGUF tensor ndims for: " + ti.name;
                return false;
            }
            ti.dims.resize(n_dims);
            uint64_t elems = (n_dims == 0u) ? 0u : 1u;
            for (uint32_t d = 0; d < n_dims; ++d) {
                if (!read_le_u64(cur, ti.dims[d])) {
                    if (err) *err = "Truncated GGUF tensor dim for: " + ti.name;
                    return false;
                }
                if (ti.dims[d] > 0u && elems > std::numeric_limits<uint64_t>::max() / ti.dims[d]) {
                    if (err) *err = "Tensor element count overflow for: " + ti.name;
                    return false;
                }
                elems *= ti.dims[d];
            }
            if (!read_le_u32(cur, ti.ggml_type) || !read_le_u64(cur, ti.relative_offset)) {
                if (err) *err = "Truncated GGUF tensor descriptor for: " + ti.name;
                return false;
            }
            ti.n_elements = elems;
            uint32_t be = 0, bb = 0;
            if (!ggml_type_layout(ti.ggml_type, be, bb)) {
                if (err) *err = "Unsupported GGML tensor type " + std::to_string(ti.ggml_type) + " for: " + ti.name;
                return false;
            }
            if (elems % be != 0u) {
                if (err) *err = "Tensor element count not divisible by block size for: " + ti.name;
                return false;
            }
            const uint64_t n_blocks = elems / be;
            if (n_blocks > std::numeric_limits<uint64_t>::max() / bb) {
                if (err) *err = "Tensor byte size overflow for: " + ti.name;
                return false;
            }
            ti.byte_size = n_blocks * bb;
            tensor_index_.emplace(ti.name, tensors_.size());
            tensors_.push_back(std::move(ti));
        }

        const uint64_t rem = cur.pos % alignment_;
        const uint64_t pad = (rem == 0u) ? 0u : (alignment_ - rem);
        if (cur.pos > std::numeric_limits<uint64_t>::max() - pad) {
            if (err) *err = "GGUF data offset overflow";
            return false;
        }
        data_offset_ = cur.pos + pad;
        if (tensors_.empty()) {
            // Metadata-only GGUF files may omit trailing alignment padding after KVs.
            if (data_offset_ > total_size) data_offset_ = total_size;
        } else if (data_offset_ > total_size) {
            if (err) *err = "GGUF data section offset exceeds total size";
            return false;
        }
        for (auto& ti : tensors_) {
            if (ti.relative_offset > total_size - data_offset_) {
                if (err) *err = "Tensor offset exceeds GGUF bounds for: " + ti.name;
                return false;
            }
            ti.file_offset = data_offset_ + ti.relative_offset;
            if (ti.byte_size > total_size - ti.file_offset) {
                if (err) *err = "Tensor payload exceeds GGUF bounds for: " + ti.name;
                return false;
            }
        }
        return true;
    }

    uint32_t version_ = 0;
    uint64_t alignment_ = kDefaultAlignment;
    uint64_t data_offset_ = 0;
    const uint8_t* mem_ptr_ = nullptr;
    size_t mem_size_ = 0;
    nexus::io::NexusDirectFile file_;
    std::unordered_map<std::string, GgufValue> metadata_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

struct ShardedGgufTensorLoc {
    uint32_t shard_idx = 0u;
    const GgufTensorInfo* info = nullptr;
    std::string shard_path;
};

class ShardedGgufSet {
public:
    void reset() noexcept {
        shards_.clear();
        shard_paths_.clear();
        tensor_map_.clear();
    }

    static std::string resolve_shard1_path(const std::string& path_utf8) {
        ShardPatternInfo pat;
        if (!parse_shard_pattern(path_utf8, pat) || pat.total <= 1u || pat.idx == 1u) {
            return {};
        }
        return format_shard_path(pat, 1u);
    }

    bool open(const std::string& path_utf8, std::string* err = nullptr) {
        reset();
        if (path_utf8.empty()) {
            if (err) *err = "Empty GGUF path";
            return false;
        }

        ShardPatternInfo pat;
        const bool is_pat = parse_shard_pattern(path_utf8, pat);
        std::vector<std::string> discovered;
        bool require_all_shards = false;

        if (is_pat && pat.total >= 2u) {
            if (pat.idx == 0u || pat.idx > pat.total) {
                if (err) *err = "Invalid GGUF shard index in filename: " + path_utf8;
                return false;
            }
            if (pat.total_len >= 4u && pat.idx_len == pat.total_len) {
                require_all_shards = true;
            } else if (pat.idx_len == pat.total_len) {
                // Short patterns (e.g. -1-of-2.gguf): require full set if any sibling exists
                // or if split.count > 1 is declared inside the file header.
                bool any_sibling = false;
                for (uint32_t k = 1u; k <= pat.total; ++k) {
                    if (k == pat.idx) continue;
                    nexus::io::NexusDirectFile probe;
                    if (probe.open(format_shard_path(pat, k), false, nullptr)) {
                        any_sibling = true;
                        break;
                    }
                }
                if (any_sibling) {
                    require_all_shards = true;
                } else {
                    NexusGgufReader probe_reader;
                    if (probe_reader.open_file(path_utf8, err)) {
                        const uint32_t sc = probe_reader.get_u32("split.count", 1u);
                        if (sc > 1u) {
                            require_all_shards = true;
                        } else {
                            shards_.push_back(std::move(probe_reader));
                            shard_paths_.push_back(path_utf8);
                        }
                    } else {
                        return false;
                    }
                }
            }
            if (require_all_shards) {
                discovered.reserve(pat.total);
                for (uint32_t k = 1u; k <= pat.total; ++k) {
                    discovered.push_back(format_shard_path(pat, k));
                }
            }
        }

        if (shards_.empty()) {
            if (discovered.empty()) {
                discovered.push_back(path_utf8);
            }
            shards_.reserve(discovered.size());
            shard_paths_.reserve(discovered.size());
            for (size_t i = 0u; i < discovered.size(); ++i) {
                NexusGgufReader reader;
                std::string shard_err;
                if (!reader.open_file(discovered[i], &shard_err)) {
                    if (err) {
                        *err = (require_all_shards ? "Missing or unreadable GGUF shard '" : "Failed to open GGUF shard '") +
                               discovered[i] + "': " + shard_err;
                    }
                    reset();
                    return false;
                }
                shards_.push_back(std::move(reader));
                shard_paths_.push_back(discovered[i]);
            }
        }

        for (uint32_t si = 0u; si < static_cast<uint32_t>(shards_.size()); ++si) {
            const auto& tlist = shards_[si].tensors();
            for (size_t ti = 0u; ti < tlist.size(); ++ti) {
                if (!tensor_map_.emplace(tlist[ti].name, std::pair<uint32_t, size_t>{si, ti}).second) {
                    if (err) {
                        *err = "Duplicate tensor '" + tlist[ti].name + "' across GGUF shards (conflict in '" +
                               shard_paths_[si] + "')";
                    }
                    reset();
                    return false;
                }
            }
        }
        return !shards_.empty();
    }

    size_t shard_count() const noexcept { return shards_.size(); }
    const std::string& shard_path(size_t i) const { return shard_paths_[i]; }
    const NexusGgufReader& shard(size_t i) const { return shards_[i]; }
    const std::unordered_map<std::string, std::pair<uint32_t, size_t>>& tensor_index() const noexcept {
        return tensor_map_;
    }

    const GgufValue* find_kv(const std::string& key) const noexcept {
        for (const auto& s : shards_) {
            const GgufValue* v = s.find_kv(key);
            if (v) return v;
        }
        return nullptr;
    }

    uint32_t get_u32(const std::string& key, uint32_t default_val = 0u) const noexcept {
        const GgufValue* v = find_kv(key);
        if (!v) return default_val;
        uint64_t u = 0;
        if (v->as_u64(u) && u <= std::numeric_limits<uint32_t>::max()) {
            return static_cast<uint32_t>(u);
        }
        return default_val;
    }

    int32_t get_i32(const std::string& key, int32_t default_val = 0) const noexcept {
        const GgufValue* v = find_kv(key);
        if (!v) return default_val;
        int64_t i = 0;
        if (v->as_i64(i) && i >= std::numeric_limits<int32_t>::min() && i <= std::numeric_limits<int32_t>::max()) {
            return static_cast<int32_t>(i);
        }
        return default_val;
    }

    float get_f32(const std::string& key, float default_val = 0.0f) const noexcept {
        const GgufValue* v = find_kv(key);
        if (!v) return default_val;
        double d = 0.0;
        if (v->as_f64(d)) return static_cast<float>(d);
        return default_val;
    }

    std::string get_str(const std::string& key, const std::string& default_val = "") const {
        const GgufValue* v = find_kv(key);
        if (!v || v->type != GgufValueType::STRING) return default_val;
        return v->str;
    }

    bool get_string_array(const std::string& key, std::vector<std::string>& out_vec) const {
        return extract_string_array(find_kv(key), out_vec);
    }

    bool get_f32_array(const std::string& key, std::vector<float>& out_vec) const {
        return extract_f32_array(find_kv(key), out_vec);
    }

    bool get_i32_array(const std::string& key, std::vector<int32_t>& out_vec) const {
        return extract_i32_array(find_kv(key), out_vec);
    }

    const GgufTensorInfo* find_tensor(const std::string& name) const noexcept {
        auto it = tensor_map_.find(name);
        if (it == tensor_map_.end()) return nullptr;
        return &shards_[it->second.first].tensors()[it->second.second];
    }

    bool tensor_location(const std::string& name, ShardedGgufTensorLoc& out_loc) const {
        auto it = tensor_map_.find(name);
        if (it == tensor_map_.end()) return false;
        const uint32_t si = it->second.first;
        const size_t ti = it->second.second;
        out_loc.shard_idx = si;
        out_loc.info = &shards_[si].tensors()[ti];
        out_loc.shard_path = shard_paths_[si];
        return true;
    }

    bool read_tensor_slice(
        const std::string& name,
        uint64_t offset_bytes,
        uint64_t len_bytes,
        void* dst,
        std::string* err = nullptr
    ) const {
        auto it = tensor_map_.find(name);
        if (it == tensor_map_.end()) {
            if (err) *err = "Tensor not found in ShardedGgufSet: " + name;
            return false;
        }
        const auto& reader = shards_[it->second.first];
        const auto& info = reader.tensors()[it->second.second];
        return reader.read_tensor_slice(info, offset_bytes, len_bytes, dst, err);
    }

private:
    struct ShardPatternInfo {
        std::string prefix;
        std::string total_str;
        std::string ext;
        uint32_t idx = 0u;
        uint32_t total = 0u;
        size_t idx_len = 0u;
        size_t total_len = 0u;
    };

    static bool is_digits(const std::string& s, size_t pos, size_t len) noexcept {
        if (pos > s.size() || len > s.size() - pos) return false;
        for (size_t i = 0u; i < len; ++i) {
            const char c = s[pos + i];
            if (c < '0' || c > '9') return false;
        }
        return len > 0u;
    }

    static bool parse_u32_decimal(const std::string& s, size_t pos, size_t len, uint32_t& out) noexcept {
        if (!is_digits(s, pos, len)) return false;
        uint64_t acc = 0u;
        for (size_t i = 0u; i < len; ++i) {
            acc = acc * 10u + static_cast<uint64_t>(s[pos + i] - '0');
            if (acc > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
        }
        out = static_cast<uint32_t>(acc);
        return true;
    }

    static bool eq_ascii_ci(const std::string& s, size_t pos, const char* lit, size_t len) noexcept {
        if (pos > s.size() || len > s.size() - pos) return false;
        for (size_t i = 0u; i < len; ++i) {
            char a = s[pos + i];
            char b = lit[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) return false;
        }
        return true;
    }

    static std::string format_shard_path(const ShardPatternInfo& pat, uint32_t shard_1based) {
        std::string ks = std::to_string(shard_1based);
        if (ks.size() < pat.total_len) ks.insert(0u, pat.total_len - ks.size(), '0');
        std::string out;
        out.reserve(pat.prefix.size() + ks.size() + 4u + pat.total_str.size() + pat.ext.size());
        out.append(pat.prefix);
        out.append(ks);
        out.append("-of-", 4u);
        out.append(pat.total_str);
        out.append(pat.ext);
        return out;
    }

    static bool parse_shard_pattern(const std::string& path_utf8, ShardPatternInfo& out) {
        // Match basename suffix "[*-]NNNNN-of-MMMMM.gguf" (pure string scan, zero <regex> bloat).
        static constexpr const char kExt[] = ".gguf";
        static constexpr size_t kExtLen = 5u;
        static constexpr const char kOf[] = "-of-";
        static constexpr size_t kOfLen = 4u;
        const size_t dir_end = path_utf8.find_last_of("/\\");
        const size_t base_start = (dir_end == std::string::npos) ? 0u : (dir_end + 1u);
        if (path_utf8.size() < base_start + 11u) return false;
        if (!eq_ascii_ci(path_utf8, path_utf8.size() - kExtLen, kExt, kExtLen)) return false;

        const size_t stem_end = path_utf8.size() - kExtLen;
        if (stem_end <= base_start + kOfLen) return false;
        const size_t of_pos = path_utf8.rfind(kOf, stem_end - 1u);
        if (of_pos == std::string::npos || of_pos <= base_start) return false;

        const size_t total_pos = of_pos + kOfLen;
        const size_t total_len = stem_end - total_pos;
        if (total_len < 1u || total_len > 6u || !is_digits(path_utf8, total_pos, total_len)) return false;

        const size_t dash_pos = path_utf8.rfind('-', of_pos - 1u);
        const size_t idx_pos = (dash_pos == std::string::npos || dash_pos < base_start) ? base_start : (dash_pos + 1u);
        if (idx_pos >= of_pos) return false;
        const size_t idx_len = of_pos - idx_pos;
        if (idx_len < 1u || idx_len > 6u || !is_digits(path_utf8, idx_pos, idx_len)) return false;

        uint32_t idx_val = 0u;
        uint32_t total_val = 0u;
        if (!parse_u32_decimal(path_utf8, idx_pos, idx_len, idx_val) ||
            !parse_u32_decimal(path_utf8, total_pos, total_len, total_val)) {
            return false;
        }
        if (total_val == 0u || total_val > 4096u) return false;

        out.prefix = path_utf8.substr(0u, idx_pos);
        out.total_str = path_utf8.substr(total_pos, total_len);
        out.ext = path_utf8.substr(stem_end, kExtLen);
        out.idx = idx_val;
        out.total = total_val;
        out.idx_len = idx_len;
        out.total_len = total_len;
        return true;
    }

    std::vector<NexusGgufReader> shards_;
    std::vector<std::string> shard_paths_;
    std::unordered_map<std::string, std::pair<uint32_t, size_t>> tensor_map_;
};

}  // namespace nexus::gguf
