#pragma once
/*
 * NEXUS v51.0 INFINITY — Zero-Dependency Header-Only Safetensors Reader
 *
 * Supports:
 *   - Single `.safetensors` files (8-byte LE header length + JSON header + raw tensor payload)
 *   - Sharded `.safetensors.index.json` checkpoints (`weight_map` + multi-shard RAII handles)
 *
 * Strict portable C++20 (MSVC 2022 / GCC / Clang / Android ARM64 NDK).
 * Zero external dependencies. No exported symbols or thread-local state.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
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

namespace nexus::safetensors {

enum class Dtype : uint32_t {
    F32     = 0,
    F16     = 1,
    BF16    = 2,
    I8      = 3,
    U8      = 4,
    I16     = 5,
    I32     = 6,
    I64     = 7,
    F8_E4M3 = 8,
    F8_E5M2 = 9,
    BOOL    = 10,
    U16     = 11,
    U32     = 12,
    U64     = 13,
    F64     = 14
};

inline constexpr uint64_t dtype_byte_size(Dtype dt) noexcept {
    switch (dt) {
        case Dtype::I8:
        case Dtype::U8:
        case Dtype::F8_E4M3:
        case Dtype::F8_E5M2:
        case Dtype::BOOL:
            return 1u;
        case Dtype::F16:
        case Dtype::BF16:
        case Dtype::I16:
        case Dtype::U16:
            return 2u;
        case Dtype::F32:
        case Dtype::I32:
        case Dtype::U32:
            return 4u;
        case Dtype::I64:
        case Dtype::U64:
        case Dtype::F64:
            return 8u;
        default:
            return 0u;
    }
}

inline constexpr std::string_view dtype_name(Dtype dt) noexcept {
    switch (dt) {
        case Dtype::F32:     return "F32";
        case Dtype::F16:     return "F16";
        case Dtype::BF16:    return "BF16";
        case Dtype::I8:      return "I8";
        case Dtype::U8:      return "U8";
        case Dtype::I16:     return "I16";
        case Dtype::I32:     return "I32";
        case Dtype::I64:     return "I64";
        case Dtype::F8_E4M3: return "F8_E4M3";
        case Dtype::F8_E5M2: return "F8_E5M2";
        case Dtype::BOOL:    return "BOOL";
        case Dtype::U16:     return "U16";
        case Dtype::U32:     return "U32";
        case Dtype::U64:     return "U64";
        case Dtype::F64:     return "F64";
        default:             return "UNKNOWN";
    }
}

inline bool parse_dtype(std::string_view sv, Dtype& out) noexcept {
    if (sv == "F32")     { out = Dtype::F32;     return true; }
    if (sv == "F16")     { out = Dtype::F16;     return true; }
    if (sv == "BF16")    { out = Dtype::BF16;    return true; }
    if (sv == "I8")      { out = Dtype::I8;      return true; }
    if (sv == "U8")      { out = Dtype::U8;      return true; }
    if (sv == "I16")     { out = Dtype::I16;     return true; }
    if (sv == "I32")     { out = Dtype::I32;     return true; }
    if (sv == "I64")     { out = Dtype::I64;     return true; }
    if (sv == "F8_E4M3") { out = Dtype::F8_E4M3; return true; }
    if (sv == "F8_E5M2") { out = Dtype::F8_E5M2; return true; }
    if (sv == "BOOL")    { out = Dtype::BOOL;    return true; }
    if (sv == "U16")     { out = Dtype::U16;     return true; }
    if (sv == "U32")     { out = Dtype::U32;     return true; }
    if (sv == "U64")     { out = Dtype::U64;     return true; }
    if (sv == "F64")     { out = Dtype::F64;     return true; }
    return false;
}

struct TensorInfo {
    std::string name;
    Dtype dtype = Dtype::F32;
    std::vector<uint64_t> shape;
    uint64_t data_offset_begin = 0u;
    uint64_t data_offset_end = 0u;
    uint64_t file_offset = 0u;
    uint64_t n_elements = 0u;
    uint64_t byte_size = 0u;
    uint32_t shard_idx = 0u;
};

namespace detail {

class SafetensorsFile {
public:
    SafetensorsFile() = default;
    ~SafetensorsFile() noexcept { close(); }

    SafetensorsFile(const SafetensorsFile&) = delete;
    SafetensorsFile& operator=(const SafetensorsFile&) = delete;

    SafetensorsFile(SafetensorsFile&& other) noexcept { move_from(std::move(other)); }
    SafetensorsFile& operator=(SafetensorsFile&& other) noexcept {
        if (this != &other) {
            close();
            move_from(std::move(other));
        }
        return *this;
    }

    bool open(const std::string& path_utf8, std::string* err = nullptr) {
        close();
        if (path_utf8.empty()) {
            if (err) *err = "Empty safetensors path";
            return false;
        }
#if defined(_WIN32)
        std::wstring wpath;
        const int req = ::MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8.data(), static_cast<int>(path_utf8.size()), nullptr, 0);
        if (req <= 0) {
            if (err) *err = "Invalid UTF-8 path: " + path_utf8;
            return false;
        }
        wpath.resize(static_cast<size_t>(req));
        if (::MultiByteToWideChar(
                CP_UTF8, MB_ERR_INVALID_CHARS, path_utf8.data(), static_cast<int>(path_utf8.size()),
                wpath.data(), req) <= 0) {
            if (err) *err = "Failed to convert path to UTF-16: " + path_utf8;
            return false;
        }
        constexpr DWORD kShare = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        HANDLE h = ::CreateFileW(
            wpath.c_str(),
            GENERIC_READ,
            kShare,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            if (err) *err = "CreateFileW failed for '" + path_utf8 + "' (err " + std::to_string(::GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER sz{};
        if (!::GetFileSizeEx(h, &sz) || sz.QuadPart < 0) {
            if (err) *err = "GetFileSizeEx failed for '" + path_utf8 + "'";
            ::CloseHandle(h);
            return false;
        }
        handle_ = h;
        file_size_ = static_cast<uint64_t>(sz.QuadPart);
        path_ = path_utf8;
        return true;
#else
        const int fd = ::open(path_utf8.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "open failed for '" + path_utf8 + "' (errno " + std::to_string(errno) + ")";
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            if (err) *err = "fstat failed for '" + path_utf8 + "'";
            ::close(fd);
            return false;
        }
        if (!S_ISREG(st.st_mode)) {
            if (err) *err = "Path is not a regular file: " + path_utf8;
            ::close(fd);
            return false;
        }
        fd_ = fd;
        file_size_ = static_cast<uint64_t>(st.st_size);
        path_ = path_utf8;
        return true;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        file_size_ = 0u;
        path_.clear();
    }

    bool is_open() const noexcept {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    uint64_t file_size() const noexcept { return file_size_; }
    const std::string& path() const noexcept { return path_; }

    bool read_at(uint64_t offset, void* dst, size_t len, std::string* err = nullptr) const {
        if (!is_open()) {
            if (err) *err = "Safetensors file is not open";
            return false;
        }
        if (len == 0u) return true;
        if (!dst) {
            if (err) *err = "Null destination buffer";
            return false;
        }
        if (offset > file_size_ || static_cast<uint64_t>(len) > file_size_ - offset) {
            if (err) *err = "Read exceeds file bounds: " + path_;
            return false;
        }
#if defined(_WIN32)
        HANDLE ev = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (!ev) {
            if (err) *err = "CreateEventW failed (err " + std::to_string(::GetLastError()) + ")";
            return false;
        }
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        bool ok = true;
        while (done < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - done, 16u << 20));
            const uint64_t pos = offset + static_cast<uint64_t>(done);
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFu);
            ov.OffsetHigh = static_cast<DWORD>(pos >> 32u);
            ov.hEvent = ev;
            ::ResetEvent(ev);

            DWORD got = 0u;
            const BOOL res = ::ReadFile(handle_, out + done, chunk, &got, &ov);
            if (!res) {
                DWORD gle = ::GetLastError();
                if (gle == ERROR_IO_PENDING) {
                    if (!::GetOverlappedResult(handle_, &ov, &got, TRUE)) {
                        gle = ::GetLastError();
                        if (err) *err = "GetOverlappedResult failed (err " + std::to_string(gle) + ")";
                        ok = false;
                        break;
                    }
                } else {
                    if (err) *err = "ReadFile failed (err " + std::to_string(gle) + ")";
                    ok = false;
                    break;
                }
            }
            if (got == 0u) {
                if (err) *err = "Unexpected EOF during ReadFile: " + path_;
                ok = false;
                break;
            }
            done += static_cast<size_t>(got);
        }
        ::CloseHandle(ev);
        return ok && done == len;
#else
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        while (done < len) {
            const uint64_t pos = offset + static_cast<uint64_t>(done);
            if (pos > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
                if (err) *err = "File offset exceeds off_t range";
                return false;
            }
            const ssize_t got = ::pread(fd_, out + done, len - done, static_cast<off_t>(pos));
            if (got < 0) {
                if (errno == EINTR) continue;
                if (err) *err = "pread failed (errno " + std::to_string(errno) + ")";
                return false;
            }
            if (got == 0) {
                if (err) *err = "Unexpected EOF during pread: " + path_;
                return false;
            }
            done += static_cast<size_t>(got);
        }
        return true;
#endif
    }

private:
    void move_from(SafetensorsFile&& other) noexcept {
#if defined(_WIN32)
        handle_ = other.handle_;
        other.handle_ = INVALID_HANDLE_VALUE;
#else
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
        file_size_ = other.file_size_;
        path_ = std::move(other.path_);
        other.file_size_ = 0u;
    }

#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    uint64_t file_size_ = 0u;
    std::string path_;
};

inline uint64_t read_le_u64_bytes(const uint8_t b[8]) noexcept {
    return static_cast<uint64_t>(b[0]) |
           (static_cast<uint64_t>(b[1]) << 8u) |
           (static_cast<uint64_t>(b[2]) << 16u) |
           (static_cast<uint64_t>(b[3]) << 24u) |
           (static_cast<uint64_t>(b[4]) << 32u) |
           (static_cast<uint64_t>(b[5]) << 40u) |
           (static_cast<uint64_t>(b[6]) << 48u) |
           (static_cast<uint64_t>(b[7]) << 56u);
}

inline bool ends_with_ci(std::string_view s, std::string_view suffix) noexcept {
    if (suffix.size() > s.size()) return false;
    const size_t off = s.size() - suffix.size();
    for (size_t i = 0u; i < suffix.size(); ++i) {
        char a = s[off + i];
        char b = suffix[i];
        if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

inline std::string parent_directory(const std::string& path) {
    const size_t sep = path.find_last_of("/\\");
    if (sep == std::string::npos) return {};
    if (sep == 0u) return path.substr(0u, 1u);
    return path.substr(0u, sep);
}

inline bool is_safe_relative_shard(const std::string& rel) noexcept {
    if (rel.empty()) return false;
    if (rel[0] == '/' || rel[0] == '\\') return false;
    if (rel.size() >= 2u &&
        ((rel[0] >= 'a' && rel[0] <= 'z') || (rel[0] >= 'A' && rel[0] <= 'Z')) &&
        rel[1] == ':') {
        return false;
    }
    size_t start = 0u;
    while (start <= rel.size()) {
        size_t end = rel.find_first_of("/\\", start);
        const std::string_view seg = (end == std::string::npos)
            ? std::string_view(rel.data() + start, rel.size() - start)
            : std::string_view(rel.data() + start, end - start);
        if (seg == "..") return false;
        if (end == std::string::npos) break;
        start = end + 1u;
    }
    return true;
}

inline std::string join_path(const std::string& dir, const std::string& rel) {
    if (dir.empty()) return rel;
    const char last = dir.back();
    if (last == '/' || last == '\\') return dir + rel;
    return dir + "/" + rel;
}

class JsonParser {
public:
    static constexpr uint32_t kMaxDepth = 16u;

    explicit JsonParser(std::string_view src) noexcept : src_(src) {}

    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool at_end() const noexcept { return pos_ >= src_.size(); }

    bool consume(char expected) noexcept {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != expected) return false;
        ++pos_;
        return true;
    }

    char peek() noexcept {
        skip_ws();
        return (pos_ < src_.size()) ? src_[pos_] : '\0';
    }

    bool parse_string(std::string& out, std::string* err) {
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            if (err) *err = "Expected JSON string";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const unsigned char ch = static_cast<unsigned char>(src_[pos_++]);
            if (ch == '"') return true;
            if (ch < 0x20u) {
                if (err) *err = "Unescaped control character in JSON string";
                return false;
            }
            if (ch != '\\') {
                out.push_back(static_cast<char>(ch));
                continue;
            }
            if (pos_ >= src_.size()) {
                if (err) *err = "Unterminated JSON escape sequence";
                return false;
            }
            const char esc = src_[pos_++];
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0u;
                    if (!parse_hex4(cp)) {
                        if (err) *err = "Invalid \\uXXXX escape in JSON string";
                        return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 6u > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1u] != 'u') {
                            if (err) *err = "Missing low surrogate in JSON string";
                            return false;
                        }
                        pos_ += 2u;
                        uint32_t low = 0u;
                        if (!parse_hex4(low) || low < 0xDC00u || low > 0xDFFFu) {
                            if (err) *err = "Invalid low surrogate in JSON string";
                            return false;
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10u) | (low - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        if (err) *err = "Unexpected lone low surrogate in JSON string";
                        return false;
                    }
                    append_utf8(cp, out);
                    break;
                }
                default:
                    if (err) *err = "Invalid escape character in JSON string";
                    return false;
            }
        }
        if (err) *err = "Unterminated JSON string";
        return false;
    }

    bool parse_u64(uint64_t& out, std::string* err) noexcept {
        skip_ws();
        if (pos_ >= src_.size()) {
            if (err) *err = "Expected JSON integer";
            return false;
        }
        const size_t start = pos_;
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                if (err) *err = "Leading zeros not allowed in JSON integer";
                return false;
            }
            if (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E')) {
                if (err) *err = "Expected unsigned integer, found floating-point JSON number";
                return false;
            }
            out = 0u;
            return true;
        }
        if (src_[pos_] < '1' || src_[pos_] > '9') {
            if (err) *err = "Expected non-negative JSON integer";
            return false;
        }
        uint64_t val = 0u;
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(src_[pos_++] - '0');
            if (val > (kMax - d) / 10u) {
                if (err) *err = "JSON uint64 overflow";
                return false;
            }
            val = val * 10u + d;
        }
        if (pos_ == start ||
            (pos_ < src_.size() && (src_[pos_] == '.' || src_[pos_] == 'e' || src_[pos_] == 'E'))) {
            if (err) *err = "Expected unsigned integer JSON value";
            return false;
        }
        out = val;
        return true;
    }

    bool parse_i64(int64_t& out, std::string* err) noexcept {
        skip_ws();
        if (pos_ >= src_.size()) {
            if (err) *err = "Expected JSON integer";
            return false;
        }
        bool neg = false;
        if (src_[pos_] == '-') {
            neg = true;
            ++pos_;
            if (pos_ >= src_.size()) {
                if (err) *err = "Truncated negative JSON integer";
                return false;
            }
        }
        uint64_t mag = 0u;
        if (!parse_u64(mag, err)) return false;
        if (neg) {
            constexpr uint64_t kAbsMin = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1u;
            if (mag > kAbsMin) {
                if (err) *err = "JSON int64 underflow";
                return false;
            }
            if (mag == kAbsMin) {
                out = std::numeric_limits<int64_t>::min();
            } else {
                out = -static_cast<int64_t>(mag);
            }
        } else {
            if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                if (err) *err = "JSON int64 overflow";
                return false;
            }
            out = static_cast<int64_t>(mag);
        }
        return true;
    }

    bool parse_bool(bool& out, std::string* err) noexcept {
        skip_ws();
        if (match_literal("true")) {
            out = true;
            return true;
        }
        if (match_literal("false")) {
            out = false;
            return true;
        }
        if (err) *err = "Expected JSON boolean";
        return false;
    }

    bool consume_null() noexcept {
        skip_ws();
        return match_literal("null");
    }

    bool parse_f64(double& out, std::string* err) noexcept {
        skip_ws();
        const size_t start = pos_;
        if (!skip_number(err)) return false;
        const std::string_view tok(src_.data() + start, pos_ - start);
        size_t i = 0u;
        bool neg = false;
        if (i < tok.size() && tok[i] == '-') {
            neg = true;
            ++i;
        }
        double val = 0.0;
        while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
            val = val * 10.0 + static_cast<double>(tok[i] - '0');
            ++i;
        }
        int64_t frac_digits = 0;
        if (i < tok.size() && tok[i] == '.') {
            ++i;
            while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
                if (frac_digits < 400) {
                    val = val * 10.0 + static_cast<double>(tok[i] - '0');
                    ++frac_digits;
                }
                ++i;
            }
        }
        int64_t exp_val = 0;
        if (i < tok.size() && (tok[i] == 'e' || tok[i] == 'E')) {
            ++i;
            bool exp_neg = false;
            if (i < tok.size() && (tok[i] == '+' || tok[i] == '-')) {
                exp_neg = (tok[i] == '-');
                ++i;
            }
            while (i < tok.size() && tok[i] >= '0' && tok[i] <= '9') {
                if (exp_val < 10000) {
                    exp_val = exp_val * 10 + static_cast<int64_t>(tok[i] - '0');
                }
                ++i;
            }
            if (exp_neg) exp_val = -exp_val;
        }
        if (val != 0.0) {
            int64_t net_exp = exp_val - frac_digits;
            if (net_exp < -350) {
                val = 0.0;
            } else if (net_exp > 350) {
                if (err) *err = "JSON floating-point overflow";
                return false;
            } else if (net_exp != 0) {
                uint64_t abs_exp = static_cast<uint64_t>(net_exp < 0 ? -net_exp : net_exp);
                double scale = 1.0;
                double base = 10.0;
                while (abs_exp > 0u) {
                    if (abs_exp & 1u) scale *= base;
                    abs_exp >>= 1u;
                    if (abs_exp > 0u) base *= base;
                }
                val = (net_exp > 0) ? (val * scale) : (val / scale);
            }
        }
        if (!std::isfinite(val)) {
            if (err) *err = "Non-finite JSON number";
            return false;
        }
        out = neg ? -val : val;
        return true;
    }

    // Parses a JSON string or scalar primitive (number / bool / null) into text.
    bool parse_scalar_as_string(std::string& out, std::string* err) {
        const char c = peek();
        if (c == '"') return parse_string(out, err);
        const size_t start = pos_;
        if (c == 't' && match_literal("true"))  { out = "true";  return true; }
        if (c == 'f' && match_literal("false")) { out = "false"; return true; }
        if (c == 'n' && match_literal("null"))  { out = "null";  return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (!skip_number(err)) return false;
            out.assign(src_.data() + start, pos_ - start);
            return true;
        }
        if (err) *err = "Expected JSON string or scalar primitive";
        return false;
    }

    bool skip_value(uint32_t depth, std::string* err) {
        if (depth >= kMaxDepth) {
            if (err) *err = "JSON nesting exceeds maximum depth";
            return false;
        }
        const char c = peek();
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp, err);
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k, err) || !consume(':')) {
                    if (err && err->empty()) *err = "Malformed JSON object";
                    return false;
                }
                if (!skip_value(depth + 1u, err)) return false;
                if (consume(',')) continue;
                if (consume('}')) return true;
                if (err) *err = "Expected ',' or '}' in JSON object";
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1u, err)) return false;
                if (consume(',')) continue;
                if (consume(']')) return true;
                if (err) *err = "Expected ',' or ']' in JSON array";
                return false;
            }
        }
        if (c == 't' && match_literal("true"))  return true;
        if (c == 'f' && match_literal("false")) return true;
        if (c == 'n' && match_literal("null"))  return true;
        if (c == '-' || (c >= '0' && c <= '9')) return skip_number(err);
        if (err) *err = "Unexpected token in JSON value";
        return false;
    }

private:
    bool match_literal(std::string_view lit) noexcept {
        if (pos_ + lit.size() > src_.size()) return false;
        if (src_.substr(pos_, lit.size()) != lit) return false;
        pos_ += lit.size();
        return true;
    }

    bool skip_number(std::string* err) noexcept {
        if (pos_ < src_.size() && src_[pos_] == '-') ++pos_;
        if (pos_ >= src_.size()) {
            if (err) *err = "Truncated JSON number";
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
        } else if (src_[pos_] >= '1' && src_[pos_] <= '9') {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        } else {
            if (err) *err = "Invalid JSON number";
            return false;
        }
        if (pos_ < src_.size() && src_[pos_] == '.') {
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                if (err) *err = "Invalid fractional JSON number";
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                if (err) *err = "Invalid exponent in JSON number";
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        return true;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos_ + 4u > src_.size()) return false;
        uint32_t v = 0u;
        for (size_t i = 0u; i < 4u; ++i) {
            const char c = src_[pos_++];
            int d = -1;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
            else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
            else return false;
            v = (v << 4u) | static_cast<uint32_t>(d);
        }
        out = v;
        return true;
    }

    static void append_utf8(uint32_t cp, std::string& out) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string_view src_;
    size_t pos_ = 0u;
};

} // namespace detail

class SafetensorsReader {
public:
    static constexpr uint64_t kMaxHeaderBytes = 256u << 20; // 256 MiB
    static constexpr uint32_t kMaxDims = 16u;

    void reset() noexcept {
        shards_.clear();
        shard_paths_.clear();
        tensors_.clear();
        tensor_index_.clear();
        metadata_.clear();
        total_tensor_bytes_ = 0u;
    }

    bool open(const std::string& path_utf8, std::string* err = nullptr) {
        reset();
        if (path_utf8.empty()) {
            if (err) *err = "Empty safetensors path";
            return false;
        }
        const bool ok = detail::ends_with_ci(path_utf8, ".json")
            ? open_index_json(path_utf8, err)
            : open_single_file(path_utf8, err);
        if (!ok) {
            reset();
            return false;
        }
        return true;
    }

    bool is_open() const noexcept { return !shards_.empty(); }
    size_t shard_count() const noexcept { return shards_.size(); }
    const std::string& shard_path(size_t i) const { return shard_paths_[i]; }
    size_t tensor_count() const noexcept { return tensors_.size(); }
    uint64_t total_tensor_bytes() const noexcept { return total_tensor_bytes_; }

    const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept { return metadata_; }

    const TensorInfo* find_tensor(const std::string& name) const noexcept {
        auto it = tensor_index_.find(name);
        return (it != tensor_index_.end()) ? &tensors_[it->second] : nullptr;
    }

    bool read_tensor_bytes(
        const std::string& name,
        void* dst,
        size_t cap,
        std::string* err = nullptr
    ) const {
        const TensorInfo* info = find_tensor(name);
        if (!info) {
            if (err) *err = "Tensor not found: " + name;
            return false;
        }
        if (info->byte_size > static_cast<uint64_t>(cap)) {
            if (err) *err = "Destination buffer smaller than tensor byte_size for: " + name;
            return false;
        }
        return read_tensor_slice_info(*info, 0u, info->byte_size, dst, err);
    }

    bool read_tensor_slice(
        const std::string& name,
        uint64_t rel_off,
        uint64_t nbytes,
        void* dst,
        std::string* err = nullptr
    ) const {
        const TensorInfo* info = find_tensor(name);
        if (!info) {
            if (err) *err = "Tensor not found: " + name;
            return false;
        }
        return read_tensor_slice_info(*info, rel_off, nbytes, dst, err);
    }

    bool read_tensor_slice(
        const TensorInfo& info,
        uint64_t rel_off,
        uint64_t nbytes,
        void* dst,
        std::string* err = nullptr
    ) const {
        return read_tensor_slice_info(info, rel_off, nbytes, dst, err);
    }

private:
    bool read_tensor_slice_info(
        const TensorInfo& info,
        uint64_t rel_off,
        uint64_t nbytes,
        void* dst,
        std::string* err
    ) const {
        if (info.shard_idx >= shards_.size()) {
            if (err) *err = "Invalid shard index for tensor: " + info.name;
            return false;
        }
        if (rel_off > info.byte_size || nbytes > info.byte_size - rel_off) {
            if (err) *err = "Tensor slice exceeds tensor bounds for: " + info.name;
            return false;
        }
        if (nbytes == 0u) return true;
        if (!dst) {
            if (err) *err = "Null destination buffer";
            return false;
        }
        if (nbytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            if (err) *err = "Tensor slice exceeds addressable size_t";
            return false;
        }
        if (info.file_offset > std::numeric_limits<uint64_t>::max() - rel_off) {
            if (err) *err = "Tensor file offset overflow for: " + info.name;
            return false;
        }
        const uint64_t abs_off = info.file_offset + rel_off;
        return shards_[info.shard_idx].read_at(abs_off, dst, static_cast<size_t>(nbytes), err);
    }

    static bool parse_shard_header(
        const detail::SafetensorsFile& file,
        uint32_t shard_idx,
        std::vector<TensorInfo>& out_tensors,
        std::unordered_map<std::string, std::string>& out_meta,
        std::string* err
    ) {
        out_tensors.clear();
        out_meta.clear();
        const uint64_t fsz = file.file_size();
        if (fsz < 8u) {
            if (err) *err = "Safetensors file smaller than 8-byte header length: " + file.path();
            return false;
        }
        uint8_t len_bytes[8] = {};
        if (!file.read_at(0u, len_bytes, 8u, err)) return false;
        const uint64_t hdr_len = detail::read_le_u64_bytes(len_bytes);
        if (hdr_len == 0u || hdr_len > kMaxHeaderBytes) {
            if (err) *err = "Safetensors header length out of safe bounds: " + file.path();
            return false;
        }
        if (hdr_len > fsz - 8u) {
            if (err) *err = "Truncated safetensors header: " + file.path();
            return false;
        }
        if (hdr_len > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            if (err) *err = "Safetensors header exceeds addressable size_t: " + file.path();
            return false;
        }
        std::string hdr_json(static_cast<size_t>(hdr_len), '\0');
        if (!file.read_at(8u, hdr_json.data(), static_cast<size_t>(hdr_len), err)) return false;

        const uint64_t data_base = 8u + hdr_len;
        const uint64_t data_span = fsz - data_base;

        detail::JsonParser jp(hdr_json);
        if (!jp.consume('{')) {
            if (err) *err = "Safetensors header is not a JSON object: " + file.path();
            return false;
        }
        std::unordered_map<std::string, bool> seen_names;
        if (!jp.consume('}')) {
            for (;;) {
                std::string key;
                if (!jp.parse_string(key, err) || !jp.consume(':')) {
                    if (err && err->empty()) *err = "Malformed key in safetensors header: " + file.path();
                    return false;
                }
                if (key == "__metadata__") {
                    if (!jp.consume('{')) {
                        if (err) *err = "__metadata__ must be a JSON object: " + file.path();
                        return false;
                    }
                    if (!jp.consume('}')) {
                        for (;;) {
                            std::string mk, mv;
                            if (!jp.parse_string(mk, err) || !jp.consume(':') ||
                                !jp.parse_scalar_as_string(mv, err)) {
                                if (err && err->empty()) *err = "Malformed __metadata__ entry: " + file.path();
                                return false;
                            }
                            out_meta[std::move(mk)] = std::move(mv);
                            if (jp.consume(',')) continue;
                            if (jp.consume('}')) break;
                            if (err) *err = "Expected ',' or '}' in __metadata__: " + file.path();
                            return false;
                        }
                    }
                } else {
                    if (!seen_names.emplace(key, true).second) {
                        if (err) *err = "Duplicate tensor '" + key + "' in safetensors shard: " + file.path();
                        return false;
                    }
                    TensorInfo ti;
                    ti.name = std::move(key);
                    ti.shard_idx = shard_idx;
                    if (!parse_tensor_entry(jp, data_base, data_span, ti, err)) {
                        return false;
                    }
                    out_tensors.push_back(std::move(ti));
                }
                if (jp.consume(',')) continue;
                if (jp.consume('}')) break;
                if (err) *err = "Expected ',' or '}' in safetensors header: " + file.path();
                return false;
            }
        }
        jp.skip_ws();
        if (!jp.at_end()) {
            if (err) *err = "Trailing bytes after safetensors JSON header: " + file.path();
            return false;
        }

        // Verify non-empty tensor spans do not overlap inside the shard.
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(out_tensors.size());
        for (const auto& t : out_tensors) {
            if (t.byte_size > 0u) {
                spans.emplace_back(t.data_offset_begin, t.data_offset_end);
            }
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1u; i < spans.size(); ++i) {
            if (spans[i].first < spans[i - 1u].second) {
                if (err) *err = "Overlapping tensor data offsets in safetensors shard: " + file.path();
                return false;
            }
        }
        return true;
    }

    static bool parse_tensor_entry(
        detail::JsonParser& jp,
        uint64_t data_base,
        uint64_t data_span,
        TensorInfo& ti,
        std::string* err
    ) {
        if (!jp.consume('{')) {
            if (err) *err = "Tensor descriptor must be a JSON object for: " + ti.name;
            return false;
        }
        bool has_dtype = false;
        bool has_shape = false;
        bool has_offsets = false;
        if (!jp.consume('}')) {
            for (;;) {
                std::string field;
                if (!jp.parse_string(field, err) || !jp.consume(':')) {
                    if (err && err->empty()) *err = "Malformed field in tensor descriptor: " + ti.name;
                    return false;
                }
                if (field == "dtype") {
                    if (has_dtype) {
                        if (err) *err = "Duplicate dtype field for: " + ti.name;
                        return false;
                    }
                    std::string dt_str;
                    if (!jp.parse_string(dt_str, err) || !parse_dtype(dt_str, ti.dtype)) {
                        if (err) *err = "Unsupported or invalid dtype for: " + ti.name;
                        return false;
                    }
                    has_dtype = true;
                } else if (field == "shape") {
                    if (has_shape) {
                        if (err) *err = "Duplicate shape field for: " + ti.name;
                        return false;
                    }
                    if (!jp.consume('[')) {
                        if (err) *err = "Expected '[' for shape in: " + ti.name;
                        return false;
                    }
                    ti.shape.clear();
                    if (!jp.consume(']')) {
                        for (;;) {
                            if (ti.shape.size() >= kMaxDims) {
                                if (err) *err = "Tensor rank exceeds maximum supported dims for: " + ti.name;
                                return false;
                            }
                            uint64_t dim = 0u;
                            if (!jp.parse_u64(dim, err)) return false;
                            ti.shape.push_back(dim);
                            if (jp.consume(',')) continue;
                            if (jp.consume(']')) break;
                            if (err) *err = "Expected ',' or ']' in shape for: " + ti.name;
                            return false;
                        }
                    }
                    has_shape = true;
                } else if (field == "data_offsets") {
                    if (has_offsets) {
                        if (err) *err = "Duplicate data_offsets field for: " + ti.name;
                        return false;
                    }
                    if (!jp.consume('[')) {
                        if (err) *err = "Expected '[' for data_offsets in: " + ti.name;
                        return false;
                    }
                    uint64_t off0 = 0u, off1 = 0u;
                    if (!jp.parse_u64(off0, err) || !jp.consume(',') ||
                        !jp.parse_u64(off1, err) || !jp.consume(']')) {
                        if (err && err->empty()) *err = "data_offsets must be [begin, end] for: " + ti.name;
                        return false;
                    }
                    ti.data_offset_begin = off0;
                    ti.data_offset_end = off1;
                    has_offsets = true;
                } else {
                    if (!jp.skip_value(1u, err)) return false;
                }
                if (jp.consume(',')) continue;
                if (jp.consume('}')) break;
                if (err) *err = "Expected ',' or '}' in tensor descriptor for: " + ti.name;
                return false;
            }
        }
        if (!has_dtype || !has_shape || !has_offsets) {
            if (err) *err = "Missing required field(s) (dtype/shape/data_offsets) for: " + ti.name;
            return false;
        }
        if (ti.data_offset_begin > ti.data_offset_end) {
            if (err) *err = "Reversed data_offsets for: " + ti.name;
            return false;
        }
        if (ti.data_offset_end > data_span) {
            if (err) *err = "Tensor data_offsets exceed shard size for: " + ti.name;
            return false;
        }
        if (data_base > std::numeric_limits<uint64_t>::max() - ti.data_offset_begin) {
            if (err) *err = "Tensor file offset overflow for: " + ti.name;
            return false;
        }

        uint64_t elems = 1u;
        for (uint64_t d : ti.shape) {
            if (d > 0u && elems > std::numeric_limits<uint64_t>::max() / d) {
                if (err) *err = "Tensor element count overflow for: " + ti.name;
                return false;
            }
            elems *= d;
        }
        const uint64_t elem_bytes = dtype_byte_size(ti.dtype);
        if (elem_bytes == 0u || elems > std::numeric_limits<uint64_t>::max() / elem_bytes) {
            if (err) *err = "Tensor byte size overflow for: " + ti.name;
            return false;
        }
        const uint64_t expected_bytes = elems * elem_bytes;
        const uint64_t span_bytes = ti.data_offset_end - ti.data_offset_begin;
        if (span_bytes != expected_bytes) {
            if (err) *err = "Tensor data_offsets byte length mismatches shape*dtype for: " + ti.name;
            return false;
        }

        ti.n_elements = elems;
        ti.byte_size = span_bytes;
        ti.file_offset = data_base + ti.data_offset_begin;
        return true;
    }

    bool add_tensor_record(TensorInfo&& ti, std::string* err) {
        if (ti.byte_size > std::numeric_limits<uint64_t>::max() - total_tensor_bytes_) {
            if (err) *err = "Total checkpoint tensor bytes overflow";
            return false;
        }
        const size_t idx = tensors_.size();
        auto ins = tensor_index_.emplace(ti.name, idx);
        if (!ins.second) {
            if (err) *err = "Duplicate tensor name across shards: " + ti.name;
            return false;
        }
        total_tensor_bytes_ += ti.byte_size;
        tensors_.push_back(std::move(ti));
        return true;
    }

    bool open_single_file(const std::string& path_utf8, std::string* err) {
        detail::SafetensorsFile f;
        if (!f.open(path_utf8, err)) return false;

        std::vector<TensorInfo> shard_tensors;
        std::unordered_map<std::string, std::string> shard_meta;
        if (!parse_shard_header(f, 0u, shard_tensors, shard_meta, err)) return false;

        shards_.push_back(std::move(f));
        shard_paths_.push_back(path_utf8);
        metadata_ = std::move(shard_meta);
        tensors_.reserve(shard_tensors.size());
        tensor_index_.reserve(shard_tensors.size());
        for (auto& ti : shard_tensors) {
            if (!add_tensor_record(std::move(ti), err)) return false;
        }
        return true;
    }

    bool open_index_json(const std::string& index_path, std::string* err) {
        detail::SafetensorsFile idx_file;
        if (!idx_file.open(index_path, err)) return false;
        const uint64_t fsz = idx_file.file_size();
        if (fsz == 0u || fsz > kMaxHeaderBytes) {
            if (err) *err = "Safetensors index JSON size out of safe bounds: " + index_path;
            return false;
        }
        if (fsz > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            if (err) *err = "Safetensors index JSON exceeds addressable size_t: " + index_path;
            return false;
        }
        std::string json(static_cast<size_t>(fsz), '\0');
        if (!idx_file.read_at(0u, json.data(), static_cast<size_t>(fsz), err)) return false;
        idx_file.close();

        detail::JsonParser jp(json);
        if (!jp.consume('{')) {
            if (err) *err = "Safetensors index file is not a JSON object: " + index_path;
            return false;
        }
        std::unordered_map<std::string, std::string> weight_map;
        std::unordered_map<std::string, std::string> idx_meta;
        bool has_weight_map = false;
        if (!jp.consume('}')) {
            for (;;) {
                std::string key;
                if (!jp.parse_string(key, err) || !jp.consume(':')) {
                    if (err && err->empty()) *err = "Malformed key in safetensors index: " + index_path;
                    return false;
                }
                if (key == "weight_map") {
                    if (has_weight_map) {
                        if (err) *err = "Duplicate weight_map in safetensors index: " + index_path;
                        return false;
                    }
                    if (!jp.consume('{')) {
                        if (err) *err = "weight_map must be a JSON object: " + index_path;
                        return false;
                    }
                    if (!jp.consume('}')) {
                        for (;;) {
                            std::string tname, sname;
                            if (!jp.parse_string(tname, err) || !jp.consume(':') ||
                                !jp.parse_string(sname, err)) {
                                if (err && err->empty()) *err = "Malformed weight_map entry: " + index_path;
                                return false;
                            }
                            if (!detail::is_safe_relative_shard(sname)) {
                                if (err) *err = "Unsafe shard filename in weight_map: " + sname;
                                return false;
                            }
                            if (!weight_map.emplace(std::move(tname), std::move(sname)).second) {
                                if (err) *err = "Duplicate tensor entry in weight_map: " + index_path;
                                return false;
                            }
                            if (jp.consume(',')) continue;
                            if (jp.consume('}')) break;
                            if (err) *err = "Expected ',' or '}' in weight_map: " + index_path;
                            return false;
                        }
                    }
                    has_weight_map = true;
                } else if (key == "metadata") {
                    if (!jp.consume('{')) {
                        if (err) *err = "metadata must be a JSON object: " + index_path;
                        return false;
                    }
                    if (!jp.consume('}')) {
                        for (;;) {
                            std::string mk, mv;
                            if (!jp.parse_string(mk, err) || !jp.consume(':') ||
                                !jp.parse_scalar_as_string(mv, err)) {
                                if (err && err->empty()) *err = "Malformed metadata entry in index: " + index_path;
                                return false;
                            }
                            idx_meta[std::move(mk)] = std::move(mv);
                            if (jp.consume(',')) continue;
                            if (jp.consume('}')) break;
                            if (err) *err = "Expected ',' or '}' in index metadata: " + index_path;
                            return false;
                        }
                    }
                } else {
                    if (!jp.skip_value(1u, err)) return false;
                }
                if (jp.consume(',')) continue;
                if (jp.consume('}')) break;
                if (err) *err = "Expected ',' or '}' in safetensors index: " + index_path;
                return false;
            }
        }
        jp.skip_ws();
        if (!jp.at_end()) {
            if (err) *err = "Trailing bytes after safetensors index JSON: " + index_path;
            return false;
        }
        if (!has_weight_map || weight_map.empty()) {
            if (err) *err = "Safetensors index missing or empty weight_map: " + index_path;
            return false;
        }

        // Collect unique relative shard names in deterministic sorted order.
        std::vector<std::string> unique_rel;
        unique_rel.reserve(16u);
        for (const auto& kv : weight_map) {
            unique_rel.push_back(kv.second);
        }
        std::sort(unique_rel.begin(), unique_rel.end());
        unique_rel.erase(std::unique(unique_rel.begin(), unique_rel.end()), unique_rel.end());

        std::unordered_map<std::string, uint32_t> rel_to_shard;
        rel_to_shard.reserve(unique_rel.size());
        if (unique_rel.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
            if (err) *err = "Shard count exceeds uint32_t limit";
            return false;
        }

        const std::string base_dir = detail::parent_directory(index_path);
        shards_.reserve(unique_rel.size());
        shard_paths_.reserve(unique_rel.size());
        metadata_ = std::move(idx_meta);
        tensors_.reserve(weight_map.size());
        tensor_index_.reserve(weight_map.size());

        std::unordered_map<std::string, uint32_t> seen_tensor_shard;
        seen_tensor_shard.reserve(weight_map.size());

        for (size_t i = 0u; i < unique_rel.size(); ++i) {
            const uint32_t si = static_cast<uint32_t>(i);
            const std::string full_path = detail::join_path(base_dir, unique_rel[i]);
            detail::SafetensorsFile f;
            if (!f.open(full_path, err)) return false;

            std::vector<TensorInfo> shard_tensors;
            std::unordered_map<std::string, std::string> shard_meta;
            if (!parse_shard_header(f, si, shard_tensors, shard_meta, err)) return false;

            for (auto& mkv : shard_meta) {
                metadata_.emplace(std::move(mkv.first), std::move(mkv.second));
            }
            rel_to_shard.emplace(unique_rel[i], si);
            shards_.push_back(std::move(f));
            shard_paths_.push_back(full_path);

            for (auto& ti : shard_tensors) {
                const auto wm_it = weight_map.find(ti.name);
                if (wm_it != weight_map.end() && wm_it->second != unique_rel[i]) {
                    if (err) *err = "Tensor '" + ti.name + "' found in unexpected shard: " + full_path;
                    return false;
                }
                seen_tensor_shard.emplace(ti.name, si);
                if (!add_tensor_record(std::move(ti), err)) return false;
            }
        }

        // Confirm every tensor declared in weight_map was actually present in its shard.
        for (const auto& kv : weight_map) {
            const auto st_it = seen_tensor_shard.find(kv.first);
            const auto rs_it = rel_to_shard.find(kv.second);
            if (st_it == seen_tensor_shard.end() || rs_it == rel_to_shard.end() ||
                st_it->second != rs_it->second) {
                if (err) {
                    *err = "Tensor '" + kv.first + "' listed in weight_map missing from shard '" +
                           kv.second + "'";
                }
                return false;
            }
        }
        return true;
    }

    std::vector<detail::SafetensorsFile> shards_;
    std::vector<std::string> shard_paths_;
    std::vector<TensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
    std::unordered_map<std::string, std::string> metadata_;
    uint64_t total_tensor_bytes_ = 0u;
};

struct HfConfigJson {
    uint32_t num_hidden_layers = 0u;
    uint32_t hidden_size = 0u;
    uint32_t intermediate_size = 0u;
    uint32_t num_attention_heads = 0u;
    uint32_t num_key_value_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t vocab_size = 0u;
    uint32_t max_position_embeddings = 0u;
    uint32_t sliding_window = 0u;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
    bool tie_word_embeddings = false;
    bool has_tie_word_embeddings = false;
    int32_t bos_token_id = -1;
    int32_t eos_token_id = -1;
    std::string hidden_act = "silu";
    std::vector<int32_t> eos_token_ids;
};

inline bool parse_hf_config_json(const std::string& path_utf8, HfConfigJson& out) {
    out = HfConfigJson{};
    if (path_utf8.empty()) return false;

    detail::SafetensorsFile file;
    if (!file.open(path_utf8, nullptr)) return false;
    const uint64_t fsz = file.file_size();
    constexpr uint64_t kMaxConfigBytes = 64u << 20; // 64 MiB
    if (fsz == 0u || fsz > kMaxConfigBytes) return false;
    if (fsz > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;

    std::string buf(static_cast<size_t>(fsz), '\0');
    if (!file.read_at(0u, buf.data(), static_cast<size_t>(fsz), nullptr)) return false;
    file.close();

    std::string_view src(buf);
    if (src.size() >= 3u &&
        static_cast<uint8_t>(src[0]) == 0xEFu &&
        static_cast<uint8_t>(src[1]) == 0xBBu &&
        static_cast<uint8_t>(src[2]) == 0xBFu) {
        src.remove_prefix(3u);
    }

    detail::JsonParser jp(src);
    if (!jp.consume('{')) return false;
    if (jp.consume('}')) {
        jp.skip_ws();
        return jp.at_end();
    }

    auto parse_opt_u32 = [&](uint32_t& dst) -> bool {
        if (jp.consume_null()) return true;
        uint64_t v = 0u;
        if (!jp.parse_u64(v, nullptr)) return false;
        if (v > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) return false;
        dst = static_cast<uint32_t>(v);
        return true;
    };

    auto parse_opt_i32 = [&](int32_t& dst) -> bool {
        if (jp.consume_null()) return true;
        int64_t v = 0;
        if (!jp.parse_i64(v, nullptr)) return false;
        if (v < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
            v > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
        }
        dst = static_cast<int32_t>(v);
        return true;
    };

    auto parse_opt_f32 = [&](float& dst) -> bool {
        if (jp.consume_null()) return true;
        double v = 0.0;
        if (!jp.parse_f64(v, nullptr)) return false;
        const float fv = static_cast<float>(v);
        if (!std::isfinite(fv)) return false;
        dst = fv;
        return true;
    };

    bool has_hidden_act = false;
    std::string key;
    for (;;) {
        if (!jp.parse_string(key, nullptr) || !jp.consume(':')) return false;

        if (key == "num_hidden_layers") {
            if (!parse_opt_u32(out.num_hidden_layers)) return false;
        } else if (key == "hidden_size") {
            if (!parse_opt_u32(out.hidden_size)) return false;
        } else if (key == "intermediate_size") {
            if (!parse_opt_u32(out.intermediate_size)) return false;
        } else if (key == "num_attention_heads") {
            if (!parse_opt_u32(out.num_attention_heads)) return false;
        } else if (key == "num_key_value_heads") {
            if (!parse_opt_u32(out.num_key_value_heads)) return false;
        } else if (key == "head_dim") {
            if (!parse_opt_u32(out.head_dim)) return false;
        } else if (key == "vocab_size") {
            if (!parse_opt_u32(out.vocab_size)) return false;
        } else if (key == "max_position_embeddings") {
            if (!parse_opt_u32(out.max_position_embeddings)) return false;
        } else if (key == "sliding_window") {
            if (!parse_opt_u32(out.sliding_window)) return false;
        } else if (key == "rms_norm_eps") {
            if (!parse_opt_f32(out.rms_norm_eps)) return false;
        } else if (key == "rope_theta") {
            if (!parse_opt_f32(out.rope_theta)) return false;
        } else if (key == "tie_word_embeddings") {
            if (!jp.consume_null()) {
                bool b = false;
                if (!jp.parse_bool(b, nullptr)) return false;
                out.tie_word_embeddings = b;
                out.has_tie_word_embeddings = true;
            }
        } else if (key == "bos_token_id") {
            if (!parse_opt_i32(out.bos_token_id)) return false;
        } else if (key == "eos_token_id") {
            out.eos_token_ids.clear();
            out.eos_token_id = -1;
            const char nc = jp.peek();
            if (nc == '[') {
                jp.consume('[');
                if (!jp.consume(']')) {
                    for (;;) {
                        if (!jp.consume_null()) {
                            int64_t ev = -1;
                            if (!jp.parse_i64(ev, nullptr)) return false;
                            if (ev >= 0 && ev <= static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                                const int32_t eid = static_cast<int32_t>(ev);
                                out.eos_token_ids.push_back(eid);
                                if (out.eos_token_id < 0) out.eos_token_id = eid;
                            }
                        }
                        if (jp.consume(',')) continue;
                        if (jp.consume(']')) break;
                        return false;
                    }
                }
            } else if (!jp.consume_null()) {
                int32_t eid = -1;
                if (!parse_opt_i32(eid)) return false;
                out.eos_token_id = eid;
                if (eid >= 0) out.eos_token_ids.push_back(eid);
            }
        } else if (key == "hidden_act") {
            if (!jp.consume_null()) {
                std::string act;
                if (!jp.parse_string(act, nullptr)) return false;
                if (!act.empty()) {
                    out.hidden_act = std::move(act);
                    has_hidden_act = true;
                }
            }
        } else if (key == "hidden_activation") {
            if (!jp.consume_null()) {
                std::string act;
                if (!jp.parse_string(act, nullptr)) return false;
                if (!has_hidden_act && !act.empty()) {
                    out.hidden_act = std::move(act);
                }
            }
        } else {
            if (!jp.skip_value(1u, nullptr)) return false;
        }

        if (jp.consume(',')) continue;
        if (jp.consume('}')) break;
        return false;
    }

    jp.skip_ws();
    return jp.at_end();
}

} // namespace nexus::safetensors
