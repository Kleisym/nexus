#include "cloud/nexus_sock_util.hpp"
#include "cloud/nexus_shm_sync.hpp"
#include "cloud/nexus_worker_server.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "kernels/nexus_bf16_x12_moe_sm89.hpp"
#include "klt3/crc32_sha256.hpp"
#include "klt3/nexus_bf16_x12.hpp"

namespace nexus::cloud {

namespace {

using SteadyClock = std::chrono::steady_clock;

inline uint32_t ws_alloc_shm_session_id(Nxc2ShmRingControl* ring) noexcept {
    for (;;) {
        const uint32_t sid = ring->next_session_id.fetch_add(1u, std::memory_order_relaxed);
        if (sid != 0u) return sid;
    }
}

inline uint32_t ws_shm_payload_offset(uint32_t slot_idx, bool is_large, bool signed_hdr) noexcept {
    const uint32_t base = is_large
        ? kNxc2ShmRingLargeOffset
        : (slot_idx * kNxc2ShmRingSmallSliceBytes);
    // Shift signed frames by +31B so body (after 1B scheme + 32B tag = 33B) lands at 64B alignment.
    return base + (signed_hdr ? 31u : 0u);
}

// Optional Nxc2WorkerConfig field adapters (compile cleanly with or without extended header fields)
template <typename C>
bool cfg_require_auth(const C& c) noexcept {
    if constexpr (requires { c.require_auth; }) {
        return static_cast<bool>(c.require_auth);
    } else {
        const char* env = std::getenv("NEXUS_REQUIRE_AUTH");
        return env != nullptr && env[0] == '1';
    }
}

template <typename C>
std::string cfg_cluster_secret(const C& c) {
    if constexpr (requires { c.cluster_secret; }) {
        if (!c.cluster_secret.empty()) return c.cluster_secret;
    }
    const char* env = std::getenv("NEXUS_CLUSTER_SECRET");
    return (env != nullptr) ? std::string(env) : std::string{};
}

template <typename C>
std::string cfg_node_id(const C& c) {
    if constexpr (requires { c.node_id; }) {
        if (!c.node_id.empty()) return c.node_id;
    }
    const char* env = std::getenv("NEXUS_NODE_ID");
    return (env != nullptr && env[0] != '\0') ? std::string(env) : std::string("cpp-worker");
}

template <typename C>
uint32_t cfg_rpc_timeout_ms(const C& c) noexcept {
    if constexpr (requires { c.rpc_timeout_ms; }) {
        return (c.rpc_timeout_ms > 0u) ? c.rpc_timeout_ms : 5000u;
    } else {
        return 5000u;
    }
}

inline float bf16_u16_to_f32_scalar(uint16_t u) noexcept {
    const uint32_t bits = static_cast<uint32_t>(u) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
}

inline uint64_t fnv1a_64(const std::string& s) noexcept {
    uint64_t h = 0xCBF29CE484222325ull;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 0x100000001B3ull;
    }
    return h;
}

inline double unix_now_s() noexcept {
    return std::chrono::duration<double>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

// ============================================================================
// Clean-room Crypto Helpers (reusing klt3::Sha256 & klt3::crc32_compute)
// ============================================================================

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) noexcept {
    klt3::Sha256 h;
    if (data && len > 0u) h.update(data, len);
    return h.finalize();
}

std::array<uint8_t, 32> hmac_sha256_2(const uint8_t* key, size_t key_len,
                                      const void* part1, size_t len1,
                                      const void* part2, size_t len2) noexcept {
    uint8_t kblock[64]{};
    if (key_len > 64u) {
        const auto hk = sha256_bytes(key, key_len);
        std::memcpy(kblock, hk.data(), 32u);
    } else if (key && key_len > 0u) {
        std::memcpy(kblock, key, key_len);
    }
    uint8_t ipad[64];
    uint8_t opad[64];
    for (size_t i = 0; i < 64u; ++i) {
        ipad[i] = static_cast<uint8_t>(kblock[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(kblock[i] ^ 0x5Cu);
    }
    klt3::Sha256 inner;
    inner.update(ipad, 64u);
    if (part1 && len1 > 0u) inner.update(part1, len1);
    if (part2 && len2 > 0u) inner.update(part2, len2);
    const auto ih = inner.finalize();

    klt3::Sha256 outer;
    outer.update(opad, 64u);
    outer.update(ih.data(), ih.size());
    return outer.finalize();
}

std::array<uint8_t, 32> hmac_sha256(const uint8_t* key, size_t key_len,
                                    const void* data, size_t len) noexcept {
    return hmac_sha256_2(key, key_len, data, len, nullptr, 0u);
}

std::array<uint8_t, 32> hkdf_sha256_32(const uint8_t* ikm, size_t ikm_len,
                                       const uint8_t* salt, size_t salt_len,
                                       const uint8_t* info, size_t info_len) noexcept {
    const uint8_t zero_salt[32]{};
    const uint8_t* eff_salt = (salt && salt_len > 0u) ? salt : zero_salt;
    const size_t eff_salt_len = (salt && salt_len > 0u) ? salt_len : 32u;
    const auto prk = hmac_sha256(eff_salt, eff_salt_len, ikm, ikm_len);
    const uint8_t one = 1u;
    return hmac_sha256_2(prk.data(), prk.size(), info, info_len, &one, 1u);
}

bool consttime_eq(const uint8_t* a, const uint8_t* b, size_t n) noexcept {
    uint8_t diff = 0u;
    for (size_t i = 0; i < n; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0u;
}

bool hex_to_bytes(const std::string& hex, std::vector<uint8_t>& out) {
    if ((hex.size() & 1u) != 0u) return false;
    out.resize(hex.size() / 2u);
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < out.size(); ++i) {
        const int hi = nib(hex[2u * i]);
        const int lo = nib(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    size_t i = 0;
    while (i + 2u < len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16u) |
                           (static_cast<uint32_t>(data[i + 1u]) << 8u) |
                           static_cast<uint32_t>(data[i + 2u]);
        out.push_back(kTab[(v >> 18u) & 63u]);
        out.push_back(kTab[(v >> 12u) & 63u]);
        out.push_back(kTab[(v >> 6u) & 63u]);
        out.push_back(kTab[v & 63u]);
        i += 3u;
    }
    if (i < len) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16u) |
                           ((i + 1u < len) ? (static_cast<uint32_t>(data[i + 1u]) << 8u) : 0u);
        out.push_back(kTab[(v >> 18u) & 63u]);
        out.push_back(kTab[(v >> 12u) & 63u]);
        out.push_back((i + 1u < len) ? kTab[(v >> 6u) & 63u] : '=');
        out.push_back('=');
    }
    return out;
}

void random_bytes(uint8_t* dst, size_t n) {
    static std::mutex rng_mu;
    static std::atomic<uint64_t> counter{1};
    std::lock_guard<std::mutex> lk(rng_mu);
    std::random_device rd;
    uint64_t mix = static_cast<uint64_t>(SteadyClock::now().time_since_epoch().count()) ^
                   (counter.fetch_add(1u, std::memory_order_relaxed) * 0x9E3779B97F4A7C15ull) ^
                   static_cast<uint64_t>(nexus_get_pid());
    for (size_t i = 0; i < n; ++i) {
        if ((i & 3u) == 0u) {
            mix ^= static_cast<uint64_t>(rd()) + 0x9E3779B97F4A7C15ull + (mix << 6u) + (mix >> 2u);
        }
        dst[i] = static_cast<uint8_t>((mix >> ((i & 3u) * 8u)) & 0xFFu);
    }
}

std::string random_hex(size_t n_bytes) {
    std::vector<uint8_t> buf(n_bytes);
    random_bytes(buf.data(), buf.size());
    return klt3::bytes_to_hex(buf.data(), buf.size());
}

#pragma pack(push, 1)
struct Nxc2AuthAad {
    uint32_t magic;
    uint8_t  op;
    uint64_t req_id;
    uint32_t layer_id;
    uint32_t expert_id;
    uint32_t m_tokens;
    uint32_t hidden_dim;
    uint32_t ffn_dim;
    uint32_t n_routes;
    uint16_t status;
    uint64_t aux_u64;
};
#pragma pack(pop)
static_assert(sizeof(Nxc2AuthAad) == 47u, "Nxc2AuthAad must match Python <IBQIIIIIIHQ (47B)");

Nxc2AuthAad make_auth_aad(const Nxc2Header& h) noexcept {
    Nxc2AuthAad a{};
    a.magic = h.magic;
    a.op = h.op;
    a.req_id = h.req_id;
    a.layer_id = h.layer_id;
    a.expert_id = h.expert_id;
    a.m_tokens = h.m_tokens;
    a.hidden_dim = h.hidden_dim;
    a.ffn_dim = h.ffn_dim;
    a.n_routes = h.n_routes;
    a.status = h.status;
    a.aux_u64 = h.aux_u64;
    return a;
}

// 1024-bit sliding replay window matching Python SeqReplayWindow
class SeqReplayWindow {
public:
    bool check_and_record(uint64_t req_id) noexcept {
        if (req_id == 0u) return false;
        if (max_id_ == 0u) {
            max_id_ = req_id;
            bits_[0] = 1ull;
            return true;
        }
        if (req_id > max_id_) {
            const uint64_t shift = req_id - max_id_;
            if (shift >= 1024u) {
                bits_.fill(0ull);
            } else {
                const size_t wshift = static_cast<size_t>(shift / 64u);
                const unsigned bshift = static_cast<unsigned>(shift % 64u);
                for (int i = 15; i >= 0; --i) {
                    const int src = i - static_cast<int>(wshift);
                    if (src < 0) {
                        bits_[static_cast<size_t>(i)] = 0ull;
                    } else {
                        uint64_t v = bits_[static_cast<size_t>(src)] << bshift;
                        if (bshift > 0u && src > 0) {
                            v |= bits_[static_cast<size_t>(src - 1)] >> (64u - bshift);
                        }
                        bits_[static_cast<size_t>(i)] = v;
                    }
                }
            }
            bits_[0] |= 1ull;
            max_id_ = req_id;
            return true;
        }
        const uint64_t delta = max_id_ - req_id;
        if (delta >= 1024u) return false;
        const size_t wi = static_cast<size_t>(delta / 64u);
        const uint64_t mask = 1ull << static_cast<unsigned>(delta % 64u);
        if ((bits_[wi] & mask) != 0ull) return false;
        bits_[wi] |= mask;
        return true;
    }

    void reset() noexcept {
        max_id_ = 0u;
        bits_.fill(0ull);
    }

private:
    uint64_t max_id_ = 0u;
    std::array<uint64_t, 16> bits_{};
};

// Thread-safe TTL-first fail-closed nonce ReplayGuard
class ReplayGuard {
public:
    explicit ReplayGuard(double window_s = 300.0, size_t max_entries = 65536u)
        : window_s_(window_s), max_entries_(std::max<size_t>(64u, max_entries)) {}

    bool check_and_record(const std::string& nonce, double ts) {
        if (nonce.empty()) return false;
        const double now = unix_now_s();
        if (std::fabs(now - ts) > window_s_) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (seen_.size() >= max_entries_) {
            const double cutoff = now - window_s_;
            for (auto it = seen_.begin(); it != seen_.end();) {
                if (it->second <= cutoff) {
                    it = seen_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        if (seen_.find(nonce) != seen_.end()) return false;
        if (seen_.size() >= max_entries_) return false;
        seen_.emplace(nonce, ts);
        return true;
    }

private:
    double window_s_;
    size_t max_entries_;
    std::mutex mu_;
    std::unordered_map<std::string, double> seen_;
};

const char* op_required_scope(Nxc2Op op) noexcept {
    switch (op) {
        case Nxc2Op::Ping:
        case Nxc2Op::PeerTelemetry:
        case Nxc2Op::ShardStatus:
        case Nxc2Op::StatusBitset:
        case Nxc2Op::NxarGet:
        case Nxc2Op::TensorPull:
        case Nxc2Op::CapRenew:
            return "read";
        case Nxc2Op::TensorPut:
        case Nxc2Op::ExpertPut:
        case Nxc2Op::NxarPut:
            return "write";
        case Nxc2Op::PrefetchHint:
        case Nxc2Op::DenseLinear:
        case Nxc2Op::MoeBatch:
        case Nxc2Op::NexterJob:
        case Nxc2Op::PipelineForward:
            return "compute";
        case Nxc2Op::CrdtGossip:
            return "mesh";
        case Nxc2Op::TierMigrate:
        case Nxc2Op::Shutdown:
            return "admin";
        default:
            return "admin";
    }
}

struct ConnSession {
    bool authenticated = false;
    std::array<uint8_t, 32> session_key{};
    std::string mac_scheme = "hmac_sha256";
    SeqReplayWindow req_replay{};
    std::string peer_node_id;
    bool same_host = false;
    double cap_expires_at = 0.0;
    std::vector<std::string> cap_scopes;

    bool cap_allows(const char* scope) const noexcept {
        if (unix_now_s() > cap_expires_at) return false;
        for (const auto& s : cap_scopes) {
            if (s == "*" || s == scope) return true;
        }
        return false;
    }
};

// ============================================================================
// Minimal Strict JSON Helpers (zero external deps)
// ============================================================================

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2u);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void json_skip_ws(const std::string& s, size_t& i) noexcept {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
}

bool json_parse_string(const std::string& s, size_t& i, std::string& out) {
    json_skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size()) {
        const char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= s.size()) return false;
            const char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4u > s.size()) return false;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        const char hc = s[i++];
                        cp <<= 4u;
                        if (hc >= '0' && hc <= '9') cp |= static_cast<uint32_t>(hc - '0');
                        else if (hc >= 'a' && hc <= 'f') cp |= static_cast<uint32_t>(hc - 'a' + 10);
                        else if (hc >= 'A' && hc <= 'F') cp |= static_cast<uint32_t>(hc - 'A' + 10);
                        else return false;
                    }
                    if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                    else out.push_back('?');
                    break;
                }
                default: return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool json_skip_value(const std::string& s, size_t& i) {
    json_skip_ws(s, i);
    if (i >= s.size()) return false;
    const char c = s[i];
    if (c == '"') {
        std::string tmp;
        return json_parse_string(s, i, tmp);
    }
    if (c == '{' || c == '[') {
        const char close_c = (c == '{') ? '}' : ']';
        ++i;
        int depth = 1;
        bool in_str = false;
        while (i < s.size() && depth > 0) {
            const char ch = s[i++];
            if (in_str) {
                if (ch == '\\') {
                    if (i < s.size()) ++i;
                } else if (ch == '"') {
                    in_str = false;
                }
            } else {
                if (ch == '"') in_str = true;
                else if (ch == c) ++depth;
                else if (ch == close_c) --depth;
            }
        }
        return depth == 0;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') {
        ++i;
    }
    return true;
}

// Parse top-level JSON object into map<key, raw_value_slice>.
bool json_parse_object(const std::string& s, std::unordered_map<std::string, std::string>& out) {
    out.clear();
    size_t i = 0;
    json_skip_ws(s, i);
    if (i >= s.size() || s[i] != '{') return false;
    ++i;
    for (;;) {
        json_skip_ws(s, i);
        if (i >= s.size()) return false;
        if (s[i] == '}') return true;
        std::string k;
        if (!json_parse_string(s, i, k)) return false;
        json_skip_ws(s, i);
        if (i >= s.size() || s[i] != ':') return false;
        ++i;
        json_skip_ws(s, i);
        const size_t val_start = i;
        if (!json_skip_value(s, i)) return false;
        out[k] = s.substr(val_start, i - val_start);
        json_skip_ws(s, i);
        if (i >= s.size()) return false;
        if (s[i] == ',') {
            ++i;
            continue;
        }
        if (s[i] == '}') return true;
        return false;
    }
}

std::string json_raw_to_string(const std::string& raw, const std::string& def = {}) {
    size_t i = 0;
    std::string out;
    if (json_parse_string(raw, i, out)) return out;
    return def;
}

double json_raw_to_double(const std::string& raw, double def = 0.0) noexcept {
    if (raw.empty()) return def;
    char* end = nullptr;
    const double v = std::strtod(raw.c_str(), &end);
    return (end != raw.c_str()) ? v : def;
}

int64_t json_raw_to_i64(const std::string& raw, int64_t def = 0) noexcept {
    if (raw.empty()) return def;
    char* end = nullptr;
    const long long v = std::strtoll(raw.c_str(), &end, 10);
    return (end != raw.c_str()) ? static_cast<int64_t>(v) : def;
}

bool json_parse_string_array(const std::string& raw, std::vector<std::string>& out) {
    out.clear();
    size_t i = 0;
    json_skip_ws(raw, i);
    if (i >= raw.size() || raw[i] != '[') return false;
    ++i;
    for (;;) {
        json_skip_ws(raw, i);
        if (i >= raw.size()) return false;
        if (raw[i] == ']') return true;
        std::string item;
        if (!json_parse_string(raw, i, item)) return false;
        out.push_back(std::move(item));
        json_skip_ws(raw, i);
        if (i < raw.size() && raw[i] == ',') { ++i; continue; }
        if (i < raw.size() && raw[i] == ']') return true;
        return false;
    }
}

bool json_parse_i64_array(const std::string& raw, std::vector<int64_t>& out) {
    out.clear();
    size_t i = 0;
    json_skip_ws(raw, i);
    if (i >= raw.size() || raw[i] != '[') return false;
    ++i;
    for (;;) {
        json_skip_ws(raw, i);
        if (i >= raw.size()) return false;
        if (raw[i] == ']') return true;
        const size_t st = i;
        if (!json_skip_value(raw, i)) return false;
        out.push_back(json_raw_to_i64(raw.substr(st, i - st), 0));
        json_skip_ws(raw, i);
        if (i < raw.size() && raw[i] == ',') { ++i; continue; }
        if (i < raw.size() && raw[i] == ']') return true;
        return false;
    }
}

bool json_parse_u64_array(const std::string& raw, std::vector<uint64_t>& out) {
    out.clear();
    size_t i = 0;
    json_skip_ws(raw, i);
    if (i >= raw.size() || raw[i] != '[') return false;
    ++i;
    for (;;) {
        json_skip_ws(raw, i);
        if (i >= raw.size()) return false;
        if (raw[i] == ']') return true;
        const size_t st = i;
        if (!json_skip_value(raw, i)) return false;
        const std::string tok = raw.substr(st, i - st);
        char* end = nullptr;
        out.push_back(static_cast<uint64_t>(std::strtoull(tok.c_str(), &end, 10)));
        json_skip_ws(raw, i);
        if (i < raw.size() && raw[i] == ',') { ++i; continue; }
        if (i < raw.size() && raw[i] == ']') return true;
        return false;
    }
}

bool json_parse_f64_matrix(const std::string& raw, std::vector<std::vector<double>>& out) {
    out.clear();
    size_t i = 0;
    json_skip_ws(raw, i);
    if (i >= raw.size() || raw[i] != '[') return false;
    ++i;
    for (;;) {
        json_skip_ws(raw, i);
        if (i >= raw.size()) return false;
        if (raw[i] == ']') return true;
        if (raw[i] != '[') return false;
        ++i;
        std::vector<double> row;
        for (;;) {
            json_skip_ws(raw, i);
            if (i >= raw.size()) return false;
            if (raw[i] == ']') { ++i; break; }
            const size_t st = i;
            if (!json_skip_value(raw, i)) return false;
            row.push_back(json_raw_to_double(raw.substr(st, i - st), 0.0));
            json_skip_ws(raw, i);
            if (i < raw.size() && raw[i] == ',') { ++i; continue; }
            if (i < raw.size() && raw[i] == ']') { ++i; break; }
            return false;
        }
        out.push_back(std::move(row));
        json_skip_ws(raw, i);
        if (i < raw.size() && raw[i] == ',') { ++i; continue; }
        if (i < raw.size() && raw[i] == ']') return true;
        return false;
    }
}

// ============================================================================
// Native C++20 Nexter Jobs (0x17): LSD Radix Sort, Freivalds, CRT-NTT Convolve
// ============================================================================

void lsd_radix_sort_i64(std::vector<int64_t>& vals) {
    const size_t n = vals.size();
    if (n <= 1u) return;
    std::vector<uint64_t> a(n), b(n);
    for (size_t i = 0; i < n; ++i) {
        a[i] = static_cast<uint64_t>(vals[i]) ^ (1ull << 63u);
    }
    for (unsigned shift = 0u; shift < 64u; shift += 8u) {
        size_t counts[256]{};
        for (size_t i = 0; i < n; ++i) {
            ++counts[(a[i] >> shift) & 0xFFu];
        }
        bool all_same = false;
        for (size_t k = 0; k < 256u; ++k) {
            if (counts[k] == n) { all_same = true; break; }
        }
        if (all_same) continue;
        size_t pos = 0;
        for (size_t k = 0; k < 256u; ++k) {
            const size_t c = counts[k];
            counts[k] = pos;
            pos += c;
        }
        for (size_t i = 0; i < n; ++i) {
            const uint8_t d = static_cast<uint8_t>((a[i] >> shift) & 0xFFu);
            b[counts[d]++] = a[i];
        }
        a.swap(b);
    }
    for (size_t i = 0; i < n; ++i) {
        vals[i] = static_cast<int64_t>(a[i] ^ (1ull << 63u));
    }
}

bool freivalds_verify_f64(const std::vector<std::vector<double>>& A,
                          const std::vector<std::vector<double>>& B,
                          const std::vector<std::vector<double>>& C,
                          int k_rounds,
                          int& mismatches_out) {
    mismatches_out = 0;
    const size_t m = A.size();
    const size_t k = (m > 0u) ? A[0].size() : 0u;
    const size_t n = (B.size() == k && k > 0u) ? B[0].size() : 0u;
    if (m == 0u || k == 0u || n == 0u || C.size() != m) {
        mismatches_out = 1;
        return false;
    }
    for (const auto& r : A) if (r.size() != k) { mismatches_out = 1; return false; }
    for (const auto& r : B) if (r.size() != n) { mismatches_out = 1; return false; }
    for (const auto& r : C) if (r.size() != n) { mismatches_out = 1; return false; }

    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_bit = [&]() noexcept -> double {
        rng ^= rng << 13u;
        rng ^= rng >> 7u;
        rng ^= rng << 17u;
        return (rng & 1ull) ? 1.0 : 0.0;
    };
    std::vector<double> r(n), br(k);
    const int rounds = std::max(1, k_rounds);
    for (int rd = 0; rd < rounds; ++rd) {
        for (size_t j = 0; j < n; ++j) r[j] = next_bit();
        for (size_t t = 0; t < k; ++t) {
            double s = 0.0;
            for (size_t j = 0; j < n; ++j) s += B[t][j] * r[j];
            br[t] = s;
        }
        for (size_t i = 0; i < m; ++i) {
            double lhs = 0.0;
            for (size_t t = 0; t < k; ++t) lhs += A[i][t] * br[t];
            double rhs = 0.0;
            for (size_t j = 0; j < n; ++j) rhs += C[i][j] * r[j];
            const double diff = std::fabs(lhs - rhs);
            if (!(diff <= 1e-4 + 1e-4 * std::fabs(rhs))) {
                ++mismatches_out;
                return false;
            }
        }
    }
    return true;
}

uint64_t mod_pow_u64(uint64_t base, uint64_t exp, uint64_t mod) noexcept {
    uint64_t res = 1ull;
    base %= mod;
    while (exp > 0ull) {
        if (exp & 1ull) res = (res * base) % mod;
        base = (base * base) % mod;
        exp >>= 1u;
    }
    return res;
}

void ntt_u32(std::vector<uint64_t>& a, bool invert, uint64_t mod, uint64_t prim_root) noexcept {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1u) {
        uint64_t wlen = mod_pow_u64(prim_root, (mod - 1ull) / len, mod);
        if (invert) wlen = mod_pow_u64(wlen, mod - 2ull, mod);
        for (size_t i = 0; i < n; i += len) {
            uint64_t w = 1ull;
            for (size_t j = 0; j < len / 2u; ++j) {
                const uint64_t u = a[i + j];
                const uint64_t v = (a[i + j + len / 2u] * w) % mod;
                a[i + j] = (u + v < mod) ? (u + v) : (u + v - mod);
                a[i + j + len / 2u] = (u >= v) ? (u - v) : (u + mod - v);
                w = (w * wlen) % mod;
            }
        }
    }
    if (invert) {
        const uint64_t inv_n = mod_pow_u64(static_cast<uint64_t>(n), mod - 2ull, mod);
        for (auto& x : a) x = (x * inv_n) % mod;
    }
}

void mul_u64_to_u128(uint64_t a, uint64_t b, uint64_t& hi, uint64_t& lo) noexcept {
    const uint64_t a0 = a & 0xFFFFFFFFull, a1 = a >> 32u;
    const uint64_t b0 = b & 0xFFFFFFFFull, b1 = b >> 32u;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32u) + (p01 & 0xFFFFFFFFull) + (p10 & 0xFFFFFFFFull);
    lo = (p00 & 0xFFFFFFFFull) | (mid << 32u);
    hi = p11 + (p01 >> 32u) + (p10 >> 32u) + (mid >> 32u);
}

void crt_ntt_convolve_u64(const std::vector<uint64_t>& a,
                          const std::vector<uint64_t>& b,
                          std::vector<uint64_t>& hi_out,
                          std::vector<uint64_t>& lo_out) {
    hi_out.clear();
    lo_out.clear();
    if (a.empty() || b.empty()) return;
    const size_t n_out = a.size() + b.size() - 1u;
    hi_out.assign(n_out, 0ull);
    lo_out.assign(n_out, 0ull);

    uint64_t max_a = 0, max_b = 0;
    for (uint64_t v : a) max_a = std::max(max_a, v);
    for (uint64_t v : b) max_b = std::max(max_b, v);
    const bool fits_3prime = (max_a <= (1ull << 26u)) && (max_b <= (1ull << 26u));

    if (!fits_3prime || a.size() * b.size() <= 256u) {
        // Exact portable 128-bit schoolbook fallback for small or full-64-bit inputs.
        for (size_t i = 0; i < a.size(); ++i) {
            for (size_t j = 0; j < b.size(); ++j) {
                uint64_t ph = 0, pl = 0;
                mul_u64_to_u128(a[i], b[j], ph, pl);
                const uint64_t old_lo = lo_out[i + j];
                lo_out[i + j] = old_lo + pl;
                const uint64_t carry = (lo_out[i + j] < old_lo) ? 1ull : 0ull;
                hi_out[i + j] += ph + carry;
            }
        }
        return;
    }

    size_t n_fft = 1u;
    while (n_fft < n_out) n_fft <<= 1u;
    constexpr uint64_t m1 = 998244353ull, m2 = 469762049ull, m3 = 167772161ull, g = 3ull;
    auto conv_mod = [&](uint64_t mod) {
        std::vector<uint64_t> fa(n_fft, 0ull), fb(n_fft, 0ull);
        for (size_t i = 0; i < a.size(); ++i) fa[i] = a[i] % mod;
        for (size_t i = 0; i < b.size(); ++i) fb[i] = b[i] % mod;
        ntt_u32(fa, false, mod, g);
        ntt_u32(fb, false, mod, g);
        for (size_t i = 0; i < n_fft; ++i) fa[i] = (fa[i] * fb[i]) % mod;
        ntt_u32(fa, true, mod, g);
        return fa;
    };
    const auto r1 = conv_mod(m1);
    const auto r2 = conv_mod(m2);
    const auto r3 = conv_mod(m3);
    const uint64_t inv_m1_m2 = mod_pow_u64(m1 % m2, m2 - 2ull, m2);
    const uint64_t inv_m12_m3 = mod_pow_u64(((m1 % m3) * (m2 % m3)) % m3, m3 - 2ull, m3);
    uint64_t m12_hi = 0, m12_lo = 0;
    mul_u64_to_u128(m1, m2, m12_hi, m12_lo);

    for (size_t i = 0; i < n_out; ++i) {
        const uint64_t x1 = r1[i];
        const uint64_t t2 = ((r2[i] + m2 - (x1 % m2)) % m2) * inv_m1_m2 % m2;
        const uint64_t x12_mod_m3 = (x1 % m3 + (t2 % m3) * (m1 % m3)) % m3;
        const uint64_t t3 = ((r3[i] + m3 - x12_mod_m3) % m3) * inv_m12_m3 % m3;

        // value = x1 + t2 * m1 + t3 * (m1 * m2) in exact 128-bit
        uint64_t p1h = 0, p1l = 0;
        mul_u64_to_u128(t2, m1, p1h, p1l);
        uint64_t lo = x1 + p1l;
        uint64_t hi = p1h + (lo < x1 ? 1ull : 0ull);

        uint64_t p2h = 0, p2l = 0;
        mul_u64_to_u128(t3, m12_lo, p2h, p2l);
        const uint64_t p2h_total = p2h + t3 * m12_hi;
        const uint64_t old_lo = lo;
        lo += p2l;
        hi += p2h_total + (lo < old_lo ? 1ull : 0ull);
        hi_out[i] = hi;
        lo_out[i] = lo;
    }
}

// ============================================================================
// Persistent Pooled Downstream Forwarder for OP_PIPELINE_FORWARD (0x18)
// ============================================================================

class PeerForwardPool {
public:
    static constexpr size_t kMaxSocketsPerPeer = 4u;

    void shutdown() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : peers_) {
            if (!kv.second) continue;
            std::lock_guard<std::mutex> blk(kv.second->mu);
            kv.second->stopping = true;
            for (auto& c : kv.second->idle) {
                close_conn(*c);
            }
            kv.second->idle.clear();
            kv.second->total = 0u;
            kv.second->cv.notify_all();
        }
        peers_.clear();
    }

    ~PeerForwardPool() { shutdown(); }

    bool forward_rpc(const std::string& host_port,
                     const std::string& local_node_id,
                     bool require_auth,
                     const std::string& cluster_secret,
                     uint32_t timeout_ms,
                     Nxc2Header req,
                     const uint8_t* payload,
                     size_t payload_len,
                     Nxc2Header& rsp_out,
                     std::vector<uint8_t>& rsp_body_out,
                     std::string& err_out) {
        if (host_port.rfind("shm://", 0) == 0) {
            return forward_shm_rpc(host_port, host_port.substr(6), local_node_id,
                                   require_auth, cluster_secret, timeout_ms,
                                   req, payload, payload_len, rsp_out, rsp_body_out, err_out);
        }
        std::string host;
        uint16_t port = 0;
        if (!nexus_parse_host_port(host_port, host, port)) {
            err_out = "invalid_stage_endpoint:" + host_port;
            return false;
        }
        std::shared_ptr<Bucket> bucket;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto& slot = peers_[host_port];
            if (!slot) slot = std::make_shared<Bucket>();
            bucket = slot;
        }
        std::shared_ptr<Conn> conn = acquire_conn(*bucket);
        if (!conn) {
            err_out = "forward_pool_stopping:" + host_port;
            return false;
        }
        struct ReleaseGuard {
            std::shared_ptr<Bucket> b;
            std::shared_ptr<Conn> c;
            bool healthy = false;
            ~ReleaseGuard() noexcept {
                std::lock_guard<std::mutex> lk(b->mu);
                if (healthy && !b->stopping && c->sock != kInvalidSock) {
                    b->idle.push_back(std::move(c));
                } else {
                    close_conn(*c);
                    if (b->total > 0u) --b->total;
                }
                b->cv.notify_one();
            }
        } guard{bucket, conn, false};

        for (int attempt = 0; attempt < 2; ++attempt) {
            if (conn->sock == kInvalidSock) {
                conn->sock = nexus_tcp_connect_nodelay(host, port, timeout_ms);
                conn->authenticated = false;
                if (conn->sock == kInvalidSock) {
                    err_out = "connect_failed:" + host_port;
                    return false;
                }
            }
            if (require_auth && !conn->authenticated) {
                if (!do_auth_locked(*conn, local_node_id, cluster_secret, err_out)) {
                    close_conn(*conn);
                    return false;
                }
            }
            req.req_id = conn->next_req_id++;
            req.payload_bytes = static_cast<uint32_t>(payload_len);
            std::vector<uint8_t> wire_req;
            const uint8_t* send_ptr = payload;
            size_t send_len = payload_len;
            if (require_auth && conn->authenticated) {
                const auto aad = make_auth_aad(req);
                const auto tag = hmac_sha256_2(conn->session_key.data(), conn->session_key.size(),
                                               &aad, sizeof(aad), payload, payload_len);
                wire_req.resize(1u + kNxc2HmacTagBytes + payload_len);
                wire_req[0] = kNxc2SigSchemeHmacSha256;
                std::memcpy(wire_req.data() + 1u, tag.data(), kNxc2HmacTagBytes);
                if (payload && payload_len > 0u) {
                    std::memcpy(wire_req.data() + 1u + kNxc2HmacTagBytes, payload, payload_len);
                }
                req.reserved |= kNxc2FlagSigned;
                req.payload_bytes = static_cast<uint32_t>(wire_req.size());
                send_ptr = wire_req.data();
                send_len = wire_req.size();
            }

            bool io_ok = send_exact_to(conn->sock, &req, sizeof(req)) &&
                         (send_len == 0u || send_exact_to(conn->sock, send_ptr, send_len)) &&
                         recv_exact_to(conn->sock, &rsp_out, sizeof(rsp_out));
            if (io_ok) {
                if (rsp_out.magic != kNxc2MagicRsp || rsp_out.payload_bytes > kNxc2MaxTcpPayloadBytes) {
                    close_conn(*conn);
                    err_out = "bad_peer_response_header";
                    return false;
                }
                rsp_body_out.resize(rsp_out.payload_bytes);
                if (rsp_out.payload_bytes > 0u &&
                    !recv_exact_to(conn->sock, rsp_body_out.data(), rsp_out.payload_bytes)) {
                    io_ok = false;
                }
            }
            if (!io_ok) {
                close_conn(*conn);
                if (attempt == 0) continue;
                err_out = "peer_io_eof_or_timeout:" + host_port;
                return false;
            }
            if (require_auth && conn->authenticated && (rsp_out.reserved & kNxc2FlagSigned)) {
                if (rsp_body_out.size() < 1u + kNxc2HmacTagBytes ||
                    rsp_body_out[0] != kNxc2SigSchemeHmacSha256) {
                    close_conn(*conn);
                    err_out = "peer_bad_mac_envelope";
                    return false;
                }
                const auto aad = make_auth_aad(rsp_out);
                const uint8_t* raw_p = rsp_body_out.data() + 1u + kNxc2HmacTagBytes;
                const size_t raw_n = rsp_body_out.size() - (1u + kNxc2HmacTagBytes);
                const auto exp_tag = hmac_sha256_2(conn->session_key.data(), conn->session_key.size(),
                                                   &aad, sizeof(aad), raw_p, raw_n);
                if (!consttime_eq(rsp_body_out.data() + 1u, exp_tag.data(), kNxc2HmacTagBytes)) {
                    close_conn(*conn);
                    err_out = "peer_mac_verify_failed";
                    return false;
                }
                rsp_body_out.erase(rsp_body_out.begin(),
                                   rsp_body_out.begin() + static_cast<ptrdiff_t>(1u + kNxc2HmacTagBytes));
            }
            guard.healthy = true;
            return true;
        }
        err_out = "forward_exhausted:" + host_port;
        return false;
    }

private:
    struct Conn {
        NexusSock sock = kInvalidSock;
#ifdef _WIN32
        HANDLE shm_map = nullptr;
        void* shm_view = nullptr;
#else
        int shm_fd = -1;
        void* shm_view = nullptr;
        size_t shm_size = 0;
#endif
        bool is_shm = false;
        uint32_t shm_session_id = 0u;
        ShmClientSync shm_sync;
        bool authenticated = false;
        std::array<uint8_t, 32> session_key{};
        uint64_t next_req_id = 1u;
    };

    bool open_shm_conn(Conn& ent, const std::string& shm_tag) noexcept {
        close_conn(ent);
        ent.is_shm = true;
#ifdef _WIN32
        const std::string map_name = "Local\\NexusCloudShm_" + shm_tag;
        ent.shm_map = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, map_name.c_str());
        if (!ent.shm_map) return false;
        void* hdr_view = MapViewOfFile(ent.shm_map, FILE_MAP_READ, 0, 0, sizeof(Nxc2ShmRingControl));
        if (!hdr_view) {
            close_conn(ent);
            return false;
        }
        const auto* rc = static_cast<const Nxc2ShmRingControl*>(hdr_view);
        const bool ok_hdr = (rc->magic == kNxc2ShmRingMagic &&
                             rc->version == kNxc2ShmRingVersion &&
                             rc->worker_alive.load(std::memory_order_acquire) != 0u &&
                             rc->arena_offset >= sizeof(Nxc2ShmRingControl) &&
                             (rc->arena_offset & (kNxc2ShmRingArenaAlign - 1u)) == 0u &&
                             rc->arena_bytes >= 2u * kNxc2ShmRingSmallSliceBytes);
        const size_t total_shm = static_cast<size_t>(rc->arena_offset) + static_cast<size_t>(rc->arena_bytes);
        UnmapViewOfFile(hdr_view);
        if (!ok_hdr) {
            close_conn(ent);
            return false;
        }
        ent.shm_view = MapViewOfFile(ent.shm_map, FILE_MAP_ALL_ACCESS, 0, 0, total_shm);
        if (!ent.shm_view) {
            close_conn(ent);
            return false;
        }
#else
        const std::string map_name = "/nexus_shm_" + shm_tag;
        ent.shm_fd = ::shm_open(map_name.c_str(), O_RDWR, 0600);
        if (ent.shm_fd < 0) return false;
        struct stat st{};
        if (::fstat(ent.shm_fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Nxc2ShmRingControl))) {
            close_conn(ent);
            return false;
        }
        const size_t total_shm = static_cast<size_t>(st.st_size);
        void* view = ::mmap(nullptr, total_shm, PROT_READ | PROT_WRITE, MAP_SHARED, ent.shm_fd, 0);
        if (view == MAP_FAILED) {
            close_conn(ent);
            return false;
        }
        ent.shm_view = view;
        ent.shm_size = total_shm;
        const auto* rc = static_cast<const Nxc2ShmRingControl*>(ent.shm_view);
        if (rc->magic != kNxc2ShmRingMagic || rc->version != kNxc2ShmRingVersion ||
            rc->worker_alive.load(std::memory_order_acquire) == 0u ||
            rc->arena_offset < sizeof(Nxc2ShmRingControl) ||
            static_cast<size_t>(rc->arena_offset) + static_cast<size_t>(rc->arena_bytes) > total_shm) {
            close_conn(ent);
            return false;
        }
#endif
        auto* ring = static_cast<Nxc2ShmRingControl*>(ent.shm_view);
        ent.shm_session_id = ws_alloc_shm_session_id(ring);
        ent.shm_sync.open(shm_tag, ent.shm_session_id, ring->owner_pid);
        return true;
    }

    static bool shm_rpc_raw(Conn& ent,
                            Nxc2Header req,
                            const uint8_t* payload,
                            size_t payload_len,
                            bool do_sign,
                            uint32_t timeout_ms,
                            Nxc2Header& rsp_out,
                            std::vector<uint8_t>& rsp_body_out,
                            std::string& err_out) noexcept {
        if (!ent.shm_view) {
            err_out = "shm_not_connected";
            return false;
        }
        auto* ring = static_cast<Nxc2ShmRingControl*>(ent.shm_view);
        if (ring->worker_alive.load(std::memory_order_acquire) == 0u) {
            err_out = "shm_worker_dead";
            return false;
        }
        req.req_id = ent.next_req_id++;
        if (do_sign) req.reserved |= kNxc2FlagSigned;
        const size_t wire_len = do_sign ? (1u + kNxc2HmacTagBytes + payload_len) : payload_len;
        const size_t max_small = kNxc2ShmRingSmallSliceBytes - 64u;
        const bool need_large = (wire_len > max_small);
        if (wire_len > kNxc2ShmMaxPayloadBytes + (do_sign ? 33u : 0u)) {
            err_out = "shm_payload_too_large";
            return false;
        }

        const auto dl = SteadyClock::now() + std::chrono::milliseconds(timeout_ms);
        uint32_t req_idx = UINT32_MAX;
        for (;;) {
            if (ring->worker_alive.load(std::memory_order_acquire) == 0u) {
                err_out = "shm_worker_dead";
                return false;
            }
            const uint32_t bell = ring->req_slot_free_bell.load(std::memory_order_acquire);
            const uint32_t start = ring->req_head.fetch_add(1u, std::memory_order_relaxed);
            for (uint32_t k = 0; k < ring->n_slots; ++k) {
                const uint32_t idx = (start + k) & kNxc2ShmRingMask;
                uint32_t exp = kNxc2ShmRingSlotFree;
                if (ring->req_slots[idx].state.compare_exchange_strong(
                        exp, kNxc2ShmRingSlotInFlight, std::memory_order_acq_rel)) {
                    req_idx = idx;
                    break;
                }
            }
            if (req_idx != UINT32_MAX) {
                if (!need_large) break;
                bool got_large = false;
                for (;;) {
                    uint32_t lexp = 0u;
                    if (ring->req_large_busy.compare_exchange_strong(
                            lexp, 1u, std::memory_order_acq_rel)) {
                        got_large = true;
                        break;
                    }
                    const uint32_t rem_ms = shm_remaining_ms(dl);
                    if (ring->worker_alive.load(std::memory_order_acquire) == 0u || rem_ms == 0u) {
                        break;
                    }
                    ent.shm_sync.wait_req_large(ring, 1u, rem_ms);
                }
                if (got_large) break;
                ring->req_slots[req_idx].state.store(kNxc2ShmRingSlotFree, std::memory_order_release);
                ring->req_slot_free_bell.fetch_add(1u, std::memory_order_acq_rel);
                ent.shm_sync.wake_req_free(ring);
                err_out = "shm_large_timeout";
                return false;
            }
            const uint32_t rem_ms = shm_remaining_ms(dl);
            if (rem_ms == 0u) {
                err_out = "shm_req_ring_full";
                return false;
            }
            ent.shm_sync.wait_req_free(ring, bell, rem_ms);
        }

        auto* arena_base = static_cast<uint8_t*>(ent.shm_view) + ring->arena_offset;
        const uint32_t req_off = ws_shm_payload_offset(req_idx, need_large, do_sign);
        uint8_t* dst = arena_base + req_off;
        if (do_sign) {
            const auto aad = make_auth_aad(req);
            const auto tag = hmac_sha256_2(ent.session_key.data(), ent.session_key.size(),
                                           &aad, sizeof(aad), payload, payload_len);
            dst[0] = kNxc2SigSchemeHmacSha256;
            std::memcpy(dst + 1u, tag.data(), kNxc2HmacTagBytes);
            if (payload && payload_len > 0u) {
                std::memcpy(dst + 1u + kNxc2HmacTagBytes, payload, payload_len);
            }
        } else if (payload && payload_len > 0u) {
            std::memcpy(dst, payload, payload_len);
        }
        req.payload_bytes = static_cast<uint32_t>(wire_len);
        req.reserved |= kNxc2FlagShmRef;

        auto& rslot = ring->req_slots[req_idx];
        rslot.arena_offset = req_off;
        rslot.arena_len = static_cast<uint32_t>(wire_len);
        rslot.flags = ent.shm_session_id;
        rslot.hdr = req;
        const uint64_t wait_req_id = req.req_id;
        rslot.state.store(kNxc2ShmRingSlotReady, std::memory_order_release);
        ring->req_bell.fetch_add(1u, std::memory_order_acq_rel);
        ent.shm_sync.wake_req(ring);

        const uint32_t half_arena = ring->arena_bytes / 2u;

        for (;;) {
            const uint32_t bell_snap = ring->rsp_bell.load(std::memory_order_acquire);
            for (uint32_t i = 0; i < ring->n_slots; ++i) {
                auto& s = ring->rsp_slots[i];
                if (s.state.load(std::memory_order_acquire) == kNxc2ShmRingSlotReady &&
                    s.hdr.req_id == wait_req_id &&
                    s.flags == ent.shm_session_id) {
                    rsp_out = s.hdr;
                    const uint32_t roff = s.arena_offset;
                    const uint32_t rlen = s.arena_len;
                    const bool is_rsp_large = (roff >= half_arena + kNxc2ShmRingLargeOffset);
                    bool ok = (rsp_out.magic == kNxc2MagicRsp &&
                               roff >= half_arena &&
                               roff + rlen <= ring->arena_bytes &&
                               rlen == rsp_out.payload_bytes);
                    if (ok && rlen > 0u) {
                        const uint8_t* rp = arena_base + roff;
                        if (do_sign && (rsp_out.reserved & kNxc2FlagSigned)) {
                            if (rlen < 1u + kNxc2HmacTagBytes || rp[0] != kNxc2SigSchemeHmacSha256) {
                                err_out = "shm_peer_bad_mac_env";
                                ok = false;
                            } else {
                                const auto aad = make_auth_aad(rsp_out);
                                const uint8_t* bp = rp + 1u + kNxc2HmacTagBytes;
                                const size_t bl = rlen - (1u + kNxc2HmacTagBytes);
                                const auto exp_tag = hmac_sha256_2(ent.session_key.data(), ent.session_key.size(),
                                                                   &aad, sizeof(aad), bp, bl);
                                if (!consttime_eq(rp + 1u, exp_tag.data(), kNxc2HmacTagBytes)) {
                                    err_out = "shm_peer_mac_mismatch";
                                    ok = false;
                                } else {
                                    rsp_body_out.assign(bp, bp + bl);
                                    rsp_out.payload_bytes = static_cast<uint32_t>(bl);
                                }
                            }
                        } else {
                            rsp_body_out.assign(rp, rp + rlen);
                        }
                    } else if (ok) {
                        rsp_body_out.clear();
                    }
                    s.hdr.req_id = 0u;
                    s.arena_offset = 0u;
                    s.arena_len = 0u;
                    s.flags = 0u;
                    if (is_rsp_large) {
                        ring->rsp_large_busy.store(0u, std::memory_order_release);
                        ent.shm_sync.wake_rsp_large(ring);
                    }
                    s.state.store(kNxc2ShmRingSlotFree, std::memory_order_release);
                    ring->rsp_slot_free_bell.fetch_add(1u, std::memory_order_acq_rel);
                    ent.shm_sync.wake_rsp_free(ring);
                    if (!ok && err_out.empty()) err_out = "shm_bad_rsp_hdr";
                    return ok;
                }
            }
            if (ring->worker_alive.load(std::memory_order_acquire) == 0u) {
                err_out = "shm_worker_stopped";
                return false;
            }
            for (int sp = 0; sp < 2000; ++sp) {
                if (ring->rsp_bell.load(std::memory_order_acquire) != bell_snap) break;
                if (ring->worker_alive.load(std::memory_order_acquire) == 0u) {
                    err_out = "shm_worker_stopped";
                    return false;
                }
                nexus_sock_pause();
            }
            if (ring->rsp_bell.load(std::memory_order_acquire) == bell_snap) {
                const uint32_t rem_ms = shm_remaining_ms(dl);
                if (rem_ms == 0u) {
                    err_out = "shm_rsp_timeout";
                    return false;
                }
                ent.shm_sync.wait_rsp(ring, bell_snap, rem_ms);
            }
        }
    }

    static bool do_auth_shm_locked(Conn& ent,
                                   const std::string& local_node_id,
                                   const std::string& cluster_secret,
                                   uint32_t timeout_ms,
                                   std::string& err_out) {
        if (cluster_secret.empty()) {
            err_out = "forward_auth_missing_cluster_secret";
            return false;
        }
        const auto psk = sha256_bytes(cluster_secret.data(), cluster_secret.size());
        const std::string nonce = random_hex(16u);
        const double ts = unix_now_s();
        char ts_buf[64];
        std::snprintf(ts_buf, sizeof(ts_buf), "%.3f", ts);
        const std::string tx = local_node_id + "|" + nonce + "|" + ts_buf;
        const auto cmac = hmac_sha256(psk.data(), psk.size(), tx.data(), tx.size());
        std::ostringstream js;
        js << "{\"node_id\":\"" << json_escape(local_node_id)
           << "\",\"nonce\":\"" << nonce
           << "\",\"timestamp\":" << ts_buf
           << ",\"scopes\":[\"*\"],\"mac_scheme\":\"hmac_sha256\",\"client_mac\":\""
           << klt3::bytes_to_hex(cmac.data(), cmac.size()) << "\"}";
        const std::string body = js.str();
        Nxc2Header req{};
        req.magic = kNxc2MagicReq;
        req.version = kNxc2Version;
        req.op = static_cast<uint8_t>(Nxc2Op::AuthHandshake);
        Nxc2Header rsp{};
        std::vector<uint8_t> rsp_buf;
        if (!shm_rpc_raw(ent, req, reinterpret_cast<const uint8_t*>(body.data()), body.size(),
                         false, timeout_ms, rsp, rsp_buf, err_out) ||
            rsp.status != static_cast<uint16_t>(Nxc2Status::Ok)) {
            if (err_out.empty()) err_out = "shm_auth_handshake_failed";
            return false;
        }
        std::unordered_map<std::string, std::string> obj;
        if (!json_parse_object(std::string(rsp_buf.begin(), rsp_buf.end()), obj)) {
            err_out = "shm_auth_bad_json";
            return false;
        }
        const std::string srv_node = json_raw_to_string(obj["node_id"]);
        const std::string srv_nonce = json_raw_to_string(obj["server_nonce"]);
        const std::string srv_mac_hex = json_raw_to_string(obj["server_mac"]);
        if (srv_nonce.empty() || srv_mac_hex.empty()) {
            err_out = "shm_auth_incomplete";
            return false;
        }
        const std::string salt = nonce + ":" + srv_nonce;
        const std::string info = "nxc2-session-v1";
        const auto skey = hkdf_sha256_32(psk.data(), psk.size(),
                                         reinterpret_cast<const uint8_t*>(salt.data()), salt.size(),
                                         reinterpret_cast<const uint8_t*>(info.data()), info.size());
        const std::string srv_tx = srv_node + "|" + local_node_id + "|" + nonce + "|" + srv_nonce;
        const auto exp_smac = hmac_sha256(skey.data(), skey.size(), srv_tx.data(), srv_tx.size());
        std::vector<uint8_t> got_smac;
        if (!hex_to_bytes(srv_mac_hex, got_smac) || got_smac.size() != 32u ||
            !consttime_eq(got_smac.data(), exp_smac.data(), 32u)) {
            err_out = "shm_auth_server_mac_mismatch";
            return false;
        }
        ent.session_key = skey;
        ent.authenticated = true;
        ent.next_req_id = 1u;
        return true;
    }

    bool forward_shm_rpc(const std::string& endpoint,
                         const std::string& shm_tag,
                         const std::string& local_node_id,
                         bool require_auth,
                         const std::string& cluster_secret,
                         uint32_t timeout_ms,
                         Nxc2Header req,
                         const uint8_t* payload,
                         size_t payload_len,
                         Nxc2Header& rsp_out,
                         std::vector<uint8_t>& rsp_body_out,
                         std::string& err_out) {
        std::shared_ptr<Bucket> bucket;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto& slot = peers_[endpoint];
            if (!slot) slot = std::make_shared<Bucket>();
            bucket = slot;
        }
        std::shared_ptr<Conn> conn = acquire_conn(*bucket);
        if (!conn) {
            err_out = "forward_pool_stopping:" + endpoint;
            return false;
        }
        struct ReleaseGuard {
            std::shared_ptr<Bucket> b;
            std::shared_ptr<Conn> c;
            bool healthy = false;
            ~ReleaseGuard() noexcept {
                std::lock_guard<std::mutex> lk(b->mu);
                if (healthy && !b->stopping && c->shm_view != nullptr) {
                    b->idle.push_back(std::move(c));
                } else {
                    close_conn(*c);
                    if (b->total > 0u) --b->total;
                }
                b->cv.notify_one();
            }
        } guard{bucket, conn, false};

        for (int attempt = 0; attempt < 2; ++attempt) {
            if (!conn->shm_view) {
                if (!open_shm_conn(*conn, shm_tag)) {
                    err_out = "shm_connect_failed:" + endpoint;
                    return false;
                }
            }
            if (require_auth && !conn->authenticated) {
                if (!do_auth_shm_locked(*conn, local_node_id, cluster_secret, timeout_ms, err_out)) {
                    close_conn(*conn);
                    return false;
                }
            }
            if (shm_rpc_raw(*conn, req, payload, payload_len, require_auth && conn->authenticated,
                            timeout_ms, rsp_out, rsp_body_out, err_out)) {
                guard.healthy = true;
                return true;
            }
            close_conn(*conn);
            if (attempt == 1) return false;
        }
        return false;
    }

    struct Bucket {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<std::shared_ptr<Conn>> idle;
        size_t total = 0u;
        bool stopping = false;
    };

    static std::shared_ptr<Conn> acquire_conn(Bucket& b) {
        std::unique_lock<std::mutex> lk(b.mu);
        for (;;) {
            if (b.stopping) return nullptr;
            if (!b.idle.empty()) {
                auto c = std::move(b.idle.back());
                b.idle.pop_back();
                return c;
            }
            if (b.total < kMaxSocketsPerPeer) {
                ++b.total;
                return std::make_shared<Conn>();
            }
            b.cv.wait(lk);
        }
    }

    static void close_conn(Conn& ent) noexcept {
        if (ent.sock != kInvalidSock) {
            nexus_shutdown_sock(ent.sock);
            nexus_close_sock(ent.sock);
            ent.sock = kInvalidSock;
        }
#ifdef _WIN32
        if (ent.shm_view) {
            UnmapViewOfFile(ent.shm_view);
            ent.shm_view = nullptr;
        }
        if (ent.shm_map) {
            CloseHandle(ent.shm_map);
            ent.shm_map = nullptr;
        }
#else
        if (ent.shm_view) {
            ::munmap(ent.shm_view, ent.shm_size);
            ent.shm_view = nullptr;
            ent.shm_size = 0;
        }
        if (ent.shm_fd >= 0) {
            ::close(ent.shm_fd);
            ent.shm_fd = -1;
        }
#endif
        ent.shm_sync.close();
        ent.is_shm = false;
        ent.shm_session_id = 0u;
        ent.authenticated = false;
        ent.session_key.fill(0u);
    }

    static bool do_auth_locked(Conn& ent,
                               const std::string& local_node_id,
                               const std::string& cluster_secret,
                               std::string& err_out) {
        if (cluster_secret.empty()) {
            err_out = "forward_auth_missing_cluster_secret";
            return false;
        }
        const auto psk = sha256_bytes(cluster_secret.data(), cluster_secret.size());
        const std::string nonce = random_hex(16u);
        const double ts = unix_now_s();
        char ts_buf[64];
        std::snprintf(ts_buf, sizeof(ts_buf), "%.3f", ts);
        const std::string transcript = local_node_id + "|" + nonce + "|" + ts_buf;
        const auto cmac = hmac_sha256(psk.data(), psk.size(), transcript.data(), transcript.size());
        const std::string cmac_hex = klt3::bytes_to_hex(cmac.data(), cmac.size());

        std::ostringstream js;
        js << "{\"node_id\":\"" << json_escape(local_node_id)
           << "\",\"nonce\":\"" << nonce
           << "\",\"timestamp\":" << ts_buf
           << ",\"scopes\":[\"*\"],\"mac_scheme\":\"hmac_sha256\",\"client_mac\":\"" << cmac_hex << "\"}";
        const std::string body = js.str();

        Nxc2Header req{};
        req.magic = kNxc2MagicReq;
        req.version = kNxc2Version;
        req.op = static_cast<uint8_t>(Nxc2Op::AuthHandshake);
        req.req_id = ent.next_req_id++;
        req.payload_bytes = static_cast<uint32_t>(body.size());

        Nxc2Header rsp{};
        std::vector<uint8_t> rsp_buf;
        if (!send_exact_to(ent.sock, &req, sizeof(req)) ||
            !send_exact_to(ent.sock, body.data(), body.size()) ||
            !recv_exact_to(ent.sock, &rsp, sizeof(rsp)) ||
            rsp.magic != kNxc2MagicRsp ||
            rsp.status != static_cast<uint16_t>(Nxc2Status::Ok) ||
            rsp.payload_bytes > 1024u * 1024u) {
            err_out = "forward_auth_handshake_failed";
            return false;
        }
        rsp_buf.resize(rsp.payload_bytes);
        if (rsp.payload_bytes > 0u && !recv_exact_to(ent.sock, rsp_buf.data(), rsp.payload_bytes)) {
            err_out = "forward_auth_body_eof";
            return false;
        }
        std::unordered_map<std::string, std::string> obj;
        if (!json_parse_object(std::string(rsp_buf.begin(), rsp_buf.end()), obj)) {
            err_out = "forward_auth_bad_json";
            return false;
        }
        const std::string srv_node = json_raw_to_string(obj["node_id"]);
        const std::string srv_nonce = json_raw_to_string(obj["server_nonce"]);
        const std::string srv_mac_hex = json_raw_to_string(obj["server_mac"]);
        if (srv_nonce.empty() || srv_mac_hex.empty()) {
            err_out = "forward_auth_incomplete_rsp";
            return false;
        }
        const std::string salt = nonce + ":" + srv_nonce;
        const std::string info = "nxc2-session-v1";
        const auto skey = hkdf_sha256_32(psk.data(), psk.size(),
                                         reinterpret_cast<const uint8_t*>(salt.data()), salt.size(),
                                         reinterpret_cast<const uint8_t*>(info.data()), info.size());
        const std::string srv_tx = srv_node + "|" + local_node_id + "|" + nonce + "|" + srv_nonce;
        const auto exp_smac = hmac_sha256(skey.data(), skey.size(), srv_tx.data(), srv_tx.size());
        std::vector<uint8_t> got_smac;
        if (!hex_to_bytes(srv_mac_hex, got_smac) || got_smac.size() != 32u ||
            !consttime_eq(got_smac.data(), exp_smac.data(), 32u)) {
            err_out = "forward_auth_server_mac_mismatch";
            return false;
        }
        ent.session_key = skey;
        ent.authenticated = true;
        return true;
    }

    std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Bucket>> peers_;
};

// Persistent spin-wake parallel-for worker pool for ultra-low-latency multi-core BF16-X12 SwiGLU.
class ComputePool {
public:
    void start(uint32_t n_threads) {
        stop();
        const uint32_t hw = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        total_threads_ = (n_threads > 0u) ? std::min<uint32_t>(n_threads, 64u) : hw;
        const uint32_t workers = (total_threads_ > 1u) ? (total_threads_ - 1u) : 0u;
        stopping_.store(false, std::memory_order_release);
        epoch_.store(0u, std::memory_order_release);
        threads_.reserve(workers);
        for (uint32_t i = 0; i < workers; ++i) {
            threads_.emplace_back([this, tid = i + 1u]() { worker_loop(tid); });
        }
    }

    void stop() noexcept {
        if (threads_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_.store(true, std::memory_order_release);
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        cv_.notify_all();
        for (auto& t : threads_) {
            if (t.joinable()) t.join();
        }
        threads_.clear();
    }

    ~ComputePool() { stop(); }

    uint32_t num_threads() const noexcept { return total_threads_; }

    template <typename Fn>
    void parallel_for(int count, Fn&& fn) noexcept {
        if (count <= 0) return;
        if (count == 1 || threads_.empty()) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        std::lock_guard<std::mutex> exec_lk(exec_mu_);
        auto wrapper = [&](int idx) { fn(idx); };
        struct CallThunk {
            static void invoke(void* ctx, int idx) noexcept {
                (*static_cast<decltype(wrapper)*>(ctx))(idx);
            }
        };
        cur_fn_ = &CallThunk::invoke;
        cur_ctx_ = &wrapper;
        cur_count_.store(count, std::memory_order_release);
        cur_next_.store(0, std::memory_order_release);
        done_workers_.store(0u, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            epoch_.fetch_add(1u, std::memory_order_acq_rel);
        }
        cv_.notify_all();

        for (;;) {
            const int i = cur_next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            fn(i);
        }

        const uint32_t nw = static_cast<uint32_t>(threads_.size());
        while (done_workers_.load(std::memory_order_acquire) < nw) {
            nexus_sock_pause();
        }
        cur_fn_ = nullptr;
        cur_ctx_ = nullptr;
    }

private:
    void worker_loop(uint32_t /*tid*/) noexcept {
        uint64_t seen = 0;
        for (;;) {
            uint64_t cur = epoch_.load(std::memory_order_acquire);
            if (cur == seen) {
                for (int sp = 0; sp < 4000; ++sp) {
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                    nexus_sock_pause();
                }
            }
            if (cur == seen) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() noexcept {
                    return stopping_.load(std::memory_order_acquire) ||
                           epoch_.load(std::memory_order_acquire) != seen;
                });
                cur = epoch_.load(std::memory_order_acquire);
            }
            if (stopping_.load(std::memory_order_acquire)) return;
            seen = cur;

            const auto fn = cur_fn_;
            void* ctx = cur_ctx_;
            const int cnt = cur_count_.load(std::memory_order_acquire);
            if (fn != nullptr && cnt > 0) {
                for (;;) {
                    const int i = cur_next_.fetch_add(1, std::memory_order_relaxed);
                    if (i >= cnt) break;
                    fn(ctx, i);
                }
            }
            done_workers_.fetch_add(1u, std::memory_order_release);
        }
    }

    uint32_t total_threads_ = 1;
    std::vector<std::thread> threads_;
    std::mutex exec_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<bool> stopping_{false};
    std::atomic<uint64_t> epoch_{0};
    void (*cur_fn_)(void*, int) noexcept = nullptr;
    void* cur_ctx_ = nullptr;
    std::atomic<int> cur_count_{0};
    std::atomic<int> cur_next_{0};
    std::atomic<uint32_t> done_workers_{0};
};

}  // namespace

struct Nxc2WorkerServer::Impl {
    Nxc2WorkerConfig cfg{};
    uint32_t simd_level = 0;
    ComputePool pool;

    // Zero-trust auth / CRDT / NXAR state
    bool require_auth = false;
    std::string node_id = "cpp-worker";
    std::string cluster_secret;
    std::array<uint8_t, 32> cap_signing_key{};
    ReplayGuard replay_guard;

    struct CrdtEntry {
        std::string value_json;
        double ts = 0.0;
        std::string origin;
    };
    mutable std::mutex crdt_mu;
    std::unordered_map<std::string, CrdtEntry> crdt_entries;

    struct NxarBlobEntry {
        std::vector<uint8_t> desc;
        std::vector<uint8_t> blob;
        std::list<std::string>::iterator lru_it;
    };
    std::mutex nxar_mu;
    std::unordered_map<std::string, NxarBlobEntry> nxar_blobs;
    std::list<std::string> nxar_order;
    size_t nxar_bytes_used = 0;
    size_t nxar_max_bytes = 256ull * 1024ull * 1024ull;

    PeerForwardPool forward_pool;

    // Virtual Cloud RAM Expert Pool (Clock-LRU over aligned contiguous backing arena)
    mutable std::shared_mutex cache_mu;
    uint32_t capacity_slots = 0;
    uint32_t occupied_slots = 0;
    uint32_t clock_hand = 0;
    std::vector<uint8_t> arena;
    std::vector<uint32_t> slot_table;
    std::vector<uint32_t> slot_key;
    std::unique_ptr<std::atomic<uint8_t>[]> slot_ref;

    struct UniversalTensorEntry {
        uint32_t rows = 0;
        uint32_t cols = 0;
        std::vector<uint8_t> nx12_blob;
        std::string key_name;
    };
    std::unordered_map<uint64_t, UniversalTensorEntry> universal_tensors;
    std::unordered_map<std::string, uint64_t> tensor_id_by_name;
    size_t universal_bytes_used = 0;

    // Networking & SHM state
    std::atomic<bool> running{false};
    bool wsa_started = false;
    NexusSock listen_sock = kInvalidSock;
    uint16_t bound_port = 0;
    std::thread accept_thread;
    std::mutex client_mu;
    std::vector<NexusSock> client_socks;
    std::vector<std::thread> client_threads;

#ifdef _WIN32
    HANDLE shm_map = nullptr;
    void* shm_view = nullptr;
    HANDLE shm_req_ev = nullptr;
    HANDLE shm_rsp_ev = nullptr;
#else
    int shm_fd = -1;
    std::string shm_posix_name;
    void* shm_view = nullptr;
    size_t shm_size = 0;
#endif
    std::thread shm_thread;
    ShmServerSync shm_sync;
    std::mutex shm_sess_mu;
    std::unordered_map<uint32_t, ConnSession> shm_sessions;
    std::mutex shm_rsp_mu;

    struct ShmPipeJob {
        Nxc2Header req{};
        std::vector<uint8_t> body;
        uint32_t session_id = 0u;
        bool do_sign = false;
        std::array<uint8_t, 32> session_key{};
    };
    std::mutex shm_pipe_mu;
    std::condition_variable shm_pipe_cv;
    std::deque<ShmPipeJob> shm_pipe_q;
    std::vector<std::thread> shm_pipe_threads;

    // Telemetry
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> moe_batches{0};
    std::atomic<uint64_t> experts_computed{0};
    std::atomic<uint64_t> experts_stored{0};
    std::atomic<uint64_t> evictions{0};
    std::atomic<uint64_t> total_compute_us{0};
    std::atomic<uint64_t> inflight_ops{0};
    std::atomic<uint64_t> tier_migrations{0};

    uint32_t total_keys() const noexcept { return cfg.n_layers * cfg.n_experts; }

    std::string crdt_digest_locked() const {
        std::vector<std::string> keys;
        keys.reserve(crdt_entries.size());
        for (const auto& kv : crdt_entries) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i > 0u) oss << ",";
            const auto& e = crdt_entries.at(keys[i]);
            char ts_buf[64];
            std::snprintf(ts_buf, sizeof(ts_buf), "%.6f", e.ts);
            std::string ts_str(ts_buf);
            const auto dot = ts_str.find('.');
            if (dot != std::string::npos) {
                while (ts_str.size() > dot + 2u && ts_str.back() == '0') ts_str.pop_back();
            }
            oss << "[\"" << json_escape(keys[i]) << "\"," << (e.value_json.empty() ? "null" : e.value_json)
                << "," << ts_str << ",\"" << json_escape(e.origin) << "\"]";
        }
        oss << "]";
        const std::string canon = oss.str();
        return klt3::sha256_hex(canon.data(), canon.size());
    }

    std::string crdt_snapshot_json_locked() const {
        std::ostringstream oss;
        oss << "{";
        bool first = true;
        for (const auto& kv : crdt_entries) {
            if (!first) oss << ",";
            first = false;
            char ts_buf[64];
            std::snprintf(ts_buf, sizeof(ts_buf), "%.6f", kv.second.ts);
            oss << "\"" << json_escape(kv.first) << "\":{\"value\":"
                << (kv.second.value_json.empty() ? "null" : kv.second.value_json)
                << ",\"ts\":" << ts_buf << ",\"node_id\":\"" << json_escape(kv.second.origin) << "\"}";
        }
        oss << "}";
        return oss.str();
    }

    size_t crdt_merge_locked(const std::string& entries_json) {
        std::unordered_map<std::string, std::string> raw_map;
        if (!json_parse_object(entries_json, raw_map)) return 0u;
        size_t updated = 0u;
        for (const auto& kv : raw_map) {
            std::unordered_map<std::string, std::string> rec;
            std::string val_json = kv.second;
            double ts = 0.0;
            std::string origin;
            if (json_parse_object(kv.second, rec) && rec.find("ts") != rec.end()) {
                val_json = rec.count("value") ? rec["value"] : "null";
                ts = json_raw_to_double(rec["ts"], 0.0);
                origin = rec.count("node_id") ? json_raw_to_string(rec["node_id"]) : "";
            }
            auto it = crdt_entries.find(kv.first);
            if (it == crdt_entries.end() || ts > it->second.ts ||
                (ts == it->second.ts && origin > it->second.origin)) {
                crdt_entries[kv.first] = CrdtEntry{std::move(val_json), ts, std::move(origin)};
                ++updated;
            }
        }
        return updated;
    }

    std::string issue_cap_token_json(const std::string& subject,
                                     const std::vector<std::string>& scopes,
                                     double ttl_s,
                                     double& expires_out) const {
        const double now = unix_now_s();
        expires_out = now + ttl_s;
        const std::string tok_id = random_hex(12u);
        std::vector<std::string> sorted_scopes = scopes;
        std::ostringstream sc_oss;
        sc_oss << "[";
        for (size_t i = 0; i < sorted_scopes.size(); ++i) {
            if (i > 0u) sc_oss << ",";
            sc_oss << "\"" << json_escape(sorted_scopes[i]) << "\"";
        }
        sc_oss << "]";
        char iat_buf[64], exp_buf[64];
        std::snprintf(iat_buf, sizeof(iat_buf), "%.3f", now);
        std::snprintf(exp_buf, sizeof(exp_buf), "%.3f", expires_out);
        // Canonical sorted keys matching Python _FallbackCapabilityToken.payload_bytes()
        std::ostringstream body_oss;
        body_oss << "{\"expires_at\":" << exp_buf
                 << ",\"issued_at\":" << iat_buf
                 << ",\"issuer\":\"" << json_escape(node_id)
                 << "\",\"scopes\":" << sc_oss.str()
                 << ",\"subject\":\"" << json_escape(subject)
                 << "\",\"token_id\":\"" << tok_id << "\"}";
        const std::string body = body_oss.str();
        const auto sig = hmac_sha256(cap_signing_key.data(), cap_signing_key.size(), body.data(), body.size());
        const std::string sig_b64 = base64_encode(sig.data(), sig.size());
        std::ostringstream full_oss;
        full_oss << "{\"token_id\":\"" << tok_id
                 << "\",\"subject\":\"" << json_escape(subject)
                 << "\",\"issuer\":\"" << json_escape(node_id)
                 << "\",\"scopes\":" << sc_oss.str()
                 << ",\"issued_at\":" << iat_buf
                 << ",\"expires_at\":" << exp_buf
                 << ",\"signature_b64\":\"" << sig_b64 << "\"}";
        return full_oss.str();
    }

    std::string build_telemetry_json(const std::string& crdt_dig) const {
        const uint64_t ops = requests_total.load(std::memory_order_relaxed);
        const uint64_t inf = inflight_ops.load(std::memory_order_relaxed);
        const double ram_budget_mb = static_cast<double>(cfg.ram_budget_bytes) / (1024.0 * 1024.0);
        size_t ram_used_b = 0;
        {
            std::shared_lock<std::shared_mutex> lk(cache_mu);
            ram_used_b = static_cast<size_t>(occupied_slots) * cfg.expert_slot_bytes + universal_bytes_used;
        }
        const double ram_used_mb = static_cast<double>(ram_used_b) / (1024.0 * 1024.0);
        char rb[64], ru[64];
        std::snprintf(rb, sizeof(rb), "%.2f", ram_budget_mb);
        std::snprintf(ru, sizeof(ru), "%.2f", ram_used_mb);
        std::ostringstream oss;
        oss << "{\"node_id\":\"" << json_escape(node_id)
            << "\",\"ops\":" << ops
            << ",\"inflight\":" << inf
            << ",\"threads\":" << pool.num_threads()
            << ",\"ram_used_mb\":" << ru
            << ",\"ram_budget_mb\":" << rb
            << ",\"vram_used_mb\":0.0,\"vram_total_mb\":0.0,\"thermal_c\":45.0"
            << ",\"crdt_digest\":\"" << crdt_dig
            << "\",\"nexter_vector\":{\"node_id\":\"" << json_escape(node_id)
            << "\",\"threads\":" << pool.num_threads()
            << ",\"inflight\":" << inf
            << ",\"ram_hot_bytes\":" << ram_used_b
            << ",\"ram_budget_bytes\":" << cfg.ram_budget_bytes
            << ",\"vault_bytes_saved\":0,\"vault_cold_bpw\":0.0,\"entropy_bypass_count\":0,\"thrash_guard_state\":\"NORMAL\"}"
            << ",\"vault\":{}}";
        return oss.str();
    }

    std::string build_caps_json(const std::string& crdt_dig) const {
        const char* isa = (simd_level >= 2u) ? "avx512" : (simd_level == 1u ? "avx2" : "scalar");
        size_t shards = 0;
        {
            std::shared_lock<std::shared_mutex> lk(cache_mu);
            shards = static_cast<size_t>(occupied_slots) + universal_tensors.size();
        }
        const double ram_budget_mb = static_cast<double>(cfg.ram_budget_bytes) / (1024.0 * 1024.0);
        char rb[64];
        std::snprintf(rb, sizeof(rb), "%.2f", ram_budget_mb);
        std::ostringstream oss;
        oss << "{\"node_id\":\"" << json_escape(node_id)
            << "\",\"protocol\":\"NXC2\",\"ops\":" << requests_total.load(std::memory_order_relaxed)
            << ",\"threads\":" << pool.num_threads()
            << ",\"native_lib\":true,\"isa\":\"" << isa
            << "\",\"ram_budget_mb\":" << rb
            << ",\"shards_count\":" << shards
            << ",\"require_auth\":" << (require_auth ? "true" : "false")
            << ",\"crdt_digest\":\"" << crdt_dig << "\"}";
        return oss.str();
    }

    bool insert_expert_locked(uint16_t layer, uint16_t eid, const uint8_t* raw_nx12, size_t bytes) noexcept {
        if (layer >= cfg.n_layers || eid >= cfg.n_experts || !raw_nx12 || bytes != cfg.expert_slot_bytes ||
            capacity_slots == 0u) {
            return false;
        }
        const uint32_t key = static_cast<uint32_t>(layer) * cfg.n_experts + static_cast<uint32_t>(eid);
        uint32_t slot = slot_table[key];
        if (slot == UINT32_MAX) {
            if (occupied_slots < capacity_slots) {
                slot = occupied_slots++;
            } else {
                while (true) {
                    const uint32_t cand = clock_hand;
                    clock_hand = (clock_hand + 1u) % capacity_slots;
                    const uint8_t cur_ref = slot_ref[cand].load(std::memory_order_relaxed);
                    if (cur_ref == 0u) {
                        slot = cand;
                        const uint32_t old_key = slot_key[slot];
                        if (old_key < slot_table.size()) {
                            slot_table[old_key] = UINT32_MAX;
                        }
                        evictions.fetch_add(1u, std::memory_order_relaxed);
                        break;
                    }
                    slot_ref[cand].store(static_cast<uint8_t>(cur_ref - 1u), std::memory_order_relaxed);
                }
            }
            slot_table[key] = slot;
            slot_key[slot] = key;
        }
        slot_ref[slot].store(2u, std::memory_order_relaxed);
        std::memcpy(arena.data() + static_cast<size_t>(slot) * cfg.expert_slot_bytes, raw_nx12, bytes);
        experts_stored.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    void fill_caps_and_bitset_locked(std::vector<uint8_t>& out_buf) const {
        const size_t n_keys = static_cast<size_t>(total_keys());
        const size_t bitset_bytes = (n_keys + 7u) / 8u;
        out_buf.assign(sizeof(Nxc2WorkerCaps) + bitset_bytes, 0u);
        Nxc2WorkerCaps caps{};
        caps.n_layers = cfg.n_layers;
        caps.n_experts = cfg.n_experts;
        caps.slot_bytes = static_cast<uint32_t>(cfg.expert_slot_bytes);
        caps.capacity_slots = capacity_slots;
        caps.occupied_slots = occupied_slots;
        caps.cpu_threads = pool.num_threads();
        caps.simd_level = simd_level;
        caps.flags = 0u;
        std::memcpy(out_buf.data(), &caps, sizeof(caps));
        uint8_t* bits = out_buf.data() + sizeof(caps);
        for (size_t k = 0; k < n_keys; ++k) {
            if (slot_table[k] != UINT32_MAX) {
                bits[k >> 3u] |= static_cast<uint8_t>(1u << (k & 7u));
            }
        }
    }

    void run_expert_gate_up(const uint8_t* gate_p, const uint8_t* up_p,
                            const float* const* x_ptrs, float* const* inter_ptrs,
                            int n_toks, int H, int ffn_begin, int ffn_end) const noexcept {
#if defined(NEXUS_ENABLE_AVX512_KERNELS)
        if (simd_level >= 2u) {
            kernels::nexus_x12_expert_gate_up_swiglu_batch_avx512(
                gate_p, up_p, x_ptrs, inter_ptrs, n_toks, H, ffn_begin, ffn_end);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVX2_KERNELS) || defined(_WIN32)
        if (simd_level >= 1u) {
            kernels::nexus_x12_expert_gate_up_swiglu_batch_avx2(
                gate_p, up_p, x_ptrs, inter_ptrs, n_toks, H, ffn_begin, ffn_end);
            return;
        }
#endif
        kernels::nexus_x12_expert_gate_up_swiglu_batch_scalar(
            gate_p, up_p, x_ptrs, inter_ptrs, n_toks, H, ffn_begin, ffn_end);
    }

    void run_expert_down(const uint8_t* down_p, const float* const* inter_ptrs,
                         const float* w_ptrs, float* const* y_ptrs,
                         int n_toks, int ffn, int h_begin, int h_end, bool overwrite) const noexcept {
#if defined(NEXUS_ENABLE_AVX512_KERNELS)
        if (simd_level >= 2u) {
            kernels::nexus_x12_expert_down_batch_avx512(
                down_p, inter_ptrs, w_ptrs, y_ptrs, n_toks, ffn, h_begin, h_end, overwrite);
            return;
        }
#endif
#if defined(NEXUS_ENABLE_AVX2_KERNELS) || defined(_WIN32)
        if (simd_level >= 1u) {
            kernels::nexus_x12_expert_down_batch_avx2(
                down_p, inter_ptrs, w_ptrs, y_ptrs, n_toks, ffn, h_begin, h_end, overwrite);
            return;
        }
#endif
        kernels::nexus_x12_expert_down_batch_scalar(
            down_p, inter_ptrs, w_ptrs, y_ptrs, n_toks, ffn, h_begin, h_end, overwrite);
    }

    static void set_json_rsp(std::vector<uint8_t>& out, const std::string& js) {
        out.assign(js.begin(), js.end());
    }

    void handle_auth_handshake(const uint8_t* body, size_t body_len,
                               Nxc2Header& rsp, std::vector<uint8_t>& rsp_payload,
                               ConnSession& sess) {
        std::unordered_map<std::string, std::string> obj;
        if (!body || body_len == 0u || !json_parse_object(std::string(reinterpret_cast<const char*>(body), body_len), obj)) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            set_json_rsp(rsp_payload, "{\"error\":\"invalid_auth_json\"}");
            return;
        }
        const std::string client_id = json_raw_to_string(obj["node_id"]);
        const std::string nonce = json_raw_to_string(obj["nonce"]);
        const double ts = json_raw_to_double(obj["timestamp"], 0.0);
        std::vector<std::string> scopes{"*"};
        if (obj.count("scopes")) {
            std::vector<std::string> parsed_s;
            if (json_parse_string_array(obj["scopes"], parsed_s) && !parsed_s.empty()) {
                scopes = std::move(parsed_s);
            }
        }
        if (client_id.empty() || nonce.empty()) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
            set_json_rsp(rsp_payload, "{\"error\":\"missing_identity_or_nonce\"}");
            return;
        }
        if (!replay_guard.check_and_record(client_id + ":" + nonce, ts)) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::ReplayDetected);
            set_json_rsp(rsp_payload, "{\"error\":\"replay_detected\"}");
            return;
        }
        if (cluster_secret.empty()) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
            set_json_rsp(rsp_payload, "{\"error\":\"missing_cluster_secret\"}");
            return;
        }

        char ts_buf[64];
        std::snprintf(ts_buf, sizeof(ts_buf), "%.3f", ts);
        const std::string transcript = client_id + "|" + nonce + "|" + ts_buf;
        const auto psk = sha256_bytes(cluster_secret.data(), cluster_secret.size());
        const auto exp_cmac = hmac_sha256(psk.data(), psk.size(), transcript.data(), transcript.size());
        std::vector<uint8_t> got_cmac;
        const std::string cmac_hex = json_raw_to_string(obj["client_mac"]);
        if (!hex_to_bytes(cmac_hex, got_cmac) || got_cmac.size() != 32u ||
            !consttime_eq(got_cmac.data(), exp_cmac.data(), 32u)) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
            set_json_rsp(rsp_payload, "{\"error\":\"invalid_credentials\"}");
            return;
        }

        const std::string srv_nonce = random_hex(16u);
        const std::string salt = nonce + ":" + srv_nonce;
        const std::string info = "nxc2-session-v1";
        const auto skey = hkdf_sha256_32(psk.data(), psk.size(),
                                         reinterpret_cast<const uint8_t*>(salt.data()), salt.size(),
                                         reinterpret_cast<const uint8_t*>(info.data()), info.size());
        const std::string srv_tx = node_id + "|" + client_id + "|" + nonce + "|" + srv_nonce;
        const auto srv_mac = hmac_sha256(skey.data(), skey.size(), srv_tx.data(), srv_tx.size());
        const std::string srv_mac_hex = klt3::bytes_to_hex(srv_mac.data(), srv_mac.size());

        double cap_exp = 0.0;
        const std::string cap_json = issue_cap_token_json(client_id, scopes, 3600.0, cap_exp);

        std::string crdt_dig;
        std::string crdt_snap;
        size_t crdt_cnt = 0;
        {
            std::lock_guard<std::mutex> clk(crdt_mu);
            if (obj.count("crdt_entries")) {
                (void)crdt_merge_locked(obj["crdt_entries"]);
            }
            crdt_dig = crdt_digest_locked();
            crdt_cnt = crdt_entries.size();
            if (crdt_cnt <= 16u) crdt_snap = crdt_snapshot_json_locked();
        }

        sess.authenticated = true;
        sess.session_key = skey;
        sess.mac_scheme = "hmac_sha256";
        sess.req_replay.reset();
        sess.peer_node_id = client_id;
        sess.cap_scopes = std::move(scopes);
        sess.cap_expires_at = cap_exp;

        std::ostringstream oss;
        oss << "{\"status\":\"authenticated\",\"resumed\":false"
            << ",\"node_id\":\"" << json_escape(node_id)
            << "\",\"server_nonce\":\"" << srv_nonce
            << "\",\"server_mac\":\"" << srv_mac_hex
            << "\",\"mac_scheme\":\"hmac_sha256\""
            << ",\"same_host\":" << (sess.same_host ? "true" : "false")
            << ",\"capability_token\":" << cap_json
            << ",\"crdt_digest\":\"" << crdt_dig
            << "\",\"capabilities\":" << build_caps_json(crdt_dig)
            << ",\"telemetry\":" << build_telemetry_json(crdt_dig);
        if (!crdt_snap.empty() && crdt_cnt > 0u) {
            oss << ",\"crdt_entries\":" << crdt_snap;
        }
        oss << "}";
        set_json_rsp(rsp_payload, oss.str());
    }

    void handle_dense_linear_core(uint64_t tid, uint32_t M, uint32_t K, uint32_t N,
                                  const uint8_t* x_ptr, size_t x_bytes,
                                  Nxc2Header& rsp, std::vector<uint8_t>& rsp_payload,
                                  uint8_t* out_arena_ptr = nullptr, size_t out_arena_cap = 0u,
                                  size_t* out_written_ptr = nullptr) {
        if (out_written_ptr) *out_written_ptr = 0u;
        const auto t0 = SteadyClock::now();
        const size_t x_bf16_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
        const size_t x_f32_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
        const bool is_f32 = (x_bytes == x_f32_bytes);
        const bool is_bf16 = (x_bytes == x_bf16_bytes);
        if (tid == 0u || M == 0u || K == 0u || (K % 32u) != 0u ||
            (!is_f32 && !is_bf16) || x_ptr == nullptr) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            return;
        }
        std::shared_lock<std::shared_mutex> rlk(cache_mu);
        auto it = universal_tensors.find(tid);
        if (it == universal_tensors.end()) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::MissingShard);
            return;
        }
        if (N == 0u) {
            N = it->second.rows;
        }
        if (N == 0u || it->second.rows != N || it->second.cols != K) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::MissingShard);
            return;
        }
        const uint8_t* blob = it->second.nx12_blob.data();
        std::vector<float> x_tmp;
        const float* x_f32_ptr = nullptr;
        if (is_f32) {
            x_f32_ptr = reinterpret_cast<const float*>(x_ptr);
        } else {
            const auto* x_bf16 = reinterpret_cast<const uint16_t*>(x_ptr);
            x_tmp.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
            for (size_t i = 0; i < x_tmp.size(); ++i) {
                x_tmp[i] = bf16_u16_to_f32_scalar(x_bf16[i]);
            }
            x_f32_ptr = x_tmp.data();
        }
        const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        const bool use_sink = (out_arena_ptr != nullptr && out_arena_cap >= y_bytes &&
                               (reinterpret_cast<uintptr_t>(out_arena_ptr) & (alignof(float) - 1u)) == 0u);
        float* y_f32 = nullptr;
        if (use_sink) {
            y_f32 = reinterpret_cast<float*>(out_arena_ptr);
        } else {
            rsp_payload.assign(y_bytes, 0u);
            y_f32 = reinterpret_cast<float*>(rsp_payload.data());
        }

        std::vector<const float*> x_ptrs(M);
        std::vector<float*> y_ptrs(M);
        std::vector<float> ones(M, 1.0f);
        for (uint32_t t = 0; t < M; ++t) {
            x_ptrs[t] = x_f32_ptr + static_cast<size_t>(t) * K;
            y_ptrs[t] = y_f32 + static_cast<size_t>(t) * N;
        }
        const int n_tiles = std::max<int>(1, static_cast<int>(pool.num_threads()) * 2);
        const int r_step = (static_cast<int>(N) + n_tiles - 1) / n_tiles;
        pool.parallel_for(n_tiles, [&](int ti) {
            const int rb = ti * r_step;
            const int re = std::min<int>(static_cast<int>(N), rb + r_step);
            if (rb < re) {
                run_expert_down(blob, x_ptrs.data(), ones.data(), y_ptrs.data(),
                                static_cast<int>(M), static_cast<int>(K), rb, re, true);
            }
        });
        const double comp_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
        rsp.ffn_dim = N;
        rsp.flags |= kNxc2FlagFp32Y;
        rsp.compute_ms = static_cast<float>(comp_ms);
        rsp.payload_bytes = static_cast<uint32_t>(y_bytes);
        if (use_sink && out_written_ptr) *out_written_ptr = y_bytes;
        moe_batches.fetch_add(1u, std::memory_order_relaxed);
        experts_computed.fetch_add(1u, std::memory_order_relaxed);
        total_compute_us.fetch_add(static_cast<uint64_t>(comp_ms * 1000.0), std::memory_order_relaxed);
    }

    void handle_moe_batch_core(uint32_t layer_id, uint32_t M, uint32_t H, uint32_t F, uint32_t R,
                               const uint8_t* req_payload, size_t req_len,
                               Nxc2Header& rsp, std::vector<uint8_t>& rsp_payload,
                               uint8_t* out_arena_ptr = nullptr, size_t out_arena_cap = 0u,
                               size_t* out_written_ptr = nullptr) {
        if (out_written_ptr) *out_written_ptr = 0u;
        const auto t0 = SteadyClock::now();
        const size_t routes_bytes = static_cast<size_t>(R) * sizeof(Nxc2Route);
        const size_t x_bytes = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(uint16_t);

        const size_t native_sz = routes_bytes + x_bytes;
        const size_t tok_bytes = static_cast<size_t>(M) * sizeof(uint16_t);
        const size_t tok_pad = (8u - (tok_bytes % 8u)) % 8u;
        const size_t py_meta = tok_bytes + tok_pad + routes_bytes;
        const size_t py_align = (64u - (py_meta % 64u)) % 64u;
        const size_t py_sz = py_meta + py_align + x_bytes;

        const bool is_native = (req_len == native_sz);
        const bool is_py = (req_len == py_sz);
        if (M == 0u || H != cfg.hidden_dim || F != cfg.ffn_dim || R == 0u ||
            layer_id >= cfg.n_layers || (!is_native && !is_py) || req_payload == nullptr) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            return;
        }

        const Nxc2Route* routes = is_py
            ? reinterpret_cast<const Nxc2Route*>(req_payload + tok_bytes + tok_pad)
            : reinterpret_cast<const Nxc2Route*>(req_payload);
        const uint16_t* x_bf16 = is_py
            ? reinterpret_cast<const uint16_t*>(req_payload + py_meta + py_align)
            : reinterpret_cast<const uint16_t*>(req_payload + routes_bytes);

        std::vector<float> x_f32(static_cast<size_t>(M) * static_cast<size_t>(H));
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = bf16_u16_to_f32_scalar(x_bf16[i]);
        }

        struct ExpGroup {
            uint16_t eid = 0;
            const uint8_t* blob = nullptr;
            std::vector<uint16_t> tok_slots;
            std::vector<float> weights;
        };
        std::vector<ExpGroup> groups;
        std::vector<uint16_t> missing_eids;

        std::shared_lock<std::shared_mutex> rlk(cache_mu);
        std::vector<int32_t> eid_to_grp(cfg.n_experts, -1);
        for (uint32_t r = 0; r < R; ++r) {
            const uint16_t tslot = routes[r].tok_slot;
            const uint16_t eid = routes[r].expert_id;
            if (tslot >= M || eid >= cfg.n_experts) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }
            int32_t gi = eid_to_grp[eid];
            if (gi < 0) {
                const uint32_t key = layer_id * cfg.n_experts + static_cast<uint32_t>(eid);
                const uint32_t slot = slot_table[key];
                if (slot == UINT32_MAX) {
                    eid_to_grp[eid] = -2;
                    missing_eids.push_back(eid);
                    continue;
                }
                slot_ref[slot].store(3u, std::memory_order_relaxed);
                gi = static_cast<int32_t>(groups.size());
                eid_to_grp[eid] = gi;
                ExpGroup g{};
                g.eid = eid;
                g.blob = arena.data() + static_cast<size_t>(slot) * cfg.expert_slot_bytes;
                groups.push_back(std::move(g));
            } else if (gi == -2) {
                continue;
            }
            groups[static_cast<size_t>(gi)].tok_slots.push_back(tslot);
            groups[static_cast<size_t>(gi)].weights.push_back(routes[r].weight);
        }

        if (!missing_eids.empty()) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::MissingShard);
            rsp.n_routes = static_cast<uint32_t>(missing_eids.size());
            rsp_payload.resize(missing_eids.size() * sizeof(uint16_t));
            std::memcpy(rsp_payload.data(), missing_eids.data(), rsp_payload.size());
            rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
            return;
        }

        const size_t n_grp = groups.size();
        std::vector<std::vector<float>> grp_y(n_grp);
        for (size_t g = 0; g < n_grp; ++g) {
            grp_y[g].assign(groups[g].tok_slots.size() * static_cast<size_t>(H), 0.0f);
        }

        if (n_grp >= static_cast<size_t>(pool.num_threads()) || pool.num_threads() == 1u) {
            pool.parallel_for(static_cast<int>(n_grp), [&](int gi_i) {
                const auto& g = groups[static_cast<size_t>(gi_i)];
                const int nt = static_cast<int>(g.tok_slots.size());
                const auto ptrs = klt3::make_coalesced_nexus_x12_expert(g.blob, static_cast<int>(H), static_cast<int>(F));
                std::vector<const float*> x_ptrs(static_cast<size_t>(nt));
                std::vector<float> inter(static_cast<size_t>(nt) * static_cast<size_t>(F));
                std::vector<float*> inter_ptrs(static_cast<size_t>(nt));
                std::vector<float*> y_ptrs(static_cast<size_t>(nt));
                for (int k = 0; k < nt; ++k) {
                    x_ptrs[static_cast<size_t>(k)] = x_f32.data() + static_cast<size_t>(g.tok_slots[static_cast<size_t>(k)]) * H;
                    inter_ptrs[static_cast<size_t>(k)] = inter.data() + static_cast<size_t>(k) * F;
                    y_ptrs[static_cast<size_t>(k)] = grp_y[static_cast<size_t>(gi_i)].data() + static_cast<size_t>(k) * H;
                }
                run_expert_gate_up(ptrs.gate, ptrs.up, x_ptrs.data(), inter_ptrs.data(), nt, static_cast<int>(H), 0, static_cast<int>(F));
                run_expert_down(ptrs.down, inter_ptrs.data(), g.weights.data(), y_ptrs.data(), nt, static_cast<int>(F), 0, static_cast<int>(H), true);
            });
        } else {
            const int n_tiles_ffn = std::max<int>(1, static_cast<int>(pool.num_threads()) * 2);
            const int n_tiles_h = std::max<int>(1, static_cast<int>(pool.num_threads()) * 2);
            const int ffn_step = (static_cast<int>(F) + n_tiles_ffn - 1) / n_tiles_ffn;
            const int h_step = (static_cast<int>(H) + n_tiles_h - 1) / n_tiles_h;
            for (size_t gi = 0; gi < n_grp; ++gi) {
                const auto& g = groups[gi];
                const int nt = static_cast<int>(g.tok_slots.size());
                const auto ptrs = klt3::make_coalesced_nexus_x12_expert(g.blob, static_cast<int>(H), static_cast<int>(F));
                std::vector<const float*> x_ptrs(static_cast<size_t>(nt));
                std::vector<float> inter(static_cast<size_t>(nt) * static_cast<size_t>(F));
                std::vector<float*> inter_ptrs(static_cast<size_t>(nt));
                std::vector<float*> y_ptrs(static_cast<size_t>(nt));
                for (int k = 0; k < nt; ++k) {
                    x_ptrs[static_cast<size_t>(k)] = x_f32.data() + static_cast<size_t>(g.tok_slots[static_cast<size_t>(k)]) * H;
                    inter_ptrs[static_cast<size_t>(k)] = inter.data() + static_cast<size_t>(k) * F;
                    y_ptrs[static_cast<size_t>(k)] = grp_y[gi].data() + static_cast<size_t>(k) * H;
                }
                pool.parallel_for(n_tiles_ffn, [&](int ti) {
                    const int fb = ti * ffn_step;
                    const int fe = std::min<int>(static_cast<int>(F), fb + ffn_step);
                    if (fb < fe) {
                        run_expert_gate_up(ptrs.gate, ptrs.up, x_ptrs.data(), inter_ptrs.data(), nt, static_cast<int>(H), fb, fe);
                    }
                });
                pool.parallel_for(n_tiles_h, [&](int ti) {
                    const int hb = ti * h_step;
                    const int he = std::min<int>(static_cast<int>(H), hb + h_step);
                    if (hb < he) {
                        run_expert_down(ptrs.down, inter_ptrs.data(), g.weights.data(), y_ptrs.data(), nt, static_cast<int>(F), hb, he, true);
                    }
                });
            }
        }

        const size_t y_bytes = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float);
        const bool use_sink = (out_arena_ptr != nullptr && out_arena_cap >= y_bytes &&
                               (reinterpret_cast<uintptr_t>(out_arena_ptr) & (alignof(float) - 1u)) == 0u);
        float* out_f32 = nullptr;
        if (use_sink) {
            out_f32 = reinterpret_cast<float*>(out_arena_ptr);
            std::memset(out_f32, 0, y_bytes);
        } else {
            rsp_payload.assign(y_bytes, 0u);
            out_f32 = reinterpret_cast<float*>(rsp_payload.data());
        }
        for (size_t gi = 0; gi < n_grp; ++gi) {
            const auto& g = groups[gi];
            for (size_t k = 0; k < g.tok_slots.size(); ++k) {
                const float* src = grp_y[gi].data() + k * H;
                float* dst = out_f32 + static_cast<size_t>(g.tok_slots[k]) * H;
                for (uint32_t d = 0; d < H; ++d) {
                    dst[d] += src[d];
                }
            }
        }
        const double comp_ms = std::chrono::duration<double, std::milli>(SteadyClock::now() - t0).count();
        rsp.ffn_dim = F;
        rsp.flags |= kNxc2FlagFp32Y;
        rsp.compute_ms = static_cast<float>(comp_ms);
        rsp.payload_bytes = static_cast<uint32_t>(y_bytes);
        if (use_sink && out_written_ptr) *out_written_ptr = y_bytes;
        moe_batches.fetch_add(1u, std::memory_order_relaxed);
        experts_computed.fetch_add(static_cast<uint64_t>(n_grp), std::memory_order_relaxed);
        total_compute_us.fetch_add(static_cast<uint64_t>(comp_ms * 1000.0), std::memory_order_relaxed);
    }

    void handle_pipeline_forward(const Nxc2Header& req,
                                 const uint8_t* req_payload,
                                 size_t req_len,
                                 Nxc2Header& rsp,
                                 std::vector<uint8_t>& rsp_payload) {
        if (!req_payload || req_len < sizeof(Nxc2PipelineMeta)) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            set_json_rsp(rsp_payload, "{\"error\":\"truncated_pipeline_meta\"}");
            return;
        }
        Nxc2PipelineMeta meta{};
        std::memcpy(&meta, req_payload, sizeof(meta));
        if (meta.n_stages == 0u || meta.n_stages > 128u ||
            meta.cur_stage >= meta.n_stages ||
            meta.ttl_hops == 0u || meta.ttl_hops > kNxc2MaxPipelineHops) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::RouteFailed);
            rsp.flags |= kNxc2FlagErr;
            rsp.layer_id = meta.cur_stage;
            set_json_rsp(rsp_payload, "{\"error\":\"invalid_pipeline_meta_or_ttl\"}");
            return;
        }
        const size_t raw_meta = sizeof(Nxc2PipelineMeta) + static_cast<size_t>(meta.n_stages) * sizeof(Nxc2StageDesc);
        const size_t act_off = (raw_meta + 63u) & ~size_t(63u);
        if (act_off > req_len || static_cast<size_t>(meta.act_bytes) > req_len - act_off) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            set_json_rsp(rsp_payload, "{\"error\":\"truncated_pipeline_activation\"}");
            return;
        }

        const auto* stages = reinterpret_cast<const Nxc2StageDesc*>(req_payload + sizeof(Nxc2PipelineMeta));
        const Nxc2StageDesc& sd = stages[meta.cur_stage];
        const uint8_t* act_ptr = req_payload + act_off;
        const size_t act_len = meta.act_bytes;
        const size_t elem_sz = (meta.act_dtype == 0xFFu) ? sizeof(float) : sizeof(uint16_t);

        std::vector<uint8_t> y_stage;
        Nxc2Header stage_rsp{};
        stage_rsp.status = static_cast<uint16_t>(Nxc2Status::Ok);
        const uint8_t stage_op = (sd.op == 0u) ? static_cast<uint8_t>(Nxc2Op::DenseLinear) : sd.op;
        uint32_t M_tokens = req.m_tokens;

        if (stage_op == static_cast<uint8_t>(Nxc2Op::DenseLinear)) {
            if (sd.cols == 0u || (act_len % (static_cast<size_t>(sd.cols) * elem_sz)) != 0u) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::RouteFailed);
                rsp.flags |= kNxc2FlagErr;
                rsp.layer_id = meta.cur_stage;
                set_json_rsp(rsp_payload, "{\"error\":\"pipeline_act_shape_mismatch\"}");
                return;
            }
            M_tokens = static_cast<uint32_t>(act_len / (static_cast<size_t>(sd.cols) * elem_sz));
            handle_dense_linear_core(sd.tensor_id, M_tokens, sd.cols, sd.rows, act_ptr, act_len, stage_rsp, y_stage);
        } else if (stage_op == static_cast<uint8_t>(Nxc2Op::MoeBatch)) {
            const uint32_t moe_H = (sd.cols > 0u) ? sd.cols : cfg.hidden_dim;
            const uint32_t moe_F = (sd.rows > 0u) ? sd.rows : cfg.ffn_dim;
            handle_moe_batch_core(sd.layer_id, M_tokens, moe_H, moe_F, req.n_routes,
                                  act_ptr, act_len, stage_rsp, y_stage);
        } else {
            rsp.status = static_cast<uint16_t>(Nxc2Status::RouteFailed);
            rsp.flags |= kNxc2FlagErr;
            rsp.layer_id = meta.cur_stage;
            set_json_rsp(rsp_payload, "{\"error\":\"unsupported_pipeline_stage_op\"}");
            return;
        }

        const float total_ms = req.compute_ms + stage_rsp.compute_ms;
        if (stage_rsp.status != static_cast<uint16_t>(Nxc2Status::Ok)) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::RouteFailed);
            rsp.flags |= kNxc2FlagErr;
            rsp.layer_id = meta.cur_stage;
            rsp.compute_ms = total_ms;
            std::ostringstream oss;
            oss << "{\"error\":\"local_stage_failed\",\"failed_stage\":" << meta.cur_stage
                << ",\"stage_status\":" << stage_rsp.status << "}";
            set_json_rsp(rsp_payload, oss.str());
            return;
        }

        const uint32_t out_cols = (stage_op == static_cast<uint8_t>(Nxc2Op::MoeBatch))
            ? cfg.hidden_dim
            : ((stage_rsp.ffn_dim > 0u) ? stage_rsp.ffn_dim : sd.rows);

        // Optional activation mode encoded in sd.rsv[0]: 0=linear, 1=silu, 2=gelu, 3=residual_add (when rows==cols)
        const uint8_t act_mode = sd.rsv[0];
        if (act_mode != 0u && !y_stage.empty() && (y_stage.size() % sizeof(float)) == 0u) {
            auto* yf = reinterpret_cast<float*>(y_stage.data());
            const size_t n_el = y_stage.size() / sizeof(float);
            if (act_mode == 1u) {
                for (size_t i = 0; i < n_el; ++i) {
                    const float v = yf[i];
                    yf[i] = v / (1.0f + std::exp(-std::clamp(v, -30.0f, 30.0f)));
                }
            } else if (act_mode == 2u) {
                constexpr float kInvSqrt2 = 0.7071067811865475f;
                for (size_t i = 0; i < n_el; ++i) {
                    const float v = yf[i];
                    yf[i] = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
                }
            } else if (act_mode == 3u && out_cols == sd.cols) {
                if (meta.act_dtype == 0xFFu && act_len == y_stage.size()) {
                    const auto* xf = reinterpret_cast<const float*>(act_ptr);
                    for (size_t i = 0; i < n_el; ++i) yf[i] += xf[i];
                } else if (meta.act_dtype == 0u && act_len == n_el * sizeof(uint16_t)) {
                    const auto* xb = reinterpret_cast<const uint16_t*>(act_ptr);
                    for (size_t i = 0; i < n_el; ++i) yf[i] += bf16_u16_to_f32_scalar(xb[i]);
                }
            }
        }

        // Preserve BF16 activation wire encoding across hops when meta.act_dtype == 0.
        std::vector<uint8_t> y_wire;
        uint8_t y_wire_flag = kNxc2FlagFp32Y;
        const uint8_t* y_wire_ptr = y_stage.data();
        size_t y_wire_len = y_stage.size();
        if (meta.act_dtype == 0u && (y_stage.size() % sizeof(float)) == 0u) {
            const size_t n_el = y_stage.size() / sizeof(float);
            const auto* yf = reinterpret_cast<const float*>(y_stage.data());
            y_wire.resize(n_el * sizeof(uint16_t));
            auto* yb = reinterpret_cast<uint16_t*>(y_wire.data());
            for (size_t i = 0; i < n_el; ++i) yb[i] = f32_to_bf16_rne(yf[i]);
            y_wire_ptr = y_wire.data();
            y_wire_len = y_wire.size();
            y_wire_flag = 0u;
        }

        // Terminal stage: honor BF16 unless caller explicitly requested FP32 output.
        if (static_cast<uint32_t>(meta.cur_stage) + 1u >= static_cast<uint32_t>(meta.n_stages)) {
            const bool ret_fp32 = (meta.act_dtype == 0xFFu) || ((req.flags & kNxc2FlagFp32Y) != 0u);
            rsp.status = static_cast<uint16_t>(Nxc2Status::Ok);
            rsp.flags = ret_fp32 ? static_cast<uint8_t>(kNxc2FlagFp32Y) : 0u;
            rsp.layer_id = sd.layer_id;
            rsp.m_tokens = M_tokens;
            rsp.hidden_dim = out_cols;
            rsp.compute_ms = total_ms;
            rsp.aux_u64 = meta.cur_stage;
            if (ret_fp32) {
                rsp_payload.swap(y_stage);
            } else {
                rsp_payload.swap(y_wire);
            }
            return;
        }

        // Forward to next stage via pooled persistent TCP_NODELAY socket (never forwards coordinator key).
        const uint16_t next_stage = static_cast<uint16_t>(meta.cur_stage + 1u);
        const Nxc2StageDesc& next_sd = stages[next_stage];
        size_t hp_len = 0u;
        while (hp_len < sizeof(next_sd.host_port) && next_sd.host_port[hp_len] != '\0') ++hp_len;
        std::string next_hp(next_sd.host_port, hp_len);

        Nxc2PipelineMeta next_meta = meta;
        next_meta.cur_stage = next_stage;
        next_meta.ttl_hops = static_cast<uint8_t>(meta.ttl_hops - 1u);
        next_meta.act_dtype = (meta.act_dtype == 0u) ? 0u : 0xFFu;
        next_meta.act_bytes = static_cast<uint32_t>(y_wire_len);

        std::vector<uint8_t> fwd_payload(act_off + y_wire_len, 0u);
        std::memcpy(fwd_payload.data(), &next_meta, sizeof(next_meta));
        std::memcpy(fwd_payload.data() + sizeof(next_meta), stages,
                    static_cast<size_t>(meta.n_stages) * sizeof(Nxc2StageDesc));
        if (y_wire_len > 0u) {
            std::memcpy(fwd_payload.data() + act_off, y_wire_ptr, y_wire_len);
        }

        Nxc2Header fwd_req{};
        fwd_req.magic = kNxc2MagicReq;
        fwd_req.version = kNxc2Version;
        fwd_req.flags = req.flags;
        fwd_req.reserved = 0u;
        fwd_req.op = static_cast<uint8_t>(Nxc2Op::PipelineForward);
        fwd_req.layer_id = next_sd.layer_id;
        fwd_req.m_tokens = M_tokens;
        fwd_req.hidden_dim = next_sd.cols;
        fwd_req.ffn_dim = next_sd.rows;
        fwd_req.compute_ms = total_ms;

        Nxc2Header peer_rsp{};
        std::vector<uint8_t> peer_body;
        std::string ferr;
        const bool fwd_ok = forward_pool.forward_rpc(
            next_hp, node_id, require_auth, cluster_secret, cfg_rpc_timeout_ms(cfg),
            fwd_req, fwd_payload.data(), fwd_payload.size(), peer_rsp, peer_body, ferr);
        if (!fwd_ok || peer_rsp.status != static_cast<uint16_t>(Nxc2Status::Ok) ||
            (peer_rsp.flags & kNxc2FlagErr)) {
            const uint32_t failed_stage = (!fwd_ok) ? next_stage : peer_rsp.layer_id;
            rsp.status = static_cast<uint16_t>(Nxc2Status::RouteFailed);
            rsp.flags = static_cast<uint8_t>(kNxc2FlagErr | y_wire_flag);
            rsp.layer_id = failed_stage;
            rsp.m_tokens = M_tokens;
            rsp.hidden_dim = out_cols;
            rsp.aux_u64 = meta.cur_stage;  // Last completed stage
            rsp.compute_ms = fwd_ok ? peer_rsp.compute_ms : total_ms;
            if (meta.reply_mode == 1u) {
                std::ostringstream oss;
                oss << "{\"error\":\"" << json_escape(ferr.empty() ? "downstream_stage_failed" : ferr)
                    << "\",\"failed_stage\":" << failed_stage
                    << ",\"last_completed_stage\":" << meta.cur_stage
                    << ",\"y_bytes\":" << y_wire_len
                    << ",\"compute_ms\":" << rsp.compute_ms << "}";
                set_json_rsp(rsp_payload, oss.str());
            } else if (y_wire_flag == 0u) {
                rsp_payload.swap(y_wire);
            } else {
                rsp_payload.swap(y_stage);
            }
            return;
        }

        rsp.status = static_cast<uint16_t>(Nxc2Status::Ok);
        rsp.flags = peer_rsp.flags;
        rsp.layer_id = peer_rsp.layer_id;
        rsp.m_tokens = peer_rsp.m_tokens;
        rsp.hidden_dim = peer_rsp.hidden_dim;
        rsp.aux_u64 = peer_rsp.aux_u64;
        rsp.compute_ms = peer_rsp.compute_ms;
        rsp_payload.swap(peer_body);
    }

    void handle_packet(const Nxc2Header& req,
                       const uint8_t* req_payload,
                       size_t req_len,
                       Nxc2Header& rsp,
                       std::vector<uint8_t>& rsp_payload,
                       ConnSession& sess,
                       uint8_t* out_arena_ptr = nullptr,
                       size_t out_arena_cap = 0u,
                       size_t* out_written_ptr = nullptr) {
        if (out_written_ptr) *out_written_ptr = 0u;
        requests_total.fetch_add(1u, std::memory_order_relaxed);
        inflight_ops.fetch_add(1u, std::memory_order_relaxed);
        struct InflightGuard {
            std::atomic<uint64_t>& cnt;
            ~InflightGuard() noexcept { cnt.fetch_sub(1u, std::memory_order_relaxed); }
        } guard{inflight_ops};

        rsp = Nxc2Header{};
        rsp.magic = kNxc2MagicRsp;
        rsp.version = kNxc2Version;
        rsp.op = req.op;
        rsp.req_id = req.req_id;
        rsp.layer_id = req.layer_id;
        rsp.expert_id = req.expert_id;
        rsp.m_tokens = req.m_tokens;
        rsp.hidden_dim = req.hidden_dim;
        rsp.ffn_dim = req.ffn_dim;
        rsp.aux_u64 = req.aux_u64;
        rsp.status = static_cast<uint16_t>(Nxc2Status::Ok);
        rsp_payload.clear();

        const auto op = static_cast<Nxc2Op>(req.op);

        if (op == Nxc2Op::AuthHandshake) {
            handle_auth_handshake(req_payload, req_len, rsp, rsp_payload, sess);
            rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
            return;
        }

        if (require_auth) {
            if (!sess.authenticated) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
                rsp.flags |= kNxc2FlagErr;
                set_json_rsp(rsp_payload, "{\"error\":\"auth_required\"}");
                rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
                return;
            }
            if ((req.reserved & kNxc2FlagSigned) == 0u || !req_payload ||
                req_len < 1u + kNxc2HmacTagBytes || req_payload[0] != kNxc2SigSchemeHmacSha256) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
                rsp.flags |= kNxc2FlagErr;
                set_json_rsp(rsp_payload, "{\"error\":\"bad_frame_signature\"}");
                rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
                return;
            }
            const auto aad = make_auth_aad(req);
            const uint8_t* body_ptr = req_payload + 1u + kNxc2HmacTagBytes;
            const size_t body_len = req_len - (1u + kNxc2HmacTagBytes);
            const auto exp_tag = hmac_sha256_2(sess.session_key.data(), sess.session_key.size(),
                                               &aad, sizeof(aad), body_ptr, body_len);
            if (!consttime_eq(req_payload + 1u, exp_tag.data(), kNxc2HmacTagBytes)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
                rsp.flags |= kNxc2FlagErr;
                set_json_rsp(rsp_payload, "{\"error\":\"bad_frame_signature\"}");
                rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
                return;
            }
            if (!sess.req_replay.check_and_record(req.req_id)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::ReplayDetected);
                rsp.flags |= kNxc2FlagErr;
                set_json_rsp(rsp_payload, "{\"error\":\"req_id_replay\"}");
                rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
                return;
            }
            const char* scope = op_required_scope(op);
            if (!sess.cap_allows(scope)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::CapDenied);
                rsp.flags |= kNxc2FlagErr;
                set_json_rsp(rsp_payload, std::string("{\"error\":\"cap_denied\",\"scope\":\"") + scope + "\"}");
                rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
                return;
            }
            req_payload = body_ptr;
            req_len = body_len;
        }

        if (op == Nxc2Op::Ping && (((req.reserved >> 13u) & 1u) != 0u)) {
            size_t shards = 0;
            {
                std::shared_lock<std::shared_mutex> lk(cache_mu);
                shards = static_cast<size_t>(occupied_slots) + universal_tensors.size();
            }
            std::ostringstream oss;
            oss << "{\"id\":\"" << json_escape(node_id)
                << "\",\"o\":" << requests_total.load(std::memory_order_relaxed)
                << ",\"s\":" << shards << ",\"ok\":1}";
            set_json_rsp(rsp_payload, oss.str());
            rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
            return;
        }
        if (op == Nxc2Op::Ping || op == Nxc2Op::StatusBitset) {
            std::shared_lock<std::shared_mutex> lk(cache_mu);
            fill_caps_and_bitset_locked(rsp_payload);
            rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
            return;
        }

        if (op == Nxc2Op::ShardStatus) {
            std::string crdt_dig;
            {
                std::lock_guard<std::mutex> clk(crdt_mu);
                crdt_dig = crdt_digest_locked();
            }
            std::ostringstream oss;
            oss << "{\"node_id\":\"" << json_escape(node_id)
                << "\",\"hot_keys\":[";
            {
                std::shared_lock<std::shared_mutex> lk(cache_mu);
                bool first = true;
                for (const auto& kv : universal_tensors) {
                    if (!kv.second.key_name.empty()) {
                        if (!first) oss << ",";
                        first = false;
                        oss << "\"" << json_escape(kv.second.key_name) << "\"";
                    }
                }
            }
            oss << "],\"vault\":" << build_telemetry_json(crdt_dig) << "}";
            set_json_rsp(rsp_payload, oss.str());
            rsp.payload_bytes = static_cast<uint32_t>(rsp_payload.size());
            return;
        }

        if (op == Nxc2Op::PrefetchHint) {
            return;
        }

        if (op == Nxc2Op::CapRenew) {
            std::unordered_map<std::string, std::string> obj;
            if (!req_payload || !json_parse_object(std::string(reinterpret_cast<const char*>(req_payload), req_len), obj)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                set_json_rsp(rsp_payload, "{\"error\":\"invalid_renew_json\"}");
                return;
            }
            const std::string nonce = json_raw_to_string(obj["nonce"]);
            const double ts = json_raw_to_double(obj["timestamp"], unix_now_s());
            if (nonce.empty() || !replay_guard.check_and_record("renew:" + sess.peer_node_id + ":" + nonce, ts)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::ReplayDetected);
                set_json_rsp(rsp_payload, "{\"error\":\"replay_detected\"}");
                return;
            }
            std::vector<std::string> scopes = sess.cap_scopes.empty() ? std::vector<std::string>{"*"} : sess.cap_scopes;
            if (obj.count("scopes")) {
                std::vector<std::string> parsed_s;
                if (json_parse_string_array(obj["scopes"], parsed_s) && !parsed_s.empty()) {
                    scopes = std::move(parsed_s);
                }
            }
            double exp_out = 0.0;
            const std::string cap_json = issue_cap_token_json(
                sess.peer_node_id.empty() ? "peer" : sess.peer_node_id, scopes, 3600.0, exp_out);
            sess.cap_scopes = std::move(scopes);
            sess.cap_expires_at = exp_out;
            set_json_rsp(rsp_payload, "{\"capability_token\":" + cap_json + "}");
            return;
        }

        if (op == Nxc2Op::CrdtGossip) {
            std::unordered_map<std::string, std::string> obj;
            if (req_payload && req_len > 0u) {
                (void)json_parse_object(std::string(reinterpret_cast<const char*>(req_payload), req_len), obj);
            }
            const std::string remote_dig = obj.count("digest") ? json_raw_to_string(obj["digest"]) : "";
            const bool has_entries = obj.count("entries") > 0u && obj["entries"] != "null" && obj["entries"] != "{}";
            std::lock_guard<std::mutex> clk(crdt_mu);
            const std::string local_dig = crdt_digest_locked();
            if (!remote_dig.empty() && remote_dig == local_dig && !has_entries) {
                set_json_rsp(rsp_payload, "{\"in_sync\":true,\"digest\":\"" + local_dig + "\"}");
                return;
            }
            size_t merged = 0u;
            if (has_entries) merged = crdt_merge_locked(obj["entries"]);
            const std::string new_dig = crdt_digest_locked();
            const bool in_sync = (!remote_dig.empty() && remote_dig == new_dig);
            std::ostringstream oss;
            oss << "{\"in_sync\":" << (in_sync ? "true" : "false")
                << ",\"digest\":\"" << new_dig
                << "\",\"merged\":" << merged;
            if (!in_sync) oss << ",\"entries\":" << crdt_snapshot_json_locked();
            oss << "}";
            set_json_rsp(rsp_payload, oss.str());
            return;
        }

        if (op == Nxc2Op::PeerTelemetry) {
            std::string crdt_dig;
            {
                std::lock_guard<std::mutex> clk(crdt_mu);
                crdt_dig = crdt_digest_locked();
            }
            set_json_rsp(rsp_payload, build_telemetry_json(crdt_dig));
            return;
        }

        if (op == Nxc2Op::NxarPut) {
            if (!req_payload || req_len < 8u) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }
            uint16_t klen = 0, dlen = 0;
            uint32_t blen = 0;
            std::memcpy(&klen, req_payload, 2u);
            std::memcpy(&dlen, req_payload + 2u, 2u);
            std::memcpy(&blen, req_payload + 4u, 4u);
            if (static_cast<size_t>(klen) + static_cast<size_t>(dlen) > req_len - 8u ||
                static_cast<size_t>(blen) > req_len - 8u - static_cast<size_t>(klen) - static_cast<size_t>(dlen)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }
            const size_t entry_bytes = static_cast<size_t>(dlen) + static_cast<size_t>(blen);
            if (entry_bytes > nxar_max_bytes) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::PayloadTooLarge);
                set_json_rsp(rsp_payload, "{\"error\":\"nxar_blob_exceeds_budget\"}");
                return;
            }
            const std::string key(reinterpret_cast<const char*>(req_payload + 8u), klen);
            const uint8_t* desc_p = req_payload + 8u + klen;
            const uint8_t* blob_p = desc_p + dlen;
            std::lock_guard<std::mutex> nlk(nxar_mu);
            auto old_it = nxar_blobs.find(key);
            if (old_it != nxar_blobs.end()) {
                nxar_bytes_used -= (old_it->second.desc.size() + old_it->second.blob.size());
                nxar_order.erase(old_it->second.lru_it);
                nxar_blobs.erase(old_it);
            }
            while (!nxar_order.empty() && (nxar_bytes_used + entry_bytes > nxar_max_bytes)) {
                const std::string ev_k = std::move(nxar_order.front());
                nxar_order.pop_front();
                auto eit = nxar_blobs.find(ev_k);
                if (eit != nxar_blobs.end()) {
                    nxar_bytes_used -= (eit->second.desc.size() + eit->second.blob.size());
                    nxar_blobs.erase(eit);
                    evictions.fetch_add(1u, std::memory_order_relaxed);
                }
            }
            nxar_order.push_back(key);
            auto lru_it = std::prev(nxar_order.end());
            NxarBlobEntry e{};
            e.desc.assign(desc_p, desc_p + dlen);
            e.blob.assign(blob_p, blob_p + blen);
            e.lru_it = lru_it;
            nxar_bytes_used += entry_bytes;
            nxar_blobs[key] = std::move(e);
            experts_stored.fetch_add(1u, std::memory_order_relaxed);
            return;
        }

        if (op == Nxc2Op::NxarGet) {
            if (!req_payload) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::MissingShard);
                return;
            }
            const std::string key(reinterpret_cast<const char*>(req_payload), req_len);
            std::lock_guard<std::mutex> nlk(nxar_mu);
            auto it = nxar_blobs.find(key);
            if (it == nxar_blobs.end()) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::MissingShard);
                set_json_rsp(rsp_payload, "{\"error\":\"nxar_missing\"}");
                return;
            }
            const uint32_t dlen = static_cast<uint32_t>(it->second.desc.size());
            const uint32_t blen = static_cast<uint32_t>(it->second.blob.size());
            const size_t total = 8u + static_cast<size_t>(dlen) + static_cast<size_t>(blen);
            if (out_arena_ptr && out_arena_cap >= total && out_written_ptr) {
                std::memcpy(out_arena_ptr, &dlen, 4u);
                std::memcpy(out_arena_ptr + 4u, &blen, 4u);
                if (dlen > 0u) std::memcpy(out_arena_ptr + 8u, it->second.desc.data(), dlen);
                if (blen > 0u) std::memcpy(out_arena_ptr + 8u + dlen, it->second.blob.data(), blen);
                *out_written_ptr = total;
                return;
            }
            rsp_payload.resize(total);
            std::memcpy(rsp_payload.data(), &dlen, 4u);
            std::memcpy(rsp_payload.data() + 4u, &blen, 4u);
            if (dlen > 0u) std::memcpy(rsp_payload.data() + 8u, it->second.desc.data(), dlen);
            if (blen > 0u) std::memcpy(rsp_payload.data() + 8u + dlen, it->second.blob.data(), blen);
            return;
        }

        if (op == Nxc2Op::TierMigrate) {
            std::unordered_map<std::string, std::string> obj;
            if (!req_payload || !json_parse_object(std::string(reinterpret_cast<const char*>(req_payload), req_len), obj)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                set_json_rsp(rsp_payload, "{\"error\":\"invalid_tier_migrate_json\"}");
                return;
            }
            const std::string action = json_raw_to_string(obj["action"], "evict");
            const std::string prefix = obj.count("prefix") ? json_raw_to_string(obj["prefix"]) : "";
            const std::string key = obj.count("key") ? json_raw_to_string(obj["key"]) : "";
            size_t keys_matched = 0, affected = 0, freed_bytes = 0;

            auto matches = [&](const std::string& k) -> bool {
                return !prefix.empty() ? (k.rfind(prefix, 0) == 0) : (!key.empty() && k == key);
            };
            if (action == "evict" || action == "demote") {
                {
                    std::lock_guard<std::mutex> nlk(nxar_mu);
                    for (auto it = nxar_blobs.begin(); it != nxar_blobs.end();) {
                        if (matches(it->first)) {
                            ++keys_matched;
                            const size_t sz = it->second.desc.size() + it->second.blob.size();
                            if (action == "evict") {
                                nxar_bytes_used -= sz;
                                freed_bytes += sz;
                                nxar_order.erase(it->second.lru_it);
                                it = nxar_blobs.erase(it);
                                ++affected;
                                evictions.fetch_add(1u, std::memory_order_relaxed);
                                continue;
                            }
                            ++affected;
                        }
                        ++it;
                    }
                }
                {
                    std::unique_lock<std::shared_mutex> clk(cache_mu);
                    for (auto it = tensor_id_by_name.begin(); it != tensor_id_by_name.end();) {
                        if (matches(it->first)) {
                            ++keys_matched;
                            auto tit = universal_tensors.find(it->second);
                            if (tit != universal_tensors.end()) {
                                const size_t sz = tit->second.nx12_blob.size();
                                if (action == "evict") {
                                    universal_bytes_used -= sz;
                                    freed_bytes += sz;
                                    universal_tensors.erase(tit);
                                    evictions.fetch_add(1u, std::memory_order_relaxed);
                                }
                                ++affected;
                            }
                            if (action == "evict") {
                                it = tensor_id_by_name.erase(it);
                                continue;
                            }
                        }
                        ++it;
                    }
                }
                tier_migrations.fetch_add(affected, std::memory_order_relaxed);
            }
            std::ostringstream oss;
            oss << "{\"action\":\"" << json_escape(action) << "\"";
            if (!prefix.empty()) oss << ",\"prefix\":\"" << json_escape(prefix) << "\"";
            else oss << ",\"key\":\"" << json_escape(key) << "\"";
            oss << ",\"keys_matched\":" << keys_matched
                << ",\"affected\":" << affected
                << ",\"freed_hot_bytes\":" << freed_bytes << "}";
            set_json_rsp(rsp_payload, oss.str());
            return;
        }

        if (op == Nxc2Op::NexterJob) {
            std::unordered_map<std::string, std::string> obj;
            if (!req_payload || !json_parse_object(std::string(reinterpret_cast<const char*>(req_payload), req_len), obj)) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                set_json_rsp(rsp_payload, "{\"error\":\"invalid_nexter_json\"}");
                return;
            }
            const std::string job = json_raw_to_string(obj["job"]);
            std::unordered_map<std::string, std::string> args;
            if (obj.count("args")) (void)json_parse_object(obj["args"], args);

            if (job == "lsd_radix_sort") {
                std::vector<int64_t> vals;
                if (args.count("values")) (void)json_parse_i64_array(args["values"], vals);
                lsd_radix_sort_i64(vals);
                std::ostringstream oss;
                oss << "{\"job\":\"lsd_radix_sort\",\"sorted\":[";
                for (size_t i = 0; i < vals.size(); ++i) {
                    if (i > 0u) oss << ",";
                    oss << vals[i];
                }
                oss << "],\"source\":\"cpp20\"}";
                set_json_rsp(rsp_payload, oss.str());
                return;
            }
            if (job == "freivalds_verify") {
                std::vector<std::vector<double>> A, B, C;
                if (!args.count("A") || !args.count("B") || !args.count("C") ||
                    !json_parse_f64_matrix(args["A"], A) ||
                    !json_parse_f64_matrix(args["B"], B) ||
                    !json_parse_f64_matrix(args["C"], C)) {
                    rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                    set_json_rsp(rsp_payload, "{\"error\":\"invalid_freivalds_args\"}");
                    return;
                }
                const int k_rounds = std::max(1, static_cast<int>(json_raw_to_i64(args["k_rounds"], 8)));
                int mismatches = 0;
                const bool ok = freivalds_verify_f64(A, B, C, k_rounds, mismatches);
                std::ostringstream oss;
                oss << "{\"job\":\"freivalds_verify\",\"ok\":" << (ok ? "true" : "false")
                    << ",\"k_rounds\":" << k_rounds
                    << ",\"mismatches\":" << mismatches
                    << ",\"source\":\"cpp20\"}";
                set_json_rsp(rsp_payload, oss.str());
                return;
            }
            if (job == "crt_ntt_convolve") {
                std::vector<uint64_t> a, b, hi, lo;
                if (args.count("a")) (void)json_parse_u64_array(args["a"], a);
                if (args.count("b")) (void)json_parse_u64_array(args["b"], b);
                crt_ntt_convolve_u64(a, b, hi, lo);
                std::ostringstream oss;
                oss << "{\"job\":\"crt_ntt_convolve\",\"hi\":[";
                for (size_t i = 0; i < hi.size(); ++i) { if (i > 0u) oss << ","; oss << hi[i]; }
                oss << "],\"lo\":[";
                for (size_t i = 0; i < lo.size(); ++i) { if (i > 0u) oss << ","; oss << lo[i]; }
                oss << "],\"source\":\"cpp20\"}";
                set_json_rsp(rsp_payload, oss.str());
                return;
            }
            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            set_json_rsp(rsp_payload, "{\"error\":\"unknown_job:" + json_escape(job) + "\"}");
            return;
        }

        if (op == Nxc2Op::PipelineForward) {
            handle_pipeline_forward(req, req_payload, req_len, rsp, rsp_payload);
            return;
        }

        if (op == Nxc2Op::ExpertPut) {
            if (req_len != cfg.expert_slot_bytes || req_payload == nullptr) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }
            bool ok = false;
            {
                std::unique_lock<std::shared_mutex> lk(cache_mu);
                ok = insert_expert_locked(static_cast<uint16_t>(req.layer_id),
                                          static_cast<uint16_t>(req.expert_id),
                                          req_payload, req_len);
                rsp.aux_u64 = occupied_slots;
            }
            if (!ok) rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            return;
        }

        if (op == Nxc2Op::MoeBatch) {
            handle_moe_batch_core(req.layer_id, req.m_tokens, req.hidden_dim, req.ffn_dim, req.n_routes,
                                  req_payload, req_len, rsp, rsp_payload,
                                  out_arena_ptr, out_arena_cap, out_written_ptr);
            return;
        }

        if (op == Nxc2Op::TensorPut) {
            if (!req_payload || req_len == 0u) {
                rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                return;
            }
            // Path 1: Raw NX12 blob (native C++ client)
            if (req.aux_u64 != 0u && req.ffn_dim > 0u && req.hidden_dim > 0u &&
                (req.hidden_dim % 32u) == 0u &&
                klt3::nexus_x12_validate_header(req_payload, req_len)) {
                std::unique_lock<std::shared_mutex> lk(cache_mu);
                auto it = universal_tensors.find(req.aux_u64);
                if (it != universal_tensors.end()) universal_bytes_used -= it->second.nx12_blob.size();
                UniversalTensorEntry entry{};
                entry.rows = req.ffn_dim;
                entry.cols = req.hidden_dim;
                entry.nx12_blob.assign(req_payload, req_payload + req_len);
                universal_bytes_used += entry.nx12_blob.size();
                universal_tensors[req.aux_u64] = std::move(entry);
                rsp.aux_u64 = universal_tensors.size();
                experts_stored.fetch_add(1u, std::memory_order_relaxed);
                return;
            }
            // Path 2: Python protocol.py 22B metadata header (<HHBBIIII + key + body)
            if (req_len >= 22u) {
                uint16_t klen = 0, encoding = 0;
                uint8_t mode = 0, sflags = 0;
                uint32_t rows = 0, cols = 0, orig_cols = 0, blen = 0;
                std::memcpy(&klen, req_payload + 0u, 2u);
                std::memcpy(&encoding, req_payload + 2u, 2u);
                std::memcpy(&mode, req_payload + 4u, 1u);
                std::memcpy(&sflags, req_payload + 5u, 1u);
                std::memcpy(&rows, req_payload + 6u, 4u);
                std::memcpy(&cols, req_payload + 10u, 4u);
                std::memcpy(&orig_cols, req_payload + 14u, 4u);
                std::memcpy(&blen, req_payload + 18u, 4u);
                (void)mode;
                (void)sflags;
                (void)orig_cols;
                if (22u + static_cast<size_t>(klen) <= req_len &&
                    static_cast<size_t>(blen) == req_len - 22u - static_cast<size_t>(klen) &&
                    rows > 0u && cols > 0u && (cols % 32u) == 0u) {
                    const std::string key(reinterpret_cast<const char*>(req_payload + 22u), klen);
                    const uint8_t* bp = req_payload + 22u + klen;
                    const uint64_t tid = (req.aux_u64 != 0u) ? req.aux_u64 : fnv1a_64(key);
                    std::vector<uint8_t> nx12_blob;
                    if (encoding == 1u) {  // TENSOR_ENC_BF16_X12
                        if (!klt3::nexus_x12_validate_header(bp, blen)) {
                            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                            return;
                        }
                        nx12_blob.assign(bp, bp + blen);
                    } else if (encoding == 0u) {  // TENSOR_ENC_BF16
                        const size_t expect = static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(uint16_t);
                        if (blen != expect ||
                            !klt3::nexus_x12_encode_bf16_compact(
                                reinterpret_cast<const uint16_t*>(bp), rows, cols, nx12_blob)) {
                            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                            return;
                        }
                    } else {
                        rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                        return;
                    }
                    std::unique_lock<std::shared_mutex> lk(cache_mu);
                    auto it = universal_tensors.find(tid);
                    if (it != universal_tensors.end()) universal_bytes_used -= it->second.nx12_blob.size();
                    UniversalTensorEntry entry{};
                    entry.rows = rows;
                    entry.cols = cols;
                    entry.nx12_blob = std::move(nx12_blob);
                    entry.key_name = key;
                    universal_bytes_used += entry.nx12_blob.size();
                    universal_tensors[tid] = std::move(entry);
                    tensor_id_by_name[key] = tid;
                    rsp.aux_u64 = universal_tensors.size();
                    experts_stored.fetch_add(1u, std::memory_order_relaxed);
                    return;
                }
            }
            rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
            return;
        }

        if (op == Nxc2Op::DenseLinear) {
            handle_dense_linear_core(req.aux_u64, req.m_tokens, req.hidden_dim, req.ffn_dim,
                                     req_payload, req_len, rsp, rsp_payload,
                                     out_arena_ptr, out_arena_cap, out_written_ptr);
            return;
        }

        if (op == Nxc2Op::Shutdown) {
            running.store(false, std::memory_order_release);
            return;
        }

        rsp.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
    }

    void handle_tcp_client(NexusSock s) {
        const bool is_lo = nexus_is_loopback_peer(s);
        nexus_enable_tcp_tuning(s, 0u, is_lo);

        ConnSession sess{};
        sess.same_host = is_lo;
        sess.authenticated = !require_auth;

        std::vector<uint8_t> req_buf;
        std::vector<uint8_t> rsp_buf;
        std::vector<uint8_t> signed_rsp_buf;
        while (running.load(std::memory_order_acquire)) {
            Nxc2Header req{};
            if (!recv_exact_to(s, &req, sizeof(req))) break;
            if (req.magic != kNxc2MagicReq || req.version != kNxc2Version) {
                break;
            }
            if (req.payload_bytes > kNxc2MaxTcpPayloadBytes) {
                Nxc2Header err_rsp{};
                err_rsp.magic = kNxc2MagicRsp;
                err_rsp.version = kNxc2Version;
                err_rsp.op = req.op;
                err_rsp.req_id = req.req_id;
                err_rsp.flags = kNxc2FlagErr;
                err_rsp.status = static_cast<uint16_t>(Nxc2Status::PayloadTooLarge);
                (void)send_exact_to(s, &err_rsp, sizeof(err_rsp));
                break;
            }
            req_buf.resize(req.payload_bytes);
            if (req.payload_bytes > 0u && !recv_exact_to(s, req_buf.data(), req.payload_bytes)) {
                break;
            }
            Nxc2Header rsp{};
            handle_packet(req, req_buf.empty() ? nullptr : req_buf.data(), req_buf.size(), rsp, rsp_buf, sess);
            if (rsp.status != static_cast<uint16_t>(Nxc2Status::Ok)) {
                rsp.flags |= kNxc2FlagErr;
            }

            const uint8_t* tx_ptr = rsp_buf.empty() ? nullptr : rsp_buf.data();
            size_t tx_len = rsp_buf.size();
            if (require_auth && sess.authenticated &&
                static_cast<Nxc2Op>(req.op) != Nxc2Op::AuthHandshake) {
                const auto aad = make_auth_aad(rsp);
                const auto tag = hmac_sha256_2(sess.session_key.data(), sess.session_key.size(),
                                               &aad, sizeof(aad), tx_ptr, tx_len);
                signed_rsp_buf.resize(1u + kNxc2HmacTagBytes + tx_len);
                signed_rsp_buf[0] = kNxc2SigSchemeHmacSha256;
                std::memcpy(signed_rsp_buf.data() + 1u, tag.data(), kNxc2HmacTagBytes);
                if (tx_len > 0u) {
                    std::memcpy(signed_rsp_buf.data() + 1u + kNxc2HmacTagBytes, tx_ptr, tx_len);
                }
                rsp.reserved |= kNxc2FlagSigned;
                tx_ptr = signed_rsp_buf.data();
                tx_len = signed_rsp_buf.size();
            }
            rsp.payload_bytes = static_cast<uint32_t>(tx_len);
            if (!send_exact_to(s, &rsp, sizeof(rsp))) break;
            if (tx_len > 0u && !send_exact_to(s, tx_ptr, tx_len)) break;
        }
        nexus_close_sock(s);
    }

    void accept_loop() {
        const NexusSock ls = listen_sock;
        while (running.load(std::memory_order_acquire)) {
#ifndef _WIN32
            struct pollfd pfd{};
            pfd.fd = ls;
            pfd.events = POLLIN;
            const int pr = ::poll(&pfd, 1, 50);
            if (pr == 0) continue;
            if (pr < 0) {
                if (!running.load(std::memory_order_acquire)) break;
                continue;
            }
#endif
            sockaddr_storage peer{};
#ifdef _WIN32
            int peer_len = sizeof(peer);
#else
            socklen_t peer_len = sizeof(peer);
#endif
            NexusSock cs = ::accept(ls, reinterpret_cast<sockaddr*>(&peer), &peer_len);
            if (cs == kInvalidSock) {
                if (!running.load(std::memory_order_acquire)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            std::lock_guard<std::mutex> lk(client_mu);
            client_socks.push_back(cs);
            client_threads.emplace_back([this, cs]() { handle_tcp_client(cs); });
        }
    }

    bool publish_shm_rsp(Nxc2ShmRingControl* ring,
                         uint32_t session_id,
                         Nxc2Header rsp,
                         bool do_sign,
                         const std::array<uint8_t, 32>& sess_key,
                         const uint8_t* body_ptr,
                         size_t body_len,
                         int32_t pre_reserved_idx = -1,
                         bool pre_reserved_large = false,
                         uint32_t pre_reserved_off = 0u,
                         bool already_in_arena = false) noexcept {
        if (!ring || !shm_view) return false;
        const size_t wire_len = do_sign ? (1u + kNxc2HmacTagBytes + body_len) : body_len;
        const size_t max_small = kNxc2ShmRingSmallSliceBytes - 64u;
        const bool need_large = (wire_len > max_small);
        if (wire_len > kNxc2ShmMaxPayloadBytes + (do_sign ? 33u : 0u)) {
            rsp.status = static_cast<uint16_t>(Nxc2Status::InternalErr);
            rsp.flags |= kNxc2FlagErr;
            body_len = 0u;
            do_sign = false;
            already_in_arena = false;
        }
        if (rsp.status != static_cast<uint16_t>(Nxc2Status::Ok)) {
            rsp.flags |= kNxc2FlagErr;
        }
        const size_t eff_wire_len = do_sign ? (1u + kNxc2HmacTagBytes + body_len) : body_len;
        const uint32_t half_arena = ring->arena_bytes / 2u;
        uint8_t* arena_base = static_cast<uint8_t*>(shm_view) + ring->arena_offset;

        uint32_t ridx = 0u;
        bool using_large = pre_reserved_large;
        uint32_t rsp_rel_off = pre_reserved_off;
        if (pre_reserved_idx >= 0) {
            ridx = static_cast<uint32_t>(pre_reserved_idx);
            if (!already_in_arena && need_large && !using_large) {
                const auto ldl = SteadyClock::now() + std::chrono::milliseconds(cfg_rpc_timeout_ms(cfg));
                for (;;) {
                    {
                        std::lock_guard<std::mutex> rlk(shm_rsp_mu);
                        uint32_t lexp = 0u;
                        if (ring->rsp_large_busy.compare_exchange_strong(
                                lexp, 1u, std::memory_order_acq_rel)) {
                            using_large = true;
                            break;
                        }
                    }
                    const uint32_t rem_ms = shm_remaining_ms(ldl);
                    if (!running.load(std::memory_order_acquire) || rem_ms == 0u) return false;
                    shm_sync.wait_rsp_large(ring, 1u, rem_ms);
                }
                rsp_rel_off = ws_shm_payload_offset(ridx, true, do_sign);
            } else if (!already_in_arena) {
                rsp_rel_off = ws_shm_payload_offset(ridx, using_large, do_sign);
            }
        } else {
            const auto dl = SteadyClock::now() + std::chrono::milliseconds(cfg_rpc_timeout_ms(cfg));
            bool claimed = false;
            for (;;) {
                const uint32_t bell = ring->rsp_slot_free_bell.load(std::memory_order_acquire);
                bool large_blocked = false;
                {
                    std::lock_guard<std::mutex> rlk(shm_rsp_mu);
                    for (uint32_t k = 0; k < ring->n_slots; ++k) {
                        const uint32_t idx = (ring->rsp_head.load(std::memory_order_relaxed) + k) & kNxc2ShmRingMask;
                        uint32_t exp = kNxc2ShmRingSlotFree;
                        if (ring->rsp_slots[idx].state.compare_exchange_strong(
                                exp, kNxc2ShmRingSlotInFlight, std::memory_order_acq_rel)) {
                            ring->rsp_head.store(idx + 1u, std::memory_order_relaxed);
                            ridx = idx;
                            claimed = true;
                            break;
                        }
                    }
                    if (claimed && need_large) {
                        uint32_t lexp = 0u;
                        if (!ring->rsp_large_busy.compare_exchange_strong(
                                lexp, 1u, std::memory_order_acq_rel)) {
                            ring->rsp_slots[ridx].state.store(kNxc2ShmRingSlotFree, std::memory_order_release);
                            claimed = false;
                            large_blocked = true;
                        } else {
                            using_large = true;
                        }
                    }
                }
                if (claimed) break;
                const uint32_t rem_ms = shm_remaining_ms(dl);
                if (!running.load(std::memory_order_acquire) || rem_ms == 0u) return false;
                if (large_blocked) {
                    shm_sync.wait_rsp_large(ring, 1u, rem_ms);
                } else {
                    shm_sync.wait_rsp_free(ring, bell, rem_ms);
                }
            }
            rsp_rel_off = ws_shm_payload_offset(ridx, using_large, do_sign);
        }

        uint8_t* dst = arena_base + half_arena + rsp_rel_off;
        if (do_sign) {
            rsp.reserved |= kNxc2FlagSigned;
            const auto aad = make_auth_aad(rsp);
            const uint8_t* hmac_body_ptr = already_in_arena ? (dst + 1u + kNxc2HmacTagBytes) : body_ptr;
            const auto tag = hmac_sha256_2(sess_key.data(), sess_key.size(),
                                           &aad, sizeof(aad), hmac_body_ptr, body_len);
            dst[0] = kNxc2SigSchemeHmacSha256;
            std::memcpy(dst + 1u, tag.data(), kNxc2HmacTagBytes);
            if (!already_in_arena && body_ptr && body_len > 0u) {
                std::memcpy(dst + 1u + kNxc2HmacTagBytes, body_ptr, body_len);
            }
        } else if (!already_in_arena && body_ptr && body_len > 0u) {
            std::memcpy(dst, body_ptr, body_len);
        }
        rsp.payload_bytes = static_cast<uint32_t>(eff_wire_len);
        rsp.reserved |= kNxc2FlagShmRef;

        auto& rslot = ring->rsp_slots[ridx];
        rslot.arena_offset = half_arena + rsp_rel_off;
        rslot.arena_len = static_cast<uint32_t>(eff_wire_len);
        rslot.flags = session_id;
        rslot.hdr = rsp;
        rslot.state.store(kNxc2ShmRingSlotReady, std::memory_order_release);
        ring->rsp_bell.fetch_add(1u, std::memory_order_acq_rel);
        shm_sync.wake_rsp(ring, session_id);
        return true;
    }

    void shm_pipe_worker_loop() {
        for (;;) {
            ShmPipeJob job{};
            {
                std::unique_lock<std::mutex> lk(shm_pipe_mu);
                shm_pipe_cv.wait(lk, [&]() noexcept {
                    return !running.load(std::memory_order_acquire) || !shm_pipe_q.empty();
                });
                if (!running.load(std::memory_order_acquire) && shm_pipe_q.empty()) return;
                job = std::move(shm_pipe_q.front());
                shm_pipe_q.pop_front();
            }
            struct InflightGuard {
                std::atomic<uint64_t>& cnt;
                ~InflightGuard() noexcept { cnt.fetch_sub(1u, std::memory_order_relaxed); }
            } guard{inflight_ops};

            Nxc2Header rsp{};
            rsp.magic = kNxc2MagicRsp;
            rsp.version = kNxc2Version;
            rsp.op = job.req.op;
            rsp.req_id = job.req.req_id;
            rsp.layer_id = job.req.layer_id;
            rsp.expert_id = job.req.expert_id;
            rsp.m_tokens = job.req.m_tokens;
            rsp.hidden_dim = job.req.hidden_dim;
            rsp.ffn_dim = job.req.ffn_dim;
            rsp.aux_u64 = job.req.aux_u64;
            rsp.status = static_cast<uint16_t>(Nxc2Status::Ok);
            std::vector<uint8_t> rsp_buf;
            handle_pipeline_forward(job.req, job.body.empty() ? nullptr : job.body.data(),
                                    job.body.size(), rsp, rsp_buf);
            if (shm_view) {
                auto* ring = static_cast<Nxc2ShmRingControl*>(shm_view);
                (void)publish_shm_rsp(ring, job.session_id, rsp, job.do_sign, job.session_key,
                                      rsp_buf.empty() ? nullptr : rsp_buf.data(), rsp_buf.size());
            }
        }
    }

    void shm_loop() {
        auto* ring = static_cast<Nxc2ShmRingControl*>(shm_view);
        uint8_t* arena_base = static_cast<uint8_t*>(shm_view) + ring->arena_offset;
        const uint32_t half_arena = ring->arena_bytes / 2u;
        ring->worker_alive.store(1u, std::memory_order_release);

        std::vector<uint8_t> rsp_buf;
        uint32_t scan_pos = 0u;
        while (running.load(std::memory_order_acquire)) {
            const uint32_t bell_snap = ring->req_bell.load(std::memory_order_acquire);
            int found_idx = -1;
            for (uint32_t k = 0; k < ring->n_slots; ++k) {
                const uint32_t idx = (scan_pos + k) & kNxc2ShmRingMask;
                if (ring->req_slots[idx].state.load(std::memory_order_acquire) == kNxc2ShmRingSlotReady) {
                    found_idx = static_cast<int>(idx);
                    scan_pos = idx + 1u;
                    break;
                }
            }
            if (found_idx < 0) {
                for (int sp = 0; sp < 4000; ++sp) {
                    if (ring->req_bell.load(std::memory_order_acquire) != bell_snap ||
                        !running.load(std::memory_order_acquire)) {
                        break;
                    }
                    nexus_sock_pause();
                }
                if (!running.load(std::memory_order_acquire)) break;
                if (ring->req_bell.load(std::memory_order_acquire) == bell_snap) {
                    shm_sync.wait_req(ring, bell_snap, 5000u, running);
                }
                continue;
            }

            auto& qslot = ring->req_slots[static_cast<uint32_t>(found_idx)];
            const Nxc2Header req = qslot.hdr;
            const uint32_t sess_id = qslot.flags;
            const uint32_t req_off = qslot.arena_offset;
            const uint32_t req_len = qslot.arena_len;
            const bool is_req_large = (req_off >= kNxc2ShmRingLargeOffset);

            auto release_req_slot = [&]() noexcept {
                qslot.hdr.req_id = 0u;
                qslot.arena_offset = 0u;
                qslot.arena_len = 0u;
                qslot.flags = 0u;
                if (is_req_large) {
                    ring->req_large_busy.store(0u, std::memory_order_release);
                    shm_sync.wake_req_large(ring);
                }
                qslot.state.store(kNxc2ShmRingSlotFree, std::memory_order_release);
                ring->req_slot_free_bell.fetch_add(1u, std::memory_order_acq_rel);
                shm_sync.wake_req_free(ring);
            };

            std::lock_guard<std::mutex> slk(shm_sess_mu);
            auto& sess = shm_sessions[sess_id];
            sess.same_host = true;
            if (!require_auth) sess.authenticated = true;

            if (req.magic != kNxc2MagicReq || req.version != kNxc2Version ||
                req_off + req_len > half_arena || req_len != req.payload_bytes) {
                release_req_slot();
                Nxc2Header bad{};
                bad.magic = kNxc2MagicRsp;
                bad.version = kNxc2Version;
                bad.req_id = req.req_id;
                bad.status = static_cast<uint16_t>(Nxc2Status::BadPayload);
                (void)publish_shm_rsp(ring, sess_id, bad, false, {}, nullptr, 0u);
                continue;
            }

            const uint8_t* req_ptr = (req_len > 0u) ? (arena_base + req_off) : nullptr;
            const auto op = static_cast<Nxc2Op>(req.op);

            // Decouple incoming ring slot for 0x18 PipelineForward so multi-hop / self-hop cannot deadlock.
            if (op == Nxc2Op::PipelineForward) {
                requests_total.fetch_add(1u, std::memory_order_relaxed);
                inflight_ops.fetch_add(1u, std::memory_order_relaxed);
                const uint8_t* body_ptr = req_ptr;
                size_t body_len = req_len;
                bool auth_ok = true;
                Nxc2Header err_rsp{};
                err_rsp.magic = kNxc2MagicRsp;
                err_rsp.version = kNxc2Version;
                err_rsp.op = req.op;
                err_rsp.req_id = req.req_id;
                std::string err_js;
                if (require_auth) {
                    if (!sess.authenticated) {
                        auth_ok = false;
                        err_rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
                        err_js = "{\"error\":\"auth_required\"}";
                    } else if ((req.reserved & kNxc2FlagSigned) == 0u || !req_ptr ||
                               req_len < 1u + kNxc2HmacTagBytes || req_ptr[0] != kNxc2SigSchemeHmacSha256) {
                        auth_ok = false;
                        err_rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
                        err_js = "{\"error\":\"bad_frame_signature\"}";
                    } else {
                        const auto aad = make_auth_aad(req);
                        body_ptr = req_ptr + 1u + kNxc2HmacTagBytes;
                        body_len = req_len - (1u + kNxc2HmacTagBytes);
                        const auto exp_tag = hmac_sha256_2(
                            sess.session_key.data(), sess.session_key.size(),
                            &aad, sizeof(aad), body_ptr, body_len);
                        if (!consttime_eq(req_ptr + 1u, exp_tag.data(), kNxc2HmacTagBytes)) {
                            auth_ok = false;
                            err_rsp.status = static_cast<uint16_t>(Nxc2Status::AuthFailed);
                            err_js = "{\"error\":\"bad_frame_signature\"}";
                        } else if (!sess.req_replay.check_and_record(req.req_id)) {
                            auth_ok = false;
                            err_rsp.status = static_cast<uint16_t>(Nxc2Status::ReplayDetected);
                            err_js = "{\"error\":\"req_id_replay\"}";
                        } else if (!sess.cap_allows(op_required_scope(op))) {
                            auth_ok = false;
                            err_rsp.status = static_cast<uint16_t>(Nxc2Status::CapDenied);
                            err_js = "{\"error\":\"cap_denied\",\"scope\":\"compute\"}";
                        }
                    }
                }
                if (!auth_ok) {
                    const bool do_s = (require_auth && sess.authenticated);
                    const auto sk_copy = sess.session_key;
                    release_req_slot();
                    inflight_ops.fetch_sub(1u, std::memory_order_relaxed);
                    (void)publish_shm_rsp(ring, sess_id, err_rsp, do_s, sk_copy,
                                          reinterpret_cast<const uint8_t*>(err_js.data()), err_js.size());
                    continue;
                }
                ShmPipeJob job{};
                job.req = req;
                job.session_id = sess_id;
                job.do_sign = (require_auth && sess.authenticated);
                job.session_key = sess.session_key;
                if (body_ptr && body_len > 0u) job.body.assign(body_ptr, body_ptr + body_len);
                release_req_slot();
                {
                    std::lock_guard<std::mutex> plk(shm_pipe_mu);
                    shm_pipe_q.push_back(std::move(job));
                }
                shm_pipe_cv.notify_one();
                continue;
            }

            // Fast inline zero-copy path: reserve rsp slot & write directly into 64B-aligned rsp arena sink!
            const bool do_sign = (require_auth && sess.authenticated && op != Nxc2Op::AuthHandshake);
            size_t est_sink_bytes = 0u;
            if (op == Nxc2Op::DenseLinear && req.m_tokens > 0u && req.ffn_dim > 0u) {
                est_sink_bytes = static_cast<size_t>(req.m_tokens) * static_cast<size_t>(req.ffn_dim) * sizeof(float);
            } else if (op == Nxc2Op::MoeBatch && req.m_tokens > 0u && req.hidden_dim > 0u) {
                est_sink_bytes = static_cast<size_t>(req.m_tokens) * static_cast<size_t>(req.hidden_dim) * sizeof(float);
            } else if (op == Nxc2Op::NxarGet && req_ptr &&
                       (!do_sign || (req_len >= 1u + kNxc2HmacTagBytes && req_ptr[0] == kNxc2SigSchemeHmacSha256))) {
                const uint8_t* kp = do_sign ? (req_ptr + 1u + kNxc2HmacTagBytes) : req_ptr;
                const size_t kl = do_sign ? (req_len - (1u + kNxc2HmacTagBytes)) : req_len;
                std::lock_guard<std::mutex> nlk(nxar_mu);
                auto it = nxar_blobs.find(std::string(reinterpret_cast<const char*>(kp), kl));
                if (it != nxar_blobs.end()) {
                    est_sink_bytes = 8u + it->second.desc.size() + it->second.blob.size();
                }
            }
            const size_t max_small = kNxc2ShmRingSmallSliceBytes - 64u;
            const bool pre_large = (est_sink_bytes > 0u &&
                                    est_sink_bytes + (do_sign ? 33u : 0u) > max_small &&
                                    est_sink_bytes + (do_sign ? 33u : 0u) <= kNxc2ShmMaxPayloadBytes + (do_sign ? 33u : 0u));
            int32_t pre_ridx = -1;
            uint32_t pre_roff = 0u;
            uint8_t* sink_ptr = nullptr;
            size_t sink_cap = 0u;
            if (est_sink_bytes > 0u) {
                std::lock_guard<std::mutex> rlk(shm_rsp_mu);
                for (uint32_t k = 0; k < ring->n_slots; ++k) {
                    const uint32_t idx = (ring->rsp_head.load(std::memory_order_relaxed) + k) & kNxc2ShmRingMask;
                    uint32_t exp = kNxc2ShmRingSlotFree;
                    if (ring->rsp_slots[idx].state.compare_exchange_strong(
                            exp, kNxc2ShmRingSlotInFlight, std::memory_order_acq_rel)) {
                        ring->rsp_head.store(idx + 1u, std::memory_order_relaxed);
                        if (!pre_large) {
                            pre_ridx = static_cast<int32_t>(idx);
                            pre_roff = ws_shm_payload_offset(idx, false, do_sign);
                            sink_ptr = arena_base + half_arena + pre_roff + (do_sign ? 33u : 0u);
                            sink_cap = max_small;
                        } else {
                            uint32_t lexp = 0u;
                            if (ring->rsp_large_busy.compare_exchange_strong(
                                    lexp, 1u, std::memory_order_acq_rel)) {
                                pre_ridx = static_cast<int32_t>(idx);
                                pre_roff = ws_shm_payload_offset(idx, true, do_sign);
                                sink_ptr = arena_base + half_arena + pre_roff + (do_sign ? 33u : 0u);
                                sink_cap = kNxc2ShmMaxPayloadBytes;
                            } else {
                                ring->rsp_slots[idx].state.store(kNxc2ShmRingSlotFree, std::memory_order_release);
                            }
                        }
                        break;
                    }
                }
            }

            Nxc2Header rsp{};
            size_t out_written = 0u;
            handle_packet(req, req_ptr, req_len, rsp, rsp_buf, sess, sink_ptr, sink_cap, &out_written);
            release_req_slot();
            const bool post_sign = (require_auth && sess.authenticated && op != Nxc2Op::AuthHandshake);
            if (out_written > 0u && pre_ridx >= 0) {
                (void)publish_shm_rsp(ring, sess_id, rsp, post_sign, sess.session_key,
                                      sink_ptr, out_written, pre_ridx, pre_large, pre_roff, true);
            } else {
                (void)publish_shm_rsp(ring, sess_id, rsp, post_sign, sess.session_key,
                                      rsp_buf.empty() ? nullptr : rsp_buf.data(), rsp_buf.size(),
                                      pre_ridx, pre_large, pre_roff, false);
            }
        }
        ring->worker_alive.store(0u, std::memory_order_release);
        ring->rsp_bell.fetch_add(1u, std::memory_order_acq_rel);
        shm_sync.wake_rsp(ring, 0u, true);
    }
};

Nxc2WorkerServer::Nxc2WorkerServer() : impl_(std::make_unique<Impl>()) {}
Nxc2WorkerServer::~Nxc2WorkerServer() { stop(); }

bool Nxc2WorkerServer::start(const Nxc2WorkerConfig& cfg, std::string* err_out) {
    stop();
    impl_->cfg = cfg;
    if (cfg.n_layers == 0u || cfg.n_experts == 0u || cfg.expert_slot_bytes == 0u) {
        if (err_out) *err_out = "Nxc2WorkerServer: invalid model geometry";
        return false;
    }

    impl_->require_auth = cfg_require_auth(cfg);
    impl_->node_id = cfg_node_id(cfg);
    impl_->cluster_secret = cfg_cluster_secret(cfg);
    if (!impl_->cluster_secret.empty()) {
        impl_->cap_signing_key = sha256_bytes(impl_->cluster_secret.data(), impl_->cluster_secret.size());
    } else {
        random_bytes(impl_->cap_signing_key.data(), impl_->cap_signing_key.size());
    }
    impl_->nxar_max_bytes = std::max<size_t>(cfg.ram_budget_bytes, 64ull * 1024ull * 1024ull);

    if (kernels::cpu_supports_avx512_nexus()) {
        impl_->simd_level = 2u;
    } else if (kernels::cpu_supports_avx2_fma()) {
        impl_->simd_level = 1u;
    } else {
        impl_->simd_level = 0u;
    }

    const size_t max_possible = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.n_experts);
    const size_t fit_slots = cfg.ram_budget_bytes / cfg.expert_slot_bytes;
    impl_->capacity_slots = static_cast<uint32_t>(std::min<size_t>(max_possible, std::max<size_t>(1u, fit_slots)));
    impl_->occupied_slots = 0u;
    impl_->clock_hand = 0u;

    while (true) {
        try {
            impl_->arena.resize(static_cast<size_t>(impl_->capacity_slots) * cfg.expert_slot_bytes);
            impl_->slot_table.assign(max_possible, UINT32_MAX);
            impl_->slot_key.assign(impl_->capacity_slots, UINT32_MAX);
            impl_->slot_ref = std::make_unique<std::atomic<uint8_t>[]>(impl_->capacity_slots);
            for (uint32_t i = 0; i < impl_->capacity_slots; ++i) {
                impl_->slot_ref[i].store(0u, std::memory_order_relaxed);
            }
            break;
        } catch (const std::bad_alloc& e) {
            impl_->arena.clear();
            impl_->arena.shrink_to_fit();
            impl_->slot_table.clear();
            impl_->slot_key.clear();
            impl_->slot_ref.reset();
            if (impl_->capacity_slots > 1u) {
                impl_->capacity_slots = std::max<uint32_t>(1u, impl_->capacity_slots / 2u);
                continue;
            }
            if (err_out) *err_out = std::string("Nxc2WorkerServer RAM arena alloc failed: ") + e.what();
            return false;
        } catch (const std::exception& e) {
            if (err_out) *err_out = std::string("Nxc2WorkerServer RAM arena alloc failed: ") + e.what();
            return false;
        }
    }

    impl_->pool.start(cfg.compute_threads);
    impl_->running.store(true, std::memory_order_release);

    if (cfg.tcp_port > 0u || cfg.tcp_ephemeral) {
#ifdef _WIN32
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            if (err_out) *err_out = "WSAStartup failed";
            stop();
            return false;
        }
        impl_->wsa_started = true;
#endif
        impl_->listen_sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (impl_->listen_sock == kInvalidSock) {
            if (err_out) *err_out = "socket() failed";
            stop();
            return false;
        }
        const int reuse = 1;
        ::setsockopt(impl_->listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(cfg.tcp_port);
        if (cfg.bind_host.empty() || cfg.bind_host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
        } else {
            inet_pton(AF_INET, cfg.bind_host.c_str(), &addr.sin_addr);
        }
        if (::bind(impl_->listen_sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(impl_->listen_sock, 16) != 0) {
            if (err_out) *err_out = "bind()/listen() failed on port " + std::to_string(cfg.tcp_port);
            stop();
            return false;
        }
        sockaddr_in bound{};
#ifdef _WIN32
        int blen = sizeof(bound);
#else
        socklen_t blen = sizeof(bound);
#endif
        if (::getsockname(impl_->listen_sock, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            impl_->bound_port = ntohs(bound.sin_port);
        } else {
            impl_->bound_port = cfg.tcp_port;
        }
        impl_->accept_thread = std::thread([this]() { impl_->accept_loop(); });
    }

    if (!cfg.shm_name.empty()) {
        const uint32_t arena_off = static_cast<uint32_t>(sizeof(Nxc2ShmRingControl));
        const uint32_t arena_bytes = 2u * kNxc2ShmRingHalfArenaBytes;
        const size_t total_shm = static_cast<size_t>(arena_off) + static_cast<size_t>(arena_bytes);
#ifdef _WIN32
        const std::string map_name = "Local\\NexusCloudShm_" + cfg.shm_name;
        impl_->shm_map = CreateFileMappingA(
            INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
            static_cast<DWORD>(total_shm >> 32u),
            static_cast<DWORD>(total_shm & 0xFFFFFFFFu),
            map_name.c_str());
        if (!impl_->shm_map) {
            if (err_out) *err_out = "CreateFileMappingA failed for " + map_name;
            stop();
            return false;
        }
        impl_->shm_view = MapViewOfFile(impl_->shm_map, FILE_MAP_ALL_ACCESS, 0, 0, total_shm);
        if (!impl_->shm_view) {
            if (err_out) *err_out = "MapViewOfFile failed for " + map_name;
            stop();
            return false;
        }
        (void)impl_->shm_sync.init(cfg.shm_name);
        std::memset(impl_->shm_view, 0, sizeof(Nxc2ShmRingControl));
        auto* ring = new (impl_->shm_view) Nxc2ShmRingControl();
        ring->magic = kNxc2ShmRingMagic;
        ring->version = kNxc2ShmRingVersion;
        ring->n_slots = kNxc2ShmRingSlots;
        ring->arena_offset = arena_off;
        ring->arena_bytes = arena_bytes;
        ring->next_session_id.store(1u, std::memory_order_relaxed);
        ring->owner_pid = shm_current_pid();
        ring->worker_alive.store(1u, std::memory_order_release);
#else
        const std::string map_name = "/nexus_shm_" + cfg.shm_name;
        impl_->shm_fd = ::shm_open(map_name.c_str(), O_CREAT | O_RDWR, 0600);
        if (impl_->shm_fd < 0) {
            if (err_out) *err_out = "shm_open failed for " + map_name;
            stop();
            return false;
        }
        impl_->shm_posix_name = map_name;
        if (::ftruncate(impl_->shm_fd, static_cast<off_t>(total_shm)) != 0) {
            if (err_out) *err_out = "ftruncate failed for " + map_name;
            stop();
            return false;
        }
        void* view = ::mmap(nullptr, total_shm, PROT_READ | PROT_WRITE, MAP_SHARED, impl_->shm_fd, 0);
        if (view == MAP_FAILED) {
            if (err_out) *err_out = "mmap failed for " + map_name;
            stop();
            return false;
        }
        impl_->shm_view = view;
        impl_->shm_size = total_shm;
        (void)impl_->shm_sync.init(cfg.shm_name);
        std::memset(impl_->shm_view, 0, sizeof(Nxc2ShmRingControl));
        auto* ring = new (impl_->shm_view) Nxc2ShmRingControl();
        ring->magic = kNxc2ShmRingMagic;
        ring->version = kNxc2ShmRingVersion;
        ring->n_slots = kNxc2ShmRingSlots;
        ring->arena_offset = arena_off;
        ring->arena_bytes = arena_bytes;
        ring->next_session_id.store(1u, std::memory_order_relaxed);
        ring->owner_pid = shm_current_pid();
        ring->worker_alive.store(1u, std::memory_order_release);
#endif
        impl_->shm_pipe_threads.reserve(4u);
        for (size_t i = 0; i < 4u; ++i) {
            impl_->shm_pipe_threads.emplace_back([this]() { impl_->shm_pipe_worker_loop(); });
        }
        impl_->shm_thread = std::thread([this]() { impl_->shm_loop(); });
    }

    return true;
}

void Nxc2WorkerServer::stop() noexcept {
    impl_->running.store(false, std::memory_order_release);
    if (impl_->shm_view) {
        auto* ring = static_cast<Nxc2ShmRingControl*>(impl_->shm_view);
        impl_->shm_sync.wake_all_for_stop(ring);
    }
    impl_->shm_pipe_cv.notify_all();
    impl_->forward_pool.shutdown();
    NexusSock ls = impl_->listen_sock;
    impl_->listen_sock = kInvalidSock;
    if (ls != kInvalidSock) {
        nexus_shutdown_sock(ls);
#ifdef _WIN32
        nexus_close_sock(ls);
        ls = kInvalidSock;
#endif
    }
    if (impl_->accept_thread.joinable()) {
        impl_->accept_thread.join();
    }
    if (ls != kInvalidSock) {
        nexus_close_sock(ls);
    }
    {
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(impl_->client_mu);
            for (NexusSock cs : impl_->client_socks) {
                if (cs != kInvalidSock) {
                    nexus_shutdown_sock(cs);
                    nexus_close_sock(cs);
                }
            }
            impl_->client_socks.clear();
            to_join.swap(impl_->client_threads);
        }
        for (auto& t : to_join) {
            if (t.joinable()) t.join();
        }
    }
#ifdef _WIN32
    if (impl_->shm_req_ev) {
        SetEvent(impl_->shm_req_ev);
    }
#endif
    impl_->shm_sync.wake_req_local_on_stop();
    if (impl_->shm_thread.joinable()) {
        impl_->shm_thread.join();
    }
    impl_->shm_sync.close();
    for (auto& t : impl_->shm_pipe_threads) {
        if (t.joinable()) t.join();
    }
    impl_->shm_pipe_threads.clear();
    {
        std::lock_guard<std::mutex> plk(impl_->shm_pipe_mu);
        impl_->shm_pipe_q.clear();
    }
    {
        std::lock_guard<std::mutex> slk(impl_->shm_sess_mu);
        impl_->shm_sessions.clear();
    }
#ifdef _WIN32
    if (impl_->shm_view) {
        UnmapViewOfFile(impl_->shm_view);
        impl_->shm_view = nullptr;
    }
    if (impl_->shm_map) {
        CloseHandle(impl_->shm_map);
        impl_->shm_map = nullptr;
    }
    if (impl_->shm_req_ev) {
        CloseHandle(impl_->shm_req_ev);
        impl_->shm_req_ev = nullptr;
    }
    if (impl_->shm_rsp_ev) {
        CloseHandle(impl_->shm_rsp_ev);
        impl_->shm_rsp_ev = nullptr;
    }
#else
    if (impl_->shm_view) {
        ::munmap(impl_->shm_view, impl_->shm_size);
        impl_->shm_view = nullptr;
        impl_->shm_size = 0;
    }
    if (impl_->shm_fd >= 0) {
        ::close(impl_->shm_fd);
        impl_->shm_fd = -1;
    }
    if (!impl_->shm_posix_name.empty()) {
        ::shm_unlink(impl_->shm_posix_name.c_str());
        impl_->shm_posix_name.clear();
    }
#endif
    impl_->pool.stop();
#ifdef _WIN32
    if (impl_->wsa_started) {
        WSACleanup();
        impl_->wsa_started = false;
    }
#endif
}

bool Nxc2WorkerServer::is_running() const noexcept {
    return impl_->running.load(std::memory_order_acquire);
}

bool Nxc2WorkerServer::preload_expert(uint16_t layer, uint16_t eid, const uint8_t* raw_nx12, size_t bytes) noexcept {
    std::unique_lock<std::shared_mutex> lk(impl_->cache_mu);
    return impl_->insert_expert_locked(layer, eid, raw_nx12, bytes);
}

Nxc2WorkerRuntimeStats Nxc2WorkerServer::stats() const noexcept {
    Nxc2WorkerRuntimeStats st{};
    st.bound_tcp_port = impl_->bound_port;
    st.capacity_slots = impl_->capacity_slots;
    {
        std::shared_lock<std::shared_mutex> lk(impl_->cache_mu);
        st.occupied_slots = impl_->occupied_slots;
    }
    st.simd_level = impl_->simd_level;
    st.requests_total = impl_->requests_total.load(std::memory_order_relaxed);
    st.moe_batches = impl_->moe_batches.load(std::memory_order_relaxed);
    st.experts_computed = impl_->experts_computed.load(std::memory_order_relaxed);
    st.experts_stored = impl_->experts_stored.load(std::memory_order_relaxed);
    st.evictions = impl_->evictions.load(std::memory_order_relaxed);
    st.total_compute_ms = static_cast<double>(impl_->total_compute_us.load(std::memory_order_relaxed)) / 1000.0;
    return st;
}

}  // namespace nexus::cloud
