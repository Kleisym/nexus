#pragma once

// Header-only cross-platform TCP socket & loopback tuning helpers for NXC2.
// Shared by nexus_cloud_fabric.cpp and nexus_worker_server.cpp.
// Do NOT include this header from public headers (exposes OS socket headers).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#if defined(_MSC_VER) || defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <intrin.h>
#endif
namespace nexus::cloud {
using NexusSock = SOCKET;
inline constexpr NexusSock kInvalidSock = INVALID_SOCKET;
inline constexpr DWORD kSioLoopbackFastPath = 0x98000010u;

inline void nexus_close_sock(NexusSock s) noexcept { ::closesocket(s); }
inline void nexus_shutdown_sock(NexusSock s) noexcept { ::shutdown(s, SD_BOTH); }
inline int nexus_sock_errno() noexcept { return WSAGetLastError(); }
inline bool nexus_is_would_block(int e) noexcept { return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS; }
inline void nexus_set_nonblock(NexusSock s, bool nb) noexcept {
    u_long v = nb ? 1ul : 0ul;
    ::ioctlsocket(s, FIONBIO, &v);
}
inline void nexus_set_sock_timeout(NexusSock s, int opt, uint32_t ms) noexcept {
    const DWORD to_dw = static_cast<DWORD>(std::max<uint32_t>(250u, ms));
    ::setsockopt(s, SOL_SOCKET, opt, reinterpret_cast<const char*>(&to_dw), sizeof(to_dw));
}
inline void nexus_sock_pause() noexcept { _mm_pause(); }
inline uint32_t nexus_get_pid() noexcept { return static_cast<uint32_t>(GetCurrentProcessId()); }
}  // namespace nexus::cloud
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
namespace nexus::cloud {
using NexusSock = int;
inline constexpr NexusSock kInvalidSock = -1;

inline void nexus_close_sock(NexusSock s) noexcept { ::close(s); }
inline void nexus_shutdown_sock(NexusSock s) noexcept { ::shutdown(s, SHUT_RDWR); }
inline int nexus_sock_errno() noexcept { return errno; }
inline bool nexus_is_would_block(int e) noexcept {
    return e == EWOULDBLOCK || e == EINPROGRESS || e == EAGAIN;
}
inline void nexus_set_nonblock(NexusSock s, bool nb) noexcept {
    const int fl = ::fcntl(s, F_GETFL, 0);
    if (fl >= 0) ::fcntl(s, F_SETFL, nb ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK));
}
inline void nexus_set_sock_timeout(NexusSock s, int opt, uint32_t ms) noexcept {
    const uint32_t clamped = (ms < 250u) ? 250u : ms;
    timeval tv{};
    tv.tv_sec = static_cast<long>(clamped / 1000u);
    tv.tv_usec = static_cast<long>((clamped % 1000u) * 1000u);
    ::setsockopt(s, SOL_SOCKET, opt, &tv, sizeof(tv));
}
inline void nexus_sock_pause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#endif
}
inline uint32_t nexus_get_pid() noexcept { return static_cast<uint32_t>(::getpid()); }
}  // namespace nexus::cloud
#endif

namespace nexus::cloud {

inline bool nexus_is_loopback_host_str(const std::string& host) noexcept {
    return host == "127.0.0.1" || host == "localhost" || host == "::1" || host == "::ffff:127.0.0.1";
}

inline bool nexus_is_loopback_peer(NexusSock s) noexcept {
    if (s == kInvalidSock) return false;
    sockaddr_storage ss{};
#ifdef _WIN32
    int len = sizeof(ss);
#else
    socklen_t len = sizeof(ss);
#endif
    if (::getpeername(s, reinterpret_cast<sockaddr*>(&ss), &len) != 0) return false;
    if (ss.ss_family == AF_INET) {
        const auto* a4 = reinterpret_cast<const sockaddr_in*>(&ss);
        const uint32_t ip = ntohl(a4->sin_addr.s_addr);
        return (ip >> 24u) == 127u;
    }
    if (ss.ss_family == AF_INET6) {
        const auto* a6 = reinterpret_cast<const sockaddr_in6*>(&ss);
        const auto* b = reinterpret_cast<const uint8_t*>(&a6->sin6_addr);
        bool is_v6_lo = true;
        for (int i = 0; i < 15; ++i) {
            if (b[i] != 0u) {
                is_v6_lo = false;
                break;
            }
        }
        if (is_v6_lo && b[15] == 1u) return true;
        // IPv4-mapped loopback ::ffff:127.x.x.x
        bool is_v4_mapped = true;
        for (int i = 0; i < 10; ++i) {
            if (b[i] != 0u) {
                is_v4_mapped = false;
                break;
            }
        }
        if (is_v4_mapped && b[10] == 0xFFu && b[11] == 0xFFu && b[12] == 127u) return true;
    }
    return false;
}

inline void nexus_enable_tcp_tuning(NexusSock s, uint32_t timeout_ms = 0u, bool enable_loopback_fp = false) noexcept {
    const int one = 1;
    ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
    ::setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, reinterpret_cast<const char*>(&one), sizeof(one));
    const int buf_sz = 4 * 1024 * 1024;
    ::setsockopt(s, SOL_SOCKET, SO_RCVBUF, reinterpret_cast<const char*>(&buf_sz), sizeof(buf_sz));
    ::setsockopt(s, SOL_SOCKET, SO_SNDBUF, reinterpret_cast<const char*>(&buf_sz), sizeof(buf_sz));
    if (timeout_ms > 0u) {
        nexus_set_sock_timeout(s, SO_RCVTIMEO, timeout_ms);
        nexus_set_sock_timeout(s, SO_SNDTIMEO, timeout_ms);
    }
#ifdef _WIN32
    if (enable_loopback_fp) {
        int fp_on = 1;
        DWORD bytes_ret = 0;
        ::WSAIoctl(s, kSioLoopbackFastPath, &fp_on, sizeof(fp_on), nullptr, 0, &bytes_ret, nullptr, nullptr);
    }
#else
    (void)enable_loopback_fp;
#endif
}

inline bool recv_exact_to(NexusSock s, void* dst, size_t n) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const size_t want = std::min<size_t>(n - got, 1u << 20);
#ifdef _WIN32
        const int r = ::recv(s, reinterpret_cast<char*>(p + got), static_cast<int>(want), 0);
#else
        const ssize_t r = ::recv(s, p + got, want, 0);
#endif
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

inline bool send_exact_to(NexusSock s, const void* src, size_t n) noexcept {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        const size_t want = std::min<size_t>(n - sent, 1u << 20);
#ifdef _WIN32
        const int r = ::send(s, reinterpret_cast<const char*>(p + sent), static_cast<int>(want), 0);
#elif defined(MSG_NOSIGNAL)
        const ssize_t r = ::send(s, p + sent, want, MSG_NOSIGNAL);
#else
        const ssize_t r = ::send(s, p + sent, want, 0);
#endif
        if (r <= 0) return false;
        sent += static_cast<size_t>(r);
    }
    return true;
}

inline NexusSock nexus_tcp_connect_nodelay(const std::string& host, uint16_t port, uint32_t timeout_ms) noexcept {
    if (host.empty() || port == 0u) return kInvalidSock;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    addrinfo* res = nullptr;
    const std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
        return kInvalidSock;
    }

    const bool is_lo = nexus_is_loopback_host_str(host);
    NexusSock s = kInvalidSock;
    for (addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        NexusSock cand = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (cand == kInvalidSock) continue;
#ifdef _WIN32
        if (is_lo) {
            int fp_on = 1;
            DWORD bytes_ret = 0;
            ::WSAIoctl(cand, kSioLoopbackFastPath, &fp_on, sizeof(fp_on), nullptr, 0, &bytes_ret, nullptr, nullptr);
        }
#endif
        nexus_set_nonblock(cand, true);
        const int rc = ::connect(cand, ai->ai_addr, static_cast<int>(ai->ai_addrlen));
        if (rc != 0) {
            const int werr = nexus_sock_errno();
            if (!nexus_is_would_block(werr)) {
                nexus_close_sock(cand);
                continue;
            }
            fd_set wfds;
            FD_ZERO(&wfds);
            FD_SET(cand, &wfds);
            timeval tv{};
            const uint32_t cto = std::min<uint32_t>(std::max<uint32_t>(timeout_ms, 50u), 1500u);
            tv.tv_sec = static_cast<long>(cto / 1000u);
            tv.tv_usec = static_cast<long>((cto % 1000u) * 1000u);
#ifdef _WIN32
            const int sel = ::select(0, nullptr, &wfds, nullptr, &tv);
#else
            const int sel = ::select(cand + 1, nullptr, &wfds, nullptr, &tv);
#endif
            if (sel <= 0) {
                nexus_close_sock(cand);
                continue;
            }
            int so_err = 0;
#ifdef _WIN32
            int so_len = sizeof(so_err);
            if (::getsockopt(cand, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len) != 0 || so_err != 0) {
#else
            socklen_t so_len = sizeof(so_err);
            if (::getsockopt(cand, SOL_SOCKET, SO_ERROR, &so_err, &so_len) != 0 || so_err != 0) {
#endif
                nexus_close_sock(cand);
                continue;
            }
        }
        nexus_set_nonblock(cand, false);
        nexus_enable_tcp_tuning(cand, timeout_ms, false);
        s = cand;
        break;
    }
    ::freeaddrinfo(res);
    return s;
}

inline bool nexus_parse_host_port(const std::string& raw, std::string& host_out, uint16_t& port_out) noexcept {
    std::string s = raw;
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.pop_back();
    if (s.rfind("tcp://", 0) == 0) s = s.substr(6);
    if (s.empty()) return false;
    // Handle IPv6 bracket notation [::1]:port
    if (s.front() == '[') {
        const size_t rb = s.find(']');
        if (rb == std::string::npos || rb + 2 >= s.size() || s[rb + 1] != ':') return false;
        host_out = s.substr(1, rb - 1);
        const int p = std::atoi(s.substr(rb + 2).c_str());
        if (p <= 0 || p > 65535 || host_out.empty()) return false;
        port_out = static_cast<uint16_t>(p);
        return true;
    }
    const size_t colon = s.rfind(':');
    if (colon == std::string::npos) return false;
    host_out = s.substr(0, colon);
    const int p = std::atoi(s.substr(colon + 1).c_str());
    if (p <= 0 || p > 65535 || host_out.empty()) return false;
    port_out = static_cast<uint16_t>(p);
    return true;
}

}  // namespace nexus::cloud
