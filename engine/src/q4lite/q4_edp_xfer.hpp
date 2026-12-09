// src/q4lite/q4_edp_xfer.hpp - push or pull one EDP blob over localhost TCP.
//
// Frame, little-endian, matching terminal/serve/edp_wire.py:
//   magic "EDP1", version u32 = 1, nbytes u64, payload[nbytes]
// The peer must be 127.0.0.1 or localhost. v1 has no authentication on this socket;
// it is a same-machine transport a later version can replace.
#pragma once

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#endif

namespace strata::q4lite {

namespace edp_xfer {

#ifdef _WIN32
using Sock = SOCKET;
inline constexpr Sock kBad = INVALID_SOCKET;
inline void close_sock(Sock s) { if (s != kBad) closesocket(s); }
inline bool startup() {
    static bool once = false;
    if (once) return true;
    WSADATA w;
    if (WSAStartup(MAKEWORD(2, 2), &w) != 0) return false;
    once = true;
    return true;
}
inline int last_err() { return WSAGetLastError(); }
#else
using Sock = int;
inline constexpr Sock kBad = -1;
inline void close_sock(Sock s) { if (s != kBad) ::close(s); }
inline bool startup() { return true; }
inline int last_err() { return errno; }
#endif

inline constexpr uint64_t kMaxBlob = 16ull << 30;
inline constexpr int kTimeoutSec = 600;

inline bool set_timeout(Sock s) {
#ifdef _WIN32
    DWORD ms = kTimeoutSec * 1000;
    return setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms) == 0 &&
           setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&ms), sizeof ms) == 0;
#else
    timeval tv;
    tv.tv_sec = kTimeoutSec;
    tv.tv_usec = 0;
    return setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv) == 0 && setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv) == 0;
#endif
}

inline bool send_all(Sock s, const uint8_t* p, size_t n) {
    while (n) {
#ifdef _WIN32
        const int chunk = static_cast<int>(n > 1 << 20 ? 1 << 20 : n);
        const int w = ::send(s, reinterpret_cast<const char*>(p), chunk, 0);
#else
        const ssize_t w = ::send(s, p, n, MSG_NOSIGNAL);
#endif
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

inline bool recv_all(Sock s, uint8_t* p, size_t n) {
    while (n) {
#ifdef _WIN32
        const int chunk = static_cast<int>(n > 1 << 20 ? 1 << 20 : n);
        const int r = ::recv(s, reinterpret_cast<char*>(p), chunk, 0);
#else
        const ssize_t r = ::recv(s, p, n, 0);
#endif
        if (r <= 0) return false;
        p += r;
        n -= static_cast<size_t>(r);
    }
    return true;
}

// True when every address getaddrinfo returns is loopback.
inline bool loopback_only(const std::string& host, int port, addrinfo*& out, std::string& err) {
    addrinfo hints;
    std::memset(&hints, 0, sizeof hints);
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_family = AF_UNSPEC;
    const std::string port_s = std::to_string(port);
    const int rc = getaddrinfo(host.c_str(), port_s.c_str(), &hints, &out);
    if (rc != 0 || out == nullptr) { err = "edp: cannot resolve " + host; return false; }
    for (addrinfo* ai = out; ai; ai = ai->ai_next) {
        if (ai->ai_family == AF_INET) {
            const auto* in = reinterpret_cast<sockaddr_in*>(ai->ai_addr);
            const uint32_t a = ntohl(in->sin_addr.s_addr);
            if ((a >> 24) != 127u) { err = "edp: refusing a hand-off that is not on localhost"; return false; }
        } else if (ai->ai_family == AF_INET6) {
            const auto* in6 = reinterpret_cast<sockaddr_in6*>(ai->ai_addr);
            if (!IN6_IS_ADDR_LOOPBACK(&in6->sin6_addr)) { err = "edp: refusing a hand-off that is not on localhost"; return false; }
        } else {
            err = "edp: unsupported address family";
            return false;
        }
    }
    return true;
}

inline Sock connect_local(const std::string& host, int port, std::string& err) {
    if (!startup()) { err = "edp: socket startup failed"; return kBad; }
    if (port <= 0 || port > 65535) { err = "edp: bad port"; return kBad; }
    addrinfo* ai = nullptr;
    if (!loopback_only(host, port, ai, err)) {
        if (ai) freeaddrinfo(ai);
        return kBad;
    }
    Sock s = kBad;
    for (addrinfo* it = ai; it && s == kBad; it = it->ai_next) {
        s = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (s == kBad) continue;
#ifdef _WIN32
        const int connected = ::connect(s, it->ai_addr, static_cast<int>(it->ai_addrlen));
#else
        const int connected = ::connect(s, it->ai_addr, it->ai_addrlen);
#endif
        if (!set_timeout(s) || connected != 0) {
            close_sock(s);
            s = kBad;
        }
    }
    freeaddrinfo(ai);
    if (s == kBad) err = "edp: connect failed (" + std::to_string(last_err()) + ")";
    return s;
}

inline void store_u32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i)); }
inline void store_u64(uint8_t* p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i)); }
inline uint32_t load_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline uint64_t load_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

inline bool write_frame(Sock s, const std::vector<uint8_t>& blob, std::string& err) {
    if (blob.size() > kMaxBlob) { err = "edp: hand-off is larger than 16 GiB"; return false; }
    uint8_t head[16];
    std::memcpy(head, "EDP1", 4);
    store_u32(head + 4, 1);
    store_u64(head + 8, blob.size());
    if (!send_all(s, head, 16) || (!blob.empty() && !send_all(s, blob.data(), blob.size()))) {
        err = "edp: send failed";
        return false;
    }
    return true;
}

inline bool read_frame(Sock s, std::vector<uint8_t>& blob, std::string& err) {
    uint8_t head[16];
    if (!recv_all(s, head, 16)) { err = "edp: connection closed before the frame header"; return false; }
    if (std::memcmp(head, "EDP1", 4) != 0) { err = "edp: frame has a bad magic"; return false; }
    const uint32_t ver = load_u32(head + 4);
    const uint64_t n = load_u64(head + 8);
    if (ver != 1) { err = "edp: frame version is not 1"; return false; }
    if (n > kMaxBlob) { err = "edp: frame is larger than 16 GiB"; return false; }
    try { blob.resize(static_cast<size_t>(n)); }
    catch (const std::bad_alloc&) { err = "edp: not enough host RAM for the hand-off"; return false; }
    if (n && !recv_all(s, blob.data(), static_cast<size_t>(n))) { err = "edp: connection closed during the hand-off"; return false; }
    return true;
}

}  // namespace edp_xfer

inline bool edp_tcp_send(const std::string& host, int port, const std::vector<uint8_t>& blob, std::string& err) {
    const edp_xfer::Sock s = edp_xfer::connect_local(host, port, err);
    if (s == edp_xfer::kBad) return false;
    const bool ok = edp_xfer::write_frame(s, blob, err);
    edp_xfer::close_sock(s);
    return ok;
}

inline bool edp_tcp_recv(const std::string& host, int port, std::vector<uint8_t>& blob, std::string& err) {
    const edp_xfer::Sock s = edp_xfer::connect_local(host, port, err);
    if (s == edp_xfer::kBad) return false;
    const bool ok = edp_xfer::read_frame(s, blob, err);
    edp_xfer::close_sock(s);
    return ok;
}

}  // namespace strata::q4lite
