// include/basalt/program/edp_format.hpp - DeepSeek-V4.1-Flash (DS41) prefill-to-decode hand-off bytes.
//
// Same EDP1 envelope as Strata Qwen4 EDP (64-byte header + sections + CRC-32), model tag "DS41".
// terminal/serve/edp_format.py accepts this tag when model=DS41. Little-endian.
//
// Snapshot = state AFTER the prompt is in the caches and BEFORE the first answer token is fed.
// Prefill samples that token into first_token. Decode installs the blob, then feeds first_token.
//
// Header fields (same offsets as Q4A3):
//   model "DS41"; kv_format 0=fp16, 1=fp8 (deepseek41::cell_format);
//   gdn_s_bytes = running-state byte count; gdn_hist_bytes = KV layer count; ple_* unused (=0).
// Sections:
//   kind 1 layer -1: running state (head + device regions packed by running_copy_out)
//   kind 2 layer i:  one ConversationKv layer; payload =
//        i32 format, i64 cells, i64 page_size, u64 k_bytes, u64 v_bytes, then k bytes, then v bytes
// Optional, after the KV layers, and only when both workers were started with --spec >= 2
// (a blob without them is unchanged; version stays 1). Token ids cannot rebuild these rings:
//   kind 3 layer -1: DSpark meta (spec, geometry, this session's window, ring_pos)
//   kind 4 layer s:  DSpark stage s ring, fp16 [window_slots][latent]
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace basalt::program::edp {

inline constexpr char kMagic[4] = {'E', 'D', 'P', '1'};
inline constexpr char kModel[4] = {'D', 'S', '4', '1'};
inline constexpr uint16_t kVersion = 1;
inline constexpr uint16_t kHeaderBytes = 64;

inline constexpr uint16_t kRunning = 1;
inline constexpr uint16_t kKvLayer = 2;
inline constexpr int16_t kRunningLayer = -1;
// Optional DSpark drafter state. Geometry matches deepseek41 (kDsparkStages, kWindowSlots, kLatent).
inline constexpr uint16_t kDsparkMeta = 3;
inline constexpr uint16_t kDsparkRing = 4;
inline constexpr int16_t kDsparkMetaLayer = -1;
inline constexpr uint16_t kDsparkStages = 3;
inline constexpr uint16_t kDsparkWindowSlots = 136;
inline constexpr uint16_t kDsparkLatent = 512;
inline constexpr uint32_t kDsparkRingBytes =
    static_cast<uint32_t>(kDsparkWindowSlots) * static_cast<uint32_t>(kDsparkLatent) * 2u;
inline constexpr uint32_t kDsparkMetaHeadBytes = 20;

inline uint32_t dspark_meta_bytes(uint16_t window_slots) {
    return kDsparkMetaHeadBytes + static_cast<uint32_t>(window_slots) * 8u;
}

struct Info {
    uint32_t flags = 0;
    uint32_t kv_format = 0;
    uint32_t n_layers = 0;
    uint32_t pos = 0;
    uint32_t max_ctx = 0;
    int32_t first_token = -1;
    uint32_t n_sections = 0;
    uint32_t running_bytes = 0;
    uint32_t kv_layers = 0;
};

inline uint32_t crc32(const uint8_t* p, size_t n) {
    struct Tables {
        uint32_t t[8][256];
        Tables() {
            for (uint32_t i = 0; i < 256; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                t[0][i] = c;
            }
            for (uint32_t i = 0; i < 256; ++i)
                for (int s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xFFu];
        }
    };
    static const Tables tables;
    const auto& T = tables.t;
    uint32_t c = 0xFFFFFFFFu;
    while (n >= 8) {
        const uint32_t lo = c ^ (static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                                 (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24));
        c = T[7][lo & 0xFF] ^ T[6][(lo >> 8) & 0xFF] ^ T[5][(lo >> 16) & 0xFF] ^ T[4][lo >> 24] ^
            T[3][p[4]] ^ T[2][p[5]] ^ T[1][p[6]] ^ T[0][p[7]];
        p += 8;
        n -= 8;
    }
    while (n--) c = T[0][(c ^ *p++) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

inline void put_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v));
    b.push_back(static_cast<uint8_t>(v >> 8));
}
inline void put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void put_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void put_i32(std::vector<uint8_t>& b, int32_t v) { put_u32(b, static_cast<uint32_t>(v)); }
inline void put_i64(std::vector<uint8_t>& b, int64_t v) { put_u64(b, static_cast<uint64_t>(v)); }

inline void store_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}
inline void store_u32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
inline void store_i32(uint8_t* p, int32_t v) { store_u32(p, static_cast<uint32_t>(v)); }

inline uint16_t load_u16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
inline uint32_t load_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline int32_t load_i32(const uint8_t* p) { return static_cast<int32_t>(load_u32(p)); }
inline uint64_t load_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}
inline int64_t load_i64(const uint8_t* p) { return static_cast<int64_t>(load_u64(p)); }

inline void begin(std::vector<uint8_t>& buf) { buf.assign(kHeaderBytes, 0); }

inline bool add(std::vector<uint8_t>& buf, uint16_t kind, int16_t layer, uint16_t aux, const uint8_t* payload,
                uint32_t nbytes, std::string& err) {
    if (nbytes != 0 && payload == nullptr) {
        err = "edp: section payload is missing";
        return false;
    }
    put_u16(buf, kind);
    put_u16(buf, static_cast<uint16_t>(layer));
    put_u16(buf, aux);
    put_u16(buf, 0);
    put_u32(buf, nbytes);
    if (nbytes) buf.insert(buf.end(), payload, payload + nbytes);
    return true;
}

// Writes the header and the IEEE CRC-32 trailer (slicing-by-8; same value as zlib.crc32).
// `crc_ms_out`, when set, receives the CRC time in milliseconds.
inline bool finish(std::vector<uint8_t>& buf, const Info& info, std::string& err, double* crc_ms_out = nullptr) {
    if (buf.size() < kHeaderBytes) {
        err = "edp: blob has no header";
        return false;
    }
    uint8_t* h = buf.data();
    std::memcpy(h, kMagic, 4);
    store_u16(h + 4, kVersion);
    store_u16(h + 6, kHeaderBytes);
    std::memcpy(h + 8, kModel, 4);
    store_u32(h + 12, info.flags);
    store_u32(h + 16, info.kv_format);
    store_u32(h + 20, info.n_layers);
    store_u32(h + 24, info.pos);
    store_u32(h + 28, info.max_ctx);
    store_i32(h + 32, info.first_token);
    store_i32(h + 36, 0);  // ple0 unused
    store_i32(h + 40, 0);  // ple1 unused
    store_u32(h + 44, info.n_sections);
    store_u32(h + 48, info.running_bytes);
    store_u32(h + 52, info.kv_layers);
    store_u32(h + 56, 0);  // ple_hist unused
    store_u32(h + 60, 0);
    const auto t0 = std::chrono::steady_clock::now();
    put_u32(buf, crc32(buf.data(), buf.size()));
    if (crc_ms_out) {
        *crc_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return true;
}

struct Section {
    uint16_t kind = 0;
    int16_t layer = 0;
    uint16_t aux = 0;
    const uint8_t* payload = nullptr;
    uint32_t nbytes = 0;
};

// `check_crc` compares the trailer. A caller that already checked these bytes (or that will not trust
// a second pass) passes false. Import calls open once, so the default true path is the only CRC read.
inline bool open(const uint8_t* data, size_t n, Info& info, std::vector<Section>& sections, std::string& err,
                 bool check_crc = true, double* crc_ms_out = nullptr) {
    sections.clear();
    if (data == nullptr || n < static_cast<size_t>(kHeaderBytes) + 4) {
        err = "edp: blob is too short";
        return false;
    }
    if (std::memcmp(data, kMagic, 4) != 0) {
        err = "edp: bad magic";
        return false;
    }
    if (load_u16(data + 4) != kVersion) {
        err = "edp: unsupported version";
        return false;
    }
    if (load_u16(data + 6) != kHeaderBytes) {
        err = "edp: bad header size";
        return false;
    }
    if (std::memcmp(data + 8, kModel, 4) != 0) {
        err = "edp: blob is not DeepSeek-V4.1 (DS41)";
        return false;
    }
    info.flags = load_u32(data + 12);
    info.kv_format = load_u32(data + 16);
    info.n_layers = load_u32(data + 20);
    info.pos = load_u32(data + 24);
    info.max_ctx = load_u32(data + 28);
    info.first_token = load_i32(data + 32);
    info.n_sections = load_u32(data + 44);
    info.running_bytes = load_u32(data + 48);
    info.kv_layers = load_u32(data + 52);
    if (load_u32(data + 60) != 0) {
        err = "edp: reserved header field is not zero";
        return false;
    }
    const size_t end = n - 4;
    if (check_crc) {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t want = crc32(data, end);
        if (crc_ms_out) {
            *crc_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        if (load_u32(data + end) != want) {
            err = "edp: CRC mismatch";
            return false;
        }
    } else if (crc_ms_out) {
        *crc_ms_out = 0.0;
    }
    size_t at = kHeaderBytes;
    uint32_t seen = 0;
    while (at < end) {
        if (end - at < 12) {
            err = "edp: truncated section header";
            return false;
        }
        Section s;
        s.kind = load_u16(data + at);
        s.layer = static_cast<int16_t>(load_u16(data + at + 2));
        s.aux = load_u16(data + at + 4);
        const uint16_t pad = load_u16(data + at + 6);
        s.nbytes = load_u32(data + at + 8);
        if (pad != 0) {
            err = "edp: section pad is not zero";
            return false;
        }
        if (s.nbytes > end - (at + 12)) {
            err = "edp: section overruns the blob";
            return false;
        }
        s.payload = s.nbytes ? data + at + 12 : nullptr;
        sections.push_back(s);
        at += 12 + s.nbytes;
        ++seen;
    }
    if (at != end) {
        err = "edp: blob length does not match its sections";
        return false;
    }
    if (seen != info.n_sections) {
        err = "edp: section count does not match the header";
        return false;
    }
    return true;
}

}  // namespace basalt::program::edp
