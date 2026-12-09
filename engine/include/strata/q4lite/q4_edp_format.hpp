// include/strata/q4lite/q4_edp_format.hpp - the host bytes of a Qwen4-35B-A3B prefill-to-decode hand-off.
//
// No GPU. terminal/serve/edp_format.py packs the same layout; a change here has to change that file in the same commit.
// Little-endian. The snapshot is the state AFTER the prompt has been read and BEFORE the first answer token is fed:
// GDN recurrent state and conv history (every linear-attention layer), the attention K/V prefix of `pos` tokens,
// the indexer tail / dead key / pooled keys / block position, and the PLE conv history plus the last two token ids.
//
//   [0, 4)   magic "EDP1"
//   [4, 6)   version u16 = 1
//   [6, 8)   header_bytes u16 = 64
//   [8, 12)  model "Q4A3" (Qwen4-35B-A3B). Other models are refused.
//   [12, 16) flags u32 (bit 0: the exporter's KV pools were elastic; the bytes do not depend on it)
//   [16, 20) kv_format u32 (q4_attn.hpp AttnKvFormat: 0 fp16, 1 int8, 2 fp8, 3 k8v4, 4 q4_0)
//   [20, 24) n_layers u32
//   [24, 28) pos u32            tokens resident in the caches
//   [28, 32) max_ctx u32        exporter context cap (the importer may be larger; it must be >= pos)
//   [32, 36) first_token i32    sampled from the prompt logits, or -1 when none was sampled
//   [36, 40) ple_ctx0 i32
//   [40, 44) ple_ctx1 i32
//   [44, 48) n_sections u32
//   [48, 52) gdn_s_bytes u32    recurrent state of ONE GDN layer
//   [52, 56) gdn_hist_bytes u32 conv history of ONE GDN layer
//   [56, 60) ple_hist_bytes u32 PLE conv history (0 when the model has no PLE state)
//   [60, 64) reserved u32 = 0
//
// Each section, tightly packed after the header:
//   kind u16, layer i16, aux u16, pad u16 = 0, nbytes u32, payload[nbytes]
// Kinds: 1 GDN S, 2 GDN conv history, 3 attention KV pool (aux = pool index), 4 indexer tail,
//        5 indexer dead key, 6 indexer pooled keys (the live prefix), 7 indexer block position, 8 PLE history (layer -1),
//        9 SealKV aux (sink + ring + sealed_until; one per attention layer, only --kv seal4 or seal2),
//        10 Strix Halo fast-indexer blocks (live prefix), 11 their super-block envelopes.
// GDN S is fp32, or bf16 when the engine itself stores the recurrent state that way. The header's gdn_s_bytes is that size.
// Seal KV pools are still kind 3. Their byte count is per_cell * pos, which covers the sealed blocks (those end on a
// 16-token boundary that lags the resident position). Kind 9 is the fixed aux beside those pools.
// The last 4 bytes are the IEEE CRC-32 (the zlib polynomial) of every byte before them.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace strata::q4lite {

inline constexpr char kEdpMagic[4] = {'E', 'D', 'P', '1'};
inline constexpr char kEdpModel[4] = {'Q', '4', 'A', '3'};
inline constexpr uint16_t kEdpVersion = 1;
inline constexpr uint16_t kEdpHeaderBytes = 64;
inline constexpr uint32_t kEdpFlagElastic = 1u;

inline constexpr uint16_t kEdpGdnS = 1;
inline constexpr uint16_t kEdpGdnHist = 2;
inline constexpr uint16_t kEdpAttnKv = 3;
inline constexpr uint16_t kEdpIxTail = 4;
inline constexpr uint16_t kEdpIxDead = 5;
inline constexpr uint16_t kEdpIxPooled = 6;
inline constexpr uint16_t kEdpIxBlock = 7;
inline constexpr uint16_t kEdpPleHist = 8;
inline constexpr uint16_t kEdpSealAux = 9;
inline constexpr uint16_t kEdpIxI8 = 10;
inline constexpr uint16_t kEdpIxEnv = 11;

struct EdpInfo {
    uint32_t flags = 0;
    uint32_t kv_format = 0;
    uint32_t n_layers = 0;
    uint32_t pos = 0;
    uint32_t max_ctx = 0;
    int32_t first_token = -1;
    int32_t ple0 = 0;
    int32_t ple1 = 0;
    uint32_t n_sections = 0;
    uint32_t gdn_s_bytes = 0;
    uint32_t gdn_hist_bytes = 0;
    uint32_t ple_hist_bytes = 0;
};

struct EdpSpan {
    uint16_t kind = 0;
    int16_t layer = 0;
    uint16_t aux = 0;
    void* dev = nullptr;
    size_t bytes = 0;
};

inline uint32_t edp_crc32(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
}

inline void edp_put_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v));
    b.push_back(static_cast<uint8_t>(v >> 8));
}
inline void edp_put_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void edp_store_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v);
    p[1] = static_cast<uint8_t>(v >> 8);
}
inline void edp_store_u32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>(v >> (8 * i));
}
inline void edp_store_i32(uint8_t* p, int32_t v) { edp_store_u32(p, static_cast<uint32_t>(v)); }

inline uint16_t edp_load_u16(const uint8_t* p) { return static_cast<uint16_t>(p[0] | (p[1] << 8)); }
inline uint32_t edp_load_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
inline int32_t edp_load_i32(const uint8_t* p) { return static_cast<int32_t>(edp_load_u32(p)); }

// Reserve the 64-byte header. Sections are appended, then edp_finish writes the header and the CRC.
inline void edp_begin(std::vector<uint8_t>& buf) { buf.assign(kEdpHeaderBytes, 0); }

inline bool edp_add(std::vector<uint8_t>& buf, uint16_t kind, int16_t layer, uint16_t aux, const uint8_t* payload, uint32_t nbytes, std::string& err) {
    if (nbytes != 0 && payload == nullptr) { err = "edp: section payload is missing"; return false; }
    edp_put_u16(buf, kind);
    edp_put_u16(buf, static_cast<uint16_t>(layer));
    edp_put_u16(buf, aux);
    edp_put_u16(buf, 0);
    edp_put_u32(buf, nbytes);
    if (nbytes) buf.insert(buf.end(), payload, payload + nbytes);
    return true;
}

inline bool edp_finish(std::vector<uint8_t>& buf, const EdpInfo& info, std::string& err) {
    if (buf.size() < kEdpHeaderBytes) { err = "edp: blob has no header"; return false; }
    uint8_t* h = buf.data();
    std::memcpy(h, kEdpMagic, 4);
    edp_store_u16(h + 4, kEdpVersion);
    edp_store_u16(h + 6, kEdpHeaderBytes);
    std::memcpy(h + 8, kEdpModel, 4);
    edp_store_u32(h + 12, info.flags);
    edp_store_u32(h + 16, info.kv_format);
    edp_store_u32(h + 20, info.n_layers);
    edp_store_u32(h + 24, info.pos);
    edp_store_u32(h + 28, info.max_ctx);
    edp_store_i32(h + 32, info.first_token);
    edp_store_i32(h + 36, info.ple0);
    edp_store_i32(h + 40, info.ple1);
    edp_store_u32(h + 44, info.n_sections);
    edp_store_u32(h + 48, info.gdn_s_bytes);
    edp_store_u32(h + 52, info.gdn_hist_bytes);
    edp_store_u32(h + 56, info.ple_hist_bytes);
    edp_store_u32(h + 60, 0);
    const uint32_t crc = edp_crc32(buf.data(), buf.size());
    edp_put_u32(buf, crc);
    return true;
}

// Read the header and check the CRC. `body` is the first section byte; `end` is the CRC byte (not included).
inline bool edp_open(const uint8_t* data, size_t n, EdpInfo& info, size_t& body, size_t& end, std::string& err) {
    if (data == nullptr || n < kEdpHeaderBytes + 4) { err = "edp: blob is too short"; return false; }
    if (std::memcmp(data, kEdpMagic, 4) != 0) { err = "edp: bad magic"; return false; }
    if (edp_load_u16(data + 4) != kEdpVersion) { err = "edp: unsupported version"; return false; }
    if (edp_load_u16(data + 6) != kEdpHeaderBytes) { err = "edp: bad header size"; return false; }
    if (std::memcmp(data + 8, kEdpModel, 4) != 0) { err = "edp: blob is not Qwen4-35B-A3B"; return false; }
    if (edp_load_u32(data + 60) != 0) { err = "edp: reserved header field is not zero"; return false; }
    end = n - 4;
    const uint32_t got = edp_load_u32(data + end);
    const uint32_t want = edp_crc32(data, end);
    if (got != want) { err = "edp: CRC mismatch"; return false; }
    info.flags = edp_load_u32(data + 12);
    info.kv_format = edp_load_u32(data + 16);
    info.n_layers = edp_load_u32(data + 20);
    info.pos = edp_load_u32(data + 24);
    info.max_ctx = edp_load_u32(data + 28);
    info.first_token = edp_load_i32(data + 32);
    info.ple0 = edp_load_i32(data + 36);
    info.ple1 = edp_load_i32(data + 40);
    info.n_sections = edp_load_u32(data + 44);
    info.gdn_s_bytes = edp_load_u32(data + 48);
    info.gdn_hist_bytes = edp_load_u32(data + 52);
    info.ple_hist_bytes = edp_load_u32(data + 56);
    body = kEdpHeaderBytes;
    return true;
}

// Call `on` once per section. The payload pointer addresses the blob itself.
inline bool edp_walk(const uint8_t* data, size_t n, EdpInfo& info,
                     const std::function<bool(uint16_t, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&)>& on, std::string& err) {
    size_t body = 0, end = 0;
    if (!edp_open(data, n, info, body, end, err)) return false;
    size_t at = body;
    uint32_t seen = 0;
    while (at < end) {
        if (end - at < 12) { err = "edp: truncated section header"; return false; }
        const uint16_t kind = edp_load_u16(data + at);
        const int16_t layer = static_cast<int16_t>(edp_load_u16(data + at + 2));
        const uint16_t aux = edp_load_u16(data + at + 4);
        const uint16_t pad = edp_load_u16(data + at + 6);
        const uint32_t nbytes = edp_load_u32(data + at + 8);
        if (pad != 0) { err = "edp: section pad is not zero"; return false; }
        if (static_cast<size_t>(nbytes) > end - (at + 12)) { err = "edp: section overruns the blob"; return false; }
        const uint8_t* payload = data + at + 12;
        if (on && !on(kind, layer, aux, payload, nbytes, err)) return false;
        at += 12u + static_cast<size_t>(nbytes);
        ++seen;
    }
    if (at != end) { err = "edp: blob length does not match its sections"; return false; }
    if (seen != info.n_sections) { err = "edp: section count does not match the header"; return false; }
    return true;
}

}  // namespace strata::q4lite
