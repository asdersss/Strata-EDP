// src/program/serve/edp_session.cpp - DeepSeek-V4.1 prefill/decode disaggregation serve loop.
#include "edp_session.hpp"
#include "batch_plan.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/program/edp_format.hpp"
#include "basalt/program/edp_xfer.hpp"
#include "basalt/protocol.hpp"

#include <algorithm>
#include <cstddef>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace basalt::program::serve {
namespace {

using Clock = std::chrono::steady_clock;

bool flatten_buf(const basalt::core::ConversationBuffer& b, std::vector<uint8_t>& out, std::string& err) {
    try {
        out.resize(b.size());
    } catch (const std::bad_alloc&) {
        err = "edp: not enough host RAM for a cache layer";
        return false;
    }
    if (b.empty()) return true;
    if (!b.read(out.data(), 0, b.size())) {
        err = "edp: reading a cache layer failed";
        return false;
    }
    return true;
}

bool inflate_buf(basalt::core::ConversationBuffer& b, const uint8_t* p, size_t n, std::string& err) {
    try {
        b.resize_for_overwrite(n);
    } catch (const std::bad_alloc&) {
        err = "edp: not enough host RAM to restore a cache layer";
        return false;
    }
    if (n == 0) return true;
    if (!b.visit(0, n, [&](uint8_t* d, size_t c, size_t at) {
            std::memcpy(d, p + at, c);
            return true;
        })) {
        err = "edp: writing a cache layer failed";
        return false;
    }
    return true;
}

bool export_blob(basalt::model::ModelSession& sess, int32_t first_token, uint32_t n_layers, uint32_t max_ctx,
                 uint32_t kv_format, int64_t pos, std::vector<uint8_t>& blob, std::string& err,
                 double* crc_ms_out = nullptr) {
    basalt::core::RunningState rs;
    if (const auto r = sess.running_state(pos, true, rs); !r.ok()) {
        err = r.message;
        return false;
    }
    std::vector<uint8_t> running(rs.bytes());
    if (!rs.head.empty()) std::memcpy(running.data(), rs.head.data(), rs.head.size());
    if (!basalt::core::running_copy_out(rs, running.data(), err)) return false;

    std::vector<basalt::core::ConversationKv> kv;
    if (const auto r = sess.save_cells(kv, pos); !r.ok()) {
        err = r.message;
        return false;
    }

    edp::begin(blob);
    edp::Info info;
    info.kv_format = kv_format;
    info.n_layers = n_layers;
    info.pos = static_cast<uint32_t>(pos);
    info.max_ctx = max_ctx;
    info.first_token = first_token;
    info.running_bytes = static_cast<uint32_t>(running.size());
    info.kv_layers = static_cast<uint32_t>(kv.size());
    uint32_t sections = 0;
    if (!edp::add(blob, edp::kRunning, edp::kRunningLayer, 0, running.data(),
                  static_cast<uint32_t>(running.size()), err))
        return false;
    ++sections;
    for (size_t i = 0; i < kv.size(); ++i) {
        std::vector<uint8_t> kbytes, vbytes;
        if (!flatten_buf(kv[i].k, kbytes, err) || !flatten_buf(kv[i].v, vbytes, err)) return false;
        std::vector<uint8_t> payload;
        edp::put_i32(payload, kv[i].format);
        edp::put_i64(payload, kv[i].cells);
        edp::put_i64(payload, kv[i].page_size);
        edp::put_u64(payload, kbytes.size());
        edp::put_u64(payload, vbytes.size());
        payload.insert(payload.end(), kbytes.begin(), kbytes.end());
        payload.insert(payload.end(), vbytes.begin(), vbytes.end());
        if (!edp::add(blob, edp::kKvLayer, static_cast<int16_t>(i), 0, payload.data(),
                      static_cast<uint32_t>(payload.size()), err))
            return false;
        ++sections;
    }
    if (sess.edp_has_drafter()) {
        if (const auto r = sess.edp_flush_drafter(pos); !r.ok()) {
            err = r.message;
            return false;
        }
        std::vector<uint8_t> meta;
        std::vector<std::vector<uint8_t>> rings;
        if (const auto r = sess.edp_export_drafter(pos, meta, rings); !r.ok()) {
            err = r.message;
            return false;
        }
        if (meta.empty() || rings.size() != edp::kDsparkStages) {
            err = "edp: --spec >= 2 needs DSpark rings in the hand-off";
            return false;
        }
        if (!edp::add(blob, edp::kDsparkMeta, edp::kDsparkMetaLayer, 0, meta.data(),
                      static_cast<uint32_t>(meta.size()), err))
            return false;
        ++sections;
        for (size_t s = 0; s < rings.size(); ++s) {
            if (!edp::add(blob, edp::kDsparkRing, static_cast<int16_t>(s), 0, rings[s].data(),
                          static_cast<uint32_t>(rings[s].size()), err))
                return false;
            ++sections;
        }
    }
    info.n_sections = sections;
    return edp::finish(blob, info, err, crc_ms_out);
}

bool import_blob(basalt::model::ModelSession& sess, const uint8_t* data, size_t n, uint32_t expect_kv,
                 uint32_t expect_layers, uint32_t max_ctx, int64_t& pos_out, int32_t& token_out,
                 std::string& err) {
    const auto t_import0 = Clock::now();
    edp::Info info;
    std::vector<edp::Section> sections;
    double crc_ms = 0.0;
    // One CRC pass only. There is no second walk that re-reads the trailer (unlike an older Qwen4 path).
    if (!edp::open(data, n, info, sections, err, true, &crc_ms)) return false;
    if (info.kv_format != expect_kv) {
        err = "edp: --kv does not match this hand-off";
        return false;
    }
    if (info.n_layers != expect_layers) {
        err = "edp: layer count does not match this hand-off";
        return false;
    }
    if (info.pos > max_ctx) {
        err = "edp: hand-off position exceeds this worker's --max-context";
        return false;
    }
    if (info.pos < 1) {
        err = "edp: hand-off has an empty prompt";
        return false;
    }
    const edp::Section* running = nullptr;
    const edp::Section* dspark_meta = nullptr;
    const edp::Section* dspark_rings[edp::kDsparkStages] = {};
    std::vector<basalt::core::ConversationKv> kv;
    kv.reserve(info.kv_layers);
    for (const edp::Section& s : sections) {
        if (s.kind == edp::kRunning) {
            if (running) {
                err = "edp: a second running-state section";
                return false;
            }
            running = &s;
            continue;
        }
        if (s.kind == edp::kDsparkMeta) {
            if (dspark_meta) {
                err = "edp: a second DSpark meta section";
                return false;
            }
            dspark_meta = &s;
            continue;
        }
        if (s.kind == edp::kDsparkRing) {
            if (s.layer < 0 || s.layer >= static_cast<int16_t>(edp::kDsparkStages)) {
                err = "edp: DSpark ring stage is out of range";
                return false;
            }
            if (dspark_rings[s.layer]) {
                err = "edp: a second DSpark ring for one stage";
                return false;
            }
            dspark_rings[s.layer] = &s;
            continue;
        }
        if (s.kind != edp::kKvLayer) {
            err = "edp: unknown section kind";
            return false;
        }
        if (s.nbytes < 36) {
            err = "edp: KV layer meta is too short";
            return false;
        }
        basalt::core::ConversationKv layer;
        layer.format = edp::load_i32(s.payload);
        layer.cells = edp::load_i64(s.payload + 4);
        layer.page_size = edp::load_i64(s.payload + 12);
        const uint64_t kb = edp::load_u64(s.payload + 20);
        const uint64_t vb = edp::load_u64(s.payload + 28);
        if (36ull + kb + vb != s.nbytes) {
            err = "edp: KV layer payload size does not match its meta";
            return false;
        }
        if (!inflate_buf(layer.k, s.payload + 36, static_cast<size_t>(kb), err)) return false;
        if (!inflate_buf(layer.v, s.payload + 36 + static_cast<size_t>(kb), static_cast<size_t>(vb), err))
            return false;
        kv.push_back(std::move(layer));
    }
    if (!running) {
        err = "edp: hand-off has no running state";
        return false;
    }
    if (kv.size() != info.kv_layers) {
        err = "edp: KV layer count does not match the header";
        return false;
    }
    if (running->nbytes != info.running_bytes) {
        err = "edp: running-state size does not match the header";
        return false;
    }

    const int64_t pos = static_cast<int64_t>(info.pos);
    if (const auto r = sess.restore_cells(kv, pos); !r.ok()) {
        err = r.message;
        return false;
    }
    basalt::core::RunningState rs;
    if (const auto r = sess.running_state(pos, false, rs); !r.ok()) {
        err = r.message;
        return false;
    }
    if (rs.bytes() != running->nbytes) {
        err = "edp: running-state layout does not match this worker";
        return false;
    }
    if (running->nbytes >= rs.head.size() && rs.head.size() > 0)
        std::memcpy(rs.head.data(), running->payload, rs.head.size());
    if (!basalt::core::running_copy_in(rs, running->payload, err)) return false;
    if (const auto r = sess.running_restored(pos, running->payload); !r.ok()) {
        err = r.message;
        return false;
    }
    bool have_drafter = dspark_meta != nullptr;
    for (uint16_t s = 0; s < edp::kDsparkStages; ++s) have_drafter = have_drafter || dspark_rings[s] != nullptr;
    if (sess.edp_has_drafter()) {
        if (!dspark_meta) {
            err = "edp: --spec >= 2 needs DSpark rings in the hand-off";
            return false;
        }
        const uint8_t* ring_ptr[edp::kDsparkStages] = {};
        uint32_t ring_n[edp::kDsparkStages] = {};
        for (uint16_t s = 0; s < edp::kDsparkStages; ++s) {
            if (!dspark_rings[s]) {
                err = "edp: DSpark hand-off is missing a stage ring";
                return false;
            }
            ring_ptr[s] = dspark_rings[s]->payload;
            ring_n[s] = dspark_rings[s]->nbytes;
        }
        if (const auto r = sess.edp_import_drafter(pos, dspark_meta->payload, dspark_meta->nbytes, ring_ptr, ring_n,
                                                   static_cast<int>(edp::kDsparkStages));
            !r.ok()) {
            err = r.message;
            return false;
        }
    } else if (have_drafter) {
        err = "edp: this worker was started with --spec 0 and cannot take DSpark rings";
        return false;
    }
    pos_out = pos;
    token_out = info.first_token;
    const double import_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_import0).count();
    basalt::log::info("basalt", "EDP imported %zu bytes at position %lld in %.1f ms (crc %.1f ms)", n,
                      (long long) pos, import_ms, crc_ms);
    return true;
}

bool read_line(std::string& line) {
    line.clear();
    int c;
    while ((c = std::fgetc(stdin)) != EOF) {
        if (c == '\n') return true;
        if (c != '\r') line.push_back(static_cast<char>(c));
    }
    return !line.empty();
}

struct GenReq {
    int max_new = 0;
    std::vector<int32_t> ids;
    std::string edp_host;
    int edp_port = 0;
    bool has_edp_push = false;
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    uint64_t seed = 0;
    bool force_cold = false;  // resume=0: read this prompt from token 0 even when a prefix is held
};

bool parse_gen(const std::string& line, GenReq& r, std::string& err) {
    // "GEN <max_new> [k=v ...] <ids>" — same shape as Strata Qwen4 EDP.
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") {
        err = "expected: GEN <max_new> [key=value ...] <ids>";
        return false;
    }
    r = GenReq{};
    char* e = nullptr;
    const long mn = std::strtol(w[1].c_str(), &e, 10);
    if (*e || mn < 1) {
        err = "GEN needs max_new >= 1";
        return false;
    }
    r.max_new = static_cast<int>(mn);
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + w[k];
            return false;
        }
        const std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        if (key == "edp_push") {
            const size_t colon = val.rfind(':');
            char* ee = nullptr;
            const long port = colon == std::string::npos ? 0 : std::strtol(val.c_str() + colon + 1, &ee, 10);
            if (colon == 0 || colon == std::string::npos || !ee || *ee || port <= 0 || port > 65535) {
                err = "edp_push needs host:port";
                return false;
            }
            r.edp_host = val.substr(0, colon);
            r.edp_port = static_cast<int>(port);
            r.has_edp_push = true;
        } else if (key == "temperature") {
            r.temperature = static_cast<float>(std::strtod(val.c_str(), nullptr));
        } else if (key == "top_k") {
            r.top_k = static_cast<int>(std::strtol(val.c_str(), nullptr, 10));
        } else if (key == "top_p") {
            r.top_p = static_cast<float>(std::strtod(val.c_str(), nullptr));
        } else if (key == "seed") {
            r.seed = static_cast<uint64_t>(std::strtoull(val.c_str(), nullptr, 10));
        } else if (key == "resume") {
            r.force_cold = val == "0";
        }
        // ignore other sampling keys the Qwen router may send
    }
    const std::string& ids = w.back();
    size_t p = 0;
    while (p < ids.size()) {
        char* ee = nullptr;
        const long v = std::strtol(ids.c_str() + p, &ee, 10);
        if (ee == ids.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    if (r.ids.empty()) {
        err = "empty prompt";
        return false;
    }
    return true;
}

bool parse_bgen(const std::string& line, int& slot, GenReq& r, std::string& err) {
    // "BGEN <slot> <max_new> [k=v ...] <ids>" — ids are prompt + the hand-off first token.
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 4 || w[0] != "BGEN") {
        err = "expected: BGEN <slot> <max_new> [key=value ...] <ids>";
        return false;
    }
    char* e = nullptr;
    const long sl = std::strtol(w[1].c_str(), &e, 10);
    if (*e || sl < 0) {
        err = "BGEN needs a slot index";
        return false;
    }
    slot = static_cast<int>(sl);
    std::string gen = "GEN";
    for (size_t k = 2; k < w.size(); ++k) {
        gen.push_back(' ');
        gen += w[k];
    }
    return parse_gen(gen, r, err);
}

constexpr int64_t kPrefixEvery = 2048;
constexpr int kPrefixKeep = 32;

struct PrefixSnap {
    int64_t pos = 0;
    std::vector<int32_t> ids;
    std::vector<uint8_t> running;
    std::vector<uint8_t> drafter_meta;
    std::vector<std::vector<uint8_t>> drafter_rings;
};

struct PrefixCache {
    std::vector<PrefixSnap> snaps;

    void clear() { snaps.clear(); }

    size_t bytes() const {
        size_t n = 0;
        for (const PrefixSnap& s : snaps) {
            n += s.running.size() + s.drafter_meta.size() + s.ids.size() * sizeof(int32_t);
            for (const auto& ring : s.drafter_rings) n += ring.size();
        }
        return n;
    }

    void drop_after(int64_t pos) {
        snaps.erase(std::remove_if(snaps.begin(), snaps.end(),
                                   [pos](const PrefixSnap& s) { return s.pos > pos; }),
                    snaps.end());
    }

    const PrefixSnap* find(int64_t pos) const {
        for (const PrefixSnap& s : snaps)
            if (s.pos == pos) return &s;
        return nullptr;
    }

    // Longest saved body position that is an exact prefix of `ids` and still inside this prompt's body.
    int64_t best(const std::vector<int32_t>& ids) const {
        if (ids.size() < 2) return 0;
        const int64_t body = static_cast<int64_t>(ids.size() - 1);
        int64_t hit = 0;
        for (const PrefixSnap& s : snaps) {
            if (s.pos <= hit || s.pos > body || static_cast<int64_t>(s.ids.size()) != s.pos) continue;
            bool same = true;
            for (int64_t i = 0; i < s.pos; ++i) {
                if (s.ids[static_cast<size_t>(i)] != ids[static_cast<size_t>(i)]) {
                    same = false;
                    break;
                }
            }
            if (same) hit = s.pos;
        }
        return hit;
    }
};

bool save_prefix(basalt::model::ModelSession& sess, PrefixCache& cache, const std::vector<int32_t>& ids,
                 int64_t pos, std::string& err) {
    if (pos <= 0 || pos > static_cast<int64_t>(ids.size())) {
        err = "edp prefix: checkpoint position is outside the prompt";
        return false;
    }
    basalt::core::RunningState rs;
    if (const auto r = sess.running_state(pos, true, rs); !r.ok()) {
        err = r.message;
        return false;
    }
    PrefixSnap snap;
    snap.pos = pos;
    snap.ids.assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(pos));
    snap.running.resize(rs.bytes());
    if (!rs.head.empty()) std::memcpy(snap.running.data(), rs.head.data(), rs.head.size());
    if (!basalt::core::running_copy_out(rs, snap.running.data(), err)) return false;
    if (sess.edp_has_drafter()) {
        if (const auto r = sess.edp_export_drafter(pos, snap.drafter_meta, snap.drafter_rings); !r.ok()) {
            err = r.message;
            return false;
        }
        if (snap.drafter_meta.empty() || snap.drafter_rings.empty()) {
            err = "edp prefix: DSpark rings were empty at the checkpoint";
            return false;
        }
    }
    cache.snaps.erase(std::remove_if(cache.snaps.begin(), cache.snaps.end(),
                                     [pos](const PrefixSnap& s) { return s.pos == pos; }),
                      cache.snaps.end());
    cache.snaps.push_back(std::move(snap));
    if (static_cast<int>(cache.snaps.size()) > kPrefixKeep) {
        auto oldest = cache.snaps.begin();
        for (auto it = cache.snaps.begin(); it != cache.snaps.end(); ++it)
            if (it->pos < oldest->pos) oldest = it;
        cache.snaps.erase(oldest);
    }
    return true;
}

bool restore_prefix(basalt::model::ModelSession& sess, const PrefixSnap& snap, std::string& err) {
    sess.kv_trim(snap.pos);
    basalt::core::RunningState rs;
    if (const auto r = sess.running_state(snap.pos, false, rs); !r.ok()) {
        err = r.message;
        return false;
    }
    if (rs.bytes() != snap.running.size()) {
        err = "edp prefix: checkpoint running state has the wrong size";
        return false;
    }
    if (!rs.head.empty()) std::memcpy(rs.head.data(), snap.running.data(), rs.head.size());
    if (!basalt::core::running_copy_in(rs, snap.running.data(), err)) return false;
    if (const auto r = sess.running_restored(snap.pos, snap.running.data()); !r.ok()) {
        err = r.message;
        return false;
    }
    if (sess.edp_has_drafter()) {
        if (snap.drafter_rings.empty()) {
            err = "edp prefix: checkpoint has no DSpark rings";
            return false;
        }
        std::vector<const uint8_t*> ptrs(snap.drafter_rings.size());
        std::vector<uint32_t> nbytes(snap.drafter_rings.size());
        for (size_t i = 0; i < snap.drafter_rings.size(); ++i) {
            ptrs[i] = snap.drafter_rings[i].data();
            nbytes[i] = static_cast<uint32_t>(snap.drafter_rings[i].size());
        }
        if (const auto r = sess.edp_import_drafter(snap.pos, snap.drafter_meta.data(),
                                                   static_cast<uint32_t>(snap.drafter_meta.size()), ptrs.data(),
                                                   nbytes.data(), static_cast<int>(ptrs.size()));
            !r.ok()) {
            err = r.message;
            return false;
        }
    }
    if (const auto r = sess.set_history(snap.ids.data(), snap.pos); !r.ok()) {
        err = r.message;
        return false;
    }
    return true;
}

bool prefill_body(basalt::model::ModelSession& sess, const std::vector<int32_t>& ids, int64_t& pos,
                  std::string& err, int64_t start = 0, PrefixCache* cache = nullptr) {
    if (ids.empty()) {
        err = "empty prompt";
        return false;
    }
    const size_t n_pre = ids.size() - 1;
    if (start < 0 || start > static_cast<int64_t>(n_pre)) {
        err = "edp prefix: resume position is outside the prompt body";
        return false;
    }
    pos = start;
    if (n_pre == 0 || start == static_cast<int64_t>(n_pre)) return true;
    // Flag off: one body read from 0, same request shape as before this cache.
    if (cache == nullptr) {
        if (start != 0) {
            err = "edp prefix: a cold read starts at token 0";
            return false;
        }
        basalt::model::PrefillRequest pr;
        pr.tokens = ids.data();
        pr.n_tokens = static_cast<int>(n_pre);
        pr.pos = 0;
        pr.rows_after = 0;
        pr.total_tokens = static_cast<int>(ids.size());
        const auto r = sess.prefill_chunk(pr);
        if (!r.ok()) {
            err = r.message;
            return false;
        }
        pos = static_cast<int64_t>(n_pre);
        return true;
    }
    while (pos < static_cast<int64_t>(n_pre)) {
        int64_t next = ((pos / kPrefixEvery) + 1) * kPrefixEvery;
        if (next > static_cast<int64_t>(n_pre)) next = static_cast<int64_t>(n_pre);
        basalt::model::PrefillRequest pr;
        pr.tokens = ids.data() + pos;
        pr.n_tokens = static_cast<int>(next - pos);
        pr.pos = pos;
        pr.more = next < static_cast<int64_t>(n_pre);
        pr.rows_after = pr.more ? static_cast<int64_t>(n_pre) - next : 0;
        pr.total_tokens = static_cast<int>(ids.size());
        const auto r = sess.prefill_chunk(pr);
        if (!r.ok()) {
            err = r.message;
            return false;
        }
        pos = next;
        std::string save_err;
        if (!save_prefix(sess, *cache, ids, pos, save_err))
            basalt::log::info("basalt", "EDP prefix checkpoint at %lld skipped: %s", (long long) pos,
                              save_err.c_str());
    }
    return true;
}

bool sample_last(basalt::model::ModelSession& sess, const std::vector<int32_t>& ids, int64_t pos,
                 const basalt::kernels::SamplerParams* sampling, int32_t& first_token, std::string& err) {
    const size_t n_pre = ids.size() - 1;
    basalt::model::DecodeRequest dr;
    dr.tokens = ids.data() + n_pre;
    dr.n_tokens = 1;
    dr.pos = pos;
    dr.next_token = &first_token;
    dr.sampling = sampling;
    const auto r = sess.decode_window(dr);
    if (!r.ok()) {
        err = r.message;
        return false;
    }
    return true;
}

bool prefill_prompt(basalt::model::ModelSession& sess, const std::vector<int32_t>& ids,
                    const basalt::kernels::SamplerParams* sampling, int32_t& first_token, int64_t& pos,
                    double& prompt_ms, std::string& err, int64_t start = 0, PrefixCache* cache = nullptr) {
    if (ids.empty()) {
        err = "empty prompt";
        return false;
    }
    const auto t0 = Clock::now();
    if (!prefill_body(sess, ids, pos, err, start, cache)) return false;
    if (pos > 0) {
        basalt::protocol::emit("PP %lld %lld %.0f %.1f\n", (long long) pos, (long long) ids.size(),
                               std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), 0.0);
    }
    if (!sample_last(sess, ids, pos, sampling, first_token, err)) return false;
    ++pos;
    prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    basalt::protocol::emit("PP %lld %lld %.0f %.1f\n", (long long) pos, (long long) ids.size(), prompt_ms,
                           prompt_ms > 0 ? 1000.0 * (double) ids.size() / prompt_ms : 0.0);
    return true;
}

constexpr int kPrefillPackTokens = 8192;

std::vector<std::vector<int>> pack_prompt_groups(const std::vector<int>& prompt_tokens, int cap, int token_budget) {
    std::vector<std::vector<int>> groups;
    const int n = static_cast<int>(prompt_tokens.size());
    std::vector<char> done(static_cast<size_t>(n), 0);
    while (true) {
        std::vector<int> group;
        int tokens = 0;
        for (int i = 0; i < n && static_cast<int>(group.size()) < cap; ++i) {
            if (done[static_cast<size_t>(i)]) continue;
            const int body = prompt_tokens[static_cast<size_t>(i)] > 0 ? prompt_tokens[static_cast<size_t>(i)] - 1 : 0;
            const int cost = std::max(1, body);
            if (!group.empty() && tokens + cost > token_budget) break;
            done[static_cast<size_t>(i)] = 1;
            group.push_back(i);
            tokens += cost;
            if (cost > token_budget) break;
        }
        if (group.empty()) break;
        groups.push_back(std::move(group));
        if (cap <= 1) continue;
    }
    return groups;
}

bool prefill_bodies_serial(std::vector<basalt::model::ModelSession*>& sessions, const std::vector<GenReq>& qs,
                           std::vector<int64_t>& pos, std::string& err) {
    for (int i = 0; i < static_cast<int>(qs.size()); ++i) {
        sessions[static_cast<size_t>(i)]->kv_trim(0);
        if (!prefill_body(*sessions[static_cast<size_t>(i)], qs[static_cast<size_t>(i)].ids, pos[static_cast<size_t>(i)],
                          err))
            return false;
    }
    return true;
}

/// Packed bodies for one token-bounded group. On a refusal or a pack failure the same sessions read one at a time.
bool prefill_bodies_group(std::vector<basalt::model::ModelSession*>& sessions, const std::vector<GenReq>& qs,
                          const std::vector<int>& which, std::vector<int64_t>& pos, std::string& err) {
    const int g = static_cast<int>(which.size());
    if (g == 1) {
        const int i = which[0];
        sessions[static_cast<size_t>(i)]->kv_trim(0);
        return prefill_body(*sessions[static_cast<size_t>(i)], qs[static_cast<size_t>(i)].ids, pos[static_cast<size_t>(i)],
                            err);
    }
    std::vector<basalt::model::ModelSession*> group_s(static_cast<size_t>(g));
    std::vector<const int32_t*> body(static_cast<size_t>(g));
    std::vector<int> body_n(static_cast<size_t>(g));
    for (int k = 0; k < g; ++k) {
        const int i = which[static_cast<size_t>(k)];
        const auto& ids = qs[static_cast<size_t>(i)].ids;
        sessions[static_cast<size_t>(i)]->kv_trim(0);
        group_s[static_cast<size_t>(k)] = sessions[static_cast<size_t>(i)];
        body[static_cast<size_t>(k)] = ids.data();
        body_n[static_cast<size_t>(k)] = static_cast<int>(ids.size() > 0 ? ids.size() - 1 : 0);
        pos[static_cast<size_t>(i)] = static_cast<int64_t>(body_n[static_cast<size_t>(k)]);
    }
        const auto packed = sessions[static_cast<size_t>(which[0])]->prefill_bodies_batch(
            group_s.data(), body.data(), body_n.data(), g, kPrefillPackTokens);
    if (packed.ok()) return true;
    basalt::log::info("basalt", "EDP packed prefill fell back to one prompt at a time: %s", packed.message.c_str());
    for (int k = 0; k < g; ++k) {
        const int i = which[static_cast<size_t>(k)];
        sessions[static_cast<size_t>(i)]->kv_trim(0);
        if (!prefill_body(*sessions[static_cast<size_t>(i)], qs[static_cast<size_t>(i)].ids, pos[static_cast<size_t>(i)],
                          err))
            return false;
    }
    return true;
}

/// Several prompts: packed bodies in token-bounded groups, then one decode_batch for the first answer tokens.
/// Off or a single prompt stays the serial body path.
bool prefill_prompts_batch(std::vector<basalt::model::ModelSession*>& sessions, const std::vector<GenReq>& qs,
                           const std::vector<basalt::kernels::SamplerParams>& sampling, std::vector<int32_t>& first,
                           std::vector<int64_t>& pos, double& prompt_ms, std::string& err) {
    const int n = static_cast<int>(qs.size());
    if (n < 1 || static_cast<int>(sessions.size()) < n || static_cast<int>(sampling.size()) < n) {
        err = "edp batch: session count does not match the prompts";
        return false;
    }
    first.assign(static_cast<size_t>(n), -1);
    pos.assign(static_cast<size_t>(n), 0);
    const auto t0 = Clock::now();
    if (n == 1) {
        if (!prefill_bodies_serial(sessions, qs, pos, err)) return false;
    } else {
        std::vector<int> lens(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) lens[static_cast<size_t>(i)] = static_cast<int>(qs[static_cast<size_t>(i)].ids.size());
        const auto groups = pack_prompt_groups(lens, n, kPrefillPackTokens);
        basalt::log::info("basalt", "EDP prefill batch %d: packed prompt bodies in %zu group(s)", n, groups.size());
        for (const auto& group : groups) {
            if (!prefill_bodies_group(sessions, qs, group, pos, err)) return false;
        }
    }
    std::vector<basalt::model::DecodeRequest> reqs(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const auto& ids = qs[static_cast<size_t>(i)].ids;
        reqs[static_cast<size_t>(i)].tokens = ids.data() + (ids.size() - 1);
        reqs[static_cast<size_t>(i)].n_tokens = 1;
        reqs[static_cast<size_t>(i)].pos = pos[static_cast<size_t>(i)];
        reqs[static_cast<size_t>(i)].next_token = &first[static_cast<size_t>(i)];
        reqs[static_cast<size_t>(i)].sampling = &sampling[static_cast<size_t>(i)];
    }
    const auto r = sessions[0]->decode_batch(sessions.data(), reqs.data(), n);
    if (!r.ok()) {
        err = r.message;
        return false;
    }
    for (int i = 0; i < n; ++i) ++pos[static_cast<size_t>(i)];
    prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    size_t tok = 0;
    for (const GenReq& q : qs) tok += q.ids.size();
    // Do not emit PP on the protocol pipe: edp_router groups a batch reply by EITEM, and a
    // leading PP line is counted as an extra prompt. Solo GEN still prints PP as before.
    basalt::log::info("basalt", "EDP prefill batch %d: %zu tokens in %.0f ms (%.1f tok/s)", n, tok, prompt_ms,
                      prompt_ms > 0 ? 1000.0 * (double) tok / prompt_ms : 0.0);
    return true;
}

bool token_is_stop(int32_t tok, const std::vector<int64_t>& stop) {
    for (int64_t s : stop)
        if (s == tok) return true;
    return false;
}

int accepted_drafts(const int32_t* window, const int32_t* rows, int T, int tree_acc) {
    if (tree_acc >= 0) return tree_acc;
    int a = 0;
    while (a < T - 1 && window[a + 1] == rows[a]) ++a;
    return a;
}

/// Feed `cur` (not yet in the cache) and, when the session drafts, verify a window of drafts after it.
/// `rows_out[0..a]` are the picks after the accepted prefix; `a` is the accepted draft count.
bool verify_from(basalt::model::ModelSession& sess, int32_t cur, int64_t pos,
                 const basalt::kernels::SamplerParams& sampling, int32_t* rows_out, int& accepted, int64_t& pos_out,
                 std::string& err) {
    const int cap = std::max(1, sess.max_window());
    int n_draft = 0;
    std::vector<int32_t> window(static_cast<size_t>(cap), 0);
    std::vector<int32_t> drafts(static_cast<size_t>(cap), 0);
    std::vector<float> conf(static_cast<size_t>(cap), 0.0f);
    window[0] = cur;
    if (cap > 1) {
        basalt::model::Result dres = sess.draft_begin(cur, pos, cap - 1);
        if (dres.ok()) dres = sess.draft_end(drafts.data(), conf.data(), cap - 1, n_draft, {});
        if (!dres.ok() && dres.status != basalt::model::Status::NotImplemented) {
            err = dres.message;
            return false;
        }
        if (!dres.ok()) n_draft = 0;
        for (int i = 0; i < n_draft; ++i) window[static_cast<size_t>(i + 1)] = drafts[static_cast<size_t>(i)];
    }
    const int T = 1 + n_draft;
    basalt::model::DecodeRequest dr;
    dr.tokens = window.data();
    dr.n_tokens = T;
    dr.pos = pos;
    dr.sampling = &sampling;
    int32_t one = -1;
    int tree_acc = -1;
    if (T > 1) {
        dr.row_tokens = rows_out;
        dr.tree_accepted = &tree_acc;
    } else {
        dr.next_token = &one;
    }
    const auto r = sess.decode_window(dr);
    if (!r.ok()) {
        err = r.message;
        return false;
    }
    if (T == 1) rows_out[0] = one;
    accepted = accepted_drafts(window.data(), rows_out, T, tree_acc);
    pos_out = pos + accepted + 1;
    return true;
}

bool decode_continue(basalt::model::ModelSession& sess, const std::vector<int32_t>& prompt_and_first,
                     int start, int max_new, const std::vector<int64_t>& stop, const basalt::kernels::SamplerParams& sampling,
                     int& made, const char*& finish, double& decode_ms, std::string& err) {
    // Prefill already printed the first answer token. GEN is prompt + that token with max_new = original-1.
    // Feed the first token without printing it, then emit up to max_new further tokens.
    made = 0;
    finish = "length";
    if (max_new < 1) {
        decode_ms = 0;
        return true;
    }
    const auto t0 = Clock::now();
    int64_t pos = start;
    int32_t cur = prompt_and_first[static_cast<size_t>(start)];
    {
        basalt::model::DecodeRequest dr;
        dr.tokens = &cur;
        dr.n_tokens = 1;
        dr.pos = pos;
        int32_t out = -1;
        dr.next_token = &out;
        dr.sampling = &sampling;
        const auto r = sess.decode_window(dr);
        if (!r.ok()) {
            err = r.message;
            return false;
        }
        ++pos;
        cur = out;
    }
    const int cap = std::max(1, sess.max_window());
    std::vector<int32_t> rows(static_cast<size_t>(std::max(cap, 1)), -1);
    while (made < max_new) {
        basalt::protocol::emit("T %d\n", cur);
        ++made;
        if (token_is_stop(cur, stop)) {
            finish = "stop";
            decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return true;
        }
        if (made >= max_new) break;
        int accepted = 0;
        int64_t next_pos = pos;
        if (!verify_from(sess, cur, pos, sampling, rows.data(), accepted, next_pos, err)) return false;
        pos = next_pos;
        bool done = false;
        for (int i = 0; i < accepted; ++i) {
            cur = rows[static_cast<size_t>(i)];
            basalt::protocol::emit("T %d\n", cur);
            ++made;
            if (token_is_stop(cur, stop)) {
                finish = "stop";
                done = true;
                break;
            }
            if (made >= max_new) {
                done = true;
                break;
            }
        }
        if (done) {
            decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return true;
        }
        cur = rows[static_cast<size_t>(accepted)];
    }
    decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return true;
}

struct DecodeSlot {
    basalt::model::ModelSession* sess = nullptr;
    bool held = false;     // imported a snapshot (may still need ARM)
    bool armed = false;    // history set; ready for GEN / BGEN
    int64_t pos = 0;
    int32_t token = -1;
    std::vector<int32_t> ids;
    // Active decode fields (continuous pump / closed EBATCH_DECODE):
    bool active = false;
    bool fed = false;      // hand-off first token already fed without a BT
    int limit = 0;
    int made = 0;
    int64_t dec_pos = 0;
    int32_t cur = -1;
    const char* finish = "length";
    double decode_ms = 0;
    Clock::time_point started{};
    basalt::kernels::SamplerParams sampling{};
};

void clear_decode_slot(DecodeSlot& s) {
    if (s.sess) s.sess->kv_trim(0);
    s.held = false;
    s.armed = false;
    s.pos = 0;
    s.token = -1;
    s.ids.clear();
    s.active = false;
    s.fed = false;
    s.limit = 0;
    s.made = 0;
    s.dec_pos = 0;
    s.cur = -1;
    s.finish = "length";
    s.decode_ms = 0;
    s.started = {};
}

bool slot_is_free(const DecodeSlot& s) { return !s.held && !s.armed && !s.active; }

bool ids_match_handoff(const DecodeSlot& ds, const std::vector<int32_t>& ids) {
    if (!ds.armed || ds.pos < 1) return false;
    if (static_cast<int64_t>(ids.size()) != ds.pos + 1) return false;
    if (ids[static_cast<size_t>(ds.pos)] != ds.token) return false;
    if (static_cast<int64_t>(ds.ids.size()) != ds.pos) return false;
    for (int64_t j = 0; j < ds.pos; ++j) {
        if (ids[static_cast<size_t>(j)] != ds.ids[static_cast<size_t>(j)]) return false;
    }
    return true;
}

basalt::kernels::SamplerParams sampling_of(const GenReq& q) {
    basalt::kernels::SamplerParams sampling;
    sampling.greedy = q.temperature <= 0.0f;
    sampling.temperature = sampling.greedy ? 0.0f : q.temperature;
    sampling.top_k = q.top_k > 0 ? q.top_k : 20;
    sampling.top_p = q.top_p;
    sampling.seed = q.seed;
    sampling.draw_drafts = false;
    return sampling;
}

bool prompt_ids_ok(const GenReq& q, int64_t max_context, int64_t vocab, std::string& why) {
    if (q.has_edp_push) {
        why = "edp_push: start this engine with --edp-role prefill";
        return false;
    }
    if (q.ids.empty()) {
        why = "empty prompt";
        return false;
    }
    if (static_cast<int64_t>(q.ids.size()) >= max_context) {
        why = "prompt exceeds context";
        return false;
    }
    for (int32_t t : q.ids) {
        if (t < 0 || t >= vocab) {
            why = "token id out of range";
            return false;
        }
    }
    return true;
}

bool decode_batch_slots(std::vector<DecodeSlot>& slots, const std::vector<int>& which, std::string& err) {
    if (which.empty()) return true;
    std::vector<basalt::model::ModelSession*> peers(which.size());
    std::vector<basalt::model::DecodeRequest> reqs(which.size());
    std::vector<int32_t> outs(which.size(), -1);
    for (size_t j = 0; j < which.size(); ++j) {
        DecodeSlot& sl = slots[static_cast<size_t>(which[j])];
        peers[j] = sl.sess;
        reqs[j].tokens = &sl.cur;
        reqs[j].n_tokens = 1;
        reqs[j].pos = sl.dec_pos;
        reqs[j].next_token = &outs[j];
        reqs[j].sampling = &sl.sampling;
    }
    const auto r = peers[0]->decode_batch(peers.data(), reqs.data(), static_cast<int>(which.size()));
    if (!r.ok()) {
        err = r.message;
        return false;
    }
    for (size_t j = 0; j < which.size(); ++j) {
        DecodeSlot& sl = slots[static_cast<size_t>(which[j])];
        ++sl.dec_pos;
        sl.cur = outs[j];
    }
    return true;
}

/// After `cur` has been emitted, draft and verify. Extra accepted tokens (not the bonus pick) land in `extra`.
bool spec_advance_slots(std::vector<DecodeSlot>& slots, const std::vector<int>& which,
                        std::vector<std::vector<int32_t>>& extra, std::string& err) {
    extra.assign(which.size(), {});
    if (which.empty()) return true;
    const int cap = std::max(1, slots[static_cast<size_t>(which[0])].sess->max_window());
    if (cap <= 1) return decode_batch_slots(slots, which, err);

    const int n = static_cast<int>(which.size());
    std::vector<basalt::model::ModelSession*> peers(static_cast<size_t>(n));
    std::vector<int32_t> anchors(static_cast<size_t>(n));
    std::vector<int64_t> dpos(static_cast<size_t>(n));
    std::vector<int> dn(static_cast<size_t>(n), cap - 1);
    for (int j = 0; j < n; ++j) {
        DecodeSlot& sl = slots[static_cast<size_t>(which[static_cast<size_t>(j)])];
        peers[static_cast<size_t>(j)] = sl.sess;
        anchors[static_cast<size_t>(j)] = sl.cur;
        dpos[static_cast<size_t>(j)] = sl.dec_pos;
    }
    const auto dres = peers[0]->draft_batch(peers.data(), anchors.data(), dpos.data(), dn.data(), n);
    if (!dres.ok() && dres.status != basalt::model::Status::NotImplemented) {
        err = dres.message;
        return false;
    }
    const bool drafted = dres.ok();
    std::vector<std::vector<int32_t>> windows(static_cast<size_t>(n));
    std::vector<std::vector<int32_t>> rows(static_cast<size_t>(n));
    std::vector<int> n_draft(static_cast<size_t>(n), 0);
    std::vector<int> tree_acc(static_cast<size_t>(n), -1);
    std::vector<basalt::model::DecodeRequest> reqs(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        DecodeSlot& sl = slots[static_cast<size_t>(which[static_cast<size_t>(j)])];
        windows[static_cast<size_t>(j)].assign(static_cast<size_t>(cap), 0);
        rows[static_cast<size_t>(j)].assign(static_cast<size_t>(cap), -1);
        windows[static_cast<size_t>(j)][0] = sl.cur;
        if (drafted) {
            std::vector<float> conf(static_cast<size_t>(cap), 0.0f);
            int got = 0;
            const auto eres = sl.sess->draft_end(windows[static_cast<size_t>(j)].data() + 1, conf.data(), cap - 1, got, {});
            if (!eres.ok()) {
                err = eres.message;
                return false;
            }
            n_draft[static_cast<size_t>(j)] = got;
        }
        const int T = 1 + n_draft[static_cast<size_t>(j)];
        reqs[static_cast<size_t>(j)].tokens = windows[static_cast<size_t>(j)].data();
        reqs[static_cast<size_t>(j)].n_tokens = T;
        reqs[static_cast<size_t>(j)].pos = sl.dec_pos;
        reqs[static_cast<size_t>(j)].sampling = &sl.sampling;
        if (T > 1) {
            reqs[static_cast<size_t>(j)].row_tokens = rows[static_cast<size_t>(j)].data();
            reqs[static_cast<size_t>(j)].tree_accepted = &tree_acc[static_cast<size_t>(j)];
        } else {
            reqs[static_cast<size_t>(j)].next_token = rows[static_cast<size_t>(j)].data();
        }
    }
    // One decode_batch accepts at most batch_rows() rows. A --spec 6 window is up to 6 rows, so 11 live
    // slots are already 66 rows and the model refuses the call. Pack the windows the same way a normal
    // batch round does: each group stays within that row cap. A lone window still runs as decode_window.
    const int row_cap = peers[0]->batch_capacity();
    std::vector<int> window_rows(static_cast<size_t>(n), 1);
    for (int j = 0; j < n; ++j) window_rows[static_cast<size_t>(j)] = reqs[static_cast<size_t>(j)].n_tokens;
    std::vector<std::vector<size_t>> groups;
    if (row_cap <= 0) {
        for (int j = 0; j < n; ++j) groups.push_back({static_cast<size_t>(j)});
    } else {
        groups = batch_groups(window_rows, row_cap);
    }
    for (const std::vector<size_t>& group : groups) {
        if (group.size() == 1) {
            const size_t j = group[0];
            const auto r = peers[j]->decode_window(reqs[j]);
            if (!r.ok()) {
                err = r.message;
                return false;
            }
            continue;
        }
        std::vector<basalt::model::ModelSession*> group_peers(group.size());
        std::vector<basalt::model::DecodeRequest> group_reqs(group.size());
        for (size_t k = 0; k < group.size(); ++k) {
            group_peers[k] = peers[group[k]];
            group_reqs[k] = reqs[group[k]];
        }
        const auto r = group_peers[0]->decode_batch(group_peers.data(), group_reqs.data(),
                                                    static_cast<int>(group.size()));
        if (!r.ok()) {
            err = r.message;
            return false;
        }
    }
    for (int j = 0; j < n; ++j) {
        DecodeSlot& sl = slots[static_cast<size_t>(which[static_cast<size_t>(j)])];
        const int T = 1 + n_draft[static_cast<size_t>(j)];
        const int a = accepted_drafts(windows[static_cast<size_t>(j)].data(), rows[static_cast<size_t>(j)].data(), T,
                                      tree_acc[static_cast<size_t>(j)]);
        extra[static_cast<size_t>(j)].assign(rows[static_cast<size_t>(j)].begin(),
                                             rows[static_cast<size_t>(j)].begin() + a);
        sl.cur = rows[static_cast<size_t>(j)][static_cast<size_t>(a)];
        sl.dec_pos += a + 1;
    }
    return true;
}

void finish_decode_slot(DecodeSlot& sl, int slot, const char* finish) {
    sl.finish = finish;
    sl.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - sl.started).count();
    basalt::protocol::emit("BDONE %d %d %s %.1f\n", slot, sl.made, sl.finish, sl.decode_ms);
    clear_decode_slot(sl);
}

/// Feed each newly joined slot's hand-off first token without a BT, once.
bool feed_unfed_slots(std::vector<DecodeSlot>& slots, std::string& err) {
    std::vector<int> need_feed;
    need_feed.reserve(slots.size());
    for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
        DecodeSlot& sl = slots[static_cast<size_t>(i)];
        if (!sl.active || sl.fed) continue;
        if (sl.limit < 1) {
            finish_decode_slot(sl, i, "length");
            continue;
        }
        need_feed.push_back(i);
    }
    if (!decode_batch_slots(slots, need_feed, err)) return false;
    for (int i : need_feed) slots[static_cast<size_t>(i)].fed = true;
    return true;
}

/// One decode_batch window: emit BT, BDONE+free finished slots, advance the rest.
bool decode_pump_window(std::vector<DecodeSlot>& slots, const std::vector<int64_t>& stop, std::string& err) {
    std::vector<int> live;
    live.reserve(slots.size());
    for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
        if (slots[static_cast<size_t>(i)].active && slots[static_cast<size_t>(i)].fed) live.push_back(i);
    }
    if (live.empty()) return true;
    std::vector<int> advance;
    advance.reserve(live.size());
    for (int slot : live) {
        DecodeSlot& sl = slots[static_cast<size_t>(slot)];
        basalt::protocol::emit("BT %d %d\n", slot, sl.cur);
        ++sl.made;
        bool stop_here = false;
        for (int64_t s : stop)
            if (s == sl.cur) {
                stop_here = true;
                break;
            }
        if (stop_here || sl.made >= sl.limit) {
            finish_decode_slot(sl, slot, stop_here ? "stop" : "length");
            continue;
        }
        advance.push_back(slot);
    }
    std::vector<std::vector<int32_t>> extra;
    if (!spec_advance_slots(slots, advance, extra, err)) return false;
    for (size_t j = 0; j < advance.size(); ++j) {
        DecodeSlot& sl = slots[static_cast<size_t>(advance[j])];
        if (!sl.active) continue;
        for (int32_t tok : extra[j]) {
            basalt::protocol::emit("BT %d %d\n", advance[j], tok);
            ++sl.made;
            const bool stop_here = token_is_stop(tok, stop);
            if (stop_here || sl.made >= sl.limit) {
                finish_decode_slot(sl, advance[j], stop_here ? "stop" : "length");
                break;
            }
        }
    }
    return true;
}

struct LineInbox {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
};

void stdin_reader(LineInbox* inbox) {
    std::string line;
    while (read_line(line)) {
        std::lock_guard<std::mutex> lock(inbox->mu);
        inbox->q.push_back(std::move(line));
        inbox->cv.notify_one();
    }
    std::lock_guard<std::mutex> lock(inbox->mu);
    inbox->eof = true;
    inbox->cv.notify_one();
}

bool inbox_try_pop(LineInbox& inbox, std::string& line) {
    std::lock_guard<std::mutex> lock(inbox.mu);
    if (inbox.q.empty()) return false;
    line = std::move(inbox.q.front());
    inbox.q.pop_front();
    return true;
}

bool inbox_wait_pop(LineInbox& inbox, std::string& line) {
    std::unique_lock<std::mutex> lock(inbox.mu);
    inbox.cv.wait(lock, [&] { return !inbox.q.empty() || inbox.eof; });
    if (inbox.q.empty()) return false;
    line = std::move(inbox.q.front());
    inbox.q.pop_front();
    return true;
}

bool any_active_slot(const std::vector<DecodeSlot>& slots) {
    for (const DecodeSlot& s : slots)
        if (s.active) return true;
    return false;
}

/// Several armed decode slots: feed each hand-off first token without printing, then decode_batch
/// windows with BT/BDONE framing (same slot tags as the normal running-batch path).
bool decode_continue_batch(std::vector<DecodeSlot>& slots, const std::vector<int>& order,
                           const std::vector<int64_t>& stop, std::string& err) {
    const int n = static_cast<int>(order.size());
    if (n < 1) {
        err = "edp decode batch: empty";
        return false;
    }
    const auto t0 = Clock::now();
    std::vector<int> need_feed;
    need_feed.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        DecodeSlot& sl = slots[static_cast<size_t>(order[static_cast<size_t>(i)])];
        sl.made = 0;
        sl.finish = "length";
        sl.decode_ms = 0;
        sl.dec_pos = sl.pos;
        sl.cur = sl.token;
        // Prefill already emitted the first answer token. GEN max_new is original-1 further tokens.
        if (sl.limit < 1) {
            sl.active = false;
            basalt::protocol::emit("BDONE %d %d %s %.1f\n", order[static_cast<size_t>(i)], 0, sl.finish, 0.0);
            continue;
        }
        sl.active = true;
        need_feed.push_back(order[static_cast<size_t>(i)]);
    }
    if (!need_feed.empty()) {
        std::vector<basalt::model::ModelSession*> peers(need_feed.size());
        std::vector<basalt::model::DecodeRequest> reqs(need_feed.size());
        std::vector<int32_t> outs(need_feed.size(), -1);
        for (size_t j = 0; j < need_feed.size(); ++j) {
            DecodeSlot& sl = slots[static_cast<size_t>(need_feed[j])];
            peers[j] = sl.sess;
            reqs[j].tokens = &sl.cur;
            reqs[j].n_tokens = 1;
            reqs[j].pos = sl.dec_pos;
            reqs[j].next_token = &outs[j];
            reqs[j].sampling = &sl.sampling;
        }
        const auto r = peers[0]->decode_batch(peers.data(), reqs.data(), static_cast<int>(need_feed.size()));
        if (!r.ok()) {
            err = r.message;
            return false;
        }
        for (size_t j = 0; j < need_feed.size(); ++j) {
            DecodeSlot& sl = slots[static_cast<size_t>(need_feed[j])];
            ++sl.dec_pos;
            sl.cur = outs[j];
        }
    }
    while (true) {
        std::vector<int> live;
        live.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            DecodeSlot& sl = slots[static_cast<size_t>(order[static_cast<size_t>(i)])];
            if (sl.active) live.push_back(order[static_cast<size_t>(i)]);
        }
        if (live.empty()) break;
        // Emit this window's tokens, then advance with decode_batch for slots that still need more.
        std::vector<int> advance;
        advance.reserve(live.size());
        for (int slot : live) {
            DecodeSlot& sl = slots[static_cast<size_t>(slot)];
            basalt::protocol::emit("BT %d %d\n", slot, sl.cur);
            ++sl.made;
            bool stop_here = false;
            for (int64_t s : stop)
                if (s == sl.cur) {
                    stop_here = true;
                    break;
                }
            if (stop_here || sl.made >= sl.limit) {
                sl.finish = stop_here ? "stop" : "length";
                sl.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                basalt::protocol::emit("BDONE %d %d %s %.1f\n", slot, sl.made, sl.finish, sl.decode_ms);
                sl.active = false;
                continue;
            }
            advance.push_back(slot);
        }
        if (advance.empty()) break;
        std::vector<std::vector<int32_t>> extra;
        if (!spec_advance_slots(slots, advance, extra, err)) return false;
        for (size_t j = 0; j < advance.size(); ++j) {
            DecodeSlot& sl = slots[static_cast<size_t>(advance[j])];
            for (int32_t tok : extra[j]) {
                basalt::protocol::emit("BT %d %d\n", advance[j], tok);
                ++sl.made;
                bool stop_here = token_is_stop(tok, stop);
                if (stop_here || sl.made >= sl.limit) {
                    sl.finish = stop_here ? "stop" : "length";
                    sl.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    basalt::protocol::emit("BDONE %d %d %s %.1f\n", advance[j], sl.made, sl.finish, sl.decode_ms);
                    sl.active = false;
                    break;
                }
            }
        }
    }
    return true;
}

uint32_t kv_format_id(const std::string& kv) { return kv == "fp16" ? 0u : 1u; }

enum class PumpFlow { next, quit };

PumpFlow handle_decode_pump_line(const std::string& line, CommonOptions& o, std::vector<DecodeSlot>& dec_slots,
                                 int decode_slots, int& pending_arm, uint32_t kv_fmt, uint32_t n_layers,
                                 uint32_t max_ctx, int64_t vocab) {
    if (line.empty()) return PumpFlow::next;
    if (line == "QUIT") return PumpFlow::quit;

    if (line.rfind("EDP_PULL ", 0) == 0) {
        const std::string rest = line.substr(9);
        const size_t sp = rest.find(' ');
        char* ee = nullptr;
        const long port = sp == std::string::npos ? 0 : std::strtol(rest.c_str() + sp + 1, &ee, 10);
        if (sp == 0 || sp == std::string::npos || !ee || *ee || port <= 0 || port > 65535) {
            basalt::protocol::emit("ERR EDP_PULL needs host port\n");
            return PumpFlow::next;
        }
        int free_slot = -1;
        for (int i = 0; i < decode_slots; ++i) {
            if (slot_is_free(dec_slots[static_cast<size_t>(i)])) {
                free_slot = i;
                break;
            }
        }
        if (free_slot < 0) {
            basalt::protocol::emit("ERR EDP_FULL: every decode slot is held (%d); wait for BDONE or raise "
                                  "--edp-decode-batch\n",
                                  decode_slots);
            return PumpFlow::next;
        }
        const std::string host = rest.substr(0, sp);
        std::vector<uint8_t> blob;
        std::string err;
        if (!edp::tcp_recv(host, static_cast<int>(port), blob, err)) {
            basalt::protocol::emit("ERR EDP pull: %s\n", err.c_str());
            return PumpFlow::next;
        }
        DecodeSlot& ds = dec_slots[static_cast<size_t>(free_slot)];
        int64_t got_pos = 0;
        int32_t got_token = -1;
        if (!import_blob(*ds.sess, blob.data(), blob.size(), kv_fmt, n_layers, max_ctx, got_pos, got_token, err)) {
            basalt::protocol::emit("ERR EDP import: %s\n", err.c_str());
            clear_decode_slot(ds);
            return PumpFlow::next;
        }
        ds.held = true;
        ds.armed = false;
        ds.pos = got_pos;
        ds.token = got_token;
        ds.ids.clear();
        pending_arm = free_slot;
        basalt::protocol::emit("EDP_NEED_ARM %d %lld %d\n", free_slot, (long long) ds.pos, ds.token);
        return PumpFlow::next;
    }

    if (line.rfind("EDP_ARM ", 0) == 0 || line == "EDP_ARM") {
        if (pending_arm < 0 || pending_arm >= decode_slots || !dec_slots[static_cast<size_t>(pending_arm)].held) {
            basalt::protocol::emit("ERR EDP_ARM: pull a hand-off first\n");
            return PumpFlow::next;
        }
        DecodeSlot& ds = dec_slots[static_cast<size_t>(pending_arm)];
        std::vector<int32_t> ids;
        const char* s = line.size() > 8 ? line.c_str() + 8 : "";
        while (*s) {
            char* ee = nullptr;
            const long v = std::strtol(s, &ee, 10);
            if (ee == s) {
                ids.clear();
                break;
            }
            ids.push_back(static_cast<int32_t>(v));
            s = ee;
            if (*s == ',') ++s;
        }
        if (static_cast<int64_t>(ids.size()) != ds.pos) {
            basalt::protocol::emit("ERR EDP_ARM: need %lld prompt ids for this hand-off\n", (long long) ds.pos);
            return PumpFlow::next;
        }
        if (const auto r = ds.sess->set_history(ids.data(), static_cast<int64_t>(ids.size())); !r.ok()) {
            basalt::protocol::emit("ERR EDP_ARM: %s\n", r.message.c_str());
            return PumpFlow::next;
        }
        ds.ids = std::move(ids);
        ds.armed = true;
        ds.held = true;
        basalt::protocol::emit("EDP_OK %d %lld %d\n", pending_arm, (long long) ds.pos, ds.token);
        pending_arm = -1;
        return PumpFlow::next;
    }

    if (line.rfind("BGEN ", 0) == 0) {
        int slot = -1;
        GenReq q;
        std::string perr;
        if (!parse_bgen(line, slot, q, perr)) {
            basalt::protocol::emit("ERR %s\n", perr.c_str());
            return PumpFlow::next;
        }
        if (slot < 0 || slot >= decode_slots) {
            basalt::protocol::emit("ERR BGEN: no such slot (%d slots)\n", decode_slots);
            return PumpFlow::next;
        }
        DecodeSlot& ds = dec_slots[static_cast<size_t>(slot)];
        if (ds.active) {
            basalt::protocol::emit("ERR BGEN: slot %d is already decoding\n", slot);
            return PumpFlow::next;
        }
        if (!ds.armed) {
            basalt::protocol::emit("ERR BGEN: slot %d is not armed\n", slot);
            return PumpFlow::next;
        }
        if (!prompt_ids_ok(q, o.max_context, vocab, perr)) {
            basalt::protocol::emit("ERR BGEN: %s\n", perr.c_str());
            return PumpFlow::next;
        }
        if (!ids_match_handoff(ds, q.ids)) {
            basalt::protocol::emit("ERR BGEN: slot %d hand-off does not match these ids\n", slot);
            return PumpFlow::next;
        }
        ds.sampling = sampling_of(q);
        const int room = static_cast<int>(o.max_context - static_cast<int64_t>(q.ids.size()));
        ds.limit = std::min(q.max_new, std::max(0, room));
        ds.made = 0;
        ds.finish = "length";
        ds.decode_ms = 0;
        ds.dec_pos = ds.pos;
        ds.cur = ds.token;
        ds.fed = false;
        ds.started = Clock::now();
        if (ds.limit < 1) {
            finish_decode_slot(ds, slot, "length");
            return PumpFlow::next;
        }
        ds.active = true;
        return PumpFlow::next;
    }

    if (line.rfind("BSTOP ", 0) == 0) {
        char* ee = nullptr;
        const long slot = std::strtol(line.c_str() + 6, &ee, 10);
        if (ee == line.c_str() + 6 || (ee && *ee) || slot < 0 || slot >= decode_slots) {
            basalt::protocol::emit("ERR BSTOP: no such slot (%d slots)\n", decode_slots);
            return PumpFlow::next;
        }
        DecodeSlot& ds = dec_slots[static_cast<size_t>(slot)];
        if (!ds.active) {
            basalt::protocol::emit("ERR BSTOP: slot %d is not decoding\n", static_cast<int>(slot));
            return PumpFlow::next;
        }
        finish_decode_slot(ds, static_cast<int>(slot), "cancel");
        return PumpFlow::next;
    }

    if (line.rfind("GEN ", 0) == 0 || line.rfind("EBATCH_DECODE ", 0) == 0) {
        basalt::protocol::emit("ERR EDP decode batch: use BGEN <slot> <max_new> [key=value ...] <ids>\n");
        return PumpFlow::next;
    }

    basalt::protocol::emit("ERR expected EDP_PULL, EDP_ARM, BGEN, BSTOP or QUIT\n");
    return PumpFlow::next;
}

int run_decode_pump(CommonOptions& o, std::vector<DecodeSlot>& dec_slots, int decode_slots, uint32_t kv_fmt,
                    uint32_t n_layers, uint32_t max_ctx, int64_t vocab, const std::vector<int64_t>& stop) {
    auto inbox = std::make_shared<LineInbox>();
    std::thread reader([inbox] { stdin_reader(inbox.get()); });
    int pending_arm = -1;
    bool quit = false;
    std::string line;
    auto drain = [&]() {
        while (inbox_try_pop(*inbox, line)) {
            if (handle_decode_pump_line(line, o, dec_slots, decode_slots, pending_arm, kv_fmt, n_layers, max_ctx,
                                        vocab) == PumpFlow::quit) {
                quit = true;
                return;
            }
        }
    };
    auto fail_active = [&](const std::string& err) {
        basalt::protocol::emit("ERR decode: %s\n", err.c_str());
        for (DecodeSlot& sl : dec_slots)
            if (sl.active) clear_decode_slot(sl);
    };

    while (!quit) {
        drain();
        if (quit) break;
        if (!any_active_slot(dec_slots)) {
            if (!inbox_wait_pop(*inbox, line)) break;
            if (handle_decode_pump_line(line, o, dec_slots, decode_slots, pending_arm, kv_fmt, n_layers, max_ctx,
                                        vocab) == PumpFlow::quit)
                break;
            continue;
        }
        std::string err;
        if (!feed_unfed_slots(dec_slots, err)) {
            fail_active(err);
            continue;
        }
        drain();
        if (quit) break;
        if (!any_active_slot(dec_slots)) continue;
        if (!decode_pump_window(dec_slots, stop, err)) {
            fail_active(err);
            continue;
        }
    }

    reader.detach();
    return 0;
}

}  // namespace

int run_edp_session(CommonOptions& o, basalt::model::Started& started) {
    if (o.edp_role != 1 && o.edp_role != 2) {
        basalt::log::error("basalt", "run_edp_session: unexpected --edp-role");
        return 1;
    }
    if (started.sessions.empty() || started.model == nullptr) {
        basalt::log::error("basalt", "edp: no session");
        return 1;
    }
    const int prefill_slots = o.edp_role == 1 ? std::max(1, o.edp_prefill_batch) : 1;
    const int decode_slots = o.edp_role == 2 ? std::max(1, o.edp_decode_batch) : 1;
    const int need_sessions = o.edp_role == 1 ? prefill_slots : decode_slots;
    if (static_cast<int>(started.sessions.size()) < need_sessions) {
        basalt::log::error("basalt", "edp: need %d sessions (have %zu)", need_sessions, started.sessions.size());
        return 1;
    }
    std::vector<basalt::model::ModelSession*> slots;
    slots.reserve(static_cast<size_t>(need_sessions));
    for (int i = 0; i < need_sessions; ++i) {
        auto& sess = *started.sessions[static_cast<size_t>(i)];
        if (const auto r = sess.prepare(); !r.ok()) {
            basalt::log::error("basalt", "edp: %s", r.message.c_str());
            return 1;
        }
        slots.push_back(&sess);
    }
    auto& sess = *slots.front();
    std::vector<DecodeSlot> dec_slots;
    if (o.edp_role == 2) {
        dec_slots.resize(static_cast<size_t>(decode_slots));
        for (int i = 0; i < decode_slots; ++i) dec_slots[static_cast<size_t>(i)].sess = slots[static_cast<size_t>(i)];
    }
    int pending_arm = -1;   // decode slot waiting for EDP_ARM after EDP_PULL
    const auto& desc = started.model->desc();
    const uint32_t n_layers = static_cast<uint32_t>(desc.n_layers);
    const uint32_t max_ctx = static_cast<uint32_t>(o.max_context > 0 ? o.max_context : started.model->context());
    const uint32_t kv_fmt = kv_format_id(o.kv);
    const int64_t V = desc.n_vocab;
    // startup.cpp fills eos_ids from the pack when --stop-eos is set and the list was empty.
    const std::vector<int64_t> stop = o.stop_eos ? o.eos_ids : std::vector<int64_t>{};

    if (o.edp_role == 1 && prefill_slots > 1)
        basalt::log::info("basalt", "EDP role prefill (DS41 hand-off, --spec %d, prefill batch %d)", o.spec, prefill_slots);
    else if (o.edp_role == 2 && decode_slots > 1)
        basalt::log::info("basalt", "EDP role decode (DS41 hand-off, --spec %d, decode batch %d)", o.spec, decode_slots);
    else
        basalt::log::info("basalt", "EDP role %s (DS41 hand-off, --spec %d)",
                          o.edp_role == 1 ? "prefill" : "decode", o.spec);
    // edp_router.wait_ready requires INFO ... edp=<role> before READY.
    if (o.edp_role == 1 && prefill_slots > 1)
        basalt::protocol::emit("INFO edp=prefill engine=basalt-ds41 edp_prefill_batch=%d\n", prefill_slots);
    else if (o.edp_role == 2 && decode_slots > 1)
        basalt::protocol::emit("INFO edp=decode engine=basalt-ds41 edp_decode_batch=%d\n", decode_slots);
    else
        basalt::protocol::emit("INFO edp=%s engine=basalt-ds41%s\n", o.edp_role == 1 ? "prefill" : "decode",
                               o.edp_prefix_cache ? " edp_prefix_cache=1" : "");
    basalt::protocol::emit("READY %lld stop\n", (long long) max_ctx);

    if (o.edp_role == 2 && decode_slots > 1)
        return run_decode_pump(o, dec_slots, decode_slots, kv_fmt, n_layers, max_ctx, V, stop);

    PrefixCache prefix;
    std::string line;
    while (read_line(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;

        if (line.rfind("EDP_PULL ", 0) == 0) {
            if (o.edp_role != 2) {
                basalt::protocol::emit("ERR EDP_PULL: this engine was not started with --edp-role decode\n");
                continue;
            }
            const std::string rest = line.substr(9);
            const size_t sp = rest.find(' ');
            char* ee = nullptr;
            const long port = sp == std::string::npos ? 0 : std::strtol(rest.c_str() + sp + 1, &ee, 10);
            if (sp == 0 || sp == std::string::npos || !ee || *ee || port <= 0 || port > 65535) {
                basalt::protocol::emit("ERR EDP_PULL needs host port\n");
                continue;
            }
            int free_slot = -1;
            for (int i = 0; i < decode_slots; ++i) {
                if (!dec_slots[static_cast<size_t>(i)].held && !dec_slots[static_cast<size_t>(i)].armed &&
                    !dec_slots[static_cast<size_t>(i)].active) {
                    free_slot = i;
                    break;
                }
            }
            if (free_slot < 0) {
                basalt::protocol::emit("ERR EDP_FULL: every decode slot is held (%d); wait for DONE/BDONE or raise "
                                      "--edp-decode-batch\n",
                                      decode_slots);
                continue;
            }
            const std::string host = rest.substr(0, sp);
            std::vector<uint8_t> blob;
            std::string err;
            if (!edp::tcp_recv(host, static_cast<int>(port), blob, err)) {
                basalt::protocol::emit("ERR EDP pull: %s\n", err.c_str());
                continue;
            }
            DecodeSlot& ds = dec_slots[static_cast<size_t>(free_slot)];
            int64_t got_pos = 0;
            int32_t got_token = -1;
            if (!import_blob(*ds.sess, blob.data(), blob.size(), kv_fmt, n_layers, max_ctx, got_pos, got_token, err)) {
                basalt::protocol::emit("ERR EDP import: %s\n", err.c_str());
                clear_decode_slot(ds);
                continue;
            }
            ds.held = true;
            ds.armed = false;
            ds.pos = got_pos;
            ds.token = got_token;
            ds.ids.clear();
            pending_arm = free_slot;
            // Solo keeps the two-field line the router already parses; batch adds the slot index.
            if (decode_slots > 1)
                basalt::protocol::emit("EDP_NEED_ARM %d %lld %d\n", free_slot, (long long) ds.pos, ds.token);
            else
                basalt::protocol::emit("EDP_NEED_ARM %lld %d\n", (long long) ds.pos, ds.token);
            continue;
        }

        if (line.rfind("EDP_ARM ", 0) == 0 || line == "EDP_ARM") {
            if (o.edp_role != 2) {
                basalt::protocol::emit("ERR EDP_ARM: this engine was not started with --edp-role decode\n");
                continue;
            }
            if (pending_arm < 0 || pending_arm >= decode_slots || !dec_slots[static_cast<size_t>(pending_arm)].held) {
                basalt::protocol::emit("ERR EDP_ARM: pull a hand-off first\n");
                continue;
            }
            DecodeSlot& ds = dec_slots[static_cast<size_t>(pending_arm)];
            std::vector<int32_t> ids;
            const char* s = line.size() > 8 ? line.c_str() + 8 : "";
            while (*s) {
                char* ee = nullptr;
                const long v = std::strtol(s, &ee, 10);
                if (ee == s) {
                    ids.clear();
                    break;
                }
                ids.push_back(static_cast<int32_t>(v));
                s = ee;
                if (*s == ',') ++s;
            }
            if (static_cast<int64_t>(ids.size()) != ds.pos) {
                basalt::protocol::emit("ERR EDP_ARM: need %lld prompt ids for this hand-off\n", (long long) ds.pos);
                continue;
            }
            if (const auto r = ds.sess->set_history(ids.data(), static_cast<int64_t>(ids.size())); !r.ok()) {
                basalt::protocol::emit("ERR EDP_ARM: %s\n", r.message.c_str());
                continue;
            }
            ds.ids = std::move(ids);
            ds.armed = true;
            ds.held = true;
            if (decode_slots > 1)
                basalt::protocol::emit("EDP_OK %d %lld %d\n", pending_arm, (long long) ds.pos, ds.token);
            else
                basalt::protocol::emit("EDP_OK %lld %d\n", (long long) ds.pos, ds.token);
            pending_arm = -1;
            continue;
        }

        auto make_sampling = [](const GenReq& q) {
            basalt::kernels::SamplerParams sampling;
            sampling.greedy = q.temperature <= 0.0f;
            sampling.temperature = sampling.greedy ? 0.0f : q.temperature;
            sampling.top_k = q.top_k > 0 ? q.top_k : 20;
            sampling.top_p = q.top_p;
            sampling.seed = q.seed;
            sampling.draw_drafts = false;
            return sampling;
        };
        auto check_prompt = [&](const GenReq& q, std::string& why) -> bool {
            if (o.edp_role == 1 && !q.has_edp_push) {
                why = "EDP prefill needs edp_push=host:port on the GEN line";
                return false;
            }
            if (q.has_edp_push && o.edp_role != 1) {
                why = "edp_push: start this engine with --edp-role prefill";
                return false;
            }
            if (q.ids.empty()) {
                why = "empty prompt";
                return false;
            }
            if (static_cast<int64_t>(q.ids.size()) >= o.max_context) {
                why = "prompt exceeds context";
                return false;
            }
            for (int32_t t : q.ids) {
                if (t < 0 || t >= V) {
                    why = "token id out of range";
                    return false;
                }
            }
            return true;
        };
        auto begin_prompt = [&](basalt::model::ModelSession& s, const GenReq& q, int64_t& resume) {
            resume = 0;
            if (!o.edp_prefix_cache || q.force_cold) {
                s.kv_trim(0);
                prefix.clear();
                return;
            }
            const int64_t hit = prefix.best(q.ids);
            std::string why;
            const PrefixSnap* snap = hit > 0 ? prefix.find(hit) : nullptr;
            if (snap && restore_prefix(s, *snap, why)) {
                prefix.drop_after(hit);
                resume = hit;
                basalt::log::info("basalt", "EDP prefix hit at %lld of %zu tokens (%zu checkpoint bytes)",
                                  (long long) hit, q.ids.size(), prefix.bytes());
                return;
            }
            if (hit > 0)
                basalt::log::info("basalt", "EDP prefix restore at %lld failed: %s; reading from 0",
                                  (long long) hit, why.c_str());
            else
                basalt::log::info("basalt", "EDP prefix miss, reading %zu tokens from 0", q.ids.size());
            s.kv_trim(0);
            prefix.clear();
        };
        // Solo GEN: print T before export/push so `"stream": true` can leave the first token before the hand-off.
        // Batched EBATCH: print T after that prompt's push, matching Qwen4 `--edp-prefill-batch`.
        auto push_one = [&](basalt::model::ModelSession& s, const GenReq& q, int32_t first, double prompt_ms,
                            bool framed, int slot_i) -> bool {
            const char* finish = "length";
            int made = 0;
            if (q.max_new >= 1 && first >= 0) {
                made = 1;
                for (int64_t sid : stop)
                    if (sid == first) finish = "stop";
            }
            if (!framed && made) basalt::protocol::emit("T %d\n", first);
            std::vector<uint8_t> blob;
            std::string err;
            double crc_ms = 0.0;
            const auto t_export0 = Clock::now();
            if (!export_blob(s, first, n_layers, max_ctx, kv_fmt, static_cast<int64_t>(q.ids.size()), blob, err,
                             &crc_ms)) {
                basalt::protocol::emit("ERR EDP push: %s\n", err.c_str());
                s.kv_trim(0);
                prefix.clear();
                return false;
            }
            const double export_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_export0).count();
            const auto t_xfer0 = Clock::now();
            if (!edp::tcp_send(q.edp_host, q.edp_port, blob, err)) {
                basalt::protocol::emit("ERR EDP push: %s\n", err.c_str());
                s.kv_trim(0);
                prefix.clear();
                return false;
            }
            const double xfer_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_xfer0).count();
            if (framed)
                basalt::log::info(
                    "basalt",
                    "EDP pushed %zu bytes at position %zu (prefill slot %d, export %.1f ms, crc %.1f ms, transfer %.1f ms)",
                    blob.size(), q.ids.size(), slot_i, export_ms, crc_ms, xfer_ms);
            else
                basalt::log::info("basalt",
                                  "EDP pushed %zu bytes at position %zu (export %.1f ms, crc %.1f ms, transfer %.1f ms)",
                                  blob.size(), q.ids.size(), export_ms, crc_ms, xfer_ms);
            if (framed) basalt::protocol::emit("EITEM %d\n", slot_i);
            if (framed && made) basalt::protocol::emit("T %d\n", first);
            basalt::protocol::emit("EDP_KV %zu %zu %d\n", blob.size(), q.ids.size(), first);
            basalt::protocol::emit("DONE %d %zu %.1f 0.0 %s 0 0 0 0 0\n", made, q.ids.size(), prompt_ms, finish);
            if (!o.edp_prefix_cache) s.kv_trim(0);
            else
                basalt::log::info("basalt", "EDP prefix kept KV at position %zu, %zu checkpoint bytes in %zu snaps",
                                  q.ids.size(), prefix.bytes(), prefix.snaps.size());
            return true;
        };

        if (line.rfind("EBATCH ", 0) == 0) {
            if (o.edp_role != 1) {
                basalt::protocol::emit("ERR EBATCH: this engine was not started with --edp-role prefill\n");
                continue;
            }
            char* end = nullptr;
            const long n = std::strtol(line.c_str() + 7, &end, 10);
            if (end == line.c_str() + 7 || (end && *end) || n < 1) {
                basalt::protocol::emit("ERR EBATCH: need a count from 1 to %d\n", prefill_slots);
                continue;
            }
            std::vector<std::string> texts;
            bool eof = false;
            for (long i = 0; i < n; ++i) {
                if (!read_line(line)) {
                    eof = true;
                    break;
                }
                texts.push_back(std::move(line));
            }
            if (eof) return 0;
            if (n > prefill_slots) {
                basalt::protocol::emit(
                    "ERR EBATCH: need 1..%d prompts (this worker was started with --edp-prefill-batch %d)\n",
                    prefill_slots, o.edp_prefill_batch);
                continue;
            }
            std::vector<GenReq> qs(static_cast<size_t>(n));
            std::string why;
            int bad = -1;
            for (int i = 0; i < static_cast<int>(n); ++i) {
                if (bad >= 0) continue;
                if (!parse_gen(texts[static_cast<size_t>(i)], qs[static_cast<size_t>(i)], why) ||
                    !check_prompt(qs[static_cast<size_t>(i)], why))
                    bad = i;
            }
            if (bad >= 0) {
                basalt::protocol::emit("ERR EBATCH item %d: %s\n", bad, why.c_str());
                continue;
            }
            if (n == 1) {
                const GenReq& q = qs[0];
                auto sampling = make_sampling(q);
                int64_t resume = 0;
                begin_prompt(sess, q, resume);
                int32_t first = -1;
                int64_t pos = 0;
                double prompt_ms = 0;
                std::string err;
                PrefixCache* cache = o.edp_prefix_cache ? &prefix : nullptr;
                if (!prefill_prompt(sess, q.ids, &sampling, first, pos, prompt_ms, err, resume, cache)) {
                    basalt::protocol::emit("ERR forward: %s\n", err.c_str());
                    sess.kv_trim(0);
                    prefix.clear();
                    continue;
                }
                if (push_one(sess, q, first, prompt_ms, false, 0))
                    basalt::protocol::emit("EBATCH_DONE 1\n");
                continue;
            }
            {
                std::vector<basalt::kernels::SamplerParams> sampling(static_cast<size_t>(n));
                for (int i = 0; i < static_cast<int>(n); ++i) sampling[static_cast<size_t>(i)] = make_sampling(qs[static_cast<size_t>(i)]);
                std::vector<basalt::model::ModelSession*> used(slots.begin(), slots.begin() + n);
                std::vector<int32_t> first;
                std::vector<int64_t> pos;
                double prompt_ms = 0;
                std::string err;
                if (!prefill_prompts_batch(used, qs, sampling, first, pos, prompt_ms, err)) {
                    basalt::protocol::emit("ERR forward: %s\n", err.c_str());
                    for (auto* s : used) s->kv_trim(0);
                    continue;
                }
                basalt::log::info("basalt", "EDP prefill batch %d: joint first-token decode_batch", static_cast<int>(n));
                bool ok = true;
                for (int i = 0; i < static_cast<int>(n); ++i) {
                    if (!push_one(*used[static_cast<size_t>(i)], qs[static_cast<size_t>(i)], first[static_cast<size_t>(i)],
                                  prompt_ms, true, i)) {
                        ok = false;
                        break;
                    }
                }
                if (ok) basalt::protocol::emit("EBATCH_DONE %d\n", static_cast<int>(n));
                for (auto* s : used) s->kv_trim(0);
            }
            continue;
        }

        if (line.rfind("EBATCH_DECODE ", 0) == 0) {
            if (o.edp_role != 2) {
                basalt::protocol::emit("ERR EBATCH_DECODE: this engine was not started with --edp-role decode\n");
                continue;
            }
            char* end = nullptr;
            const long n = std::strtol(line.c_str() + 14, &end, 10);
            if (end == line.c_str() + 14 || (end && *end) || n < 1) {
                basalt::protocol::emit("ERR EBATCH_DECODE: need a count from 1 to %d\n", decode_slots);
                continue;
            }
            if (n > decode_slots) {
                basalt::protocol::emit(
                    "ERR EBATCH_DECODE: need 1..%d prompts (this worker was started with --edp-decode-batch %d)\n",
                    decode_slots, o.edp_decode_batch);
                continue;
            }
            std::vector<std::string> texts;
            bool eof = false;
            for (long i = 0; i < n; ++i) {
                if (!read_line(line)) {
                    eof = true;
                    break;
                }
                texts.push_back(std::move(line));
            }
            if (eof) return 0;
            std::vector<GenReq> qs(static_cast<size_t>(n));
            std::string why;
            int bad = -1;
            for (int i = 0; i < static_cast<int>(n); ++i) {
                if (bad >= 0) continue;
                if (!parse_gen(texts[static_cast<size_t>(i)], qs[static_cast<size_t>(i)], why) ||
                    !check_prompt(qs[static_cast<size_t>(i)], why))
                    bad = i;
            }
            if (bad >= 0) {
                basalt::protocol::emit("ERR EBATCH_DECODE item %d: %s\n", bad, why.c_str());
                continue;
            }
            // Match each GEN to one armed slot (prompt ids + handed-over first token).
            std::vector<int> order(static_cast<size_t>(n), -1);
            std::vector<char> used(static_cast<size_t>(decode_slots), 0);
            bool match_ok = true;
            for (int i = 0; i < static_cast<int>(n); ++i) {
                const GenReq& q = qs[static_cast<size_t>(i)];
                int found = -1;
                for (int s = 0; s < decode_slots; ++s) {
                    if (used[static_cast<size_t>(s)]) continue;
                    DecodeSlot& ds = dec_slots[static_cast<size_t>(s)];
                    if (!ds.armed || ds.pos < 1) continue;
                    if (static_cast<int64_t>(q.ids.size()) != ds.pos + 1) continue;
                    if (q.ids[static_cast<size_t>(ds.pos)] != ds.token) continue;
                    if (static_cast<int64_t>(ds.ids.size()) != ds.pos) continue;
                    bool same = true;
                    for (int64_t j = 0; j < ds.pos; ++j) {
                        if (q.ids[static_cast<size_t>(j)] != ds.ids[static_cast<size_t>(j)]) {
                            same = false;
                            break;
                        }
                    }
                    if (!same) continue;
                    found = s;
                    break;
                }
                if (found < 0) {
                    basalt::protocol::emit("ERR EBATCH_DECODE item %d: no armed hand-off matches this GEN\n", i);
                    match_ok = false;
                    break;
                }
                used[static_cast<size_t>(found)] = 1;
                order[static_cast<size_t>(i)] = found;
                DecodeSlot& ds = dec_slots[static_cast<size_t>(found)];
                ds.sampling = make_sampling(q);
                const int room = static_cast<int>(o.max_context - static_cast<int64_t>(q.ids.size()));
                ds.limit = std::min(q.max_new, std::max(0, room));
            }
            if (!match_ok) continue;
            if (n == 1) {
                // One GEN still uses the solo T/DONE path so a batch-capable worker matches a single request.
                DecodeSlot& ds = dec_slots[static_cast<size_t>(order[0])];
                const GenReq& q = qs[0];
                int made = 0;
                const char* finish = "length";
                double decode_ms = 0;
                std::string err;
                if (!decode_continue(*ds.sess, q.ids, static_cast<int>(ds.pos), ds.limit, stop, ds.sampling, made, finish,
                                     decode_ms, err)) {
                    basalt::protocol::emit("ERR decode: %s\n", err.c_str());
                    clear_decode_slot(ds);
                    continue;
                }
                basalt::protocol::emit("DONE %d %lld 0.0 %.1f %s 0 0 0 0 0\n", made, (long long) (q.ids.size() - 1),
                                      decode_ms, finish);
                clear_decode_slot(ds);
                basalt::protocol::emit("EBATCH_DONE 1\n");
                continue;
            }
            {
                std::string err;
                basalt::log::info("basalt", "EDP decode batch %d: joint decode_batch windows", static_cast<int>(n));
                if (!decode_continue_batch(dec_slots, order, stop, err)) {
                    basalt::protocol::emit("ERR decode: %s\n", err.c_str());
                    for (int s : order) clear_decode_slot(dec_slots[static_cast<size_t>(s)]);
                    continue;
                }
                for (int s : order) clear_decode_slot(dec_slots[static_cast<size_t>(s)]);
                basalt::protocol::emit("EBATCH_DONE %d\n", static_cast<int>(n));
            }
            continue;
        }

        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) {
            basalt::protocol::emit("ERR %s\n", perr.c_str());
            continue;
        }
        if (!check_prompt(q, perr)) {
            basalt::protocol::emit("ERR %s\n", perr.c_str());
            continue;
        }

        {
            auto sampling = make_sampling(q);

            if (o.edp_role == 1) {
                int64_t resume = 0;
                begin_prompt(sess, q, resume);
                int32_t first = -1;
                int64_t pos = 0;
                double prompt_ms = 0;
                std::string err;
                PrefixCache* cache = o.edp_prefix_cache ? &prefix : nullptr;
                if (!prefill_prompt(sess, q.ids, &sampling, first, pos, prompt_ms, err, resume, cache)) {
                    basalt::protocol::emit("ERR forward: %s\n", err.c_str());
                    sess.kv_trim(0);
                    prefix.clear();
                    continue;
                }
                push_one(sess, q, first, prompt_ms, false, 0);
                continue;
            }

            // decode role (solo GEN): one armed slot whose hand-off matches this prompt.
            int slot = -1;
            for (int i = 0; i < decode_slots; ++i) {
                DecodeSlot& ds = dec_slots[static_cast<size_t>(i)];
                if (!ds.armed || ds.pos < 1) continue;
                if (static_cast<int64_t>(q.ids.size()) != ds.pos + 1) continue;
                if (q.ids[static_cast<size_t>(ds.pos)] != ds.token) continue;
                if (static_cast<int64_t>(ds.ids.size()) != ds.pos) continue;
                bool same = true;
                for (int64_t j = 0; j < ds.pos; ++j) {
                    if (q.ids[static_cast<size_t>(j)] != ds.ids[static_cast<size_t>(j)]) {
                        same = false;
                        break;
                    }
                }
                if (!same) continue;
                if (slot >= 0) {
                    basalt::protocol::emit("ERR EDP: several armed hand-offs match this GEN; use EBATCH_DECODE\n");
                    goto next_line;
                }
                slot = i;
            }
            if (slot < 0) {
                basalt::protocol::emit("ERR EDP decode worker will not prefill; EDP_PULL and EDP_ARM a hand-off that is a "
                                      "prefix of this prompt\n");
                continue;
            }
            {
                DecodeSlot& ds = dec_slots[static_cast<size_t>(slot)];
                const int room = static_cast<int>(o.max_context - static_cast<int64_t>(q.ids.size()));
                const int limit = std::min(q.max_new, std::max(0, room));
                int made = 0;
                const char* finish = "length";
                double decode_ms = 0;
                std::string err;
                if (!decode_continue(*ds.sess, q.ids, static_cast<int>(ds.pos), limit, stop, sampling, made, finish,
                                     decode_ms, err)) {
                    basalt::protocol::emit("ERR decode: %s\n", err.c_str());
                    clear_decode_slot(ds);
                    continue;
                }
                clear_decode_slot(ds);
                basalt::protocol::emit("DONE %d %lld 0.0 %.1f %s 0 0 0 0 0\n", made, (long long) (q.ids.size() - 1),
                                      decode_ms, finish);
            }
        }
    next_line:;
    }
    return 0;
}

}  // namespace basalt::program::serve
