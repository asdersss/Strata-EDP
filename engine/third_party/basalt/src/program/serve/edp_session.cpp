// src/program/serve/edp_session.cpp - DeepSeek-V4.1 prefill/decode disaggregation serve loop.
#include "edp_session.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/program/edp_format.hpp"
#include "basalt/program/edp_xfer.hpp"
#include "basalt/protocol.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
                 uint32_t kv_format, int64_t pos, std::vector<uint8_t>& blob, std::string& err) {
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
    info.n_sections = sections;
    return edp::finish(blob, info, err);
}

bool import_blob(basalt::model::ModelSession& sess, const uint8_t* data, size_t n, uint32_t expect_kv,
                 uint32_t expect_layers, uint32_t max_ctx, int64_t& pos_out, int32_t& token_out,
                 std::string& err) {
    edp::Info info;
    std::vector<edp::Section> sections;
    if (!edp::open(data, n, info, sections, err)) return false;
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
    pos_out = pos;
    token_out = info.first_token;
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

bool prefill_prompt(basalt::model::ModelSession& sess, const std::vector<int32_t>& ids,
                    const basalt::kernels::SamplerParams* sampling, int32_t& first_token, int64_t& pos,
                    double& prompt_ms, std::string& err) {
    if (ids.empty()) {
        err = "empty prompt";
        return false;
    }
    const auto t0 = Clock::now();
    pos = 0;
    const size_t n_pre = ids.size() - 1;
    basalt::model::Result r;
    if (n_pre > 0) {
        basalt::model::PrefillRequest pr;
        pr.tokens = ids.data();
        pr.n_tokens = static_cast<int>(n_pre);
        pr.pos = 0;
        pr.rows_after = 0;
        r = sess.prefill_chunk(pr);
        if (!r.ok()) {
            err = r.message;
            return false;
        }
        pos = static_cast<int64_t>(n_pre);
        basalt::protocol::emit("PP %lld %lld %.0f %.1f\n", (long long) pos, (long long) ids.size(),
                               std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), 0.0);
    }
    basalt::model::DecodeRequest dr;
    dr.tokens = ids.data() + n_pre;
    dr.n_tokens = 1;
    dr.pos = pos;
    dr.next_token = &first_token;
    dr.sampling = sampling;
    r = sess.decode_window(dr);
    if (!r.ok()) {
        err = r.message;
        return false;
    }
    ++pos;
    prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    basalt::protocol::emit("PP %lld %lld %.0f %.1f\n", (long long) pos, (long long) ids.size(), prompt_ms,
                           prompt_ms > 0 ? 1000.0 * (double) ids.size() / prompt_ms : 0.0);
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
    for (int i = 0; i < max_new; ++i) {
        basalt::protocol::emit("T %d\n", cur);
        ++made;
        for (int64_t s : stop)
            if (s == cur) {
                finish = "stop";
                decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                return true;
            }
        if (i + 1 >= max_new) break;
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
    decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return true;
}

uint32_t kv_format_id(const std::string& kv) { return kv == "fp16" ? 0u : 1u; }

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
    auto& sess = *started.sessions.front();
    if (const auto r = sess.prepare(); !r.ok()) {
        basalt::log::error("basalt", "edp: %s", r.message.c_str());
        return 1;
    }
    const auto& desc = started.model->desc();
    const uint32_t n_layers = static_cast<uint32_t>(desc.n_layers);
    const uint32_t max_ctx = static_cast<uint32_t>(o.max_context > 0 ? o.max_context : started.model->context());
    const uint32_t kv_fmt = kv_format_id(o.kv);
    const int64_t V = desc.n_vocab;
    // startup.cpp fills eos_ids from the pack when --stop-eos is set and the list was empty.
    const std::vector<int64_t> stop = o.stop_eos ? o.eos_ids : std::vector<int64_t>{};

    basalt::log::info("basalt", "EDP role %s (DS41 hand-off, --spec 0)",
                      o.edp_role == 1 ? "prefill" : "decode");
    // edp_router.wait_ready requires INFO ... edp=<role> before READY.
    basalt::protocol::emit("INFO edp=%s engine=basalt-ds41\n", o.edp_role == 1 ? "prefill" : "decode");
    basalt::protocol::emit("READY %lld stop\n", (long long) max_ctx);

    bool edp_armed = false;
    int64_t edp_pos = 0;
    int32_t edp_token = -1;
    std::vector<int32_t> armed_ids;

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
            const std::string host = rest.substr(0, sp);
            std::vector<uint8_t> blob;
            std::string err;
            if (!edp::tcp_recv(host, static_cast<int>(port), blob, err)) {
                basalt::protocol::emit("ERR EDP pull: %s\n", err.c_str());
                continue;
            }
            int64_t got_pos = 0;
            int32_t got_token = -1;
            if (!import_blob(sess, blob.data(), blob.size(), kv_fmt, n_layers, max_ctx, got_pos, got_token, err)) {
                basalt::protocol::emit("ERR EDP import: %s\n", err.c_str());
                sess.kv_trim(0);
                edp_armed = false;
                continue;
            }
            edp_pos = got_pos;
            edp_token = got_token;
            edp_armed = false;
            armed_ids.clear();
            basalt::log::info("basalt", "EDP imported %zu bytes at position %lld", blob.size(),
                              (long long) got_pos);
            basalt::protocol::emit("EDP_NEED_ARM %lld %d\n", (long long) edp_pos, edp_token);
            continue;
        }

        if (line.rfind("EDP_ARM ", 0) == 0 || line == "EDP_ARM") {
            if (o.edp_role != 2) {
                basalt::protocol::emit("ERR EDP_ARM: this engine was not started with --edp-role decode\n");
                continue;
            }
            if (edp_pos < 1) {
                basalt::protocol::emit("ERR EDP_ARM: pull a hand-off first\n");
                continue;
            }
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
            if (static_cast<int64_t>(ids.size()) != edp_pos) {
                basalt::protocol::emit("ERR EDP_ARM: need %lld prompt ids for this hand-off\n", (long long) edp_pos);
                continue;
            }
            if (const auto r = sess.set_history(ids.data(), static_cast<int64_t>(ids.size())); !r.ok()) {
                basalt::protocol::emit("ERR EDP_ARM: %s\n", r.message.c_str());
                continue;
            }
            armed_ids = std::move(ids);
            edp_armed = true;
            basalt::protocol::emit("EDP_OK %lld %d\n", (long long) edp_pos, edp_token);
            continue;
        }

        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) {
            basalt::protocol::emit("ERR %s\n", perr.c_str());
            continue;
        }
        if (q.has_edp_push && o.edp_role != 1) {
            basalt::protocol::emit("ERR edp_push: start this engine with --edp-role prefill\n");
            continue;
        }
        if (o.edp_role == 1 && !q.has_edp_push) {
            basalt::protocol::emit("ERR EDP prefill needs edp_push=host:port on the GEN line\n");
            continue;
        }
        for (int32_t t : q.ids) {
            if (t < 0 || t >= V) {
                basalt::protocol::emit("ERR token id out of range (vocab %lld)\n", (long long) V);
                goto next_line;
            }
        }
        if (static_cast<int64_t>(q.ids.size()) >= o.max_context) {
            basalt::protocol::emit("ERR prompt exceeds context\n");
            continue;
        }

        {
            basalt::kernels::SamplerParams sampling;
            sampling.greedy = q.temperature <= 0.0f;
            sampling.temperature = sampling.greedy ? 0.0f : q.temperature;
            sampling.top_k = q.top_k > 0 ? q.top_k : 20;
            sampling.top_p = q.top_p;
            sampling.seed = q.seed;
            sampling.draw_drafts = false;

            if (o.edp_role == 1) {
                sess.kv_trim(0);
                int32_t first = -1;
                int64_t pos = 0;
                double prompt_ms = 0;
                std::string err;
                if (!prefill_prompt(sess, q.ids, &sampling, first, pos, prompt_ms, err)) {
                    basalt::protocol::emit("ERR forward: %s\n", err.c_str());
                    sess.kv_trim(0);
                    continue;
                }
                const char* finish = "length";
                int made = 0;
                if (q.max_new >= 1 && first >= 0) {
                    made = 1;
                    basalt::protocol::emit("T %d\n", first);
                    for (int64_t s : stop)
                        if (s == first) finish = "stop";
                }
                std::vector<uint8_t> blob;
                // Export at the prompt length (pos after last prompt token was fed). first_token not yet fed as answer.
                if (!export_blob(sess, first, n_layers, max_ctx, kv_fmt, static_cast<int64_t>(q.ids.size()), blob,
                                 err) ||
                    !edp::tcp_send(q.edp_host, q.edp_port, blob, err)) {
                    basalt::protocol::emit("ERR EDP push: %s\n", err.c_str());
                    sess.kv_trim(0);
                    continue;
                }
                basalt::log::info("basalt", "EDP pushed %zu bytes at position %zu", blob.size(), q.ids.size());
                basalt::protocol::emit("EDP_KV %zu %zu %d\n", blob.size(), q.ids.size(), first);
                sess.kv_trim(0);
                basalt::protocol::emit("DONE %d %zu %.1f 0.0 %s 0 0 0 0 0\n", made, q.ids.size(), prompt_ms, finish);
                continue;
            }

            // decode role
            if (!edp_armed || edp_pos < 1) {
                basalt::protocol::emit("ERR EDP decode worker will not prefill; EDP_PULL and EDP_ARM a hand-off that is a "
                      "prefix of this prompt\n");
                continue;
            }
            // GEN must be prompt ids + first_token
            if (static_cast<int64_t>(q.ids.size()) != edp_pos + 1 || q.ids[static_cast<size_t>(edp_pos)] != edp_token) {
                basalt::protocol::emit("ERR EDP: GEN must be the armed prompt plus the handed-over first token\n");
                continue;
            }
            if (static_cast<int64_t>(armed_ids.size()) != edp_pos) {
                basalt::protocol::emit("ERR EDP: arm the hand-off first\n");
                continue;
            }
            for (int64_t i = 0; i < edp_pos; ++i) {
                if (q.ids[static_cast<size_t>(i)] != armed_ids[static_cast<size_t>(i)]) {
                    basalt::protocol::emit("ERR EDP: GEN prompt does not match the armed hand-off\n");
                    goto next_line;
                }
            }
            {
                const int room = static_cast<int>(o.max_context - static_cast<int64_t>(q.ids.size()));
                const int limit = std::min(q.max_new, std::max(0, room));
                int made = 0;
                const char* finish = "length";
                double decode_ms = 0;
                std::string err;
                if (!decode_continue(sess, q.ids, static_cast<int>(edp_pos), limit, stop, sampling, made, finish,
                                     decode_ms, err)) {
                    basalt::protocol::emit("ERR decode: %s\n", err.c_str());
                    sess.kv_trim(0);
                    edp_armed = false;
                    continue;
                }
                sess.kv_trim(0);
                edp_armed = false;
                armed_ids.clear();
                edp_pos = 0;
                edp_token = -1;
                basalt::protocol::emit("DONE %d %lld 0.0 %.1f %s 0 0 0 0 0\n", made, (long long) (q.ids.size() - 1), decode_ms,
                      finish);
            }
        }
    next_line:;
    }
    return 0;
}

}  // namespace basalt::program::serve
