// src/program/serve/serve_prefill_batch.cpp - single-engine packed prompt bodies.
// Off or --edp-prefill-batch 1 never enters this file's success path: the caller keeps the ordinary admission.
#include "session_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace basalt::program::serve {
namespace {

constexpr int kPackTokens = 8192;

struct PackedReq {
    int slot = -1;
    int max_new = 0;
    float temperature = 0;
    int top_k = 0;
    float top_p = 1;
    uint64_t seed = 0;
    bool seed_given = false;
    std::vector<int32_t> ids;
    std::string raw;
};

bool parse_bgen_text(const std::string& line, PackedReq& out, std::string& err) {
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
        err = "expected BGEN";
        return false;
    }
    char* e = nullptr;
    const long slot = std::strtol(w[1].c_str(), &e, 10);
    const long mn = std::strtol(w[2].c_str(), &e, 10);
    if (slot < 0 || mn < 1) {
        err = "bad BGEN";
        return false;
    }
    out = PackedReq{};
    out.slot = (int) slot;
    out.max_new = (int) mn;
    out.raw = line;
    for (size_t k = 3; k + 1 < w.size(); ++k) {
        const size_t eq = w[k].find('=');
        if (eq == std::string::npos) continue;
        const std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        if (key == "temperature") out.temperature = std::strtof(val.c_str(), nullptr);
        else if (key == "top_k") out.top_k = (int) std::strtol(val.c_str(), nullptr, 10);
        else if (key == "top_p") out.top_p = std::strtof(val.c_str(), nullptr);
        else if (key == "seed") {
            out.seed = std::strtoull(val.c_str(), nullptr, 10);
            out.seed_given = true;
        }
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
        out.ids.push_back((int32_t) v);
        p = (size_t) (ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    if (out.ids.empty()) {
        err = "empty prompt";
        return false;
    }
    return true;
}

int body_cost(const PackedReq& r) {
    const int body = r.ids.empty() ? 0 : (int) r.ids.size() - 1;
    return std::max(1, body);
}

void push_front_lines(Runtime& rt, const std::vector<std::string>& lines) {
    std::lock_guard<std::mutex> lk(rt.in_mu);
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) rt.in_lines.push_front(*it);
    rt.in_cv.notify_all();
}

bool stopped_slot(Runtime& rt, int slot) {
    std::lock_guard<std::mutex> lk(rt.in_mu);
    const std::string want = "BSTOP " + std::to_string(slot);
    for (const std::string& line : rt.in_lines)
        if (line == want) return true;
    return false;
}

}  // namespace

Flow SessionRuntime::packed_prefill_admit(const std::string& first_bgen) {
    // --spec >= 2 keeps the ordinary admission so DSpark drafts stay on the serial path.
    if (o.edp_prefill_batch <= 1 || o.edp_role != 0 || o.spec >= 2) return Flow::proceed;

    PackedReq first;
    std::string err;
    if (!parse_bgen_text(first_bgen, first, err)) return Flow::proceed;

    std::vector<PackedReq> group;
    group.push_back(first);
    int tokens = body_cost(first);
    std::vector<std::string> held_back;
    const int cap = std::min(16, o.edp_prefill_batch);
    // Lines already queued join this batch. more=1 means another admission is on its way, so wait briefly for it.
    // A request that arrives after this batch has started stays for the next one.
    while ((int) group.size() < cap) {
        std::string next;
        if (!try_next_line(next)) {
            if (!admit_hold) break;
            const int got = next_line_within(next, kAdmitHoldMs);
            if (got != 1) break;
        }
        if (next.rfind("BSTOP ", 0) == 0) {
            held_back.push_back(std::move(next));
            continue;
        }
        PackedReq req;
        std::string why;
        if (next.rfind("BGEN ", 0) != 0 || !parse_bgen_text(next, req, why) || req.slot < 0 ||
            req.slot >= (int) bs.size() || bs[(size_t) req.slot].active) {
            held_back.push_back(std::move(next));
            break;
        }
        const int cost = body_cost(req);
        if (tokens + cost > kPackTokens && !group.empty()) {
            held_back.push_back(std::move(next));
            break;
        }
        group.push_back(std::move(req));
        tokens += cost;
        if (cost > kPackTokens) break;
    }
    if (!held_back.empty()) push_front_lines(*this, held_back);

    std::vector<PackedReq> live;
    for (PackedReq& req : group) {
        if (stopped_slot(*this, req.slot) || halted()) {
            std::printf("BADM %d 0\n", req.slot);
            std::fflush(stdout);
            continue;
        }
        live.push_back(std::move(req));
    }
    if (live.size() < 2) {
        // One survivor uses the ordinary admission. Put its BGEN back only when it is not the line already parsed.
        admit_slot = -1;
        if (live.size() == 1 && live[0].raw != first_bgen) {
            push_front_lines(*this, {live[0].raw});
            return Flow::next;
        }
        if (live.empty()) return Flow::next;
        admit_slot = live[0].slot;
        admit_max_new = live[0].max_new;
        return Flow::proceed;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<basalt::model::ModelSession*> sessions;
    std::vector<const int32_t*> body;
    std::vector<int> body_n;
    std::vector<std::vector<int32_t>> bodies(live.size());
    for (size_t i = 0; i < live.size(); ++i) {
        PackedReq& req = live[i];
        const int64_t want = std::min<int64_t>((int64_t) req.ids.size() + 8, o.max_context);
        const auto room = pool_admit(req.slot, want);
        if (!room.ok()) {
            basalt::log::info("basalt serve", "packed prefill has no room for slot %d (%s); reading one at a time",
                              req.slot, room.message.c_str());
            std::vector<std::string> again;
            for (size_t k = i; k < live.size(); ++k) again.push_back(live[k].raw);
            push_front_lines(*this, again);
            admit_slot = -1;
            return Flow::next;
        }
        slot_session(req.slot).kv_trim(0);
        bodies[i].assign(req.ids.begin(), req.ids.end() - (req.ids.size() > 0 ? 1 : 0));
        sessions.push_back(&slot_session(req.slot));
        body.push_back(bodies[i].data());
        body_n.push_back((int) bodies[i].size());
    }

    auto serial_bodies = [&]() -> bool {
        for (size_t i = 0; i < live.size(); ++i) {
            slot_session(live[i].slot).kv_trim(0);
            if (body_n[i] <= 0) continue;
            basalt::model::PrefillRequest pr;
            pr.tokens = body[i];
            pr.n_tokens = body_n[i];
            pr.pos = 0;
            pr.rows_after = 0;
            pr.total_tokens = (int) live[i].ids.size();
            const auto r = slot_session(live[i].slot).prefill_chunk(pr);
            if (!r.ok()) {
                err = r.message;
                return false;
            }
        }
        return true;
    };

    const auto packed = sessions[0]->prefill_bodies_batch(sessions.data(), body.data(), body_n.data(),
                                                          (int) sessions.size(), kPackTokens);
    if (!packed.ok()) {
        basalt::log::info("basalt serve", "packed prefill fell back to one prompt at a time: %s", packed.message.c_str());
        if (!serial_bodies()) {
            std::printf("ERR %s\n", err.c_str());
            std::fflush(stdout);
            admit_slot = -1;
            return Flow::next;
        }
    }

    std::vector<int32_t> first_tok(live.size(), -1);
    std::vector<basalt::kernels::SamplerParams> sampling(live.size());
    std::vector<basalt::model::DecodeRequest> reqs(live.size());
    for (size_t i = 0; i < live.size(); ++i) {
        sampling[i].greedy = live[i].temperature <= 0.0f;
        sampling[i].temperature = sampling[i].greedy ? 0.0f : live[i].temperature;
        sampling[i].top_k = live[i].top_k > 0 ? live[i].top_k : 20;
        sampling[i].top_p = live[i].top_p;
        sampling[i].seed = live[i].seed_given ? live[i].seed : 1;
        sampling[i].draw_drafts = false;
        reqs[i].tokens = live[i].ids.data() + (live[i].ids.size() - 1);
        reqs[i].n_tokens = 1;
        reqs[i].pos = body_n[i];
        reqs[i].next_token = &first_tok[i];
        reqs[i].sampling = &sampling[i];
        slot_sampling[live[i].slot] = sampling[i];
    }
    const auto decoded = sessions[0]->decode_batch(sessions.data(), reqs.data(), (int) sessions.size());
    if (!decoded.ok()) {
        std::printf("ERR %s\n", decoded.message.c_str());
        std::fflush(stdout);
        for (auto* s : sessions) s->kv_trim(0);
        admit_slot = -1;
        return Flow::next;
    }

    const double prompt_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (size_t i = 0; i < live.size(); ++i) {
        PackedReq& req = live[i];
        const int32_t tok = first_tok[i];
        const bool eos = o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) tok) != o.eos_ids.end();
        const bool cancel = stopped_slot(*this, req.slot) || halted();
        std::printf("T %d\n", (int) tok);
        const char* finish = cancel ? "cancel" : eos ? "stop" : "length";
        std::printf("DONE %d %zu %.1f 0.0 %s 0 0 0 0 0 0 0 0.0 %zu 0 1 %.1f\n", 1, req.ids.size(), prompt_ms, finish,
                    req.ids.size(), prompt_ms);
        const bool cont = !cancel && !eos && req.max_new > 1;
        if (cont) {
            BSlot& sl = bs[(size_t) req.slot];
            auto sfx = std::move(sl.sfx);
            sl = BSlot{};
            sl.sfx = std::move(sfx);
            sl.active = true;
            sl.x = tok;
            sl.p = (int64_t) req.ids.size();
            sl.produced = 1;
            sl.max_new = req.max_new;
            sl.t0 = std::chrono::steady_clock::now();
            sl.ids = req.ids;
            sl.cached = false;
            if (lookup_on()) {
                if (!sl.sfx)
                    sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(std::max(1, o.suffix_draft), 64,
                                                                           (size_t) o.max_context + 4096, lookup_fill_cap());
                sl.sfx->sync_and_append(req.ids.data(), req.ids.size(), tok, nullptr);
            }
        } else {
            slot_session(req.slot).kv_trim(0);
        }
        std::printf("BADM %d %d\n", req.slot, cont ? 1 : 0);
        std::fflush(stdout);
    }
    admit_slot = -1;
    basalt::log::info("basalt serve", "packed prefill admitted %zu prompts", live.size());
    return Flow::next;
}

}  // namespace basalt::program::serve
