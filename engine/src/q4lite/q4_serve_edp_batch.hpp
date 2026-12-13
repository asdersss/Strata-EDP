// src/q4lite/q4_serve_edp_batch.hpp - EDP prefill of several prompts in one worker.
//
// Opt-in: --edp-prefill-batch N with --serve --edp-role prefill. N is 2..16. The default (the flag absent, or 1)
// stays in q4_serve.hpp and reads one prompt at a time.
//
//   EBATCH <n>
//   GEN <max_new> ... edp_push=127.0.0.1:PORT <ids>     (n of these, each with its own port)
//
// Prompts of the same length are read together through forward_segments (the same joint prefill as the
// single-engine batch slots), and only on a pass whose slices match. Prompts of different lengths are read one
// after another with forward() on each slot, the same chunks a lone prompt uses. A shared forward of a short
// prompt and a long one left the short prompt's snapshot disagreeing with reading that prompt alone. Each prompt
// lives in its own slot. When its last token has been read, that slot is sampled and exported as its own EDP1
// snapshot, pushed to that GEN's port. Decode is unchanged: one snapshot, one sequence.
//
// A single GEN line, including the only request that arrived, uses forward() on slot 0. That is the same prefill
// as a worker that was not started with this flag.
//
// MTP and DFlash2 are refused at startup. The drafter holds one sequence, and priming it inside the joint forward
// would be a different piece of work. DFlash2 batched prefill is not part of this step. --layer-split and
// --parallel are refused with this flag as well.
#pragma once

#include "q4_serve.hpp"
#include "strata/q4lite/q4_edp_prefill_batch.hpp"

#include <string>
#include <vector>

namespace strata::q4lite {

inline int q4_serve_edp_batch(Q4Engine& E, const ServeCfg& cfg) {
    using namespace serve_detail;
    const int V = cfg.vocab, max_ctx = cfg.max_ctx, slots = E.slots();
    std::string err;
    proto("INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite backend=cuda model=%s layers=%d vocab=%d chunk=%d session_reuse=1 tier=%s vram_ranks=%d host_ranks=%d spec=off images=%d loop=0 edp_prefill_batch=%d%s",
          cfg.model_base.c_str(), cfg.layers, V, cfg.chunk, cfg.tier.c_str(), cfg.vram_ranks, cfg.host_ranks,
          cfg.vision && E.mm_enabled() ? 1 : 0, cfg.edp_prefill_batch, cfg.extra_info.c_str());
    proto("READY %d stop", max_ctx);

    LineInput in;
    in.start();
    std::string line;
    std::vector<int> cnt;

    auto is_eos = [&](int t) { return std::find(cfg.eos.begin(), cfg.eos.end(), t) != cfg.eos.end(); };
    auto reset_slots = [&](int n) {
        for (int k = 0; k < n; ++k) {
            E.select_slot(k);
            E.reset();
        }
        E.select_slot(0);
    };
    auto bad_request = [&](const GenReq& q, std::string& why) -> bool {
        if (!q.has_edp_push) { why = "EDP prefill needs edp_push=host:port on the GEN line"; return true; }
        if (q.has_image) { why = "EDP: pictures are not handed over in this version"; return true; }
        if (q.loop_passes != 0) { why = "EDP batched prefill does not take loop_passes"; return true; }
        const int T0 = static_cast<int>(q.ids.size());
        if (T0 < 1) { why = "empty prompt"; return true; }
        if (T0 >= max_ctx) { why = "prompt exceeds context"; return true; }
        for (int t : q.ids) if (t < 0 || t >= V) { why = "token id out of range"; return true; }
        return false;
    };

    struct Item {
        GenReq q;
        std::vector<float> lg;
        int token = -1;
        const char* finish = "length";
        int made = 0;
        double prompt_ms = 0;
        bool have_logits = false;
    };

    auto sample_item = [&](Item& item) {
        const int T0 = static_cast<int>(item.q.ids.size());
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(item.q.max_new, std::max(0, room));
        if (limit < 1) return;
        if (!item.have_logits || item.lg.size() < static_cast<size_t>(V) || !finite_row(item.lg.data(), V)) {
            item.finish = "nonfinite";
            return;
        }
        std::mt19937_64 rng(item.q.seed ? item.q.seed : std::random_device{}());
        apply_penalties(item.lg.data(), V, item.q, item.q.ids, cnt);
        item.token = pick(item.lg.data(), V, item.q, rng);
        item.made = 1;
        if (is_eos(item.token)) item.finish = "stop";
    };

    // `framed` is an EBATCH item (EITEM before the usual lines). A lone GEN stays the lines q4_serve.hpp already prints.
    auto export_item = [&](Item& item, int slot, bool framed) -> bool {
        const int T0 = static_cast<int>(item.q.ids.size());
        auto done_line = [&]() {
            if (framed) proto("EITEM %d", slot);
            if (item.token >= 0 && std::string(item.finish) != "nonfinite") proto("T %d", item.token);
            proto("DONE %d %d %.1f 0.0 %s 0 0 0 0 0", std::string(item.finish) == "nonfinite" ? 0 : item.made, T0, item.prompt_ms, item.finish);
        };
        if (std::string(item.finish) == "nonfinite") {
            done_line();
            return true;
        }
        E.select_slot(slot);
        std::vector<uint8_t> blob;
        if (!E.edp_export(blob, item.token, err) || !edp_tcp_send(item.q.edp_host, item.q.edp_port, blob, err)) {
            proto("ERR EDP push: %s", err.c_str());
            return false;
        }
        const int at = E.pos();
        std::fprintf(stderr, "q4-lite: EDP pushed %zu bytes at position %d (prefill slot %d)\n", blob.size(), at, slot);
        if (framed) proto("EITEM %d", slot);
        if (item.token >= 0) proto("T %d", item.token);
        proto("EDP_KV %zu %d %d", blob.size(), at, item.token);
        proto("DONE %d %d %.1f 0.0 %s 0 0 0 0 0", item.made, T0, item.prompt_ms, item.finish);
        return true;
    };

    // One prompt, slot 0, forward(). The same prefill a worker without this flag runs.
    // 0: the reply is complete. 1: the forward failed and the process should exit. 2: ERR is already printed; stay up.
    auto prefill_one = [&](Item& item) -> int {
        E.select_slot(0);
        E.reset();
        const GenReq& q = item.q;
        const int T0 = static_cast<int>(q.ids.size());
        const double t0 = now_s();
        int done = 0;
        while (done < T0) {
            const int n = std::min(cfg.chunk, T0 - done);
            const bool last = done + n >= T0;
            if (!last) E.hint_next(q.ids.data() + done + n, std::min(cfg.chunk, T0 - done - n));
            item.lg.clear();
            if (!E.forward(q.ids.data() + done, n, last ? 1 : 0, last ? &item.lg : nullptr, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            done += n;
            if (!last && in.stop.load()) {
                in.stop.store(false);
                item.prompt_ms = (now_s() - t0) * 1000.0;
                proto("DONE 0 %d %.1f 0.0 cancel 0 0 0 0 0", T0, item.prompt_ms);
                E.select_slot(0);
                E.reset();
                return 0;
            }
        }
        item.have_logits = true;
        item.prompt_ms = (now_s() - t0) * 1000.0;
        sample_item(item);
        const bool pushed = export_item(item, 0, false);
        E.select_slot(0);
        E.reset();
        return pushed ? 0 : 2;
    };

    // One prompt on one slot, forward(), the same chunks prefill_one uses. The slot was reset with the batch.
    // 0: the prompt is read. 1: the forward failed and the process should exit. 2: STOP; the caller fails the batch.
    auto prefill_slot = [&](Item& item, int slot) -> int {
        E.select_slot(slot);
        const GenReq& q = item.q;
        const int T0 = static_cast<int>(q.ids.size());
        int done = 0;
        while (done < T0) {
            if (in.stop.load()) return 2;
            const int ntok = std::min(cfg.chunk, T0 - done);
            const bool last = done + ntok >= T0;
            if (!last) E.hint_next(q.ids.data() + done + ntok, std::min(cfg.chunk, T0 - done - ntok));
            item.lg.clear();
            if (!E.forward(q.ids.data() + done, ntok, last ? 1 : 0, last ? &item.lg : nullptr, err)) {
                proto("ERR forward: %s", err.c_str());
                return 1;
            }
            done += ntok;
        }
        item.have_logits = true;
        return 0;
    };

    auto prefill_many = [&](std::vector<Item>& items) -> bool {
        const int n = static_cast<int>(items.size());
        reset_slots(n);
        std::vector<EdpPrefillCursor> cursors(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) cursors[static_cast<size_t>(i)] = EdpPrefillCursor{i, 0, static_cast<int>(items[static_cast<size_t>(i)].q.ids.size())};
        const double t0 = now_s();
        bool cancelled = false;
        // Different lengths never share forward_segments. Each prompt uses the single-prompt chunks.
        if (!edp_prefill_same_length(cursors)) {
            for (int i = 0; i < n && !cancelled; ++i) {
                const int rc = prefill_slot(items[static_cast<size_t>(i)], i);
                if (rc == 1) { reset_slots(n); return false; }
                if (rc == 2) cancelled = true;
            }
        }
        while (!cancelled && edp_prefill_same_length(cursors)) {
            bool any = false;
            for (const EdpPrefillCursor& cursor : cursors) any = any || cursor.done < cursor.goal;
            if (!any) break;
            if (in.stop.load()) { cancelled = true; break; }
            std::vector<EdpPrefillSlice> pass;
            if (!plan_edp_prefill_pass(cursors, cfg.chunk, pass)) {
                proto("ERR EDP batch: a prompt made no progress");
                reset_slots(n);
                return true;
            }
            // A pass that would finish one prompt and not the others, or mix slice lengths, reads each slice
            // with forward() on that slot. Equal slices that all finish or all continue stay on forward_segments.
            if (!edp_prefill_joint_pass(pass)) {
                for (const EdpPrefillSlice& slice : pass) {
                    if (in.stop.load()) { cancelled = true; break; }
                    E.select_slot(slice.slot);
                    Item& item = items[static_cast<size_t>(slice.slot)];
                    const int* ids = item.q.ids.data() + slice.begin;
                    if (slice.want) item.lg.clear();
                    if (!E.forward(ids, slice.n, slice.want ? 1 : 0, slice.want ? &item.lg : nullptr, err)) {
                        proto("ERR forward: %s", err.c_str());
                        reset_slots(n);
                        return false;
                    }
                    if (slice.want) item.have_logits = true;
                }
                if (!cancelled) edp_prefill_advance(cursors, pass);
                continue;
            }
            std::vector<int> slots_v, lens, want, flat;
            for (const EdpPrefillSlice& slice : pass) {
                slots_v.push_back(slice.slot);
                lens.push_back(slice.n);
                want.push_back(slice.want);
                const std::vector<int>& ids = items[static_cast<size_t>(slice.slot)].q.ids;
                flat.insert(flat.end(), ids.begin() + slice.begin, ids.begin() + slice.begin + slice.n);
            }
            std::vector<float> jl;
            if (!E.forward_segments(slots_v.data(), lens.data(), want.data(), static_cast<int>(slots_v.size()), flat.data(), &jl, err)) {
                proto("ERR forward: %s", err.c_str());
                reset_slots(n);
                return false;
            }
            int row = 0;
            for (const EdpPrefillSlice& slice : pass) {
                if (!slice.want) continue;
                if (jl.size() < static_cast<size_t>(row + 1) * static_cast<size_t>(V)) {
                    proto("ERR forward: the joint prefill did not return a logits row");
                    reset_slots(n);
                    return false;
                }
                const float* src = jl.data() + static_cast<size_t>(row) * static_cast<size_t>(V);
                items[static_cast<size_t>(slice.slot)].lg.assign(src, src + V);
                items[static_cast<size_t>(slice.slot)].have_logits = true;
                ++row;
            }
            edp_prefill_advance(cursors, pass);
        }
        const double ms = (now_s() - t0) * 1000.0;
        if (cancelled) {
            in.stop.store(false);
            proto("ERR EDP batch cancelled");
            reset_slots(n);
            return true;
        }
        for (Item& item : items) {
            item.prompt_ms = ms;
            sample_item(item);
        }
        bool any_bad = false;
        for (const Item& item : items) any_bad = any_bad || std::string(item.finish) == "nonfinite";
        if (any_bad) {
            // No snapshot is pushed. A non-finite row would not match a solo prefill, and the router
            // fails this batch instead of mixing a good snapshot with a bad one.
            proto("ERR EDP batch: non-finite logits");
            reset_slots(n);
            return true;
        }
        for (int i = 0; i < n; ++i) {
            if (!export_item(items[static_cast<size_t>(i)], i, true)) {
                reset_slots(n);
                return true;   // the ERR line is already out; stay up for the next batch
            }
        }
        proto("EBATCH_DONE %d", n);
        reset_slots(n);
        return true;
    };

    auto parse_item = [&](const std::string& text, GenReq& q, std::string& why) -> bool {
        return parse_gen(text, q, why) && !bad_request(q, why);
    };

    for (;;) {
        if (!in.next(line)) break;
        if (line == "QUIT") break;
        if (line.empty()) continue;
        in.stop.store(false);
        if (line.rfind("GEN ", 0) == 0) {
            Item item;
            std::string why;
            if (!parse_item(line, item.q, why)) { proto("ERR %s", why.c_str()); continue; }
            if (prefill_one(item) == 1) return 1;
            continue;
        }
        if (line.rfind("EBATCH ", 0) == 0) {
            char* end = nullptr;
            const long n = std::strtol(line.c_str() + 7, &end, 10);
            if (end == line.c_str() + 7 || *end != '\0' || n < 1) {
                proto("ERR EBATCH: need a count from 1 to %d", slots);
                continue;
            }
            // The following lines belong to this batch even when the count is refused, so they are not run as later GENs.
            std::vector<std::string> texts;
            bool eof = false;
            for (long i = 0; i < n; ++i) {
                if (!in.next(line)) { eof = true; break; }
                texts.push_back(std::move(line));
            }
            if (eof) return 0;
            if (n > slots) {
                proto("ERR EBATCH: need 1..%d prompts (this worker was started with --edp-prefill-batch %d)", slots, cfg.edp_prefill_batch);
                continue;
            }
            std::vector<Item> items(static_cast<size_t>(n));
            std::string why;
            int bad = -1;
            for (int i = 0; i < static_cast<int>(n); ++i) {
                if (bad < 0 && !parse_item(texts[static_cast<size_t>(i)], items[static_cast<size_t>(i)].q, why)) bad = i;
            }
            if (bad >= 0) { proto("ERR EBATCH item %d: %s", bad, why.c_str()); continue; }
            if (n == 1) {
                const int rc = prefill_one(items[0]);
                if (rc == 1) return 1;
                if (rc == 0) proto("EBATCH_DONE 1");
                continue;
            }
            if (!prefill_many(items)) return 1;
            continue;
        }
        proto("ERR expected: GEN or EBATCH <n>, or QUIT");
    }
    return 0;
}

}  // namespace strata::q4lite
