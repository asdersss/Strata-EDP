// src/models/deepseek41/session_prefill_batch.cpp - several prompt bodies through the layers together.
#include "models/deepseek41/session_internal.hpp"

#include "basalt/models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/prefill_pack.hpp"

namespace basalt::models::deepseek41 {

model::Result Session::prefill_bodies_batch(model::ModelSession* const* sessions, const int32_t* const* tokens,
                                           const int* n, int nseq, int token_budget) {
    if (!sessions || !tokens || !n || nseq < 1) return {model::Status::Error, "deepseek41: packed prefill needs sessions"};
    if (nseq == 1) {
        model::PrefillRequest r;
        r.tokens = tokens[0];
        r.n_tokens = n[0];
        r.pos = 0;
        r.rows_after = 0;
        r.total_tokens = n[0] + 1;
        return sessions[0]->prefill_chunk(r);
    }
    if (split_) {
        // The packed path is the peer and single-card layout. A split run keeps the serial bodies.
        for (int i = 0; i < nseq; ++i) {
            model::PrefillRequest r;
            r.tokens = tokens[i];
            r.n_tokens = n[i];
            r.pos = 0;
            r.rows_after = 0;
            r.total_tokens = n[i] + 1;
            if (model::Result got = sessions[i]->prefill_chunk(r); !got.ok()) return got;
        }
        return {};
    }

    std::vector<Session*> ss((size_t) nseq);
    int packed = 0;
    int longest = 0;
    for (int i = 0; i < nseq; ++i) {
        ss[(size_t) i] = static_cast<Session*>(sessions[i]);
        if (!ss[(size_t) i] || n[i] < 0) return {model::Status::Error, "deepseek41: packed prefill session is missing"};
        packed += n[i];
        longest = std::max(longest, n[i]);
    }
    const int budget = token_budget > 0 ? token_budget : prefillp::kPackTokenBudget;
    if (packed > budget && nseq > 1) {
        // The caller splits by the budget. A group that still exceeds it is read serially rather than sized past the plan.
        for (int i = 0; i < nseq; ++i) {
            model::PrefillRequest r;
            r.tokens = tokens[i];
            r.n_tokens = n[i];
            r.pos = 0;
            r.rows_after = 0;
            r.total_tokens = n[i] + 1;
            if (model::Result got = sessions[i]->prefill_chunk(r); !got.ok()) return got;
        }
        return {};
    }

    auto close_followers = [&] {
        for (int i = 1; i < nseq; ++i) {
            for (int c = 0; c < ss[(size_t) i]->nc_; ++c)
                if (ss[(size_t) i]->op_[(size_t) c]) ss[(size_t) i]->op_[(size_t) c]->close_batch();
        }
    };
    auto serial = [&]() -> model::Result {
        close_followers();
        for (int i = 0; i < nseq; ++i) {
            ss[(size_t) i]->kv_trim(0);
            model::PrefillRequest r;
            r.tokens = tokens[i];
            r.n_tokens = n[i];
            r.pos = 0;
            r.rows_after = 0;
            r.total_tokens = n[i] + 1;
            if (model::Result got = ss[(size_t) i]->prefill_chunk(r); !got.ok()) return got;
        }
        return {};
    };

    std::string err;
    for (int i = 0; i < nseq; ++i) {
        Session* s = ss[(size_t) i];
        s->sync_rewind(0);
        s->settle_tier();
        s->forget_tier_use();
        s->in_prompt_ = false;
        if (n[i] > 0 && !s->ensure_positions(n[i], err)) return s->positions_failed(err);
        if (s->drafter_) {
            std::string fe;
            if (!s->flush_features(0, fe)) return {model::Status::Error, fe};
        }
    }

    // Follower attention workspaces. The leader's come with its prompt path.
    const uint64_t attn_need =
        (uint64_t) std::max(0, nseq - 1) * (attn_batch_fixed_bytes(ss[0]->m_.cache_format()) +
                                            (uint64_t) std::max(1, longest) * attn_batch_token_bytes());
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (core::device_memory(m_.card_device(0), free_b, total_b, why) && free_b < attn_need + prefillp::kMargin) {
        basalt::log::info("basalt deepseek41",
                          "packed prefill of %d prompts needs more attention memory than is free; reading one at a time",
                          nseq);
        return serial();
    }
    for (int i = 1; i < nseq; ++i) {
        for (int c = 0; c < ss[(size_t) i]->nc_; ++c) {
            if (!ss[(size_t) i]->op_[(size_t) c]->open_batch(std::max(1, n[i]), err)) {
                basalt::log::info("basalt deepseek41", "packed prefill attention workspace failed (%s); reading one at a time",
                                  err.c_str());
                return serial();
            }
        }
    }

    const int plan = std::min(std::max(packed, 1), std::min(budget, prefillp::kMaxChunk));
    if (plan > prefillp::kShortPrompt) release_short_prompt();
    for (int i = 1; i < nseq; ++i) {
        if (ss[(size_t) i]->prefill_) ss[(size_t) i]->close_prompt_path();
    }
    open_prompt_path(plan);
    if (plan >= session_detail::kLendTierTokens) lend_tiers(prefill_lend_bytes(plan));
    if (!prefill_ && !make_prefill_fit(plan, err)) {
        err.clear();
        lend_tiers();
        if (!make_prefill_fit(plan, err)) {
            basalt::log::info("basalt deepseek41", "packed prefill workspaces did not fit (%s); reading one at a time",
                              err.c_str());
            close_prompt_path();
            return serial();
        }
    }

    std::vector<Prefill::PackSeq> pack((size_t) nseq);
    for (int i = 0; i < nseq; ++i) {
        pack[(size_t) i].ops[0] = ss[(size_t) i]->op_[0].get();
        pack[(size_t) i].ops[1] = ss[(size_t) i]->op_[1] ? ss[(size_t) i]->op_[1].get() : ss[(size_t) i]->op_[0].get();
        pack[(size_t) i].tokens = tokens[i];
        pack[(size_t) i].n = n[i];
        pack[(size_t) i].hist = &ss[(size_t) i]->hist_;
    }

    if (drafter_ || ss[0]->drafter_) {
        prefill_->pack_layer_tap = [&](int il, int seq, const float* x, int T, void* st) {
            Session* s = ss[(size_t) seq];
            if (!s->drafter_) return;
            const int card = m_.card_of(il);
            if (il == s->feat_first_on_[(size_t) card] && card == s->drafter_card_) s->drafter_->after_staging(st);
            const int slot = s->drafter_->feature_slot(il);
            if (slot < 0) return;
            s->tap_rows_ = std::min(T, kDsparkWindow);
            const size_t n_embd = (size_t) g_.n_embd;
            dspark_hc_mean(x + (size_t) (T - s->tap_rows_) * kHcMult * n_embd, s->tap_rows_, (int) n_embd,
                           s->dfeat_on(card) + (size_t) slot * n_embd, s->drafter_->feature_floats(), st);
        };
        prefill_->pack_chunk_done = [&](int seq, int T, int64_t pos0, std::string& e) {
            Session* s = ss[(size_t) seq];
            if (!s->drafter_) return true;
            s->staged_ = false;
            s->feat_pos0_ = pos0 + T - s->tap_rows_;
            s->feat_n_ = s->tap_rows_;
            s->tap_rows_ = 0;
            return s->flush_features(pos0 + T, e);
        };
    }

    const bool ok = prefill_->run_packed(pack.data(), nseq, err);
    prefill_->pack_layer_tap = nullptr;
    prefill_->pack_chunk_done = nullptr;
    if (!ok) {
        basalt::log::info("basalt deepseek41", "packed prefill failed (%s); reading one at a time", err.c_str());
        close_prompt_path();
        return serial();
    }
    for (int i = 0; i < nseq; ++i) {
        ss[(size_t) i]->kv_valid_ = (int64_t) ss[(size_t) i]->hist_.size();
        ss[(size_t) i]->in_prompt_ = false;
        ss[(size_t) i]->end_prompt();
    }
    close_prompt_path();
    close_followers();
    return {};
}

}  // namespace basalt::models::deepseek41
