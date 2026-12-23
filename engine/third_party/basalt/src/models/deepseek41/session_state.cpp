// src/models/deepseek41/session_state.cpp - Session state: running state, memory limits, expert counts and map, cell save and restore, KV trim and room.
#include "models/deepseek41/session_internal.hpp"

#include "basalt/program/edp_format.hpp"

#include <cstring>

namespace basalt::models::deepseek41 {

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (!ops_) return {model::Status::NotImplemented, "no state yet"};
    if (save) {
        if (!prefillp::may_save(pos, whole_from_)) return {model::Status::Error, kSkippedRows};
        sync_rewind(pos);
    }
    op_[(size_t) 0]->turn_regions(s.regions);
    s.stream = stream_on(0);
    if (split_) {   // the head card's pieces follow the others in the checkpoint's bytes, moved on their own card
        op_[(size_t) head_]->turn_regions(s.peer_regions);
        s.peer_stream = stream_on(head_);
        s.peer_device = cs_[(size_t) head_].dev;
    }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    if (pos > kv_valid_) return {model::Status::Error, "deepseek41: cannot restore running state past valid KV cells"};
    for (int c = 0; c < nc_; ++c) op_[(size_t) c]->turn_restored();
    whole_from_ = 0;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    feat_n_ = 0;
    staged_ = false;
    last_drawn_.drawn = false;
    if (drafter_) drafter_->forget_from(dwin_, pos);
    return {};
}

model::Result Session::edp_flush_drafter(int64_t pos) {
    if (!drafter_ || max_window() <= 1) return {};
    std::string err;
    if (!flush_features(pos, err)) return {model::Status::Error, err.empty() ? "deepseek41: flushing drafter features failed" : err};
    return {};
}

model::Result Session::edp_export_drafter(int64_t pos, std::vector<uint8_t>& meta, std::vector<std::vector<uint8_t>>& rings) {
    meta.clear();
    rings.clear();
    if (!edp_has_drafter()) return {};
    if (const auto r = edp_flush_drafter(pos); !r.ok()) return r;
    std::vector<int64_t> ring_pos;
    std::vector<std::vector<uint16_t>> host_rings;
    std::string err;
    if (!drafter_->save_window(dwin_, ring_pos, host_rings, err))
        return {model::Status::Error, err.empty() ? "deepseek41: saving drafter rings failed" : err};
    if ((int) ring_pos.size() != drafter_->window_slots() || (int) host_rings.size() != drafter_->stages())
        return {model::Status::Error, "deepseek41: drafter ring geometry does not match the snapshot format"};
    meta.clear();
    basalt::program::edp::put_u16(meta, static_cast<uint16_t>(max_window()));
    basalt::program::edp::put_u16(meta, 0);
    basalt::program::edp::put_u16(meta, static_cast<uint16_t>(drafter_->stages()));
    basalt::program::edp::put_u16(meta, static_cast<uint16_t>(drafter_->window_slots()));
    basalt::program::edp::put_u16(meta, static_cast<uint16_t>(drafter_->latent()));
    basalt::program::edp::put_u16(meta, 0);
    basalt::program::edp::put_i32(meta, dwin_);
    basalt::program::edp::put_u32(meta, static_cast<uint32_t>(ring_pos.size()));
    for (int64_t p : ring_pos) basalt::program::edp::put_i64(meta, p);
    rings.resize(host_rings.size());
    for (size_t l = 0; l < host_rings.size(); ++l) {
        const auto* bytes = reinterpret_cast<const uint8_t*>(host_rings[l].data());
        rings[l].assign(bytes, bytes + host_rings[l].size() * sizeof(uint16_t));
    }
    return {};
}

model::Result Session::edp_import_drafter(int64_t pos, const uint8_t* meta, uint32_t meta_n, const uint8_t* const* rings,
                                         const uint32_t* ring_n, int n_rings) {
    (void) pos;
    if (!edp_has_drafter()) return {model::Status::Error, "deepseek41: this worker has no DSpark drafter for the hand-off"};
    if (meta == nullptr || meta_n < basalt::program::edp::kDsparkMetaHeadBytes)
        return {model::Status::Error, "edp: DSpark meta is too short"};
    const uint16_t spec = basalt::program::edp::load_u16(meta);
    const uint16_t flags = basalt::program::edp::load_u16(meta + 2);
    const uint16_t stages = basalt::program::edp::load_u16(meta + 4);
    const uint16_t slots = basalt::program::edp::load_u16(meta + 6);
    const uint16_t latent = basalt::program::edp::load_u16(meta + 8);
    const uint16_t pad = basalt::program::edp::load_u16(meta + 10);
    const uint32_t n_pos = basalt::program::edp::load_u32(meta + 16);
    if (flags != 0 || pad != 0) return {model::Status::Error, "edp: DSpark meta flags are not zero"};
    if (spec != static_cast<uint16_t>(max_window()))
        return {model::Status::Error, "edp: --spec does not match this hand-off"};
    if (stages != static_cast<uint16_t>(drafter_->stages()) || slots != static_cast<uint16_t>(drafter_->window_slots()) ||
        latent != static_cast<uint16_t>(drafter_->latent()))
        return {model::Status::Error, "edp: DSpark ring geometry does not match this worker"};
    if (n_pos != slots || meta_n != basalt::program::edp::dspark_meta_bytes(slots))
        return {model::Status::Error, "edp: DSpark meta size does not match its geometry"};
    if (n_rings != stages || rings == nullptr || ring_n == nullptr)
        return {model::Status::Error, "edp: DSpark hand-off is missing a stage ring"};
    const uint32_t want = static_cast<uint32_t>(slots) * static_cast<uint32_t>(latent) * 2u;
    std::vector<int64_t> ring_pos((size_t) slots);
    for (uint16_t i = 0; i < slots; ++i) ring_pos[i] = basalt::program::edp::load_i64(meta + basalt::program::edp::kDsparkMetaHeadBytes + i * 8);
    std::vector<std::vector<uint16_t>> host_rings((size_t) stages);
    for (int l = 0; l < n_rings; ++l) {
        if (rings[l] == nullptr || ring_n[l] != want)
            return {model::Status::Error, "edp: DSpark ring size does not match its geometry"};
        host_rings[(size_t) l].resize((size_t) slots * (size_t) latent);
        std::memcpy(host_rings[(size_t) l].data(), rings[l], want);
    }
    std::string err;
    if (!drafter_->restore_window(dwin_, ring_pos, host_rings, err))
        return {model::Status::Error, err.empty() ? "deepseek41: restoring drafter rings failed" : err};
    feat_n_ = 0;
    staged_ = false;
    return {};
}

model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t[2] = {nullptr, nullptr};
    for (int c = 0; c < nc_; ++c) {
        t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
    }
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    release_short_prompt();
    expert_slots = 0;
    if (low) {
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            t[c]->lend_all();
        }
    } else {
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!t[c]->reclaim(e)) return {model::Status::Error, e};
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            t[c]->grow_start();
        }
        bool grew = true;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!t[c]->grow_finish()) grew = false;
        }
        if (!grew) return {model::Status::Error, "failed to grow the VRAM expert tiers"};
    }
    for (int c = 0; c < nc_; ++c) expert_slots += t[c]->gpu_slots();
    return {};
}

model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t[2] = {nullptr, nullptr};
    for (int c = 0; c < nc_; ++c) {
        t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
    }
    for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
    release_short_prompt();
    expert_slots = 0;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        if (!t[c]->replan(mib, e)) return {model::Status::Error, e};
        expert_slots += t[c]->gpu_slots();
    }
    return {};
}

Session::ExpertCounts Session::expert_counts() const { return core::tier_counts(tiers()); }

std::vector<Session::CardExperts> Session::experts_by_card() const { return core::tier_cards(tiers()); }

double Session::off_card_expert_share() const {
    const int64_t total = (int64_t) g_.n_layers * (int64_t) g_.n_expert;
    if (total <= 0) return 0.0;
    int64_t on_card = 0;
    for (const core::ExpertTier* t : tiers())
        if (t != nullptr) on_card += t->gpu_slots();
    return std::clamp((double) (total - on_card) / (double) total, 0.0, 1.0);
}

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return core::tier_map(tiers(), total, homes, routed);
}

std::string Session::info_words() const {
    const std::string kv = m_.cache_format() == CacheFormat::Fp8 ? "kv=fp8+fp4" : "kv=fp16";
    const std::string words = core::tier_info_words(tiers(), kv);
    // the caches grow with the conversation: a whole context's bytes beyond what the load reported
    const std::string room = m_.context_room() > 0
        ? " " + core::kv_room_word(core::LoadProgress::cuda(0), m_.context_room(), m_.context()) : std::string();
    return (words.empty() ? kv : words) + room;
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) n += op_[(size_t) c]->cache_bytes(positions);
    return n;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    std::string e;
    std::vector<core::ConversationKv> part;
    if (!op_[(size_t) 0]->save_cache(stream_on(0), positions, kv, e)) return {model::Status::Error, e};
    if (split_) {   // each card saves its own caches, in the global layer order the two lists keep together
        if (!op_[(size_t) head_]->save_cache(stream_on(head_), positions, part, e)) return {model::Status::Error, e};
        kv.insert(kv.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
    }
    return {};
}

// The tokens below `positions` come back with them, so the n-gram history is the caller's `tokens`.
model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (!ops_) return {model::Status::Error, "no state yet"};
    std::string e;
    if (!ensure_positions(positions, e)) return {model::Status::Error, e};
    if (!op_[(size_t) 0]->restore_cache(stream_on(0), kv, e)) return {model::Status::Error, e};
    if (split_) {
        size_t n0 = 0;
        for (int il = 0; il < g_.n_layers; ++il)
            if (m_.card_of(il) == 0 && ctxp::owns_cache(il, g_.compress_ratio[(size_t) il])) ++n0;
        const size_t at = std::min(n0, kv.size());
        const std::vector<core::ConversationKv> head_kv(kv.begin() + (ptrdiff_t) at, kv.end());
        if (!op_[(size_t) head_]->restore_cache(stream_on(head_), head_kv, e)) return {model::Status::Error, e};
    }
    cells_restored(positions);
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || !copies_cells() || !ops_ || !src->ops_ ||
        positions <= 0 || positions > src->kv_valid_)
        return false;
    for (int c = 0; c < nc_; ++c)
        if (!op_[c] || !src->op_[c]) return false;
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::Error, "deepseek41: invalid source for slot checkpoint"};
    const auto& src = static_cast<const Session&>(from);
    std::string err;
    if (!ensure_positions(positions, err)) return {model::Status::Error, err};
    for (int c = 0; c < nc_; ++c) {
        if (!op_[c]->copy_prefix(*src.op_[c], positions, src.stream_on(c), stream_on(c), err)) {
            kv_valid_ = 0;
            return {model::Status::Error, err.empty() ? "deepseek41: copying a slot checkpoint failed" : err};
        }
    }
    cells_restored(positions);
    return {};
}

void Session::cells_restored(int64_t positions) {
    kv_valid_ = positions;
    feat_n_ = 0;
    staged_ = false;
    last_drawn_.drawn = false;
    has_sampling_ = false;
    if (drafter_) drafter_->reset(dwin_);
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    if (prefill_) prefill_->cancel_ahead();
    hist_.assign(tokens, tokens + n);
    return {};
}

void Session::kv_trim(int64_t positions) {
    const int64_t keep = std::max<int64_t>(0, positions);
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        op_[(size_t) c]->trim_to(keep);
    }
    kv_valid_ = std::min(kv_valid_, keep);
    if ((int64_t) hist_.size() > keep) {
        hist_.resize((size_t) keep);
        if (keep < whole_from_) whole_from_ = 0;
        feat_n_ = 0;
        staged_ = false;
        last_drawn_.drawn = false;
        if (drafter_) drafter_->forget_from(dwin_, keep);
    }
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool(0).pool;
    uint64_t backed = 0;
    for (const CardKv& c : kv_by_card()) backed += c.bytes;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) backed / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (positions > m_.context()) return 0;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    std::array<core::KvCardNeed, 2> cards{};
    size_t n = 0;
    for (int c = 0; c < nc_; ++c) {
        if (!op_[(size_t) c] || !other->op_[(size_t) c]) continue;
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const std::lock_guard<std::mutex> lk(shared.mu);
        cards[n++] = {op_[(size_t) c]->kv_growth(positions), shared.pool.free(), other->op_[(size_t) c]->kv_pool_held()};
    }
    return core::kv_pool_fits_after(cards.data(), n);
}

// Each card's expert tier wants the slots that caches closed back (core::ExpertTier::closed_wanted).
uint64_t Session::kv_room_wanted(int64_t) {
    uint64_t want = 0;
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        size_t free_b = 0, total_b = 0;
        if (t && basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
    }
    return want;
}

// Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): the tiers' closed slots
// open again.
void Session::kv_room_take() {
    std::string e;
    for (int c = 0; c < nc_; ++c) {
        core::OnDevice here(cs_[(size_t) c].dev);
        core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
        if (!t || t->closed_wanted(0) == 0) continue;
        cudaDeviceSynchronize();
        if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
        t->grow();
    }
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < nc_; ++c)
        if (op_[(size_t) c]) out.push_back({m_.card_device(c), op_[(size_t) c]->kv_backing()});
    return out;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
    return out;
}

}  // namespace basalt::models::deepseek41
