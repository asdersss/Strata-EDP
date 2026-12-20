// include/strata/q4lite/q4_prefix_cache.hpp - Phase 0 prefix cache: longest-prefix match and the 3-checkpoint policy.
//
// CPU only. The CUDA engine copies the compact running state; this header decides which checkpoint, if any, a new
// prompt may resume from. A mismatch of tokens, KV format, or model identity returns resume 0 (cold prefill).
//
// The positional / running-state split and the three-checkpoint policy follow jesdga95/basalt (MIT):
//   positional state (QSA K/V, pooled indexer keys) is append-only: rewind sets n_past = p and writes from p onward;
//   running state (GDN S + conv history, indexer tail / dead / block position, PLE history and last two ids, SealKV aux)
//   cannot be rewound, so a checkpoint copies only that compact set.
// Session-hydration hygiene (fingerprint + exact token ids, cold fallback) follows the engine-tuning-kit notes.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::q4lite {

inline constexpr int kPrefixCheckpointsDefault = 3;
inline constexpr int kPrefixCheckpointsMax = 3;

// Qwen4-35B-A3B geometry used for the documented checkpoint size. Runtime sizes come from the loaded model.
inline constexpr int kQ4LiteGdnLayers = 30;
inline constexpr int kQ4LiteAttnLayers = 10;
inline constexpr int kQ4LiteGdnHv = 32;
inline constexpr int kQ4LiteGdnS = 128;
inline constexpr int kQ4LiteConvDim = 8192;
inline constexpr int kQ4LiteConvK = 4;
inline constexpr int kQ4LiteIxD = 128;
inline constexpr int kQ4LiteIxGroup = 4;
inline constexpr int kQ4LiteHcD = 8192;
inline constexpr int kQ4LitePleConvK = 4;
inline constexpr int kQ4LiteNgram = 3;

inline size_t prefix_gdn_s_bytes() {
    return static_cast<size_t>(kQ4LiteGdnHv) * kQ4LiteGdnS * kQ4LiteGdnS * 4;
}
inline size_t prefix_gdn_hist_bytes() {
    return static_cast<size_t>(kQ4LiteConvDim) * (kQ4LiteConvK - 1) * 4;
}
inline size_t prefix_ix_tail_bytes() {
    return static_cast<size_t>(kQ4LiteIxGroup - 1) * kQ4LiteIxD * 4;
}
inline size_t prefix_ix_dead_bytes() { return static_cast<size_t>(kQ4LiteIxD) * 4; }
inline size_t prefix_ple_hist_bytes() {
    return static_cast<size_t>(kQ4LiteHcD) * (kQ4LitePleConvK - 1) * kQ4LiteNgram * 4;
}

// One checkpoint of the stock Qwen4-35B-A3B path (fp16 / int8 / fp8 / k8v4 / q4_0 / nvfp4): GDN + indexer tail/dead/block + PLE.
// SealKV aux is extra and only present with --kv seal4 or seal2. NVFP4 codes, block scales and the constant global scales
// stay in the positional pools; a checkpoint does not copy them. The fingerprint still records kv_format, so an nvfp4
// checkpoint does not resume under another --kv.
inline size_t prefix_running_bytes_q4lite(size_t seal_aux_per_layer = 0) {
    const size_t gdn = static_cast<size_t>(kQ4LiteGdnLayers) * (prefix_gdn_s_bytes() + prefix_gdn_hist_bytes());
    const size_t ix = static_cast<size_t>(kQ4LiteAttnLayers) * (prefix_ix_tail_bytes() + prefix_ix_dead_bytes() + sizeof(int32_t));
    const size_t seal = static_cast<size_t>(kQ4LiteAttnLayers) * seal_aux_per_layer;
    return gdn + ix + seal + prefix_ple_hist_bytes() + 2 * sizeof(int32_t);
}

inline uint64_t prefix_hash_tokens(const int* ids, int n) {
    uint64_t h = 14695981039346656037ull;
    for (int i = 0; i < n; ++i) {
        const uint32_t v = static_cast<uint32_t>(ids[i]);
        for (int b = 0; b < 4; ++b) {
            h ^= static_cast<uint64_t>((v >> (8 * b)) & 0xffu);
            h *= 1099511628211ull;
        }
    }
    h ^= static_cast<uint64_t>(n);
    h *= 1099511628211ull;
    return h;
}

inline bool prefix_tokens_equal(const int* a, int na, const int* b, int nb, int n) {
    if (n < 0 || na < n || nb < n) return false;
    return n == 0 || std::memcmp(a, b, static_cast<size_t>(n) * sizeof(int)) == 0;
}

inline int prefix_common(const int* a, int na, const int* b, int nb) {
    const int m = na < nb ? na : nb;
    int i = 0;
    while (i < m && a[i] == b[i]) ++i;
    return i;
}

struct PrefixFingerprint {
    int kv_format = 0;
    int n_layers = 40;
    int vocab = 248320;
    int hidden = 2048;
    int loop_passes = 0;
    bool loop_bypass = false;
};

inline bool prefix_fingerprint_equal(const PrefixFingerprint& a, const PrefixFingerprint& b) {
    return a.kv_format == b.kv_format && a.n_layers == b.n_layers && a.vocab == b.vocab && a.hidden == b.hidden &&
           a.loop_passes == b.loop_passes && a.loop_bypass == b.loop_bypass;
}

struct PrefixCheckpointMeta {
    int pos = -1;                 // -1: empty
    uint64_t hash = 0;
    std::vector<int> tokens;      // exact ids [0, pos)
    PrefixFingerprint fp;
    bool pinned = false;          // slot 0: first long-prefix / turn boundary
};

// Live resident tokens plus up to 3 saved checkpoints. Slot 0 stays pinned; slots 1-2 roll.
struct PrefixSession {
    bool enabled = true;
    int n_slots = kPrefixCheckpointsDefault;
    PrefixFingerprint fp;
    std::vector<int> resident;    // tokens whose KV / running state is live (fed positions)
    PrefixCheckpointMeta ckpt[kPrefixCheckpointsMax];
    int roll_next = 1;            // next rolling slot (1 or 2)

    void clear() {
        resident.clear();
        for (int i = 0; i < kPrefixCheckpointsMax; ++i) ckpt[i] = PrefixCheckpointMeta{};
        roll_next = 1;
    }

    void drop_after(int pos) {
        if (static_cast<int>(resident.size()) > pos) resident.resize(static_cast<size_t>(pos));
        // Slot indices stay aligned with the engine checkpoint buffers. Do not move a later slot into slot 0.
        for (int i = 0; i < kPrefixCheckpointsMax; ++i) {
            if (ckpt[i].pos > pos) ckpt[i] = PrefixCheckpointMeta{};
        }
    }

    int slot_for_save(int pos) {
        if (n_slots <= 0) return -1;
        for (int i = 0; i < n_slots; ++i)
            if (ckpt[i].pos == pos) return i;
        if (ckpt[0].pos < 0) return 0;
        if (n_slots == 1) return 0;   // one slot: the newest boundary replaces it
        const int a = 1, b = n_slots > 2 ? 2 : 1;
        if (ckpt[a].pos < 0) return a;
        if (n_slots > 2 && ckpt[b].pos < 0) return b;
        // rolling: overwrite the older of slots 1-2, never the pinned slot
        if (n_slots == 2) return 1;
        return ckpt[1].pos <= ckpt[2].pos ? 1 : 2;
    }

    void note_save(int slot, int pos, const int* ids, int n_ids) {
        if (slot < 0 || slot >= n_slots || pos <= 0 || n_ids < pos) return;
        PrefixCheckpointMeta& c = ckpt[slot];
        c.pos = pos;
        c.tokens.assign(ids, ids + pos);
        c.hash = prefix_hash_tokens(ids, pos);
        c.fp = fp;
        c.pinned = slot == 0;
        if (slot != 0) roll_next = slot == 1 ? 2 : 1;
    }
};

enum class PrefixHitKind { Cold = 0, Live = 1, Checkpoint = 2 };

struct PrefixHit {
    PrefixHitKind kind = PrefixHitKind::Cold;
    int pos = 0;          // resume position; 0 = cold
    int slot = -1;        // checkpoint slot when kind == Checkpoint
};

// force_cold: GEN resume=0 or --no-prefix-cache for the checkpoint path. Live strict extension still requires
// !force_cold only when prefix cache is off? Existing serve resumes a strict extension even without checkpoints.
// force_cold always wins: cold prefill.
inline PrefixHit prefix_select(const PrefixSession& s, const int* ids, int n, int live_fed, int engine_pos,
                               bool force_cold, bool allow_checkpoints) {
    PrefixHit hit;
    if (force_cold || n <= 0 || ids == nullptr) return hit;
    const int live_n = static_cast<int>(s.resident.size());
    const int common_live = prefix_common(s.resident.data(), live_n, ids, n);
    // Existing RESUME: the new prompt strictly extends the live resident tokens.
    if (live_fed > 0 && engine_pos == live_fed && live_n == live_fed && common_live >= live_fed && live_fed < n)
        return PrefixHit{PrefixHitKind::Live, live_fed, -1};
    if (!allow_checkpoints || !s.enabled || s.n_slots <= 0) return hit;
    int best_pos = 0, best_slot = -1;
    for (int i = 0; i < s.n_slots; ++i) {
        const PrefixCheckpointMeta& c = s.ckpt[i];
        if (c.pos <= 0 || c.pos >= n) continue;
        if (!prefix_fingerprint_equal(c.fp, s.fp)) continue;
        if (c.hash != prefix_hash_tokens(ids, c.pos)) continue;
        if (!prefix_tokens_equal(c.tokens.data(), static_cast<int>(c.tokens.size()), ids, n, c.pos)) continue;
        // The live KV below c.pos must still be the checkpoint's tokens.
        if (live_n < c.pos || !prefix_tokens_equal(s.resident.data(), live_n, c.tokens.data(), static_cast<int>(c.tokens.size()), c.pos))
            continue;
        if (c.pos > best_pos) {
            best_pos = c.pos;
            best_slot = i;
        }
    }
    if (best_pos > 0) return PrefixHit{PrefixHitKind::Checkpoint, best_pos, best_slot};
    return hit;
}

}  // namespace strata::q4lite
