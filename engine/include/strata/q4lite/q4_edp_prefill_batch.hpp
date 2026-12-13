// include/strata/q4lite/q4_edp_prefill_batch.hpp - how one EDP prefill worker reads several prompts in one pass.
//
// No GPU. The serve loop (q4_serve_edp_batch.hpp) reads several prompts on one prefill worker. Every pass with
// two or more slices, including prompts of different lengths, goes through Q4Engine::forward_segments. The
// tokens of the pass are one flat row. edp_prefill_cu_seqlens is the prefix sum of that row (where each prompt
// starts and ends). Each token keeps its position inside its own prompt. Attention, GDN, KV, PLE and the indexer
// stay on that prompt's slot. The first-token logits are the last token of a slice that finishes its prompt.
// A long prompt can take several passes. The next pass continues from the KV already written.
//
// A pass holds at most `chunk` rows. The shortest remainder is served first, and the rows are shared the same way
// as q4_serve_batch.hpp (one chunk of rows for every prompt that is still being read). Tokens of one prompt stay
// in order and are never read twice. Each prompt still keeps its own slot and its own EDP1 / Q4A3 version 1 snapshot.
#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace strata::q4lite {

// Mixer state index of one layer in one batch slot. Loop passes are not part of an EDP hand-off (T == 1),
// so this is the same index gdn_seg / attn_seg use: layer + slot * n_layers.
inline int edp_mixer_index(int slot, int layer, int n_layers) {
    return layer + slot * n_layers;
}

struct EdpPrefillCursor {
    int slot = 0;
    int done = 0;   // tokens of this prompt already read
    int goal = 0;   // prompt length
};

struct EdpPrefillSlice {
    int slot = 0;
    int begin = 0;  // first token of this slice in the prompt
    int n = 0;
    int want = 0;   // 1 when this slice ends the prompt (its last row's logits are the first-token logits)
};

// One joint pass. `out` is in the order the rows are concatenated. Returns false when nothing is left to read.
inline bool plan_edp_prefill_pass(const std::vector<EdpPrefillCursor>& items, int chunk, std::vector<EdpPrefillSlice>& out) {
    out.clear();
    if (chunk < 1) return false;
    std::vector<int> active;
    active.reserve(items.size());
    for (int i = 0; i < static_cast<int>(items.size()); ++i)
        if (items[static_cast<size_t>(i)].done < items[static_cast<size_t>(i)].goal) active.push_back(i);
    if (active.empty()) return false;
    std::stable_sort(active.begin(), active.end(), [&](int a, int b) {
        const EdpPrefillCursor& xa = items[static_cast<size_t>(a)];
        const EdpPrefillCursor& xb = items[static_cast<size_t>(b)];
        return xa.goal - xa.done < xb.goal - xb.done;
    });
    int left = chunk;
    int cnt = static_cast<int>(active.size());
    for (int i : active) {
        const EdpPrefillCursor& item = items[static_cast<size_t>(i)];
        const int share = std::max(1, left / cnt);
        --cnt;
        const int remain = item.goal - item.done;
        const int take = std::min(std::min(remain, share), left);
        if (take < 1) continue;
        left -= take;
        EdpPrefillSlice slice;
        slice.slot = item.slot;
        slice.begin = item.done;
        slice.n = take;
        slice.want = item.done + take >= item.goal ? 1 : 0;
        out.push_back(slice);
    }
    return !out.empty();
}

// Prefix sum of one pass. loc[0] is 0, loc[j] is where slice j starts in the flat row, and loc.back() is the
// number of tokens. This is the boundary a packed prefill uses (query_start_loc / cu_seqlens).
inline std::vector<int> edp_prefill_cu_seqlens(const std::vector<EdpPrefillSlice>& slices) {
    std::vector<int> loc(slices.size() + 1, 0);
    for (size_t j = 0; j < slices.size(); ++j) loc[j + 1] = loc[j] + slices[j].n;
    return loc;
}

inline void edp_prefill_advance(std::vector<EdpPrefillCursor>& items, const std::vector<EdpPrefillSlice>& slices) {
    for (const EdpPrefillSlice& slice : slices) {
        for (EdpPrefillCursor& item : items) {
            if (item.slot == slice.slot && item.done == slice.begin) {
                item.done += slice.n;
                break;
            }
        }
    }
}

// Every pass until each cursor has been read. Used by the CPU test. The serve loop does the same steps around the GPU call.
inline bool edp_prefill_schedule(std::vector<EdpPrefillCursor> items, int chunk, std::vector<std::vector<EdpPrefillSlice>>& passes, std::string& err) {
    passes.clear();
    if (chunk < 1) { err = "edp prefill batch: the chunk must be at least 1"; return false; }
    for (int guard = 0; guard < 1000000; ++guard) {
        bool any = false;
        for (const EdpPrefillCursor& item : items) any = any || item.done < item.goal;
        if (!any) return true;
        std::vector<EdpPrefillSlice> pass;
        if (!plan_edp_prefill_pass(items, chunk, pass)) { err = "edp prefill batch: a prompt made no progress"; return false; }
        int rows = 0;
        for (const EdpPrefillSlice& slice : pass) rows += slice.n;
        if (rows < 1 || rows > chunk) { err = "edp prefill batch: a pass is outside 1..chunk rows"; return false; }
        edp_prefill_advance(items, pass);
        passes.push_back(std::move(pass));
    }
    err = "edp prefill batch: the schedule did not finish";
    return false;
}

}  // namespace strata::q4lite
