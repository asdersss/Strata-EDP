// include/strata/q4lite/q4_edp_prefill_batch.hpp - how one EDP prefill worker reads several prompts in one pass.
//
// No GPU. The serve loop (q4_serve_edp_batch.hpp) reads several prompts on one prefill worker. Prompts of the
// same length, whose slices in a pass are the same length and all finish or all continue, go through
// Q4Engine::forward_segments (the joint prefill the single-engine batch slots already use). Anything else is
// read with forward() on that prompt's own slot, the same chunks a lone prompt uses. A GPU check of one
// 128-token prompt beside one 4096-token prompt showed the shorter prompt's greedy ids diverge after the
// hand-off when those two lengths share forward_segments. The longer prompt, and two prompts of equal length,
// stayed exact. Each prompt still keeps its own slot and its own EDP1 / Q4A3 version 1 snapshot.
//
// A pass holds at most `chunk` rows. The shortest remainder is served first, and the rows are shared the same way
// as q4_serve_batch.hpp (one chunk of rows for every prompt that is still being read). Tokens of one prompt stay
// in order and are never read twice.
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

// True when every prompt has the same length. The serve loop then keeps the joint schedule. Different lengths
// are each read with the single-prompt forward, so a short prompt is not placed in front of a longer one.
inline bool edp_prefill_same_length(const std::vector<EdpPrefillCursor>& items) {
    if (items.empty()) return true;
    const int goal = items[0].goal;
    for (const EdpPrefillCursor& item : items)
        if (item.goal != goal) return false;
    return true;
}

// True when this pass may call forward_segments. One slice is the single-prompt forward. Two or more slices
// may share a forward only when they have the same length and they all finish or all continue. A shorter slice
// is first in the activation buffer; that is the case that disagreed with reading the short prompt alone.
inline bool edp_prefill_joint_pass(const std::vector<EdpPrefillSlice>& slices) {
    if (slices.size() < 2) return false;
    const int n = slices[0].n;
    const int want = slices[0].want;
    for (size_t i = 1; i < slices.size(); ++i)
        if (slices[i].n != n || slices[i].want != want) return false;
    return true;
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
