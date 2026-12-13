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
// as q4_serve_batch.hpp (one chunk of rows for every prompt that is still being read). If a shorter prompt can
// finish in this pass by taking rows from a longer prompt, and that longer prompt still keeps at least one row,
// the shorter prompt is not cut. Prompts of the same length may lend rows only when the donor keeps at least 64.
// A one-row remainder must not strip a donor down to a single token. A 512-token prompt beside a longer one then
// stays one 512-token slice when the chunk can hold it (a 1024-token chunk would otherwise cut it into 448 + 64).
// Three prompts of the same length stay the fair share (341, 341 and 342 in a 1024-token chunk). Tokens
// of one prompt stay in order and are never read twice. Each prompt still keeps its own slot and its own EDP1 /
// Q4A3 version 1 snapshot.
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
    // Finish a shorter prompt by taking rows from a longer one. A longer prompt keeps at least one row. A prompt of
    // the same length may lend only when it keeps at least 64 rows. A one-token remainder gap must not move
    // hundreds of rows onto one prompt and leave another with a single row: that single row takes the 1-token
    // gate, and the other slice then crosses the 512-row FP8 plan. Two prompts of the same length can still lend
    // at the end of a mixed batch, which is how one of them finishes in one slice instead of a short tail. The
    // sum of the pass does not change, and no prompt drops out.
    auto goal_of = [&](int slot) {
        for (const EdpPrefillCursor& item : items)
            if (item.slot == slot) return item.goal;
        return 0;
    };
    for (int guard = 0; guard < static_cast<int>(out.size()); ++guard) {
        int best = -1, best_need = 0;
        for (int i = 0; i < static_cast<int>(out.size()); ++i) {
            const int need = goal_of(out[static_cast<size_t>(i)].slot) - (out[static_cast<size_t>(i)].begin + out[static_cast<size_t>(i)].n);
            if (need <= 0) continue;
            if (best < 0 || need < best_need) { best = i; best_need = need; }
        }
        if (best < 0) break;
        int donor = -1, spare = 0;
        const int best_goal = goal_of(out[static_cast<size_t>(best)].slot);
        for (int j = 0; j < static_cast<int>(out.size()); ++j) {
            if (j == best) continue;
            const int donor_goal = goal_of(out[static_cast<size_t>(j)].slot);
            if (donor_goal < best_goal) continue;
            // Same length: keep 64 rows. One row is the 1-token gate. A longer prompt keeps one row.
            const int keep = donor_goal == best_goal ? 64 : 1;
            const int can = out[static_cast<size_t>(j)].n - keep;
            if (can >= best_need && can > spare) { donor = j; spare = can; }
        }
        if (donor < 0) break;
        out[static_cast<size_t>(donor)].n -= best_need;
        out[static_cast<size_t>(best)].n += best_need;
        for (int k : {donor, best}) {
            const EdpPrefillSlice& slice = out[static_cast<size_t>(k)];
            out[static_cast<size_t>(k)].want = slice.begin + slice.n >= goal_of(slice.slot) ? 1 : 0;
        }
    }
    return !out.empty();
}

// Token count a solo prefill would use for the forward that contains position `pos`. The expert tile, and the
// dense and hyper-connection kernels, follow this when the slice is shorter. `pos` is the first token of the
// slice in the prompt. A prompt shorter than the chunk is its own forward. A longer prompt is cut on chunk
// boundaries the same way one prompt is. A slice that starts inside a chunk still uses that whole chunk's length.
inline int edp_prefill_solo_plan(int pos, int goal, int chunk) {
    if (goal < 1) return 0;
    if (chunk < 1) return goal;
    if (pos < 0) pos = 0;
    if (pos >= goal) return 0;
    const int base = (pos / chunk) * chunk;
    return std::min(chunk, goal - base);
}

// Rows the dense and hyper-connection kernels use for one slice. A slice shorter than the solo chunk that
// contains it uses that solo length (the extra rows are padding and are dropped). A 512-token prompt, and a
// slice that already fills its chunk, keep the scheduled row count. The CUDA path calls this. The schedule
// itself does not change.
inline int edp_prefill_kernel_rows(int scheduled, int solo_plan) {
    if (solo_plan > scheduled) return solo_plan;
    return scheduled > 0 ? scheduled : 0;
}

// Tile width of one grouped expert launch. pairs = tokens * top_k. The average pairs per expert picks 16, 32
// or 64. wave_fast is the Blackwell cutoff (average >= 32 selects 64, >= 8 selects 32). Otherwise average >= 40
// selects 64 and >= 12 selects 32. This is the rule in grouped_tc_route. A packed step passes one prompt's
// pairs (its solo plan above), not the sum of every prompt in the step.
inline int edp_expert_tile(int pairs, int n_exp, bool wave_fast) {
    const int avg = pairs / std::max(1, n_exp);
    if (wave_fast) return avg >= 32 ? 64 : avg >= 8 ? 32 : 16;
    return avg >= 40 ? 64 : avg >= 12 ? 32 : 16;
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
