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
// the shorter prompt is not cut. A prompt of the same length may lend only when it keeps at least 128 rows.
// 128 is the shortest GDN call that uses the tensor-core scan. A 512-token prompt beside a longer one stays one
// 512-token slice when the chunk can hold it.
//
// GDN then groups those rows from the first token of the call (q4_gdn.cu: T64 = N/64*64, then the window kernels
// for the remainder). The tensor-core scan is not used below 128 tokens. A solo forward of a long prompt starts
// on a chunk boundary, a multiple of 64. A slice that starts 21 tokens off that grid groups different tokens, and
// padding the dense kernels does not change the grouping. A prompt longer than the chunk therefore keeps a
// continuing slice on that grid: a multiple of 64, and at least 128. A slice that finishes the prompt is kept
// whole. Three 4096-token prompts in a 1024-token chunk are slices of 320, not 341 and 342. That snap can leave
// 64 rows unused. When the long slices in the pass are not all the same length, those rows go to the longest
// continuing slice. A 512-token prompt beside two 4096-token prompts is then 512, 384 and 128. The three equal
// slices stay 320: giving the spare rows to one of them would make the launches unequal. Tokens of one prompt
// stay in order and are never read twice. Each prompt still keeps its own slot and its own EDP1 / Q4A3 version 1
// snapshot.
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

// GDN's prefill scan (q4_gdn.cu) consumes groups of this many tokens from the first token of the call.
inline int edp_prefill_gdn_group() { return 64; }

// Shortest call that uses the tensor-core GDN scan. gdn_tc_scan returns without launching when T is smaller.
inline int edp_prefill_gdn_min() { return 128; }

// Rows of one slice that stay on the solo GDN grid. `want` is the fair-share length and `remain` is how many
// tokens of this prompt are still unread. A prompt that fits in one solo forward is unchanged. A slice that
// finishes the prompt is unchanged. A chunk smaller than one group is unchanged. A continuing slice of a longer
// prompt is a whole number of groups and at least one tensor-core scan. Returns 0 when the slice cannot move
// without leaving the grid. The pass keeps the fair share only when every slice would return 0.
inline int edp_prefill_gdn_rows(int begin, int want, int remain, int goal, int chunk) {
    if (want < 1 || remain < 1 || goal < 1) return 0;
    const int take = std::min(want, remain);
    const int group = edp_prefill_gdn_group();
    if (chunk < group || goal <= chunk) return take;
    if (begin < 0) begin = 0;
    if (begin + take >= goal) return take;
    if (begin % group != 0) return take;
    const int n = take - (take % group);
    if (n < edp_prefill_gdn_min()) return 0;
    return n;
}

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
    // the same length may lend only when it keeps at least 128 rows, the shortest tensor-core GDN scan. Leaving
    // the donor on a 64-row slice would scan those tokens on the window path. The sum of the pass does not change.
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
            // Same length: keep a tensor-core scan. A longer prompt keeps one row.
            const int keep = donor_goal == best_goal ? edp_prefill_gdn_min() : 1;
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
    // Put a long prompt back on the GDN grid. A continuing slice that would start off that grid, or that would
    // be shorter than the tensor-core scan, waits for the next pass. If the grid cannot move any slice, keep
    // the fair share so a small chunk still makes progress.
    std::vector<EdpPrefillSlice> on_grid;
    on_grid.reserve(out.size());
    for (EdpPrefillSlice slice : out) {
        const int goal = goal_of(slice.slot);
        const int n = edp_prefill_gdn_rows(slice.begin, slice.n, goal - slice.begin, goal, chunk);
        if (n < 1) continue;
        slice.n = n;
        slice.want = slice.begin + slice.n >= goal ? 1 : 0;
        on_grid.push_back(slice);
    }
    if (!on_grid.empty()) out.swap(on_grid);
    // The snap can leave a whole group unused. A per-request slice of 320 rows is five 64-token groups. Beside a
    // 512-token prompt and a 128-row slice the lengths differ, so that slice is projected on its own, below the
    // N>=512 plan a solo chunk uses. Three equal 320-row slices are a different launch: they share one packed GEMM
    // of 960 rows, which does take that plan. 384 rows is the per-request length a 128-token prompt beside a
    // 512-token prompt and one 4096-token prompt already uses. Give the spare rows, one group at a time, to the
    // longest continuing slice of a long prompt, and only when those slices are not all the same length.
    {
        int used = 0;
        for (const EdpPrefillSlice& slice : out) used += slice.n;
        int spare = chunk - used;
        const int group = edp_prefill_gdn_group();
        while (spare >= group) {
            int best = -1;
            int nlong = 0;
            int same = -1;
            bool uneven = false;
            for (int i = 0; i < static_cast<int>(out.size()); ++i) {
                const EdpPrefillSlice& slice = out[static_cast<size_t>(i)];
                const int goal = goal_of(slice.slot);
                if (goal <= chunk) continue;
                if (slice.begin + slice.n >= goal) continue;
                if (goal - (slice.begin + slice.n) < group) continue;
                if (same < 0) same = slice.n;
                else if (slice.n != same) uneven = true;
                ++nlong;
                if (best < 0 || slice.n > out[static_cast<size_t>(best)].n) best = i;
            }
            if (nlong < 2 || !uneven || best < 0) break;
            out[static_cast<size_t>(best)].n += group;
            const EdpPrefillSlice& grown = out[static_cast<size_t>(best)];
            out[static_cast<size_t>(best)].want = grown.begin + grown.n >= goal_of(grown.slot) ? 1 : 0;
            spare -= group;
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
