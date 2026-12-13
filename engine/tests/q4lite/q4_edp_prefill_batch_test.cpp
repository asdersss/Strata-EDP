// tests/q4lite/q4_edp_prefill_batch_test.cpp - the joint prefill schedule, no GPU.
// Each prompt's tokens are covered once, in order, and a pass never holds more rows than the chunk.
// The snapshot of each prompt is still one EDP1 blob; this test checks that the schedule keeps the prompts apart.
#include "strata/q4lite/q4_edp_prefill_batch.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::q4lite;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++g_fail; }
}

static std::vector<int> covered(const std::vector<std::vector<EdpPrefillSlice>>& passes, int slot) {
    std::vector<int> out;
    for (const auto& pass : passes)
        for (const EdpPrefillSlice& slice : pass)
            if (slice.slot == slot)
                for (int i = 0; i < slice.n; ++i) out.push_back(slice.begin + i);
    return out;
}

static void expect_cover(const std::vector<EdpPrefillCursor>& items, int chunk, const char* name) {
    std::vector<std::vector<EdpPrefillSlice>> passes;
    std::string err;
    check(edp_prefill_schedule(items, chunk, passes, err), name);
    if (!err.empty() && g_fail) std::fprintf(stderr, "  %s\n", err.c_str());
    for (const EdpPrefillCursor& item : items) {
        const std::vector<int> got = covered(passes, item.slot);
        check(static_cast<int>(got.size()) == item.goal, "cover length");
        for (int i = 0; i < static_cast<int>(got.size()); ++i) check(got[static_cast<size_t>(i)] == i, "cover order");
        int wants = 0;
        for (const auto& pass : passes)
            for (const EdpPrefillSlice& slice : pass)
                if (slice.slot == item.slot) wants += slice.want;
        check(wants == 1, "one logits row per prompt");
    }
    for (const auto& pass : passes) {
        int rows = 0;
        std::vector<int> seen;
        for (const EdpPrefillSlice& slice : pass) {
            rows += slice.n;
            check(slice.n > 0, "empty slice");
            for (int s : seen) check(s != slice.slot, "a slot twice in one pass");
            seen.push_back(slice.slot);
        }
        check(rows <= chunk, "pass longer than the chunk");
        const std::vector<int> loc = edp_prefill_cu_seqlens(pass);
        check(static_cast<int>(loc.size()) == static_cast<int>(pass.size()) + 1, "boundary length");
        check(!loc.empty() && loc.front() == 0 && loc.back() == rows, "boundary covers the pass");
        for (size_t j = 0; j < pass.size(); ++j) check(loc[j + 1] - loc[j] == pass[j].n, "boundary width");
    }
}

int main() {
    check(edp_mixer_index(0, 7, 40) == 7, "slot 0 is the single-sequence index");
    check(edp_mixer_index(2, 5, 40) == 85, "slot 2 layer 5");
    check(edp_mixer_index(3, 0, 40) == 120, "slot 3 layer 0");

    expect_cover({{0, 0, 5}, {1, 0, 3}}, 4, "unequal prompts");
    expect_cover({{0, 0, 8}, {1, 0, 8}, {2, 0, 8}}, 4, "three equal prompts");
    expect_cover({{0, 0, 1}, {1, 0, 100}}, 8, "one token beside a long prompt");
    expect_cover({{0, 0, 3}}, 8, "one prompt");
    expect_cover({{0, 0, 7}, {1, 0, 7}, {2, 0, 7}, {3, 0, 7}}, 2, "chunk smaller than the batch");

    // The shortest remainder goes first, and equal remainders keep their order.
    std::vector<EdpPrefillSlice> first;
    const std::vector<EdpPrefillCursor> unequal = {{0, 0, 10}, {1, 0, 2}, {2, 0, 10}};
    check(plan_edp_prefill_pass(unequal, 6, first), "first pass");
    check(first.size() == 3 && first[0].slot == 1 && first[0].n == 2 && first[0].want == 1, "shortest finishes first");
    check(first[1].slot == 0 && first[2].slot == 2, "equal remainders stay in order");
    int rows = 0;
    for (const EdpPrefillSlice& slice : first) rows += slice.n;
    check(rows == 6, "the first pass uses the whole chunk");

    std::vector<std::vector<EdpPrefillSlice>> none;
    std::string err;
    check(edp_prefill_schedule({}, 4, none, err) && none.empty(), "nothing to read");
    check(!edp_prefill_schedule({{0, 0, 4}}, 0, none, err), "chunk 0 is refused");

    // Different lengths stay one joint pass. The serve loop sends every slice of the pass to forward_segments.
    // This test checks the schedule and the prefix-sum boundaries. It does not run the GPU kernels.
    const std::vector<EdpPrefillCursor> mixed = {{0, 0, 4096}, {1, 0, 128}};
    const std::vector<EdpPrefillCursor> alike = {{0, 0, 4096}, {1, 0, 4096}};
    const std::vector<EdpPrefillCursor> three = {{0, 0, 64}, {1, 0, 300}, {2, 0, 2000}};
    for (int chunk : {256, 512, 1024, 2048, 4096}) {
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule(mixed, chunk, passes, err), "mixed schedule");
        check(!passes.empty() && passes[0].size() == 2, "128 beside 4096 is one joint pass");
        if (!passes.empty() && passes[0].size() == 2) {
            check(passes[0][0].n == 128 && passes[0][0].want == 1, "the short prompt finishes in the first pass");
            check(passes[0][1].n == std::min(chunk - 128, 4096) && passes[0][1].want == 0, "the long prompt continues");
            const std::vector<int> loc = edp_prefill_cu_seqlens(passes[0]);
            check(loc.size() == 3 && loc[0] == 0 && loc[1] == 128 && loc[2] == 128 + passes[0][1].n, "mixed prefix sum");
        }
        check(edp_prefill_schedule(alike, chunk, passes, err), "equal schedule");
        check(!passes.empty(), "equal prompts produce a pass");
        for (const auto& pass : passes) check(pass.size() == 2, "equal lengths stay in one pass");
    }
    expect_cover(mixed, 1024, "128 beside 4096");
    expect_cover(three, 512, "three different lengths");
    std::vector<std::vector<EdpPrefillSlice>> tri;
    check(edp_prefill_schedule(three, 512, tri, err), "three-length schedule");
    check(!tri.empty() && tri[0].size() == 3, "three different lengths share the first pass");
    if (!tri.empty() && tri[0].size() == 3) {
        const std::vector<int> loc = edp_prefill_cu_seqlens(tri[0]);
        int sum = 0;
        for (const EdpPrefillSlice& slice : tri[0]) sum += slice.n;
        check(loc.size() == 4 && loc[0] == 0 && loc[3] == sum && sum == 492, "three-length prefix sum");
        check(tri[0][0].slot == 0 && tri[0][0].n == 64 && tri[0][0].want == 1, "shortest of three finishes first");
        check(tri[0][1].slot == 1 && tri[0][1].n == 300 && tri[0][1].want == 1, "a 300-token prompt finishes when the chunk can hold it");
        check(tri[0][2].slot == 2 && tri[0][2].n == 128 && tri[0][2].begin == 0, "the long prompt takes a 128-token group");
    }
    // C=128, D=512, A=4096. A 1024-token chunk used to cut D into 448 + 64. D stays one 512-token slice when the
    // chunk can hold it, and the pass still contains all three prompts. A 512-token chunk cannot.
    const std::vector<EdpPrefillCursor> cda = {{0, 0, 128}, {1, 0, 512}, {2, 0, 4096}};
    auto slice_of = [](const std::vector<EdpPrefillSlice>& pass, int slot) -> const EdpPrefillSlice* {
        for (const EdpPrefillSlice& slice : pass)
            if (slice.slot == slot) return &slice;
        return nullptr;
    };
    for (int chunk : {1024, 2048, 4096}) {
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule(cda, chunk, passes, err), "128, 512 and 4096");
        check(!passes.empty() && passes[0].size() == 3, "three lengths stay one joint pass");
        if (!passes.empty() && passes[0].size() == 3) {
            const EdpPrefillSlice* c = slice_of(passes[0], 0);
            const EdpPrefillSlice* d = slice_of(passes[0], 1);
            const EdpPrefillSlice* a = slice_of(passes[0], 2);
            int sum = 0;
            for (const EdpPrefillSlice& slice : passes[0]) sum += slice.n;
            check(c && c->n == 128 && c->want == 1, "128 finishes in the three-length pass");
            check(d && d->n == 512 && d->want == 1, "512 stays whole in the three-length pass");
            check(a && a->n == chunk - 128 - 512 && a->want == 0, "4096 takes the rows that remain");
            check(sum == chunk, "the three-length pass still fills the chunk");
        }
    }
    {
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule(cda, 512, passes, err), "512-token chunk cannot hold 128+512");
        const EdpPrefillSlice* d = !passes.empty() ? slice_of(passes[0], 1) : nullptr;
        check(d && d->n < 512 && d->want == 0, "a 512-token chunk still splits the 512-token prompt");
        check(!passes.empty() && passes[0].size() == 3, "the short chunk is still one joint pass");
    }
    // D beside C, and D beside A. Both stay joint. D is not cut when the chunk can hold 512.
    {
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule({{0, 0, 512}, {1, 0, 128}}, 1024, passes, err), "512 beside 128");
        const EdpPrefillSlice* d = !passes.empty() ? slice_of(passes[0], 0) : nullptr;
        const EdpPrefillSlice* c = !passes.empty() ? slice_of(passes[0], 1) : nullptr;
        check(!passes.empty() && passes[0].size() == 2 && d && d->n == 512 && d->want == 1 && c && c->n == 128, "512 and 128 have different row counts");
    }
    {
        // Chunk 1024 gives both prompts 512 rows. The 512-token prompt is a whole forward. The 4096-token prompt's
        // own first forward is 1024. The packed step is 1024 rows, which is not the short prompt's length.
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule({{0, 0, 512}, {1, 0, 4096}}, 1024, passes, err), "512 beside 4096");
        const EdpPrefillSlice* d = !passes.empty() ? slice_of(passes[0], 0) : nullptr;
        const EdpPrefillSlice* a = !passes.empty() ? slice_of(passes[0], 1) : nullptr;
        check(d && a && d->n == 512 && a->n == 512 && d->want == 1 && a->want == 0, "512 beside 4096 shares an equal row count");
        check(edp_prefill_solo_plan(0, 512, 1024) == 512 && edp_prefill_solo_plan(0, 4096, 1024) == 1024, "those equal rows have different solo plans");
    }
    // Two 4096-token prompts still share the chunk. Neither can finish by taking the other's rows.
    {
        std::vector<EdpPrefillSlice> ab;
        check(plan_edp_prefill_pass(alike, 2048, ab), "two long prompts");
        check(ab.size() == 2 && ab[0].n == 1024 && ab[1].n == 1024 && ab[0].want == 0 && ab[1].want == 0, "equal long prompts are not reshaped");
    }
    // Three equal 4096-token prompts at chunk 1024. The fair share is 341, 341 and 342. That leaves the third
    // prompt 22 tokens off the GDN grid. Each continuing slice is trimmed to 320, so the three prompts stay
    // identical. They finish together with 256. Two copies stay 512 and 512.
    {
        const std::vector<EdpPrefillCursor> copies = {{0, 0, 4096}, {1, 0, 4096}, {2, 0, 4096}};
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule(copies, 1024, passes, err), "three 4096-token prompts");
        check(!passes.empty() && passes[0].size() == 3, "three equal prompts share the first pass");
        if (!passes.empty() && passes[0].size() == 3) {
            check(passes[0][0].slot == 0 && passes[0][0].n == 320 && passes[0][0].begin == 0, "first of three takes 320");
            check(passes[0][1].slot == 1 && passes[0][1].n == 320 && passes[0][1].begin == 0, "second of three takes 320");
            check(passes[0][2].slot == 2 && passes[0][2].n == 320 && passes[0][2].begin == 0, "third of three takes 320");
        }
        for (const auto& pass : passes) {
            check(pass.size() == 3, "three equal prompts stay in one pass");
            int sum = 0;
            for (const EdpPrefillSlice& slice : pass) {
                sum += slice.n;
                check(slice.n == 320 || slice.n == 256, "an equal 4096-token slice is 320 or the 256-token finish");
                check(slice.begin % 64 == 0 && slice.n % 64 == 0 && slice.n >= 128, "an equal slice stays on the GDN grid");
            }
            check(sum == 960 || sum == 768, "three equal prompts use whole GDN groups");
        }
        check(!passes.empty() && passes.back().size() == 3 && passes.back()[0].n == 256 && passes.back()[1].n == 256 && passes.back()[2].n == 256,
              "three equal prompts finish together");
        expect_cover(copies, 1024, "three copies of a 4096-token prompt");
        std::vector<EdpPrefillSlice> two;
        check(plan_edp_prefill_pass({{0, 0, 4096}, {1, 0, 4096}}, 1024, two), "two copies of a long prompt");
        check(two.size() == 2 && two[0].n == 512 && two[1].n == 512 && two[0].want == 0 && two[1].want == 0, "two copies are not reshaped");
        std::vector<EdpPrefillSlice> late;
        check(plan_edp_prefill_pass({{0, 3200, 4096}, {1, 3200, 4096}, {2, 3200, 4096}}, 1024, late), "late pass of three equal prompts");
        check(late.size() == 3, "the late pass is still joint");
        for (const EdpPrefillSlice& slice : late) {
            check(slice.n == 320 && slice.begin == 3200 && slice.want == 0, "the late pass stays 320 rows on the grid");
        }
    }
    // C=128, A=4096, B=4096. These slices are already multiples of 64. The pass that padding matched stays:
    // 128, 448 and 448, then one long prompt finishes with 576 and the other is left with 128.
    {
        const std::vector<EdpPrefillCursor> cab = {{0, 0, 128}, {1, 0, 4096}, {2, 0, 4096}};
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule(cab, 1024, passes, err), "128 beside two 4096-token prompts");
        check(!passes.empty() && passes[0].size() == 3, "128 and two long prompts share the first pass");
        if (!passes.empty() && passes[0].size() == 3) {
            check(passes[0][0].n == 128 && passes[0][0].want == 1, "128 finishes first beside two long prompts");
            check(passes[0][1].n == 448 && passes[0][1].begin == 0, "the first long prompt keeps 448");
            check(passes[0][2].n == 448 && passes[0][2].begin == 0, "the second long prompt keeps 448");
        }
        bool saw_576 = false, saw_128 = false;
        for (const auto& pass : passes) {
            const EdpPrefillSlice* a = slice_of(pass, 1);
            const EdpPrefillSlice* b = slice_of(pass, 2);
            if (b && b->n == 576 && b->begin == 3520 && b->want == 1) {
                saw_576 = true;
                check(a && a->n == 448 && a->begin == 3520, "the other long prompt keeps 448 in that pass");
            }
            if (a && a->n == 128 && a->begin == 3968 && a->want == 1) saw_128 = true;
        }
        check(saw_576 && saw_128, "one long prompt finishes with 576 and the other with 128");
        expect_cover(cab, 1024, "128 beside two 4096-token prompts");
    }
    // D=512, A=4096, B=4096. The fair share left A at 341 and B at 171. The grid snap makes those 320 and 128
    // and leaves 64 rows unused. Those rows go to A, so the first pass is 512, 384 and 128. 384 is the
    // per-request length C+D+A already uses. A must not be given 320. A finishes with 512 at position 3584.
    // B still finishes with 896 at 3200. Three equal prompts are not given this spare row.
    {
        const std::vector<EdpPrefillCursor> dab = {{0, 0, 512}, {1, 0, 4096}, {2, 0, 4096}};
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule(dab, 1024, passes, err), "512 beside two 4096-token prompts");
        check(!passes.empty() && passes[0].size() == 3, "512 and two long prompts share the first pass");
        if (!passes.empty() && passes[0].size() == 3) {
            const EdpPrefillSlice* d = slice_of(passes[0], 0);
            const EdpPrefillSlice* a = slice_of(passes[0], 1);
            const EdpPrefillSlice* b = slice_of(passes[0], 2);
            check(d && d->n == 512 && d->want == 1, "512 finishes beside two long prompts");
            check(a && a->n == 384 && a->begin == 0 && a->want == 0, "the first long prompt starts with 384");
            check(b && b->n == 128 && b->begin == 0 && b->want == 0, "the second long prompt starts with 128");
            int sum = 0;
            for (const EdpPrefillSlice& slice : passes[0]) sum += slice.n;
            check(sum == 1024, "the spare group fills the chunk");
        }
        bool saw_896 = false, saw_512 = false, saw_320 = false;
        for (const auto& pass : passes) {
            for (int slot : {1, 2}) {
                const EdpPrefillSlice* slice = slice_of(pass, slot);
                if (!slice) continue;
                if (slice->n == 320) saw_320 = true;
                const bool fin = slice->begin + slice->n >= 4096;
                check(slice->begin % 64 == 0 && (fin || (slice->n % 64 == 0 && slice->n >= 128)), "a long slice stays on the GDN grid");
            }
            const EdpPrefillSlice* a = slice_of(pass, 1);
            const EdpPrefillSlice* b = slice_of(pass, 2);
            if (b && b->n == 896 && b->begin == 3200 && b->want == 1) saw_896 = true;
            if (a && a->n == 512 && a->begin == 3584 && a->want == 1) saw_512 = true;
        }
        check(!saw_320, "neither long prompt is given a 320-row slice");
        check(saw_896 && saw_512, "the later long prompt finishes with 896 and the earlier one with 512 at 3584");
        expect_cover(dab, 1024, "512 beside two 4096-token prompts");
    }
    // C=128, D=512, A=4096, B=4096. A's fair share is 85 rows, under one tensor-core scan, so A waits one pass.
    // It is not started at an offset of 21. C and D still finish in the first pass.
    {
        const std::vector<EdpPrefillCursor> cdab = {{0, 0, 128}, {1, 0, 512}, {2, 0, 4096}, {3, 0, 4096}};
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule(cdab, 1024, passes, err), "128, 512, 4096 and 4096");
        check(!passes.empty() && passes[0].size() == 3, "the short prompts share the first pass with one long prompt");
        if (!passes.empty() && passes[0].size() == 3) {
            const EdpPrefillSlice* c = slice_of(passes[0], 0);
            const EdpPrefillSlice* d = slice_of(passes[0], 1);
            const EdpPrefillSlice* a = slice_of(passes[0], 2);
            const EdpPrefillSlice* b = slice_of(passes[0], 3);
            check(c && c->n == 128 && c->want == 1, "128 finishes in the four-prompt pass");
            check(d && d->n == 512 && d->want == 1, "512 stays whole in the four-prompt pass");
            check(a == nullptr, "an 85-row share is not started off the GDN grid");
            check(b && b->n == 256 && b->begin == 0 && b->want == 0, "the other long prompt starts with 256");
        }
        for (const auto& pass : passes) {
            for (const EdpPrefillSlice& slice : pass) check(slice.n > 1, "no prompt is left with one token");
            for (int slot : {2, 3}) {
                const EdpPrefillSlice* slice = slice_of(pass, slot);
                if (!slice) continue;
                const bool fin = slice->begin + slice->n >= 4096;
                check(slice->begin % 64 == 0 && (fin || (slice->n % 64 == 0 && slice->n >= 128)), "a four-prompt long slice stays on the GDN grid");
            }
        }
        expect_cover(cdab, 1024, "128, 512 and two 4096-token prompts");
    }
    // The expert tile of one prompt, not of the packed step. 256 experts, top-8: pairs = tokens * 8.
    check(edp_expert_tile(512 * 8, 256, false) == 32 && edp_expert_tile(512 * 8, 256, true) == 32, "512 tokens is a 32-wide tile");
    check(edp_expert_tile(128 * 8, 256, false) == 16 && edp_expert_tile(128 * 8, 256, true) == 16, "128 tokens is a 16-wide tile");
    check(edp_expert_tile(1024 * 8, 256, true) == 64 && edp_expert_tile(2048 * 8, 256, false) == 64, "a long chunk is a 64-wide tile");
    check(edp_expert_tile(1024 * 8, 256, false) == 32, "1024 tokens stays 32-wide without the wave cutoff");
    check(edp_expert_tile((128 + 512 + 1408) * 8, 256, true) == 64, "the packed step would have picked the 64-wide tile");
    check(edp_prefill_solo_plan(0, 512, 1024) == 512, "a 512-token prompt is its own forward");
    check(edp_prefill_solo_plan(0, 128, 2048) == 128, "a 128-token prompt is its own forward");
    check(edp_prefill_solo_plan(0, 4096, 1024) == 1024, "a long prompt's first slice plans as one chunk");
    check(edp_prefill_solo_plan(448, 512, 1024) == 512, "a cut 512-token prompt still plans as 512");
    check(edp_prefill_solo_plan(2048, 4096, 2048) == 2048, "the second chunk plans as one chunk");
    check(edp_prefill_solo_plan(3968, 4096, 4096) == 4096, "a late token of a 4096 chunk still plans as 4096");
    // The kernel row count is the solo chunk, not the scheduled slice. This is what the dense and hyper-connection
    // launches use. 3413, 3520, 3584 and 3968 all sit in the last 1024-token chunk of a 4096-token prompt.
    check(edp_prefill_solo_plan(3413, 4096, 1024) == 1024, "position 3413 is still the 1024-token chunk");
    check(edp_prefill_solo_plan(3520, 4096, 1024) == 1024, "position 3520 is still the 1024-token chunk");
    check(edp_prefill_solo_plan(3584, 4096, 1024) == 1024, "position 3584 is still the 1024-token chunk");
    check(edp_prefill_solo_plan(3968, 4096, 1024) == 1024, "position 3968 is still the 1024-token chunk");
    check(edp_prefill_kernel_rows(171, 1024) == 1024, "a 171-row slice uses the solo chunk");
    check(edp_prefill_kernel_rows(448, 1024) == 1024, "a 448-row slice uses the solo chunk");
    check(edp_prefill_kernel_rows(128, 1024) == 1024, "a 128-row tail of a long prompt uses the solo chunk");
    check(edp_prefill_kernel_rows(512, 1024) == 1024, "a 512-row slice of a long prompt uses the solo chunk");
    check(edp_prefill_kernel_rows(341, 1024) == 1024, "a 341-row slice uses the solo chunk");
    check(edp_prefill_gdn_rows(0, 341, 4096, 4096, 1024) == 320, "341 rows of a long prompt become 320");
    check(edp_prefill_gdn_rows(0, 342, 4096, 4096, 1024) == 320, "342 rows of a long prompt become 320");
    check(edp_prefill_gdn_rows(0, 171, 4096, 4096, 1024) == 128, "171 rows of a long prompt become 128");
    check(edp_prefill_gdn_rows(0, 85, 4096, 4096, 1024) == 0, "85 rows wait for the next pass");
    check(edp_prefill_gdn_rows(0, 448, 4096, 4096, 1024) == 448, "448 rows are already on the grid");
    check(edp_prefill_gdn_rows(3520, 576, 576, 4096, 1024) == 576, "a finishing slice stays whole");
    check(edp_prefill_gdn_rows(0, 512, 512, 512, 1024) == 512, "a 512-token prompt is not trimmed");
    check(edp_prefill_gdn_rows(0, 2, 8, 10, 6) == 2, "a chunk under 64 keeps the fair share");
    check(edp_prefill_kernel_rows(512, 512) == 512, "a 512-token prompt keeps its own length");
    check(edp_prefill_kernel_rows(1024, 1024) == 1024, "a full chunk stays a full chunk");
    check(edp_prefill_kernel_rows(128, 128) == 128, "a 128-token prompt keeps its own length");
    // Three equal prompts can still take unequal slices of one chunk. That pass is still joint.
    std::vector<std::vector<EdpPrefillSlice>> uneven;
    check(edp_prefill_schedule({{0, 0, 10}, {1, 0, 10}, {2, 0, 10}}, 8, uneven, err), "three equal prompts");
    check(!uneven.empty() && uneven[0].size() == 3, "uneven slices stay in one pass");

    if (g_fail) {
        std::fprintf(stderr, "q4_edp_prefill_batch_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("q4_edp_prefill_batch_test ok\n");
    return 0;
}
