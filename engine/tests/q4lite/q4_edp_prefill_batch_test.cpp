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

    // A 128-token prompt beside a 4096-token prompt must not share forward_segments.
    // Two prompts of equal length, with equal slices that all finish or all continue, still may.
    const std::vector<EdpPrefillCursor> mixed = {{0, 0, 4096}, {1, 0, 128}};
    const std::vector<EdpPrefillCursor> alike = {{0, 0, 4096}, {1, 0, 4096}};
    check(!edp_prefill_same_length(mixed), "128 and 4096 are not the same length");
    check(edp_prefill_same_length(alike), "two 4096-token prompts are the same length");
    check(edp_prefill_same_length({}), "an empty batch has nothing to split");
    check(!edp_prefill_joint_pass({}), "no slices is not a joint pass");
    check(!edp_prefill_joint_pass({{0, 0, 128, 1}}), "one slice is the single-prompt forward");
    for (int chunk : {256, 512, 1024, 2048, 4096}) {
        std::vector<std::vector<EdpPrefillSlice>> passes;
        check(edp_prefill_schedule(mixed, chunk, passes, err), "mixed schedule");
        check(!passes.empty() && !edp_prefill_joint_pass(passes[0]), "the first mixed pass is not joint");
        bool any_joint = false;
        for (const auto& pass : passes) any_joint = any_joint || edp_prefill_joint_pass(pass);
        check(!any_joint, "a mixed-length batch has no joint pass");
        check(edp_prefill_schedule(alike, chunk, passes, err), "equal schedule");
        check(!passes.empty(), "equal prompts produce a pass");
        for (const auto& pass : passes) check(edp_prefill_joint_pass(pass), "equal lengths stay joint");
    }
    // Three equal prompts can still split a chunk into different slice lengths. That pass is not joint.
    std::vector<std::vector<EdpPrefillSlice>> uneven;
    check(edp_prefill_schedule({{0, 0, 10}, {1, 0, 10}, {2, 0, 10}}, 8, uneven, err), "three equal prompts");
    check(!uneven.empty() && !edp_prefill_joint_pass(uneven[0]), "uneven slices are not joint");

    if (g_fail) {
        std::fprintf(stderr, "q4_edp_prefill_batch_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("q4_edp_prefill_batch_test ok\n");
    return 0;
}
