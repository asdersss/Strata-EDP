// src/models/deepseek41/prefill_pack_test.cpp - packed prompt-body admission (host only).
#include "models/deepseek41/prefill_pack.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::models::deepseek41::prefillp;

static int g_fail = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                        \
        }                                                                    \
    } while (0)

static void test_off_and_one_stay_serial() {
    const int toks[] = {8, 16, 32};
    int out[4] = {};
    CHECK(pack_group(toks, nullptr, 3, 1, 8192, out, 4) == 1 && out[0] == 0);
    CHECK(pack_group(toks, nullptr, 3, 0, 8192, out, 4) == 1 && out[0] == 0);
    const auto groups = pack_groups({8, 16, 32}, 1, 8192);
    CHECK(groups.size() == 3);
    CHECK(groups[0] == std::vector<int>{0});
    CHECK(groups[1] == std::vector<int>{1});
    CHECK(groups[2] == std::vector<int>{2});
}

static void test_batch_and_token_budget() {
    // bodies 7, 15, 31. Cap 2 takes the first two.
    const auto capped = pack_groups({8, 16, 32}, 2, 8192);
    CHECK(capped.size() == 2);
    CHECK(capped[0] == std::vector<int>({0, 1}));
    CHECK(capped[1] == std::vector<int>({2}));

    // bodies 100, 100, 100 with a 150-token budget: first alone cannot take the second.
    const auto split = pack_groups({101, 101, 101}, 16, 150);
    CHECK(split.size() == 3);
    CHECK(split[0] == std::vector<int>({0}));
    CHECK(split[1] == std::vector<int>({1}));
    CHECK(split[2] == std::vector<int>({2}));

    // two short bodies fit, the third starts the next group
    const auto mixed = pack_groups({41, 41, 41}, 16, 100);
    CHECK(mixed.size() == 2);
    CHECK(mixed[0] == std::vector<int>({0, 1}));
    CHECK(mixed[1] == std::vector<int>({2}));

    // a body longer than the budget runs alone and does not block the next prompt
    const auto lone = pack_groups({9000, 10}, 16, 8192);
    CHECK(lone.size() == 2);
    CHECK(lone[0] == std::vector<int>({0}));
    CHECK(lone[1] == std::vector<int>({1}));
}

static void test_cancel_skips_without_using_budget() {
    const int toks[] = {100, 100, 100};
    const uint8_t cancel[] = {0, 1, 0};
    int out[4] = {};
    const int n = pack_group(toks, cancel, 3, 16, 150, out, 4);
    CHECK(n == 1 && out[0] == 0);
    const auto groups = pack_groups({100, 100, 100}, 16, 150, {0, 1, 0});
    CHECK(groups.size() == 2);
    CHECK(groups[0] == std::vector<int>({0}));
    CHECK(groups[1] == std::vector<int>({2}));
    const auto all_cancelled = pack_groups({8, 8}, 4, 8192, {1, 1});
    CHECK(all_cancelled.empty());
}

static void test_body_tokens() {
    CHECK(body_tokens(0) == 0);
    CHECK(body_tokens(1) == 0);
    CHECK(body_tokens(1024) == 1023);
}

int main() {
    test_off_and_one_stay_serial();
    test_batch_and_token_budget();
    test_cancel_skips_without_using_budget();
    test_body_tokens();
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    return 0;
}
