// src/program/serve/edp_verify_group_test.cpp - speculative verify groups stay inside the batch row cap.
#include "batch_plan.hpp"

#include <cstdio>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                             \
    do {                                                                     \
        if (!(c)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                        \
        }                                                                    \
    } while (0)

static int group_rows(const std::vector<size_t>& group, const std::vector<int>& rows) {
    int n = 0;
    for (size_t i : group) n += rows[i];
    return n;
}

static void check_partition(const std::vector<int>& rows, int cap) {
    const auto groups = basalt::program::serve::batch_groups(rows, cap);
    std::vector<int> seen(rows.size(), 0);
    for (const auto& group : groups) {
        CHECK(!group.empty());
        const int n = group_rows(group, rows);
        if (group.size() > 1 || rows[group[0]] <= cap) CHECK(n <= cap);
        for (size_t i : group) {
            CHECK(i < rows.size());
            if (i < rows.size()) ++seen[i];
        }
    }
    for (int s : seen) CHECK(s == 1);
}

static void test_spec6_eleven_full_windows_split() {
    // 11 slots x 6 rows = 66, the overflow the decode worker logged.
    std::vector<int> rows(11, 6);
    const auto groups = basalt::program::serve::batch_groups(rows, 64);
    CHECK(groups.size() >= 2);
    check_partition(rows, 64);
}

static void test_spec6_sixteen_and_spec3_thirty_two() {
    check_partition(std::vector<int>(16, 6), 64);
    check_partition(std::vector<int>(32, 3), 64);
    check_partition(std::vector<int>(32, 6), 64);
}

static void test_a_batch_that_fits_stays_one_group() {
    const auto groups = basalt::program::serve::batch_groups(std::vector<int>(8, 6), 64);
    CHECK(groups.size() == 1);
    CHECK(groups[0].size() == 8);
}

int main() {
    test_spec6_eleven_full_windows_split();
    test_spec6_sixteen_and_spec3_thirty_two();
    test_a_batch_that_fits_stays_one_group();
    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    return 0;
}
