// tests/q4lite/q4_qsa_prefill_test.cpp - score-window layout and partitioned top-k ids, no GPU.
#include "q4_qsa_prefill_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

using namespace strata::q4lite;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

static uint32_t order_bits(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    union {
        float f;
        uint32_t u;
    } x;
    x.f = v;
    return (x.u & 0x80000000u) ? ~x.u : (x.u | 0x80000000u);
}

static uint64_t block_key(float s, int b) {
    return ((uint64_t) order_bits(s) << 32) | (uint32_t) (0xffffffffu - (uint32_t) b);
}

static int key_id(uint64_t k) { return (int) (0xffffffffu - (uint32_t) k); }

// HF q4-lite width: 2048 complete-block cells plus the unfinished tail.
static int sel_width(int n_kv, int budget, int ixb) {
    const int w = budget + n_kv % ixb;
    return n_kv < w ? n_kv : w;
}

struct Query {
    int n_kv, n_bid, width, K, tail_cells, last_cells;
};

static Query query_of(int n_kv, int budget, int ixb) {
    Query q;
    q.n_kv = n_kv;
    q.n_bid = n_kv / ixb;
    q.width = sel_width(n_kv, budget, ixb);
    q.tail_cells = q.n_kv - q.n_bid * ixb;
    const int from_complete = q.width - q.tail_cells;
    q.K = (from_complete + ixb - 1) / ixb;
    q.last_cells = from_complete - (q.K - 1) * ixb;
    return q;
}

// Reference: qsa_block_topk's cell selection.  Complete blocks weigh 4, the tail weighs its cells, ties go to
// the lower block index, ids come out ascending.
static void topk_ref(const float* scores, const Query& q, int ixb, std::vector<int32_t>& ids) {
    ids.assign((size_t) q.width, -1);
    if (q.n_kv <= q.width) {
        for (int j = 0; j < q.n_kv; ++j) ids[(size_t) j] = j;
        return;
    }
    struct Item {
        uint32_t key;
        int b;
        int w;
    };
    std::vector<Item> items;
    items.reserve((size_t) q.n_bid + 1);
    for (int b = 0; b < q.n_bid; ++b) items.push_back({order_bits(scores[b]), b, ixb});
    const int tail_w = q.tail_cells;
    if (tail_w > 0) items.push_back({order_bits(scores[q.n_bid]), q.n_bid, tail_w});
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.key != b.key) return a.key > b.key;
        return a.b < b.b;
    });
    std::vector<std::pair<int, int>> take;   // (block, cells)
    int need = q.width;
    for (const Item& it : items) {
        if (need <= 0) break;
        const int c = it.w < need ? it.w : need;
        take.push_back({it.b, c});
        need -= c;
    }
    std::sort(take.begin(), take.end());
    int at = 0;
    for (const auto& t : take)
        for (int c = 0; c < t.second; ++c) ids[(size_t) at++] = t.first * ixb + c;
}

static void keep_best(std::vector<uint64_t>& keys, int K) {
    keys.erase(std::remove(keys.begin(), keys.end(), 0ull), keys.end());
    if ((int) keys.size() <= K) return;
    std::nth_element(keys.begin(), keys.begin() + K, keys.end(), [](uint64_t a, uint64_t b) { return a > b; });
    keys.resize((size_t) K);
}

static void emit_part(const std::vector<uint64_t>& sel, const Query& q, int ixb, std::vector<int32_t>& ids) {
    ids.assign((size_t) q.width, -1);
    if (q.n_kv <= q.width) {
        for (int j = 0; j < q.n_kv; ++j) ids[(size_t) j] = j;
        return;
    }
    uint64_t low = ~0ull;
    std::vector<int> blocks;
    blocks.reserve(sel.size());
    for (uint64_t k : sel) {
        if (!k) continue;
        blocks.push_back(key_id(k));
        if (k < low) low = k;
    }
    std::sort(blocks.begin(), blocks.end());
    const int last = key_id(low);
    int at = 0;
    for (int b : blocks) {
        const int nc = b == last ? q.last_cells : ixb;
        for (int c = 0; c < nc; ++c) ids[(size_t) at++] = b * ixb + c;
    }
    const int head = q.width - q.tail_cells;
    for (int c = 0; c < q.tail_cells; ++c) ids[(size_t) head + c] = q.n_bid * ixb + c;
}

// Same partition / merge structure as q4_qsa_topk_part: 4096-block lists of K keys, fan-in 16.
static void topk_part(const float* scores, const Query& q, std::vector<int32_t>& ids) {
    if (q.n_kv <= q.width) {
        ids.resize((size_t) q.width);
        for (int j = 0; j < q.n_kv; ++j) ids[(size_t) j] = j;
        return;
    }
    const int parts = (int) qsa_topk_part_count(q.n_bid);
    std::vector<std::vector<uint64_t>> lists((size_t) parts);
    for (int p = 0; p < parts; ++p) {
        const int first = p * kQsaTopkPartBlocks;
        if (first >= q.n_bid) continue;
        const int count = std::min(kQsaTopkPartBlocks, q.n_bid - first);
        lists[(size_t) p].reserve((size_t) count);
        for (int i = 0; i < count; ++i) lists[(size_t) p].push_back(block_key(scores[first + i], first + i));
        keep_best(lists[(size_t) p], q.K);
    }
    int stride = 1;
    auto merge_group = [&](int group, int nlists, bool last) {
        std::vector<uint64_t> merged;
        for (int L = 0; L < nlists; ++L) {
            const int p0 = (group * kQsaTopkFan + L) * stride;
            if (p0 >= parts) break;
            merged.insert(merged.end(), lists[(size_t) p0].begin(), lists[(size_t) p0].end());
        }
        keep_best(merged, q.K);
        if (last) emit_part(merged, q, 4, ids);
        else lists[(size_t) (group * kQsaTopkFan * stride)] = std::move(merged);
    };
    if (parts == 1) {
        emit_part(lists[0], q, 4, ids);
        return;
    }
    for (; parts > stride * kQsaTopkFan; stride *= kQsaTopkFan) {
        const int groups = (parts + stride * kQsaTopkFan - 1) / (stride * kQsaTopkFan);
        for (int g = 0; g < groups; ++g) {
            const int nlists = std::min(kQsaTopkFan, (parts + stride - 1) / stride - g * kQsaTopkFan);
            if (nlists >= 2) merge_group(g, nlists, false);
        }
    }
    const int nlists = (parts + stride - 1) / stride;
    merge_group(0, nlists, true);
}

static bool ids_eq(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

static void fill_scores(std::vector<float>& sc, int n_bid, int n_kv, unsigned seed) {
    sc.assign((size_t) n_bid + 1, 0.f);
    for (int b = 0; b < n_bid; ++b) {
        seed = seed * 1664525u + 1013904223u;
        sc[(size_t) b] = (float) (seed % 10000) / 100.f;
    }
    seed = seed * 1664525u + 1013904223u;
    sc[(size_t) n_bid] = (float) (seed % 10000) / 100.f;
    if (n_kv % 4 != 0) sc[(size_t) n_bid] += 1e9f;
}

int main() {
    // --- stride: actual reached blocks, rounded up, never past capacity
    check(qsa_score_cols(32002, 0) == 64, "short chunk stride rounds to 64");
    check(qsa_score_cols(32002, 7999) == 8064, "32k last n_bid 7999 -> 8064");
    check(qsa_score_cols(32002, 31999) == 32002, "128k stride clamps to max_blocks");
    check(qsa_score_cols(250002, 31999) == 32064, "1M capacity, 128k reach -> 32064");
    check(qsa_score_cols(250002, 249999) == 250002, "1M full reach clamps");

    // --- compact window keeps the tile inside 24 MiB and the allocated 256 x max_blocks buffer
    {
        const QsaPrefillWindow w = qsa_prefill_window(256, 32002, 31999, true);
        check(w.stride == 32002, "128k compact stride");
        check(w.win * w.stride * 4 <= kQsaL2WindowBytes, "128k tile fits 24 MiB");
        check(w.win * w.stride <= 256 * 32002, "128k tile fits scratch");
        check(w.win >= 32 && w.win % 32 == 0, "128k window aligned");
        const int64_t old_bytes = 256ll * 32002 * 4;
        check(w.win * w.stride * 4 < old_bytes, "128k compact tile smaller than 256 x max_blocks");
    }
    {
        const QsaPrefillWindow w = qsa_prefill_window(256, 250002, 31999, true);
        check(w.stride == 32064, "1M-cap 128k stride");
        check(w.win * w.stride * 4 <= kQsaL2WindowBytes, "1M-cap 128k tile fits 24 MiB");
        check(256ll * 250002 * 4 > kQsaL2WindowBytes, "old 1M-cap tile overflowed 24 MiB");
        check(w.win * w.stride <= 256ll * 250002, "1M-cap tile fits scratch");
    }
    {
        const QsaPrefillWindow w = qsa_prefill_window(256, 32002, 7999, true);
        check(w.stride == 8064, "32k compact stride");
        check(w.win > 256, "32k compact window wider than sel_batch");
        check(w.win * w.stride * 4 <= kQsaL2WindowBytes, "32k tile fits 24 MiB");
        check(w.win <= kQsaMaxWindow, "window cap");
    }
    {
        const QsaPrefillWindow w = qsa_prefill_window(256, 250002, 249999, true);
        check(w.stride == 250002, "1M stride");
        check(w.win * w.stride * 4 <= kQsaL2WindowBytes, "1M tile fits 24 MiB");
        check(w.win >= 1, "1M window at least one query");
    }
    {
        const QsaPrefillWindow w = qsa_prefill_window(256, 32002, 31999, false);
        check(w.stride == 32002 && w.win == 256, "kill switch keeps 256 x max_blocks");
    }

    check(qsa_topk_part_count(4096) == 1, "one partition at 16k tokens");
    check(qsa_topk_part_count(4097) == 2, "two partitions past 4096 blocks");
    check(qsa_topk_part_count(32000) == 8, "128k -> 8 partitions");
    check(qsa_topk_part_scratch_bytes(256, 4096) == 0, "no scratch for one partition");
    check(qsa_topk_part_scratch_bytes(256, 32000) == 256ull * 8 * 513 * 8, "128k scratch bytes");

    // --- partitioned ids match the cell-weighted reference, including ties, tail, identity, 32k-1M depths
    const int cases[][2] = {{16, 100},     {2048, 1},    {2052, 2},    {4096, 3},    {4097, 4},
                            {8192, 5},     {16384, 6},   {32768, 7},   {65536, 8},   {128000, 9},
                            {128001, 10},  {262144, 11}, {1000000, 12}};
    for (const auto& c : cases) {
        const int n_kv = c[0];
        const Query q = query_of(n_kv, 2048, 4);
        std::vector<float> sc;
        fill_scores(sc, q.n_bid, n_kv, (unsigned) c[1] * 17u + 3u);
        // plant a few ties so lowest-index wins
        if (q.n_bid > 8) {
            sc[3] = sc[7] = 42.f;
            sc[4] = sc[7];
        }
        std::vector<int32_t> ref, part;
        topk_ref(sc.data(), q, 4, ref);
        topk_part(sc.data(), q, part);
        char name[80];
        std::snprintf(name, sizeof name, "topk ids n_kv=%d", n_kv);
        check(ids_eq(ref, part), name);
        if (!ids_eq(ref, part) && ref.size() < 16) {
            std::fprintf(stderr, "  ref:");
            for (int32_t v : ref) std::fprintf(stderr, " %d", v);
            std::fprintf(stderr, "\n  part:");
            for (int32_t v : part) std::fprintf(stderr, " %d", v);
            std::fprintf(stderr, "\n");
        }
        bool asc = true;
        for (size_t i = 1; i < part.size(); ++i) asc = asc && part[i] > part[i - 1];
        std::snprintf(name, sizeof name, "topk ascending n_kv=%d", n_kv);
        check(asc, name);
        if (n_kv > q.width && q.tail_cells > 0) {
            const int head = q.width - q.tail_cells;
            bool tail = true;
            for (int t = 0; t < q.tail_cells; ++t) tail = tail && part[(size_t) head + t] == q.n_bid * 4 + t;
            std::snprintf(name, sizeof name, "topk tail cells n_kv=%d", n_kv);
            check(tail, name);
        }
    }

    if (g_fail) {
        std::fprintf(stderr, "q4_qsa_prefill_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("q4_qsa_prefill_test ok\n");
    return 0;
}
