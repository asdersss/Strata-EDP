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

// CUDA emit_cells: set one bitmap bit per kept block, then write that block's cells in ascending order.
// `id_base` turns a global block id into the bitmap index.  Returns false if an index falls outside `bit_words`.
static bool emit_bitmap(const std::vector<uint64_t>& sel, const Query& q, int ixb, int id_base, int bit_words,
                        std::vector<int32_t>& ids) {
    ids.assign((size_t) q.width, -1);
    if (q.n_kv <= q.width) {
        for (int j = 0; j < q.n_kv; ++j) ids[(size_t) j] = j;
        return true;
    }
    std::vector<unsigned> bits((size_t) bit_words, 0u);
    uint64_t low = ~0ull;
    for (uint64_t key : sel) {
        if (!key) continue;
        const int b = key_id(key);
        const int local = b - id_base;
        if (b < 0 || b >= q.n_bid || local < 0 || (local >> 5) >= bit_words) return false;
        bits[(size_t) (local >> 5)] |= 1u << (local & 31);
        if (key < low) low = key;
    }
    const int last = key_id(low);
    int run = 0;
    for (int w = 0; w < bit_words; ++w) {
        unsigned m = bits[(size_t) w];
        while (m) {
            int bit = 0;
            while (((m >> bit) & 1u) == 0u) ++bit;
            m &= m - 1;
            const int b = id_base + w * 32 + bit;
            int at = run * ixb;
            if (b > last) at -= ixb - q.last_cells;
            const int nc = b == last ? q.last_cells : ixb;
            for (int c = 0; c < nc; ++c) ids[(size_t) (at + c)] = b * ixb + c;
            ++run;
        }
    }
    const int head = q.width - q.tail_cells;
    for (int c = 0; c < q.tail_cells; ++c) ids[(size_t) head + c] = q.n_bid * ixb + c;
    return true;
}

// Partition-local indexing for every complete block, including blocks past PART.
static void check_partition_local(int n_bid, const char* tag) {
    const int parts = (int) qsa_topk_part_count(n_bid);
    const int shared_words = kQsaTopkPartBlocks / 32;
    bool local_ok = true, shared_ok = true;
    for (int b = 0; b < n_bid; ++b) {
        const int part = b / kQsaTopkPartBlocks;
        const int local = qsa_topk_part_local(b, part);
        local_ok = local_ok && part < parts && local >= 0 && local < kQsaTopkPartBlocks;
        local_ok = local_ok && (local >> 5) < shared_words;
        if (b >= kQsaTopkPartBlocks) shared_ok = shared_ok && (b >> 5) >= shared_words;
    }
    char name[96];
    std::snprintf(name, sizeof name, "%s partition-local ids n_blocks=%d", tag, n_bid);
    check(local_ok, name);
    std::snprintf(name, sizeof name, "%s shared bitmap covers n_blocks=%d", tag, n_bid);
    check(n_bid <= kQsaTopkPartBlocks ? qsa_topk_bit_words(n_bid) <= shared_words : shared_ok, name);
    if (n_bid > kQsaTopkPartBlocks) {
        std::snprintf(name, sizeof name, "%s global id %d is outside the partition bitmap", tag, kQsaTopkPartBlocks);
        check((kQsaTopkPartBlocks >> 5) >= shared_words, name);
        std::snprintf(name, sizeof name, "%s merge bitmap words n_blocks=%d", tag, n_bid);
        check(qsa_topk_bit_words(n_bid) > shared_words, name);
        check(qsa_topk_emit_bitmap_bytes(1, n_bid) >= (uint64_t) qsa_topk_bit_words(n_bid) * 4u, name);
    }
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

// Host model of block_exclusive_sum: 256 threads, 8 warps, 33 scan slots.
static void block_exclusive_sum_cpu(const int* val, int* exclusive, int* total) {
    int warp_sum[kQsaTopkWarps];
    for (int warp = 0; warp < kQsaTopkWarps; ++warp) {
        int run = 0;
        for (int lane = 0; lane < 32; ++lane) {
            const int tid = warp * 32 + lane;
            exclusive[tid] = run;
            run += val[tid];
        }
        warp_sum[warp] = run;
    }
    int prefix = 0;
    for (int warp = 0; warp < kQsaTopkWarps; ++warp) {
        for (int lane = 0; lane < 32; ++lane) exclusive[warp * 32 + lane] += prefix;
        prefix += warp_sum[warp];
    }
    *total = prefix;
}

// merge_kernel select_topk / block_exclusive_sum shared layout.  The scan buffer is 33 ints.
// Lane 31 writes slot `warp` at byte offset warp*4.  `tid >> 3` is that offset only for lanes below 8.
static void check_merge_scan_layout() {
    check(kQsaTopkThreads == 256, "merge CTA is 256 threads");
    check(kQsaTopkWarps == 8, "merge CTA is 8 warps");
    check(kQsaTopkScanInts == 33, "scan buffer holds 8 warp totals and the block total");
    check(kQsaTopkScanInts > kQsaTopkWarps, "block total sits past the warp slots");
    check(qsa_topk_scan_byte_offset(0) % 4 == 0, "scan slot 0 is 4-byte aligned");
    check(qsa_topk_scan_byte_offset(32) == 128, "block total is at byte 128");
    check(qsa_topk_scan_byte_offset(kQsaTopkScanInts - 1) + 4 == kQsaTopkScanInts * 4, "scan buffer ends after slot 32");

    bool lane31_aligned = true, lane31_in_bounds = true, reused_diff_address_bad = false;
    for (int tid = 0; tid < kQsaTopkThreads; ++tid) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int diff = tid >> 5;                 // differences[warp], written by lane 0
        const int scan_off = qsa_topk_scan_byte_offset(warp);
        lane31_aligned = lane31_aligned && scan_off % 4 == 0 && warp >= 0 && warp < kQsaTopkWarps;
        lane31_in_bounds = lane31_in_bounds && warp < kQsaTopkScanInts && 32 < kQsaTopkScanInts;
        // The failing CUDA 13 merge store reused differences[tid/32] formed as tid>>3.
        // Lane 0 lands on warp*4.  Lane 31 lands on warp*4+3, which is not 4-byte aligned.
        if (lane == 0) check((tid >> 3) == scan_off, "lane 0 differences address matches warp*4");
        if (lane == 31) {
            const int reused = tid >> 3;
            reused_diff_address_bad = reused_diff_address_bad || (reused % 4) != 0 || reused != scan_off;
            check(reused == scan_off + 3, "lane 31 tid>>3 is three bytes past the warp slot");
        }
        check(diff >= 0 && diff < kQsaTopkWarps, "differences warp index is inside the low half");
        check(8 + diff < kQsaTopkDiffs, "differences high-half index is inside 16");
        check((tid >> 5) % kQsaTopkHistCopies < kQsaTopkHistCopies, "histogram copy index");
        check(tid < kQsaTopkBins, "histogram bin index is the thread id");
    }
    check(lane31_aligned && lane31_in_bounds, "lane 31 scan store is aligned and inside 33 ints");
    check(reused_diff_address_bad, "reusing tid>>3 for the lane 31 scan store is misaligned");

    // synth-16896: 4224 blocks, 2 partitions, last merge is kItemsFew and count > K.
    const int n_bid = 4224;
    const int parts = (int) qsa_topk_part_count(n_bid);
    const int lists = parts;   // stride 1, one group
    const int K = 512;
    const int last_n = n_bid - (parts - 1) * kQsaTopkPartBlocks;
    const int count = (lists - 1) * K + last_n;
    const int items_few = qsa_topk_merge_items(7);
    const int items_fan = qsa_topk_merge_items(kQsaTopkFan);
    check(parts == 2 && lists <= 7, "16896-token merge is the few-list last merge");
    check(items_few == 15 && items_fan == 33, "merge Items are 15 and 33");
    check(count == 640 && count > K, "16896-token merge count exceeds K, so select_topk scans");
    check(items_few * kQsaTopkThreads >= count, "15 keys a thread cover the 16896-token merge");
    check(items_fan * kQsaTopkThreads >= kQsaTopkFan * kQsaTopkKMax, "33 keys a thread cover a FAN merge");
    check(kQsaTopkKMax <= 513, "selected ranks stay inside sel[KMAX]");
    check(128 < kQsaTopkTies, "fast-path tie buffer covers a boundary of 128");

    int val[kQsaTopkThreads], exclusive[kQsaTopkThreads], total = 0;
    for (int tid = 0; tid < kQsaTopkThreads; ++tid) val[tid] = (tid % 5) == 0 ? 1 : 0;
    block_exclusive_sum_cpu(val, exclusive, &total);
    int expect = 0;
    bool scan_ok = total == 52;
    for (int tid = 0; tid < kQsaTopkThreads; ++tid) {
        scan_ok = scan_ok && exclusive[tid] == expect;
        expect += val[tid];
    }
    check(scan_ok && expect == total, "exclusive scan ranks match a serial prefix");

    // select_topk stores key j at rank, rank+1, ... and only ranks below KMAX are written.
    int rank = exclusive[0];
    int stored = 0;
    for (int j = 0; j < items_few; ++j) {
        if (val[(j * 32) % kQsaTopkThreads]) {
            if ((unsigned) rank < (unsigned) kQsaTopkKMax) ++stored;
            ++rank;
        }
    }
    check(stored <= kQsaTopkKMax, "select_topk stores stay inside sel[KMAX]");
}

static void fill_scores(std::vector<float>& sc, int n_bid, int n_kv, unsigned seed);

// One window can hold queries on both sides of PART.  The short query is emitted by its partition.
// The long query is emitted by the merge.  The merge must leave the short query's ids alone.
static void check_mixed_window() {
    const int n_kvs[] = {16000, 16384, 16385, 16388, 16896, 20000, 32768};
    const int reach_blocks = 32768 / 4 + 1;
    check(qsa_topk_part_count(reach_blocks) > 1, "32k window needs more than one partition");
    bool saw_short = false, saw_long = false;
    for (int n_kv : n_kvs) {
        const Query q = query_of(n_kv, 2048, 4);
        const int writer = qsa_topk_ids_writer(q.n_kv, q.width, q.n_bid);
        char name[96];
        if (q.n_kv <= q.width) {
            std::snprintf(name, sizeof name, "mixed window identity n_kv=%d", n_kv);
            check(writer == 0, name);
        } else if (q.n_bid <= kQsaTopkPartBlocks) {
            saw_short = true;
            std::snprintf(name, sizeof name, "mixed window partition emit n_kv=%d n_bid=%d", n_kv, q.n_bid);
            check(writer == 1, name);
        } else {
            saw_long = true;
            std::snprintf(name, sizeof name, "mixed window merge emit n_kv=%d n_bid=%d", n_kv, q.n_bid);
            check(writer == 2, name);
        }
        std::vector<float> sc;
        fill_scores(sc, q.n_bid, n_kv, (unsigned) n_kv * 9u + 1u);
        if (q.n_bid > 16) {
            sc[1] = sc[2] = 0.f;
            sc[3] = -0.f;
            sc[8] = sc[9] = 7.5f;
            sc[q.n_bid - 1] = -3.f;
        }
        std::vector<int32_t> ref, part;
        topk_ref(sc.data(), q, 4, ref);
        topk_part(sc.data(), q, part);
        std::snprintf(name, sizeof name, "mixed window ids n_kv=%d", n_kv);
        check(ids_eq(ref, part), name);
    }
    check(saw_short && saw_long, "mixed window contains n_bid on both sides of PART");

    // Live reach grows through the chunk.  Holding the row stride keeps one scratch size.
    const int64_t stride = 32002;
    const uint64_t held = qsa_topk_hold_bytes(192, stride);
    check(held > 0, "128k stride holds merge scratch");
    check(qsa_topk_hold_bytes(192, stride) == held, "held scratch does not follow the live reach");
    check(qsa_topk_part_scratch_bytes(192, 4097) < qsa_topk_part_scratch_bytes(192, stride),
          "live candidate scratch grows with reach");
    check(qsa_topk_bit_words(4128) != qsa_topk_bit_words(4160), "live emit bitmap grows with reach");
    check(qsa_topk_emit_bitmap_bytes(192, 4160) < qsa_topk_emit_bitmap_bytes(192, 4192),
          "aligned emit bitmap grows within the held stride");
    check(held >= qsa_topk_part_scratch_bytes(192, stride) + qsa_topk_emit_bitmap_bytes(192, stride),
          "held scratch covers candidates and the emit bitmap");
}

static void check_score_shapes() {
    const int n_kvs[] = {16896, 32768};
    for (int n_kv : n_kvs) {
        const Query q = query_of(n_kv, 2048, 4);
        check(q.n_bid > kQsaTopkPartBlocks, "score-shape case is past one partition");
        struct Shape {
            const char* tag;
            int kind;
        };
        const Shape shapes[] = {{"ties", 0}, {"zeros", 1}, {"negative", 2}, {"signed-zero", 3}};
        for (const Shape& sh : shapes) {
            std::vector<float> sc((size_t) q.n_bid + 1, 0.f);
            for (int b = 0; b < q.n_bid; ++b) {
                if (sh.kind == 0) sc[(size_t) b] = (b % 17) == 0 ? 4.f : 1.f;
                else if (sh.kind == 1) sc[(size_t) b] = 0.f;
                else if (sh.kind == 2) sc[(size_t) b] = -0.25f * (float) ((b % 9) - 4);
                else sc[(size_t) b] = (b & 1) ? -0.f : 0.f;
            }
            sc[(size_t) q.n_bid] = (n_kv % 4) ? 1e9f : 0.f;
            std::vector<int32_t> ref, part, again;
            topk_ref(sc.data(), q, 4, ref);
            topk_part(sc.data(), q, part);
            topk_part(sc.data(), q, again);
            char name[96];
            std::snprintf(name, sizeof name, "%s ids n_kv=%d", sh.tag, n_kv);
            check(ids_eq(ref, part), name);
            std::snprintf(name, sizeof name, "%s ids repeat n_kv=%d", sh.tag, n_kv);
            check(ids_eq(part, again), name);
        }
    }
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
    check(qsa_topk_part_count(262144) == 64, "1M context -> 64 partitions");
    check(qsa_topk_part_scratch_bytes(256, 4096) == 0, "no scratch for one partition");
    check(qsa_topk_part_scratch_bytes(256, 32000) == 256ull * 8 * 513 * 8, "128k scratch bytes");
    check(qsa_topk_bit_words(4096) == 128, "one partition bitmap is 128 words");
    check(qsa_topk_bit_words(4097) == 129, "4097 blocks need 129 bitmap words");
    check(qsa_topk_bit_words(262144) == 8192, "1M context bitmap is 8192 words");
    check(qsa_topk_part_local(4096, 1) == 0, "block 4096 is local id 0 of partition 1");
    check(qsa_topk_part_local(5000, 1) == 904, "block 5000 is local id 904 of partition 1");
    check(qsa_topk_emit_bitmap_bytes(1, 4096) == 0, "no merge bitmap for one partition");
    check_partition_local(4096, "16k");
    check_partition_local(4097, "boundary");
    check_partition_local(5000, "5k");
    check_partition_local(32000, "128k");
    check_partition_local(262144, "1M");
    check_merge_scan_layout();
    check_mixed_window();
    check_score_shapes();

    // --- partitioned ids match the cell-weighted reference, including ties, tail, identity, 32k-1M depths
    const int cases[][2] = {{16, 100},     {2048, 1},    {2052, 2},    {4096, 3},    {4097, 4},
                            {8192, 5},     {16384, 6},   {16385, 13},  {16388, 14},  {16896, 15},
                            {20000, 16},   {32768, 7},   {65536, 8},   {128000, 9},  {128001, 10},
                            {262144, 11},  {1000000, 12}, {1048576, 17}};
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

    // --- n_blocks > PART: partition-local bitmap indices, merge bitmap covers every block, ids match the reference
    const int block_cases[] = {4096, 4097, 4224, 5000, 32000, 262144};
    for (int n_bid : block_cases) {
        const int n_kv = n_bid * 4;
        const Query q = query_of(n_kv, 2048, 4);
        check(q.n_bid == n_bid, "n_blocks case uses complete blocks only");
        std::vector<float> sc;
        fill_scores(sc, q.n_bid, n_kv, (unsigned) n_bid * 13u + 5u);
        // Force at least one selected block past the first partition when the query is longer than PART.
        if (n_bid > kQsaTopkPartBlocks) {
            for (int b = kQsaTopkPartBlocks; b < n_bid && b < kQsaTopkPartBlocks + 8; ++b) sc[(size_t) b] = 1000.f;
        }
        std::vector<int32_t> ref, part;
        topk_ref(sc.data(), q, 4, ref);
        topk_part(sc.data(), q, part);
        char name[96];
        std::snprintf(name, sizeof name, "topk ids n_blocks=%d", n_bid);
        check(ids_eq(ref, part), name);

        const int parts = (int) qsa_topk_part_count(q.n_bid);
        std::vector<uint64_t> merged;
        bool local_ok = true;
        for (int p = 0; p < parts; ++p) {
            const int first = p * kQsaTopkPartBlocks;
            if (first >= q.n_bid) continue;
            const int count = std::min(kQsaTopkPartBlocks, q.n_bid - first);
            std::vector<uint64_t> keys;
            for (int i = 0; i < count; ++i) {
                const int global_id = first + i;
                const int local = qsa_topk_part_local(global_id, p);
                local_ok = local_ok && local == i && local >= 0 && local < kQsaTopkPartBlocks;
                keys.push_back(block_key(sc[(size_t) global_id], global_id));
            }
            keep_best(keys, q.K);
            if (q.n_bid <= kQsaTopkPartBlocks) {
                std::vector<int32_t> emitted;
                const bool fit = emit_bitmap(keys, q, 4, 0, kQsaTopkPartBlocks / 32, emitted);
                std::snprintf(name, sizeof name, "partition emit fits shared bitmap n_blocks=%d", n_bid);
                check(fit && ids_eq(ref, emitted), name);
            } else {
                merged.insert(merged.end(), keys.begin(), keys.end());
            }
        }
        std::snprintf(name, sizeof name, "partition-local index n_blocks=%d", n_bid);
        check(local_ok, name);
        if (q.n_bid > kQsaTopkPartBlocks) {
            keep_best(merged, q.K);
            bool past = false;
            for (uint64_t key : merged) past = past || key_id(key) >= kQsaTopkPartBlocks;
            std::snprintf(name, sizeof name, "selection keeps a block past PART n_blocks=%d", n_bid);
            check(past, name);
            std::vector<int32_t> shared_try, merged_ids;
            const bool shared_fit = emit_bitmap(merged, q, 4, 0, kQsaTopkPartBlocks / 32, shared_try);
            std::snprintf(name, sizeof name, "shared partition bitmap rejects n_blocks=%d", n_bid);
            check(!shared_fit, name);
            const int words = qsa_topk_bit_words(q.n_bid);
            const bool merge_fit = emit_bitmap(merged, q, 4, 0, words, merged_ids);
            std::snprintf(name, sizeof name, "merge bitmap emit n_blocks=%d", n_bid);
            check(merge_fit && ids_eq(ref, merged_ids), name);
        }
    }

    if (g_fail) {
        std::fprintf(stderr, "q4_qsa_prefill_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("q4_qsa_prefill_test ok\n");
    return 0;
}
