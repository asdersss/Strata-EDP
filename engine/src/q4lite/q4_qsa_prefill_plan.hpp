// q4_qsa_prefill_plan.hpp - CPU-side layout of the q4-lite QSA prefill score tile.
//
// The score scratch is sel_batch rows of max_blocks floats.  A long --max-context makes every row as wide as
// the capacity, so a 256-query tile at 128k already sits near 32 MiB and at 1M is hundreds of MiB: the
// subsequent top-k then re-reads those scores from DRAM.  Size the row stride to the blocks this chunk
// actually reaches (rounded up) and cut the query window so the tile stays within ~24 MiB, which fits in
// the RTX 5090's 96 MB L2 with room for the rest of the working set.
//
// Adapted from jesdga95/basalt (MIT), src/models/qwen4exp/prefill/qsa.cpp.
#pragma once

#include <cstdint>

namespace strata::q4lite {

inline constexpr int64_t kQsaL2WindowBytes = 24ll << 20;   // score tile kept in L2 between score and top-k
inline constexpr int kQsaScoreAlign = 64;                  // row stride rounding
inline constexpr int kQsaSelBatch = 256;                   // allocated score rows
inline constexpr int kQsaMaxWindow = 4096;                 // cap on queries scored in one launch
inline constexpr int kQsaWindowAlign = 32;                 // BF16 scorer tile is 32 queries

struct QsaPrefillWindow {
    int64_t stride = 0;   // floats between score rows
    int64_t win = 0;      // queries scored and selected together
};

/// Row stride for a chunk whose last query has completed `last_n_bid` blocks.  Need last_n_bid + 1 scores
/// (blocks 0..n_bid); Basalt rounds last_n_bid + 2 so the tail slot stays inside the aligned width.
inline int64_t qsa_score_cols(int64_t max_blocks, int64_t last_n_bid) {
    if (max_blocks < 1) max_blocks = 1;
    int64_t need = last_n_bid + 2;
    if (need < 1) need = 1;
    int64_t cols = (need + kQsaScoreAlign - 1) / kQsaScoreAlign * kQsaScoreAlign;
    if (cols > max_blocks) cols = max_blocks;
    return cols;
}

/// Window and stride for one prefill chunk.  `compact == false` keeps the historical 256 x max_blocks tile.
inline QsaPrefillWindow qsa_prefill_window(int64_t sel_batch, int64_t max_blocks, int64_t last_n_bid, bool compact) {
    QsaPrefillWindow o;
    if (sel_batch < 1) sel_batch = 1;
    if (max_blocks < 1) max_blocks = 1;
    if (!compact) {
        o.stride = max_blocks;
        o.win = sel_batch;
        return o;
    }
    const int64_t cols = qsa_score_cols(max_blocks, last_n_bid);
    const int64_t buf_rows = (sel_batch * max_blocks) / cols;
    const int64_t row_bytes = cols * 4;
    const int64_t l2_rows = row_bytes > 0 ? (kQsaL2WindowBytes / row_bytes) : 1;
    int64_t rows = buf_rows < l2_rows ? buf_rows : l2_rows;
    if (rows < 1) rows = 1;
    if (rows >= kQsaWindowAlign) rows = (rows / kQsaWindowAlign) * kQsaWindowAlign;
    if (rows > kQsaMaxWindow) rows = kQsaMaxWindow;
    while (rows > 1 && rows * cols > sel_batch * max_blocks) --rows;
    o.stride = cols;
    o.win = rows;
    return o;
}

/// Partitioned top-k geometry (matches qsa_block_topk_part).
inline constexpr int kQsaTopkPartBlocks = 4096;
inline constexpr int kQsaTopkKMax = 513;
inline constexpr int kQsaTopkFan = 16;
inline constexpr int kQsaTopkThreads = 256;
inline constexpr int kQsaTopkWarps = kQsaTopkThreads / 32;
inline constexpr int kQsaTopkScanInts = 33;   // warp totals 0..7, plus the block total at 32
inline constexpr int kQsaTopkDiffs = 16;      // 8 warp OR-reductions, low half then high half
inline constexpr int kQsaTopkHistCopies = 4;
inline constexpr int kQsaTopkBins = 256;
inline constexpr int kQsaTopkTies = 512;

/// Byte offset of scan slot `index` from the scan buffer.  The lane-31 store writes slot `warp`,
/// so the address is `base + warp * 4`.  `tid >> 3` equals that offset only when the lane is below 8.
inline int qsa_topk_scan_byte_offset(int index) { return index * (int) sizeof(int); }

/// Keys one merge thread holds for `lists` candidate lists of KMAX keys.
inline constexpr int qsa_topk_merge_items(int lists) {
    if (lists < 1) lists = 1;
    return (lists * kQsaTopkKMax + kQsaTopkThreads - 1) / kQsaTopkThreads;
}

inline int64_t qsa_topk_part_count(int64_t reach) {
    if (reach < 1) return 1;
    return (reach + kQsaTopkPartBlocks - 1) / kQsaTopkPartBlocks;
}

/// Words in an emit bitmap of `n_bid` complete blocks.  One partition needs PART/32 words; a longer query needs
/// one bit per complete block, up to 262144 blocks at a 1M-token context.
inline int qsa_topk_bit_words(int64_t n_bid) {
    if (n_bid < 1) return 1;
    return (int) ((n_bid + 31) / 32);
}

/// Block `global_id` inside partition `part`, as an index in 0..PART-1.  The partition emit bitmap is indexed
/// with this local id.  A global id >= PART is outside that bitmap.
inline int qsa_topk_part_local(int global_id, int part) {
    return global_id - part * kQsaTopkPartBlocks;
}

inline uint64_t qsa_topk_part_scratch_bytes(int64_t nq, int64_t reach) {
    const int64_t parts = qsa_topk_part_count(reach);
    if (nq < 1 || parts <= 1) return 0;
    return (uint64_t) nq * (uint64_t) parts * (uint64_t) kQsaTopkKMax * sizeof(uint64_t);
}

/// Per-query emit bitmap for the merge path, 8-byte aligned.  Zero when one partition covers `reach`.
inline uint64_t qsa_topk_emit_bitmap_bytes(int64_t nq, int64_t reach) {
    if (nq < 1 || qsa_topk_part_count(reach) <= 1) return 0;
    const uint64_t words = (uint64_t) qsa_topk_bit_words(reach);
    const uint64_t bytes = words * sizeof(uint32_t);
    return (uint64_t) nq * ((bytes + 7u) & ~7ull);
}

/// Bytes to hold for `nq` queries whose score rows are `max_blocks` wide.  The live reach grows through
/// the chunk and the emit bitmap grows with it; holding the stride once keeps the allocation still.
inline uint64_t qsa_topk_hold_bytes(int64_t nq, int64_t max_blocks) {
    return qsa_topk_part_scratch_bytes(nq, max_blocks) + qsa_topk_emit_bitmap_bytes(nq, max_blocks);
}

/// Which kernel writes a query's ids when the window needs more than one partition.
/// 0: identity, written by partition 0.  1: partition 0 selects and emits.  2: the last merge emits.
/// A query with at most PART blocks stays on 1 even when a later query in the same window needs the merge.
inline int qsa_topk_ids_writer(int n_kv, int width, int n_bid) {
    if (n_kv <= width) return 0;
    if (n_bid <= kQsaTopkPartBlocks) return 1;
    return 2;
}

}  // namespace strata::q4lite
