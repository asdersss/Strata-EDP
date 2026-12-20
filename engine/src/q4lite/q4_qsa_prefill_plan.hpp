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

inline int64_t qsa_topk_part_count(int64_t reach) {
    if (reach < 1) return 1;
    return (reach + kQsaTopkPartBlocks - 1) / kQsaTopkPartBlocks;
}

inline uint64_t qsa_topk_part_scratch_bytes(int64_t nq, int64_t reach) {
    const int64_t parts = qsa_topk_part_count(reach);
    if (nq < 1 || parts <= 1) return 0;
    return (uint64_t) nq * (uint64_t) parts * (uint64_t) kQsaTopkKMax * sizeof(uint64_t);
}

}  // namespace strata::q4lite
