// q4_qsa_prefill.hpp - q4-lite prefill QSA scoring and top-k.
//
//   q4_qsa_scores_bf16     BF16 tensor-core block scores (sm_80+).  Kill switch: STRATA_Q4_QSA_BF16=0
//   q4_qsa_topk_part       partitioned radix select, same ids as qsa_block_topk.  Kill switch: STRATA_Q4_QSA_TOPK_PART=0
//   q4_qsa_l2win_on        compact score stride + ~24 MiB windows.  Kill switch: STRATA_Q4_QSA_L2WIN=0
//
// Adapted from jesdga95/basalt (MIT).  HIP builds compile this file; the BF16 MMA path returns false there.
#pragma once

#include "q4_qsa_prefill_plan.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

bool q4_qsa_bf16_on();
bool q4_qsa_topk_part_on();
bool q4_qsa_l2win_on();

/// True when the BF16 scorer can run on this device and geometry (opts shared memory in once per device).
bool q4_qsa_scores_bf16_ready(const strata::kernels::QsaShapes& s);

/// Block scores in BF16 MMA.  `max_blocks` is the score row stride and must be >= every query's n_bid + 1.
/// False (nothing launched): kill switch, HIP, a card below sm_80, another geometry.
bool q4_qsa_scores_bf16(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                        int64_t max_blocks, const strata::kernels::QsaShapes& s, float* scores, cudaStream_t stream,
                        int64_t active_blocks);

/// Partitioned radix select.  Same selected cells as qsa_block_topk, including tail +1e9 and lowest-index ties.
/// Scratch holds partition candidates and the merge bitmap.  It is kept for the score-row stride and reused;
/// a smaller scratch slices the query batch.  False: kill switch, geometry, no scratch when more than one
/// partition is needed.  The launch does not copy steps back to the host.
bool q4_qsa_topk_part(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                      const strata::kernels::QsaShapes& s, int32_t* ids, cudaStream_t stream, int64_t active_blocks);

void q4_qsa_prefill_release();

}  // namespace strata::q4lite::gpu
