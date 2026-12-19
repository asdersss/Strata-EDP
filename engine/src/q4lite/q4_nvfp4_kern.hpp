// src/q4lite/q4_nvfp4_kern.hpp - CUDA entry points for --kv nvfp4. The CPU test does not include this.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

// Append N tokens. `steps` is N records of `step_stride` int32s; record[0] is the cell position.
// `k` and `v` are [N, nkv, hd] fp32. Pools are token-major: [cell, kv head, packed head].
// `gs` is device fp32[2] (K, V), or null (treated as 1, 1).
void nvfp4_append(uint8_t* k_codes, uint8_t* v_codes, uint8_t* k_scales, uint8_t* v_scales, const float* gs,
                  const float* k, const float* v, const int32_t* steps, int step_stride, int N, int nkv, int hd,
                  cudaStream_t stream);

// Selected-token attention. Split-K over chunks of 64 cells, same scratch layout as the int8
// decode kernel: per query, chunks * nh * (256 + 2) + 64 floats. `scratch_queries` is how many
// queries that scratch holds. A null scratch, or a head dim other than 256, uses the one-warp path.
// q and attn are [N, nh, hd]. sel is [N, cap]. steps[t * step_stride + 3] is the selection width.
// A prefill of 8 or more queries on sm_75+ uses the prompt kernel and returns before this path.
void nvfp4_attention(const float* q, const uint8_t* k_codes, const uint8_t* v_codes, const uint8_t* k_scales,
                     const uint8_t* v_scales, const float* gs, const int32_t* sel, const int32_t* steps, int step_stride,
                     int cap, int N, int nh, int nkv, int hd, float* scratch, int scratch_queries, float* attn,
                     cudaStream_t stream);

// Prompt attention for N >= 8, head dim 256, 1..16 query heads per KV head, sm_75+. Returns false
// when the shape or the device cannot run it, and the caller keeps the split-K kernel. No host sync.
bool nvfp4_prompt_attention(const float* q, const uint8_t* k_codes, const uint8_t* v_codes, const uint8_t* k_scales,
                            const uint8_t* v_scales, const float* gs, const int32_t* sel, const int32_t* steps, int step_stride,
                            int cap, int N, int nh, int nkv, int hd, float* attn, cudaStream_t stream);
