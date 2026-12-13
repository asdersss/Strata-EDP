// src/q4lite/q4_prefill.hpp - the dense trunk projections of prefill batches (N >= dense_tc_min_n tokens) on the tensor cores; the kernels live in q4_moe.cu (they share the expert tile body).
//
// dense_gemm(m, x, N, out, out_stride, s): out[t * out_stride + r] = W_row(r) . x[t] for an S_K matrix (codes 4, 5, 6, 8; K % 256 == 0) and float activations x [N][K].  The weights are decoded to exact fp16
// integers, the activations are split into fp16 terms (mode 0: hi + lo, 1: three terms, 4: hi only) with a power-of-two scale per 64 values, the tensor cores accumulate in fp32, every 64-group sum is scaled
// by its group scale in fp32 (Ling's gemm_sk_tc arithmetic).  Matrices with very few rows (the hyper-connection inject, 4 rows) use a plain fp32 kernel on the packed copy.  Long-K matrices with few blocks are
// split along K (fixed-order sum).  Returns false when the matrix or the device cannot be handled (the caller uses the scalar GEMV).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// One request's rows in a packed prefill step. row0 is the prefix sum (vLLM query_start_loc, FlashAttention cu_seqlens).
// n is the scheduled rows. plan_n is the token count a solo forward of this prompt would use for the chunk that
// contains those rows (0 means n). The grouped expert launch picks its tile from plan_n, not from the packed sum.
struct SegSpan { int row0 = 0; int n = 0; int plan_n = 0; };

// Set while one forward holds several requests whose scheduled lengths differ, or whose solo chunk lengths differ.
// Cleared before the function returns. dense_gemm then launches once per request. A slice shorter than the solo
// chunk that contains it is padded up to that solo length, so the tile, the K split and the N>=512 plan are the
// ones that prompt would use alone at that position. The extra rows are zeros and their outputs are dropped.
// A 512-token prompt beside a 4096-token prompt can be given the same number of rows in one chunk. The short
// prompt stays on its own length. The long prompt stays on its chunk. Two prompts with the same scheduled length
// and the same solo plan leave this unset: one packed GEMM already matches that case. The grouped expert launch
// uses plan_n, so a short prompt is not given the long prompt's tile.
void seg_span_set(const SegSpan* spans, int nspan, int packed_n);
void seg_span_clear();
bool seg_span_active(int N);
void seg_span_pause(bool on);
const SegSpan* seg_span_ptr();
int seg_span_count();

// Solo length recorded for the segment that starts at row0, or `n` when this step did not record a longer plan.
inline int seg_span_plan_rows(int row0, int n) {
    const SegSpan* sp = seg_span_ptr();
    const int ns = seg_span_count();
    for (int i = 0; i < ns && sp; ++i)
        if (sp[i].row0 == row0 && sp[i].n == n && sp[i].plan_n > n) return sp[i].plan_n;
    return n;
}

// Set for a one-segment forward whose solo chunk is longer than the rows it holds (the tail after the other
// prompt has finished). Cleared when that forward returns. 0 means the launched row count is the kernel row count.
void edp_forward_plan_set(int solo_rows);
int edp_forward_plan_get();

// If this N is the packed step, run fn(row0, n) for each request and set ran. Otherwise ran stays false.
template <class F>
inline bool seg_span_run(int N, F&& fn, bool& ran) {
    ran = false;
    if (!seg_span_active(N)) return true;
    const SegSpan* sp = seg_span_ptr();
    const int ns = seg_span_count();
    if (ns < 2 || ns > 64 || sp == nullptr) return true;
    SegSpan local[64];
    for (int i = 0; i < ns; ++i) local[i] = sp[i];
    seg_span_pause(true);
    bool ok = true;
    for (int i = 0; i < ns && ok; ++i) ok = fn(local[i].row0, local[i].n);
    seg_span_pause(false);
    ran = true;
    return ok;
}

// Dense projections and the fast hyper-connection path. Splits whenever the step set spans, including when the
// scheduled lengths match and the solo plans do not.
template <class F>
inline bool seg_span_run_mixed(int N, F&& fn, bool& ran) {
    return seg_span_run(N, static_cast<F&&>(fn), ran);
}

extern int g_dense_tc_min_n;   // 0 = off; batches with at least this many tokens use dense_gemm
extern int g_dense_tc_mode;    // activation split: 0 / 1 / 4 (see above)
extern int g_pf_i8_moe;        // STRATA_Q4_PF_I8: routed experts of prefill batches on the int8 tensor cores (CUDA sm_80+): 0 = off (fp16 tensor cores), 1 = one int8 activation slice, 2 = two slices
extern int g_pf_i8_dense;      // the same for the dense projections (dense_gemm)
extern int g_moe_unified_override;   // -1 = follow env (STRATA_Q4_MOE_UNIFIED), 0 = force off, 1 = force on (parity tests)

bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// STRATA_HALO_Q4: dense_gemm reusing the activation split already in stream s's workspace (same x, N, K as the immediately preceding dense_gemm call)
bool dense_gemm_reuse(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// STRATA_HALO_Q4: fused FWHT-128 + INT8 activation split + dense_gemm (eliminates intermediate rotated float buffer)
bool dense_gemm_fwht(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s);
// STRATA_HALO_Q4 (fast form): fused FP16->FWHT-128->INT8 activation split + dense_gemm (consumes GDN y16 directly)
bool dense_gemm_fwht_h16(const uint8_t* W, int code, int rows, int K, const uint16_t* y16, int N, float* out, int out_stride, cudaStream_t s);
// out[i] = silu(g[i]) * u[i] (the shared expert's SwiGLU after two dense_gemm calls)
void swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s);
// Phase 2 PR 2.4: Fused [12352, 2048] GDN input GEMM (qkv + z + a + b in 1 launch, STRATA_Q4_GDN_FUSE_IN=1)
bool dense_gemm_gdn_in_fused(const uint8_t* w_qkv, int code_qkv, int rows_qkv,
                             const uint8_t* w_z,   int code_z,   int rows_z,
                             const float*   w_a,   const float* w_b, int hv,
                             int K, const float* xr, const float* x_f32, int N,
                             float* out_qkv, float* out_z, float* out_a, float* out_b,
                             bool exact, cudaStream_t s);
void dense_release();          // frees the per-stream workspaces (before the CUDA context goes away)

}  // namespace strata::q4lite::gpu
