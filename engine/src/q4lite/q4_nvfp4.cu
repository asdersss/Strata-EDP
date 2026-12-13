// src/q4lite/q4_nvfp4.cu - quantize K/V on write, dequantize inside attention.
//
// The selection is a sparse list of tokens, not a dense GEMM, so the Blackwell
// mma.sync e2m1 tensor-core instruction is not used here. Each selected cell is
// dequantized with the same E2M1 / E4M3 math as include/strata/q4lite/q4_nvfp4.hpp
// and then dotted in fp32. That is the portable path. int8 / fp16 kernels are not
// entered for this format.
#include "q4_nvfp4_kern.hpp"

#include "strata/q4lite/q4_nvfp4.hpp"

#include <cstddef>

namespace {

__device__ void load8(const uint8_t* codes, const uint8_t* scales, float global, int cell, int kvh, int nkv, int hd, int d0, float* out) {
    const int blk = d0 >> 4;
    const int sub = d0 & 15;
    const uint8_t* p = codes + (static_cast<size_t>(cell) * nkv + kvh) * (hd / 2) + blk * 8 + sub / 2;
    const uint8_t sc = scales[(static_cast<size_t>(cell) * nkv + kvh) * (hd / 16) + blk];
    const float dec = strata::q4lite::nvfp4_e4m3_to_f32(sc) * global;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint8_t b = p[j];
        out[2 * j] = strata::q4lite::nvfp4_e2m1_to_f32(b & 0x0F) * dec;
        out[2 * j + 1] = strata::q4lite::nvfp4_e2m1_to_f32(b >> 4) * dec;
    }
}

__global__ void nvfp4_append_kernel(uint8_t* k_codes, uint8_t* v_codes, uint8_t* k_scales, uint8_t* v_scales,
                                    const float* gs, const float* k, const float* v, const int32_t* steps, int step_stride,
                                    int n_blocks, int nkv, int hd) {
    const int blocks_per = nkv * (hd / 16);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const int t = i / blocks_per;
    const int rem = i - t * blocks_per;
    const int kvh = rem / (hd / 16);
    const int blk = rem - kvh * (hd / 16);
    const int pos = steps[static_cast<size_t>(t) * step_stride];
    if (pos < 0) return;
    float global_k = 1.f, global_v = 1.f;
    if (gs) {
        global_k = gs[0];
        global_v = gs[1];
    }
    if (!(global_k > 0.f)) global_k = 1.f;
    if (!(global_v > 0.f)) global_v = 1.f;
    const float* sk = k + (static_cast<size_t>(t) * nkv + kvh) * hd + blk * 16;
    const float* sv = v + (static_cast<size_t>(t) * nkv + kvh) * hd + blk * 16;
    uint8_t* kc = k_codes + (static_cast<size_t>(pos) * nkv + kvh) * (hd / 2) + blk * 8;
    uint8_t* vc = v_codes + (static_cast<size_t>(pos) * nkv + kvh) * (hd / 2) + blk * 8;
    uint8_t* ks = k_scales + (static_cast<size_t>(pos) * nkv + kvh) * (hd / 16) + blk;
    uint8_t* vs = v_scales + (static_cast<size_t>(pos) * nkv + kvh) * (hd / 16) + blk;
    strata::q4lite::nvfp4_quant_block(sk, kc, ks, global_k);
    strata::q4lite::nvfp4_quant_block(sv, vc, vs, global_v);
}

// One warp (32 threads) per query head. Each lane owns 8 head dimensions (hd <= 256).
__global__ void nvfp4_attn_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_codes, const uint8_t* __restrict__ v_codes,
                                  const uint8_t* __restrict__ k_scales, const uint8_t* __restrict__ v_scales, const float* gs,
                                  const int32_t* __restrict__ sel, const int32_t* __restrict__ steps, int step_stride, int cap,
                                  int nh, int nkv, int hd, float* __restrict__ attn) {
    const int lane = threadIdx.x;
    const int th = blockIdx.x;
    const int t = th / nh;
    const int h = th - t * nh;
    const int kvh = h / (nh / nkv);
    int width = steps[static_cast<size_t>(t) * step_stride + 3];
    if (width < 0) width = 0;
    if (width > cap) width = cap;
    const int d0 = lane * 8;
    float global_k = 1.f, global_v = 1.f;
    if (gs) {
        global_k = gs[0];
        global_v = gs[1];
    }
    if (!(global_k > 0.f)) global_k = 1.f;
    if (!(global_v > 0.f)) global_v = 1.f;
    const float* qh = q + (static_cast<size_t>(t) * nh + h) * hd;
    float qreg[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qreg[i] = (d0 < hd) ? qh[d0 + i] : 0.f;
    const float scale = 1.0f / sqrtf(static_cast<float>(hd));

    __shared__ float red[32];
    __shared__ float sscore;

    float m = -1.0e30f;
    float lse = 0.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int s = 0; s < width; ++s) {
        const int cell = sel[static_cast<size_t>(t) * cap + s];
        float partial = 0.f;
        if (cell >= 0 && d0 < hd) {
            float k8[8];
            load8(k_codes, k_scales, global_k, cell, kvh, nkv, hd, d0, k8);
#pragma unroll
            for (int i = 0; i < 8; ++i) partial += qreg[i] * k8[i];
        }
        red[lane] = partial;
        __syncthreads();
        if (lane == 0) {
            float sum = 0.f;
            for (int i = 0; i < 32; ++i) sum += red[i];
            sscore = (cell >= 0) ? sum * scale : -1.0e30f;
        }
        __syncthreads();
        const float score = sscore;
        const float m2 = fmaxf(m, score);
        const float e = (cell >= 0) ? expf(score - m2) : 0.f;
        const float alpha = expf(m - m2);
        lse = lse * alpha + e;
        float v8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (cell >= 0 && d0 < hd) load8(v_codes, v_scales, global_v, cell, kvh, nkv, hd, d0, v8);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + e * v8[i];
        m = m2;
        __syncthreads();
    }
    if (d0 < hd) {
        float* out = attn + (static_cast<size_t>(t) * nh + h) * hd;
        const float inv = lse > 0.f ? 1.f / lse : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[d0 + i] = acc[i] * inv;
    }
}

}  // namespace

void nvfp4_append(uint8_t* k_codes, uint8_t* v_codes, uint8_t* k_scales, uint8_t* v_scales, const float* gs,
                  const float* k, const float* v, const int32_t* steps, int step_stride, int N, int nkv, int hd,
                  cudaStream_t stream) {
    if (!k_codes || !v_codes || !k_scales || !v_scales || !k || !v || !steps || N < 1 || nkv < 1 || hd < 16 || (hd % 16) != 0) return;
    const int n_blocks = N * nkv * (hd / 16);
    nvfp4_append_kernel<<<(n_blocks + 127) / 128, 128, 0, stream>>>(k_codes, v_codes, k_scales, v_scales, gs, k, v, steps, step_stride, n_blocks, nkv, hd);
}

void nvfp4_attention(const float* q, const uint8_t* k_codes, const uint8_t* v_codes, const uint8_t* k_scales,
                     const uint8_t* v_scales, const float* gs, const int32_t* sel, const int32_t* steps, int step_stride,
                     int cap, int N, int nh, int nkv, int hd, float* attn, cudaStream_t stream) {
    if (!q || !k_codes || !v_codes || !k_scales || !v_scales || !sel || !steps || !attn) return;
    if (N < 1 || nh < 1 || nkv < 1 || hd < 16 || hd > 256 || (hd % 16) != 0 || (nh % nkv) != 0 || cap < 1) return;
    nvfp4_attn_kernel<<<N * nh, 32, 0, stream>>>(q, k_codes, v_codes, k_scales, v_scales, gs, sel, steps, step_stride, cap, nh, nkv, hd, attn);
}
