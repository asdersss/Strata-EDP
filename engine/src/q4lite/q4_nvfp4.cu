// src/q4lite/q4_nvfp4.cu - quantize K/V on write, dequantize inside split-K attention.
//
// On an sm_120 card the int8 decode kernel is the Daily kernel: two selected cells scored
// together, one shuffle tree for the query heads, cell-major probabilities, four value
// loads in flight. Decode (N = 1) follows that structure. A prefill of 8 or more queries
// uses the prompt kernel in q4_nvfp4_prompt.cu. Codes are read as aligned uint32 words
// (eight E2M1 values). int8 and fp16 kernels are not entered.
#include "q4_nvfp4_kern.hpp"

#include "strata/q4lite/q4_nvfp4.hpp"

#include <cfloat>
#include <cstddef>

namespace {

constexpr int HD = 256;
constexpr int CHUNK = 64;
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int GMAX = 16;
constexpr int NC = 2;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float halfwarp_max(float v) {
    const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(mask, v, o));
    return v;
}

// Same pairing as the int8 Daily reduce: 16 shuffles place head h on the even lane that writes it.
__device__ __forceinline__ float reduce16(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

__device__ __forceinline__ const uint8_t* nv_row(const uint8_t* base, int cell, int kvh, int nkv, int bytes) {
    return base + (static_cast<size_t>(cell) * nkv + kvh) * bytes;
}

__device__ __forceinline__ void load8_nv(const uint8_t* codes, const uint8_t* scales, float global, int cell, int kvh, int nkv,
                                         int hd, int d0, float* out) {
    const uint8_t* p = nv_row(codes, cell, kvh, nkv, hd / 2) + (d0 >> 1);
    const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(p));
    const uint8_t sc = __ldg(nv_row(scales, cell, kvh, nkv, hd / 16) + (d0 >> 4));
    strata::q4lite::nvfp4_dequant_u32(packed, sc, global, out);
}

__device__ __forceinline__ float load1_nv(const uint8_t* codes, const uint8_t* scales, float global, int cell, int kvh, int nkv,
                                          int hd, int d) {
    const uint8_t* p = nv_row(codes, cell, kvh, nkv, hd / 2) + ((d & ~7) >> 1);
    const uint32_t packed = __ldg(reinterpret_cast<const uint32_t*>(p));
    const uint8_t sc = __ldg(nv_row(scales, cell, kvh, nkv, hd / 16) + (d >> 4));
    return strata::q4lite::nvfp4_dequant_nibble(packed, d, sc, global);
}

// 128 threads = 8 half-warps. Each half-warp owns one 16-value block of K or of V.
__global__ void nvfp4_append_kernel(uint8_t* k_codes, uint8_t* v_codes, uint8_t* k_scales, uint8_t* v_scales, const float* gs,
                                    const float* k, const float* v, const int32_t* steps, int step_stride, int n_groups, int nkv,
                                    int hd) {
    const int groups_per_tok = nkv * (hd / 16);
    const int lane = threadIdx.x & 15;
    const int grp = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const bool in = grp < n_groups;
    const int is_v = in && grp >= (n_groups / 2);
    const int g = !in ? 0 : (is_v ? grp - (n_groups / 2) : grp);
    const int t = g / groups_per_tok;
    const int rem = g - t * groups_per_tok;
    const int kvh = rem / (hd / 16);
    const int blk = rem - kvh * (hd / 16);
    const int pos = in ? steps[static_cast<size_t>(t) * step_stride] : -1;
    const bool live = in && pos >= 0;

    float global = 1.f;
    if (gs) global = gs[is_v ? 1 : 0];
    if (!(global > 0.f)) global = 1.f;

    float x = 0.f;
    // One float4 per four lanes. The block is 16 floats, so the row offset blk * 16 is aligned.
    float4 pack = make_float4(0.f, 0.f, 0.f, 0.f);
    if (live && (lane & 3) == 0) {
        const float* src = (is_v ? v : k) + (static_cast<size_t>(t) * nkv + kvh) * hd + blk * 16;
        pack = *reinterpret_cast<const float4*>(src + lane);
    }
    const unsigned load_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const int src_lane = static_cast<int>(threadIdx.x) & ~3;
    const float p0 = __shfl_sync(load_mask, pack.x, src_lane);
    const float p1 = __shfl_sync(load_mask, pack.y, src_lane);
    const float p2 = __shfl_sync(load_mask, pack.z, src_lane);
    const float p3 = __shfl_sync(load_mask, pack.w, src_lane);
    if (live) x = (lane & 3) == 0 ? p0 : (lane & 3) == 1 ? p1 : (lane & 3) == 2 ? p2 : p3;
    const float amax = halfwarp_max(x < 0.f ? -x : x);
    const uint8_t sc = strata::q4lite::nvfp4_scale_from_amax(amax, global);
    const float dec = strata::q4lite::nvfp4_e4m3_to_f32(sc) * global;

    const unsigned hmask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    const float pair = __shfl_xor_sync(hmask, x, 1);
    if (!live) return;
    uint8_t* codes = (is_v ? v_codes : k_codes) + (static_cast<size_t>(pos) * nkv + kvh) * (hd / 2) + blk * 8;
    uint8_t* scales = (is_v ? v_scales : k_scales) + (static_cast<size_t>(pos) * nkv + kvh) * (hd / 16) + blk;
    if (lane == 0) scales[0] = sc;
    // Four even lanes hold the eight packed bytes of the block. Lane 0 stores them as two uint32 words.
    // __shfl_sync takes a warp lane, 0..31. The upper half-warp's lanes are 16..31, so the source
    // lane is the half-warp base plus the even lane inside that half. Lanes 0..14 are outside the
    // upper mask, and a source lane outside the mask leaves the gathered byte undefined.
    const uint32_t packed = ((lane & 1) == 0) ? strata::q4lite::nvfp4_pack_pair(x, pair, dec) : 0u;
    const int half = threadIdx.x & 16;
    uint32_t word0 = 0, word1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        word0 |= __shfl_sync(hmask, packed, half + 2 * j) << (8 * j);
        word1 |= __shfl_sync(hmask, packed, half + 8 + 2 * j) << (8 * j);
    }
    if (lane == 0) {
        reinterpret_cast<uint32_t*>(codes)[0] = word0;
        reinterpret_cast<uint32_t*>(codes)[1] = word1;
    }
}

__device__ __forceinline__ void score_cells(const uint8_t* k_codes, const uint8_t* k_scales, float global_k, const int* scell,
                                            const float (*sq)[HD], float (*sp)[CHUNK], int n_here, int kvh, int nkv, int hd,
                                            int G, int lane, int warp, float scale) {
    const int hd_lane = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && scell[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8_nv(k_codes, k_scales, global_k, scell[cc[j]], kvh, nkv, hd, lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < GMAX; ++h) {
                if (h >= G) break;
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w + kk[j][4] * qb.x +
                               kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = 0; h < 16; ++h)
                    if (h >= G) pp[j][h] = 0.f;
                const float sj = reduce16(pp[j], lane);
                if ((lane & 1) == 0 && hd_lane < G) sp[hd_lane][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || scell[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8_nv(k_codes, k_scales, global_k, scell[c], kvh, nkv, hd, lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < GMAX; ++h) {
                    if (h >= G) break;
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w + k8[4] * qb.x + k8[5] * qb.y +
                              k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = 0; h < 16; ++h)
                    if (h >= G) part[h] = 0.f;
                const float s = reduce16(part, lane);
                if ((lane & 1) == 0 && hd_lane < G) sp[hd_lane][c] = s * scale;
            }
        }
    }
}

// One block: chunk blockIdx.x, kv head blockIdx.y, query blockIdx.z.
__global__ void __launch_bounds__(THREADS) nvfp4_chunk_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_codes,
                                                              const uint8_t* __restrict__ v_codes, const uint8_t* __restrict__ k_scales,
                                                              const uint8_t* __restrict__ v_scales, const float* gs,
                                                              const int32_t* __restrict__ sel, const int32_t* __restrict__ steps,
                                                              int step_stride, int cap, int nh, int nkv, int hd, float* __restrict__ part_acc,
                                                              float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks,
                                                              long long scratch_stride) {
    const int G = nh / nkv;
    q += static_cast<size_t>(blockIdx.z) * nh * hd;
    sel += static_cast<size_t>(blockIdx.z) * cap;
    steps += static_cast<size_t>(blockIdx.z) * step_stride;
    part_acc += static_cast<size_t>(blockIdx.z) * scratch_stride;
    part_m += static_cast<size_t>(blockIdx.z) * scratch_stride;
    part_l += static_cast<size_t>(blockIdx.z) * scratch_stride;

    __shared__ __align__(16) float sq[GMAX][HD];
    __shared__ float sp[GMAX][CHUNK];
    __shared__ int scell[CHUNK];
    float (*const spt)[GMAX] = reinterpret_cast<float (*)[GMAX]>(&sq[0][0]);

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    int width = __ldg(steps + 3);
    if (width < 0) width = 0;
    if (width > cap) width = cap;
    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, width - c0);
    const int slot = kvh * n_chunks + chunk;

    if (n_here <= 0) {
        if (t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.f;
        }
        return;
    }

    for (int i = t; i < G * hd; i += THREADS) sq[i / hd][i % hd] = __ldg(q + static_cast<size_t>(kvh * G) * hd + i);
    if (t < CHUNK) {
        int cell = -1;
        if (t < n_here) cell = sel[c0 + t];
        scell[t] = cell;
    }
    __syncthreads();

    float global_k = 1.f, global_v = 1.f;
    if (gs) {
        global_k = gs[0];
        global_v = gs[1];
    }
    if (!(global_k > 0.f)) global_k = 1.f;
    if (!(global_v > 0.f)) global_v = 1.f;
    const float scale = 1.0f / sqrtf(static_cast<float>(hd));

    score_cells(k_codes, k_scales, global_k, scell, sq, sp, n_here, kvh, nkv, hd, G, lane, warp, scale);
    __syncthreads();

    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane];
        const float b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && scell[lane] >= 0) ? __expf(a - m) : 0.f;
        const float eb = (lane + 32 < n_here && scell[lane + 32] >= 0) ? __expf(b - m) : 0.f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[slot * G + h] = m;
            part_l[slot * G + h] = l;
        }
    }
    __syncthreads();

    float acc[GMAX];
#pragma unroll
    for (int h = 0; h < GMAX; ++h) acc[h] = 0.f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const int c0i = scell[c], c1 = scell[c + 1], c2 = scell[c + 2], c3 = scell[c + 3];
        if (c0i < 0 || c1 < 0 || c2 < 0 || c3 < 0) break;
        const float v0 = load1_nv(v_codes, v_scales, global_v, c0i, kvh, nkv, hd, t);
        const float v1 = load1_nv(v_codes, v_scales, global_v, c1, kvh, nkv, hd, t);
        const float v2 = load1_nv(v_codes, v_scales, global_v, c2, kvh, nkv, hd, t);
        const float v3 = load1_nv(v_codes, v_scales, global_v, c3, kvh, nkv, hd, t);
        const float vv[4] = {v0, v1, v2, v3};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int h = 0; h < GMAX; ++h) {
                if (h < G) acc[h] = fmaf(spt[c + j][h], vv[j], acc[h]);
            }
        }
    }
    for (; c < n_here; ++c) {
        const int cell = scell[c];
        if (cell < 0) continue;
        const float v = load1_nv(v_codes, v_scales, global_v, cell, kvh, nkv, hd, t);
#pragma unroll
        for (int h = 0; h < GMAX; ++h) {
            if (h < G) acc[h] = fmaf(spt[c][h], v, acc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < GMAX; ++h) {
        if (h < G) part_acc[(static_cast<size_t>(slot) * G + h) * hd + t] = acc[h];
    }
}

__global__ void __launch_bounds__(HD) nvfp4_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                                                         const float* __restrict__ part_l, int n_chunks, int nh, int nkv, int hd,
                                                         float* __restrict__ attn, long long scratch_stride) {
    part_acc += static_cast<size_t>(blockIdx.y) * scratch_stride;
    part_m += static_cast<size_t>(blockIdx.y) * scratch_stride;
    part_l += static_cast<size_t>(blockIdx.y) * scratch_stride;
    attn += static_cast<size_t>(blockIdx.y) * nh * hd;
    const int G = nh / nkv;
    const int h = blockIdx.x;
    const int kvh = h / G;
    const int hl = h - kvh * G;
    const int d = threadIdx.x;
    float M = -FLT_MAX;
    for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part_m[(kvh * n_chunks + c) * G + hl]);
    float L = 0.f, acc = 0.f;
    for (int c = 0; c < n_chunks; ++c) {
        const int slot = kvh * n_chunks + c;
        const float m = part_m[slot * G + hl];
        if (m == -FLT_MAX) continue;
        const float w = __expf(m - M);
        L = fmaf(part_l[slot * G + hl], w, L);
        acc = fmaf(part_acc[(static_cast<size_t>(slot) * G + hl) * hd + d], w, acc);
    }
    attn[static_cast<size_t>(h) * hd + d] = L > 0.f ? acc / L : 0.f;
}

__global__ void nvfp4_attn_serial_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_codes, const uint8_t* __restrict__ v_codes,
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
    float m = -1.0e30f;
    float lse = 0.f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < width; ++s) {
        const int cell = sel[static_cast<size_t>(t) * cap + s];
        float partial = 0.f;
        if (cell >= 0 && d0 < hd) {
            float k8[8];
            load8_nv(k_codes, k_scales, global_k, cell, kvh, nkv, hd, d0, k8);
#pragma unroll
            for (int i = 0; i < 8; ++i) partial += qreg[i] * k8[i];
        }
        const float sum = warp_sum(partial);
        const float score = (cell >= 0) ? sum * scale : -1.0e30f;
        const float m2 = fmaxf(m, score);
        const float e = (cell >= 0) ? __expf(score - m2) : 0.f;
        const float alpha = __expf(m - m2);
        lse = lse * alpha + e;
        float v8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (cell >= 0 && d0 < hd) load8_nv(v_codes, v_scales, global_v, cell, kvh, nkv, hd, d0, v8);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + e * v8[i];
        m = m2;
    }
    if (d0 < hd) {
        float* out = attn + (static_cast<size_t>(t) * nh + h) * hd;
        const float inv = lse > 0.f ? 1.f / lse : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[d0 + i] = acc[i] * inv;
    }
}

long long scratch_stride_of(int cap, int nh) {
    const int chunks = (cap + CHUNK - 1) / CHUNK;
    return static_cast<long long>(chunks) * nh * (HD + 2) + 64;
}

}  // namespace

void nvfp4_append(uint8_t* k_codes, uint8_t* v_codes, uint8_t* k_scales, uint8_t* v_scales, const float* gs, const float* k, const float* v,
                  const int32_t* steps, int step_stride, int N, int nkv, int hd, cudaStream_t stream) {
    if (!k_codes || !v_codes || !k_scales || !v_scales || !k || !v || !steps || N < 1 || nkv < 1 || hd < 16 || (hd % 16) != 0) return;
    const int groups = N * nkv * (hd / 16) * 2;
    const int threads = groups * 16;
    nvfp4_append_kernel<<<(threads + 127) / 128, 128, 0, stream>>>(k_codes, v_codes, k_scales, v_scales, gs, k, v, steps, step_stride, groups,
                                                                  nkv, hd);
}

void nvfp4_attention(const float* q, const uint8_t* k_codes, const uint8_t* v_codes, const uint8_t* k_scales, const uint8_t* v_scales,
                     const float* gs, const int32_t* sel, const int32_t* steps, int step_stride, int cap, int N, int nh, int nkv, int hd,
                     float* scratch, int scratch_queries, float* attn, cudaStream_t stream) {
    if (!q || !k_codes || !v_codes || !k_scales || !v_scales || !sel || !steps || !attn) return;
    if (N < 1 || nh < 1 || nkv < 1 || hd < 16 || hd > 256 || (hd % 16) != 0 || (nh % nkv) != 0 || cap < 1) return;
    if (N >= 8 && nvfp4_prompt_attention(q, k_codes, v_codes, k_scales, v_scales, gs, sel, steps, step_stride, cap, N, nh, nkv, hd, attn,
                                         stream))
        return;
    const int G = nh / nkv;
    const bool split = scratch && scratch_queries > 0 && hd == HD && G >= 1 && G <= GMAX;
    if (!split) {
        nvfp4_attn_serial_kernel<<<N * nh, 32, 0, stream>>>(q, k_codes, v_codes, k_scales, v_scales, gs, sel, steps, step_stride, cap, nh, nkv,
                                                            hd, attn);
        return;
    }
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const long long stride = scratch_stride_of(cap, nh);
    for (int t0 = 0; t0 < N; t0 += scratch_queries) {
        const int nb = (N - t0) < scratch_queries ? (N - t0) : scratch_queries;
        float* part_acc = scratch;
        float* part_m = scratch + static_cast<size_t>(n_chunks) * nh * HD;
        float* part_l = part_m + static_cast<size_t>(n_chunks) * nh;
        const dim3 grid(static_cast<unsigned>(n_chunks), static_cast<unsigned>(nkv), static_cast<unsigned>(nb));
        nvfp4_chunk_kernel<<<grid, THREADS, 0, stream>>>(q + static_cast<size_t>(t0) * nh * hd, k_codes, v_codes, k_scales, v_scales, gs,
                                                         sel + static_cast<size_t>(t0) * cap, steps + static_cast<size_t>(t0) * step_stride,
                                                         step_stride, cap, nh, nkv, hd, part_acc, part_m, part_l, n_chunks, stride);
        nvfp4_merge_kernel<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(nb)), HD, 0, stream>>>(
            part_acc, part_m, part_l, n_chunks, nh, nkv, hd, attn + static_cast<size_t>(t0) * nh * hd, stride);
    }
}
