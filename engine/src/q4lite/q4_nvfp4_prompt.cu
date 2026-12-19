// src/q4lite/q4_nvfp4_prompt.cu - prefill attention for --kv nvfp4.
//
// The q4-lite build compiles the int8 prompt kernel for 16 query heads, and a prefill
// chunk of 8 or more tokens takes that tensor-core path. NVFP4 prefill was still the
// per-query split-K decode kernel, which dequantizes every selected cell again for
// every query. This kernel is the same prompt shape: one block per (query, KV head),
// chunks of 32 selected cells, Q split into FP16 hi+lo, m16n8k16 with FP32 accumulate.
// E2M1 values are exact in FP16. The E4M3 block scale (one per 16 values) is applied
// in FP32 after each 16-dim MMA step, and folded into P for P.V. Decode (N = 1) does
// not enter this kernel.
#include "q4_nvfp4_kern.hpp"

#include "strata/q4lite/q4_nvfp4.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#if !defined(__HIPCC__)
#include <cuda_fp16.h>

namespace {

constexpr int HD = 256;
constexpr int GMAX = 16;
constexpr int CH = 32;
constexpr int THREADS = 128;
constexpr int QS = HD + 8;
constexpr int NG = HD / 16;   // NVFP4 scale groups: 16 values each

#if defined(__HIPCC__)
#define NVFP4_PA_MMA 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
#define NVFP4_PA_MMA 1
#else
#define NVFP4_PA_MMA 0
#endif

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !NVFP4_PA_MMA
    (void)c;
    (void)a;
    (void)b;
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#endif
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// E2M1 codebook is exact in FP16. Low nibble is the even element.
__device__ __forceinline__ __half e2m1_half(int nibble) {
    const unsigned mag = static_cast<unsigned>(nibble) & 7u;
    // 0, 0.5, 1, 1.5, 2, 3, 4, 6
    const unsigned bits[8] = {0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    unsigned h = bits[mag];
    if (nibble & 8) h |= 0x8000u;
    return __ushort_as_half(static_cast<unsigned short>(h));
}

struct NvPromptSmem {
    __half qh[16][QS];
    __half ql[16][QS];
    __half k[CH][QS];
    __half v[CH][QS];
    float ks[CH][NG];
    float vs[CH][NG];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int cell[CH];
};

__global__ void __launch_bounds__(THREADS) nvfp4_prompt_kernel(const float* __restrict__ q, const uint8_t* __restrict__ k_codes,
                                                               const uint8_t* __restrict__ v_codes, const uint8_t* __restrict__ k_scales,
                                                               const uint8_t* __restrict__ v_scales, const float* __restrict__ gs,
                                                               const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                               int step_stride, int n_kv_heads, int gqa, float scale_log2,
                                                               float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    NvPromptSmem& S = *reinterpret_cast<NvPromptSmem*>(smem_raw);
    const int qi = blockIdx.x;
    const int kvh = blockIdx.y;
    const int n_head = n_kv_heads * gqa;
    q += (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * gqa) * HD;
    attn += (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * gqa) * HD;
    ids += static_cast<size_t>(qi) * cap;
    int n = __ldg(steps + static_cast<size_t>(qi) * step_stride + 3);
    if (n > cap) n = cap;
    if (n < 0) n = 0;
    float global_k = 1.f, global_v = 1.f;
    if (gs) {
        global_k = gs[0];
        global_v = gs[1];
    }
    if (!(global_k > 0.f)) global_k = 1.f;
    if (!(global_v > 0.f)) global_v = 1.f;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    float qm = 0.f;
    for (int i = t; i < gqa * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.f) frexpf(qm, &qe);
    const float qup = ldexpf(1.f, 14 - qe);
    const float qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < gqa ? q[static_cast<size_t>(h) * HD + d] * qup : 0.f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.f;
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if (t < CH) {
            int cell = -1;
            if (t < nh) cell = ids[c0 + t];
            S.cell[t] = cell;
        }
        __syncthreads();

        // One 8-value group per item: dequant E2M1 to exact FP16, keep the block scale in FP32.
        for (int i = t; i < CH * (HD / 8); i += THREADS) {
            const int c = i / (HD / 8);
            const int d0 = (i % (HD / 8)) * 8;
            const int cell = S.cell[c];
            __half kh[8], vh[8];
            float ksc = 0.f, vsc = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) kh[j] = vh[j] = __ushort_as_half(0);
            if (cell >= 0) {
                const size_t row = (static_cast<size_t>(cell) * n_kv_heads + kvh);
                const uint8_t* kp = k_codes + row * (HD / 2) + (d0 >> 1);
                const uint8_t* vp = v_codes + row * (HD / 2) + (d0 >> 1);
                const uint32_t kpacked = __ldg(reinterpret_cast<const uint32_t*>(kp));
                const uint32_t vpacked = __ldg(reinterpret_cast<const uint32_t*>(vp));
                const uint8_t ksb = __ldg(k_scales + row * (HD / 16) + (d0 >> 4));
                const uint8_t vsb = __ldg(v_scales + row * (HD / 16) + (d0 >> 4));
                ksc = strata::q4lite::nvfp4_e4m3_to_f32(ksb) * global_k;
                vsc = strata::q4lite::nvfp4_e4m3_to_f32(vsb) * global_v;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint8_t kb = static_cast<uint8_t>(kpacked >> (8 * j));
                    const uint8_t vb = static_cast<uint8_t>(vpacked >> (8 * j));
                    kh[2 * j] = e2m1_half(kb & 0x0F);
                    kh[2 * j + 1] = e2m1_half(kb >> 4);
                    vh[2 * j] = e2m1_half(vb & 0x0F);
                    vh[2 * j + 1] = e2m1_half(vb >> 4);
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                S.k[c][d0 + j] = kh[j];
                S.v[c][d0 + j] = vh[j];
            }
            if ((d0 & 15) == 0) {
                S.ks[c][d0 >> 4] = ksc;
                S.vs[c][d0 >> 4] = vsc;
            }
        }
        __syncthreads();

        // scores: warp w takes cells 8w..8w+7. One MMA step is one NVFP4 scale group.
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
                const int k0 = g * 16;
                uint32_t ah[4], al[4], b[2];
                ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&S.k[cb + gid][k0 + 2 * tig]);
                b[1] = *reinterpret_cast<const uint32_t*>(&S.k[cb + gid][k0 + 2 * tig + 8]);
                mma16816(tg, ah, b);
                mma16816(tg, al, b);
                const float s0 = S.ks[cb + 2 * tig][g];
                const float s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            const bool ok0 = c < nh && S.cell[c] >= 0;
            const bool ok1 = c + 1 < nh && S.cell[c + 1] >= 0;
            S.s[gid][c] = ok0 ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = ok1 ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = ok0 ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = ok1 ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();

        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                x[j] = S.s[r][sub * PER + j];
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.f;
            // A chunk whose selected cells are all missing has no finite score. Keep the running state.
            if (m_new == -INFINITY) {
#pragma unroll
                for (int j = 0; j < PER; ++j) S.s[r][sub * PER + j] = 0.f;
                __syncwarp();
                if (sub == 0) S.alpha[r] = 1.f;
            } else {
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    const float e = x[j] == -INFINITY ? 0.f : exp2f(x[j] - m_new);
                    S.s[r][sub * PER + j] = e;
                    sum += e;
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                __syncwarp();
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
        }
        __syncthreads();

        // p.v: warp w owns dims [64w, 64w+64) = four NVFP4 groups. The group scale is folded into P.
        {
            constexpr int GPW = NG / 4;   // 4 groups per warp
            constexpr int JPG = 2;        // two n-tiles of 8 dims per 16-dim group
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
                const int vg = warp * GPW + gi;
                float vmax = 0.f;
#pragma unroll
                for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                const float vup = vmax > 0.f ? 16384.f / vmax : 0.f;
                vdown_g[gi] = vmax * (1.f / 16384.f);
#pragma unroll
                for (int ks = 0; ks < CH / 16; ++ks) {
                    const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                    const float w0 = S.vs[cA][vg] * vup, w1 = S.vs[cA + 1][vg] * vup;
                    const float w2 = S.vs[cB][vg] * vup, w3 = S.vs[cB + 1][vg] * vup;
                    const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                    const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                    const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                    const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                    uint32_t ah[4], al[4];
                    ah[0] = pack_h2(p00, p01);
                    ah[1] = pack_h2(p10, p11);
                    ah[2] = pack_h2(p02, p03);
                    ah[3] = pack_h2(p12, p13);
                    {
                        const __half2* h = reinterpret_cast<const __half2*>(ah);
                        float2 f;
                        f = __half22float2(h[0]);
                        al[0] = pack_h2(p00 - f.x, p01 - f.y);
                        f = __half22float2(h[1]);
                        al[1] = pack_h2(p10 - f.x, p11 - f.y);
                        f = __half22float2(h[2]);
                        al[2] = pack_h2(p02 - f.x, p03 - f.y);
                        f = __half22float2(h[3]);
                        al[3] = pack_h2(p12 - f.x, p13 - f.y);
                    }
#pragma unroll
                    for (int jj = 0; jj < JPG; ++jj) {
                        const int j = gi * JPG + jj;
                        const int d = warp * 64 + j * 8 + gid;
                        const __half2 h0 = __halves2half2(S.v[cA][d], S.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.v[cB][d], S.v[cB + 1][d]);
                        uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1)};
                        mma16816(tmp[j], ah, b);
                        mma16816(tmp[j], al, b);
                    }
                }
            }
            const float a0 = S.alpha[gid];
            const float a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid];
    const float l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.f ? 1.f / l0 : 0.f;
    const float i1 = l1 > 0.f ? 1.f / l1 : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        if (gid < gqa) *reinterpret_cast<float2*>(attn + static_cast<size_t>(gid) * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < gqa)
            *reinterpret_cast<float2*>(attn + static_cast<size_t>(gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

bool device_has_mma() {
#if defined(__HIPCC__)
    return false;
#else
    static int cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    if (!cached[dev]) {
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        cached[dev] = (ok && (major > 7 || (major == 7 && minor >= 5))) ? 2 : 1;
    }
    return cached[dev] == 2;
#endif
}

}  // namespace
#endif

bool nvfp4_prompt_attention(const float* q, const uint8_t* k_codes, const uint8_t* v_codes, const uint8_t* k_scales,
                            const uint8_t* v_scales, const float* gs, const int32_t* sel, const int32_t* steps, int step_stride,
                            int cap, int N, int nh, int nkv, int hd, float* attn, cudaStream_t stream) {
#if defined(__HIPCC__)
    (void)q;
    (void)k_codes;
    (void)v_codes;
    (void)k_scales;
    (void)v_scales;
    (void)gs;
    (void)sel;
    (void)steps;
    (void)step_stride;
    (void)cap;
    (void)N;
    (void)nh;
    (void)nkv;
    (void)hd;
    (void)attn;
    (void)stream;
    return false;
#else
    if (!q || !k_codes || !v_codes || !k_scales || !v_scales || !sel || !steps || !attn) return false;
    if (N < 8 || hd != HD || nkv < 1 || nh < 1 || (nh % nkv) != 0 || cap < 1 || step_stride < 4) return false;
    const int gqa = nh / nkv;
    if (gqa < 1 || gqa > GMAX) return false;
    if (!device_has_mma()) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    static int attr_dev[64];
    const int bytes = static_cast<int>(sizeof(NvPromptSmem));
    if (!attr_dev[dev]) {
        if (cudaFuncSetAttribute(nvfp4_prompt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr_dev[dev] = 1;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
    nvfp4_prompt_kernel<<<dim3(static_cast<unsigned>(N), static_cast<unsigned>(nkv)), THREADS, bytes, stream>>>(
        q, k_codes, v_codes, k_scales, v_scales, gs, sel, steps, step_stride, nkv, gqa, scale_log2, attn, cap);
    return cudaGetLastError() == cudaSuccess;
#endif
}
