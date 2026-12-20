// src/q4lite/q4_nvfp4_prompt.cu - prefill attention for --kv nvfp4.
//
// One CTA per (query, KV head), 256 threads, 8 warps = 4 sequence warps x 2 D warps.
// Each sequence warp owns 16 of a 64-key stage; each D warp owns 128 of the 256 head dims.
// Raw NVFP4 codes and E4M3 scales are staged with cp.async into per-warp shared rows.
// E2M1 and E4M3 become FP16, the block scale is multiplied in, and both QK and PV use
// mma.sync.m16n8k16 with FP32 accumulation. Each MMA column is one of the 8 GQA heads.
// The two D warps add their partial logits, then the four sequence warps merge their
// online-softmax states. Decode (N = 1) does not enter this kernel.
//
// The NVFP4 cache stays the unrotated layout in q4_nvfp4.hpp: 16 values, 8 packed E2M1
// bytes (low nibble = even element) and one E4M3 scale, plus a per-layer global scale.
// No Hadamard rotation is applied, so an EDP snapshot written by the append kernel is
// read unchanged.
//
// The split-D CTA shape, the 64-key stage and the online-softmax merge follow the
// structure of split_d_nvfp4_kernel in jesdga95/basalt (MIT). That kernel reads a
// rotated 18-byte block; this one reads the layout above.
#include "q4_nvfp4_kern.hpp"

#include "strata/q4lite/q4_nvfp4.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#include <cuda_fp8.h>
#endif

namespace {

constexpr int HD = 256;
constexpr int GQA = 8;
constexpr int THREADS = 256;
constexpr int STAGE = 64;
constexpr int KEYS = 16;
constexpr int HSTRIDE = 80;    // 64 code bytes of a half-row, padded
constexpr int SSTRIDE = 16;    // 8 scale bytes of a half-row, padded

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
#define NVFP4_SD_MMA 1
#else
#define NVFP4_SD_MMA 0
#endif

struct SplitNv4Smem {
    union {
        struct {
            alignas(16) uint8_t k_codes[8][KEYS * HSTRIDE];
            alignas(16) uint8_t k_scales[8][KEYS * SSTRIDE];
            alignas(16) uint8_t v_codes[8][KEYS * HSTRIDE];
            alignas(16) uint8_t v_scales[8][KEYS * SSTRIDE];
            alignas(16) float logits[2][4][2][128];
        } c;
        alignas(16) uint16_t queries[GQA * HD];
        struct {
            alignas(16) float out[4 * GQA * HD];
            float mxs[4 * GQA];
            float sums[4 * GQA];
        } fin;
    };
};
static_assert(sizeof(SplitNv4Smem) + 64 <= 50176, "split-D NVFP4 smem past 2 CTAs/SM");

__device__ __forceinline__ int swz(int row, int col) { return col ^ ((row & 7) << 3); }

__device__ __forceinline__ unsigned saddr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp8_zfill(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(saddr(dst)), "l"(src), "r"(valid ? 8 : 0));
#else
    if (valid) {
        *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
    } else {
        *reinterpret_cast<uint2*>(dst) = make_uint2(0, 0);
    }
#endif
}

__device__ __forceinline__ void cp16_zfill(void* dst, const void* src, bool valid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr(dst)), "l"(src), "r"(valid ? 16 : 0));
#else
    if (valid) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }
#endif
}

__device__ __forceinline__ void cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_wait1() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}

__device__ __forceinline__ void cp_wait0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

__device__ __forceinline__ void ldsm_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}

__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if !NVFP4_SD_MMA
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

// One packed byte is two E2M1 codes. Low nibble is the even element. The codebook is exact in FP16.
// cvt.rn.f16x2.e2m1x2 exists on the arch-specific Blackwell targets (sm_120a / sm_120f).
// Generic sm_80, sm_90 and sm_120, and the CUDA 12.9 / 13.0 fatbins that also carry those
// images, use the same FP16 table.
__device__ __forceinline__ unsigned e2m1x2_f16x2(uint8_t packed) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    unsigned d;
    asm volatile("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
                 : "=r"(d)
                 : "r"(static_cast<unsigned>(packed)));
    return d;
#else
    const uint16_t lo = strata::q4lite::nvfp4_e2m1_half_bits(packed & 0x0F);
    const uint16_t hi = strata::q4lite::nvfp4_e2m1_half_bits(packed >> 4);
    return static_cast<unsigned>(lo) | (static_cast<unsigned>(hi) << 16);
#endif
}

__device__ __forceinline__ __half e4m3_half(uint8_t code, float global) {
    float v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(code), __NV_E4M3);
    v = __half2float(__ushort_as_half(hr.x));
    // 0x7F is the E4M3 NaN. The cache decoder returns 0 for that code.
    if ((code & 0x7F) == 0x7F) v = 0.f;
#else
    v = strata::q4lite::nvfp4_e4m3_to_f32(code);
#endif
    return __float2half_rn(v * global);
}

__device__ __forceinline__ unsigned hmul_scale(unsigned pair, __half scale) {
    const __half2 s = __half2half2(scale);
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&pair), s);
    return *reinterpret_cast<const unsigned*>(&r);
}

__device__ __forceinline__ unsigned scaled_byte(uint8_t packed, __half scale) {
    return hmul_scale(e2m1x2_f16x2(packed), scale);
}

__global__ void __launch_bounds__(THREADS, 2) nvfp4_prompt_kernel(
    const float* __restrict__ q, const uint8_t* __restrict__ k_codes, const uint8_t* __restrict__ v_codes,
    const uint8_t* __restrict__ k_scales, const uint8_t* __restrict__ v_scales, const float* __restrict__ gs,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ steps, int step_stride, int n_kv_heads, float scale_log2,
    float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SplitNv4Smem& s = *reinterpret_cast<SplitNv4Smem*>(smem_raw);
    const int qi = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.z);
    const int n_head = n_kv_heads * GQA;
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int seq = warp >> 1;
    const int slice = warp & 1;

    int end = __ldg(steps + static_cast<size_t>(qi) * step_stride + 3);
    if (end > cap) end = cap;
    if (end < 0) end = 0;

    float global_k = 1.f, global_v = 1.f;
    if (gs) {
        global_k = gs[0];
        global_v = gs[1];
    }
    if (!(global_k > 0.f)) global_k = 1.f;
    if (!(global_v > 0.f)) global_v = 1.f;

    q += (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * GQA) * HD;
    attn += (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * GQA) * HD;
    ids += static_cast<size_t>(qi) * cap;

    if (end <= 0) {
        for (int i = t; i < GQA * HD; i += THREADS) attn[i] = 0.f;
        return;
    }

    // Q stays in head-dim order. The cache is not rotated, so the MMA fragments use the
    // natural even/odd nibble order of this layout.
    {
        const int h = warp;
        const float* qp = q + static_cast<size_t>(h) * HD;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = 32 * k + lane;
            s.queries[h * HD + swz(h, d)] = __half_as_ushort(__float2half_rn(qp[d]));
        }
    }
    __syncthreads();
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = lane & 7;
        const int d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * HD + swz(r, d)));
    }
    __syncthreads();

    const auto pair_sync = [&]() {
        switch (seq) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        }
    };

    const int first_key = seq * KEYS;
    const auto load_cell = [&](int start) -> int {
        const int key = start + first_key + (lane & 15);
        if (key >= end) return -1;
        return __ldg(ids + key);
    };
    const auto stage_half = [&](bool key, int cell) {
        uint8_t* codes = key ? s.c.k_codes[warp] : s.c.v_codes[warp];
        uint8_t* scales = key ? s.c.k_scales[warp] : s.c.v_scales[warp];
        const uint8_t* code_base = key ? k_codes : v_codes;
        const uint8_t* scale_base = key ? k_scales : v_scales;
        const bool ok = cell >= 0;
        const size_t row = ok ? (static_cast<size_t>(cell) * n_kv_heads + kvh) : 0;
        const uint8_t* csrc = code_base + row * (HD / 2) + slice * 64;
        const uint8_t* ssrc = scale_base + row * (HD / 16) + slice * 8;
        // 16 keys x 4 code chunks of 16 bytes. Lane holds one key of this half-warp pair.
        const int key_i = lane & 15;
        const int chunk = lane >> 4;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c = chunk + 2 * j;
            cp16_zfill(codes + key_i * HSTRIDE + c * 16, csrc + c * 16, ok);
        }
        if (lane < 16) cp8_zfill(scales + lane * SSTRIDE, ssrc, ok);
    };

    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
    float mx[2] = {-INFINITY, -INFINITY};
    float smx[2] = {0.f, 0.f};
    float sum[2] = {0.f, 0.f};

    int cell0 = load_cell(0);
    stage_half(true, cell0);
    cp_commit();
    stage_half(false, cell0);
    cp_commit();
    int ahead = load_cell(STAGE);

    for (int start = 0, phase = 0; start < end; start += STAGE, phase ^= 1) {
        cp_wait1();
        __syncwarp();

        float score[4] = {0.f, 0.f, 0.f, 0.f};
        const uint8_t* kc = s.c.k_codes[warp];
        const uint8_t* ks = s.c.k_scales[warp];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint8_t* r0 = kc + gid * HSTRIDE;
            const uint8_t* r1 = kc + (gid + 8) * HSTRIDE;
            const __half sc0 = e4m3_half(ks[gid * SSTRIDE + g], global_k);
            const __half sc1 = e4m3_half(ks[(gid + 8) * SSTRIDE + g], global_k);
            // A fragment, standard m16n8k16 row layout. Dims 2*lid and 2*lid+1 share one byte.
            // The staged row is already this warp's half. Byte g*8 starts the 16-dim group.
            const int b0 = g * 8 + lid;
            const int b1 = b0 + 4;
            unsigned kf[4];
            kf[0] = scaled_byte(r0[b0], sc0);
            kf[1] = scaled_byte(r1[b0], sc1);
            kf[2] = scaled_byte(r0[b1], sc0);
            kf[3] = scaled_byte(r1[b1], sc1);
            mma16816(score, kf, qf[g][0], qf[g][1]);
        }

        const bool has_next = start + STAGE < end;
        const int next_cell = has_next ? ahead : -1;
        __syncwarp();
        if (has_next) stage_half(true, next_cell);
        cp_commit();

        *reinterpret_cast<float4*>(&s.c.logits[phase][seq][slice][lane * 4]) = make_float4(score[0], score[1], score[2], score[3]);
        pair_sync();
        {
            const float4 x = *reinterpret_cast<const float4*>(&s.c.logits[phase][seq][slice ^ 1][lane * 4]);
            score[0] += x.x;
            score[1] += x.y;
            score[2] += x.z;
            score[3] += x.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int key = start + first_key + gid + (j / 2) * 8;
            if (key >= end || __ldg(ids + key) < 0) score[j] = -INFINITY;
        }

        float m[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.f : mx[h] * scale_log2;
            alpha[h] = ex2(__fmaf_rn(prev, scale_log2, -smx[h]));
        }
        unsigned pf[2];
        float ts[2] = {0.f, 0.f};
        {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = score[j] == -INFINITY ? 0.f : ex2(__fmaf_rn(score[j], scale_log2, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
        if (!__all_sync(0xffffffffu, alpha[0] == 1.f && alpha[1] == 1.f)) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[1];
                acc[n][2] *= alpha[0];
                acc[n][3] *= alpha[1];
            }
        }

        cp_wait1();
        __syncwarp();
        const uint8_t* vc = s.c.v_codes[warp];
        const uint8_t* vs = s.c.v_scales[warp];
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            // Standard A fragment: rows are dims, columns are the 16 keys of this sequence warp.
            const int d0 = slice * 128 + g * 16 + gid;
            const int d1 = d0 + 8;
            const int key_a = 2 * lid;
            const int key_b = key_a + 1;
            const int key_c = key_a + 8;
            const int key_d = key_a + 9;
            auto v_at = [&](int key, int dim) -> unsigned {
                const uint8_t packed = vc[key * HSTRIDE + ((dim & 127) >> 1)];
                const int nibble = (dim & 1) ? (packed >> 4) : (packed & 0x0F);
                const __half scale = e4m3_half(vs[key * SSTRIDE + (dim & 127) / 16], global_v);
                const unsigned pair = e2m1x2_f16x2(static_cast<uint8_t>(nibble));
                // e2m1x2 of a lone nibble puts the value in the low half; the high half is the zero code.
                return hmul_scale(pair, scale) & 0xffffu;
            };
            const unsigned a0 = v_at(key_a, d0);
            const unsigned a1 = v_at(key_b, d0);
            const unsigned a2 = v_at(key_a, d1);
            const unsigned a3 = v_at(key_b, d1);
            const unsigned a4 = v_at(key_c, d0);
            const unsigned a5 = v_at(key_d, d0);
            const unsigned a6 = v_at(key_c, d1);
            const unsigned a7 = v_at(key_d, d1);
            unsigned vf[4];
            vf[0] = a0 | (a1 << 16);
            vf[1] = a2 | (a3 << 16);
            vf[2] = a4 | (a5 << 16);
            vf[3] = a6 | (a7 << 16);
            mma16816(acc[g], vf, pf[0], pf[1]);
        }
        __syncwarp();
        if (has_next) {
            stage_half(false, next_cell);
            ahead = load_cell(start + 2 * STAGE);
        }
        cp_commit();
    }
    cp_wait0();
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (gid == 0 && slice == 0) {
            s.fin.mxs[seq * GQA + lid * 2 + h] = l > 0.f ? smx[h] : -INFINITY;
            s.fin.sums[seq * GQA + lid * 2 + h] = l;
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int head = lid * 2 + (j & 1);
            const int dim = (slice * 8 + n) * 16 + gid + ((j >= 2) ? 8 : 0);
            s.fin.out[(seq * GQA + head) * HD + dim] = acc[n][j];
        }
    }
    __syncthreads();

    {
        const int h = warp;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, s.fin.mxs[w * GQA + h]);
        float wt[4], denom = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = s.fin.mxs[w * GQA + h];
            wt[w] = mw == -INFINITY ? 0.f : ex2(mw - M);
            denom = __fmaf_rn(wt[w], s.fin.sums[w * GQA + h], denom);
        }
        const float inv = denom > 0.f ? 1.f / denom : 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * GQA + h) * HD + i * 32 + lane], a);
            attn[static_cast<size_t>(h) * HD + i * 32 + lane] = a * inv;
        }
    }
}

bool device_has_mma() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    static int cached[64];
    if (!cached[dev]) {
        int major = 0, minor = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        cached[dev] = (ok && (major > 7 || (major == 7 && minor >= 5))) ? 2 : 1;
    }
    return cached[dev] == 2;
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
    if (nh / nkv != GQA) return false;
    if (!device_has_mma()) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    static int attr_dev[64];
    const int bytes = static_cast<int>(sizeof(SplitNv4Smem));
    if (!attr_dev[dev]) {
        if (cudaFuncSetAttribute(nvfp4_prompt_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr_dev[dev] = 1;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf(static_cast<float>(HD));
    nvfp4_prompt_kernel<<<dim3(static_cast<unsigned>(N), 1, static_cast<unsigned>(nkv)), THREADS, bytes, stream>>>(
        q, k_codes, v_codes, k_scales, v_scales, gs, sel, steps, step_stride, nkv, scale_log2, attn, cap);
    return cudaGetLastError() == cudaSuccess;
#endif
}
