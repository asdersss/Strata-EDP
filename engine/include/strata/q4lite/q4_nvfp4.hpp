// include/strata/q4lite/q4_nvfp4.hpp - NVFP4 (E2M1 + E4M3 block scales) for the q4-lite attention K/V.
//
// Host and device. No CUDA headers: the CPU round-trip test includes this file alone.
// The layout is the Blackwell NVFP4 block: 16 contiguous values along head_dim, two E2M1
// nibbles per byte (low nibble = even element), one E4M3 scale per block. A per-layer fp32
// global scale multiplies that scale at dequant time. Online KV writes cannot revise a
// tensor amax after the fact, and E4M3 already covers a block amax up to 448 * 6, so the
// stored global scale is 1. The field is still in the snapshot so a later range adjustment
// has a place to live.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define Q4_NVFP4_HD __host__ __device__
#else
#define Q4_NVFP4_HD
#endif

namespace strata::q4lite {

inline constexpr int kNvfp4Block = 16;
inline constexpr int kNvfp4FullLayers = 10;
inline constexpr int kNvfp4KvHeads = 2;
inline constexpr int kNvfp4HeadDim = 256;
// Kind 17 in the EDP snapshot: two little-endian fp32 values, K then V, per attention layer.
inline constexpr uint32_t kNvfp4GlobalScaleBytes = 8;

Q4_NVFP4_HD inline float nvfp4_pow2i(int e) {
    // Exact power of two. E4M3 only asks for exponents from -6 to 8.
    float v = 1.f;
    if (e > 0) {
        for (int k = 0; k < e; ++k) v *= 2.f;
    } else {
        for (int k = 0; k < -e; ++k) v *= 0.5f;
    }
    return v;
}

Q4_NVFP4_HD inline float nvfp4_e2m1_to_f32(int nibble) {
    // Register table. The magnitudes are the E2M1 codebook; bit 3 is the sign.
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float m = mag[nibble & 7];
    return (nibble & 8) ? -m : m;
}

// E2M1 is exact in FP16. The prompt kernel stores these bits and scales in FP32.
Q4_NVFP4_HD inline uint16_t nvfp4_e2m1_half_bits(int nibble) {
    const uint16_t mag[8] = {0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u};
    uint16_t h = mag[nibble & 7];
    if (nibble & 8) h = static_cast<uint16_t>(h | 0x8000u);
    return h;
}

Q4_NVFP4_HD inline int nvfp4_e2m1_nearest(float x) {
    const float ax = x < 0.f ? -x : x;
    int mag = 7;
    if (ax < 0.25f) mag = 0;
    else if (ax < 0.75f) mag = 1;
    else if (ax < 1.25f) mag = 2;
    else if (ax < 1.75f) mag = 3;
    else if (ax < 2.5f) mag = 4;
    else if (ax < 3.5f) mag = 5;
    else if (ax < 5.0f) mag = 6;
    return (x < 0.f ? 8 : 0) | mag;
}

Q4_NVFP4_HD inline float nvfp4_bits_to_f32(uint32_t u) {
    union {
        uint32_t u;
        float f;
    } x;
    x.u = u;
    return x.f;
}

Q4_NVFP4_HD inline uint32_t nvfp4_float_bits(float x) {
    union {
        float f;
        uint32_t u;
    } v;
    v.f = x;
    return v.u;
}

// E4M3 (fn): bias 7, 3 mantissa bits, no infinity. 0x7F is NaN and decodes as 0.
// The finite codes are exact binary32 values, so the bit form matches the arithmetic form.
Q4_NVFP4_HD inline float nvfp4_e4m3_to_f32(uint8_t c) {
    const uint32_t sign = static_cast<uint32_t>(c & 0x80) << 24;
    const int mag = c & 0x7F;
    if (mag == 0x7F) return 0.f;
    const int exp = mag >> 3;
    const int man = mag & 0x07;
    if (exp == 0) {
        const float val = static_cast<float>(man) * (1.f / 512.f);
        return (c & 0x80) ? -val : val;
    }
    // Normal: binary32 exponent is (exp - 7) + 127 = exp + 120, mantissa bits are the 3 E4M3 bits.
    return nvfp4_bits_to_f32(sign | (static_cast<uint32_t>(exp + 120) << 23) | (static_cast<uint32_t>(man) << 20));
}

// Nearest E4M3 by scanning every finite code. Ties pick the smaller magnitude, then the smaller code.
// Kept as the reference the fast encoder is checked against. Never returns the NaN code.
Q4_NVFP4_HD inline uint8_t nvfp4_f32_to_e4m3_ref(float x) {
    if (!(x == x)) return 0;
    uint8_t best = 0;
    float best_d = 1.0e30f;
    for (int c = 0; c < 256; ++c) {
        if ((c & 0x7F) == 0x7F) continue;
        const float v = nvfp4_e4m3_to_f32(static_cast<uint8_t>(c));
        float d = v - x;
        if (d < 0.f) d = -d;
        bool take = d < best_d;
        if (!take && d == best_d) {
            float av = v < 0.f ? -v : v;
            float ab = nvfp4_e4m3_to_f32(best);
            if (ab < 0.f) ab = -ab;
            take = av < ab || (av == ab && static_cast<uint8_t>(c) < best);
        }
        if (take) {
            best_d = d;
            best = static_cast<uint8_t>(c);
        }
    }
    return best;
}

// Same rounding as nvfp4_f32_to_e4m3_ref: nearest finite code, ties to the smaller magnitude.
// The binary32 fields give the code in one step. Hardware cvt.rn.satfinite E4M3 rounds a tie
// to even, which is not this rule, so the cache does not call it. +0 and -0 both become +0.
Q4_NVFP4_HD inline uint8_t nvfp4_f32_to_e4m3(float x) {
    if (!(x == x)) return 0;
    const uint8_t sign = (x < 0.f) ? 0x80 : 0;
    const float ax = x < 0.f ? -x : x;
    if (ax >= 448.f) return static_cast<uint8_t>(sign | 0x7E);
    if (!(ax > 0.f)) return 0;
    const uint32_t bits = nvfp4_float_bits(ax);
    const int exp = static_cast<int>((bits >> 23) & 0xFFu);
    const uint32_t man = bits & 0x7FFFFFu;
    if (exp == 0) return 0;   // a binary32 subnormal is far below half of the smallest E4M3 step
    const int e = exp - 127;
    if (e < -6) {
        // Subnormal E4M3: multiples of 2^-9. An exact half stays on the smaller code.
        const float scaled = ax * 512.f;
        int n = static_cast<int>(scaled);
        const float frac = scaled - static_cast<float>(n);
        if (frac > 0.5f) ++n;
        if (n <= 0) return 0;
        if (n >= 8) return static_cast<uint8_t>(sign | 0x08);
        return static_cast<uint8_t>(sign | n);
    }
    int mant3 = static_cast<int>(man >> 20);
    const uint32_t rest = man & 0xFFFFFu;
    if (rest > (1u << 19)) ++mant3;   // tie (rest == 1<<19) keeps the smaller magnitude
    int e4 = e + 7;
    if (mant3 == 8) {
        mant3 = 0;
        ++e4;
    }
    // 0x7F is NaN. The largest finite code is 0x7E (448).
    if (e4 >= 16 || (e4 == 15 && mant3 > 6)) return static_cast<uint8_t>(sign | 0x7E);
    return static_cast<uint8_t>(sign | (e4 << 3) | mant3);
}

// 16 floats -> 8 code bytes + 1 scale byte. `global` is the per-tensor decode multiplier (1 for KV).
Q4_NVFP4_HD inline void nvfp4_quant_block(const float* x, uint8_t* codes8, uint8_t* scale_out, float global) {
    if (!(global > 0.f)) global = 1.f;
    float amax = 0.f;
    for (int i = 0; i < kNvfp4Block; ++i) {
        const float a = x[i] < 0.f ? -x[i] : x[i];
        if (a > amax) amax = a;
    }
    const uint8_t sc = nvfp4_f32_to_e4m3((amax / 6.f) / global);
    *scale_out = sc;
    const float dec = nvfp4_e4m3_to_f32(sc) * global;
    for (int j = 0; j < 8; ++j) {
        const float q0 = dec > 0.f ? x[2 * j] / dec : 0.f;
        const float q1 = dec > 0.f ? x[2 * j + 1] / dec : 0.f;
        const uint8_t n0 = static_cast<uint8_t>(nvfp4_e2m1_nearest(q0));
        const uint8_t n1 = static_cast<uint8_t>(nvfp4_e2m1_nearest(q1));
        codes8[j] = static_cast<uint8_t>(n0 | (n1 << 4));
    }
}

// Same bytes as nvfp4_quant_block, written the way the CUDA kernel does it: 16 lanes, lane i holds x[i],
// the block amax is a 4-step reduction, and lane 0 writes the scale. `lane_amax` is this lane's |x|.
// The caller passes the already-reduced amax so the host test can check the reduction separately.
Q4_NVFP4_HD inline uint8_t nvfp4_scale_from_amax(float amax, float global) {
    if (!(global > 0.f)) global = 1.f;
    return nvfp4_f32_to_e4m3((amax / 6.f) / global);
}

Q4_NVFP4_HD inline uint8_t nvfp4_pack_pair(float even, float odd, float dec) {
    const float q0 = dec > 0.f ? even / dec : 0.f;
    const float q1 = dec > 0.f ? odd / dec : 0.f;
    const uint8_t n0 = static_cast<uint8_t>(nvfp4_e2m1_nearest(q0));
    const uint8_t n1 = static_cast<uint8_t>(nvfp4_e2m1_nearest(q1));
    return static_cast<uint8_t>(n0 | (n1 << 4));
}

// Eight packed bytes, low byte first, as the two little-endian words the CUDA writer stores.
Q4_NVFP4_HD inline void nvfp4_pack_words(const uint8_t* codes8, uint32_t* words) {
    words[0] = static_cast<uint32_t>(codes8[0]) | (static_cast<uint32_t>(codes8[1]) << 8) |
               (static_cast<uint32_t>(codes8[2]) << 16) | (static_cast<uint32_t>(codes8[3]) << 24);
    words[1] = static_cast<uint32_t>(codes8[4]) | (static_cast<uint32_t>(codes8[5]) << 8) |
               (static_cast<uint32_t>(codes8[6]) << 16) | (static_cast<uint32_t>(codes8[7]) << 24);
}

// Eight E2M1 values from one aligned uint32 (four packed bytes) and one E4M3 scale.
Q4_NVFP4_HD inline void nvfp4_dequant_u32(uint32_t packed, uint8_t scale, float global, float* out8) {
    if (!(global > 0.f)) global = 1.f;
    const float dec = nvfp4_e4m3_to_f32(scale) * global;
    for (int j = 0; j < 4; ++j) {
        const uint8_t b = static_cast<uint8_t>(packed >> (8 * j));
        out8[2 * j] = nvfp4_e2m1_to_f32(b & 0x0F) * dec;
        out8[2 * j + 1] = nvfp4_e2m1_to_f32(b >> 4) * dec;
    }
}

// One dimension of a packed head. `d` selects the nibble inside the aligned uint32 that holds
// dimensions [d & ~7, d & ~7 + 8). The caller loads that word once; this only picks the nibble.
Q4_NVFP4_HD inline float nvfp4_dequant_nibble(uint32_t packed, int d, uint8_t scale, float global) {
    if (!(global > 0.f)) global = 1.f;
    const int nib_i = d & 7;
    const uint8_t b = static_cast<uint8_t>(packed >> (8 * (nib_i >> 1)));
    const int nib = (nib_i & 1) ? (b >> 4) : (b & 0x0F);
    return nvfp4_e2m1_to_f32(nib) * nvfp4_e4m3_to_f32(scale) * global;
}

Q4_NVFP4_HD inline void nvfp4_dequant_block(const uint8_t* codes8, uint8_t scale, float global, float* out) {
    if (!(global > 0.f)) global = 1.f;
    const float dec = nvfp4_e4m3_to_f32(scale) * global;
    for (int j = 0; j < 8; ++j) {
        const uint8_t b = codes8[j];
        out[2 * j] = nvfp4_e2m1_to_f32(b & 0x0F) * dec;
        out[2 * j + 1] = nvfp4_e2m1_to_f32(b >> 4) * dec;
    }
}

// One vector of `n` floats, `n` a multiple of 16. Codes are n/2 bytes, scales are n/16 bytes, contiguous.
Q4_NVFP4_HD inline void nvfp4_quant_vec(const float* x, int n, uint8_t* codes, uint8_t* scales, float global) {
    const int blocks = n / kNvfp4Block;
    for (int b = 0; b < blocks; ++b)
        nvfp4_quant_block(x + b * kNvfp4Block, codes + b * 8, scales + b, global);
}

Q4_NVFP4_HD inline void nvfp4_dequant_vec(const uint8_t* codes, const uint8_t* scales, int n, float global, float* out) {
    const int blocks = n / kNvfp4Block;
    for (int b = 0; b < blocks; ++b)
        nvfp4_dequant_block(codes + b * 8, scales[b], global, out + b * kNvfp4Block);
}

// Bytes of K and V together for one token of one attention layer (codes + block scales, no global scale).
inline constexpr int nvfp4_layer_bytes_per_token(int nkv = kNvfp4KvHeads, int hd = kNvfp4HeadDim) {
    return 2 * nkv * (hd / 2 + hd / 16);
}

// The 10 full-attention layers. 2 * 2 * (128 + 16) * 10 = 5760.
inline constexpr int nvfp4_attention_kv_bytes_per_token(int n_full = kNvfp4FullLayers, int nkv = kNvfp4KvHeads, int hd = kNvfp4HeadDim) {
    return nvfp4_layer_bytes_per_token(nkv, hd) * n_full;
}

// QSA indexer pooled keys stay fp32: one 128-wide vector per 4 tokens, 10 layers.
// 10 * 128 * 4 / 4 = 1280 bytes per token. Quantizing them would change which tokens attention reads.
inline constexpr int nvfp4_indexer_pooled_bytes_per_token(int n_full = kNvfp4FullLayers, int ix_dim = 128, int group = 4) {
    return n_full * ix_dim * static_cast<int>(sizeof(float)) / group;
}

static_assert(nvfp4_layer_bytes_per_token() == 576, "one attention layer, K and V, two heads, head dim 256");
static_assert(nvfp4_attention_kv_bytes_per_token() == 5760, "ten full-attention layers");
static_assert(nvfp4_indexer_pooled_bytes_per_token() == 1280, "indexer pooled keys stay fp32");

}  // namespace strata::q4lite

#undef Q4_NVFP4_HD
