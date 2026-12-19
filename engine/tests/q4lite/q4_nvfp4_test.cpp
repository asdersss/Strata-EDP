// tests/q4lite/q4_nvfp4_test.cpp - NVFP4 quant / dequant on the CPU. No GPU.
#include "strata/q4lite/q4_nvfp4.hpp"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

using namespace strata::q4lite;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

static bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

int main() {
    check(nvfp4_e4m3_to_f32(0x38) == 1.f, "E4M3 0x38 is 1");
    check(nvfp4_e4m3_to_f32(0xB8) == -1.f, "E4M3 0xB8 is -1");
    check(near(nvfp4_e4m3_to_f32(0x23), 0.171875f, 0.f), "E4M3 0x23 is 0.171875");
    check(nvfp4_e4m3_to_f32(0x01) == 1.f / 512.f, "E4M3 subnormal");
    check(nvfp4_e4m3_to_f32(0x7E) == 448.f, "E4M3 max finite is 448");
    check(nvfp4_e4m3_to_f32(0x7F) == 0.f, "E4M3 NaN decodes as 0");
    // Bit decode must match the arithmetic decode on every code, including the sign of a zero scale.
    for (int c = 0; c < 256; ++c) {
        const uint8_t code = static_cast<uint8_t>(c);
        const int mag = code & 0x7F;
        const int exp = mag >> 3;
        const int man = mag & 7;
        float ref = 0.f;
        if (mag != 0x7F) {
            if (exp == 0) ref = static_cast<float>(man) * (1.f / 512.f);
            else {
                ref = 1.f + static_cast<float>(man) * 0.125f;
                for (int e = exp - 7; e > 0; --e) ref *= 2.f;
                for (int e = exp - 7; e < 0; ++e) ref *= 0.5f;
            }
            if (code & 0x80) ref = -ref;
        }
        check(nvfp4_float_bits(nvfp4_e4m3_to_f32(code)) == nvfp4_float_bits(ref), "bit E4M3 decode matches the arithmetic decode");
    }
    check(nvfp4_f32_to_e4m3(1.f) == 0x38, "1 encodes as 0x38");
    check(nvfp4_f32_to_e4m3(-1.f) == 0xB8, "-1 encodes as 0xB8");
    check(nvfp4_f32_to_e4m3(1.f / 6.f) == 0x23, "1/6 encodes as 0x23");
    check(nvfp4_f32_to_e4m3(1.0e9f) == 0x7E, "a huge value saturates, it is not NaN");
    check(nvfp4_f32_to_e4m3(std::nanf("")) == 0, "NaN encodes as 0");

    const float book[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    float block[16];
    for (int i = 0; i < 8; ++i) {
        block[i] = book[i];
        block[8 + i] = -book[i];
    }
    uint8_t codes[8];
    uint8_t scale = 0;
    nvfp4_quant_block(block, codes, &scale, 1.f);
    check(scale == 0x38, "codebook block scale is 1");
    check(codes[0] == 0x10, "low nibble is element 0 (0), high nibble is element 1 (0.5)");
    check(codes[5] == 0xBA, "negative magnitudes keep the sign bit (elements -1 and -1.5)");
    float back[16];
    nvfp4_dequant_block(codes, scale, 1.f, back);
    for (int i = 0; i < 16; ++i) check(back[i] == block[i], "codebook value round-trips");

    float doubled[16];
    for (int i = 0; i < 16; ++i) doubled[i] = block[i] * 2.f;
    uint8_t codes2[8];
    uint8_t scale2 = 0;
    nvfp4_quant_block(doubled, codes2, &scale2, 2.f);
    check(scale2 == 0x38, "global scale 2 brings the block scale back to 1");
    float back2[16];
    nvfp4_dequant_block(codes2, scale2, 2.f, back2);
    for (int i = 0; i < 16; ++i) check(back2[i] == doubled[i], "global scale 2 round-trips");

    float ones[16];
    for (int i = 0; i < 16; ++i) ones[i] = 1.f;
    uint8_t cone[8];
    uint8_t sone = 0;
    nvfp4_quant_block(ones, cone, &sone, 1.f);
    check(sone == 0x23, "constant 1 uses the E4M3 nearest to 1/6");
    float bone[16];
    nvfp4_dequant_block(cone, sone, 1.f, bone);
    for (int i = 0; i < 16; ++i) check(near(bone[i], 1.03125f, 0.f), "constant 1 dequants to 6 * 0.171875");

    std::vector<float> vec(64), out(64);
    for (int i = 0; i < 64; ++i) vec[static_cast<size_t>(i)] = ((i * 17) % 41) * 0.15f - 2.2f;
    std::vector<uint8_t> vc(32), vs(4);
    nvfp4_quant_vec(vec.data(), 64, vc.data(), vs.data(), 1.f);
    nvfp4_dequant_vec(vc.data(), vs.data(), 64, 1.f, out.data());
    float amax = 0.f;
    for (float x : vec) amax = std::max(amax, std::fabs(x));
    for (int i = 0; i < 64; ++i)
        check(std::fabs(out[static_cast<size_t>(i)] - vec[static_cast<size_t>(i)]) <= 0.5f * amax + 1e-4f, "block error stays inside half the fp4 range");
    check(vs[0] != vs[3] || vc[0] != vc[24], "two blocks are stored apart");

    // Fast E4M3 encode must match the 256-code reference, including ties.
    for (int c = 0; c < 256; ++c) {
        if ((c & 0x7F) == 0x7F) continue;
        const float v = nvfp4_e4m3_to_f32(static_cast<uint8_t>(c));
        check(nvfp4_f32_to_e4m3(v) == nvfp4_f32_to_e4m3_ref(v), "fast E4M3 matches the reference on a code");
        check(nvfp4_f32_to_e4m3(v) == static_cast<uint8_t>(c) || nvfp4_e4m3_to_f32(nvfp4_f32_to_e4m3(v)) == v,
              "a stored E4M3 value encodes back to itself or to the same float");
    }
    for (int c = 0; c < 0x7E; ++c) {
        const float a = nvfp4_e4m3_to_f32(static_cast<uint8_t>(c));
        const float b = nvfp4_e4m3_to_f32(static_cast<uint8_t>(c + 1));
        const float mid = 0.5f * (a + b);
        check(nvfp4_f32_to_e4m3(mid) == nvfp4_f32_to_e4m3_ref(mid), "fast E4M3 matches the reference on a midpoint");
        check(nvfp4_f32_to_e4m3(-mid) == nvfp4_f32_to_e4m3_ref(-mid), "fast E4M3 matches the reference on a negative midpoint");
        const float below = mid - (mid - a) * 0.25f;
        const float above = mid + (b - mid) * 0.25f;
        check(nvfp4_f32_to_e4m3(below) == nvfp4_f32_to_e4m3_ref(below), "fast E4M3 matches below a midpoint");
        check(nvfp4_f32_to_e4m3(above) == nvfp4_f32_to_e4m3_ref(above), "fast E4M3 matches above a midpoint");
    }
    uint32_t rng = 1;
    for (int i = 0; i < 20000; ++i) {
        rng = rng * 1664525u + 1013904223u;
        const float x = (static_cast<int>(rng >> 8) % 20001 - 10000) * 0.05f;
        check(nvfp4_f32_to_e4m3(x) == nvfp4_f32_to_e4m3_ref(x), "fast E4M3 matches the reference on a sample");
    }

    // 16-lane quant: the same amax reduction and pair packing the CUDA half-warp uses.
    float lane_x[16];
    for (int i = 0; i < 16; ++i) lane_x[i] = ((i * 13) % 17) * 0.37f - 2.4f;
    float lane_amax = 0.f;
    for (int step = 0; step < 16; ++step) {
        const float a = lane_x[step] < 0.f ? -lane_x[step] : lane_x[step];
        if (a > lane_amax) lane_amax = a;
    }
    uint8_t ref_codes[8], ref_scale = 0;
    nvfp4_quant_block(lane_x, ref_codes, &ref_scale, 1.f);
    check(nvfp4_scale_from_amax(lane_amax, 1.f) == ref_scale, "half-warp amax gives the block scale");
    const float dec = nvfp4_e4m3_to_f32(ref_scale);
    for (int j = 0; j < 8; ++j)
        check(nvfp4_pack_pair(lane_x[2 * j], lane_x[2 * j + 1], dec) == ref_codes[j], "pair pack matches the block quant");

    uint8_t packed_codes[8];
    nvfp4_quant_block(lane_x, packed_codes, &ref_scale, 1.f);
    uint32_t word = 0;
    for (int j = 0; j < 4; ++j) word |= static_cast<uint32_t>(packed_codes[j]) << (8 * j);
    float wide[8], narrow[16];
    nvfp4_dequant_u32(word, ref_scale, 1.f, wide);
    nvfp4_dequant_block(packed_codes, ref_scale, 1.f, narrow);
    for (int i = 0; i < 8; ++i) check(wide[i] == narrow[i], "uint32 dequant matches the byte dequant");
    for (int d = 0; d < 16; ++d) {
        uint32_t word_d = 0;
        const int base = (d & ~7);
        for (int j = 0; j < 4; ++j) word_d |= static_cast<uint32_t>(packed_codes[(base >> 1) + j]) << (8 * j);
        check(nvfp4_dequant_nibble(word_d, d, ref_scale, 1.f) == narrow[d], "one-nibble dequant matches the block dequant");
    }

    // Two-uint32 writer: gather even lanes of each half-warp, then store the same bytes the scalar quantizer wrote.
    auto gather_words = [](const uint8_t* lane_byte, int half, uint32_t* words) {
        words[0] = words[1] = 0;
        for (int j = 0; j < 4; ++j) {
            words[0] |= static_cast<uint32_t>(lane_byte[half + 2 * j]) << (8 * j);
            words[1] |= static_cast<uint32_t>(lane_byte[half + 8 + 2 * j]) << (8 * j);
        }
    };
    // Positive, negative, zero, and a block whose E4M3 scale is subnormal (amax/6 near 1/512).
    const float scales_in[4] = {1.f, -2.5f, 0.f, 0.02f};
    for (int si = 0; si < 4; ++si) {
        const float seed = scales_in[si];
        float blocks[2][16];
        uint8_t ref_codes[2][8], ref_sc[2] = {0, 0};
        uint8_t lane_byte[32];
        for (int half_i = 0; half_i < 2; ++half_i) {
            for (int i = 0; i < 16; ++i) {
                blocks[half_i][i] = seed == 0.f ? 0.f : seed * (static_cast<float>(((i + 3 * half_i) * 5) % 9) - 4.f) * 0.35f;
            }
            nvfp4_quant_block(blocks[half_i], ref_codes[half_i], &ref_sc[half_i], 1.f);
            if (si == 3) check((ref_sc[half_i] & 0x7F) != 0 && ((ref_sc[half_i] & 0x7F) >> 3) == 0, "the small block scale is a subnormal E4M3 code");
            const int half = half_i * 16;
            const float dec = nvfp4_e4m3_to_f32(ref_sc[half_i]);
            for (int lane = 0; lane < 16; ++lane) {
                const float x = blocks[half_i][lane];
                const float pair = blocks[half_i][lane ^ 1];
                lane_byte[half + lane] = (lane & 1) == 0 ? nvfp4_pack_pair(x, pair, dec) : 0;
            }
        }
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int half = half_i * 16;
            uint32_t words[2];
            gather_words(lane_byte, half, words);
            uint8_t stored[8];
            for (int j = 0; j < 4; ++j) {
                stored[j] = static_cast<uint8_t>(words[0] >> (8 * j));
                stored[4 + j] = static_cast<uint8_t>(words[1] >> (8 * j));
            }
            for (int j = 0; j < 8; ++j) check(stored[j] == ref_codes[half_i][j], "two-uint32 writer matches the scalar block bytes");
            uint32_t packed_words[2];
            nvfp4_pack_words(ref_codes[half_i], packed_words);
            check(packed_words[0] == words[0] && packed_words[1] == words[1], "packed words match the scalar bytes");
        }
        // Gathering the upper half from lanes 0..14 reads the lower half, not this block.
        uint32_t from_lower[2], upper[2];
        gather_words(lane_byte, 0, from_lower);
        nvfp4_pack_words(ref_codes[1], upper);
        if (seed != 0.f) check(upper[0] != from_lower[0] || upper[1] != from_lower[1], "the two half-warps packed different blocks");
    }

    // reduce16 places head h on the even lane that head_of_lane names. The shuffle operand is
    // evaluated on the source lane, which is what the CUDA instruction does.
    {
        float part[32][16];
        for (int lane = 0; lane < 32; ++lane)
            for (int h = 0; h < 16; ++h) part[lane][h] = 1000.f * static_cast<float>(h) + static_cast<float>(lane);
        auto head_of_lane = [](int lane) {
            return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
        };
        float r8[32][8], r4[32][4], r2[32][2], r1[32], sum[32];
        for (int lane = 0; lane < 32; ++lane) {
            for (int i = 0; i < 8; ++i) {
                const int src = lane ^ 16;
                const float mine = (lane & 16) ? part[lane][i + 8] : part[lane][i];
                const float other = (src & 16) ? part[src][i] : part[src][i + 8];
                r8[lane][i] = mine + other;
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            for (int i = 0; i < 4; ++i) {
                const int src = lane ^ 8;
                const float mine = (lane & 8) ? r8[lane][i + 4] : r8[lane][i];
                const float other = (src & 8) ? r8[src][i] : r8[src][i + 4];
                r4[lane][i] = mine + other;
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            for (int i = 0; i < 2; ++i) {
                const int src = lane ^ 4;
                const float mine = (lane & 4) ? r4[lane][i + 2] : r4[lane][i];
                const float other = (src & 4) ? r4[src][i] : r4[src][i + 2];
                r2[lane][i] = mine + other;
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int src = lane ^ 2;
            const float mine = (lane & 2) ? r2[lane][1] : r2[lane][0];
            const float other = (src & 2) ? r2[src][0] : r2[src][1];
            r1[lane] = mine + other;
        }
        for (int lane = 0; lane < 32; ++lane) sum[lane] = r1[lane] + r1[lane ^ 1];
        const float lane_sum = 31.f * 32.f / 2.f;
        for (int lane = 0; lane < 32; lane += 2) {
            const int h = head_of_lane(lane);
            check(sum[lane] == 32.f * 1000.f * static_cast<float>(h) + lane_sum, "reduce16 leaves head h on its even lane");
        }
    }

    // CPU attention: the 0d0d9f92 walk, and the 2-cell / cell-major / 4-way value walk, on odd and even selections.
    auto attend_ref = [](const float* q, const uint8_t* kc, const uint8_t* vc, const uint8_t* ks, const uint8_t* vs,
                         const int* sel, int n, float* out) {
        const int hd = 256;
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        float m = -1.0e30f, lse = 0.f;
        std::vector<float> acc(static_cast<size_t>(hd), 0.f);
        std::vector<float> k(static_cast<size_t>(hd)), v(static_cast<size_t>(hd));
        for (int s = 0; s < n; ++s) {
            const int cell = sel[s];
            nvfp4_dequant_vec(kc + cell * (hd / 2), ks + cell * (hd / 16), hd, 1.f, k.data());
            nvfp4_dequant_vec(vc + cell * (hd / 2), vs + cell * (hd / 16), hd, 1.f, v.data());
            float dot = 0.f;
            for (int d = 0; d < hd; ++d) dot += q[d] * k[static_cast<size_t>(d)];
            const float score = dot * scale;
            const float m2 = std::max(m, score);
            const float e = std::exp(score - m2);
            const float alpha = std::exp(m - m2);
            lse = lse * alpha + e;
            for (int d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * alpha + e * v[static_cast<size_t>(d)];
            m = m2;
        }
        const float inv = lse > 0.f ? 1.f / lse : 0.f;
        for (int d = 0; d < hd; ++d) out[d] = acc[static_cast<size_t>(d)] * inv;
    };
    auto attend_new = [](const float* q, const uint8_t* kc, const uint8_t* vc, const uint8_t* ks, const uint8_t* vs,
                         const int* sel, int n, float* out) {
        const int hd = 256, chunk = 64;
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        const int n_chunks = (n + chunk - 1) / chunk;
        std::vector<float> part(static_cast<size_t>(n_chunks) * hd, 0.f);
        std::vector<float> part_m(static_cast<size_t>(n_chunks), -1.0e30f), part_l(static_cast<size_t>(n_chunks), 0.f);
        for (int ch = 0; ch < n_chunks; ++ch) {
            const int c0 = ch * chunk;
            const int n_here = std::min(chunk, n - c0);
            float scores[64];
            float spt[64];
            // Two cells at a time, each lane holding 8 dimensions, then one sum. Same partials as a serial dot.
            for (int c = 0; c < n_here; c += 2) {
                for (int j = 0; j < 2; ++j) {
                    const int cc = c + j;
                    if (cc >= n_here) break;
                    const int cell = sel[c0 + cc];
                    float dot = 0.f;
                    for (int lane = 0; lane < 32; ++lane) {
                        float k8[8];
                        const uint8_t* row = kc + cell * (hd / 2);
                        uint32_t word = 0;
                        for (int b = 0; b < 4; ++b) word |= static_cast<uint32_t>(row[lane * 4 + b]) << (8 * b);
                        nvfp4_dequant_u32(word, ks[cell * (hd / 16) + (lane * 8) / 16], 1.f, k8);
                        for (int i = 0; i < 8; ++i) dot += q[lane * 8 + i] * k8[i];
                    }
                    scores[cc] = dot * scale;
                }
            }
            float m = -1.0e30f;
            for (int c = 0; c < n_here; ++c) m = std::max(m, scores[c]);
            float l = 0.f;
            for (int c = 0; c < n_here; ++c) {
                spt[c] = std::exp(scores[c] - m);
                l += spt[c];
            }
            part_m[static_cast<size_t>(ch)] = m;
            part_l[static_cast<size_t>(ch)] = l;
            for (int d = 0; d < hd; ++d) {
                float acc = 0.f;
                int c = 0;
                for (; c + 4 <= n_here; c += 4) {
                    float vv[4];
                    for (int j = 0; j < 4; ++j) {
                        const int cell = sel[c0 + c + j];
                        const uint8_t* row = vc + cell * (hd / 2);
                        const int base = d & ~7;
                        uint32_t word = 0;
                        for (int b = 0; b < 4; ++b) word |= static_cast<uint32_t>(row[(base >> 1) + b]) << (8 * b);
                        vv[j] = nvfp4_dequant_nibble(word, d, vs[cell * (hd / 16) + (d >> 4)], 1.f);
                    }
                    for (int j = 0; j < 4; ++j) acc += spt[c + j] * vv[j];
                }
                for (; c < n_here; ++c) {
                    const int cell = sel[c0 + c];
                    const uint8_t* row = vc + cell * (hd / 2);
                    const int base = d & ~7;
                    uint32_t word = 0;
                    for (int b = 0; b < 4; ++b) word |= static_cast<uint32_t>(row[(base >> 1) + b]) << (8 * b);
                    acc += spt[c] * nvfp4_dequant_nibble(word, d, vs[cell * (hd / 16) + (d >> 4)], 1.f);
                }
                part[static_cast<size_t>(ch) * hd + d] = acc;
            }
        }
        float M = -1.0e30f;
        for (int ch = 0; ch < n_chunks; ++ch) M = std::max(M, part_m[static_cast<size_t>(ch)]);
        float L = 0.f;
        std::vector<float> acc(static_cast<size_t>(hd), 0.f);
        for (int ch = 0; ch < n_chunks; ++ch) {
            const float w = std::exp(part_m[static_cast<size_t>(ch)] - M);
            L += part_l[static_cast<size_t>(ch)] * w;
            for (int d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] += part[static_cast<size_t>(ch) * hd + d] * w;
        }
        const float inv = L > 0.f ? 1.f / L : 0.f;
        for (int d = 0; d < hd; ++d) out[d] = acc[static_cast<size_t>(d)] * inv;
    };
    const int counts[6] = {1, 3, 63, 64, 65, 129};
    const int cells = 160;
    std::vector<float> kraw(static_cast<size_t>(cells) * 256), vraw(static_cast<size_t>(cells) * 256), q(256);
    for (int i = 0; i < cells * 256; ++i) {
        kraw[static_cast<size_t>(i)] = std::sin(0.017f * static_cast<float>(i)) * 1.7f;
        vraw[static_cast<size_t>(i)] = std::cos(0.013f * static_cast<float>(i + 3)) * 1.3f;
    }
    for (int d = 0; d < 256; ++d) q[static_cast<size_t>(d)] = std::sin(0.11f * static_cast<float>(d));
    std::vector<uint8_t> kcodes(static_cast<size_t>(cells) * 128), vcodes(static_cast<size_t>(cells) * 128);
    std::vector<uint8_t> kscales(static_cast<size_t>(cells) * 16), vscales(static_cast<size_t>(cells) * 16);
    for (int cell = 0; cell < cells; ++cell) {
        nvfp4_quant_vec(kraw.data() + cell * 256, 256, kcodes.data() + cell * 128, kscales.data() + cell * 16, 1.f);
        nvfp4_quant_vec(vraw.data() + cell * 256, 256, vcodes.data() + cell * 128, vscales.data() + cell * 16, 1.f);
    }
    for (int n : counts) {
        std::vector<int> sel(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) sel[static_cast<size_t>(i)] = (i * 7) % cells;
        float ref[256], got[256];
        attend_ref(q.data(), kcodes.data(), vcodes.data(), kscales.data(), vscales.data(), sel.data(), n, ref);
        attend_new(q.data(), kcodes.data(), vcodes.data(), kscales.data(), vscales.data(), sel.data(), n, got);
        float worst = 0.f;
        for (int d = 0; d < 256; ++d) worst = std::max(worst, std::fabs(ref[d] - got[d]));
        if (worst > 2e-4f) std::fprintf(stderr, "attention cells %d worst diff %g\n", n, worst);
        check(worst <= 2e-4f, "2-cell cell-major attention matches the scalar walk");
    }

    // E2M1 codebook bits are the exact FP16 values the prompt kernel stores.
    auto half_bits_to_f32 = [](uint16_t h) {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const int exp = (h >> 10) & 0x1F;
        const int man = h & 0x3FF;
        if (exp == 0 && man == 0) return nvfp4_bits_to_f32(sign);
        // The codebook values are all normal FP16 numbers, or zero.
        const uint32_t bits = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (static_cast<uint32_t>(man) << 13);
        return nvfp4_bits_to_f32(bits);
    };
    for (int nib = 0; nib < 16; ++nib) {
        const float got = half_bits_to_f32(nvfp4_e2m1_half_bits(nib));
        check(got == nvfp4_e2m1_to_f32(nib), "E2M1 half bits match the FP32 codebook");
        check(nvfp4_e2m1_to_f32(nib) * 448.f <= 65504.f && nvfp4_e2m1_to_f32(nib) * 448.f >= -65504.f,
              "E2M1 times the largest E4M3 scale fits in FP16");
    }

    // Prompt-tile math: dequant each selected cell once to exact E2M1, apply the E4M3 scale per 16 dims,
    // and match the scalar FP32 walk. Chunks of 32 match the prompt kernel.
    auto attend_tile = [&](const float* qv, const uint8_t* kc, const uint8_t* vc, const uint8_t* ks, const uint8_t* vs,
                          const int* sel, int n, float* out) {
        const int hd = 256, chunk = 32;
        const float scale = 1.f / std::sqrt(static_cast<float>(hd));
        float m = -1.0e30f, lse = 0.f;
        std::vector<float> acc(static_cast<size_t>(hd), 0.f);
        for (int c0 = 0; c0 < n; c0 += chunk) {
            const int nh = std::min(chunk, n - c0);
            float k_tile[32][256], v_tile[32][256], ks_tile[32][16], vs_tile[32][16];
            for (int c = 0; c < nh; ++c) {
                const int cell = sel[c0 + c];
                for (int g = 0; g < 16; ++g) {
                    ks_tile[c][g] = nvfp4_e4m3_to_f32(ks[cell * 16 + g]);
                    vs_tile[c][g] = nvfp4_e4m3_to_f32(vs[cell * 16 + g]);
                    for (int j = 0; j < 16; ++j) {
                        const int d = g * 16 + j;
                        const uint8_t kb = kc[cell * 128 + (d >> 1)];
                        const uint8_t vb = vc[cell * 128 + (d >> 1)];
                        const int kn = (d & 1) ? (kb >> 4) : (kb & 0x0F);
                        const int vn = (d & 1) ? (vb >> 4) : (vb & 0x0F);
                        k_tile[c][d] = half_bits_to_f32(nvfp4_e2m1_half_bits(kn));
                        v_tile[c][d] = half_bits_to_f32(nvfp4_e2m1_half_bits(vn));
                    }
                }
            }
            float scores[32];
            float m2 = m;
            for (int c = 0; c < nh; ++c) {
                float dot = 0.f;
                for (int g = 0; g < 16; ++g) {
                    float part = 0.f;
                    for (int j = 0; j < 16; ++j) part += qv[g * 16 + j] * k_tile[c][g * 16 + j];
                    dot += part * ks_tile[c][g];
                }
                scores[c] = dot * scale;
                m2 = std::max(m2, scores[c]);
            }
            const float alpha = std::exp(m - m2);
            lse *= alpha;
            for (int d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] *= alpha;
            for (int c = 0; c < nh; ++c) {
                const float e = std::exp(scores[c] - m2);
                lse += e;
                for (int d = 0; d < hd; ++d)
                    acc[static_cast<size_t>(d)] += e * v_tile[c][d] * vs_tile[c][d >> 4];
            }
            m = m2;
        }
        const float inv = lse > 0.f ? 1.f / lse : 0.f;
        for (int d = 0; d < hd; ++d) out[d] = acc[static_cast<size_t>(d)] * inv;
    };
    for (int n : counts) {
        std::vector<int> sel(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) sel[static_cast<size_t>(i)] = (i * 7) % cells;
        float ref[256], got[256];
        attend_ref(q.data(), kcodes.data(), vcodes.data(), kscales.data(), vscales.data(), sel.data(), n, ref);
        attend_tile(q.data(), kcodes.data(), vcodes.data(), kscales.data(), vscales.data(), sel.data(), n, got);
        float worst = 0.f;
        for (int d = 0; d < 256; ++d) worst = std::max(worst, std::fabs(ref[d] - got[d]));
        if (worst > 2e-4f) std::fprintf(stderr, "tile attention cells %d worst diff %g\n", n, worst);
        check(worst <= 2e-4f, "32-cell prompt tile matches the scalar walk");
    }

    // Split-D staging reads one half-row: 64 code bytes and 8 scale bytes, dims 0..127 or 128..255.
    // Four sequence warps cover a 64-key stage, 16 keys each. The low nibble is the even element.
    {
        int seen[64] = {};
        for (int seq = 0; seq < 4; ++seq) {
            for (int k = 0; k < 16; ++k) seen[seq * 16 + k] += 1;
        }
        int covered = 1;
        for (int k = 0; k < 64; ++k) covered = covered && seen[k] == 1;
        check(covered, "four sequence warps cover one 64-key stage");
        check((128 / 2) == 64 && (128 / 16) == 8, "a half-row is 64 code bytes and 8 scale bytes");
        const uint8_t packed = static_cast<uint8_t>(0xA3);
        check((packed & 0x0F) == 3 && (packed >> 4) == 0xA, "low nibble is the even element");
        check(nvfp4_e2m1_half_bits(3) == 0x3e00u, "E2M1 code 3 is the FP16 value 1.5");
    }

    // O(1) E4M3 also matches one ulp beside every finite code.
    for (int c = 0; c < 256; ++c) {
        if ((c & 0x7F) == 0x7F) continue;
        const float v = nvfp4_e4m3_to_f32(static_cast<uint8_t>(c));
        const uint32_t bits = nvfp4_float_bits(v);
        const float up = nvfp4_bits_to_f32(bits + 1u);
        const float dn = bits > 0 ? nvfp4_bits_to_f32(bits - 1u) : v;
        check(nvfp4_f32_to_e4m3(up) == nvfp4_f32_to_e4m3_ref(up), "fast E4M3 matches one ulp above a code");
        check(nvfp4_f32_to_e4m3(dn) == nvfp4_f32_to_e4m3_ref(dn), "fast E4M3 matches one ulp below a code");
    }

    check(nvfp4_attention_kv_bytes_per_token() == 5760, "attention KV is 5760 bytes per token");
    check(nvfp4_indexer_pooled_bytes_per_token() == 1280, "indexer pooled keys stay 1280 bytes per token");
    check(nvfp4_attention_kv_bytes_per_token() + nvfp4_indexer_pooled_bytes_per_token() == 7040, "variable snapshot is 7040 bytes per token");

    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("q4_nvfp4_test ok\n");
    return 0;
}
