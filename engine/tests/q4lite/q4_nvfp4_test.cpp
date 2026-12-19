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
        check(nvfp4_e4m3_to_f32(code) == ref, "bit E4M3 decode matches the arithmetic decode");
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
