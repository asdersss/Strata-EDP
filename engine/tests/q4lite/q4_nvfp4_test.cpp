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
