// engine/dsv41/edp_format_crc_test.cpp - DS41 EDP CRC values and open(check_crc). No GPU.
//
// Build (from the repo root):
//   g++ -std=c++17 -O2 -Wall -Wextra -I engine/third_party/basalt/include
//       engine/dsv41/edp_format_crc_test.cpp -o /tmp/ds41_edp_format_crc_test
//   /tmp/ds41_edp_format_crc_test
#include "basalt/program/edp_format.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::program::edp;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

// Bit-by-bit IEEE CRC-32. The production path uses slicing-by-8; both must match.
static uint32_t crc_bits(const uint8_t* p, size_t n) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return c ^ 0xFFFFFFFFu;
}

static std::vector<uint8_t> fixture(std::string& err) {
    std::vector<uint8_t> buf;
    begin(buf);
    const uint8_t payload[4] = {'a', 'b', 'c', 'd'};
    check(add(buf, kRunning, kRunningLayer, 0, payload, 4, err), "add");
    Info info;
    info.kv_format = 1;
    info.n_layers = 40;
    info.pos = 4;
    info.max_ctx = 8192;
    info.first_token = 7;
    info.n_sections = 1;
    info.running_bytes = 4;
    info.kv_layers = 0;
    check(finish(buf, info, err), "finish");
    return buf;
}

int main() {
    std::string err;
    const uint8_t known[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    check(crc32(known, 9) == 0xCBF43926u, "crc32 of 123456789");
    check(crc32(nullptr, 0) == 0u, "crc32 of empty");
    const uint8_t one[] = {'a'};
    check(crc32(one, 1) == 0xE8B7BE43u, "crc32 of a");
    check(crc32(known, 7) == 0x5003699Fu, "crc32 of 7 bytes");
    check(crc32(known, 8) == 0x9AE0DAAFu, "crc32 of 8 bytes");
    std::vector<uint8_t> wide(10000);
    for (size_t i = 0; i < wide.size(); ++i) wide[i] = static_cast<uint8_t>(i & 255);
    check(crc32(wide.data(), wide.size()) == 0xD1FFC4FCu, "crc32 of 10000 bytes");
    check(crc32(wide.data(), wide.size()) == crc_bits(wide.data(), wide.size()), "fast crc matches the bit loop");
    for (size_t n = 0; n <= 64; ++n) {
        if (crc32(wide.data(), n) != crc_bits(wide.data(), n)) {
            check(false, "fast crc mismatches the bit loop below 64 bytes");
            break;
        }
    }

    const std::vector<uint8_t> blob = fixture(err);
    check(err.empty(), "fixture error");
    check(std::memcmp(blob.data() + 8, "DS41", 4) == 0, "model tag DS41");

    Info info;
    std::vector<Section> sections;
    check(open(blob.data(), blob.size(), info, sections, err), "open checks the crc once");
    check(sections.size() == 1 && info.first_token == 7 && info.pos == 4, "open header");

    std::vector<uint8_t> torn = blob;
    torn.back() ^= 0xff;
    check(!open(torn.data(), torn.size(), info, sections, err), "torn trailer rejected");
    check(err.find("CRC") != std::string::npos, "crc error text");
    check(open(torn.data(), torn.size(), info, sections, err, false), "open can skip a crc the caller already checked");
    check(sections.size() == 1 && info.pos == 4, "skipped crc still reads the section");

    {
        std::vector<uint8_t> rings;
        begin(rings);
        const uint8_t running[4] = {'r', 'u', 'n', 'n'};
        check(add(rings, kRunning, kRunningLayer, 0, running, 4, err), "add running");
        std::vector<uint8_t> meta(dspark_meta_bytes(kDsparkWindowSlots), 0);
        store_u16(meta.data(), 3);
        store_u16(meta.data() + 4, kDsparkStages);
        store_u16(meta.data() + 6, kDsparkWindowSlots);
        store_u16(meta.data() + 8, kDsparkLatent);
        store_u32(meta.data() + 16, kDsparkWindowSlots);
        check(add(rings, kDsparkMeta, kDsparkMetaLayer, 0, meta.data(), static_cast<uint32_t>(meta.size()), err),
              "add dspark meta");
        std::vector<uint8_t> ring(kDsparkRingBytes, 7);
        for (uint16_t stage = 0; stage < kDsparkStages; ++stage) {
            check(add(rings, kDsparkRing, static_cast<int16_t>(stage), 0, ring.data(), kDsparkRingBytes, err),
                  "add dspark ring");
        }
        Info rinfo;
        rinfo.kv_format = 1;
        rinfo.n_layers = 40;
        rinfo.pos = 4;
        rinfo.max_ctx = 8192;
        rinfo.first_token = 7;
        rinfo.n_sections = 5;
        rinfo.running_bytes = 4;
        rinfo.kv_layers = 0;
        check(finish(rings, rinfo, err), "finish dspark blob");
        Info opened;
        std::vector<Section> got;
        check(open(rings.data(), rings.size(), opened, got, err), "open dspark blob");
        check(got.size() == 5 && got[1].kind == kDsparkMeta && got[2].kind == kDsparkRing, "dspark kinds survive open");
        check(got[2].nbytes == kDsparkRingBytes && got[4].layer == 2, "dspark ring sizes");
    }

    // Microbench on this CPU: show the fast path is already slicing-by-8, not a bit loop.
    std::vector<uint8_t> big(4u << 20);  // 4 MiB
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>(i & 255);
    const auto t0 = std::chrono::steady_clock::now();
    volatile uint32_t sink = 0;
    for (int i = 0; i < 8; ++i) sink = crc32(big.data(), big.size());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double mb_s = (8.0 * big.size() / (1024.0 * 1024.0)) / (ms / 1000.0);
    std::printf("ds41_edp_format_crc_test: 4 MiB x8 crc %.1f MB/s (value %08x)\n", mb_s, sink);
    check(mb_s > 200.0, "fast crc is well above a bit-loop rate on this CPU");

    if (g_fail) {
        std::fprintf(stderr, "ds41_edp_format_crc_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("ds41_edp_format_crc_test ok\n");
    return 0;
}
