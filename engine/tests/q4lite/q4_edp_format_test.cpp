// tests/q4lite/q4_edp_format_test.cpp - the EDP blob layout, no GPU. The same bytes are checked from Python in terminal/serve/test_edp.py.
#include "strata/q4lite/q4_edp_format.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::q4lite;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++g_fail; }
}

static std::vector<uint8_t> fixture(std::string& err) {
    std::vector<uint8_t> buf;
    edp_begin(buf);
    const uint8_t payload[4] = {'a', 'b', 'c', 'd'};
    check(edp_add(buf, kEdpGdnS, 3, 0, payload, 4, err), "add");
    EdpInfo info;
    info.flags = 0;
    info.kv_format = 1;
    info.n_layers = 40;
    info.pos = 4;
    info.max_ctx = 8192;
    info.first_token = 7;
    info.ple0 = 1;
    info.ple1 = 2;
    info.n_sections = 1;
    info.gdn_s_bytes = 8;
    info.gdn_hist_bytes = 4;
    info.ple_hist_bytes = 4;
    check(edp_finish(buf, info, err), "finish");
    return buf;
}

int main(int argc, char** argv) {
    std::string err;
    if (argc > 1 && std::strcmp(argv[1], "--dump") == 0) {
        const std::vector<uint8_t> blob = fixture(err);
        if (!err.empty() || g_fail) return 1;
        std::fwrite(blob.data(), 1, blob.size(), stdout);
        return 0;
    }
    const uint8_t known[] = {'1', '2', '3', '4', '5', '6', '7', '8', '9'};
    check(edp_crc32(known, 9) == 0xCBF43926u, "crc32 of 123456789");

    const std::vector<uint8_t> blob = fixture(err);
    check(err.empty(), "fixture error");
    check(blob.size() > 64, "fixture size");
    check(std::memcmp(blob.data(), "EDP1", 4) == 0, "magic");
    check(edp_load_u16(blob.data() + 4) == 1, "version");
    check(edp_load_u16(blob.data() + 6) == 64, "header bytes");
    check(std::memcmp(blob.data() + 8, "Q4A3", 4) == 0, "model");
    check(edp_load_u32(blob.data() + 16) == 1, "kv format");
    check(edp_load_u32(blob.data() + 24) == 4, "pos");
    check(edp_load_i32(blob.data() + 32) == 7, "first token");

    EdpInfo info;
    int sections = 0;
    check(edp_walk(blob.data(), blob.size(), info, [&](uint16_t kind, int16_t layer, uint16_t aux, const uint8_t* p, uint32_t n, std::string&) {
        ++sections;
        check(kind == kEdpGdnS && layer == 3 && aux == 0 && n == 4, "section fields");
        check(p && std::memcmp(p, "abcd", 4) == 0, "payload");
        return true;
    }, err), "walk");
    check(sections == 1 && info.pos == 4 && info.first_token == 7 && info.n_layers == 40, "walk header");
    check(info.ple0 == 1 && info.ple1 == 2 && info.gdn_s_bytes == 8, "ple and gdn sizes");

    std::vector<uint8_t> bad = blob;
    bad[20] ^= 0x1;
    check(!edp_walk(bad.data(), bad.size(), info, [](uint16_t, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&) { return true; }, err), "bad crc rejected");
    check(err.find("CRC") != std::string::npos, "crc error text");

    size_t body = 0, end = 0;
    check(!edp_open(blob.data(), 10, info, body, end, err), "short blob rejected");

    std::vector<uint8_t> other = blob;
    other[8] = 'X';
    const uint32_t crc = edp_crc32(other.data(), other.size() - 4);
    edp_store_u32(other.data() + other.size() - 4, crc);
    check(!edp_walk(other.data(), other.size(), info, [](uint16_t, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&) { return true; }, err), "other model rejected");

    if (g_fail) { std::fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    std::printf("q4_edp_format_test ok\n");
    return 0;
}
