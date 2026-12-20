// tests/q4lite/q4_edp_format_test.cpp - the EDP blob layout, no GPU. The same bytes are checked from Python in terminal/serve/test_edp.py.
#include "strata/q4lite/q4_edp_format.hpp"
#include "strata/q4lite/q4_nvfp4.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::q4lite;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++g_fail; }
}

// The bit loop is the old edp_crc32. It stays in the test so a faster implementation has to return the same value.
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
    check(edp_crc32(nullptr, 0) == 0u, "crc32 of empty");
    const uint8_t one[] = {'a'};
    check(edp_crc32(one, 1) == 0xE8B7BE43u, "crc32 of a");
    check(edp_crc32(known, 7) == 0x5003699Fu, "crc32 of 7 bytes");
    check(edp_crc32(known, 8) == 0x9AE0DAAFu, "crc32 of 8 bytes");
    std::vector<uint8_t> wide(10000);
    for (size_t i = 0; i < wide.size(); ++i) wide[i] = static_cast<uint8_t>(i & 255);
    check(edp_crc32(wide.data(), wide.size()) == 0xD1FFC4FCu, "crc32 of 10000 bytes");
    check(edp_crc32(wide.data(), wide.size()) == crc_bits(wide.data(), wide.size()), "fast crc matches the bit loop");
    for (size_t n = 0; n <= 64; ++n) {
        if (edp_crc32(wide.data(), n) != crc_bits(wide.data(), n)) {
            check(false, "fast crc mismatches the bit loop below 64 bytes");
            break;
        }
    }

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

    size_t body = 0, end = 0;
    std::vector<uint8_t> bad = blob;
    bad[20] ^= 0x1;
    check(!edp_walk(bad.data(), bad.size(), info, [](uint16_t, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&) { return true; }, err), "bad crc rejected");
    check(err.find("CRC") != std::string::npos, "crc error text");
    // The trailer alone is wrong. A second pass can skip the CRC after the first pass accepted these bytes.
    std::vector<uint8_t> torn = blob;
    torn.back() ^= 0xff;
    check(!edp_open(torn.data(), torn.size(), info, body, end, err), "torn trailer rejected");
    check(edp_open(torn.data(), torn.size(), info, body, end, err, false), "open can skip a crc the caller already checked");
    int skipped = 0;
    check(edp_walk(torn.data(), torn.size(), info, [&](uint16_t, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&) {
        ++skipped;
        return true;
    }, err, false), "walk can skip a crc the caller already checked");
    check(skipped == 1 && info.pos == 4, "skipped crc still reads the section");
    std::vector<uint8_t> smashed = torn;
    smashed[0] = 'X';
    check(!edp_walk(smashed.data(), smashed.size(), info, [](uint16_t, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&) { return true; }, err, false), "bad magic still rejected");
    size_t body_ok = 0, end_ok = 0;
    check(edp_open(blob.data(), blob.size(), info, body_ok, end_ok, err), "open checks the crc once");
    check(edp_walk(blob.data(), blob.size(), info, [](uint16_t, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&) { return true; }, err, false), "import's second pass does not read the crc again");

    check(!edp_open(blob.data(), 10, info, body, end, err), "short blob rejected");

    std::vector<uint8_t> other = blob;
    other[8] = 'X';
    const uint32_t crc = edp_crc32(other.data(), other.size() - 4);
    edp_store_u32(other.data() + other.size() - 4, crc);
    check(!edp_walk(other.data(), other.size(), info, [](uint16_t, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&) { return true; }, err), "other model rejected");

    // Optional drafter records. A blob that does not carry them is the fixture above (version stays 1).
    check(kEdpVersion == 1 && kEdpMtpPrime == 12 && kEdpMtpKv == 13 && kEdpMtpIx == 14 && kEdpDf2Kv == 15 && kEdpDf2Meta == 16, "drafter kind numbers");
    EdpMtpPrime prime;
    prime.k = 2;
    prime.live = 6;
    prime.dr[0] = 11;
    prime.dr[1] = 12;
    prime.conf[0] = 1.0f;
    prime.conf[1] = 0.5f;
    uint8_t raw[kEdpMtpPrimeBytes];
    edp_store_prime(raw, prime);
    EdpMtpPrime back;
    check(edp_load_prime(raw, kEdpMtpPrimeBytes, back, err) && back.k == 2 && back.live == 6 && back.dr[0] == 11 && back.dr[1] == 12, "mtp prime round trip");
    check(back.conf[1] > 0.49f && back.conf[1] < 0.51f, "mtp prime confidence");
    check(!edp_load_prime(raw, 4, back, err), "short prime rejected");
    prime.k = 0;
    edp_store_prime(raw, prime);
    check(!edp_load_prime(raw, kEdpMtpPrimeBytes, back, err), "prime K of 0 rejected");

    const int64_t tags[2] = {0x100000001LL, -1};
    uint8_t meta[12 + 16];
    check(edp_df2_meta_bytes(2) == sizeof meta, "df2 meta size");
    edp_store_df2_meta(meta, 5, 2, 128, 2, 3, tags);
    uint16_t layers = 0, nkv = 0, hd = 0, ring = 0;
    int32_t epoch = 0;
    const int64_t* got_tags = nullptr;
    check(edp_load_df2_meta(meta, sizeof meta, layers, nkv, hd, ring, epoch, got_tags, err), "df2 meta round trip");
    check(layers == 5 && nkv == 2 && hd == 128 && ring == 2 && epoch == 3 && got_tags && got_tags[0] == tags[0] && got_tags[1] == tags[1], "df2 meta fields");
    check(!edp_load_df2_meta(meta, sizeof meta - 1, layers, nkv, hd, ring, epoch, got_tags, err), "short df2 meta rejected");

    std::vector<uint8_t> with_prime;
    edp_begin(with_prime);
    const uint8_t payload[4] = {'a', 'b', 'c', 'd'};
    check(edp_add(with_prime, kEdpGdnS, 3, 0, payload, 4, err), "add target");
    prime.k = 2;
    prime.live = 6;
    edp_store_prime(raw, prime);
    check(edp_add(with_prime, kEdpMtpPrime, kEdpMtpLayer, 0, raw, kEdpMtpPrimeBytes, err), "add prime");
    EdpInfo extra;
    extra.kv_format = 1;
    extra.n_layers = 40;
    extra.pos = 4;
    extra.max_ctx = 8192;
    extra.first_token = 7;
    extra.n_sections = 2;
    extra.gdn_s_bytes = 8;
    extra.gdn_hist_bytes = 4;
    extra.ple_hist_bytes = 4;
    check(edp_finish(with_prime, extra, err), "finish with prime");
    int seen_kinds = 0;
    check(edp_walk(with_prime.data(), with_prime.size(), extra, [&](uint16_t kind, int16_t layer, uint16_t, const uint8_t* p, uint32_t n, std::string& e) {
        if (seen_kinds == 0) check(kind == kEdpGdnS, "target section stays first");
        if (seen_kinds == 1) {
            check(kind == kEdpMtpPrime && layer == kEdpMtpLayer, "prime section");
            EdpMtpPrime loaded;
            check(edp_load_prime(p, n, loaded, e) && loaded.live == 6, "prime inside the blob");
        }
        ++seen_kinds;
        return true;
    }, err), "walk blob with prime");
    check(seen_kinds == 2 && extra.n_sections == 2 && edp_load_u16(with_prime.data() + 4) == 1, "optional section keeps version 1");
    check(blob.size() + 12 + kEdpMtpPrimeBytes == with_prime.size(), "prime is only an extra section");

    std::vector<uint8_t> nv;
    edp_begin(nv);
    const uint8_t codes[4] = {0x21, 0x43, 0x65, 0x87};
    const float gs[2] = {1.f, 1.f};
    uint8_t gs_bytes[8];
    std::memcpy(gs_bytes, gs, 8);
    check(edp_add(nv, kEdpAttnKv, 3, 0, codes, 4, err), "add nvfp4 codes");
    check(edp_add(nv, kEdpNvfp4Gs, 3, 0, gs_bytes, kNvfp4GlobalScaleBytes, err), "add nvfp4 scales");
    EdpInfo nvinfo;
    nvinfo.kv_format = 7;
    nvinfo.n_layers = 40;
    nvinfo.pos = 1;
    nvinfo.max_ctx = 8192;
    nvinfo.n_sections = 2;
    check(edp_finish(nv, nvinfo, err), "finish nvfp4");
    check(edp_load_u16(nv.data() + 4) == 1, "nvfp4 keeps version 1");
    check(edp_load_u32(nv.data() + 16) == 7u, "header kv_format is nvfp4");
    int nv_kinds = 0;
    check(edp_walk(nv.data(), nv.size(), nvinfo, [&](uint16_t kind, int16_t layer, uint16_t aux, const uint8_t* p, uint32_t n, std::string&) {
        if (nv_kinds == 0) check(kind == kEdpAttnKv && layer == 3 && aux == 0 && n == 4 && p[0] == 0x21, "nvfp4 pool section");
        if (nv_kinds == 1) {
            float got[2];
            std::memcpy(got, p, 8);
            check(kind == kEdpNvfp4Gs && n == 8 && got[0] == 1.f && got[1] == 1.f, "nvfp4 global scale section");
        }
        ++nv_kinds;
        return true;
    }, err), "walk nvfp4 blob");
    check(nv_kinds == 2, "nvfp4 blob has both sections");
    int int8_gs = 0;
    check(edp_walk(blob.data(), blob.size(), extra, [&](uint16_t kind, int16_t, uint16_t, const uint8_t*, uint32_t, std::string&) {
        if (kind == kEdpNvfp4Gs) ++int8_gs;
        return true;
    }, err, false), "int8 fixture still opens");
    check(int8_gs == 0 && edp_load_u32(blob.data() + 16) == 1u, "an int8 snapshot has no nvfp4 section");

    if (g_fail) { std::fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    std::printf("q4_edp_format_test ok\n");
    return 0;
}
