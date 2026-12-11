// tests/q4lite/q4_layer_split_test.cpp - the layer-split flag and the order of a gathered EDP blob. No GPU.
#include "strata/q4lite/q4_edp_format.hpp"
#include "strata/q4lite/q4_layer_split.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::q4lite;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++g_fail;
    }
}

static EdpSpan span(int layer, uint16_t kind) {
    EdpSpan s;
    s.kind = kind;
    s.layer = static_cast<int16_t>(layer);
    s.bytes = 4;
    return s;
}

int main() {
    std::string err;
    LayerSplit sp;
    check(parse_layer_split("0,1", sp, err) && sp.on && sp.dev0 == 0 && sp.dev1 == 1 && sp.cut < 0, "parse 0,1");
    check(parse_layer_split("0,1:20", sp, err) && sp.dev0 == 0 && sp.dev1 == 1 && sp.cut == 20, "parse 0,1:20");
    check(parse_layer_split("1,0:20", sp, err) && sp.dev0 == 1 && sp.dev1 == 0 && sp.cut == 20, "parse swapped cards");
    check(!parse_layer_split("0", sp, err) && !sp.on, "refuse one device");
    check(!parse_layer_split("0,1,2", sp, err), "refuse three devices");
    check(!parse_layer_split("0,0", sp, err), "refuse the same device twice");
    check(!parse_layer_split("0,1:0", sp, err), "refuse cut 0");
    check(!parse_layer_split("0,1:-1", sp, err), "refuse a negative cut");
    check(!parse_layer_split("", sp, err), "refuse an empty flag");
    check(!parse_layer_split("a,b", sp, err), "refuse words");

    std::vector<EdpSpan> early, late, joined;
    for (int il = 0; il < 20; ++il) {
        early.push_back(span(il, kEdpGdnS));
        early.push_back(span(il, kEdpGdnHist));
    }
    for (int il = 20; il < 40; ++il) {
        late.push_back(span(il, il % 4 == 3 ? kEdpAttnKv : kEdpGdnS));
        if (il % 4 == 3) late.push_back(span(il, kEdpAttnKv));
    }
    check(edp_join_spans(early, late, joined, err), "join 0..19 then 20..39");
    check(joined.size() == early.size() + late.size(), "join keeps every span");
    bool ordered = !joined.empty() && joined.front().layer == 0 && joined.back().layer == 39;
    int prev = -1;
    for (const EdpSpan& s : joined) {
        if (s.layer < prev) ordered = false;
        prev = s.layer;
    }
    check(ordered, "joined layers do not go backwards");
    check(!edp_join_spans(late, early, joined, err), "refuse a swapped stage");
    early.push_back(span(20, kEdpGdnS));
    check(!edp_join_spans(early, late, joined, err), "refuse a shared layer");
    early.pop_back();
    late.insert(late.begin(), span(19, kEdpGdnS));
    check(!edp_join_spans(early, late, joined, err), "refuse a layer that is not strictly later");

    if (g_fail) {
        std::fprintf(stderr, "%d failed\n", g_fail);
        return 1;
    }
    std::printf("q4_layer_split_test: ok\n");
    return 0;
}
