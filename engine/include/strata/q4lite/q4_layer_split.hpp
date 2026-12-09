// include/strata/q4lite/q4_layer_split.hpp - opt-in two-card prefill for strata-q4-lite.
//
// No GPU. `--layer-split A,B` or `--layer-split A,B:CUT` names two devices and the first layer of the
// second card. CUT omitted means half the model (the caller fills that in once it knows the layer count).
// The flag is off unless this text is present. One device, or the same device twice, is refused.
#pragma once

#include <cstdlib>
#include <string>

namespace strata::q4lite {

struct LayerSplit {
    bool on = false;
    int dev0 = 0;   // earlier layers
    int dev1 = 0;   // later layers, the public engine (logits, MTP, DFlash2, the blob)
    int cut = -1;   // first layer of dev1; -1 until the caller picks half the model
};

inline bool parse_layer_split(const std::string& text, LayerSplit& out, std::string& err) {
    out = LayerSplit{};
    if (text.empty()) {
        err = "--layer-split needs two devices, for example 0,1 or 0,1:20";
        return false;
    }
    const size_t colon = text.find(':');
    const std::string gpus = colon == std::string::npos ? text : text.substr(0, colon);
    const size_t comma = gpus.find(',');
    if (comma == std::string::npos || gpus.find(',', comma + 1) != std::string::npos) {
        err = "--layer-split needs two devices, for example 0,1 or 0,1:20";
        return false;
    }
    auto num = [](const std::string& s, int& v) {
        if (s.empty()) return false;
        char* end = nullptr;
        const long x = std::strtol(s.c_str(), &end, 10);
        if (end == s.c_str() || (end && *end) || x < 0 || x > 64) return false;
        v = static_cast<int>(x);
        return true;
    };
    int a = 0, b = 0;
    if (!num(gpus.substr(0, comma), a) || !num(gpus.substr(comma + 1), b)) {
        err = "--layer-split devices must be non-negative integers";
        return false;
    }
    if (a == b) {
        err = "--layer-split needs two different devices";
        return false;
    }
    int cut = -1;
    if (colon != std::string::npos) {
        if (!num(text.substr(colon + 1), cut) || cut < 1) {
            err = "--layer-split CUT is the first layer of the second card and must be at least 1";
            return false;
        }
    }
    out.on = true;
    out.dev0 = a;
    out.dev1 = b;
    out.cut = cut;
    return true;
}

}  // namespace strata::q4lite
