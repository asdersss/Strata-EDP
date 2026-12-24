// src/models/deepseek41/prefill_pack.hpp - which waiting prompts share one packed prefill.
// Host only: a CPU test drives the same rules the engine and the router use.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

/// Tokens one packed prompt-body pass may hold. A home chunk (8192) is the size a long
/// prompt already plans beside a full expert tier; packing more would size the workspaces
/// past that plan and the prefill cards already sit near the device limit.
constexpr int kPackTokenBudget = 8192;
/// Prompts one packed pass may hold. Matches --edp-prefill-batch.
constexpr int kPackRequestCap = 16;

/// Body tokens of a prompt: every token but the last, which the first-token window feeds.
inline int body_tokens(int prompt_tokens) {
    return prompt_tokens > 0 ? prompt_tokens - 1 : 0;
}

/// How many of `n` waiting prompts, in arrival order, fit in one packed pass.
/// `cap` <= 1 keeps the serial path: the first prompt alone, or none.
/// A prompt whose body is longer than `token_budget` still runs, alone, so a long
/// prompt is never refused for the budget. Cancelled prompts (`cancel[i]`) are skipped
/// and do not consume the budget; `out` receives the indices that run.
inline int pack_group(const int* prompt_tokens, const uint8_t* cancel, int n, int cap, int token_budget,
                      int* out, int out_cap) {
    if (!prompt_tokens || n < 1 || !out || out_cap < 1) return 0;
    if (cap <= 1) {
        for (int i = 0; i < n; ++i) {
            if (cancel && cancel[i]) continue;
            out[0] = i;
            return 1;
        }
        return 0;
    }
    const int budget = token_budget > 0 ? token_budget : kPackTokenBudget;
    int taken = 0;
    int tokens = 0;
    for (int i = 0; i < n && taken < cap && taken < out_cap; ++i) {
        if (cancel && cancel[i]) continue;
        const int body = std::max(1, body_tokens(prompt_tokens[i]));
        if (taken > 0 && tokens + body > budget) break;
        out[taken++] = i;
        tokens += body;
        if (body > budget) break;   // the long prompt runs alone
    }
    return taken;
}

/// Split `n` prompts into packed groups. Off or 1 yields one prompt per group.
inline std::vector<std::vector<int>> pack_groups(const std::vector<int>& prompt_tokens, int cap, int token_budget,
                                                 const std::vector<uint8_t>& cancel = {}) {
    std::vector<std::vector<int>> groups;
    const int n = (int) prompt_tokens.size();
    std::vector<uint8_t> done((size_t) n, 0);
    std::vector<int> idx((size_t) std::max(1, cap), 0);
    while (true) {
        std::vector<int> remain_tok;
        std::vector<uint8_t> remain_cancel;
        std::vector<int> remain_at;
        for (int i = 0; i < n; ++i) {
            if (done[(size_t) i]) continue;
            remain_tok.push_back(prompt_tokens[(size_t) i]);
            remain_cancel.push_back(i < (int) cancel.size() ? cancel[(size_t) i] : 0);
            remain_at.push_back(i);
        }
        if (remain_tok.empty()) break;
        const int got = pack_group(remain_tok.data(), remain_cancel.data(), (int) remain_tok.size(), cap, token_budget,
                                   idx.data(), (int) idx.size());
        if (got < 1) {
            // every remaining prompt was cancelled
            break;
        }
        std::vector<int> group;
        group.reserve((size_t) got);
        for (int k = 0; k < got; ++k) {
            const int at = remain_at[(size_t) idx[(size_t) k]];
            done[(size_t) at] = 1;
            group.push_back(at);
        }
        // cancelled prompts before the next live one are finished too
        for (int i = 0; i < n; ++i) {
            if (!done[(size_t) i] && i < (int) cancel.size() && cancel[(size_t) i]) done[(size_t) i] = 1;
        }
        groups.push_back(std::move(group));
        if (cap <= 1) {
            // serial: one live prompt per group; cancelled already marked
            continue;
        }
    }
    return groups;
}

}  // namespace basalt::models::deepseek41::prefillp
