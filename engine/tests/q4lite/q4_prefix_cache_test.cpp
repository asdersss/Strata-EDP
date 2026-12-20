// tests/q4lite/q4_prefix_cache_test.cpp - checkpoint selection, longest prefix, fingerprint fallback. No GPU.
#include "strata/q4lite/q4_prefix_cache.hpp"

#include <cstdio>
#include <vector>

using namespace strata::q4lite;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); ++g_fail; }
}

static PrefixSession make_session() {
    PrefixSession s;
    s.enabled = true;
    s.n_slots = 3;
    s.fp.kv_format = 1;
    s.fp.n_layers = 40;
    s.fp.vocab = 248320;
    s.fp.hidden = 2048;
    return s;
}

int main() {
    const size_t one = prefix_running_bytes_q4lite();
    check(prefix_gdn_s_bytes() == 2097152, "GDN S is 2 MiB per layer");
    check(prefix_gdn_hist_bytes() == 98304, "GDN conv history is 96 KiB per layer");
    check(prefix_ple_hist_bytes() == 294912, "PLE history is 288 KiB");
    check(one == 66179120, "one Qwen4-35B-A3B checkpoint is 66,179,120 bytes");
    check(one * 3 == 198537360, "three checkpoints are 198,537,360 bytes");

    std::vector<int> sys(64), turn2(80), other(40), same;
    for (int i = 0; i < 64; ++i) sys[i] = 1000 + i;
    turn2 = sys;
    for (int i = 0; i < 16; ++i) turn2.push_back(2000 + i);
    for (int i = 0; i < 40; ++i) other[i] = 9;
    same = sys;

    PrefixSession s = make_session();
    s.resident = sys;
    const int slot0 = s.slot_for_save(64);
    check(slot0 == 0, "first boundary pins slot 0");
    s.note_save(0, 64, sys.data(), 64);

    // Strict extension of the live tokens: existing RESUME, no checkpoint restore.
    PrefixHit live = prefix_select(s, turn2.data(), static_cast<int>(turn2.size()), 64, 64, false, true);
    check(live.kind == PrefixHitKind::Live && live.pos == 64, "live strict extension resumes at 64");

    // Same prompt again: live length equals the prompt, so resume from a checkpoint strictly below L.
    s.resident = sys;
    const int slot_mid = s.slot_for_save(48);
    check(slot_mid == 1, "second boundary rolls to slot 1");
    s.note_save(1, 48, sys.data(), 64);
    PrefixHit again = prefix_select(s, same.data(), static_cast<int>(same.size()), 64, 64, false, true);
    check(again.kind == PrefixHitKind::Checkpoint && again.pos == 48 && again.slot == 1, "same prompt resumes at the last checkpoint below L");

    // Shared system prompt, different suffix: longest matching checkpoint.
    std::vector<int> shared = sys;
    shared.push_back(7);
    s.resident = turn2;   // live tokens diverged after the first prompt
    s.drop_after(64);
    PrefixHit share = prefix_select(s, shared.data(), static_cast<int>(shared.size()), 80, 80, false, true);
    check(share.kind == PrefixHitKind::Checkpoint && share.pos == 64, "shared system prompt resumes at the pinned checkpoint");

    // Unrelated prompt: cold.
    PrefixHit miss = prefix_select(s, other.data(), static_cast<int>(other.size()), 80, 80, false, true);
    check(miss.kind == PrefixHitKind::Cold && miss.pos == 0, "unrelated prompt is cold");

    // Hash collision is not enough: exact token ids must match.
    PrefixSession bad = make_session();
    bad.resident = sys;
    bad.note_save(0, 64, sys.data(), 64);
    bad.ckpt[0].tokens[10] ^= 1;
    PrefixHit torn = prefix_select(bad, sys.data(), 64, 64, 64, false, true);
    check(torn.kind == PrefixHitKind::Cold, "token-id mismatch falls back to cold");

    // Fingerprint mismatch: cold. Same length as the live tokens, so this is not a live extension.
    PrefixSession kv = make_session();
    kv.resident = sys;
    kv.note_save(0, 48, sys.data(), 64);
    kv.ckpt[0].fp.kv_format = 0;
    PrefixHit fp = prefix_select(kv, sys.data(), 64, 64, 64, false, true);
    check(fp.kind == PrefixHitKind::Cold, "KV format mismatch falls back to cold");

    // --kv nvfp4 is format 7. A checkpoint saved under that format resumes; a different format does not.
    PrefixSession nv = make_session();
    nv.fp.kv_format = 7;
    nv.resident = sys;
    nv.note_save(0, 48, sys.data(), 64);
    PrefixHit nv_hit = prefix_select(nv, sys.data(), 64, 64, 64, false, true);
    check(nv_hit.kind == PrefixHitKind::Checkpoint && nv_hit.pos == 48, "nvfp4 checkpoint resumes when the KV format matches");
    nv.fp.kv_format = 1;
    PrefixHit nv_miss = prefix_select(nv, sys.data(), 64, 64, 64, false, true);
    check(nv_miss.kind == PrefixHitKind::Cold, "an nvfp4 checkpoint does not resume under another --kv");

    // resume=0 / force_cold always reads from the start.
    PrefixHit cold = prefix_select(s, turn2.data(), static_cast<int>(turn2.size()), 64, 64, true, true);
    check(cold.kind == PrefixHitKind::Cold && cold.pos == 0, "force_cold ignores live state and checkpoints");

    // Checkpoints off: only a live strict extension may resume.
    PrefixHit no_ck = prefix_select(s, same.data(), static_cast<int>(same.size()), 64, 64, false, false);
    check(no_ck.kind == PrefixHitKind::Cold, "checkpoints off: the same prompt is cold");
    PrefixHit still_live = prefix_select(s, turn2.data(), static_cast<int>(turn2.size()), 64, 64, false, false);
    check(still_live.kind == PrefixHitKind::Live && still_live.pos == 64, "checkpoints off: a strict extension still resumes");

    // Rolling slots keep the pinned first boundary.
    PrefixSession roll = make_session();
    std::vector<int> a(10, 1), b(20, 1), c(30, 1), d(40, 1);
    roll.resident = d;
    roll.note_save(roll.slot_for_save(10), 10, d.data(), 40);
    roll.note_save(roll.slot_for_save(20), 20, d.data(), 40);
    roll.note_save(roll.slot_for_save(30), 30, d.data(), 40);
    check(roll.ckpt[0].pos == 10 && roll.ckpt[0].pinned, "slot 0 stays at the first boundary");
    roll.note_save(roll.slot_for_save(40), 40, d.data(), 40);
    check(roll.ckpt[0].pos == 10, "a fourth boundary does not evict the pinned slot");
    check((roll.ckpt[1].pos == 40 || roll.ckpt[2].pos == 40), "the newest boundary occupies a rolling slot");
    check(roll.ckpt[1].pos != 20 || roll.ckpt[2].pos != 20, "the oldest rolling slot was replaced");

    if (g_fail) {
        std::fprintf(stderr, "%d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("q4_prefix_cache_test: ok (checkpoint %zu bytes, x3 %zu bytes)\n", one, one * 3);
    return 0;
}
