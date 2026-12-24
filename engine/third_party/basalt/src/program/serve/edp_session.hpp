// src/program/serve/edp_session.hpp - DeepSeek-V4.1 EDP serve loop (--edp-role prefill|decode).
// Prefill may set --edp-prefill-batch N (2..16) for EBATCH of several prompts.
// Decode may set --edp-decode-batch N (2..64) for several imported snapshots. N>1 is a continuous
// decode pump: EDP_PULL / EDP_ARM / BGEN / BSTOP between decode_batch windows, BT / BDONE per slot.
// --spec defaults to 0. The same --spec N (>=2) on both roles ships DSpark rings. Decode batch may
// be up to 64; DSpark drafts in groups of kDsparkMaxBatchSlots (8).
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"

namespace basalt::program::serve {

/// Opt-in prefill/decode split for DeepSeek-V4.1. Speaks the same line protocol as Strata Qwen4 EDP
/// (GEN with edp_push=, EDP_PULL / EDP_ARM / EDP_KV / T / DONE / READY) so terminal/serve/edp_router.py works.
/// Returns the process exit code. Default --serve (edp_role 0) does not call this.
int run_edp_session(CommonOptions& o, basalt::model::Started& started);

}  // namespace basalt::program::serve
