// src/models/deepseek41/prefill.hpp - batched prompt processing for DeepSeek-V4.1: a chunk of tokens per layer call.
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class DsModel;
class LayerOps;

class Prefill {
public:
    virtual ~Prefill() = default;
    /// Optional: queued at the start of each layer with its streams [T][4][n_embd], on the chunk's stream.
    std::function<void(int layer, const float* x, int T, void* stream)> layer_tap;
    /// Optional: a chunk of T tokens at pos0 has run; false with `err` fails the read.
    std::function<bool(int T, int64_t pos0, std::string& err)> chunk_done;
    /// Runs tokens[0..n) at positions pos0.. through the layers, chunk by chunk, leaving the layer state exactly as
    /// n single-token steps would for what any token from the read's stop on reads. `rows_after`: positions between these
    /// tokens and the stop (-1 unknown): rows further from it than the layers past the first ratio-1 layer can see stop at
    /// that layer's compressor. `hist` is the session's token history (extended here).
    virtual bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
                     std::string& err, const model::PrefillCallbacks& callbacks,
                     const int32_t* next_tokens = nullptr, int next_n = 0) = 0;
    /// The last run left rows short of the last layers.
    virtual bool left_rows() const = 0;
    /// One sequence of a packed prompt-body pass. `ops` is that sequence's layer state (its KV and
    /// caches). Tokens are the body only. `hist` is that session's token history.
    struct PackSeq {
        LayerOps* ops[2] = {nullptr, nullptr};
        const int32_t* tokens = nullptr;
        int n = 0;
        std::vector<int32_t>* hist = nullptr;
    };
    /// Optional: layer `layer` of packed sequence `seq` has produced its stream rows.
    std::function<void(int layer, int seq, const float* x, int T, void* stream)> pack_layer_tap;
    /// Optional: packed sequence `seq` finished a chunk of `T` tokens at `pos0`.
    std::function<bool(int seq, int T, int64_t pos0, std::string& err)> pack_chunk_done;
    /// Several prompt bodies through the layers together. Engram and attention stay inside each
    /// sequence; the FFN, the router and the norms run once over the packed rows. `nseq` 1 is `run`.
    /// The default walks the sequences one after another.
    virtual bool run_packed(PackSeq* seqs, int nseq, std::string& err) {
        for (int i = 0; i < nseq; ++i) {
            model::PrefillCallbacks cb;
            if (!seqs[i].hist || !run(seqs[i].tokens, seqs[i].n, 0, 0, *seqs[i].hist, err, cb)) return false;
        }
        return true;
    }
    /// The same for n rows of input embeddings [n][n_embd] (an encoded picture) in place of token embeddings. The
    /// rows take the image router bias and no Engram; they enter `hist` as -1 (a dead id for the n-gram hash).
    virtual bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                                const model::PrefillCallbacks& callbacks) = 0;
    /// Drains and discards any prefetched next-chunk Engram reads (e.g. on prompt end, rewind or history restore).
    virtual void cancel_ahead() {}
    /// Opens temporary split-mode PeerShare helpers borrowing the idle partner GPU when free VRAM permits. Safe to
    /// skip or fail softly: the run proceeds on a single card per half when VRAM is tight.
    virtual void open_split_shares(int total_tokens, bool allow_skip = true) {
        (void) total_tokens;
        (void) allow_skip;
    }
    /// Closes any temporary split-mode PeerShare helpers so decode keeps 100% of VRAM.
    virtual void close_split_shares() {}
};

/// `ops` and `stream` (a cudaStream_t) outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err);

/// With gpu-mode split: the layers below `model.split_at()` run on `ops[0]` and `stream[0]`, the rest on `ops[1]` and
/// `stream[1]` (cudaStream_t); the chunks' state crosses the cut through the object's staging. They outlive the result.
std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err);

}  // namespace basalt::models::deepseek41
