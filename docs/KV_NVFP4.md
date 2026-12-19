# NVFP4 K/V cache (`--kv nvfp4`)

`strata-q4-lite --kv nvfp4` stores the K and V of the 10 full-attention layers as 4-bit floating point. The flag is opt-in. The default stays fp16 in the binary, and the paths that already pass `--kv int8` keep that format and those outputs.

The router takes the same word: `strata edp ... --kv nvfp4`. Prefill and decode must use the same `--kv`. A worker that disagrees with the snapshot prints `edp: --kv does not match the hand-off` and drops the state. A router that was given `--kv` and sees a different format prints `the hand-off --kv does not match the router's --kv`.

## Layout

One block is 16 contiguous values along `head_dim` (256). Each value is an E2M1 nibble. Two nibbles share a byte: the low nibble is the even element, the high nibble is the odd element. Each block has one E4M3 scale (fn, bias 7, no infinity). The NaN code `0x7F` is not written. A value whose magnitude does not fit saturates at 448.

E2M1 magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6. The sign is bit 3 of the nibble. A tie between two magnitudes rounds to the larger one. An E4M3 tie rounds to the smaller magnitude, then to the smaller code.

Decode of one stored value is `e2m1 * e4m3(scale) * global`. `global` is one fp32 per tensor (K and V), per attention layer. A new cache stores 1. Online writes cannot revise a tensor maximum after the tokens are already packed, and one E4M3 scale already covers a block maximum of 448 × 6, so the stored global scale stays 1. A non-positive or non-finite global scale is read as 1.

The pools are token-major, so the first `per_cell * pos` bytes are exactly tokens `[0, pos)`:

| Pool | Shape | Bytes per token |
| --- | --- | --- |
| K codes | `[token][kv_head][head_dim/2]` | 2 × 128 = 256 |
| V codes | same | 256 |
| K scales | `[token][kv_head][head_dim/16]` | 2 × 16 = 32 |
| V scales | same | 32 |

That is 576 bytes per token per attention layer, and **5,760 bytes per token** across the 10 layers. q4_0 is also 5,760 bytes per token. It is a different layout (rotated `block_q4_0`, 18 bytes per 32 values) and a different format id (4, not 7).

Quantize happens when a token is written, in one launch for the whole prefill chunk and in decode. Sixteen lanes take one 16-value block. Four lanes load that block as `float4` values. The block maximum is four `__shfl_xor_sync` steps. The scale and the packed bytes are the same bytes the scalar quantizer writes. Attention dequantizes those nibbles while it scores the selected tokens. The selection is a sparse list, so this path does not use the Blackwell `mma.sync` E2M1 instruction. Hardware `cvt` rounding is not the tie rule of this cache, so the kernel uses a register table for E2M1. E4M3 encode reads the binary32 exponent and mantissa and rounds a tie to the smaller magnitude. That code matches the 256-code reference, including ties.

Decode attention is split-K, the same shape as the int8 decode kernel. One block takes 64 selected cells, one KV head and one query. The grid is `(ceil(cap / 64), kv heads, queries)`, 256 threads. On an sm_120 card the int8 path runs the Daily kernel: two cells scored together, one shuffle tree for the query heads, probabilities stored cell-major, and four value loads in flight. The nvfp4 decode kernel follows that structure. Each lane reads eight E2M1 values as one aligned `uint32`. A value load reads the same word and picks its nibble. E4M3 decode is the exact binary32 bit pattern of the code. A second kernel merges the chunks with the usual log-sum-exp rescale. The partials sit in the attention scratch the int8 path already allocates: per query, `chunks * heads * (256 + 2) + 64` floats. There is no host sync inside the launch, so a decode graph can capture it. A head dim other than 256, or a call with no scratch, uses a one-warp fallback.

A prefill of 8 or more tokens uses a prompt kernel. The q4-lite build compiles the int8 prompt kernel for 16 query heads, and that is the int8 prefill path. The nvfp4 prompt kernel uses one block per query and KV head, 256 threads. Eight warps split the work: four sequence warps take 16 keys of a 64-key stage, and two warps split the 256 head dims. Each warp copies its raw codes and scales into its own shared rows. E2M1 and E4M3 become FP16, the block scale is multiplied in, and `mma.sync` with FP32 accumulation scores the 8 query heads of that KV head. The cache layout is unchanged: no Hadamard rotation, so a snapshot written by the append kernel is read as stored. On an sm_120a build the E2M1 bytes convert with `cvt.rn.f16x2.e2m1x2`. A generic sm_80, sm_90 or sm_120 image uses the same FP16 table. Decode stays on the split-K kernel. A card below sm_75, a HIP build, or a query-head group other than 8 keeps the split-K kernel for prefill as well. The Blackwell GQA-16 prompt kernel stays opt-in (`STRATA_BW_Q4_QSA_TC`) and does not read nvfp4. The single-stream batch graph stays on fp16, int8 and fp8. The split-D prompt kernel has not been measured on a GPU.

`--kv nvfp4` does not run on the paged KV arena. That start fails with `--kv nvfp4 does not run on the paged KV arena`. The Blackwell single-stream batch graph stays on fp16, int8 and fp8. A parallel nvfp4 decode uses the per-slot path.

## What else is in the snapshot

The QSA indexer pooled keys stay fp32. They are one 128-wide vector per 4 tokens per attention layer: **1,280 bytes per token**. The score kernels, the tensor-core scorer, the two-pass scorer, the tree window and the snapshot all read `float`. An fp16 or bf16 pool would be 640 bytes per token and would save 80 MiB at 128k and 640 MiB at 1M, and it would change the dots that pick the top-k. No fp16 pooled path exists today. This change leaves the keys in fp32. The indexer tail, dead key and block position are unchanged.

Variable bytes per token (attention K/V plus indexer pooled keys):

| `--kv` | Attention K/V | Indexer pooled | Variable total |
| --- | --- | --- | --- |
| int8 | 10,560 | 1,280 | 11,840 |
| nvfp4 | 5,760 | 1,280 | 7,040 |

The fixed part does not follow the prompt length. From the section plan: 30 GDN recurrent states are 62,914,560 bytes, 30 GDN conv histories are 2,949,120 bytes, the PLE conv history is 294,912 bytes, and the 10 indexer tails, dead keys and block positions are 20,520 bytes. That fixed payload is **66,179,112 bytes** for both formats. nvfp4 adds 10 × 8 = **80 bytes** of global scales (section kind 17, two little-endian fp32 values). The snapshot also has a 64-byte header and a 4-byte CRC-32. The version stays 1. An int8 snapshot has no kind 17 section and still loads.

MTP, when both workers were started with it, stores the same four pools and then the 8 scale bytes as MTP indexer aux 7.

## Memory

GiB below is 2^30 bytes. MiB is 2^20 bytes. 1M is 1,048,576 tokens. These are buffer sizes, not a speed.

`--kv nvfp4` allocates only the NVFP4 code and scale pools. It does not also allocate the fp16 or int8 K/V pools. On a card whose driver can map virtual memory, the default is elastic KV: 8,192 cells are mapped at start (`--kv-init-cells`), and the pools grow with the context. That is why a load reading can look almost the same for int8 and nvfp4, and why the peak grows while the prompt is read.

Per attention layer the live pools are:

| Buffer | Formula |
| --- | --- |
| K codes, V codes | `max_ctx * 2 * 128` bytes each |
| K scales, V scales | `max_ctx * 2 * 16` bytes each |
| Indexer pooled keys | `(max_ctx / 4 + 1) * 128 * 4` bytes |
| Page table | `(max_ctx / 4) * 4` bytes |

Ten layers, at the context lengths below. Elastic mapping rounds each pool up to the driver granule, usually 2 MiB, so the mapped size is a little larger than the formula.

| Context | nvfp4 K/V, 10 layers | int8 K/V, 10 layers | Indexer pooled, 10 layers |
| --- | --- | --- | --- |
| 131,204 | 721 MiB | 1,321 MiB | 160 MiB |
| 1,048,576 | 5,760 MiB | 10,560 MiB | 1,280 MiB |

The attention scratch is the same for both formats. `sel_scores` is `256 * (max_ctx/4 + 2)` floats: 32 MiB at 131,204 and 256 MiB at 1,048,576. The split-K partials are `attn_batch` copies of `chunks * 16 * 258 + 64` floats, with `cap` 2,051 and `attn_batch` 32, about 17 MiB. Neither buffer is a full-context fp32 copy of K or V.

The fixed device state does not follow the prompt: 30 GDN recurrent states 62,914,560 bytes, 30 GDN conv histories 2,949,120 bytes, PLE conv history 294,912 bytes. Model weights sit on top of that and are the same for int8 and nvfp4.

A GPU run of the previous commit measured, at max context 131,204: int8 load 25,835 MiB and peak 27,235 MiB; nvfp4 load 25,795 MiB and peak 26,635 MiB. The 840 MiB nvfp4 rise from load to peak matches elastic growth from 8,192 cells (about 676 MiB of K/V and 150 MiB of indexer). The 600 MiB peak gap against int8 is the K/V size difference. At `--max-context 1048576` the same run measured nvfp4 load 27,377 MiB and peak 31,087 MiB. The formula for a full 1,048,544-token fill is about 5,760 MiB of K/V plus 1,280 MiB of indexer above a small elastic start. The measured rise was 3,710 MiB, so that peak needs a remeasure that also records the elastic mapped bytes. This page does not treat 3,710 MiB as a second copy of the cache: the code has no full-length dequant buffer.

At 1M tokens the attention pools alone are 4.6875 GiB smaller with nvfp4 (4,800 bytes per token). The variable total, attention plus indexer, is 6.875 GiB for nvfp4 and 11.5625 GiB for int8. The GDN state, the PLE history and the 80 scale bytes sit on top of that and do not grow with the prompt.

## Context length

Qwen4-35B-A3B's own context is 1,048,576 tokens. The model card and the Hugging Face `text_config` set `max_position_embeddings` to 1048576, `rope_theta` to 10000000, `partial_rotary_factor` to 0.25, and `rope_parameters.rope_type` to `default`. There is no `rope_scaling` block. `terminal/strata_control/qwen4_fit.py` says the same thing: no YaRN and no rope flags. This change does not add YaRN.

`strata-q4-lite` accepts `--max-context 1048576` and `--max-ctx 1048576`. The parser stores the number with `atoi` and does not clamp it. `--rope-scaling` is not a flag of this binary. q4-lite never calls `rope_scaling_set`, so positions use the model's RoPE (theta 1e7, first 64 of 256 dims). That matches the Hugging Face default. Whether a 1M context actually runs depends on video memory: the K/V pools, the indexer, and the score scratch (`256 * (max_ctx/4+2)` floats). The prefill chunk (`--max-tokens`) is still clamped to 4096; a longer prompt is fed in several chunks.

The setup launcher is a separate clamp. For a `.strata` build it passes at most 524288 unless the installed engine reports the `context_1m` feature (engine 0.1.75 and newer in `qwen4_family.py`). The binary itself does not apply that clamp. A GGUF launch path already forwards `--max-context 1048576`.

## What the GPU still has to remeasure

The first GPU run used a one-warp kernel: one warp per query head, every selected cell in order, the score reduced in one lane, codes loaded one byte at a time. On one RTX 5090 that measured decode 21.5 tok/s against int8 191–197 tok/s, and 128k prefill 4,146 tok/s against int8 9,965 tok/s. Those numbers are that kernel.

A later GPU validation on a 4×RTX 5090 machine measured the Daily-shaped kernel of commit `5037fd537`. Decode was 193.6–200.4 tok/s, 128k prefill was 7,144 tok/s, and 1M prefill was 4,901 tok/s with a peak of 31,087 MiB. Temperature-0 tokens did not match int8: `synth-128000` disagreed on the first token. The append kernel gathered the upper half-warp from lanes 0..14. `__shfl_sync` takes a warp lane, and those lanes sit outside the upper mask, so every odd 16-value block was stored wrong. The gather now uses lanes 16..30. Commit `b00a79c3e` carries that gather fix.

A profile of commit `b6609fe5b` on one RTX 5090, cold `synth-128000`, chunk 1024, measured the 32-cell prompt kernel at 5,376.9 ms. The int8 prompt kernel on the same card and prompt was 815.8 ms. The nvfp4 append kernel was 11.5 ms, against 11.8 ms for int8. That profile is the 32-cell kernel. The split-D kernel that replaced it has not been measured on a GPU.

The targets for the remeasure are decode at least 180 tok/s and 128k prefill at least 9,000 tok/s, temperature 0, chunk 1024, no MTP. Record token agreement as well as speed and peak memory. The 128k peak gap against int8 is the K/V size: about 600 MiB. The indexer stays fp32, so that gap does not grow by storing the pooled keys narrower.

On a machine with an RTX 5090 (sm_120):

```sh
Q4LITE_CUDA_ARCH=120 tools/edp/build_q4lite_cuda.sh
```

That script configures the q4-lite CUDA target. The published recipe also passes `-DQ4LITE_BW_Q4=ON`. nvfp4 does not require `STRATA_NV_Q4`.

Then, temperature 0, the same weights, against `--kv int8`:

1. `python3 tools/edp/parity_temp0.py` at context 4096, 32768 and 128000. Record top-1 agreement and the first position that disagrees. Record prefill and decode tok/s for both formats.
2. Export one snapshot at the same prompt and record its size. An int8 snapshot must still import. An nvfp4 snapshot imported with `--kv int8` must fail with `edp: --kv does not match the hand-off`.
3. A 2P2D run with `--kv nvfp4` on the router and on every worker.
4. Peak memory at 128k, and the largest `--max-context` that finishes a temperature-0 prompt. 1048576 is accepted by the parser; fitting it is a memory question, not a new flag.
