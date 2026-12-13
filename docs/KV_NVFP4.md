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

Quantize happens when a token is written, in prefill chunks and in decode. Attention dequantizes those nibbles while it scores the selected tokens. The selection is a sparse list, so this path does not use the Blackwell `mma.sync` E2M1 instruction. The dequant is the same E2M1 / E4M3 math on every selected cell, then an fp32 dot and softmax with scale `1/sqrt(256)`.

`--kv nvfp4` does not run on the paged KV arena. That start fails with `--kv nvfp4 does not run on the paged KV arena`. The Blackwell single-stream batch graph stays on fp16, int8 and fp8. A parallel nvfp4 decode uses the per-slot path.

## What else is in the snapshot

The QSA indexer pooled keys stay fp32. They are one 128-wide vector per 4 tokens per attention layer: **1,280 bytes per token**. Quantizing them would change which tokens attention reads. The indexer tail, dead key and block position are unchanged.

Variable bytes per token (attention K/V plus indexer pooled keys):

| `--kv` | Attention K/V | Indexer pooled | Variable total |
| --- | --- | --- | --- |
| int8 | 10,560 | 1,280 | 11,840 |
| nvfp4 | 5,760 | 1,280 | 7,040 |

The fixed part does not follow the prompt length. From the section plan: 30 GDN recurrent states are 62,914,560 bytes, 30 GDN conv histories are 2,949,120 bytes, the PLE conv history is 294,912 bytes, and the 10 indexer tails, dead keys and block positions are 20,520 bytes. That fixed payload is **66,179,112 bytes** for both formats. nvfp4 adds 10 × 8 = **80 bytes** of global scales (section kind 17, two little-endian fp32 values). The snapshot also has a 64-byte header and a 4-byte CRC-32. The version stays 1. An int8 snapshot has no kind 17 section and still loads.

MTP, when both workers were started with it, stores the same four pools and then the 8 scale bytes as MTP indexer aux 7.

## Memory

GiB below is 2^30 bytes. 1M is 1,048,576 tokens. These are buffer sizes, not a speed.

| Context | nvfp4 attention K/V | int8 attention K/V | Indexer pooled (both) |
| --- | --- | --- | --- |
| 32,768 | 180 MiB | 330 MiB | 40 MiB |
| 131,072 | 720 MiB | 1,320 MiB | 160 MiB |
| 1,048,576 | 5.625 GiB | 10.3125 GiB | 1.25 GiB |

At 1M tokens the attention pools alone are 4.6875 GiB smaller with nvfp4 (4,800 bytes per token). The variable total, attention plus indexer, is 6.875 GiB for nvfp4 and 11.5625 GiB for int8. The GDN state, the PLE history and the 80 scale bytes sit on top of that and do not grow with the prompt.

## Context length

Qwen4-35B-A3B's own context is 1,048,576 tokens. The model card and the Hugging Face `text_config` set `max_position_embeddings` to 1048576, `rope_theta` to 10000000, `partial_rotary_factor` to 0.25, and `rope_parameters.rope_type` to `default`. There is no `rope_scaling` block. `terminal/strata_control/qwen4_fit.py` says the same thing: no YaRN and no rope flags. This change does not add YaRN.

`strata-q4-lite` accepts `--max-context 1048576` and `--max-ctx 1048576`. The parser stores the number with `atoi` and does not clamp it. `--rope-scaling` is not a flag of this binary. q4-lite never calls `rope_scaling_set`, so positions use the model's RoPE (theta 1e7, first 64 of 256 dims). That matches the Hugging Face default. Whether a 1M context actually runs depends on video memory: the K/V pools, the indexer, and the score scratch (`256 * (max_ctx/4+2)` floats). The prefill chunk (`--max-tokens`) is still clamped to 4096; a longer prompt is fed in several chunks.

The setup launcher is a separate clamp. For a `.strata` build it passes at most 524288 unless the installed engine reports the `context_1m` feature (engine 0.1.75 and newer in `qwen4_family.py`). The binary itself does not apply that clamp. A GGUF launch path already forwards `--max-context 1048576`.

## What was not run on a GPU

This change was built and checked on a machine with no CUDA device. The quant math, the snapshot bytes and the router tests ran. The CUDA kernels, token agreement, speed and peak memory did not.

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
