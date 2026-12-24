# DeepSeek V4.1-Flash

This tree can run **DeepSeek-V4.1-Flash-1214** from a Native MXFP4 `.basalt` pack.
The Terminal and the app still refuse a saved DeepSeek config: `strata launch` is unchanged, and Qwen4 still runs on `strata-q4-lite`.

The engine is a vendored copy of [Basalt](https://github.com/jesdga95/basalt) (MIT), built for architecture `deepseek41` only.
Open part 1 of the pack. The other parts stay in the same folder.

## What you need

- An NVIDIA Blackwell GPU (sm_120). DeepSeek peer mode takes at most five cards.
- CUDA 13, GCC 13 or newer, CMake 3.24 or newer.
- A GNU assembler that accepts `vpdpbssd`. Ubuntu 22.04's binutils 2.38 does not.
- The pack `DeepSeek-V4.1-Flash-1214-01.basalt` and `DeepSeek-V4.1-Flash-1214-02.basalt` together.
- Python 3 with the `regex` package, for the tokenizer.

The Engram table stays on disk (`--ple-io direct`). The baseline turns the DSpark drafter off (`--spec 0`).

## Build

```sh
tools/dsv41/build_linux.sh
```

That writes `engine/third_party/basalt/bin/basalt`. Details for one 8-GPU machine: [DEEPSEEK41_PRO6000.md](DEEPSEEK41_PRO6000.md).

## Generate

```sh
python3 engine/dsv41/strata_dsv41.py \
  --model /path/to/DeepSeek-V4.1-Flash-1214-01.basalt \
  --prompt "Reply with the word ready." \
  --max-new 32 \
  --gpu 0,1,2,3,4
```

The program prints the generated text. Token ids go to stderr.

`--raw` tokenizes the prompt as written. Without it, the DeepSeek chat encoder wraps the text as one user turn in chat mode.

## Prefill/decode (opt-in)

`--serve --edp-role prefill|decode` on the basalt binary hands KV/running state from a
prefill process to a decode process over localhost TCP (DS41 snapshot). Prefill may add
`--edp-prefill-batch N` (2–16) so one worker reads several prompt bodies through the
layers together and samples their first tokens in one `decode_batch`. Decode may add `--edp-decode-batch N` (1–64) so one worker
admits up to N imported snapshots. N>1 is a continuous pump: a free slot can join while
others are still decoding. `--spec` stays 0 unless both workers pass the same `--spec N`
(`N >= 2`); drafting then needs the pack's `dspark/gguf` section. Decode batch may be up to
64; drafting still runs in groups of 8. See
[DEEPSEEK41_EDP.md](DEEPSEEK41_EDP.md). Off by default; Qwen4 EDP and `strata launch` stay
as they are.

## KV formats

DeepSeek accepts only `--kv fp8` (default) and `--kv fp16`. `basalt deepseek41`
and `edp_cli.py serve` refuse every other name, including Qwen's `--kv nvfp4`.
Default `fp8` already stores the compressed latent and index-key rows as E2M1
with E4M3 scales (`kv=fp8+fp4` in the load line). That is not the same layout as
Qwen full-attention `--kv nvfp4`. Porting Qwen's nvfp4 path onto DeepSeek's
compressed MQA caches is not a flag flip. On 8× RTX PRO 6000, both `fp8` and
`fp16` loaded `--max-context 1048576` with experts in VRAM; keep `fp8`. See
[DEEPSEEK41_EDP.md](DEEPSEEK41_EDP.md).

## What this tree does not do yet

Qwen-style `--kv nvfp4` for DeepSeek is later work. The DeepSeek attention
indexer is a two-level top-512 sparse selector over compressed rows, not Qwen4
QSA. On pro6000 the whole attention bucket, indexer included, was 12% of a
1024-token prefill and 20% of an 8192-token prefill; no indexer change is kept.
See the step 6 section in [DEEPSEEK41_EDP.md](DEEPSEEK41_EDP.md).
`--edp-prefix-cache` can reuse an exact end-of-body token prefix on one DeepSeek
EDP prefill worker. It stays off by default. A miss fills with prompt skip on.
On pro6000 that fill of an 8192-token prompt was 1956.80 ms against a cold
1886.18 ms; exact repeats hit near 191 ms. A shorter shared prefix than the
previous prompt misses. Packed prefill refuses the flag. Unique-prompt
high-concurrency TTFT is still one prefill worker queueing: export hold is only
tens of milliseconds. See the step 7 section in
[DEEPSEEK41_EDP.md](DEEPSEEK41_EDP.md).
The STQ large-expert prefill path now dequantizes up to four VRAM-resident
experts in one launch. On pro6000 that raised 1024-token c1 input tok/s from
2447.4 to 2525.6 and 8192-token c1 from 5450.2 to 5490.8. Greedy first tokens
stayed `19000, 19697, 20394, 271`. The before/after table is on the EDP page.
Multi-P multi-D uses the same router pool as Qwen4 EDP: repeat `--prefill-cmd`
and `--decode-cmd`. On eight 96 GiB cards a 2-card or 3-card peer leaves experts
on file, so the measured layout that keeps experts in VRAM is still one 4-card
prefill and one 4-card decode. Streaming, CRC timing, batch prefill, concurrent
decode and the pro6000 numbers are on that page. The old GGUF engine from Strata
0.2.13 is not restored.
