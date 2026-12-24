# EDP: prefill on one worker, decode on another (Qwen4-35B-A3B)

This page is for a Qwen4-35B-A3B setup where one process reads the prompt and another writes the answer.
Nothing changes unless you start the workers with `--edp-role`. A normal `strata-q4-lite --serve` is the same single engine as before.

EDP here means prefill-decode disaggregation. The fork did not already define the word. The existing
[split serving](SPLIT_SERVE.md) option is a different path: it belongs to the main `strata` engine and its session file.
This page does not turn that option on, and it does not change it.

中文说明在[文末](#中文)。

## What is wired

| Piece | This version |
| --- | --- |
| Program | `strata-q4-lite` (the native `.strata` host: Compact, Balanced, Ultra, plus the PLE GGUF that host already takes) |
| Model | Qwen4-35B-A3B only. The worker refuses another shape (it wants 40 layers, 10 full-attention layers, 2 KV heads, head dim 256) |
| Roles | `--edp-role prefill` reads the prompt, samples the first answer token, and stops. `--edp-role decode` will not read a prompt until a hand-off is installed |
| Hand-off | The prompt state moves over TCP on `127.0.0.1`. The bytes are the GDN state, the attention K/V for the tokens already read, the indexer state, and the PLE history. With `--mtp` or `--dflash2` the same blob also carries that drafter. See the layout note below |
| Drafter | `--mtp <file>` or `--dflash2 <pack>` on every worker, the same file and the same `--spec` as the single engine. If both flags are set, DFlash2 is the one that runs. Temperature 0 still has to match one engine |
| Router | `strata edp serve` speaks HTTP on localhost. The body is token ids. Repeat `--prefill-cmd` once per prefill worker and `--decode-cmd` once per decode worker. One of each is still a single pair. A request takes one free prefill worker, then one free decode worker. A prefill command may add `--edp-prefill-batch N` so that worker reads up to N waiting prompts in one forward, including prompts of different lengths. Each prompt still has its own snapshot. `strata edp plan` names the drafter, the counts and that batch, and refuses a pool that does not share one drafter and one `--spec` |
| Prefix cache | On by default. Each `strata-q4-lite --serve` keeps up to 3 running-state checkpoints. A later prompt that shares a saved prefix restores that checkpoint and reads only the tail. `--no-prefix-cache` turns the checkpoints off. `GEN ... resume=0 ...` forces one cold prefill. An EDP prefill worker keeps its resident KV after the hand-off. The router prefers an idle prefill worker that already holds the longest matching prefix. The snapshot bytes do not change |

Not wired, and left as they are:

- The `strata` program that serves Unsloth GGUF Qwen4 (`qwen4exp` in the main engine). Use a single engine for that file, or [split serving](SPLIT_SERVE.md) only if you already run that program and have checked it yourself. This page does not claim that path.
- Mac Metal, the SYCL port of the q4 mixers, the Loop file, pictures, `--parallel`, and a separate vision role. DFlash2 itself is CUDA-only, including under EDP.
- A second machine, RDMA, or a fabric. The TCP frame is the v1 transport so a faster one can replace it later without a new snapshot layout.
- `--parallel` is still refused. One prefill worker reads one prompt at a time unless its command sets `--edp-prefill-batch N` (2 to 16). That opt-in reads up to N queued prompts in one forward, including different lengths, and pushes one snapshot per prompt. Decode stays one sequence on Qwen4. A DeepSeek (`basalt`) decode command may set `--edp-decode-batch N` (1 to 64) so that worker admits up to N imported snapshots. N>1 is a continuous pump: a free slot can take a new hand-off while others are still decoding; see [DEEPSEEK41_EDP.md](DEEPSEEK41_EDP.md). A free prefill worker can still read the next prompt while a decode worker is still writing another answer.
- Token text. The router does not load the tokenizer. You send ids and you get ids back.

## What you need on the test machine

Two workers, each able to hold the whole model, is the usual setup. A GPU build of `strata-q4-lite`.
The same model file, the same `--kv`, and a context on the decode worker at least as long as the prompt.
No measurements are published here. When you run it, keep the command, the commit, and whether the token ids matched a single engine.

One prefill can also be split by layer across two cards. That is `--layer-split`, below. It is off unless you pass the flag. Decode stays on one card.

## Start

`strata edp serve` starts the workers and the router. Do not start those commands yourself as well: each one is a process the router owns, and it talks to them on stdin. The flags beside `--edp-role` are the ones a single engine already uses. Put each worker on its own card with `--gpu`. Leave the Loop file off. To use a drafter, add the same `--mtp` or `--dflash2` (and the same `--spec`) to every command. This example is the shape of the command, not a timed recipe.

Check the commands without starting anything:

```sh
strata edp plan \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768"
```

Then start it. The router waits until every worker has printed `READY`, and listens on localhost:

```sh
strata edp serve \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --host 127.0.0.1 --port 8090 --kv int8
```

`--kv` on the router is optional. When you set it, a hand-off whose format differs is refused.
`--api-key` asks HTTP clients for `Authorization: Bearer <key>`. The KV socket has no key of its own; it accepts only loopback.
`--queue-timeout` is how long a request waits for a free worker of the role it needs. The default is 600 seconds. `0` answers at once with HTTP 503 when every worker of that role is busy.

## Several prefill workers and several decode workers

Pass the flag once per worker. Five `--prefill-cmd` values and three `--decode-cmd` values is a 5P3D deployment: five processes read prompts, three processes write answers. The commands are the same except `--gpu`. Each worker loads the whole model, so each one needs its own card. A machine with two cards runs one prefill and one decode. It does not run five and three.

`strata edp plan` prints `prefill_workers` and `decode_workers` and does not start the processes. If two commands name the same `--gpu`, the plan says so. The router still starts; the cards will not have room for two copies of the model.

```sh
strata edp plan \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 2 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 3 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768"
```

That is two and two. Five and three is the same pattern with `--gpu` 0 through 4 on the prefill commands and `--gpu` 5 through 7 on the decode commands. Every command in the pool uses the same model, the same `--kv`, and, when you want a drafter, the same `--mtp` or `--dflash2` and the same `--spec`.

A request waits until a prefill worker is free, then that worker reads the prompt and pushes one snapshot on its own localhost port. The prefill worker is then free for another request. The snapshot stays with this request until a decode worker is free. That decode worker pulls it. Any prefill worker can hand off to any decode worker. Two requests do not share a snapshot. When every worker of a role is busy, further requests wait, up to `--queue-timeout`.

When more than one prefill worker is idle, the router sends the prompt to the idle worker whose last prompt shares the longest token prefix. If that worker is busy, or no idle worker shares a prefix, the router uses the usual free-worker order. The prefill worker keeps its KV and its three running-state checkpoints after it pushes, so a later prompt with the same system prefix does not read that prefix again. The snapshot it exports is still the full state at the end of the new prompt. `--no-prefix-cache` on the worker, or `resume=0` on a GEN line, reads the prompt from the start.

## Prefix cache

The positional / running-state split and the three-checkpoint policy follow [jesdga95/basalt](https://github.com/jesdga95/basalt) (MIT). QSA K/V and pooled indexer keys are positional: rewinding to position `p` sets `n_past = p` and writes from `p` onward. `--kv nvfp4` keeps its E2M1 codes, E4M3 block scales and the two global scales in those positional pools. GDN recurrent state, GDN conv history, the indexer tail / dead key / block position, PLE history and the last two token ids, and SealKV aux when `--kv` is seal4 or seal2, are running state: a checkpoint copies only that compact set. The checkpoint fingerprint records `--kv`, so an nvfp4 checkpoint does not resume under another format.

On Qwen4-35B-A3B the stock checkpoint is **66,179,120 bytes** (63.11 MiB): 30 GDN layers × (2,097,152 + 98,304) + 10 indexer tails × 2,052 + 294,912 bytes of PLE history + 8 bytes of PLE ids. Three checkpoints are 198,537,360 bytes (189.34 MiB). They sit in VRAM by default. `--prefix-cache-host` keeps them in pinned RAM. A layer-split prefill always uses pinned RAM.

`--prefix-checkpoints N` sets the count (1 to 3, default 3). Slot 0 stays at the first saved boundary. Slots 1 and 2 roll over the later turn and last-chunk boundaries. A match needs the same KV format, layer count, vocabulary, width, and exact token ids. A mismatch, a disabled flag, or `resume=0` falls back to a cold prefill.

`--parallel`, the Loop, paged KV, and bf16 GDN state do not take checkpoints in this version. `--mtp` and `--dflash2` keep a live extension and skip checkpoint rewind, because the drafter is not in the running-state snapshot. Decode workers do not keep a prefix cache: they install the hand-off. `--edp-prefill-batch` uses several slots, so that worker does not keep checkpoints.

`edp.prefill_worker` and `edp.decode_worker` in the JSON are the indexes of the workers that served that request, in the order the commands were given. A one-token answer has no decode index.

## Several prompts on one prefill worker

This stays off unless the prefill command sets `--edp-prefill-batch N`. N is 2 to 16. The router can hand that worker up to N prompts that are already waiting. The worker reads those prompts in one forward, including prompts of different lengths. It lays the tokens of this step in one row. Each token keeps its place in its own prompt. A prefix sum records where each prompt starts and ends. Attention, the GDN state, the KV cache, the indexer and the PLE history stay inside that prompt. The first-token logits come from the last token of each prompt that finishes in this step. A long prompt can take several steps. Each step writes that prompt's KV, and the next step continues from there. Each prompt's dense and hyper-connection kernels use the length that prompt would use alone at that position. A slice shorter than that length is padded with zeros up to it, and those extra rows are dropped. A 512-token prompt stays on the 512-token plan even when this step gave it the same number of rows as a slice of a longer prompt. A 4096-token prompt stays on its chunk, including a short tail read after the other prompt has finished. The routed experts use that same solo length for the tile width. They do not use the width of every row in the step added together. A prompt that fits in the chunk is kept whole. A longer prompt is cut on 64-token boundaries, and a slice that does not finish it is at least 128 tokens. The GDN scan groups tokens in 64s from the start of the slice, and its tensor-core scan is not used below 128 tokens. A solo read starts those groups on a multiple of 64. A slice that starts 21 tokens off that grid groups different tokens, and padding the dense kernels does not change that grouping. Three 4096-token prompts in a 1024-token chunk are slices of 320. When a 512-token prompt sits beside two of those, the snap leaves 64 rows unused. Those rows go to the longer continuing slice, so that slice is 384 and the other stays 128. The three equal slices stay 320, because giving the spare rows to one of them would make the slices unequal. Prompts of the same length do not lend rows in a way that leaves a donor under 128 tokens. Each prompt is still its own snapshot on its own localhost port. Decode is unchanged: one snapshot, one sequence, any decode worker.

A single waiting request is not put in that forward. The router waits `--prefill-batch-wait` seconds (0.02 unless you set it, and 0 starts with whatever is already queued) for another prompt. If none arrives, the worker reads that one prompt the same way as a worker without the flag. Two or more prompts that are already waiting start without that wait, so a concurrent wave is not held for the full wait time.

`--parallel` stays refused. The batch flag is only for the prefill worker. It does not run with `--mtp`, `--dflash2`, `--layer-split`, or the Loop file. DFlash2 batched prefill is not part of this step. Leave the flag off to keep a drafter and to keep reading one prompt at a time. The Strix Halo bf16 GDN state is refused with the flag, because that form is not in the snapshot. The prefill chunk (`--chunk`) has to be at least N. The card holds N copies of the prefill state.

The snapshot version stays 1. An old snapshot still loads.

```sh
strata edp serve \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --edp-prefill-batch 4 --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --host 127.0.0.1 --port 8090 --kv int8
```

`strata edp plan` with the same prefill command prints `prefill_batch`. Temperature 0 is the comparison to make on a GPU: the first-token ids, then the full answers through decode, against reading each prompt alone and against the flag left off. Include one 128-token prompt beside one 4096-token prompt, three prompts of different lengths, two prompts of the same length, and three prompts of the same length.

## Send a request

`POST /v1/completions` or `POST /v1/edp/generate`. `prompt` is a list of token ids from the same tokenizer the single-engine server uses. `text` in the response repeats those answer ids as decimal numbers so a client that only prints text is not blank. `token_ids` is the list.

```sh
curl -s http://127.0.0.1:8090/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3,4],"max_tokens":32,"temperature":0}'
```

`"stream": true` sends each token as soon as the worker prints it. The body is `text/event-stream`. The prefill worker prints the first token before it exports the snapshot, and that token is the first event. Each later token from the decode worker is its own event. The last event carries `finish_reason`, `usage` and `edp`, and then the stream sends `data: [DONE]`.

```sh
curl -N http://127.0.0.1:8090/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3,4],"max_tokens":32,"temperature":0,"stream":true}'
```

`"stream": false`, and a request that leaves `stream` out, still returns one JSON object after the whole answer is ready. A hand-off or a decode failure after a token has already been sent ends the stream with `{"error":{"type":"server_error","message":...}}` and `data: [DONE]`. That ending has no `finish_reason` of `stop` or `length`. A failure before any token is still an HTTP error and one JSON object. The early first token is the single-prompt prefill, which is the default. A prefill command with `--edp-prefill-batch` prints each prompt's token after that prompt's snapshot has been pushed. The stream sends the token when that line arrives.

`GET /health` returns `edp` and `status`. `status` is `ok` when at least one prefill worker and one decode worker are up, and `degraded` when a role has none left. The same object counts the workers, how many are idle, and how many requests are waiting for that role.

Temperature 0 is the setting to compare against one engine. The first token is sampled on the prefill worker. Later tokens are sampled on the decode worker. With temperature 0 both are greedy, so the ids can match a single engine. With temperature above 0 the decode worker starts a fresh random stream, so the rest of the answer will not match one process token for token.

A request of one token never calls the decode worker. An end-of-text id (`248046` or `248044`, unless you passed `--eos`) stops there too.

## What moves in the hand-off

After the prompt has been read, and before the first answer token is fed back in:

- every GatedDeltaNet layer: the recurrent state and the conv history (fixed size, not one copy per token). The recurrent state is fp32. The bf16 form is the Strix Halo fast path with two or more slots. `--edp-role` refuses `--parallel`, and `--edp-prefill-batch` refuses that bf16 form, so it is not in the blob.
- every full-attention layer: the K/V prefix for the prompt tokens, in the worker's `--kv` format, plus the indexer tail, dead key, pooled keys and block position. `--kv seal4` and `--kv seal2` also copy a fixed aux (the 128-token fp16 sink, the 256-token fp16 ring, and the sealed-until counter) beside those pools. The sealed blocks themselves stay in the K/V prefix: they end on a 16-token boundary that lags the resident position, so they fit in the same per-token prefix the other formats use. `--kv nvfp4` also copies 8 bytes of global scales (two fp32 values, K then V) as section kind 17. The layout is in [KV_NVFP4.md](KV_NVFP4.md).
- the PLE conv history and the last two token ids
- the Strix Halo fast indexer cache, only when that path is on (the compact blocks and the super-block envelopes, the live prefix). A CUDA worker does not have it. Paged KV (a page table that is not the identity) is refused.
- MTP, only when both workers were started with `--mtp`: one 72-byte record (the `--spec` K, how many positions the MTP cache holds, and the eight primed draft ids) and then that one attention layer's K/V and indexer, in the same `--kv` layout as the target. The cache covers the prompt plus the draft rows written while priming. The draft CUDA graphs are built again on the decode worker. Token ids alone are not enough: the drafter's step reads the target's residual stream, which exists only on the prefill GPU.
- DFlash2, only when both workers were started with `--dflash2`: the drafter's fixed context rings (K and V for each of its layers), plus the slot tags and the epoch. The rings are a fixed size, not one copy per prompt token. The block-input taps are not stored; they were already folded into the rings on the prefill worker. The decode worker rebuilds the suffix index from the prompt ids, then drafts from the copied rings. It does not call reset on those rings, because reset would drop the tags.

A blob with none of those drafter sections is the same layout as before. The version number stays 1. An old blob still loads on a worker that has no drafter. A worker that was started with a drafter refuses a hand-off that does not carry that drafter, and a worker without one refuses a hand-off that does. In a pool, every prefill worker and every decode worker is started with that same drafter, so any prefill worker can hand the blob to any decode worker.

The published per-token K/V sizes in [QWEN4_35B.md](QWEN4_35B.md) are only the attention pools (10 layers). The hand-off is larger because of the GDN state, the indexer and the PLE history. At int8 the attention pools are 10,560 bytes per token. On top of that, the 30 GDN layers are 62,914,560 bytes of recurrent state (30 × 32 × 128 × 128 × 4) and 2,949,120 bytes of conv history (30 × 8192 × 3 × 4), whatever the prompt length. Seal4 pools are 5,680 bytes per token across the 10 layers, seal2 pools are 3,120, and each seal layer adds 786,448 bytes of aux. `--kv nvfp4` attention pools are 5,760 bytes per token, plus 8 bytes of global scales per attention layer. Those figures are sizes of the buffers, not a speed. The indexer pooled keys may live in the elastic KV range on a Blackwell card; the bytes of the live prefix are the same. Prefill and decode must pass the same `--kv`. A mismatch is `edp: --kv does not match the hand-off` on the worker, and `the hand-off --kv does not match the router's --kv` when the router was given `--kv`.

The decode worker checks the model tag `Q4A3`, the layer count, `--kv`, the GDN and PLE sizes, and each section. A mismatch is `ERR` and the worker drops the resident state. The last four bytes are a CRC-32, the same value zlib computes. The decode worker checks that value once, when it opens the snapshot. The snapshot version stays 1.

## What to run when the GPU machine is ready

A GPU recheck is still required after the solo-length kernel fix. A useful check, temperature 0, same files and the same `--kv` on all three processes:

1. One normal `strata-q4-lite --serve` (no `--edp-role`). Send a short prompt and a longer one. Save the answer ids.
2. `strata edp serve` as above. Send the same ids.
3. The answer ids should match. If they do not, keep the `ERR` line, the commit, and both commands. Do not treat a mismatch as a speed result.
4. With one prefill and one decode, send a second request while the first answer is still being written. The prefill card can read it. More copies need more cards. Two RTX 5090 cards run one prefill and one decode, not five and three. The pool itself is what `terminal/serve/test_edp.py` covers without a GPU, using stand-in worker processes.
5. With `--edp-prefill-batch` on the prefill worker, temperature 0, `--kv int8`, 64 new tokens, and chunk 1024, compare each answer with reading that prompt alone. A GPU recheck is still required for: 128 beside two 4096-token prompts, and 512 beside two 4096-token prompts, in the orders where either long prompt is last; 128, 512 and one 4096-token prompt; 128, 512 and two 4096-token prompts; two short prompts beside two long ones in other orders; three 4096-token prompts (two copies of one prompt beside a different prompt, and three copies of one prompt); two 4096-token prompts; a 512-token prompt beside a 4096-token prompt and beside a 128-token prompt; a 128-token prompt beside a 4096-token prompt, both orders; one request with the flag on; and the flag off for 1P1D, MTP, `--layer-split` and DFlash2. MTP, DFlash2 and `--layer-split` should be refused with the flag, and should still work when the flag is absent. This machine has no GPU, so those were not run here.

Build the worker before that: CUDA or HIP, the same way [QWEN4_35B.md](QWEN4_35B.md) builds `strata-q4-lite`. The layout test `q4_edp_format_test` does not need a GPU. The Python tests under `terminal/serve/test_edp.py` do not either.

On a CUDA 13 machine the short build is [tools/edp/build_q4lite_cuda.sh](../tools/edp/build_q4lite_cuda.sh). The temperature-0 comparison is [tools/edp/parity_temp0.py](../tools/edp/parity_temp0.py). What that script did and did not run on a 2× RTX 5090 host is the next section.

## Deploy on CUDA 13 (RTX 5090)

Checked on a 2× RTX 5090 host (driver 595.112.07, CUDA 13.0.88, sm_120), engine 0.1.75.2. The durable tree used there is a checkout of this branch. `build*/` stays untracked.

```sh
tools/edp/build_q4lite_cuda.sh
# Q4LITE_CUDA_ARCH=120 by default. JOBS=24 is enough; the link is build-q4lite/strata-q4-lite.
```

That configure is the q4lite project, not the main `engine/` CMake that builds `strata`:

```sh
cmake -G Ninja -S engine/src/q4lite -B build-q4lite -DCMAKE_BUILD_TYPE=Release \
  -DQ4LITE_CUDA_ARCH=120 -DQ4LITE_VENDORED_ZSTD=ON \
  -DCMAKE_CXX_FLAGS=-DSTRATA_GGUF_MAIN_DISABLED=1 \
  -DQ4LITE_BW_Q4=ON
cmake --build build-q4lite --target strata-q4-lite q4_edp_format_test -j 24
```

`-DQ4LITE_BW_Q4=ON` is what the CUDA 13 package passes (`tools/packaging/build_cuda_linux.sh`). It compiles the NVIDIA paths in. They stay off until `STRATA_NV_Q4=1` or `STRATA_BW_Q4=1`. The earlier check on this host, before the upstream sync, printed `strata-q4-lite 0.1.75.2`. After the sync the version is the one in `engine/CMakeLists.txt`. `q4_edp_format_test` prints `q4_edp_format_test ok`. The router is the checkout's `terminal/bin/strata` (Python 3.10+ on `PATH`).

What this host could not run, and the commands that record it:

- **The GPU nodes are visible and CUDA still has no device.** `/dev/nvidia2`, `/dev/nvidia3`, and `/dev/nvidiactl` are mounted (kernel minors 2 and 3, both RTX 5090). `open()` on them returns `EPERM` (errno 1), including a device node made for a minor that does not exist, so the block is the container policy rather than a wrong minor. `/proc/driver/nvidia` in that container is a tmpfs with the per-GPU directories bind-mounted under it and **without** `/proc/driver/nvidia/capabilities` or `/dev/nvidia-caps`. `nvidia-smi` then reports `Failed to initialize NVML: Unknown Error`, and `cuInit` returns `CUDA_ERROR_NO_DEVICE` (100). `strata-q4-lite` prints the same fact when `cudaSetDevice` fails. Fixing it is a container change (allow character devices 195, 505, and 508, and mount the nvidia capability files). It cannot be fixed from inside the process.
- **The NVFP4 tree is not this engine's weights.** A directory of `model-*-of-*.safetensors` plus `config.json` (`model_type: qwen4_moe`, RadixArk NVFP4) is the SGLang checkpoint. `strata-q4-lite` reads a `.strata` v1.1 file (magic `STRATA\x00\x01`) and the PLE GGUF. Those files are the Compact / Balanced / Ultra packs at [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata). Do not point `--model` at the safetensors directory.

Until both are true, parity is this command and it exits 2 without starting a worker:

```sh
python3 tools/edp/parity_temp0.py \
  --model /path/to/Qwen4-35B-A3B-Compact.strata \
  --ple-gguf /path/to/Qwen4-35B-A3B-PLE-Q4.gguf \
  --kv int8 --max-tokens 8 --prompt 1,2,3,4
```

When the binary, the `.strata` file, and `open("/dev/nvidiactl")` all succeed, that script runs one `strata-q4-lite --serve` (no `--edp-role`) and then `strata edp serve` with prefill on `--gpu 0` and decode on `--gpu 1`, and diffs the temperature-0 ids. A mismatch is exit 1 and the logs under `build-q4lite/edp-parity/`. Launching the router by hand is the same shape as the [Start](#start) section, with `build-q4lite/strata-q4-lite` as the worker program.

The same script compares a drafter when you pass it. `--mtp` and `--dflash2` go to the single engine and to every worker. Leave both off for the plain regression. Do not pass both: the engine would run DFlash2 and ignore MTP for the answer. That script is still one prefill and one decode, which is the check a two-card machine can run.

```sh
python3 tools/edp/parity_temp0.py \
  --model /path/to/Qwen4-35B-A3B-Balanced.strata \
  --ple-gguf /path/to/Qwen4-35B-A3B-PLE-Q4.gguf \
  --kv int8 --max-tokens 8 --prompt 1,2,3,4 \
  --mtp /path/to/Qwen4-35B-A3B-MTP.strata --spec 2

python3 tools/edp/parity_temp0.py \
  --model /path/to/Qwen4-35B-A3B-Balanced.strata \
  --ple-gguf /path/to/Qwen4-35B-A3B-PLE-Q4.gguf \
  --kv int8 --max-tokens 8 --prompt 1,2,3,4 \
  --dflash2 /path/to/the-pack-the-single-engine-uses
```

No GPU run of those two was done for this change. The ids are whatever the single engine prints on that machine. They are not a number from this page.

```sh
terminal/bin/strata edp plan \
  --prefill-cmd "build-q4lite/strata-q4-lite --serve --edp-role prefill --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "build-q4lite/strata-q4-lite --serve --edp-role decode --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768"
```

## Two cards for one prefill

`--layer-split 0,1` reads one prompt across two cards. `0,1:20` puts layers 0 through 19 on card 0 and layers 20 through 39 on card 1. Leave the cut off and the cut is half the model, which is layer 20 on Qwen4-35B-A3B. The flag is off unless you pass it. A start without it is the same single engine as before, including 1P1D.

Each card loads only its own layers, and only its own GDN, KV and indexer state. The token embedding is on both cards. The output head, MTP and DFlash2 stay on the second card. The elastic expert tier stays off, so each card uses the classic pool for the experts it owns.

The cards do not need NVLink or peer access. Between the two halves, the engine copies the finished residual through pinned host memory. That residual is `h`, `hc` by `D` floats per token. It also copies the one PLE conv history, because a PLE layer can sit on either side of the cut. The copy is not the main engine's mid-layer hand-off. q4lite finishes a layer, including the inject, before the next layer starts.

A prompt that arrives as several chunks overlaps the two cards. While card 1 runs chunk i through its layers, card 0 runs chunk i+1 through its layers. The chunks stay the same size as a one-card prefill, so the token ids stay the same. The first chunk has to finish on card 0 before card 1 can start, and the last chunk has no successor, so a two-chunk prompt overlaps one of the two. A prompt that fits in one chunk does not overlap.

The snapshot is the same EDP1 / Q4A3 version 1 blob, in the same section order, including MTP (kinds 12-14) and DFlash2 (kinds 15-16) when those workers were started with the drafter. A one-GPU decode imports it with no format change. `--edp-role prefill` works with the split. `--edp-role decode` refuses the flag. The worker commands do not change for this hand-off: the prefill command adds `--layer-split`, and the decode command stays one card.

Pass the same `--mtp` or `--dflash2` and the same `--spec` as a one-GPU prefill. MTP and DFlash2 on a split prefill need `--serve --edp-role prefill`. A verify window is not split, so `--ids` with a drafter is refused. Plain `--ids` without a drafter can run the split, including a one-token step, but the supported decode is still one card importing the blob.

CUDA graphs stay off on a split stage. A one-token chunk uses the same eager kernels a longer chunk already uses.

The split uses both cards. Two 32 GB cards cannot hold that prefill and a second copy of the model at the same time. `strata edp serve` sees the shared card and does not start decode beside the prefill. It keeps the snapshot, quits the prefill process, and starts the decode worker after that process has exited. `strata edp plan` prints `"schedule": "release"` for that pair, and `"schedule": "resident"` when the decode card is not one of the split cards. A resident pair, such as prefill on card 0 and decode on card 1 with no `--layer-split`, still starts both workers and leaves them up. `/health` stays `ok` while decode is waiting for the prefill to finish; `decode_alive` is 0 until a request needs it. The next request quits decode, starts the prefill again, and repeats the same hand-off.

`DONE` on the prefill worker is `DONE <made> <prompt_tokens> <prompt_ms> ...`. `prompt_ms` is the third number. It includes both cards. `INFO` prints `tier=A` when every expert that card loaded is in VRAM, and `tier=B` when either card left experts in pinned host memory. The load lines name each card: `experts: N in VRAM, M in pinned host memory`.

Checked at `5c8b044ca` on 2× RTX 5090, chunk 1024, tier A, temperature 0. Overlapped split `prompt_ms` against one GPU: 4096 plain 274 vs 378, MTP 331 vs 435; 8192 plain 511 vs 761, MTP 644 vs 898; 16384 plain 986 vs 1528, MTP 1272 vs 1816. Greedy tokens matched. A one-GPU decode imported each snapshot by hand, and the 64 new tokens matched.

The router hand-off on that same machine is still to be run. Fill in the three paths from that check, then run the serves one at a time. The router stays in the foreground. Send the curl from another terminal. Stop the router before the next serve, so the cards are free.

```sh
BIN=build-q4lite/strata-q4-lite
MODEL=/path/to/Qwen4-35B-A3B-Compact.strata
PLE=/path/to/Qwen4-35B-A3B-PLE-Q4.gguf
COMMON="--model $MODEL --ple-gguf $PLE --kv int8 --max-context 32768"

python3 - <<'PY'
import json
ids = [1, 2, 3, 4] * 1024
json.dump({"prompt": ids, "max_tokens": 64, "temperature": 0}, open("/tmp/edp-prompt.json", "w"))
PY
```

One-GPU EDP. Prefill on card 0, decode on card 1. Both stay up. `strata edp plan` prints `"schedule": "resident"`.

```sh
terminal/bin/strata edp serve \
  --prefill-cmd "$BIN --serve --edp-role prefill --gpu 0 $COMMON" \
  --decode-cmd "$BIN --serve --edp-role decode --gpu 1 $COMMON" \
  --host 127.0.0.1 --port 8090 --kv int8 --ready-timeout 1800
```

```sh
curl -s http://127.0.0.1:8090/v1/completions -H 'Content-Type: application/json' \
  --data-binary @/tmp/edp-prompt.json -o /tmp/edp-one.json
```

Two-GPU prefill, then one-GPU decode on card 0. `strata edp plan` must print `"schedule": "release"`. The router log says decode starts after the prefill process exits.

```sh
terminal/bin/strata edp plan \
  --prefill-cmd "$BIN --serve --edp-role prefill --layer-split 0,1 $COMMON" \
  --decode-cmd "$BIN --serve --edp-role decode --gpu 0 $COMMON"

terminal/bin/strata edp serve \
  --prefill-cmd "$BIN --serve --edp-role prefill --layer-split 0,1 $COMMON" \
  --decode-cmd "$BIN --serve --edp-role decode --gpu 0 $COMMON" \
  --host 127.0.0.1 --port 8090 --kv int8 --ready-timeout 1800
```

```sh
curl -s http://127.0.0.1:8090/v1/completions -H 'Content-Type: application/json' \
  --data-binary @/tmp/edp-prompt.json -o /tmp/edp-split.json
```

The prefill `DONE` line on the router stderr is `DONE <made> <prompt_tokens> <prompt_ms> ...`. `prompt_ms` is the third number. Compare the id lists:

```sh
python3 - <<'PY'
import hashlib, json
one = json.load(open("/tmp/edp-one.json"))["choices"][0]["token_ids"]
split = json.load(open("/tmp/edp-split.json"))["choices"][0]["token_ids"]
raw = ",".join(str(t) for t in split).encode()
print(len(one), len(split), one == split, hashlib.sha256(raw).hexdigest()[:16])
PY
```

Repeat both serves with `--mtp $MTP --spec 2` added to every worker command (`MTP` is the same MTP file as the one-GPU run). Plain and MTP are separate runs. The id lists should match inside each pair. A mismatch is the `ERR` line, the commit, and both commands.

## Limits

- Each worker is one request at a time. A request waits when every worker of the role it needs is busy, up to `--queue-timeout` (600 seconds unless you set it). After that the HTTP status is 503.
- One prefill worker can read a prompt while another request is still being written on a decode worker. Any prefill worker can hand its snapshot to any decode worker. The snapshot is that request's alone.
- A worker that prints `ERR` stays up and takes a later request. A worker that exits, or that does not answer within the ready timeout, is started again with the same command. If that was the prefill worker, the request fails. If that was the decode worker and another decode worker is up, the same snapshot is given to it. If a whole role is down, the request fails and `/health` says `degraded` until a worker is back.
- With the prefix cache on, the prefill worker keeps the prompt after the push. The decode worker can continue a prompt that extends what it holds; this router sends a fresh hand-off every call.
- The hand-off is copied to host RAM and then over TCP. A long context needs that much free RAM on the machine, twice for a moment (the blob, and the socket buffer).
- One section cannot be larger than 4 GiB. A Qwen4 context of about a million tokens stays under that for the pools above.
- Pictures, the Loop file, and `--parallel` are refused when `--edp-role` is set. Paged KV is refused at the hand-off. MTP and DFlash2 are carried only when every worker is started with that drafter. A separate vision role is not part of this step. A prefill can use `--layer-split` (the next section). Decode cannot. The router does not split a worker across cards. When that prefill names a card the decode worker also uses, the router quits the prefill process before it starts decode.
- `--edp-prefill-batch N` on a prefill command (N from 2 to 16) reads up to N queued prompts on that worker in one forward, including prompts of different lengths. The tokens of the step are one row. A prefix sum marks each prompt. Attention, GDN, KV, the indexer and the PLE history stay with that prompt. Each prompt's dense and hyper-connection kernels use the length that prompt would use alone at that position. A shorter slice is padded with zeros up to that length, and those extra rows are dropped. The routed experts use that same solo length for the tile width. They do not use the width of every row in the step added together. A prompt that fits in the chunk is kept whole. A longer prompt is cut on 64-token boundaries, and a slice that does not finish it is at least 128 tokens. The GDN scan groups tokens in 64s from the start of the slice. A slice that starts off that grid groups different tokens than a solo read, and padding does not change that grouping. Three 4096-token prompts in a 1024-token chunk are slices of 320. A 512-token prompt beside two of those uses 512, 384 and 128: the 64 rows the snap left unused go to the longer continuing slice. Three equal slices stay 320. Each prompt still gets its own snapshot, and decode stays one sequence. Leave the flag off and the worker reads one prompt at a time, as before. One waiting request still uses that single-prompt forward, after `--prefill-batch-wait` (0.02 seconds unless you set it). The flag does not run with `--mtp`, `--dflash2`, `--layer-split`, the Loop file, or `--parallel`. The Strix Halo bf16 GDN state is refused with the flag. The prefill chunk (`--chunk`) must be at least N. N copies of the prefill state sit on that card. The snapshot version stays 1. DFlash2 batched prefill is not part of this step. A GPU recheck is still required for 128 or 512 beside two 4096-token prompts, 128 and 512 beside one or two 4096-token prompts, three 4096-token prompts, two 4096-token prompts, a 512-token prompt beside 128 and beside 4096, a 128-token prompt beside 4096 in both orders, and the flag-off paths.
- Every worker in the pool must use the same MTP file or the same DFlash2 pack, the same `--kv`, and the same `--spec`. If two cards pick different speculative widths, the decode worker stops with `ERR` instead of guessing. Host draft sources (`--lookup`) are rebuilt from the token ids on the decode worker; that path was not run on a GPU for this change.
- Failed import clears the decode worker. The next request needs a new hand-off.

## 中文

这一页只讲 Qwen4-35B-A3B，而且只有你加上 `--edp-role` 时才会走拆分。平常的 `strata-q4-lite --serve` 还是原来的单进程。

EDP 在这里就是 prefill / decode 拆开：一个进程读提示，一个进程往下写。提示读完后的状态（GDN 的循环状态和卷积历史、10 层全注意力的 K/V、indexer、PLE 历史）通过本机 `127.0.0.1` 的 TCP 交给 decode。没有 RDMA，也没有跨机器。以后可以换传输，快照的格式不用改。

已经接上的是 `strata-q4-lite`（Compact / Balanced / Ultra 这类 `.strata`，以及这个程序原本就要的 PLE GGUF）。两边都加上同一个 `--mtp` 或 `--dflash2`（以及同一个 `--spec`）时，投机解码也走这条交接：MTP 交的是预热好的那一层缓存和已经排出的 draft id，DFlash2 交的是固定长度的上下文环和 tag。只靠 token id 重建不了 MTP，因为 drafter 要的是 prefill 那张卡上的残差。块输入的 tap 不进快照，它们在 prefill 上已经写进环里；decode 用提示的 id 重建后缀索引。两个参数都给时，跑的是 DFlash2。没有 drafter 的快照和以前一样，版本号仍是 1。

没有接上的是：主程序 `strata` 上的 Unsloth GGUF、Mac Metal、SYCL 的 q4 mixer、Loop、图片、`--parallel`、单独的视觉角色。DFlash2 本身只有 CUDA。`--kv seal4` 和 `seal2` 会多交一份固定的 sink / ring 辅助状态。分页 KV 会在交接时拒绝。主引擎里已有的 [split serving](SPLIT_SERVE.md) 是另一条路，这里没有改它，也不把它当成 Qwen4 的 EDP。

前缀缓存默认打开。每个 `--serve` 进程最多留 3 份运行状态检查点。后来的提示如果和已保存的前缀逐个 token 相同，就从那份检查点接着读。`--no-prefix-cache` 关掉检查点。`GEN ... resume=0` 让这一条从头读。Qwen4-35B-A3B 上一份检查点是 66,179,120 字节，三份是 198,537,360 字节。EDP 的 prefill 在交出快照之后留下 KV 和检查点。路由器把新提示交给空闲且前缀最长的 prefill。快照格式不变。

每个进程要装得下整个模型，这是平常的用法。`--kv`、模型文件要一致。decode 的上下文不能短于这条提示。`strata edp serve` 会自己拉起这些引擎命令，不要再手动各启动一次。只给一条 `--prefill-cmd` 和一条 `--decode-cmd` 时，还是原来的一 P 一 D。

也可以只把 prefill 按层拆到两张卡：`--layer-split 0,1`，或 `--layer-split 0,1:20`（0 到 19 层在卡 0，20 到 39 层在卡 1）。不写这个参数时，行为和以前一样。每张卡只装自己的层和自己的 GDN / KV / indexer。两边都有 token embedding。输出头、MTP、DFlash2 在第二张卡。两卡之间走主机内存里的残差 `h` 和一份 PLE 卷积历史，不需要 NVLink。提示分成多段时，卡 1 在跑第 i 段，卡 0 就在跑第 i+1 段。第一段要等卡 0 跑完，最后一段没有下一段，所以只有一段的提示不会重叠。快照仍是版本 1，单卡 decode 照旧导入。decode 不能加这个参数。拆开的 prefill 占满两张卡。`strata edp serve` 发现 decode 用了其中一张卡时，不会让两个进程同时占着卡：它留下快照，退出 prefill，再启动 decode。`strata edp plan` 这时打印 `"schedule": "release"`。decode 的卡不在拆分里时，仍是 `"schedule": "resident"`，两个进程一起启动。`DONE` 的第三个数是 `prompt_ms`。`tier=A` 表示每张卡上自己的专家都在显存里；`tier=B` 表示至少一张卡把专家留在了主机固定内存。在 2× RTX 5090、提交 `5c8b044ca`、chunk 1024、tier A、温度 0 上，重叠拆分相对单卡的 `prompt_ms`：4096 纯 274 对 378，MTP 331 对 435；8192 纯 511 对 761，MTP 644 对 898；16384 纯 986 对 1528，MTP 1272 对 1816。贪心 token 一致，单卡 decode 手工导入后 64 个新 token 也一致。路由器这条交接还没有在这台机器上跑过。

```sh
strata edp serve \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --host 127.0.0.1 --port 8090 --kv int8
```

多 P 多 D 是把这两条参数各重复一次：五个 `--prefill-cmd`、三个 `--decode-cmd` 就是 5P3D。命令相同，只改 `--gpu`。每张卡一个进程，因为每个进程都装整份模型。两张 RTX 5090 只能跑 1P1D，跑不了 5P3D。池里每个进程的 drafter 和 `--spec` 必须一样，这样任意一个 prefill 都能把快照交给任意一个 decode。一次请求先等一个空闲的 prefill，读完就把这个进程放开，再等一个空闲的 decode；快照只属于这一次请求，不会和别的请求混在一起。某一侧都在忙时，请求会等，默认最多 600 秒（`--queue-timeout`），超时是 HTTP 503。某个进程打出 `ERR` 后还在，下一次请求还能用它。进程退出或一直不回答，路由器用同一条命令再拉起它。出事的是 prefill 时，这次请求失败。出事的是 decode、并且还有别的 decode 活着时，同一份快照会交给那个进程。`GET /health` 里能看到每一侧有多少进程、多少空闲、多少请求在等。`status` 为 `degraded` 表示有一侧已经没有进程。

一条 prefill 命令加上 `--edp-prefill-batch N`（N 为 2 到 16）时，这个进程可以把排在一起的最多 N 条提示放进同一次 prefill，长度不同也放在一起。这一步的 token 排成一行。前缀和标出每条提示从哪里开始、到哪里结束。每个 token 仍用它在自己那条提示里的位置。注意力、GDN、KV、indexer 和 PLE 历史都留在这条提示自己的 slot 里。每条提示的稠密乘法和超连接用的长度，是这条提示单独读到这个位置时会用的长度。分到的行数更短时，用零补到那个长度，补出来的行丢掉。512 token 旁边放一条 4096 token 时，短的仍按 512 算。4096 token 的尾段也按它自己的 chunk 算。路由专家的宽度用同一个单独长度，不用这一步所有行加在一起的宽度。能在一个 chunk 里读完的提示不会被切开。比 chunk 更长的提示按 64 token 对齐切开，没读完的一段至少 128 token。GDN 从这一段的第一个 token 起按 64 个一组往下扫，不满 128 个就不会走 tensor-core 那条扫描。单独读一条长提示时，这些组落在 64 的倍数上。从错开的位置开始，扫到的 token 和单独读的不一样，给稠密乘法补零也改不了这个分组。三条 4096 token 在 1024 的 chunk 里，每条是 320。512 token 旁边放两条 4096 时，对齐之后会空出 64 行。这 64 行补给较长的那一段，变成 384，另一段仍是 128。三条一样长的仍是 320，因为把空行只补给其中一条会让它们的长度不再一样。每条提示仍各有一份快照，decode 还是一次只接一条。长提示可以分几步读，下一步从已经写下的 KV 接着算。不写这个参数时，还是一次读一条。只有一条请求在等时，等一小段（`--prefill-batch-wait`，默认 0.02 秒）后仍按单条 prefill 走。这个参数不能和 `--mtp`、`--dflash2`、`--layer-split`、Loop、`--parallel` 一起用。快照版本仍是 1。GPU 上还要对一次：128 或 512 旁边放两条 4096；128、512 和一条或两条 4096；三条 4096；两条 4096；512 旁边放 128；512 旁边放 4096；128 旁边放 4096，两种顺序；以及关掉这个参数时的 1P1D、MTP、按层拆分和 DFlash2。

请求体是 token id，不是原文。路由器不带分词器。

```sh
curl -s http://127.0.0.1:8090/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3,4],"max_tokens":32,"temperature":0}'
```

`"stream": true` 时，每采样一个 token 就发给客户端。正文是 `text/event-stream`。默认的单条 prefill 会在导出快照之前先打出第一个 token，这一条会成为流里的第一个事件。后面 decode 的每个 token 各是一个事件。最后一个事件带 `finish_reason`、`usage` 和 `edp`，然后是 `data: [DONE]`。不写 `stream`，或写 `"stream": false`，仍是回答结束后的一段 JSON。已经发出 token 之后，交接或 decode 失败，流以 `error` 结束，并且没有 `finish_reason` 为 `stop` 或 `length`。还没有 token 就失败时，仍是原来的 HTTP 错误和一段 JSON。`--edp-prefill-batch` 会在该条提示的快照推送之后才打出 token，流在读到这一行时发送。

`temperature` 为 0 时，第一个 token 在 prefill 上取，后面的在 decode 上取，两边都是贪心，才有机会和单进程的 id 一致。带 MTP 或 DFlash2 时也是这样：投机解码不该改变 temperature 0 的 id。温度大于 0 时，decode 自己重新抽样，后面的 id 不会和单进程逐个相同。对照命令是 `python3 tools/edp/parity_temp0.py`，不加 drafter、加 `--mtp 文件.strata`、或加 `--dflash2 pack`，三种各对一次单进程。这里没有速度数字。

CUDA 13、RTX 5090（sm_120）上，`tools/edp/build_q4lite_cuda.sh` 会带上 `-DQ4LITE_BW_Q4=ON`（和 CUDA 13 的安装包一样；不设 `STRATA_NV_Q4` 时仍是原来的核）。同步之前那次检查印出的版本是 `strata-q4-lite 0.1.75.2`。`q4_edp_format_test` 通过。若容器里 `/dev/nvidiactl` 能看见但 `open` 返回 EPERM，并且没有挂上 `/dev/nvidia-caps` 和 `/proc/driver/nvidia/capabilities`，CUDA 仍然没有设备，进程里改不了。RadixArk 的 NVFP4 safetensors 目录不是这个程序要的 `.strata` 文件。权重和 GPU 都能用之后，温度 0 的对照是 `python3 tools/edp/parity_temp0.py --model 模型.strata --ple-gguf PLE.gguf --kv int8`。对不上就留下 `ERR`、commit 和两条命令。这里没有速度数字，请不要把某一次运行写成已经测过的 tok/s。

注意力 K/V 的每 token 字节数仍以 [QWEN4_35B.md](QWEN4_35B.md) 为准（int8 为每 token 10560 字节，10 层合计）。`--kv nvfp4` 的注意力池是每 token 5760 字节，每层再加 8 字节全局 scale，布局见 [KV_NVFP4.md](KV_NVFP4.md)。30 层 GDN 另有 62,914,560 字节循环状态和 2,949,120 字节卷积历史，与提示长度无关，再加上 indexer 和 PLE。这是缓冲区大小，不是速度。
