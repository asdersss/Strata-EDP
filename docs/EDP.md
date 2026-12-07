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
| Hand-off | The prompt state moves over TCP on `127.0.0.1`. The bytes are the GDN state, the attention K/V for the tokens already read, the indexer state, and the PLE history. See the layout note below |
| Router | `strata edp serve` speaks HTTP on localhost. The body is token ids. One request at a time |

Not wired, and left as they are:

- The `strata` program that serves Unsloth GGUF Qwen4 (`qwen4exp` in the main engine). Use a single engine for that file, or [split serving](SPLIT_SERVE.md) only if you already run that program and have checked it yourself. This page does not claim that path.
- Mac Metal, the SYCL port of the q4 mixers, MTP (`--mtp`), the Loop file, pictures, and `--parallel`.
- A second machine, RDMA, or a fabric. The TCP frame is the v1 transport so a faster one can replace it later without a new snapshot layout.
- Overlap: the next prompt is not read while the current answer is still being written.
- Token text. The router does not load the tokenizer. You send ids and you get ids back.

## What you need on the test machine

Two workers, each able to hold the whole model (this is not a layer split). A GPU build of `strata-q4-lite`.
The same model file, the same `--kv`, and a context on the decode worker at least as long as the prompt.
No measurements are published here. When you run it, keep the command, the commit, and whether the token ids matched a single engine.

## Start

`strata edp serve` starts both workers and the router. Do not start those two commands yourself as well: each one is a process the router owns, and it talks to them on stdin. The flags beside `--edp-role` are the ones a single engine already uses. Put each worker on its own card with `--gpu`. Leave MTP and the Loop file off. This example is the shape of the command, not a timed recipe.

Check the commands without starting anything:

```sh
strata edp plan \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768"
```

Then start it. The router waits until both workers have printed `READY`, and listens on localhost:

```sh
strata edp serve \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --host 127.0.0.1 --port 8090 --kv int8
```

`--kv` on the router is optional. When you set it, a hand-off whose format differs is refused.
`--api-key` asks HTTP clients for `Authorization: Bearer <key>`. The KV socket has no key of its own; it accepts only loopback.

## Send a request

`POST /v1/completions` or `POST /v1/edp/generate`. `prompt` is a list of token ids from the same tokenizer the single-engine server uses. `text` in the response repeats those answer ids as decimal numbers so a client that only prints text is not blank. `token_ids` is the list.

```sh
curl -s http://127.0.0.1:8090/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3,4],"max_tokens":32,"temperature":0}'
```

`GET /health` returns `{"edp":"qwen4-35b-a3b","status":"ok"}`.

Temperature 0 is the setting to compare against one engine. The first token is sampled on the prefill worker. Later tokens are sampled on the decode worker. With temperature 0 both are greedy, so the ids can match a single engine. With temperature above 0 the decode worker starts a fresh random stream, so the rest of the answer will not match one process token for token.

A request of one token never calls the decode worker. An end-of-text id (`248046` or `248044`, unless you passed `--eos`) stops there too.

## What moves in the hand-off

After the prompt has been read, and before the first answer token is fed back in:

- every GatedDeltaNet layer: the recurrent state and the conv history (fixed size, not one copy per token)
- every full-attention layer: the K/V prefix for the prompt tokens, in the worker's `--kv` format, plus the indexer tail, dead key, pooled keys and block position
- the PLE conv history and the last two token ids

The published per-token K/V sizes in [QWEN4_35B.md](QWEN4_35B.md) are only the attention pools (10 layers). The hand-off is larger because of the GDN state, the indexer and the PLE history. At int8 the attention pools are 10,560 bytes per token. On top of that, the 30 GDN layers are 62,914,560 bytes of recurrent state (30 × 32 × 128 × 128 × 4) and 2,949,120 bytes of conv history (30 × 8192 × 3 × 4), whatever the prompt length. Those figures are sizes of the buffers, not a speed.

The decode worker checks the model tag `Q4A3`, the layer count, `--kv`, the GDN and PLE sizes, and each section. A mismatch is `ERR` and the worker drops the resident state.

## What to run when the GPU machine is ready

No GPU run was done for this change. A useful first check, temperature 0, same files and the same `--kv` on all three processes:

1. One normal `strata-q4-lite --serve` (no `--edp-role`). Send a short prompt and a longer one. Save the answer ids.
2. `strata edp serve` as above. Send the same ids.
3. The answer ids should match. If they do not, keep the `ERR` line, the commit, and both commands. Do not treat a mismatch as a speed result.
4. Then a long prompt on the prefill card while the decode card is writing another answer is the case this split is for. This version does not overlap those two jobs; it only keeps them off each other's GPU.

Build the worker before that: CUDA or HIP, the same way [QWEN4_35B.md](QWEN4_35B.md) builds `strata-q4-lite`. The layout test `q4_edp_format_test` does not need a GPU. The Python tests under `terminal/serve/test_edp.py` do not either.

## Limits

- One request at a time. A second HTTP call waits.
- The prefill worker forgets the prompt after the push. The decode worker can continue a prompt that extends what it holds; this router sends a fresh hand-off every call.
- The hand-off is copied to host RAM and then over TCP. A long context needs that much free RAM on the machine, twice for a moment (the blob, and the socket buffer).
- One section cannot be larger than 4 GiB. A Qwen4 context of about a million tokens stays under that for the pools above.
- Pictures, MTP, the Loop file, and `--parallel` are refused when `--edp-role` is set.
- Failed import clears the decode worker. The next request needs a new hand-off.

## 中文

这一页只讲 Qwen4-35B-A3B，而且只有你加上 `--edp-role` 时才会走拆分。平常的 `strata-q4-lite --serve` 还是原来的单进程。

EDP 在这里就是 prefill / decode 拆开：一个进程读提示，一个进程往下写。提示读完后的状态（GDN 的循环状态和卷积历史、10 层全注意力的 K/V、indexer、PLE 历史）通过本机 `127.0.0.1` 的 TCP 交给 decode。没有 RDMA，也没有跨机器。以后可以换传输，快照的格式不用改。

已经接上的是 `strata-q4-lite`（Compact / Balanced / Ultra 这类 `.strata`，以及这个程序原本就要的 PLE GGUF）。没有接上的是：主程序 `strata` 上的 Unsloth GGUF、Mac Metal、SYCL 的 q4 mixer、MTP、Loop、图片、`--parallel`。主引擎里已有的 [split serving](SPLIT_SERVE.md) 是另一条路，这里没有改它，也不把它当成 Qwen4 的 EDP。

两个进程都要装得下整个模型。`--kv`、模型文件要一致。decode 的上下文不能短于这条提示。`strata edp serve` 会自己拉起下面两条引擎命令，不要再手动各启动一次。

```sh
strata edp serve \
  --prefill-cmd "./strata-q4-lite --serve --edp-role prefill --gpu 0 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --decode-cmd "./strata-q4-lite --serve --edp-role decode --gpu 1 --model Qwen4-35B-A3B-Compact.strata --ple-gguf Qwen4-35B-A3B-PLE-Q4.gguf --kv int8 --max-context 32768" \
  --host 127.0.0.1 --port 8090 --kv int8
```

请求体是 token id，不是原文。路由器不带分词器。

```sh
curl -s http://127.0.0.1:8090/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[1,2,3,4],"max_tokens":32,"temperature":0}'
```

`temperature` 为 0 时，第一个 token 在 prefill 上取，后面的在 decode 上取，两边都是贪心，才有机会和单进程的 id 一致。温度大于 0 时，decode 自己重新抽样，后面的 id 不会和单进程逐个相同。

GPU 上的对照还没有做。机器就绪后：同一份模型、同一个 `--kv`、温度 0，先跑一个不带 `--edp-role` 的引擎，再跑上面的拆分，比较答案 id。对不上就留下 `ERR`、commit 和两条命令。这里没有速度数字，请不要把某一次运行写成已经测过的 tok/s。

注意力 K/V 的每 token 字节数仍以 [QWEN4_35B.md](QWEN4_35B.md) 为准（int8 为每 token 10560 字节，10 层合计）。30 层 GDN 另有 62,914,560 字节循环状态和 2,949,120 字节卷积历史，与提示长度无关，再加上 indexer 和 PLE。这是缓冲区大小，不是速度。
