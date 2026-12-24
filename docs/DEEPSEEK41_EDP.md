# DeepSeek-V4.1-Flash prefill/decode (EDP)

Opt-in. A normal `basalt --serve` (or `strata_dsv41.py` without EDP) is unchanged.
Qwen4 EDP and `strata launch` are unchanged.

This page covers steps 1–7 of the DeepSeek feature list: hand KV/running state from a
prefill worker to a decode worker, optional batch prefill on the prefill role, streaming
output plus CRC timing on the hand-off, optional concurrent decode on the decode role,
multi-P multi-D through the same router pool as Qwen4 EDP, the KV / long-context
investigation, the attention indexer investigation, and an opt-in prefix cache on the
prefill worker.

## KV formats

`--kv` on a DeepSeek worker is `fp8` (default) or `fp16`. `basalt deepseek41` and
`edp_cli.py serve` refuse any other value, including Qwen's `nvfp4`.
`edp_cli.py plan` does not check `--kv`. Under `fp8`, window rows stay E4M3 and
the compressed latent / index-key rows are already E2M1 (`kv=fp8+fp4`). That
packing is DeepSeek's compressed MQA cache, not Qwen's full-attention
`--kv nvfp4` pools. There is no narrower CLI format than `fp8` on this engine.
On pro6000, `fp16` reserved about 3.30× the `fp8` KV room. Keep `--kv fp8`.
Measured fit, memory, correctness and throughput are in the step 5 section below.

## Shape

| Role | Flag | Behaviour |
| --- | --- | --- |
| Prefill | `--serve --edp-role prefill` | Reads the prompt, samples one answer token, pushes a DS41 snapshot on localhost TCP, stops |
| Prefill batch | add `--edp-prefill-batch N` (2–16) | One prefill worker reads up to N waiting prompts. Prompt bodies share one pass through the layers, split so a pass holds at most 8192 body tokens. Attention, Engram and KV stay inside each prompt. The first answer tokens are then sampled in one `decode_batch`. One snapshot per prompt. If the packed pass has no room, those prompts are read one at a time |
| Decode | `--serve --edp-role decode` | Pulls the snapshot, arms the prompt ids, continues generation |
| Decode batch | add `--edp-decode-batch N` (1–64) | N>1 is a continuous pump. One decode worker holds up to N imported snapshots. A free slot can take a new hand-off while other slots are still decoding (`BGEN` / `BT` / `BDONE`). A further `EDP_PULL` while every slot is held is refused with `EDP_FULL`. 1 (default) is one sequence with `GEN` / `T` / `DONE` |
| Off | omit `--edp-role` or `off` | Single-engine serve |

The snapshot uses the same EDP1 envelope as Qwen4 EDP, with model tag `DS41`.
Payload: DeepSeek running state (window rings + compressor) and compressed K/V
layers from `save_cells`. Version stays 1.

`--spec` defaults to 0 under `--edp-role` (plain decode). Pass the same `--spec N`
(`N >= 2`) on **both** the prefill and decode commands to opt in to DSpark. The
prefill worker then flushes target features into that session's drafter rings and
adds optional sections after the KV layers: kind 3 (meta: `--spec`, stage count,
window slots, latent width, `ring_pos`) and kind 4 (one fp16 ring per DSpark stage).
Decode restores those rings after the KV and running state and does not reset that
window. Token ids cannot rebuild the rings. A `--spec 0` blob has none of those
sections and still loads. The pack must contain `dspark/gguf`; if it does not, the
worker refuses `--spec >= 2`. Native 1214 conversion is specified to include that
section; whether a given file on disk has it is not assumed here.

DSpark drafts at most 8 slots in one GPU pass (`kDsparkMaxBatchSlots`). Continuous
decode can hold 64 snapshots with or without `--spec`. When `--edp-decode-batch`
is above 8 and `--spec >= 2`, each draft step runs in groups of 8.
A verify step may hold at most 64 rows. `--spec 6` windows are up to 6 rows, so
the decode pump splits a wide speculative batch into groups that fit.

Transport and control lines match Qwen4 EDP (`edp_push=`, `EDP_PULL`, `EDP_ARM`,
`EDP_KV`, `EBATCH`, `EITEM`, `T`, `DONE`, `READY`), so `terminal/serve/edp_router.py` can own the workers.
N>1 decode adds `BGEN`, `BSTOP`, `BT` and `BDONE` on the decode role. `EDP_NEED_ARM`
and `EDP_OK` then carry the slot. `GEN` and `EBATCH_DECODE` are refused on that worker.
A finished slot prints `BDONE` and frees at once, so the next request can reuse the
lowest free index. Qwen4 EDP still keeps decode one sequence per worker unless that
decode command sets the DeepSeek flag.

## Start

Build the engine as in [DEEPSEEK41_PRO6000.md](DEEPSEEK41_PRO6000.md). Peer mode
is still at most five cards per process. Each worker loads its own copy of the pack.
Repeat `--prefill-cmd` and `--decode-cmd` for a pool. Any free prefill can hand off to
any free decode. The cards of every worker must be disjoint: `--gpu 0,1,2,3` names four
cards, so `plan` warns when another worker also names one of them.

On an 8-card host the layout that keeps experts in VRAM with `--diag-tier-ram 0` is one
4-card prefill and one 4-card decode (1P1D). Two 4-card peers need 16 cards. A 2-card
or 3-card peer starts and generates, but leftover experts go to file/SSD, so 2P2D,
1P2D and 2P1D do not keep experts in VRAM on this host. See the fit table below.
Multi-P multi-D stays off unless the host has disjoint 4-card sets for every worker.

Check the plan (no processes started):

```sh
python3 engine/dsv41/edp_cli.py plan \
  --prefill-cmd "./engine/third_party/basalt/bin/basalt --serve --edp-role prefill \
    --model /path/to/DeepSeek-V4.1-Flash-1214-01.basalt --gpu 0,1,2,3 --gpu-mode peer \
    --ple-io direct --spec 0 --max-context 8192 --kv fp8 --stop-eos --diag-tier-ram 0" \
  --decode-cmd "./engine/third_party/basalt/bin/basalt --serve --edp-role decode \
    --model /path/to/DeepSeek-V4.1-Flash-1214-01.basalt --gpu 4,5,6,7 --gpu-mode peer \
    --ple-io direct --spec 0 --max-context 8192 --kv fp8 --stop-eos --diag-tier-ram 0"
```

A 2P2D plan (needs 16 cards, one 4-card peer per worker):

```sh
python3 engine/dsv41/edp_cli.py plan \
  --prefill-cmd "… --gpu 0,1,2,3 …" \
  --prefill-cmd "… --gpu 4,5,6,7 …" \
  --decode-cmd  "… --gpu 8,9,10,11 …" \
  --decode-cmd  "… --gpu 12,13,14,15 …"
```

Then serve. The helper sets `--family deepseek41`, `--kv fp8` and EOS id `1`:

```sh
python3 engine/dsv41/edp_cli.py serve \
  --prefill-cmd "…" \
  --decode-cmd "…" \
  --host 127.0.0.1 --port 8090 --kv fp8
```

For batch prefill, add `--edp-prefill-batch 2` (or up to 16) on the **prefill** command only.
`strata edp plan` / `edp_cli.py plan` then prints `prefill_batch`. A lone waiting request still uses the single-prompt path after `--prefill-batch-wait` (0.02 s unless you set it). Two or more waiting prompts start as soon as they are queued; the wait is only to catch a second arrival when one prompt is alone. Leave the flag off when first-token latency for a small concurrent wave matters more than packing: each packed prompt waits for the whole group, and attention still runs per prompt.
A request that arrives while a packed prefill is running joins the next batch. The same flag on a single-engine `basalt --serve` (no `--edp-role`) packs waiting `BGEN` prompts the same way. `--spec` 2 or higher on that single engine keeps the ordinary one-prompt admission.

For concurrent decode, add `--edp-decode-batch 2` (or up to 64) on the **decode** command only.
The plan prints `decode_batch`. N=1 keeps the single-GEN path. N>1 does not wait to form a
closed batch: each ready hand-off waits for a free slot, then the router sends `EDP_PULL`,
`EDP_ARM` and `BGEN` for that slot and reads that slot’s `BT` / `BDONE`. Another request may
pull into a different free slot while the first is still decoding. `--decode-batch-wait` is
kept and is not required for admission.

`POST /v1/completions` with `"prompt": [<token ids>]` as for Qwen4 EDP.
Temperature 0 is the path that can match a single `basalt` process.

`"stream": true` is server-sent events, same shape as Qwen4 EDP. On the default
single-prompt prefill, the worker prints `T <id>` before it exports the snapshot, so
the client can see the first token before export, transfer or import finish. Without
`stream`, or with `"stream": false`, the answer is still one JSON object after decode
finishes. A hand-off or decode failure after a token was already sent ends the stream
with an `error` object and `data: [DONE]` (no `finish_reason` of `stop` or `length`).
`--edp-prefill-batch` still prints each prompt's token after that prompt's push.

### Snapshot CRC

The DS41 trailer is IEEE CRC-32 (zlib polynomial). The engine already computes it with
slicing-by-8 (same algorithm as Qwen4's `edp_crc32`). Import calls `open` once, so the
trailer is not verified a second time inside the worker. The router still checks with
`zlib.crc32` before it hands the blob to decode. On a ~2.9 MiB hand-off that CRC is a
small share of export and transfer; the values are unchanged. Prefill and decode logs
print export, crc, transfer and import times in milliseconds.

## GPU memory (pro6000, measured)

Hardware: 8× RTX PRO 6000 Blackwell, 97887 MiB each. Pack:
`DeepSeek-V4.1-Flash-1214-01.basalt` + part `02`. Commit of the binary under test:
the EDP branch after rebuild (`basalt` v0.11.0).

Single-engine peer (no EDP), prompt `"Reply with the word ready."`, `--max-new 8`:

| Layout | nvidia-smi peak (MiB) | VRAM experts | RAM experts |
| --- | --- | --- | --- |
| 5-card `0,1,2,3,4` | 0: 96498, 1: 8030, 2–4: 90650 each | 84.75 GiB, 121/384 (32%) | **0.0 GiB (0/384)** |
| 4-card `0,1,2,3` default | 0: 96250, 1: 83122, 2–3: 96658 | 84.75 GiB, 121/384 (32%) | **2.1 GiB (3/384)** |
| 4-card `0,1,2,3` `--diag-tier-ram 0` | 0: 11616, 1: 83118, 2–3: 96654 | 2.10 GiB, 3/384 (1%) | **0.0 GiB (0/384)** |

4-card expert cards sit near the device limit (~94 GiB of 95.6 GiB) on the
**default** placement. The 2.1 GiB RAM spill is placement, not a hard VRAM
limit. Basalt `plan_homes()` prefers RAM when host RAM is roomy: peers take
homes first, main-card homes stay 0, and leftovers go to RAM. The main card
then holds copies of experts homed on the peers (121 of 384).

`--diag-tier-ram 0` (same 4-card peer, same ready prompt) moved those leftovers
onto the main card. Homes: `main card 3, second card 381, RAM 0, file 0; main
card copies 0`. VRAM expert tier `2.10 GiB, 3 of 384`. RAM expert tier
**0.0 GiB (0/384)**. nvidia-smi peaks: GPU0 **11616** MiB, GPU1 83118, GPU2/3
96654. Default on the same run: homes `main card 0, second card 381, RAM 3,
file 0; main card copies 121`; VRAM `84.75 GiB, 121/384`; RAM `2.1 GiB`;
peaks GPU0 96246, GPU1 83120, GPU2/3 96656. Token ids `[3793, 1]` matched.
That prompt stops after 2 tokens, so those runs are not a 256-token decode
benchmark.

EDP 4+4 with `--diag-tier-ram 0` on both roles (prefill `0–3`, decode `4–7`):
each worker homes `main 3, second 381, RAM 0`; snapshot 2 911 936 bytes;
`token_ids: [3793, 1]`.

Peer width with `--diag-tier-ram 0` (single engine, `--kv fp8`, `--max-context 4096`,
`--spec 3`, `--greedy`; short 32-in / 8-out). A width fits only when RAM experts and
file experts are both 0. Peaks are `nvidia-smi` MiB after that generation:

| Width | GPUs | peak MiB | homes (main / second / RAM / file) | fits |
| --- | --- | --- | --- | --- |
| 2-card | `0,1` | 87576, 96548 | 102 / 133 / 0 / **149** | no |
| 3-card | `0,1,2` | 87588, 96544, 96542 | 102 / 266 / 0 / **16** | no |
| 4-card | `0,1,2,3` | 16580, 83128, 96664, 96662 | 3 / 381 / 0 / 0 | yes |

2-card: warning `5960 experts on SSD (104.4 GiB)`. 3-card: warning
`640 experts on SSD (11.2 GiB)`. `--diag-tier-ram 0` kept RAM experts at 0 on every
width; the leftover went to file. Two 4-card peers already use all 8 GPUs, so no
multi-P multi-D layout on this host keeps experts in VRAM.

### 1P1D 4+4 baseline, `--spec 3`, decode batch 32

Prefill GPUs `0–3`, decode `4–7`, packed prefill off, distinct prompts about
1024 in / 256 out. Each cell is the median of 3 measured waves after one warmup.
Binary `v0.11.0 (063cd8fdb4)`. Failures 0 at every concurrency.

| conc | output tok/s | TTFT med ms | TTFT p95 ms | failures |
| --- | --- | --- | --- | --- |
| 1 | 133.22 | 545.23 | 545.23 | 0 |
| 4 | 219.73 | 1249.21 | 1837.30 | 0 |
| 8 | 266.70 | 2012.65 | 3370.74 | 0 |
| 16 | 331.33 | 3820.79 | 6842.38 | 0 |
| 32 | 375.70 | 7426.10 | 13488.48 | 0 |
| 64 | 398.17 | 14612.04 | 28872.69 | 0 |

Greedy `--spec 3`, 4 prompts of 256 tokens, 8 new tokens: decode batch 32 matched
serial. First tokens `19000, 19697, 20394, 271`. Sweep peaks at concurrency 64,
GPUs 0–7: 20884, 81858, 95242, 95236, 21056, 81844, 95202, 95202. After the run
all 8 GPUs were idle at 2 MiB and 0% util.

### KV formats and long context (step 5)

Hardware: 8× RTX PRO 6000 Blackwell, 97887 MiB each. Pack:
`DeepSeek-V4.1-Flash-1214-01.basalt` + part `02`. Binary `v0.11.0 (063cd8fdb4)`.
Router `f266c20d46abf739737a87f14cd90cadc707cabe`. Flags on these loads:
`--diag-tier-ram 0`, `--gpu-mode peer`, `--ple-io direct`, `--greedy`, `--spec 3`,
`--peer-reserve-mib 2048,2048,2048`. Homes on every fit below: main 9 /
second 375 / RAM 0 / file 0. Artifacts: `/tmp/dsv41-bench/pr25/` on pro6000.
The numbers in this section were checked against those files.

`basalt --kv nvfp4` exited 2: `--kv nvfp4: invalid value; accepted: fp8 (default), fp16`.
`edp_cli.py serve --kv nvfp4` exited 2: `--family deepseek41 --kv must be fp8 or fp16`.
`edp_cli.py plan --kv nvfp4` exited 0 and did not check `--kv`. Load lines:
`fp8` → `kv=fp8+fp4`; `fp16` → `kv=fp16`. The engine refused `--max-context 1048577`:
`--max-context 1048577 is past the model's maximum context of 1048576 tokens`.

Single-engine 4-card `0–3`, short 32-in / 8-out. Caches are reserved at load.
`kv_room` is the INFO byte count for that reservation. nvidia-smi peaks move
little because expert weights dominate. Both formats fitted every context
through the model maximum. GPUs 4–7 stayed at 2 MiB on the single-engine points.

| `--max-context` | fp8 peak MiB GPU 0–3 | fp8 cache | fp8 `kv_room` B | fp16 peak MiB GPU 0–3 | fp16 cache | fp16 `kv_room` B |
| --- | --- | --- | --- | --- | --- | --- |
| 4096 | 20890, 81836, 95206, 95208 | 0.00 GiB | 4063232 | 20894, 81840, 95212, 95210 | 0.01 GiB | 13402112 |
| 8192 | 20890, 81840, 95212, 95210 | 0.01 GiB | 8126464 | 20896, 81840, 95212, 95210 | 0.02 GiB | 26804224 |
| 16384 | 20888, 81834, 95212, 95210 | 0.02 GiB | 16252928 | 20900, 81836, 95212, 95210 | 0.05 GiB | 53608448 |
| 32768 | 20894, 81836, 95210, 95208 | 0.03 GiB | 32505856 | 20894, 81838, 95214, 95210 | 0.10 GiB | 107216896 |
| 65536 | 20896, 81832, 95206, 95208 | 0.06 GiB | 65011712 | 20922, 81838, 95212, 95210 | 0.20 GiB | 214433792 |
| 131072 | 20896, 81836, 95212, 95210 | 0.12 GiB | 130023424 | 20926, 81838, 95210, 95208 | 0.40 GiB | 428867584 |
| 262144 | 20906, 81836, 95208, 95210 | 0.24 GiB | 260046848 | 20912, 81836, 95212, 95210 | 0.80 GiB | 857735168 |
| 524288 | 20954, 81840, 95212, 95210 | 0.48 GiB | 520093696 | 20928, 81836, 95208, 95210 | 1.60 GiB | 1715470336 |
| 1048576 | 20960, 81834, 95212, 95208 | 0.97 GiB | 1040187392 | 20972, 81836, 95214, 95214 | 3.20 GiB | 3430940672 |

Longest load that fitted with experts in VRAM: **1048576** for `fp8` and for
`fp16`. EDP 1P1D 4+4 `--kv fp8 --max-context 1048576`: both roles READY, homes
RAM 0 file 0, short completion 8 tokens. Peaks GPU 0–7: 20906, 81836, 95210,
95210, 18740, 81826, 95202, 95202. These fits used a short prompt. A prompt that
fills 1M tokens was not run.

Greedy serial 4-card, `--spec 3`, 4 prompts × 256 in / 8 out. `fp8` against a
second `fp8` pass: all 4 sequences matched. `fp16` against `fp8`: first tokens
`19000, 19697, 20394, 271` matched. Prompts 0–2 matched in full. Prompt 3
diverged from index 4: `fp8` `[271, 372, 223, 3442, 9090, 10, 19, 1923]`,
`fp16` `[271, 372, 223, 3442, 3036, 3303, 271, 15]`.

1P1D 4+4, `--kv fp8`, `--spec 3`, decode batch 32, packed prefill off,
`--max-context 8192`, about 1024 in / 256 out. Median of 3 measured waves after
one warmup. Failures 0.

| conc | output tok/s | TTFT med ms | TTFT p95 ms | failures |
| --- | --- | --- | --- | --- |
| 1 | 131.75 | 529.84 | 529.84 | 0 |
| 4 | 217.57 | 1217.56 | 1871.31 | 0 |
| 8 | 259.79 | 2128.00 | 3485.75 | 0 |
| 16 | 329.25 | 3923.09 | 6810.28 | 0 |
| 32 | 370.90 | 7411.42 | 13465.28 | 0 |

Concurrency 32 peaks, GPUs 0–7: 20882, 81858, 95242, 95236, 20224, 81844,
95202, 95202.

Longer point, same layout, 8192 in / 256 out, `--max-context 16384`. Failures 0.

| conc | output tok/s | TTFT med ms | TTFT p95 ms | failures |
| --- | --- | --- | --- | --- |
| 1 | 79.68 | 1750.81 | 1750.81 | 0 |
| 4 | 129.36 | 4022.01 | 6176.10 | 0 |

Peaks at that 8192/256 concurrency 4, GPUs 0–7: 23874, 82000, 95388, 95270,
19030, 81842, 95200, 95200.

The earlier concurrency-64 cell on this page is 398.17 tok/s with TTFT median
14.6 s. On this step-5 concurrency-32 run, the three measured waves had first
request TTFT 1028, 527 and 1057 ms and last request TTFT 13648, 14302 and
14134 ms. Timed prefill `PP` for 1024 tokens: n=244, median 401 ms, min 364 ms,
max 746 ms. Packed prefill was off and there was one prefill worker, so later
requests waited in line. Prefill of one 1024-token prompt stayed about 0.4 s.
This step did not change the scheduler.

Keep `--kv fp8` as the default. `fp16` fitted the same contexts here, reserved
about 3.30× the KV bytes, and one of four greedy prompts diverged after the
first tokens. After these runs all 8 GPUs were idle at 2 MiB and 0% util.

### Attention indexer (step 6)

DeepSeek-V4.1-Flash uses a sparse attention indexer. It is not Qwen4 QSA. Layers
0–1 are window-only. Compressed layers attend a 128-token window plus up to 512
selected compressed rows. Index-source layers are 2, 8, 14, 20, 24, 28, 32 and
36. Layer 20 also picks 2048 candidate blocks of 8 rows for later layers
(Level2). Other compressed layers reuse the latest source’s ids. The engine
already scores with MXFP4 tensor cores under `--kv fp8`. There is no separate
`indexer ms` log line: the live split is `prefill chunk of N tokens: attention
… ms, ffn … ms, engram … ms`. Attention includes projections, compressor,
indexer and sparse MQA.

Measured on pro6000, binary `v0.11.0 (063cd8fdb4)`, single-engine 4-card `0–3`,
`--kv fp8`, `--spec 3`, `--diag-tier-ram 0`, `--peer-reserve-mib 2048,2048,2048`,
`--max-context 16384` (16384-token prompt used `--max-context 65536`). One
warmup, then two measured prefills, `--max-new 8`. Artifacts:
`/tmp/dsv41-bench/pr26/` on pro6000. The numbers below were checked against
those files. Chunk times do not add up to `PP`; `PP` is the wall number.

| prompt | PP ms | attention ms | ffn ms | engram ms | other ms | attention / PP |
| --- | --- | --- | --- | --- | --- | --- |
| 1024 | 484 / 461 | 57 / 57 | 317 / 308 | 72 / 51 | 85 / 63 | 11.8% / 12.4% |
| 8192 | 1697 / 1728 | 341 / 341 | 822 / 793 | 140 / 126 | 170 / 161 | 20.1% / 19.7% |
| 16384 | 2890 / 2843 | 603 / 604 | 1453 / 1488 | 208 / 284 | 258 / 322 | 20.9% / 21.2% |

Example 8192 line: `prefill chunk of 8191 tokens, 5523 of them to layer 20:
attention 341 ms, ffn 822 ms, engram 140 ms`. At 1024, attention is 57 ms of a
~470 ms prefill. At 8192 and 16384, FFN is still about 2.3–2.4× attention.
Attention includes the indexer, so the indexer cannot be a larger share than
that bucket. No indexer kernel change is kept: attention is a minority of
prefill at the lengths we care about.

Greedy 1P1D 4+4, `--kv fp8`, `--spec 3`, 4 prompts × 256 in / 8 out: first
tokens `19000, 19697, 20394, 271`, matching the previous fp8 output. A second
pass matched.

1P1D 4+4, `--kv fp8`, `--spec 3`, decode batch 32, packed prefill off,
`--max-context 8192`, about 1024 in / 256 out. Median of 3 measured waves after
one warmup. Failures 0.

| conc | output tok/s | TTFT med ms | TTFT p95 ms | failures |
| --- | --- | --- | --- | --- |
| 1 | 119.47 | 516.59 | 516.59 | 0 |
| 4 | 221.21 | 1304.00 | 1909.12 | 0 |
| 8 | 258.65 | 2037.18 | 3421.12 | 0 |
| 16 | 333.85 | 3980.70 | 6934.06 | 0 |
| 32 | 364.89 | 7350.26 | 13427.48 | 0 |

The high-concurrency TTFT is queueing on one prefill worker: c1 TTFT is about
517 ms, c32 median 7.4 s and p95 13.4 s. Speeding the indexer would not remove
that wait. An 8192-in / 256-out throughput sweep was not run: attention was
already a minority of the 8192-token prefill. After the run all 8 GPUs were
idle at 2 MiB and 0% util. The prefix cache is the next section.

### Prefix cache (step 7)

Before this flag, DeepSeek EDP did not reuse a prompt. Single-engine
`basalt --serve` can keep a conversation with `--prompt-cache` (default 6).
`--edp-role` forces `--prompt-cache 0`. Each prefill called `kv_trim(0)` and
read the prompt from token 0, so compressed rows, indexer keys, Engram history
and DSpark rings were rebuilt every request. The router can prefer a worker
whose last prompt shares a token prefix, but that worker had already dropped
its KV.

`--edp-prefix-cache` is off by default. It needs `--serve --edp-role prefill`.
The decode role refuses it, and so does `--edp-prefill-batch` above 1. After a
successful hand-off the worker keeps its KV. A miss (or `GEN ... resume=0`)
reads the body once with prompt skip on, then saves one checkpoint at the body
end: window rings, the compressor, and DSpark rings when `--spec >= 2`. At most
32 end checkpoints are kept. The next prompt resumes only when its token ids
match a saved end checkpoint exactly, then reads only a longer tail. A shorter
shared prefix than the previous prompt misses and fills from token 0. With the
flag off, the prefill worker still trims KV and reads each prompt from token 0.

#### First measurement (mid-grid checkpoints, skip off)

The first build (`cebb4d399241599e8e77781f853dfc859e2c9ee0`, binary
`v0.11.0 (cebb4d3992)`) turned prompt skip off and saved every 2048 body tokens
so a 6144-of-8192 hit was legal. 1P1D, `--kv fp8`, `--spec 3`, decode batch 32,
packed prefill off, `--diag-tier-ram 0`, `--max-context 16384`, greedy.
Artifacts: `/tmp/dsv41-bench/pr26-prefix/` on pro6000.

Greedy 4×256 first tokens `19000, 19697, 20394, 271`; cache on matched cache
off. Shared B after a 6144-token shared prefix hit at 6144 and matched a cold
read of B (`45394, 1423, 1234, 28, 4961, 270, 16115, 32825`). B again hit at
8191. Concurrency-1, 64 out, 4 measured:

| cell | TTFT median ms | wall tok/s |
| --- | --- | --- |
| unique 2048, cache off | 895.81 | 51.46 |
| unique 2048, cache on | 892.76 | 50.52 |
| shared 8192, cache off | 1853.79 | 28.51 |
| shared 8192, cache on (fill + hits) | 1004.34 | 34.89 |

The fill of that shared cell took 2863.62 ms; the three hits had median
986.43 ms. Concurrency 8, shared 8192 in / 64 out: cache off TTFT median
7637.12 ms, 37.46 tok/s, wall 13.67 s; cache on 5660.58 ms, 57.45 tok/s, wall
8.91 s. After the fill: 13,361,484 checkpoint bytes in 4 snapshots; prefill
GPU0 18626 → 18656 MiB.

That fill was slower than the cold 1853.79 ms read because skip was off and
the body was split every 2048 tokens. Mid-grid checkpoints need skip off:
`may_save` refuses a position left short by skip. Stopping the fill at each
checkpoint with skip on still runs early short stops through every layer, so
fill stays near the slow path. The tree now keeps skip on and saves only the
body end so a miss matches a cold read. Exact repeats still hit. A 6144-of-8192
cross-suffix hit misses and refills.

#### End-only fill remeasure

On pro6000, commit `ed2f4ea3f185638b2b62277e5aebd45e04418bdb`, binary
`v0.11.0 (ed2f4ea3f1)`. Same 1P1D layout, `--kv fp8`, `--spec 3`, decode batch
32, packed prefill off, `--max-context 16384`, greedy. Artifacts:
`/tmp/dsv41-bench/pr27-fill-fixix/` on pro6000. GPUs were idle before the
rebuild and after cleanup. The pack was not changed.

Greedy 4×256 first tokens `19000, 19697, 20394, 271`. Cache on matched cache
off for all 8 tokens of each prompt. Failures 0.

| cell | TTFT ms |
| --- | --- |
| shared 8192, cache off, 4 measured median | 1886.18 |
| shared 8192, cache on, first fill | 1956.80 |
| shared 8192, cache on, exact-repeat hit median | 190.79 |
| 6144-of-8192 cross-suffix, cache on | miss, refill 1812.64 |
| unique 2048, cache off / on, c1 median | 903.74 / 894.50 |

The fill (1956.80 ms) is near the same-day cold median (1886.18 ms), not the
old 2863.62 ms. Hits landed at 205.01, 188.83 and 190.79 ms. After the fill
the worker held one snapshot of 3,352,656 checkpoint bytes. The 6144
cross-suffix missed (no resume at 6144); sending that prompt again hit.
Unique 2048 was not slowed. Unique 1024 in / 256 out at concurrency 8, cache
off: 273.88 tok/s, TTFT median 2104.16 ms.

Keep `--edp-prefix-cache` off by default.

#### Unique-prompt queue (no cheap win on this host)

Unique-prompt high-concurrency TTFT is still one 4-card prefill worker in line.
Packed prefill was slower than serial. Multi-P does not keep experts in VRAM on
eight cards. Export hold after the first token is small: on pro6000, binary
`v0.11.0 (cebb4d3992)`, cache off, ~1024-token prompts, median export 19.4 ms,
crc 6.0 ms, transfer 1.9 ms (sum 27.3 ms) against median PP 386 ms. Overlapping
CRC/TCP with the next prefill would cut only about 5–6% of c8–c32 queue TTFT
and needs a pipelined `DONE` protocol. Artifacts:
`/tmp/dsv41-bench/pr27-prefill-ttft/`.

Same-day unique 1024 in / 256 out, 1 warmup + 3 measured waves, 0 failures:

| conc | output tok/s | TTFT med ms | TTFT p95 ms |
| --- | --- | --- | --- |
| 1 | 132.89 | 544.8 | 544.8 |
| 4 | 216.70 | 1227.7 | 1815.0 |
| 8 | 266.23 | 2091.6 | 3479.1 |
| 16 | 331.94 | 3897.6 | 6830.3 |
| 32 | 373.67 | 7400.6 | 13447.9 |

An 8191-token cold PP was 1723 ms (attention 341, ffn 814, engram 126). FFN is
still the largest prefill slice. Keep `--edp-prefix-cache` off by default.
After these runs all 8 GPUs were idle at 2 MiB and 0% util.

### Prefill FFN multi-dequant (throughput pass)

Yang Liu asked to raise prefill throughput (input tokens/s) before decode.
The largest measured prefill cost is FFN. The STQ large-expert path used to
dequantize one expert at a time; one expert's gate/up tiles leave SMs idle.
The tree now batches up to four VRAM-resident large experts into
`exl3_dequant_*_f16_multi` (same kernel Qwen4 uses), then runs the same FP16
GEMMs. Peer-resident large experts on `--gpu-mode peer` do the same.
`--edp-prefix-cache` stays off by default. Packed prefill stays off unless a
later measure beats serial.

Same-day A/B on pro6000 (8× RTX PRO 6000), 1P1D 4+4, `--kv fp8`, `--spec 3`,
decode batch 32, packed prefill off, prefix cache off, `--diag-tier-ram 0`,
`--peer-reserve-mib 2048,2048,2048`, `--ple-io direct`, `--greedy --stop-eos
--eos-ids 129279`, `--max-context 16384`. Before: engine
`ed2f4ea3f185638b2b62277e5aebd45e04418bdb`, binary `v0.11.0 (ed2f4ea3f1)`.
After: engine `198144b1a95e913810f730cbab596240fe3dd984`, binary
`v0.11.0 (198144b1a9)`. Artifacts: `/tmp/dsv41-bench/pr28-prefill-ffn/` on
pro6000. GPUs were idle before each serve and after cleanup. The pack was not
changed.

Greedy 4×256, 8 tokens out: both binaries first tokens `19000, 19697, 20394,
271`. Failures 0. Full 8-token sequences matched.

c1 input tok/s is the median of `1000 * prompt_tokens / prompt_ms`. Under
concurrency it is the median wave of prompt tokens divided by wall seconds;
the per-request PP tok/s median is in parentheses. 1024-token c1 used 6
measured requests. 1024 concurrency used 2 measured waves. 8192 c1 used 4
measured requests. 8192 c8 used 1 measured wave. 8192 c16 and c32 used 2
measured waves. Chunk logs report 8191 tokens for the 8192 prompts.

| binary | len | conc | input tok/s | PP ms | attn | ffn | engram | other | hold ms | TTFT ms | fail |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 1024 | 1 | 2447.4 | 418.5 | 57.5 | 287.5 | 21.0 | 20.5 | 28.05 | 496.9 | 0 |
| after | 1024 | 1 | 2525.6 | 405.5 | 57.0 | 273.5 | 29.0 | 28.5 | 27.15 | 483.1 | 0 |
| before | 1024 | 8 | 2428.6 (2634.2) | 388.75 | 57.0 | 267.25 | 21.5 | 22.25 | 19.55 | 1890.9 | 0 |
| after | 1024 | 8 | 2552.1 (2749.0) | 372.5 | 57.0 | 261.25 | 17.25 | 18.5 | 19.48 | 1811.4 | 0 |
| before | 1024 | 16 | 2400.3 (2572.9) | 398.0 | 57.5 | 270.0 | 24.75 | 24.0 | 20.2 | 3668.2 | 0 |
| after | 1024 | 16 | 2509.9 (2672.0) | 383.25 | 57.0 | 263.25 | 19.75 | 21.0 | 19.7 | 3465.6 | 0 |
| before | 1024 | 32 | 2437.7 (2600.6) | 393.75 | 57.0 | 269.25 | 24.5 | 25.0 | 19.75 | 6930.5 | 0 |
| after | 1024 | 32 | 2487.9 (2646.1) | 387.0 | 57.0 | 264.0 | 23.25 | 24.25 | 19.65 | 6759.9 | 0 |
| before | 8192 | 1 | 5450.2 | 1503.5 | 341.0 | 824.5 | 114.5 | 133.0 | 63.7 | 1668.9 | 0 |
| after | 8192 | 1 | 5490.8 | 1492.0 | 341.0 | 806.5 | 111.5 | 121.5 | 61.5 | 1664.1 | 0 |
| before | 8192 | 8 | 5059.0 (5410.9) | 1514.0 | 342.0 | 814.5 | 124.0 | 138.0 | 62.8 | 7208.3 | 0 |
| after | 8192 | 8 | 5058.1 (5412.6) | 1513.5 | 342.0 | 804.0 | 121.5 | 140.5 | 62.35 | 7350.7 | 0 |
| before | 8192 | 16 | 5212.4 (5463.2) | 1499.5 | 342.0 | 815.0 | 115.5 | 126.5 | 53.4 | 13463.5 | 0 |
| after | 8192 | 16 | 5272.8 (5527.8) | 1482.0 | 342.0 | 814.0 | 119.0 | 133.0 | 61.75 | 13281.9 | 0 |
| before | 8192 | 32 | 5241.4 (5446.9) | 1504.0 | 342.0 | 818.0 | 117.0 | 129.0 | 52.7 | 25752.3 | 0 |
| after | 8192 | 32 | 5269.8 (5525.2) | 1482.75 | 342.0 | 812.0 | 115.5 | 129.5 | 61.85 | 25654.3 | 0 |

Hold is export + crc + transfer. At 1024 c1 that was 19.85 + 5.85 + 2.0 ms
before and 19.0 + 6.0 + 1.9 ms after. At 8192 c1 it was 48.2 + 9.85 + 6.05 ms
before and 46.25 + 9.95 + 6.25 ms after. Dequant inside FFN was 17.0 ms before
and 18.5 ms after at 1024 c1, and 106.5 ms before and 93.0 ms after at 8192 c1.

After is faster on 1024 input tok/s at c1 (+3.2%) and at c8/c16/c32. 8192 c1
rose 0.7%. 8192 c8 wave input tok/s was a tie. 8192 c16 and c32 rose 1.2% and
0.5%. At 1024 c1 the after run also spent more time in engram and other
(21.0 to 29.0 ms, 20.5 to 28.5 ms); FFN still fell 14 ms and PP fell 13 ms. At
8192 c16 and c32 the after hold was higher (53.4 to 61.75 ms, 52.7 to 61.85 ms)
while PP still fell. Keep the FFN change. FFN remains the largest prefill
slice. Decode throughput is the next pass.

## Validation (pro6000)

`edp_cli serve` with the plan above, then:

```sh
curl -sS http://127.0.0.1:8090/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":[0,128803,19905,418,270,2004,7692,16,128804,128822],"temperature":0,"max_tokens":32}'
```

Returned `token_ids: [3793, 1]` (text `ready`), matching a single-engine
`basalt --serve` on four cards with the same ids and greedy settings. Snapshot
size was 2 911 936 bytes.

### Batch prefill (step 2)

Prefill command adds `--edp-prefill-batch 2`. Send two completions at once (temperature 0,
same prompt ids as above, or a second prompt). Each answer should match the non-batched
4+4 P/D path for that prompt. The prefill worker log should show a joint
`decode_batch` of the first tokens and `EBATCH_DONE 2`.

Measured on pro6000, commit `804eb3bea`, unpatched router, default 4+4 placement
(no `--diag-tier-ram 0`), `--prefill-batch-wait 0.5`, temperature 0, `max_tokens` 32:

| Request | HTTP | `token_ids` | Same-day non-batched P/D |
| --- | --- | --- | --- |
| Concurrent ready | 200 | `[3793, 1]` | match |
| Concurrent ok | 200 | `[633, 1]` | match |
| Solo ready, flag still on | 200 | `[3793, 1]` | match |

The pair finished in 0.78 s. Prefill stderr: `EDP prefill batch 2: joint first-token decode_batch`,
then snapshots at position 10 (slot 0, 2 911 936 bytes) and position 9 (slot 1, 2 910 464 bytes).
nvidia-smi after those requests, MiB: GPU0 96556, GPU1 83122, GPU2–3 96658, GPU4 96488,
GPU5 83122, GPU6–7 96658. No OOM. This retest did not start a second flag-off serve;
the non-batched ids are the same-day 4+4 P/D baseline.

### DSpark (opt-in, not measured on this tree)

Basalt's DeepSeek page reports, on the UD-IQ1_M pack at 400 W + 180 W, greedy
`--spec 3` with 32 drafter experts: code 62.2 → 82.6 tok/s, conversation
64.7 → 78.1, prose 65.2 → 69.6. Those are single-engine Basalt numbers, not a
P/D run and not a PRO 6000 measurement. Temperature 0 on EDP still has to match
one engine; that match has not been run on a GPU for this change.

## Limits in this step

- `--spec` defaults to 0 under `--edp-role`. `--spec >= 2` is opt-in and must match on every prefill and decode command. `--gpu-mode split` is refused under `--edp-role`
- With `--spec >= 2`, `--edp-decode-batch` may be up to 64; DSpark drafts in groups of 8
- DSpark GPU validation of this hand-off is not in this document yet
- `--edp-prefill-batch` is refused on the decode role; `--edp-decode-batch` is refused on the prefill role
- Without `--edp-decode-batch`, decode stays one sequence (same as Qwen4 EDP)
- `--edp-prefill-batch` 1, or the flag left off, still reads each prompt body with that session’s `prefill_chunk`
- A packed pass that does not fit falls back to one prompt at a time
- First token before the hand-off is the single-prompt path only; prefill batch prints after that prompt’s push
- Loopback TCP only; no RDMA
- `--edp-prefix-cache` is off unless the prefill command sets it. It is refused on decode and with `--edp-prefill-batch` above 1. A miss saves only the body end; a shorter shared prefix than the previous prompt misses
- Decode-batch GPU validation on pro6000 is not in this document yet

## Benchmarks (pro6000, v2)

Numbers below are **from the worker’s report** (`/tmp/dsv41-bench/results_v2.json` on
pro6000); they were not re-checked against that file in this PR. Hardware: 8× RTX PRO
6000 Blackwell, 97887 MiB each. Pack:
`/mnt/disk1/model/DeepSeek-V4.1-Flash-1214-Basalt/DeepSeek-V4.1-Flash-1214-01.basalt`
(+ part `02`). Harness: `/tmp/dsv41-bench/yang_bench.py`. Do not use the earlier
`results.json` pass (client cursor reset made later runs re-read the first `DONE`).

### Placement with `--peer-reserve-mib 2048,2048,2048`

With `--diag-tier-ram 0` and `--peer-reserve-mib 2048,2048,2048`, expert homes were
**main 9 / second 375 / RAM 0**. Sanity peaks (MiB): GPU0 19842, GPU1 81920, GPU2 95318,
GPU3 95286. Full A plan (`--max-context 33792`) peaks: 27982 / 82172 / 95536 / 95270.

### `--eos-ids`

The bench used `--eos-ids 129279` (router `--eos 129279`) so runs could reach 256 tokens.
Serve always also stops on pack EOS id **1**. Ready-prompt checks still stop after two
tokens (`[3793, 1]`).

### Commands

Sanity (4-card peer, `--max-context 8192`):

```sh
basalt --serve --model /mnt/disk1/model/DeepSeek-V4.1-Flash-1214-Basalt/DeepSeek-V4.1-Flash-1214-01.basalt \
  --max-context 8192 --gpu 0,1,2,3 --gpu-mode peer --max-running 1 \
  --diag-tier-ram 0 --peer-reserve-mib 2048,2048,2048 \
  --kv fp8 --spec 0 --ple-io direct --eos-ids 129279
```

**A** (single 4-card engine), long-prompt table used `--max-context 33792`:

```sh
basalt --serve --model …/DeepSeek-V4.1-Flash-1214-01.basalt \
  --ple-io direct --spec 0 --kv fp8 --greedy --eos-ids 129279 \
  --max-context 33792 --gpu 0,1,2,3 --gpu-mode peer --max-running 1 \
  --diag-tier-ram 0 --peer-reserve-mib 2048,2048,2048
```

A concurrency (~1024 in / 256 out) used `--max-context 2048` and `--max-running N`.

**B** (4+4 P/D): prefill GPUs `0–3`, decode `4–7`, same `--diag-tier-ram 0`,
`--peer-reserve-mib 2048,2048,2048`, `--max-context 33792`, `--eos-ids 129279`. Router:
`edp_cli.py serve --port 8093 --kv fp8 --eos 129279`. Decode was still one sequence per
worker in that pass (no `--edp-decode-batch`).

### A concurrency — single 4-card engine

From the worker’s report; not re-checked against `results_v2.json` in this PR.

| N | wall s | total out tok/s | TTFT ms med | decode tok/s per req med | e2e ms med |
| --- | --- | --- | --- | --- | --- |
| 1 | 3.42 | 74.8 | 705 | 91.3 | 3339 |
| 4 | 7.81 | 131.0 | 491 | 39.7 | 6879 |
| 8 | 12.22 | 167.6 | 510 | 25.8 | 10324 |
| 16 | 20.22 | 202.6 | 526 | 16.7 | 15731 |
| 32 | 36.03 | 227.3 | 537 | 9.6 | 27147 |

### B concurrency — 4+4 P/D (decode one sequence)

From the worker’s report; not re-checked against `results_v2.json` in this PR.

| N | wall s | total out tok/s | TTFT ms med [min–max] | e2e ms med [min–max] |
| --- | --- | --- | --- | --- |
| 1 | 3.31 | 77.3 | 556 | 3309 |
| 4 | 11.61 | 88.2 | 4678 [526–8851] | 7424 [3241–11597] |
| 8 | 22.77 | 89.9 | 10279 [517–20002] | 13025 [3191–22748] |
| 16 | 44.95 | 91.1 | 21277 [589–42171] | 24033 [3275–44911] |
| 32 | 89.74 | 91.3 | 43567 [577–86900] | 46333 [3251–89653] |

Total output stays about 77–91 tok/s while TTFT and e2e grow with queue depth. That is
the one-sequence decode limit this page’s `--edp-decode-batch` is meant to lift; GPU
re-measure waits until pro6000 is free.

### TTFT caveat (A concurrency)

**A concurrency TTFT and e2e are not comparable with the P/D table until the client
clocks from wave submit.**

At N=32 the reported median TTFT is 537 ms and e2e 27147 ms while batch wall is 36.03 s.
The harness timed each slot from its own `BGEN` (after waiting for earlier `BADM`
admissions), so queueing before admission is left out. P/D HTTP timing already includes
queueing (TTFT grows with N). Wall time and total output tok/s are the comparable
concurrency metrics. A client fix and rerun wait for free GPUs.
