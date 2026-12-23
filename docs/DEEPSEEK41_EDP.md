# DeepSeek-V4.1-Flash prefill/decode (EDP)

Opt-in. A normal `basalt --serve` (or `strata_dsv41.py` without EDP) is unchanged.
Qwen4 EDP and `strata launch` are unchanged.

This page is step 1 of the DeepSeek feature list: hand KV/running state from a
prefill worker to a decode worker. Batch prefill, streaming CRC, multi-P multi-D
pools beyond the router, nvfp4 KV, indexer work and prefix cache are later steps.

## Shape

| Role | Flag | Behaviour |
| --- | --- | --- |
| Prefill | `--serve --edp-role prefill` | Reads the prompt, samples one answer token, pushes a DS41 snapshot on localhost TCP, stops |
| Decode | `--serve --edp-role decode` | Pulls the snapshot, arms the prompt ids, continues generation |
| Off | omit `--edp-role` or `off` | Single-engine serve |

The snapshot uses the same EDP1 envelope as Qwen4 EDP, with model tag `DS41`.
Payload: DeepSeek running state (window rings + compressor) and compressed K/V
layers from `save_cells`. Drafter state is not included: both roles need `--spec 0`.

Transport and control lines match Qwen4 EDP (`edp_push=`, `EDP_PULL`, `EDP_ARM`,
`EDP_KV`, `T`, `DONE`, `READY`), so `terminal/serve/edp_router.py` can own the workers.

## Start

Build the engine as in [DEEPSEEK41_PRO6000.md](DEEPSEEK41_PRO6000.md). Peer mode
is still at most five cards per process. Each role loads its own copy of the pack.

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

Then serve. The helper sets `--family deepseek41`, `--kv fp8` and EOS id `1`:

```sh
python3 engine/dsv41/edp_cli.py serve \
  --prefill-cmd "…" \
  --decode-cmd "…" \
  --host 127.0.0.1 --port 8090 --kv fp8
```

`POST /v1/completions` with `"prompt": [<token ids>]` as for Qwen4 EDP.
Temperature 0 is the path that can match a single `basalt` process.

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

## Limits in this step

- `--spec` must be 0; `--gpu-mode split` is refused under `--edp-role`
- One sequence per worker (no `--edp-prefill-batch`, no multi-slot batch)
- Loopback TCP only; no RDMA
- No prefix cache on the prefill worker in this version
