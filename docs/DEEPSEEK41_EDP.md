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
    --ple-io direct --spec 0 --max-context 8192 --kv fp8 --stop-eos" \
  --decode-cmd "./engine/third_party/basalt/bin/basalt --serve --edp-role decode \
    --model /path/to/DeepSeek-V4.1-Flash-1214-01.basalt --gpu 4,5,6,7 --gpu-mode peer \
    --ple-io direct --spec 0 --max-context 8192 --kv fp8 --stop-eos"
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

## GPU memory

Peer mode places experts across the worker's cards. A 4-card peer load may still
spill experts to RAM; measure with `nvidia-smi` and the engine's expert-tier log
lines. Prefer reporting measured MiB per GPU over assuming a 4+4 layout fits in VRAM.

## Limits in this step

- `--spec` must be 0; `--gpu-mode split` is refused under `--edp-role`
- One sequence per worker (no `--edp-prefill-batch`, no multi-slot batch)
- Loopback TCP only; no RDMA
- No prefix cache on the prefill worker in this version
