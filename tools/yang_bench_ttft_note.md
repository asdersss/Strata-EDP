# yang_bench A-concurrency TTFT

The pro6000 harness lives on the worker at `/tmp/dsv41-bench/yang_bench.py` (not in
this tree). For the single-engine concurrency table it uses basalt `BGEN` / `BADM`
batch slots.

## Bug (confirmed from the client source)

Per-request `ttft_ms` and `e2e_ms` use `t_send[i]` set immediately before that slot’s
`BGEN`, after waiting for earlier slots’ `BADM`. There is no shared wave submit time.
Queueing before admission is left out of those columns, so A concurrency TTFT/e2e are
not comparable with the P/D HTTP table (which clocks from request submit).

Wall time and total output tok/s remain valid.

## Fix (when GPUs are free)

Set one `wave_t0 = time.perf_counter()` when the wave is submitted (before the first
`BGEN`). Then:

```python
m.ttft_ms = (t_first[i] - wave_t0) * 1000.0
m.e2e_ms = (t_done[i] - wave_t0) * 1000.0
```

Rerun A concurrency and refresh the tables in [docs/DEEPSEEK41_EDP.md](../docs/DEEPSEEK41_EDP.md).
Do not change P/D timing: it already includes queueing.
