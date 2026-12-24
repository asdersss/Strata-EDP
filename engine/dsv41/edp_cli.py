#!/usr/bin/env python3
"""DeepSeek-V4.1-Flash prefill/decode router helper.

Wraps terminal/serve/edp_router.py with DeepSeek defaults (--family deepseek41,
EOS id 1). Prefill and decode workers are basalt --serve --edp-role … processes.

Example (1P1D 4+4 on an 8-GPU host; peer mode is at most 5 cards per worker).
Repeat `--prefill-cmd` and `--decode-cmd` for multi-P multi-D. Cards must not overlap.
Add `--edp-prefill-batch 2` on a prefill command for batch prefill, and/or
`--edp-decode-batch 32` on a decode command for concurrent decode.
`--spec` defaults to 0; pass the same `--spec 3` on every command to opt in to DSpark
(decode batch may be up to 64; drafting runs in groups of 8):

  python3 engine/dsv41/edp_cli.py serve \\
    --prefill-cmd "./engine/third_party/basalt/bin/basalt --serve --edp-role prefill \\
      --model .../DeepSeek-V4.1-Flash-1214-01.basalt \\
      --gpu 0,1,2,3 --gpu-mode peer --ple-io direct --spec 3 --max-context 4096 \\
      --kv fp8 --stop-eos --diag-tier-ram 0" \\
    --decode-cmd "./engine/third_party/basalt/bin/basalt --serve --edp-role decode \\
      --edp-decode-batch 32 --model .../DeepSeek-V4.1-Flash-1214-01.basalt \\
      --gpu 4,5,6,7 --gpu-mode peer --ple-io direct --spec 3 --max-context 4096 \\
      --kv fp8 --stop-eos --diag-tier-ram 0" \\
    --host 127.0.0.1 --port 8090 --kv fp8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TERMINAL = ROOT / "terminal"
sys.path.insert(0, str(TERMINAL))

from serve import edp_router  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash EDP router (basalt workers)")
    sub = ap.add_subparsers(dest="edp_command", required=True)
    for name in ("plan", "serve"):
        edp_router._add_edp_arguments(sub.add_parser(name))
    args = ap.parse_args(argv)
    if not getattr(args, "family", ""):
        args.family = "deepseek41"
    if getattr(args, "eos", None) in (None, "", "248046,248044"):
        # DeepSeek end-of-sentence token id observed on the baseline pack.
        args.eos = "1"
    if not getattr(args, "kv", ""):
        args.kv = "fp8"
    return edp_router.main(args)


if __name__ == "__main__":
    raise SystemExit(main())
