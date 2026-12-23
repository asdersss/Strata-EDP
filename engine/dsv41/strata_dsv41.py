#!/usr/bin/env python3
"""Run DeepSeek-V4.1-Flash from a Native MXFP4 .basalt pack.

The engine is the vendored Basalt build (arch deepseek41). This program reads a
text prompt, tokenizes it with the pack, and asks the engine to generate.

Open part 1 of a split pack (`NAME-01.basalt`). Both parts stay in the same
directory. The Qwen4 engine is not used.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASALT = ROOT / "engine" / "third_party" / "basalt"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BASALT / "serve" / "models"))

from load_tokenizer import pack_architecture, tokenizer_from_pack  # noqa: E402
import deepseek41_encoding as enc  # noqa: E402

DEFAULT_PACK = "/mnt/disk1/model/DeepSeek-V4.1-Flash-1214-Basalt/DeepSeek-V4.1-Flash-1214-01.basalt"
MAX_PEER_CARDS = 5  # main card + kMaxSecondCards (4)


def default_engine() -> Path:
    env = os.environ.get("STRATA_DSV41_EXE")
    if env:
        return Path(env)
    shipped = BASALT / "bin" / "basalt"
    if shipped.is_file():
        return shipped
    return shipped


def visible_gpus() -> list[int]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError):
        return [0]
    ids = [int(line.strip()) for line in out.splitlines() if line.strip().isdigit()]
    if raw:
        # nvidia-smi already respects CUDA_VISIBLE_DEVICES on current drivers;
        # keep the listed indices as the engine's --gpu numbers.
        pass
    return ids or [0]


def gpu_flags(requested: str | None) -> list[str]:
    if requested:
        cards = [c.strip() for c in requested.split(",") if c.strip()]
        if len(cards) == 1:
            return ["--gpu", cards[0]]
        if len(cards) > MAX_PEER_CARDS:
            raise SystemExit(
                f"DeepSeek peer mode takes at most {MAX_PEER_CARDS} cards; got {len(cards)}"
            )
        return ["--gpu", ",".join(cards), "--gpu-mode", "peer"]
    ids = visible_gpus()
    use = ids[:MAX_PEER_CARDS]
    if len(use) == 1:
        return ["--gpu", str(use[0])]
    return ["--gpu", ",".join(str(i) for i in use), "--gpu-mode", "peer"]


def render_prompt(text: str, chat: bool, thinking: bool) -> str:
    if not chat:
        return text
    mode = "thinking" if thinking else "chat"
    return enc.encode_messages(
        [{"role": "user", "content": text}],
        thinking_mode=mode,
        add_default_bos_token=True,
    )


def parse_generated(stdout: str) -> list[int]:
    ids = []
    for line in stdout.splitlines():
        if line.startswith("T "):
            ids.append(int(line.split()[1]))
    return ids


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Load a DeepSeek-V4.1-Flash .basalt pack and generate from a text prompt."
    )
    ap.add_argument("--model", default=DEFAULT_PACK, help="part 1 of the .basalt pack")
    ap.add_argument("--prompt", required=True, help="text prompt")
    ap.add_argument("--max-new", type=int, default=32, help="tokens to generate (default 32)")
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--gpu", default=None, help="GPU list, e.g. 0,1,2,3,4 (peer when more than one)")
    ap.add_argument("--engine", default=None, help="path to the basalt / strata-dsv41 binary")
    ap.add_argument("--raw", action="store_true", help="tokenize --prompt as written, without the chat encoder")
    ap.add_argument("--thinking", action="store_true", help="chat encoder in thinking mode")
    ap.add_argument("--spec", type=int, default=0, help="drafter window; 0 is plain decode (the baseline)")
    ap.add_argument("--dry-tokenize", action="store_true", help="print token ids and exit; does not start the engine")
    ap.add_argument("engine_args", nargs=argparse.REMAINDER, help="extra flags passed to the engine after --")
    args = ap.parse_args(argv)

    model = Path(args.model)
    if not model.is_file():
        print(f"model file not found: {model}", file=sys.stderr)
        return 2
    stem = model.name[:-7] if model.name.endswith(".basalt") else ""
    if len(stem) >= 3 and stem[-3] == "-" and stem[-2:].isdigit() and stem[-2:] != "01":
        print(f"{model.name}: open part 1 (NAME-01.basalt); keep the other parts beside it", file=sys.stderr)
        return 2

    arch = pack_architecture(model)
    if arch and arch != "deepseek41":
        print(f"{model}: architecture is {arch}, not deepseek41", file=sys.stderr)
        return 2

    tok = tokenizer_from_pack(model)
    prompt = render_prompt(args.prompt, chat=not args.raw, thinking=args.thinking)
    ids = tok.encode(prompt, parse_special=True)
    if not ids:
        print("the prompt encoded to no tokens", file=sys.stderr)
        return 2
    if args.dry_tokenize:
        print(",".join(str(i) for i in ids))
        print(f"{len(ids)} tokens", file=sys.stderr)
        return 0

    engine = Path(args.engine) if args.engine else default_engine()
    if not engine.is_file():
        print(
            f"engine not found: {engine}\n"
            "Build it with tools/dsv41/build_linux.sh, or set STRATA_DSV41_EXE.",
            file=sys.stderr,
        )
        return 2

    extra = list(args.engine_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    cmd = [
        str(engine),
        "--model", str(model),
        "--tokens", ",".join(str(i) for i in ids),
        "--max-new", str(args.max_new),
        "--max-context", str(args.max_context),
        "--greedy",
        "--stop-eos",
        "--ple-io", "direct",
        "--spec", str(args.spec),
        *gpu_flags(args.gpu),
        *extra,
    ]
    print(" ".join(cmd[:8]) + " ...", file=sys.stderr)
    proc = subprocess.run(cmd, text=True, capture_output=True)
    sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        sys.stdout.write(proc.stdout)
        return proc.returncode
    gen = parse_generated(proc.stdout)
    text = tok.decode(gen)
    print(text)
    print(f"generated_ids: {','.join(str(i) for i in gen)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
