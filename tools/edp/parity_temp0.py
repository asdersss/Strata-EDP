#!/usr/bin/env python3
"""Temperature-0 token-id parity: one strata-q4-lite versus `strata edp serve`.

Same model file, same --kv, temperature 0. The single engine samples every
token. EDP samples the first token on the prefill worker and the rest on the
decode worker. Those id lists should match. Pass --mtp or --dflash2 to compare
the same drafter on both paths. Omit both for the plain regression.

This does not start a worker when the GPU cannot be opened or the weights are
not a .strata file. It prints the command to run once they are.

The RadixArk NVFP4 safetensors tree is not a .strata file. strata-q4-lite reads
Compact / Balanced / Ultra from https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata
plus the PLE GGUF that host already takes.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
import time
import urllib.error
import urllib.request

MAGIC = b"STRATA\x00\x01"


def gpu_block_reason() -> str | None:
    path = "/dev/nvidiactl"
    if not os.path.exists(path):
        return f"{path} is not present, so CUDA cannot see a GPU"
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError as exc:
        extra = ""
        proc = "/proc/driver/nvidia/capabilities"
        caps = "/dev/nvidia-caps"
        missing = []
        if not os.path.isdir(proc):
            missing.append(proc)
        if not os.path.isdir(caps):
            missing.append(caps)
        if missing:
            extra = " Not mounted: " + ", ".join(missing) + "."
        return f"open({path}) failed: errno {exc.errno} {exc.strerror}.{extra}"
    else:
        os.close(fd)
        return None


def model_block_reason(path: str) -> str | None:
    if os.path.isdir(path):
        names = set(os.listdir(path))
        if "config.json" in names or any(n.endswith(".safetensors") or n.endswith(".safetensors.incomplete") for n in names):
            return (
                f"{path} is a directory of safetensors (the RadixArk NVFP4 tree is this shape). "
                "strata-q4-lite loads a .strata v1.1 file, not that tree."
            )
        return f"{path} is a directory, not a .strata file"
    if not os.path.isfile(path):
        return f"{path} is not a file"
    with open(path, "rb") as fh:
        magic = fh.read(8)
    if magic != MAGIC:
        return f"{path} does not start with the .strata magic STRATA\\x00\\x01 (got {magic!r})"
    return None


class LineProc:
    def __init__(self, argv: list[str], log_path: str):
        self.log = open(log_path, "wb")
        # bufsize=0: a buffered read(4096) waits until 4096 bytes or EOF, so the short READY line never returns.
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, bufsize=0)
        self.buf = b""

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()

    def readline(self, timeout: float) -> str:
        assert self.proc.stdout is not None
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buf:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("the engine did not answer in time")
            ready, _, _ = select.select([self.proc.stdout], [], [], left)
            if not ready:
                raise TimeoutError("the engine did not answer in time")
            chunk = self.proc.stdout.read(4096)
            if not chunk:
                raise RuntimeError("the engine closed its output")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode("utf-8", "replace").rstrip("\r")

    def wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while True:
            line = self.readline(max(1.0, deadline - time.monotonic()))
            if line.startswith("ERR "):
                raise RuntimeError(line)
            if line.startswith("READY "):
                return

    def generate(self, ids: list[int], max_new: int, timeout: float) -> list[int]:
        self.send("GEN " + str(max_new) + " temperature=0 " + ",".join(str(i) for i in ids))
        out: list[int] = []
        deadline = time.monotonic() + timeout
        while True:
            line = self.readline(max(1.0, deadline - time.monotonic()))
            if line.startswith("ERR "):
                raise RuntimeError(line)
            if line.startswith("T "):
                out.append(int(line.split()[1]))
            if line.startswith("DONE "):
                return out

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.send("QUIT")
                self.proc.wait(timeout=10)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired, TimeoutError, RuntimeError):
                self.proc.kill()
        self.log.close()


def engine_argv(binary: str, model: str, ple: str, kv: str, gpu: str, ctx: int, role: str | None, extra: list[str]) -> list[str]:
    argv = [binary, "--serve", "--model", model, "--kv", kv, "--gpu", gpu, "--max-context", str(ctx)]
    if ple:
        argv.extend(["--ple-gguf", ple])
    argv.extend(extra)
    if role:
        argv.extend(["--edp-role", role])
    return argv


def http_generate(port: int, ids: list[int], max_new: int, timeout: float) -> list[int]:
    body = json.dumps({"prompt": ids, "max_tokens": max_new, "temperature": 0}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())
    return list(payload["choices"][0]["token_ids"])


def wait_health(port: int, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    url = f"http://127.0.0.1:{port}/health"
    last = "not up"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = str(exc)
        time.sleep(1)
    raise TimeoutError(f"edp health did not come up: {last}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="")
    ap.add_argument("--model", required=True)
    ap.add_argument("--ple-gguf", default="")
    ap.add_argument("--kv", default="int8", choices=("fp16", "int8", "fp8", "k8v4", "q4_0"))
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--prompt", default="1,2,3,4")
    ap.add_argument("--gpu", default="0", help="card for the single engine and the prefill worker")
    ap.add_argument("--decode-gpu", default="1")
    ap.add_argument("--mtp", default="", help="MTP.strata, passed to the single engine and both workers")
    ap.add_argument("--dflash2", default="", help="DFlash2 pack, passed to the single engine and both workers")
    ap.add_argument("--spec", type=int, default=None, help="--spec K, passed only when set")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--ready-timeout", type=float, default=1800)
    ap.add_argument("--log-dir", default="")
    args = ap.parse_args()

    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    binary = args.binary or os.path.join(repo, "build-q4lite", "strata-q4-lite")
    strata = os.path.join(repo, "terminal", "bin", "strata")
    ids = [int(x) for x in args.prompt.split(",") if x != ""]
    if not ids:
        print("parity_temp0: the prompt id list is empty", file=sys.stderr)
        return 2
    if args.mtp and args.dflash2:
        print("parity_temp0: pass --mtp or --dflash2, not both (the engine would run DFlash2)", file=sys.stderr)
        return 2

    blocked = []
    if not os.path.isfile(binary):
        blocked.append(f"missing binary {binary} (run tools/edp/build_q4lite_cuda.sh)")
    reason = gpu_block_reason()
    if reason:
        blocked.append(reason)
    reason = model_block_reason(args.model)
    if reason:
        blocked.append(reason)
    drafter = "none"
    extra: list[str] = []
    if args.mtp:
        drafter = "mtp"
        if not os.path.isfile(args.mtp):
            blocked.append(f"missing MTP file {args.mtp}")
        else:
            reason = model_block_reason(args.mtp)
            if reason:
                blocked.append("MTP: " + reason)
        extra.extend(["--mtp", args.mtp])
    if args.dflash2:
        drafter = "dflash2"
        if not os.path.isfile(args.dflash2):
            blocked.append(f"missing DFlash2 pack {args.dflash2} (the same pack the single engine already uses)")
        extra.extend(["--dflash2", args.dflash2])
    if args.spec is not None:
        extra.extend(["--spec", str(args.spec)])
    if blocked:
        print("parity_temp0: not run.", file=sys.stderr)
        for line in blocked:
            print("  " + line, file=sys.stderr)
        print("parity_temp0: when both are usable, the same command is:", file=sys.stderr)
        print(" ", " ".join(sys.argv), file=sys.stderr)
        return 2

    log_dir = args.log_dir or os.path.join(repo, "build-q4lite", "edp-parity")
    os.makedirs(log_dir, exist_ok=True)
    plain_argv = engine_argv(binary, args.model, args.ple_gguf, args.kv, args.gpu, args.max_context, None, extra)
    prefill = engine_argv(binary, args.model, args.ple_gguf, args.kv, args.gpu, args.max_context, "prefill", extra)
    decode = engine_argv(binary, args.model, args.ple_gguf, args.kv, args.decode_gpu, args.max_context, "decode", extra)
    print("single:", " ".join(plain_argv), flush=True)
    plain = LineProc(plain_argv, os.path.join(log_dir, "plain.log"))
    try:
        plain.wait_ready(args.ready_timeout)
        plain_ids = plain.generate(ids, args.max_tokens, args.ready_timeout)
    finally:
        plain.close()
    print("plain ids:", plain_ids, flush=True)

    edp_cmd = [
        strata, "edp", "serve",
        "--prefill-cmd", " ".join(prefill),
        "--decode-cmd", " ".join(decode),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--kv", args.kv,
        "--ready-timeout", str(args.ready_timeout),
    ]
    print("edp:", " ".join(edp_cmd), flush=True)
    edp_log = open(os.path.join(log_dir, "edp.log"), "wb")
    edp = subprocess.Popen(edp_cmd, stdout=edp_log, stderr=subprocess.STDOUT)
    try:
        wait_health(args.port, args.ready_timeout)
        edp_ids = http_generate(args.port, ids, args.max_tokens, args.ready_timeout)
    finally:
        if edp.poll() is None:
            edp.terminate()
            try:
                edp.wait(timeout=20)
            except subprocess.TimeoutExpired:
                edp.kill()
        edp_log.close()
    print("edp ids:", edp_ids, flush=True)
    if plain_ids == edp_ids:
        print(f"parity_temp0: match ({len(plain_ids)} tokens, kv={args.kv}, drafter={drafter}, prompt={args.prompt})")
        return 0
    print("parity_temp0: MISMATCH", file=sys.stderr)
    print("  plain:", plain_ids, file=sys.stderr)
    print("  edp:  ", edp_ids, file=sys.stderr)
    print("  logs: ", log_dir, file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (TimeoutError, RuntimeError, urllib.error.URLError, OSError, json.JSONDecodeError, KeyError) as exc:
        print(f"parity_temp0: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
