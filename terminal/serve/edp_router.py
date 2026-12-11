"""Router for Qwen4-35B-A3B prefill-decode (EDP).

One HTTP endpoint. Each request is token ids. The router sends the prompt to a prefill worker,
takes the snapshot over localhost TCP, gives it to a decode worker, and returns the answer ids.

The workers are `strata-q4-lite --serve --edp-role prefill|decode`. This process does not load
the model. Nothing here runs unless a command starts it; the single-engine server is unchanged.

v1 is one request at a time, greedy or sampled on the prefill worker for the first token and on
the decode worker after that. Temperature 0 is the path that can match a single engine. A sampled
decode worker starts its own random stream, so later tokens are not the single engine's sequence.
"""

from __future__ import annotations

import json
import select
import shlex
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from serve.edp_format import KV_ID, EdpError, unpack
from serve.edp_wire import accept_blob, listen_localhost, send_blob


class RouterError(Exception):
    pass


class LineEngine:
    """A worker's stdin/stdout line protocol. `readline` blocks until one line or `timeout` seconds."""

    def __init__(self, write, readline, close=None):
        self._write = write
        self._readline = readline
        self._close = close

    def send(self, line: str) -> None:
        self._write(line)

    def readline(self, timeout: float) -> str:
        line = self._readline(timeout)
        if line is None:
            raise RouterError("the worker closed its output")
        return line

    def read_until(self, prefixes: tuple[str, ...], timeout: float) -> list[str]:
        lines = []
        while True:
            line = self.readline(timeout)
            lines.append(line)
            if line.startswith("ERR "):
                raise RouterError(line[4:])
            if line.startswith(prefixes):
                return lines

    def close(self) -> None:
        if self._close:
            self._close()


def _close_socket(sock) -> None:
    try:
        sock.close()
    except OSError:
        pass


def _numbers(line: str, n: int) -> list[int]:
    parts = line.split()
    if len(parts) < n + 1:
        raise RouterError(f"short line from the worker: {line}")
    try:
        return [int(float(p)) if "." in p else int(p) for p in parts[1:1 + n]]
    except ValueError as e:
        raise RouterError(f"bad line from the worker: {line}") from e


def _gen(max_new: int, ids: list[int], sampling: dict, push: str | None) -> str:
    parts = [f"GEN {int(max_new)}"]
    for key in ("temperature", "top_p", "top_k", "min_p", "seed", "penalty_repeat", "penalty_freq",
                "penalty_present", "penalty_last_n", "pen_from"):
        if key in sampling and sampling[key] is not None:
            parts.append(f"{key}={sampling[key]}")
    if push:
        parts.append(f"edp_push={push}")
    if not ids:
        raise RouterError("empty prompt")
    parts.append(",".join(str(int(i)) for i in ids))
    return " ".join(parts)


def _tokens_of(lines: list[str]) -> list[int]:
    out = []
    for line in lines:
        if line.startswith("T "):
            out.append(_numbers(line, 1)[0])
    return out


def _done_reason(lines: list[str]) -> str:
    for line in lines:
        if line.startswith("DONE "):
            parts = line.split()
            return parts[5] if len(parts) > 5 else "length"
    return "length"


def _info_role(lines: list[str]) -> str:
    for line in lines:
        if not line.startswith("INFO "):
            continue
        for word in line.split():
            if word.startswith("edp="):
                return word.split("=", 1)[1]
    return ""


def wait_ready(engine: LineEngine, timeout: float, expect: str) -> None:
    lines = engine.read_until(("READY ",), timeout)
    role = _info_role(lines)
    if role != expect:
        raise RouterError(f"worker reported edp={role or 'off'}, expected {expect}")


def handoff(prefill: LineEngine, decode: LineEngine, token_ids: list[int], max_new: int, sampling: dict,
            eos: set[int], timeout: float, kv_format: int | None = None) -> dict:
    """Run one prompt through prefill, then decode. Returns answer token ids and the hand-off header."""
    if max_new < 1:
        raise RouterError("max_new must be at least 1")
    listener = listen_localhost()
    port = listener.getsockname()[1]
    box: dict = {}
    caught: list = []

    def accept() -> None:
        try:
            box["blob"] = accept_blob(listener, timeout)
        except Exception as exc:  # noqa: BLE001 - reported to the caller after the worker line
            caught.append(exc)
        finally:
            _close_socket(listener)

    accepter = threading.Thread(target=accept, daemon=True)
    accepter.start()
    try:
        prefill.send(_gen(max_new, token_ids, sampling, f"127.0.0.1:{port}"))
        plines = prefill.read_until(("DONE ",), timeout)
    finally:
        accepter.join(timeout)
        _close_socket(listener)
    if accepter.is_alive():
        raise RouterError("the hand-off did not arrive")
    if caught:
        raise RouterError(str(caught[0]))
    blob = box.get("blob")
    if blob is None:
        raise RouterError("the prefill worker finished without a hand-off")
    try:
        info, _sections = unpack(blob)
    except EdpError as exc:
        raise RouterError(str(exc)) from exc
    made = _tokens_of(plines)
    if len(made) != 1:
        raise RouterError("the prefill worker did not return exactly one token")
    kv_line = next((l for l in plines if l.startswith("EDP_KV ")), "")
    if not kv_line:
        raise RouterError("the prefill worker did not report EDP_KV")
    token = made[0]
    kv_nums = _numbers(next(l for l in plines if l.startswith("EDP_KV ")), 3)
    if kv_nums[0] != len(blob) or kv_nums[1] != info["pos"] or kv_nums[2] != token:
        raise RouterError("EDP_KV does not match the hand-off")
    if info["pos"] != len(token_ids) or info["first_token"] != token:
        raise RouterError("the hand-off does not match this prompt")
    if kv_format is not None and info["kv_format"] != kv_format:
        raise RouterError("the hand-off --kv does not match the router's --kv")
    reason = _done_reason(plines)
    if reason == "nonfinite":
        raise RouterError("prefill worker reported non-finite logits")
    answer = [token]
    if token in eos or max_new == 1 or reason == "stop":
        return {"token_ids": answer, "finish": "stop" if token in eos or reason == "stop" else "length", "info": info, "bytes": len(blob)}

    out = listen_localhost()
    oport = out.getsockname()[1]

    def serve_blob() -> None:
        try:
            out.settimeout(timeout)
            conn, addr = out.accept()
            try:
                if addr[0] != "127.0.0.1":
                    raise EdpError(f"refusing a hand-off from {addr[0]}")
                conn.settimeout(timeout)
                send_blob(conn, blob)
            finally:
                conn.close()
        except Exception as exc:  # noqa: BLE001
            caught.append(exc)
        finally:
            _close_socket(out)

    caught.clear()
    server = threading.Thread(target=serve_blob, daemon=True)
    server.start()
    try:
        decode.send(f"EDP_PULL 127.0.0.1 {oport}")
        need = decode.read_until(("EDP_NEED_ARM ",), timeout)
    finally:
        server.join(timeout)
        _close_socket(out)
    if server.is_alive():
        raise RouterError("the decode worker did not take the hand-off")
    if caught:
        raise RouterError(str(caught[0]))
    need_pos, need_token = _numbers(need[-1], 2)
    if need_pos != info["pos"] or need_token != token:
        raise RouterError("the decode worker did not accept this hand-off")
    decode.send("EDP_ARM " + ",".join(str(int(i)) for i in token_ids))
    ok = decode.read_until(("EDP_OK ",), timeout)
    ok_pos, ok_token = _numbers(ok[-1], 2)
    if ok_pos != info["pos"] or ok_token != token:
        raise RouterError("the decode worker did not arm this hand-off")
    decode.send(_gen(max_new - 1, list(token_ids) + [token], sampling, None))
    dlines = decode.read_until(("DONE ",), timeout)
    reason = _done_reason(dlines)
    if reason == "nonfinite":
        raise RouterError("decode worker reported non-finite logits")
    answer.extend(_tokens_of(dlines))
    finish = "stop" if reason == "stop" else "length"
    return {"token_ids": answer, "finish": finish, "info": info, "bytes": len(blob)}


def command_argv(text: str) -> list[str]:
    argv = shlex.split(text, posix=(sys.platform != "win32"))
    if not argv:
        raise RouterError("the worker command is empty")
    return argv


def command_role(argv: list[str]) -> str | None:
    if "--edp-role" not in argv:
        return None
    i = argv.index("--edp-role")
    if i + 1 >= len(argv):
        return None
    return argv[i + 1]


def check_commands(prefill: list[str], decode: list[str]) -> None:
    if "--serve" not in prefill or command_role(prefill) != "prefill":
        raise RouterError("the prefill command must include --serve and --edp-role prefill")
    if "--serve" not in decode or command_role(decode) != "decode":
        raise RouterError("the decode command must include --serve and --edp-role decode")


def _flag(argv: list[str], name: str) -> str | None:
    if name not in argv:
        return None
    i = argv.index(name)
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        return None
    return argv[i + 1]


def drafter_of(argv: list[str]) -> tuple[str, str]:
    """Which drafter this worker will run. DFlash2 wins when both files are passed, as the engine does."""
    df2 = _flag(argv, "--dflash2") or _flag(argv, "--draft-model")
    draft = _flag(argv, "--draft")
    mtp = _flag(argv, "--mtp")
    if df2:
        return "dflash2", df2
    if draft and draft.lower() in ("dflash2", "df2"):
        return "dflash2", draft
    if mtp:
        return "mtp", mtp
    return "none", ""


def check_drafter(prefill: list[str], decode: list[str]) -> str:
    left, right = drafter_of(prefill), drafter_of(decode)
    if left != right:
        raise RouterError("the prefill and decode workers must be started with the same drafter (--mtp or --dflash2)")
    if _flag(prefill, "--spec") != _flag(decode, "--spec"):
        raise RouterError("the prefill and decode workers must use the same --spec")
    return left[0]


def plan(prefill_cmd: str, decode_cmd: str, host: str, port: int) -> dict:
    prefill = command_argv(prefill_cmd)
    decode = command_argv(decode_cmd)
    check_commands(prefill, decode)
    drafter = check_drafter(prefill, decode)
    if host not in ("127.0.0.1", "localhost"):
        raise RouterError("the HTTP API in this version listens on localhost only")
    wired = "strata-q4-lite, Qwen4-35B-A3B, one request at a time"
    if drafter == "mtp":
        wired = "strata-q4-lite, Qwen4-35B-A3B, MTP, one request at a time"
    elif drafter == "dflash2":
        wired = "strata-q4-lite, Qwen4-35B-A3B, DFlash2, one request at a time"
    return {
        "edp": "qwen4-35b-a3b",
        "http": f"http://{host}:{port}/v1/completions",
        "prefill_cmd": prefill,
        "decode_cmd": decode,
        "kv_transport": "tcp-localhost",
        "drafter": drafter,
        "wired": wired,
        "not_wired": "the strata qwen4exp GGUF binary, Metal, SYCL, Loop, pictures, parallel slots, a separate vision role",
    }


class SubprocessEngine(LineEngine):
    def __init__(self, argv: list[str]):
        # bufsize=0: a buffered read(4096) waits for 4096 bytes or EOF, so a short READY line never returns.
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        self._buf = b""
        self._err = threading.Thread(target=self._drain_stderr, daemon=True)
        self._err.start()
        super().__init__(self._send, self._readline, self._close)

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        while True:
            chunk = self.proc.stderr.read(4096)
            if not chunk:
                return
            sys.stderr.buffer.write(chunk)
            sys.stderr.buffer.flush()

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((line + "\n").encode())
        self.proc.stdin.flush()

    def _readline(self, timeout: float) -> str | None:
        assert self.proc.stdout is not None
        while b"\n" not in self._buf:
            ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
            if not ready:
                raise RouterError("the worker did not answer in time")
            chunk = self.proc.stdout.read(4096)
            if not chunk:
                return None
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line.decode("utf-8", "replace").rstrip("\r")

    def _close(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            self._send("QUIT")
        except (BrokenPipeError, OSError):
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def _sampling(body: dict) -> dict:
    out = {}
    names = {
        "temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p", "seed": "seed",
        "frequency_penalty": "penalty_freq", "presence_penalty": "penalty_present", "repeat_penalty": "penalty_repeat",
    }
    for src, dst in names.items():
        if src in body and body[src] is not None:
            out[dst] = body[src]
    return out


def _prompt_ids(body: dict) -> list[int]:
    raw = body.get("token_ids", body.get("prompt"))
    if isinstance(raw, str):
        raise RouterError("this router takes token ids (a list), not text. The model has no tokenizer in this process")
    if not isinstance(raw, list) or not raw or not all(isinstance(x, int) and not isinstance(x, bool) for x in raw):
        raise RouterError("prompt must be a list of token ids")
    return [int(x) for x in raw]


class Router:
    def __init__(self, prefill: LineEngine, decode: LineEngine, eos: set[int], timeout: float, kv_format: int | None, api_key: str):
        self.prefill = prefill
        self.decode = decode
        self.eos = eos
        self.timeout = timeout
        self.kv_format = kv_format
        self.api_key = api_key
        self.lock = threading.Lock()

    def generate(self, body: dict) -> dict:
        ids = _prompt_ids(body)
        max_new = int(body.get("max_tokens", body.get("max_new", 16)))
        with self.lock:
            result = handoff(self.prefill, self.decode, ids, max_new, _sampling(body), self.eos, self.timeout, self.kv_format)
        text = " ".join(str(t) for t in result["token_ids"])
        return {
            "id": "edp",
            "object": "text_completion",
            "model": "qwen4-35b-a3b",
            "choices": [{
                "index": 0,
                "text": text,
                "token_ids": result["token_ids"],
                "finish_reason": result["finish"],
            }],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(result["token_ids"])},
            "edp": {"bytes": result["bytes"], "pos": result["info"]["pos"], "kv_format": result["info"]["kv_format"]},
        }


def bind_http(router: Router, host: str, port: int) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost"):
        raise RouterError("the HTTP API in this version listens on localhost only")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write("edp: " + (fmt % args) + "\n")

        def _json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            if not router.api_key:
                return True
            return self.headers.get("Authorization", "") == f"Bearer {router.api_key}"

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/health":
                self._json(404, {"error": "not found"})
                return
            self._json(200, {"edp": "qwen4-35b-a3b", "status": "ok"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/completions", "/v1/edp/generate"):
                self._json(404, {"error": "not found"})
                return
            if not self._authorized():
                self._json(401, {"error": "missing or wrong API key"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": "bad Content-Length"})
                return
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                payload = router.generate(body)
            except (RouterError, EdpError, json.JSONDecodeError, ValueError) as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, payload)

    return ThreadingHTTPServer((host, port), Handler)


def serve_http(router: Router, host: str, port: int) -> None:
    httpd = bind_http(router, host, port)
    bound = httpd.server_address
    sys.stderr.write(f"edp: Qwen4-35B-A3B router on http://{bound[0]}:{bound[1]}/v1/completions\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        router.prefill.close()
        router.decode.close()


def _eos(text: str) -> set[int]:
    out = set()
    for part in text.split(","):
        part = part.strip()
        if part:
            out.add(int(part))
    return out or {248046, 248044}


def main(args) -> int:
    """`args` is the CLI namespace, or an object with the same attributes."""
    try:
        described = plan(args.prefill_cmd, args.decode_cmd, args.host, args.port)
    except (RouterError, ValueError) as exc:
        sys.stderr.write(f"edp: {exc}\n")
        return 2
    if args.edp_command == "plan":
        sys.stdout.write(json.dumps(described, indent=2) + "\n")
        return 0
    kv = None
    if getattr(args, "kv", ""):
        if args.kv not in KV_ID:
            sys.stderr.write("edp: --kv must be fp16, int8, fp8, k8v4, q4_0, seal4 or seal2\n")
            return 2
        kv = KV_ID[args.kv]
    prefill = SubprocessEngine(described["prefill_cmd"])
    decode = SubprocessEngine(described["decode_cmd"])
    timeout = float(args.ready_timeout)
    try:
        wait_ready(prefill, timeout, "prefill")
        wait_ready(decode, timeout, "decode")
    except RouterError as exc:
        sys.stderr.write(f"edp: {exc}\n")
        prefill.close()
        decode.close()
        return 1
    router = Router(prefill, decode, _eos(args.eos), timeout, kv, args.api_key or "")
    serve_http(router, args.host, args.port)
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B prefill-decode router")
    sub = ap.add_subparsers(dest="edp_command", required=True)
    for name in ("plan", "serve"):
        item = sub.add_parser(name)
        item.add_argument("--prefill-cmd", required=True)
        item.add_argument("--decode-cmd", required=True)
        item.add_argument("--host", default="127.0.0.1")
        item.add_argument("--port", type=int, default=8090)
        item.add_argument("--api-key", default="")
        item.add_argument("--eos", default="248046,248044")
        item.add_argument("--ready-timeout", type=float, default=1800)
        item.add_argument("--kv", default="")
    raise SystemExit(main(ap.parse_args()))
