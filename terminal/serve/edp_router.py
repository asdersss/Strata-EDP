"""Router for Qwen4-35B-A3B prefill-decode (EDP).

One HTTP endpoint. Each request is token ids. The router gives the prompt to one free prefill
worker, takes that request's snapshot over localhost TCP, gives it to one free decode worker,
and returns the answer ids.

Repeat `--prefill-cmd` and `--decode-cmd` for a pool (five prefill commands and three decode
commands is 5P3D). One of each is the original pair. A prefill worker is free again once it has
pushed, so the next prompt can be read while another answer is still being written.

The workers are `strata-q4-lite --serve --edp-role prefill|decode`. This process does not load
the model. Each worker is one sequence. The snapshot is the same bytes as a single pair, including
MTP or DFlash2 when every worker was started with that drafter. Temperature 0 is the path that can
match a single engine. A sampled decode worker starts its own random stream, so later tokens are
not the single engine's sequence.
"""

from __future__ import annotations

import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import json
import os
import queue
import shlex
import socket
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from strata_control.childenv import quiet_crash_env

from serve.edp_format import KV_ID, EdpError, unpack
from serve.edp_wire import accept_blob, listen_localhost, send_blob


class RouterError(Exception):
    pass


class RouterBusy(RouterError):
    """Every worker of one role is in use, and the queue wait has expired."""


class RouterUnavailable(RouterError):
    """A role has no worker left."""


_DOWN_LINES = (
    "the worker closed its output",
    "the worker did not answer in time",
)


def _is_down(exc: BaseException) -> bool:
    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
        return True
    return isinstance(exc, RouterError) and str(exc) in _DOWN_LINES


def _engine_dead(engine) -> bool:
    check = getattr(engine, "alive", None)
    if not callable(check):
        return False
    try:
        return not check()
    except Exception:
        return True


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


def _release_transfer(thread: threading.Thread, sock) -> None:
    """Unblock a transfer thread after the worker has already failed.

    Closing the listening socket does not always wake accept(). A nudge connection does.
    This must not wait for the request timeout: the worker is already gone.
    """
    port = None
    try:
        port = sock.getsockname()[1]
    except OSError:
        pass
    # accept() often ignores a close from another thread. A connection wakes it.
    if port is not None:
        try:
            nudge = socket.create_connection(("127.0.0.1", port), timeout=0.2)
            nudge.close()
        except OSError:
            pass
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    _close_socket(sock)
    thread.join(1.0)


def prefill_phase(prefill: LineEngine, token_ids: list[int], max_new: int, sampling: dict, eos: set[int],
                  timeout: float, kv_format: int | None = None) -> dict:
    """Read one prompt on this prefill worker. The blob stays with the caller, not with the worker."""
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
    except Exception:
        # The worker did not finish. Do not sit in accept() until the request timeout.
        _release_transfer(accepter, listener)
        raise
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
    if not any(line.startswith("EDP_KV ") for line in plines):
        raise RouterError("the prefill worker did not report EDP_KV")
    token = made[0]
    kv_nums = _numbers(next(line for line in plines if line.startswith("EDP_KV ")), 3)
    if kv_nums[0] != len(blob) or kv_nums[1] != info["pos"] or kv_nums[2] != token:
        raise RouterError("EDP_KV does not match the hand-off")
    if info["pos"] != len(token_ids) or info["first_token"] != token:
        raise RouterError("the hand-off does not match this prompt")
    if kv_format is not None and info["kv_format"] != kv_format:
        raise RouterError("the hand-off --kv does not match the router's --kv")
    reason = _done_reason(plines)
    if reason == "nonfinite":
        raise RouterError("prefill worker reported non-finite logits")
    early = None
    if token in eos or max_new == 1 or reason == "stop":
        finish = "stop" if token in eos or reason == "stop" else "length"
        early = {"token_ids": [token], "finish": finish, "info": info, "bytes": len(blob)}
    return {"early": early, "blob": blob, "info": info, "token": token}


def decode_phase(decode: LineEngine, token_ids: list[int], max_new: int, sampling: dict, timeout: float, pre: dict) -> dict:
    """Install this request's blob on this decode worker and finish the answer. The blob is not shared."""
    info = pre["info"]
    blob = pre["blob"]
    token = pre["token"]
    out = listen_localhost()
    oport = out.getsockname()[1]
    caught: list = []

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

    server = threading.Thread(target=serve_blob, daemon=True)
    server.start()
    try:
        decode.send(f"EDP_PULL 127.0.0.1 {oport}")
        need = decode.read_until(("EDP_NEED_ARM ",), timeout)
    except Exception:
        _release_transfer(server, out)
        raise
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
    answer = [token]
    answer.extend(_tokens_of(dlines))
    finish = "stop" if reason == "stop" else "length"
    return {"token_ids": answer, "finish": finish, "info": info, "bytes": len(blob)}


def handoff(prefill: LineEngine, decode: LineEngine, token_ids: list[int], max_new: int, sampling: dict,
            eos: set[int], timeout: float, kv_format: int | None = None) -> dict:
    """Run one prompt through one prefill worker, then one decode worker."""
    pre = prefill_phase(prefill, token_ids, max_new, sampling, eos, timeout, kv_format)
    if pre["early"] is not None:
        return pre["early"]
    return decode_phase(decode, token_ids, max_new, sampling, timeout, pre)


def command_argv(text: str) -> list[str]:
    argv = shlex.split(text, posix=(sys.platform != "win32"))
    if not argv:
        raise RouterError("the worker command is empty")
    return argv


def command_strings(value) -> list[str]:
    """One command string, or the list produced by repeating the flag."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and value and all(isinstance(item, str) for item in value):
        return list(value)
    raise RouterError("the worker command is empty")


def command_role(argv: list[str]) -> str | None:
    if "--edp-role" not in argv:
        return None
    i = argv.index("--edp-role")
    if i + 1 >= len(argv):
        return None
    return argv[i + 1]


def _refuse_parallel(argv: list[str], role: str) -> None:
    if "--parallel" not in argv:
        return
    i = argv.index("--parallel")
    n = argv[i + 1] if i + 1 < len(argv) else ""
    if n != "1":
        raise RouterError(f"the {role} worker must not use --parallel (one sequence per worker)")


def check_commands(prefills: list[list[str]], decodes: list[list[str]]) -> None:
    if not prefills:
        raise RouterError("need at least one prefill command")
    if not decodes:
        raise RouterError("need at least one decode command")
    for argv in prefills:
        if "--serve" not in argv or command_role(argv) != "prefill":
            raise RouterError("the prefill command must include --serve and --edp-role prefill")
        _refuse_parallel(argv, "prefill")
    for argv in decodes:
        if "--serve" not in argv or command_role(argv) != "decode":
            raise RouterError("the decode command must include --serve and --edp-role decode")
        _refuse_parallel(argv, "decode")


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


def check_drafter(prefills: list[list[str]], decodes: list[list[str]]) -> str:
    argv = prefills + decodes
    kinds = [drafter_of(item) for item in argv]
    if any(kind != kinds[0] for kind in kinds):
        raise RouterError("every prefill and decode worker must be started with the same drafter (--mtp or --dflash2)")
    specs = [_flag(item, "--spec") for item in argv]
    if any(spec != specs[0] for spec in specs):
        raise RouterError("every prefill and decode worker must use the same --spec")
    return kinds[0][0]


def _gpu_ids(argv: list[str]) -> list[str]:
    """Cards this worker names. `--gpu` is one card. `--layer-split 0,1` or `0,1:20` is both cards of one prefill."""
    found: list[str] = []
    gpu = _flag(argv, "--gpu")
    if gpu is not None:
        found.append(gpu)
    split = _flag(argv, "--layer-split")
    if split:
        for part in split.split(":", 1)[0].split(","):
            part = part.strip()
            if part and part not in found:
                found.append(part)
    return found


def gpu_warnings(prefills: list[list[str]], decodes: list[list[str]]) -> list[str]:
    seen: dict[str, list[str]] = {}
    labelled = [("prefill", i, argv) for i, argv in enumerate(prefills)]
    labelled += [("decode", i, argv) for i, argv in enumerate(decodes)]
    for role, index, argv in labelled:
        for gpu in _gpu_ids(argv):
            seen.setdefault(gpu, []).append(f"{role} {index}")
    notes = []
    for gpu, names in seen.items():
        if len(names) > 1:
            notes.append(
                f"gpu {gpu} is on more than one worker ({', '.join(names)}). "
                "Each worker needs its own card, and --layer-split already uses every card it names"
            )
    return notes


def _wired(drafter: str, n_prefill: int, n_decode: int) -> str:
    head = "strata-q4-lite, Qwen4-35B-A3B"
    if drafter == "mtp":
        head += ", MTP"
    elif drafter == "dflash2":
        head += ", DFlash2"
    return f"{head}, {n_prefill} prefill, {n_decode} decode"


def plan(prefill_cmd, decode_cmd, host: str, port: int, queue_timeout: float = 600) -> dict:
    prefill_argv = [command_argv(text) for text in command_strings(prefill_cmd)]
    decode_argv = [command_argv(text) for text in command_strings(decode_cmd)]
    check_commands(prefill_argv, decode_argv)
    drafter = check_drafter(prefill_argv, decode_argv)
    if host not in ("127.0.0.1", "localhost"):
        raise RouterError("the HTTP API in this version listens on localhost only")
    if queue_timeout < 0:
        raise RouterError("--queue-timeout must be zero or more")
    described = {
        "edp": "qwen4-35b-a3b",
        "http": f"http://{host}:{port}/v1/completions",
        "prefill_cmd": prefill_argv[0] if len(prefill_argv) == 1 else prefill_argv,
        "decode_cmd": decode_argv[0] if len(decode_argv) == 1 else decode_argv,
        "prefill_cmds": prefill_argv,
        "decode_cmds": decode_argv,
        "prefill_workers": len(prefill_argv),
        "decode_workers": len(decode_argv),
        "queue_timeout": queue_timeout,
        "kv_transport": "tcp-localhost",
        "pairing": "any prefill worker to any decode worker",
        "drafter": drafter,
        "wired": _wired(drafter, len(prefill_argv), len(decode_argv)),
        "not_wired": "the strata qwen4exp GGUF binary, Metal, SYCL, Loop, pictures, parallel slots, a separate vision role, the router splitting one worker across cards",
    }
    warnings = gpu_warnings(prefill_argv, decode_argv)
    if warnings:
        described["gpu_warnings"] = warnings
    return described


class Worker:
    """One engine process. The pool hands it to one request at a time."""

    def __init__(self, role: str, index: int, engine: LineEngine, argv: list[str] | None = None):
        self.role = role
        self.index = index
        self.engine = engine
        self.argv = list(argv) if argv else None
        self.alive = True
        self.retired = False


class WorkerPool:
    """Idle workers of one role. A request waits its turn, in order, until the queue timeout."""

    def __init__(self, role: str, workers: list[Worker], queue_timeout: float):
        if not workers:
            raise RouterError(f"need at least one {role} worker")
        self.role = role
        self.queue_timeout = queue_timeout
        self.configured = len(workers)
        self.workers = list(workers)
        self._idle: deque[Worker] = deque(workers)
        self._tickets: deque[object] = deque()
        self._waiting = 0
        self._restarting = 0
        self._closed = False
        self._cv = threading.Condition()

    def stats(self) -> dict:
        with self._cv:
            return {
                "configured": self.configured,
                "alive": sum(1 for worker in self.workers if worker.alive),
                "idle": len(self._idle),
                "waiting": self._waiting,
                "restarting": self._restarting,
            }

    def acquire(self) -> Worker:
        ticket = object()
        deadline = time.monotonic() + self.queue_timeout
        with self._cv:
            self._tickets.append(ticket)
            try:
                while True:
                    if self._closed:
                        raise RouterUnavailable("the router is stopping")
                    if self._idle and self._tickets[0] is ticket:
                        self._tickets.popleft()
                        return self._idle.popleft()
                    alive = any(worker.alive for worker in self.workers)
                    remaining = deadline - time.monotonic()
                    if not alive and self._restarting == 0:
                        raise RouterUnavailable(f"no {self.role} worker is running")
                    if remaining <= 0:
                        if not alive:
                            raise RouterUnavailable(f"no {self.role} worker is running")
                        raise RouterBusy(f"every {self.role} worker is busy")
                    self._waiting += 1
                    try:
                        self._cv.wait(remaining)
                    finally:
                        self._waiting -= 1
            finally:
                if ticket in self._tickets:
                    self._tickets.remove(ticket)
                    self._cv.notify_all()

    def release(self, worker: Worker) -> None:
        with self._cv:
            if self._closed or not worker.alive or worker.retired:
                return
            if worker not in self._idle:
                self._idle.append(worker)
                self._cv.notify_all()

    def drop(self, worker: Worker, restarting: bool) -> bool:
        """Remove a worker that failed. `restarting` keeps waiters queued until it is replaced or given up."""
        with self._cv:
            if worker.retired:
                return False
            worker.retired = True
            worker.alive = False
            self.workers = [item for item in self.workers if item is not worker]
            self._idle = deque(item for item in self._idle if item is not worker)
            if restarting:
                self._restarting += 1
            self._cv.notify_all()
            return True

    def has_untried(self, tried: set[int]) -> bool:
        with self._cv:
            return any(worker.alive and worker.index not in tried for worker in self.workers)

    def finish_restart(self, fresh: Worker | None) -> None:
        leftover = None
        with self._cv:
            self._restarting = max(0, self._restarting - 1)
            if fresh is not None and not self._closed:
                fresh.alive = True
                fresh.retired = False
                self.workers = [item for item in self.workers if item.index != fresh.index]
                self._idle = deque(item for item in self._idle if item.index != fresh.index)
                self.workers.append(fresh)
                self._idle.append(fresh)
            else:
                leftover = fresh
            self._cv.notify_all()
        if leftover is not None:
            leftover.engine.close()

    def close_all(self) -> None:
        with self._cv:
            self._closed = True
            closing = list(self.workers)
            for worker in closing:
                worker.alive = False
                worker.retired = True
            self.workers = []
            self._idle.clear()
            self._cv.notify_all()
        for worker in closing:
            try:
                worker.engine.close()
            except Exception:
                pass


class SubprocessEngine(LineEngine):
    def __init__(self, argv: list[str]):
        # bufsize=0: a buffered read(4096) waits for 4096 bytes or EOF, so a short READY line never returns.
        # A reader thread, not select: on Windows select can watch sockets only, and a pipe raises.
        env = quiet_crash_env(dict(os.environ))
        self.proc = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, env=env)
        self._buf = b""
        self._chunks: queue.Queue[bytes | None] = queue.Queue()
        self._out = threading.Thread(target=self._read_stdout, daemon=True)
        self._err = threading.Thread(target=self._drain_stderr, daemon=True)
        self._out.start()
        self._err.start()
        super().__init__(self._send, self._readline, self._close)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        while True:
            chunk = self.proc.stdout.read(4096)
            if not chunk:
                self._chunks.put(None)
                return
            self._chunks.put(chunk)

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
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RouterError("the worker did not answer in time")
            try:
                chunk = self._chunks.get(timeout=remaining)
            except queue.Empty:
                raise RouterError("the worker did not answer in time")
            if chunk is None:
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


def _workers_of(role: str, single: LineEngine, many) -> list[Worker]:
    if many is None:
        return [Worker(role, 0, single, None)]
    out = []
    for index, item in enumerate(many):
        if isinstance(item, Worker):
            out.append(item)
        else:
            out.append(Worker(role, index, item, None))
    return out


class Router:
    def __init__(self, prefill: LineEngine, decode: LineEngine, eos: set[int], timeout: float,
                 kv_format: int | None, api_key: str, queue_timeout: float | None = None,
                 prefills=None, decodes=None, restart=None):
        self.eos = eos
        self.timeout = timeout
        self.kv_format = kv_format
        self.api_key = api_key
        self.queue_timeout = self.timeout if queue_timeout is None else queue_timeout
        self._restart = restart
        self.prefill_pool = WorkerPool("prefill", _workers_of("prefill", prefill, prefills), self.queue_timeout)
        self.decode_pool = WorkerPool("decode", _workers_of("decode", decode, decodes), self.queue_timeout)
        self.prefill = self.prefill_pool.workers[0].engine
        self.decode = self.decode_pool.workers[0].engine

    def health(self) -> dict:
        prefill = self.prefill_pool.stats()
        decode = self.decode_pool.stats()
        status = "ok" if prefill["alive"] and decode["alive"] else "degraded"
        return {
            "edp": "qwen4-35b-a3b",
            "status": status,
            "prefill_workers": prefill["configured"],
            "decode_workers": decode["configured"],
            "prefill_alive": prefill["alive"],
            "decode_alive": decode["alive"],
            "prefill_idle": prefill["idle"],
            "decode_idle": decode["idle"],
            "prefill_waiting": prefill["waiting"],
            "decode_waiting": decode["waiting"],
            "prefill_restarting": prefill["restarting"],
            "decode_restarting": decode["restarting"],
        }

    def _can_restart(self, worker: Worker) -> bool:
        return self._restart is not None or bool(worker.argv)

    def _spawn(self, worker: Worker) -> Worker | None:
        if self._restart is not None:
            fresh = self._restart(worker)
            if fresh is None:
                return None
            fresh.role = worker.role
            fresh.index = worker.index
            return fresh
        if not worker.argv:
            return None
        engine = SubprocessEngine(worker.argv)
        try:
            wait_ready(engine, self.timeout, worker.role)
        except Exception:
            engine.close()
            raise
        return Worker(worker.role, worker.index, engine, worker.argv)

    def _down(self, pool: WorkerPool, worker: Worker) -> None:
        will = self._can_restart(worker)
        if not pool.drop(worker, restarting=will):
            return
        if not will:
            return
        sys.stderr.write(f"edp: restarting {worker.role} worker {worker.index}\n")

        def recover() -> None:
            fresh = None
            try:
                try:
                    worker.engine.close()
                except Exception:
                    pass
                fresh = self._spawn(worker)
            except Exception as exc:
                sys.stderr.write(f"edp: {worker.role} worker {worker.index} did not restart: {exc}\n")
                fresh = None
            else:
                if fresh is not None:
                    sys.stderr.write(f"edp: {worker.role} worker {worker.index} is back\n")
            pool.finish_restart(fresh)

        threading.Thread(target=recover, name=f"edp-{worker.role}-{worker.index}", daemon=True).start()

    def _on(self, pool: WorkerPool, fn):
        worker = pool.acquire()
        try:
            return fn(worker)
        except Exception as exc:
            if _is_down(exc) or _engine_dead(worker.engine):
                self._down(pool, worker)
            raise
        finally:
            if not worker.retired:
                pool.release(worker)

    def _prefill(self, ids: list[int], max_new: int, sampling: dict) -> dict:
        def run(worker: Worker) -> dict:
            pre = prefill_phase(worker.engine, ids, max_new, sampling, self.eos, self.timeout, self.kv_format)
            pre["prefill_worker"] = worker.index
            return pre
        return self._on(self.prefill_pool, run)

    def _decode(self, ids: list[int], max_new: int, sampling: dict, pre: dict) -> dict:
        """If the decode worker dies, give this same blob to another live one. An ERR does not move."""
        tried: set[int] = set()
        last: BaseException | None = None
        attempts = 0
        while attempts < self.decode_pool.configured:
            attempts += 1
            try:
                def run(worker: Worker, pre=pre) -> dict:
                    tried.add(worker.index)
                    result = decode_phase(worker.engine, ids, max_new, sampling, self.timeout, pre)
                    result["prefill_worker"] = pre["prefill_worker"]
                    result["decode_worker"] = worker.index
                    return result
                return self._on(self.decode_pool, run)
            except Exception as exc:
                if not _is_down(exc):
                    raise
                last = exc
                if not self.decode_pool.has_untried(tried):
                    break
        raise RouterError(str(last) if last else "the decode worker failed")

    def generate(self, body: dict) -> dict:
        ids = _prompt_ids(body)
        max_new = int(body.get("max_tokens", body.get("max_new", 16)))
        if max_new < 1:
            raise RouterError("max_new must be at least 1")
        sampling = _sampling(body)
        # The prefill worker is back in the pool before decode starts, so another request can be read.
        pre = self._prefill(ids, max_new, sampling)
        if pre["early"] is not None:
            result = pre["early"]
            result["prefill_worker"] = pre["prefill_worker"]
            return self._payload(ids, result)
        return self._payload(ids, self._decode(ids, max_new, sampling, pre))

    def _payload(self, ids: list[int], result: dict) -> dict:
        text = " ".join(str(t) for t in result["token_ids"])
        edp = {"bytes": result["bytes"], "pos": result["info"]["pos"], "kv_format": result["info"]["kv_format"]}
        if "prefill_worker" in result:
            edp["prefill_worker"] = result["prefill_worker"]
        if "decode_worker" in result:
            edp["decode_worker"] = result["decode_worker"]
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
            "edp": edp,
        }

    def close(self) -> None:
        self.prefill_pool.close_all()
        self.decode_pool.close_all()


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
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _authorized(self) -> bool:
            if not router.api_key:
                return True
            return self.headers.get("Authorization", "") == f"Bearer {router.api_key}"

        def do_GET(self) -> None:  # noqa: N802
            if self.path.split("?", 1)[0] != "/health":
                self._json(404, {"error": "not found"})
                return
            self._json(200, router.health())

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
            except (RouterBusy, RouterUnavailable) as exc:
                self._json(503, {"error": str(exc)})
                return
            except (RouterError, EdpError, json.JSONDecodeError, ValueError) as exc:
                self._json(400, {"error": str(exc)})
                return
            self._json(200, payload)

    return ThreadingHTTPServer((host, port), Handler)


def serve_http(router: Router, host: str, port: int) -> None:
    httpd = bind_http(router, host, port)
    bound = httpd.server_address
    counts = router.health()
    sys.stderr.write(
        f"edp: Qwen4-35B-A3B router on http://{bound[0]}:{bound[1]}/v1/completions"
        f" ({counts['prefill_workers']} prefill, {counts['decode_workers']} decode)\n"
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        router.close()


def _eos(text: str) -> set[int]:
    out = set()
    for part in text.split(","):
        part = part.strip()
        if part:
            out.add(int(part))
    return out or {248046, 248044}


def _start_role(argvs: list[list[str]], role: str, timeout: float) -> list[Worker]:
    workers = []
    try:
        for index, argv in enumerate(argvs):
            engine = SubprocessEngine(argv)
            workers.append(Worker(role, index, engine, argv))
            wait_ready(engine, timeout, role)
    except Exception:
        for worker in workers:
            worker.engine.close()
        raise
    return workers


def main(args) -> int:
    """`args` is the CLI namespace, or an object with the same attributes."""
    queue_timeout = float(getattr(args, "queue_timeout", 600))
    try:
        described = plan(args.prefill_cmd, args.decode_cmd, args.host, args.port, queue_timeout)
    except (RouterError, ValueError) as exc:
        sys.stderr.write(f"edp: {exc}\n")
        return 2
    if args.edp_command == "plan":
        sys.stdout.write(json.dumps(described, indent=2) + "\n")
        return 0
    for note in described.get("gpu_warnings", []):
        sys.stderr.write(f"edp: {note}\n")
    kv = None
    if getattr(args, "kv", ""):
        if args.kv not in KV_ID:
            sys.stderr.write("edp: --kv must be fp16, int8, fp8, k8v4, q4_0, seal4 or seal2\n")
            return 2
        kv = KV_ID[args.kv]
    timeout = float(args.ready_timeout)
    prefills: list[Worker] = []
    try:
        prefills = _start_role(described["prefill_cmds"], "prefill", timeout)
        decodes = _start_role(described["decode_cmds"], "decode", timeout)
    except (RouterError, OSError) as exc:
        for worker in prefills:
            worker.engine.close()
        sys.stderr.write(f"edp: {exc}\n")
        return 1
    router = Router(
        prefills[0].engine, decodes[0].engine, _eos(args.eos), timeout, kv, args.api_key or "",
        queue_timeout, prefills=prefills, decodes=decodes,
    )
    serve_http(router, args.host, args.port)
    return 0


def _add_edp_arguments(item) -> None:
    item.add_argument("--prefill-cmd", action="append", required=True,
                      help="strata-q4-lite command, including --serve --edp-role prefill. Repeat once per prefill worker")
    item.add_argument("--decode-cmd", action="append", required=True,
                      help="strata-q4-lite command, including --serve --edp-role decode. Repeat once per decode worker")
    item.add_argument("--host", default="127.0.0.1")
    item.add_argument("--port", type=int, default=8090)
    item.add_argument("--api-key", default="")
    item.add_argument("--eos", default="248046,248044")
    item.add_argument("--ready-timeout", type=float, default=1800)
    item.add_argument("--queue-timeout", type=float, default=600,
                      help="seconds to wait for a free worker (0 fails at once when all of that role are busy)")
    item.add_argument("--kv", default="")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B prefill-decode router")
    sub = ap.add_subparsers(dest="edp_command", required=True)
    for name in ("plan", "serve"):
        _add_edp_arguments(sub.add_parser(name))
    raise SystemExit(main(ap.parse_args()))
