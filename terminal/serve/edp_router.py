"""Router for Qwen4-35B-A3B prefill-decode (EDP).

One HTTP endpoint. Each request is token ids. The router gives the prompt to one free prefill
worker, takes that request's snapshot over localhost TCP, gives it to one free decode worker,
and returns the answer ids.

Repeat `--prefill-cmd` and `--decode-cmd` for a pool (five prefill commands and three decode
commands is 5P3D). One of each is the original pair. A prefill worker is free again once it has
pushed. The snapshot stays with the request, which checks it and then waits for a decode worker,
so the next prompt can be read during that check and while another answer is still being written.

The workers are `strata-q4-lite --serve --edp-role prefill|decode`. This process does not load
the model. Each worker is one sequence unless the prefill command sets `--edp-prefill-batch N`
(2 to 16). That opt-in reads up to N queued prompts in one prefill and pushes one snapshot per
prompt. Decode stays one sequence on Qwen4. A DeepSeek/basalt decode command may set
`--edp-decode-batch N` (1 to 64): N>1 is a continuous decode pump. That worker holds up to N
imported snapshots; a new request joins a free slot while others are still decoding. Qwen4 stays
one sequence unless that flag is on a DeepSeek/basalt decode cmd.
The snapshot is the same bytes as a single pair, including MTP or DFlash2 when every worker
was started with that drafter. The prefill batch flag does not run with a drafter or with
`--layer-split`. Temperature 0 is the path that can match a single engine.
A sampled decode worker starts its own random stream, so later tokens are not the single engine's sequence.

A request with `"stream": true` is server-sent events. Each `T` line is written to the client when
it arrives. The prefill worker prints its token before the snapshot export, so that token can
leave before the hand-off finishes. A request that omits `stream`, or sends `"stream": false`, is
one JSON object after the answer is done. If the hand-off or decode fails after a token was already
sent, the stream ends with an error object and does not report `finish_reason` `stop` or `length`.

When a prefill command uses `--layer-split` and names a card a decode command also uses, the two
processes are not started together. The router keeps the snapshot, quits the prefill process, and
starts decode only after that process has exited. A prefill and a decode on different cards stay
up together, as before.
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

from serve.edp_format import DS41_KV_ID, KV_ID, EdpError, snapshot_info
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


def _common_prefix(held: list[int], incoming: list[int]) -> int:
    n = min(len(held), len(incoming))
    i = 0
    while i < n and held[i] == incoming[i]:
        i += 1
    return i


def prefix_hashes(ids: list[int]) -> dict[int, int]:
    """Rolling hashes of the first 256 / 1024 / 4096 tokens, for logs and tests."""
    out = {}
    for mark in (256, 1024, 4096):
        if len(ids) >= mark:
            h = 14695981039346656037
            for tok in ids[:mark]:
                v = tok & 0xFFFFFFFF
                for b in range(4):
                    h ^= (v >> (8 * b)) & 0xFF
                    h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
            out[mark] = h
    return out


def _engine_dead(engine) -> bool:
    if engine is None:
        return True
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

    def read_until(self, prefixes: tuple[str, ...], timeout: float, on_line=None) -> list[str]:
        """Read until a line starts with one of `prefixes`. `on_line` sees each line, including that last one, and not an `ERR` line."""
        lines = []
        while True:
            line = self.readline(timeout)
            lines.append(line)
            if line.startswith("ERR "):
                raise RouterError(line[4:])
            if on_line is not None:
                on_line(line)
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


def _arm_fields(line: str) -> tuple[int | None, int, int]:
    """NEED_ARM / EDP_OK: solo is `<pos> <token>`, batch is `<slot> <pos> <token>`."""
    parts = line.split()
    if len(parts) == 3:
        pos, token = _numbers(line, 2)
        return None, pos, token
    if len(parts) >= 4:
        slot, pos, token = _numbers(line, 3)
        return slot, pos, token
    raise RouterError(f"short line from the worker: {line}")


def _bgen(slot: int, max_new: int, ids: list[int], sampling: dict) -> str:
    """Start one armed decode slot. `ids` are the prompt plus the hand-off first token."""
    gen = _gen(max_new, ids, sampling, None)
    return f"BGEN {int(slot)} " + gen[4:]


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


def _emit_token(line: str, on_token) -> None:
    """A worker's `T <id>` line. `on_token` must not raise: the worker protocol still has to be read to the end."""
    if on_token is None or not line.startswith("T "):
        return
    on_token(_numbers(line, 1)[0])


def _receive_prefill(prefill: LineEngine, token_ids: list[int], max_new: int, sampling: dict,
                     timeout: float, on_token=None) -> dict:
    """Read one prompt and keep its snapshot. Does not check the CRC.

    The pool checks the snapshot after this worker is free, so the next prompt can start while the
    bytes are checked. `on_token` runs when the worker prints `T`, before the push on this path.
    """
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
        plines = prefill.read_until(("DONE ",), timeout, lambda line: _emit_token(line, on_token))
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
    return {"plines": plines, "blob": box.get("blob")}


def prefill_phase(prefill: LineEngine, token_ids: list[int], max_new: int, sampling: dict, eos: set[int],
                  timeout: float, kv_format: int | None = None, on_token=None) -> dict:
    """Read one prompt on this prefill worker. The blob stays with the caller, not with the worker.

    `on_token` is called when the worker prints `T`, which is before the snapshot push on the single-prompt path.
    """
    raw = _receive_prefill(prefill, token_ids, max_new, sampling, timeout, on_token)
    return _finish_prefill(raw["plines"], raw["blob"], token_ids, max_new, eos, kv_format)


def _finish_prefill(plines: list[str], blob, token_ids: list[int], max_new: int, eos: set[int],
                    kv_format: int | None) -> dict:
    """Check one prompt's lines and snapshot. The same checks for a lone GEN and for one item of a batch."""
    if blob is None:
        raise RouterError("the prefill worker finished without a hand-off")
    try:
        info = snapshot_info(blob)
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


def _batch_item_lines(lines: list[str]) -> tuple[list[list[str]], int | None]:
    """Group a batch reply by EITEM. The EBATCH_DONE line closes the last item and is not part of it."""
    items: list[list[str]] = []
    current: list[str] | None = None
    done_n = None
    for line in lines:
        if line.startswith("EBATCH_DONE "):
            if current is not None:
                items.append(current)
                current = None
            done_n = _numbers(line, 1)[0]
            break
        if line.startswith("EITEM "):
            if current is not None:
                items.append(current)
            current = [line]
            continue
        if current is None:
            current = []
        current.append(line)
    if current:
        items.append(current)
    return items, done_n


def prefill_batch_phase(prefill: LineEngine, requests: list[tuple[list[int], int, dict]], eos: set[int],
                        timeout: float, kv_format: int | None = None, on_tokens=None, check: bool = True) -> list:
    """Read several prompts on one prefill worker. One snapshot per prompt. A bad item does not drop the others once the batch has finished.

    `check` false returns `(lines, blob)` or `RouterError` for each prompt, without reading the CRC.
    The pool checks after the worker is free.
    """
    n = len(requests)
    if n < 2:
        raise RouterError("an EDP prefill batch needs at least two prompts")
    for token_ids, max_new, _sampling in requests:
        if max_new < 1:
            raise RouterError("max_new must be at least 1")
        if not token_ids:
            raise RouterError("empty prompt")
    listeners = []
    accepters = []
    boxes: list[dict] = []
    caught: list[list] = []
    try:
        for _ in range(n):
            listener = listen_localhost()
            listeners.append(listener)
            box: dict = {}
            boxes.append(box)
            this_caught: list = []
            caught.append(this_caught)

            def accept(listener=listener, box=box, this_caught=this_caught) -> None:
                try:
                    box["blob"] = accept_blob(listener, timeout)
                except Exception as exc:  # noqa: BLE001 - reported with this prompt after the batch reply
                    this_caught.append(exc)
                finally:
                    _close_socket(listener)

            thread = threading.Thread(target=accept, daemon=True)
            accepters.append(thread)
            thread.start()
        prefill.send(f"EBATCH {n}")
        for (token_ids, max_new, sampling), listener in zip(requests, listeners):
            port = listener.getsockname()[1]
            prefill.send(_gen(max_new, token_ids, sampling, f"127.0.0.1:{port}"))
        slot = {"i": None}

        def on_batch_line(line: str) -> None:
            if line.startswith("EITEM "):
                slot["i"] = _numbers(line, 1)[0]
                return
            if on_tokens is None or slot["i"] is None:
                return
            index = slot["i"]
            if 0 <= index < len(on_tokens):
                _emit_token(line, on_tokens[index])

        plines = prefill.read_until(("EBATCH_DONE ",), timeout, on_batch_line)
    except Exception:
        for thread, listener in zip(accepters, listeners):
            _release_transfer(thread, listener)
        raise
    for thread in accepters:
        thread.join(timeout)
    for listener in listeners:
        _close_socket(listener)
    groups, done_n = _batch_item_lines(plines)
    if done_n != n or len(groups) != n:
        raise RouterError("the prefill worker did not finish every prompt in the batch")
    out = []
    for index, ((token_ids, max_new, _sampling), group, box, this_caught, thread) in enumerate(
            zip(requests, groups, boxes, caught, accepters)):
        try:
            if thread.is_alive():
                raise RouterError("the hand-off did not arrive")
            if this_caught:
                raise RouterError(str(this_caught[0]))
            eitem = next((line for line in group if line.startswith("EITEM ")), None)
            if eitem is None or _numbers(eitem, 1)[0] != index:
                raise RouterError("the prefill worker did not mark this prompt")
            body = [line for line in group if not line.startswith("EITEM ")]
            blob = box.get("blob")
            if check:
                out.append(_finish_prefill(body, blob, token_ids, max_new, eos, kv_format))
            else:
                out.append((body, blob))
        except RouterError as exc:
            out.append(exc)
    return out


def _serve_and_pull(decode: LineEngine, blob: bytes, timeout: float) -> str:
    """Hand this snapshot to the decode worker and return the NEED_ARM line."""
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
    return need[-1]


def _arm_handoff(decode: LineEngine, token_ids: list[int], timeout: float, info: dict, token: int,
                 need_line: str) -> int | None:
    """Check NEED_ARM, send EDP_ARM, check EDP_OK. Returns the slot when the worker named one."""
    slot, need_pos, need_token = _arm_fields(need_line)
    if need_pos != info["pos"] or need_token != token:
        raise RouterError("the decode worker did not accept this hand-off")
    decode.send("EDP_ARM " + ",".join(str(int(i)) for i in token_ids))
    ok = decode.read_until(("EDP_OK ",), timeout)
    ok_slot, ok_pos, ok_token = _arm_fields(ok[-1])
    if ok_pos != info["pos"] or ok_token != token:
        raise RouterError("the decode worker did not arm this hand-off")
    if slot is not None and ok_slot is not None and slot != ok_slot:
        raise RouterError("the decode worker armed a different slot")
    return slot if slot is not None else ok_slot


def decode_phase(decode: LineEngine, token_ids: list[int], max_new: int, sampling: dict, timeout: float, pre: dict, on_token=None) -> dict:
    """Install this request's blob on this decode worker and finish the answer. The blob is not shared."""
    info = pre["info"]
    blob = pre["blob"]
    token = pre["token"]
    need_line = _serve_and_pull(decode, blob, timeout)
    _arm_handoff(decode, token_ids, timeout, info, token, need_line)
    decode.send(_gen(max_new - 1, list(token_ids) + [token], sampling, None))
    sent = 0

    def on_decode_line(line: str) -> None:
        nonlocal sent
        if not line.startswith("T "):
            return
        sent += 1
        _emit_token(line, on_token)

    try:
        dlines = decode.read_until(("DONE ",), timeout, on_decode_line)
    except RouterError as exc:
        # A dead worker is normally given to another decode worker. Tokens already sent cannot be taken back,
        # so this request ends in error instead of appending a second answer.
        if sent and _is_down(exc):
            raise RouterError(f"decode failed after {sent} token(s) were sent: {exc}") from exc
        raise
    reason = _done_reason(dlines)
    if reason == "nonfinite":
        raise RouterError("decode worker reported non-finite logits")
    answer = [token]
    answer.extend(_tokens_of(dlines))
    finish = "stop" if reason == "stop" else "length"
    return {"token_ids": answer, "finish": finish, "info": info, "bytes": len(blob)}


def _decode_batch_item_lines(lines: list[str]) -> tuple[dict[int, dict], int | None]:
    """Group a decode-batch reply by slot. BT tokens and the BDONE line stay with that slot."""
    items: dict[int, dict] = {}
    done_n = None
    for line in lines:
        if line.startswith("EBATCH_DONE "):
            done_n = _numbers(line, 1)[0]
            break
        if line.startswith("BT "):
            parts = line.split()
            if len(parts) < 3:
                raise RouterError(f"short line from the worker: {line}")
            try:
                slot = int(parts[1])
                tokens = [int(float(p)) if "." in p else int(p) for p in parts[2:]]
            except ValueError as exc:
                raise RouterError(f"bad line from the worker: {line}") from exc
            item = items.setdefault(slot, {"tokens": [], "made": None, "finish": None, "lines": []})
            item["tokens"].extend(tokens)
            item["lines"].append(line)
            continue
        if line.startswith("BDONE "):
            parts = line.split()
            if len(parts) < 4:
                raise RouterError(f"short line from the worker: {line}")
            try:
                slot = int(parts[1])
                made = int(parts[2])
            except ValueError as exc:
                raise RouterError(f"bad line from the worker: {line}") from exc
            item = items.setdefault(slot, {"tokens": [], "made": None, "finish": None, "lines": []})
            item["made"] = made
            item["finish"] = parts[3]
            item["lines"].append(line)
    return items, done_n


def _bt_tokens(line: str) -> tuple[int, list[int]]:
    parts = line.split()
    if len(parts) < 3:
        raise RouterError(f"short line from the worker: {line}")
    try:
        slot = int(parts[1])
        tokens = [int(float(p)) if "." in p else int(p) for p in parts[2:]]
    except ValueError as exc:
        raise RouterError(f"bad line from the worker: {line}") from exc
    return slot, tokens


class _SlotWait:
    """One in-flight BGEN. The demux thread fills tokens and the BDONE fields."""

    def __init__(self, on_token=None):
        self.on_token = on_token
        self.tokens: list[int] = []
        self.made = None
        self.finish = None
        self.error = None
        self.sent = 0
        self.done = threading.Event()


class DecodePump:
    """Shared stdin lock and one stdout demux for a decode worker with --edp-decode-batch N>1.

    `free_slots` starts at N. A request waits for a free slot, then PULL / ARM / BGEN, then
    waits for that slot's BDONE. Other requests may admit into other free slots meanwhile.
    """

    def __init__(self, engine: LineEngine, capacity: int, timeout: float):
        self.engine = engine
        self.capacity = max(1, int(capacity))
        self.timeout = timeout
        self.free_slots = self.capacity
        self._write_lock = threading.Lock()
        self._admit_lock = threading.Lock()
        self._cv = threading.Condition()
        self._admit: queue.Queue = queue.Queue()
        self._jobs: dict[int, _SlotWait] = {}
        self._admit_waiting = False
        self._closed = False
        self._dead: BaseException | None = None
        self._thread = threading.Thread(target=self._demux, name="edp-decode-demux", daemon=True)
        self._thread.start()

    def send(self, line: str) -> None:
        with self._write_lock:
            self.engine.send(line)

    def stop(self) -> None:
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        self._fail_all(RouterError("the worker closed its output"))
        self._thread.join(1.0)

    def _fail_decode_round(self, exc: BaseException) -> None:
        """Fail the slots of one decode window and keep the pump. The worker is still running."""
        with self._cv:
            jobs = list(self._jobs.values())
            self._jobs.clear()
            self.free_slots = self.capacity
            self._cv.notify_all()
        err = exc if isinstance(exc, BaseException) else RouterError(str(exc))
        for job in jobs:
            if job.error is None:
                job.error = err
            job.done.set()

    def _fail_all(self, exc: BaseException) -> None:
        with self._cv:
            if self._dead is None:
                self._dead = exc if isinstance(exc, BaseException) else RouterError(str(exc))
            jobs = list(self._jobs.values())
            self._jobs.clear()
            self.free_slots = 0
            self._cv.notify_all()
        self._admit.put(None)
        err = self._dead
        for job in jobs:
            if job.error is None:
                job.error = err
            job.done.set()

    def _read_line(self) -> str | None:
        """One stdout line, empty string on a short wait, or None when the pump should stop."""
        if self._closed:
            return None
        try:
            return self.engine.readline(0.5)
        except RouterError as exc:
            if str(exc) == "the worker did not answer in time":
                return ""
            raise

    def _demux(self) -> None:
        try:
            while not self._closed:
                try:
                    line = self._read_line()
                except Exception as exc:  # noqa: BLE001 - worker gone; waiters must see it
                    self._fail_all(exc if _is_down(exc) or isinstance(exc, RouterError) else RouterError(str(exc)))
                    return
                if line is None:
                    self._fail_all(RouterError("the worker closed its output"))
                    return
                if line == "":
                    continue
                if line.startswith("BT "):
                    slot, tokens = _bt_tokens(line)
                    job = self._jobs.get(slot)
                    if job is None:
                        continue
                    for tok in tokens:
                        job.tokens.append(tok)
                        job.sent += 1
                        if job.on_token is not None:
                            job.on_token(tok)
                    continue
                if line.startswith("BDONE "):
                    parts = line.split()
                    if len(parts) < 4:
                        self._fail_all(RouterError(f"short line from the worker: {line}"))
                        return
                    try:
                        slot = int(parts[1])
                        made = int(parts[2])
                    except ValueError:
                        self._fail_all(RouterError(f"bad line from the worker: {line}"))
                        return
                    job = self._jobs.pop(slot, None)
                    with self._cv:
                        self.free_slots = min(self.capacity, self.free_slots + 1)
                        self._cv.notify_all()
                    if job is None:
                        continue
                    job.made = made
                    job.finish = parts[3]
                    job.done.set()
                    continue
                if line.startswith("ERR "):
                    if self._admit_waiting:
                        self._admit.put(line)
                    elif line.startswith("ERR decode:"):
                        # The decode pump stays up after a window error and clears its own slots.
                        # Failing the in-flight jobs is enough; restarting the worker reloads the model.
                        self._fail_decode_round(RouterError(line[4:]))
                    else:
                        self._fail_all(RouterError(line[4:]))
                        return
                    continue
                if (line.startswith("EDP_NEED_ARM ") or line.startswith("EDP_OK ")
                        or line.startswith("EDP_FULL")):
                    self._admit.put(line)
                    continue
        except Exception as exc:  # noqa: BLE001
            self._fail_all(exc if isinstance(exc, BaseException) else RouterError(str(exc)))

    def _wait_admit(self, prefixes: tuple[str, ...], timeout: float) -> str:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RouterError("the worker did not answer in time")
            try:
                line = self._admit.get(timeout=remaining)
            except queue.Empty as exc:
                raise RouterError("the worker did not answer in time") from exc
            if line is None:
                raise self._dead or RouterError("the worker closed its output")
            if line.startswith("ERR "):
                raise RouterError(line[4:])
            if line.startswith("EDP_FULL"):
                raise RouterError(line)
            if line.startswith(prefixes):
                return line

    def wait_free(self, deadline: float) -> None:
        with self._cv:
            while self.free_slots <= 0 and self._dead is None and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RouterBusy("every decode slot is busy")
                self._cv.wait(remaining)
            if self._dead is not None:
                raise self._dead
            if self._closed:
                raise RouterUnavailable("the router is stopping")
            if self.free_slots <= 0:
                raise RouterBusy("every decode slot is busy")

    def _pull(self, blob: bytes, timeout: float) -> str:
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
            self.send(f"EDP_PULL 127.0.0.1 {oport}")
            need = self._wait_admit(("EDP_NEED_ARM ",), timeout)
        except Exception:
            _release_transfer(server, out)
            raise
        server.join(timeout)
        _close_socket(out)
        if server.is_alive():
            raise RouterError("the decode worker did not take the hand-off")
        if caught:
            raise RouterError(str(caught[0]))
        return need

    def _arm(self, token_ids: list[int], timeout: float, info: dict, token: int, need_line: str) -> int:
        slot, need_pos, need_token = _arm_fields(need_line)
        if need_pos != info["pos"] or need_token != token:
            raise RouterError("the decode worker did not accept this hand-off")
        self.send("EDP_ARM " + ",".join(str(int(i)) for i in token_ids))
        ok_line = self._wait_admit(("EDP_OK ",), timeout)
        ok_slot, ok_pos, ok_token = _arm_fields(ok_line)
        if ok_pos != info["pos"] or ok_token != token:
            raise RouterError("the decode worker did not arm this hand-off")
        if slot is not None and ok_slot is not None and slot != ok_slot:
            raise RouterError("the decode worker armed a different slot")
        named = slot if slot is not None else ok_slot
        if named is None:
            raise RouterError("the decode worker did not name a slot")
        return named

    def continue_one(self, token_ids: list[int], max_new: int, sampling: dict, timeout: float,
                     pre: dict, on_token=None, queue_timeout: float | None = None) -> dict:
        """Wait for a free slot, admit this hand-off, and return when that slot prints BDONE."""
        if max_new < 1:
            raise RouterError("max_new must be at least 1")
        if not token_ids:
            raise RouterError("empty prompt")
        wait_limit = self.timeout if queue_timeout is None else queue_timeout
        deadline = time.monotonic() + wait_limit
        info = pre["info"]
        token = pre["token"]
        blob = pre["blob"]
        while True:
            self.wait_free(deadline)
            reserved = False
            job = None
            slot = None
            with self._admit_lock:
                with self._cv:
                    if self._dead is not None:
                        raise self._dead
                    if self.free_slots <= 0:
                        continue
                    self.free_slots -= 1
                    reserved = True
                    self._admit_waiting = True
                try:
                    need_line = self._pull(blob, timeout)
                    slot = self._arm(token_ids, timeout, info, token, need_line)
                    job = _SlotWait(on_token)
                    self._jobs[slot] = job
                    self.send(_bgen(slot, max_new - 1, list(token_ids) + [token], sampling))
                except RouterError as exc:
                    if reserved and slot is None and "EDP_FULL" in str(exc):
                        with self._cv:
                            self.free_slots = min(self.capacity, self.free_slots + 1)
                            self._cv.notify_all()
                        reserved = False
                        self._admit_waiting = False
                        continue
                    if reserved and slot is None:
                        with self._cv:
                            self.free_slots = min(self.capacity, self.free_slots + 1)
                            self._cv.notify_all()
                    raise
                finally:
                    self._admit_waiting = False
            break
        assert job is not None
        if not job.done.wait(timeout):
            raise RouterError("the worker did not answer in time")
        if job.error is not None:
            if job.sent and _is_down(job.error):
                raise RouterError(f"decode failed after {job.sent} token(s) were sent: {job.error}") from job.error
            raise job.error
        if job.finish == "nonfinite":
            raise RouterError("decode worker reported non-finite logits")
        if job.finish == "cancel":
            raise RouterError("decode cancelled")
        if job.made is not None and job.made != len(job.tokens):
            raise RouterError("BDONE does not match the tokens for this prompt")
        answer = [token]
        answer.extend(job.tokens)
        finish = "stop" if job.finish == "stop" else "length"
        return {"token_ids": answer, "finish": finish, "info": info, "bytes": len(blob)}


def decode_batch_phase(decode: LineEngine, requests: list[tuple], timeout: float) -> list:
    """Continue one or more hand-offs. n==1 uses the solo GEN path. n>1 uses the continuous pump."""
    n = len(requests)
    if n < 1:
        raise RouterError("an EDP decode batch needs at least one request")
    if n == 1:
        token_ids, max_new, sampling, pre, on_token = requests[0]
        try:
            return [decode_phase(decode, token_ids, max_new, sampling, timeout, pre, on_token)]
        except RouterError as exc:
            return [exc]
    pump = DecodePump(decode, n, timeout)
    out: list = [None] * n

    def one(index: int, request: tuple) -> None:
        token_ids, max_new, sampling, pre, on_token = request
        try:
            out[index] = pump.continue_one(token_ids, max_new, sampling, timeout, pre, on_token)
        except RouterError as exc:
            out[index] = exc

    threads = [threading.Thread(target=one, args=(index, request), daemon=True)
               for index, request in enumerate(requests)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout + 1)
        for index, item in enumerate(out):
            if item is None:
                out[index] = RouterError("the decode worker did not finish this prompt")
        return out
    finally:
        pump.stop()


def attach_decode_pump(worker: "Worker", timeout: float) -> DecodePump | None:
    """Start the continuous pump on a decode worker that opted into N>1. Solo workers stay exclusive."""
    if worker.role != "decode" or worker.decode_batch <= 1 or worker.engine is None:
        return None
    pump = getattr(worker, "pump", None)
    if pump is None:
        worker.pump = DecodePump(worker.engine, worker.decode_batch, timeout)
    return worker.pump


def stop_decode_pump(worker: "Worker") -> None:
    pump = getattr(worker, "pump", None)
    if pump is None:
        return
    worker.pump = None
    pump.stop()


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
        raise RouterError(
            f"the {role} worker must not use --parallel "
            "(one sequence per worker; --edp-prefill-batch reads several prompts on one prefill worker; "
            "--edp-decode-batch holds several snapshots on one decode worker)"
        )


def prefill_batch_n(argv) -> int:
    """How many prompts this prefill command reads together. Absent or 1 is one prompt at a time."""
    if not argv or "--edp-prefill-batch" not in argv:
        return 1
    raw = _flag(argv, "--edp-prefill-batch")
    if raw is None or not raw.isdigit():
        raise RouterError("--edp-prefill-batch must be 1 to 16")
    n = int(raw)
    if n < 1 or n > 16:
        raise RouterError("--edp-prefill-batch must be 1 to 16")
    return n


# Body tokens one DeepSeek packed prefill holds. Matches the engine home chunk.
PREFILL_PACK_TOKENS = 8192


def prefill_body_tokens(ids) -> int:
    """Prompt tokens minus the last one, which the first-token window feeds."""
    n = len(ids) if ids is not None else 0
    return n - 1 if n > 0 else 0


def prefill_group_size(n_waiting: int, worker_batch: int) -> int:
    """How many of the waiting prompts one prefill worker takes. 1 unless that worker opted in."""
    if n_waiting < 1:
        return 0
    cap = worker_batch if isinstance(worker_batch, int) and worker_batch > 1 else 1
    return min(int(n_waiting), cap)


def prefill_group_take(prompts, worker_batch: int, token_budget: int = PREFILL_PACK_TOKENS) -> int:
    """How many waiting prompts, in order, fit one packed pass.

    `prompts` is a sequence of token-id lists. Cap <= 1 stays one prompt. A body
    longer than the token budget still runs, alone. The walk stops before a
    prompt that would pass the budget, so a later shorter prompt waits for the
    next batch rather than jumping the queue.
    """
    if not prompts:
        return 0
    cap = worker_batch if isinstance(worker_batch, int) and worker_batch > 1 else 1
    if cap <= 1:
        return 1
    budget = token_budget if token_budget and token_budget > 0 else PREFILL_PACK_TOKENS
    taken = 0
    tokens = 0
    for ids in prompts:
        if taken >= cap:
            break
        body = max(1, prefill_body_tokens(ids))
        if taken > 0 and tokens + body > budget:
            break
        taken += 1
        tokens += body
        if body > budget:
            break
    return taken


def decode_batch_n(argv) -> int:
    """How many snapshots this decode command holds together. Absent or 1 is one sequence."""
    if not argv or "--edp-decode-batch" not in argv:
        return 1
    raw = _flag(argv, "--edp-decode-batch")
    if raw is None or not raw.isdigit():
        raise RouterError("--edp-decode-batch must be 1 to 64")
    n = int(raw)
    if n < 1 or n > 64:
        raise RouterError("--edp-decode-batch must be 1 to 64")
    return n


def decode_group_size(n_waiting: int, worker_batch: int) -> int:
    """How many of the waiting answers one decode worker takes. 1 unless that worker opted in."""
    if n_waiting < 1:
        return 0
    cap = worker_batch if isinstance(worker_batch, int) and worker_batch > 1 else 1
    return min(int(n_waiting), cap)


def _check_prefill_batch(argv: list[str], role: str) -> None:
    present = "--edp-prefill-batch" in argv
    if role != "prefill":
        if present:
            raise RouterError("the decode worker must not use --edp-prefill-batch")
        return
    if prefill_batch_n(argv) <= 1:
        return
    if _flag(argv, "--mtp") or _flag(argv, "--dflash2") or _flag(argv, "--draft-model"):
        raise RouterError(
            "--edp-prefill-batch does not run with --mtp or --dflash2 "
            "(the drafter holds one sequence; leave the flag off to prefill one prompt at a time with the drafter)"
        )
    if "--layer-split" in argv:
        raise RouterError("--edp-prefill-batch does not run with --layer-split")
    if any(flag in argv for flag in ("--loop", "--loop-file", "--loop-adapter")):
        raise RouterError("--edp-prefill-batch does not run with the Loop file")


def _check_decode_batch(argv: list[str], role: str) -> None:
    present = "--edp-decode-batch" in argv
    if role != "decode":
        if present:
            raise RouterError("the prefill worker must not use --edp-decode-batch")
        return
    decode_batch_n(argv)


def check_commands(prefills: list[list[str]], decodes: list[list[str]]) -> None:
    if not prefills:
        raise RouterError("need at least one prefill command")
    if not decodes:
        raise RouterError("need at least one decode command")
    for argv in prefills:
        if "--serve" not in argv or command_role(argv) != "prefill":
            raise RouterError("the prefill command must include --serve and --edp-role prefill")
        _refuse_parallel(argv, "prefill")
        _check_prefill_batch(argv, "prefill")
        _check_decode_batch(argv, "prefill")
    for argv in decodes:
        if "--serve" not in argv or command_role(argv) != "decode":
            raise RouterError("the decode command must include --serve and --edp-role decode")
        _refuse_parallel(argv, "decode")
        _check_prefill_batch(argv, "decode")
        _check_decode_batch(argv, "decode")


def _flag(argv: list[str], name: str) -> str | None:
    if name not in argv:
        return None
    i = argv.index(name)
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        return None
    return argv[i + 1]


def _deepseek_worker(argv: list[str]) -> bool:
    """True when this command is a DeepSeek basalt worker rather than strata-q4-lite."""
    if not argv:
        return False
    blob = " ".join(argv).lower()
    return "basalt" in blob or ".basalt" in blob or "deepseek" in blob


def _spec_n(argv: list[str]) -> int:
    raw = _flag(argv, "--spec")
    if raw is None:
        return 0
    try:
        return int(raw)
    except ValueError as exc:
        raise RouterError("--spec must be an integer") from exc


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
    if _deepseek_worker(argv) and _spec_n(argv) >= 2:
        return "dspark", "dspark"
    return "none", ""


def check_drafter(prefills: list[list[str]], decodes: list[list[str]]) -> str:
    argv = prefills + decodes
    deepseek = any(_deepseek_worker(item) for item in argv)
    if deepseek:
        specs = [_spec_n(item) for item in argv]
        if any(spec != specs[0] for spec in specs):
            raise RouterError("every prefill and decode worker must use the same --spec")
    kinds = [drafter_of(item) for item in argv]
    if any(kind != kinds[0] for kind in kinds):
        raise RouterError("every prefill and decode worker must be started with the same drafter (--mtp or --dflash2)")
    specs = [_flag(item, "--spec") for item in argv]
    if any(spec != specs[0] for spec in specs):
        raise RouterError("every prefill and decode worker must use the same --spec")
    return kinds[0][0]


def _gpu_ids(argv: list[str]) -> list[str]:
    """Cards this worker names.

    `--gpu 0` is one card. `--gpu 0,1,2,3` (DeepSeek peer) is every card in that list.
    `--layer-split 0,1` or `0,1:20` is both cards of one prefill.
    """
    found: list[str] = []
    gpu = _flag(argv, "--gpu")
    if gpu is not None:
        for part in str(gpu).split(","):
            part = part.strip()
            if part and part not in found:
                found.append(part)
    split = _flag(argv, "--layer-split")
    if split:
        for part in split.split(":", 1)[0].split(","):
            part = part.strip()
            if part and part not in found:
                found.append(part)
    return found


def _decode_cards(argv: list[str]) -> set[str]:
    """Cards a decode worker will load. No `--gpu` and no `--device` means card 0, which is the engine default."""
    found = set(_gpu_ids(argv))
    device = _flag(argv, "--device")
    if device:
        found.add(device)
    if not found:
        found.add("0")
    return found


def release_schedule(prefills: list[list[str]], decodes: list[list[str]]) -> bool:
    """True when a layer-split prefill names a card a decode worker also uses.

    Those two processes cannot be resident together. The router keeps the snapshot,
    quits the prefill process, and only then starts decode.
    """
    for pre in prefills:
        if not _flag(pre, "--layer-split"):
            continue
        cards = set(_gpu_ids(pre))
        if not cards:
            continue
        for dec in decodes:
            if cards & _decode_cards(dec):
                return True
    return False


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
                "Each worker needs its own card(s); --gpu 0,1,2,3 and --layer-split name every card they use"
            )
    return notes


def _wired(drafter: str, n_prefill: int, n_decode: int, prefill_batch: int = 1, decode_batch: int = 1) -> str:
    head = "strata-q4-lite, Qwen4-35B-A3B"
    if drafter == "mtp":
        head += ", MTP"
    elif drafter == "dflash2":
        head += ", DFlash2"
    elif drafter == "dspark":
        head = "basalt, DeepSeek-V4.1-Flash, DSpark"
    text = f"{head}, {n_prefill} prefill, {n_decode} decode"
    if prefill_batch > 1:
        text += f", prefill batch {prefill_batch}"
    if decode_batch > 1:
        text += f", decode batch {decode_batch}"
    return text


def plan(prefill_cmd, decode_cmd, host: str, port: int, queue_timeout: float = 600, prefill_batch_wait: float = 0.02,
         decode_batch_wait: float = 0.02) -> dict:
    prefill_argv = [command_argv(text) for text in command_strings(prefill_cmd)]
    decode_argv = [command_argv(text) for text in command_strings(decode_cmd)]
    check_commands(prefill_argv, decode_argv)
    drafter = check_drafter(prefill_argv, decode_argv)
    if host not in ("127.0.0.1", "localhost"):
        raise RouterError("the HTTP API in this version listens on localhost only")
    if queue_timeout < 0:
        raise RouterError("--queue-timeout must be zero or more")
    if prefill_batch_wait < 0:
        raise RouterError("--prefill-batch-wait must be zero or more")
    if decode_batch_wait < 0:
        raise RouterError("--decode-batch-wait must be zero or more")
    batches = [prefill_batch_n(argv) for argv in prefill_argv]
    batch_n = max(batches) if batches else 1
    decode_batches = [decode_batch_n(argv) for argv in decode_argv]
    decode_n = max(decode_batches) if decode_batches else 1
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
        "prefill_batch": batch_n,
        "prefill_batches": batches,
        "prefill_batch_wait": prefill_batch_wait,
        "decode_batch": decode_n,
        "decode_batches": decode_batches,
        "decode_batch_wait": decode_batch_wait,
        "kv_transport": "tcp-localhost",
        "pairing": "any prefill worker to any decode worker",
        "drafter": drafter,
        "spec": _spec_n(prefill_argv[0]) if prefill_argv else 0,
        "wired": _wired(drafter, len(prefill_argv), len(decode_argv), batch_n, decode_n),
        "not_wired": "the strata qwen4exp GGUF binary, Metal, SYCL, Loop, pictures, --parallel, a separate vision role, the router splitting one worker across cards",
    }
    if len(set(batches)) > 1:
        described["prefill_batch_note"] = (
            "prefill workers do not all use the same --edp-prefill-batch; each worker reads up to its own count"
        )
    if len(set(decode_batches)) > 1:
        described["decode_batch_note"] = (
            "decode workers do not all use the same --edp-decode-batch; each worker holds up to its own count"
        )
    if release_schedule(prefill_argv, decode_argv):
        described["schedule"] = "release"
        described["schedule_note"] = (
            "The layer-split prefill uses a card the decode worker also uses. "
            "The router starts that prefill, keeps the snapshot, quits the process, then starts decode."
        )
    else:
        described["schedule"] = "resident"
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
        self.prefill_batch = prefill_batch_n(self.argv) if role == "prefill" else 1
        self.decode_batch = decode_batch_n(self.argv) if role == "decode" else 1
        self.alive = True
        self.retired = False
        self.pump = None
        self.prefix_ids: list[int] = []   # last prompt this prefill worker read; used for prefix-aware routing


class WorkerPool:
    """Idle workers of one role. A request waits its turn, in order, until the queue timeout."""

    def __init__(self, role: str, workers: list[Worker], queue_timeout: float):
        if not workers:
            raise RouterError(f"need at least one {role} worker")
        self.role = role
        self.queue_timeout = queue_timeout
        self.configured = len(workers)
        self.workers = list(workers)
        self._idle: deque[Worker] = deque(worker for worker in workers if worker.alive)
        self._tickets: deque[object] = deque()
        self._waiting = 0
        self._restarting = 0
        self._closed = False
        self._cv = threading.Condition()

    def max_prefill_batch(self) -> int:
        """Largest opt-in among prefill workers that are still up. 1 is one prompt at a time."""
        with self._cv:
            caps = [worker.prefill_batch for worker in self.workers if worker.alive and worker.role == "prefill"]
        return max(caps) if caps else 1

    def max_decode_batch(self) -> int:
        """Largest opt-in among decode workers that are still up. 1 is one sequence at a time."""
        with self._cv:
            caps = [worker.decode_batch for worker in self.workers if worker.alive and worker.role == "decode"]
        return max(caps) if caps else 1

    def stats(self) -> dict:
        with self._cv:
            return {
                "configured": self.configured,
                "alive": sum(1 for worker in self.workers if worker.alive),
                "idle": len(self._idle),
                "waiting": self._waiting,
                "restarting": self._restarting,
            }

    def _pick_idle(self, prefix_ids: list[int] | None) -> Worker:
        """Prefer the idle prefill worker that shares the longest token prefix. Otherwise FIFO."""
        if self.role != "prefill" or not prefix_ids:
            return self._idle.popleft()
        best = None
        best_n = 0
        for worker in self._idle:
            n = _common_prefix(worker.prefix_ids, prefix_ids)
            if n > best_n:
                best_n = n
                best = worker
        if best is not None and best_n > 0:
            self._idle.remove(best)
            return best
        return self._idle.popleft()

    def acquire(self, prefix_ids: list[int] | None = None) -> Worker:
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
                        return self._pick_idle(prefix_ids)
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

    def snapshot(self) -> list[Worker]:
        with self._cv:
            return list(self.workers)

    def take_running(self) -> list[Worker]:
        """Mark the live workers of this role idle-no-more. The caller stops their processes."""
        with self._cv:
            running = [worker for worker in self.workers if worker.alive]
            for worker in running:
                worker.alive = False
            self._idle = deque(worker for worker in self._idle if worker.alive)
            self._cv.notify_all()
            return running

    def install(self, fresh: Worker) -> None:
        """Put a newly started worker back in this role, replacing the parked one with the same index."""
        leftover = None
        with self._cv:
            if self._closed:
                leftover = fresh
            else:
                fresh.alive = True
                fresh.retired = False
                self.workers = [item for item in self.workers if item.index != fresh.index]
                self._idle = deque(item for item in self._idle if item.index != fresh.index)
                self.workers.append(fresh)
                self._idle.append(fresh)
            self._cv.notify_all()
        if leftover is not None and leftover.engine is not None:
            leftover.engine.close()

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
            if worker.engine is None:
                continue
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

    def shutdown(self, timeout: float) -> None:
        """Ask the worker to exit and wait until the process is gone, so its cards are free."""
        if self.proc.poll() is not None:
            return
        try:
            self._send("QUIT")
        except (BrokenPipeError, OSError):
            pass
        try:
            self.proc.wait(timeout=max(0.1, timeout))
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass

    def _close(self) -> None:
        self.shutdown(5)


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


class _PrefillJob:
    """One request waiting to be read with whatever else is already queued."""

    def __init__(self, ids: list[int], max_new: int, sampling: dict, on_token=None):
        self.ids = ids
        self.max_new = max_new
        self.sampling = sampling
        self.on_token = on_token
        self.claimed = False
        self.pre = None
        self.error = None
        self.raw = None
        self.worker_index = None


class _DecodeJob:
    """One request waiting to be continued with whatever else is already queued."""

    def __init__(self, ids: list[int], max_new: int, sampling: dict, pre: dict, on_token=None):
        self.ids = ids
        self.max_new = max_new
        self.sampling = sampling
        self.pre = pre
        self.on_token = on_token
        self.claimed = False
        self.result = None
        self.error = None
        self.worker_index = None


class Router:
    def __init__(self, prefill: LineEngine, decode: LineEngine, eos: set[int], timeout: float,
                 kv_format: int | None, api_key: str, queue_timeout: float | None = None,
                 prefills=None, decodes=None, restart=None, release: bool = False,
                 prefill_batch_wait: float = 0.02, decode_batch_wait: float = 0.02):
        self.eos = eos
        self.timeout = timeout
        self.kv_format = kv_format
        self.api_key = api_key
        self.queue_timeout = self.timeout if queue_timeout is None else queue_timeout
        self.prefill_batch_wait = max(0.0, float(prefill_batch_wait))
        self.decode_batch_wait = max(0.0, float(decode_batch_wait))
        self._restart = restart
        self.release = release
        self._release_lock = threading.Lock()
        self._batch_q: deque = deque()
        self._batch_lock = threading.Lock()
        self._batch_cv = threading.Condition(self._batch_lock)
        self._batch_sealer = False
        self._batch_token = 0
        self._decode_q: deque = deque()
        self._decode_lock = threading.Lock()
        self._decode_cv = threading.Condition(self._decode_lock)
        self._decode_sealer = False
        self._decode_token = 0
        self.prefill_pool = WorkerPool("prefill", _workers_of("prefill", prefill, prefills), self.queue_timeout)
        self.decode_pool = WorkerPool("decode", _workers_of("decode", decode, decodes), self.queue_timeout)
        self.prefill = self.prefill_pool.workers[0].engine
        self.decode = self.decode_pool.workers[0].engine
        self._decode_cap_cv = threading.Condition()
        for worker in self.decode_pool.workers:
            attach_decode_pump(worker, self.timeout)

    def health(self) -> dict:
        prefill = self.prefill_pool.stats()
        decode = self.decode_pool.stats()
        if self.release:
            status = "ok" if prefill["configured"] and decode["configured"] else "degraded"
        else:
            status = "ok" if prefill["alive"] and decode["alive"] else "degraded"
        out = {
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
            "prefill_batch": self.prefill_pool.max_prefill_batch(),
            "decode_batch": self.decode_pool.max_decode_batch(),
        }
        if self.release:
            out["schedule"] = "release"
        return out

    def _can_restart(self, worker: Worker) -> bool:
        return self._restart is not None or bool(worker.argv)

    def _spawn(self, worker: Worker) -> Worker | None:
        if self._restart is not None:
            fresh = self._restart(worker)
            if fresh is None:
                return None
            fresh.role = worker.role
            fresh.index = worker.index
            attach_decode_pump(fresh, self.timeout)
            return fresh
        if not worker.argv:
            return None
        engine = SubprocessEngine(worker.argv)
        try:
            wait_ready(engine, self.timeout, worker.role)
        except Exception:
            engine.close()
            raise
        fresh = Worker(worker.role, worker.index, engine, worker.argv)
        attach_decode_pump(fresh, self.timeout)
        return fresh

    def _down(self, pool: WorkerPool, worker: Worker) -> None:
        will = self._can_restart(worker)
        if not pool.drop(worker, restarting=will):
            return
        stop_decode_pump(worker)
        with self._decode_cap_cv:
            self._decode_cap_cv.notify_all()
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
            with self._decode_cap_cv:
                self._decode_cap_cv.notify_all()

        threading.Thread(target=recover, name=f"edp-{worker.role}-{worker.index}", daemon=True).start()

    def _on(self, pool: WorkerPool, fn, prefix_ids: list[int] | None = None):
        worker = pool.acquire(prefix_ids)
        try:
            return fn(worker)
        except Exception as exc:
            if _is_down(exc) or _engine_dead(worker.engine):
                self._down(pool, worker)
            raise
        finally:
            if not worker.retired:
                pool.release(worker)

    def _prefill(self, ids: list[int], max_new: int, sampling: dict, on_token=None) -> dict:
        # A shared card (release) and a worker that did not opt in stay one prompt, one forward.
        if self.release or self.prefill_pool.max_prefill_batch() <= 1:
            def run(worker: Worker) -> dict:
                raw = _receive_prefill(worker.engine, ids, max_new, sampling, self.timeout, on_token)
                raw["prefill_worker"] = worker.index
                worker.prefix_ids = list(ids)
                return raw
            # Back in the pool before the CRC, so the next prompt can start while this snapshot is checked.
            raw = self._on(self.prefill_pool, run, ids)
            pre = _finish_prefill(raw["plines"], raw["blob"], ids, max_new, self.eos, self.kv_format)
            pre["prefill_worker"] = raw["prefill_worker"]
            return pre
        return self._prefill_coalesced(ids, max_new, sampling, on_token)

    def _clear_batch_sealer(self, token: int) -> None:
        with self._batch_lock:
            if self._batch_sealer and self._batch_token == token:
                self._batch_sealer = False
                self._batch_token += 1
                self._batch_cv.notify_all()

    def _prefill_coalesced(self, ids: list[int], max_new: int, sampling: dict, on_token=None) -> dict:
        """Wait briefly for other prompts, then one prefill worker reads that group together."""
        job = _PrefillJob(ids, max_new, sampling, on_token)
        with self._batch_lock:
            self._batch_q.append(job)
            self._batch_cv.notify_all()
        while job.pre is None and job.error is None:
            token = None
            with self._batch_lock:
                if job.pre is not None or job.error is not None:
                    break
                if job.claimed or self._batch_sealer:
                    self._batch_cv.wait()
                    continue
                self._batch_sealer = True
                token = self._batch_token
            try:
                self._seal_prefill_batch(token)
            finally:
                self._clear_batch_sealer(token)
        if job.error is not None:
            raise job.error
        return job.pre

    def _seal_prefill_batch(self, token: int) -> None:
        group: list[_PrefillJob] = []
        worker = None
        try:
            cap = max(1, self.prefill_pool.max_prefill_batch())
            deadline = time.monotonic() + self.prefill_batch_wait
            with self._batch_lock:
                while True:
                    waiting = [job.ids for job in self._batch_q]
                    take = prefill_group_take(waiting, cap)
                    # A full request count, or a token budget that already left someone waiting, starts now.
                    # Two or more waiting prompts also start now: packing them does not need another
                    # arrival, and waiting only delays every TTFT in that group.
                    if take < len(waiting) or len(self._batch_q) >= cap or take >= 2:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._batch_cv.wait(remaining)
                n = prefill_group_take([job.ids for job in self._batch_q], cap)
                for _ in range(n):
                    item = self._batch_q.popleft()
                    item.claimed = True
                    group.append(item)
            # Another prefill worker can form its own group while this one runs.
            self._clear_batch_sealer(token)
            if not group:
                return
            hint = group[0].ids if group else None
            worker = self.prefill_pool.acquire(hint)
            keep = prefill_group_take([job.ids for job in group], worker.prefill_batch)
            extra = group[keep:]
            group = group[:keep]
            if extra:
                with self._batch_lock:
                    for item in reversed(extra):
                        item.claimed = False
                        self._batch_q.appendleft(item)
                    self._batch_cv.notify_all()
            if group:
                self._run_prefill_group(worker, group)
        except Exception as exc:
            err = exc if isinstance(exc, RouterError) else RouterError(str(exc))
            for item in group:
                if item.pre is None and item.error is None and item.raw is None:
                    item.error = err
            if worker is not None and (_is_down(exc) or _engine_dead(worker.engine)):
                self._down(self.prefill_pool, worker)
        finally:
            if worker is not None and not worker.retired:
                self.prefill_pool.release(worker)
            self._finish_prefill_jobs(group)
            with self._batch_lock:
                for item in group:
                    if item.pre is None and item.error is None:
                        item.error = RouterError("the prefill batch did not finish")
                self._batch_cv.notify_all()

    def _finish_prefill_jobs(self, group: list) -> None:
        """Check snapshots after the prefill worker is back in the pool."""
        for job in group:
            if job.raw is None or job.pre is not None or job.error is not None:
                continue
            plines, blob = job.raw
            try:
                pre = _finish_prefill(plines, blob, job.ids, job.max_new, self.eos, self.kv_format)
                pre["prefill_worker"] = job.worker_index
                job.pre = pre
            except RouterError as exc:
                job.error = exc

    def _run_prefill_group(self, worker: Worker, group: list) -> None:
        try:
            if len(group) == 1:
                raw = _receive_prefill(
                    worker.engine, group[0].ids, group[0].max_new, group[0].sampling,
                    self.timeout, group[0].on_token)
                group[0].raw = (raw["plines"], raw["blob"])
                group[0].worker_index = worker.index
                worker.prefix_ids = list(group[0].ids)
                return
            results = prefill_batch_phase(
                worker.engine,
                [(job.ids, job.max_new, job.sampling) for job in group],
                self.eos, self.timeout, self.kv_format, [job.on_token for job in group], check=False)
            for job, pre in zip(group, results):
                if isinstance(pre, RouterError):
                    job.error = pre
                else:
                    job.raw = pre
                    job.worker_index = worker.index
            if group:
                worker.prefix_ids = list(group[-1].ids)
        except Exception as exc:
            err = exc if isinstance(exc, RouterError) else RouterError(str(exc))
            for job in group:
                if job.pre is None and job.error is None and job.raw is None:
                    job.error = err
            if _is_down(exc) or _engine_dead(worker.engine):
                self._down(self.prefill_pool, worker)

    def _decode(self, ids: list[int], max_new: int, sampling: dict, pre: dict, on_token=None) -> dict:
        """If the decode worker dies, give this same blob to another live one. An ERR does not move.

        A failure after decode tokens were already handed to `on_token` does not move: those tokens are already
        on the wire, and a second worker would sample a new continuation.
        """
        if self.decode_pool.max_decode_batch() > 1:
            return self._decode_continuous(ids, max_new, sampling, pre, on_token)
        tried: set[int] = set()
        last: BaseException | None = None
        attempts = 0
        while attempts < self.decode_pool.configured:
            attempts += 1
            try:
                def run(worker: Worker, pre=pre) -> dict:
                    tried.add(worker.index)
                    result = decode_phase(worker.engine, ids, max_new, sampling, self.timeout, pre, on_token)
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

    def _pick_decode_pump(self) -> tuple[Worker, DecodePump] | None:
        for worker in self.decode_pool.snapshot():
            if not worker.alive or worker.decode_batch <= 1:
                continue
            pump = attach_decode_pump(worker, self.timeout)
            if pump is not None and pump.free_slots > 0 and pump._dead is None:
                return worker, pump
        return None

    def _decode_continuous(self, ids: list[int], max_new: int, sampling: dict, pre: dict, on_token=None) -> dict:
        """Admit this hand-off into a free slot on a batch decode worker. Other slots may already be decoding."""
        deadline = time.monotonic() + self.queue_timeout
        tried: set[int] = set()
        last: BaseException | None = None
        while True:
            picked = self._pick_decode_pump()
            if picked is None:
                remaining = deadline - time.monotonic()
                alive = any(worker.alive and worker.decode_batch > 1 for worker in self.decode_pool.snapshot())
                if not alive:
                    raise RouterUnavailable("no decode worker is running")
                if remaining <= 0:
                    raise RouterBusy("every decode worker is busy")
                with self._decode_cap_cv:
                    self._decode_cap_cv.wait(min(0.05, remaining))
                continue
            worker, pump = picked
            try:
                result = pump.continue_one(
                    ids, max_new, sampling, self.timeout, pre, on_token, queue_timeout=self.queue_timeout)
                result["prefill_worker"] = pre["prefill_worker"]
                result["decode_worker"] = worker.index
                with self._decode_cap_cv:
                    self._decode_cap_cv.notify_all()
                return result
            except Exception as exc:
                with self._decode_cap_cv:
                    self._decode_cap_cv.notify_all()
                if _is_down(exc) or _engine_dead(worker.engine) or pump._dead is not None:
                    tried.add(worker.index)
                    last = exc
                    self._down(self.decode_pool, worker)
                    if not self.decode_pool.has_untried(tried):
                        raise RouterError(str(last) if last else "the decode worker failed")
                    continue
                raise

    def _stop_engine(self, engine) -> None:
        if engine is None:
            return
        shutdown = getattr(engine, "shutdown", None)
        if callable(shutdown):
            shutdown(max(self.timeout, 5))
            return
        try:
            engine.close()
        except Exception:
            pass

    def _park(self, pool: WorkerPool) -> None:
        for worker in pool.take_running():
            stop_decode_pump(worker)
            self._stop_engine(worker.engine)

    def _ensure(self, pool: WorkerPool) -> None:
        for worker in pool.snapshot():
            if worker.alive and not _engine_dead(worker.engine):
                continue
            fresh = self._spawn(worker)
            if fresh is None:
                raise RouterUnavailable(f"no {pool.role} worker is running")
            attach_decode_pump(fresh, self.timeout)
            pool.install(fresh)

    def _acquire_release(self) -> None:
        if self.queue_timeout == 0:
            got = self._release_lock.acquire(blocking=False)
        else:
            got = self._release_lock.acquire(timeout=self.queue_timeout)
        if not got:
            raise RouterBusy("the cards are in use")

    def _generate_resident(self, body: dict, on_token=None) -> dict:
        ids = _prompt_ids(body)
        max_new = int(body.get("max_tokens", body.get("max_new", 16)))
        if max_new < 1:
            raise RouterError("max_new must be at least 1")
        sampling = _sampling(body)
        # The prefill worker is back in the pool before the snapshot check and before decode starts.
        pre = self._prefill(ids, max_new, sampling, on_token)
        if pre["early"] is not None:
            result = pre["early"]
            result["prefill_worker"] = pre["prefill_worker"]
            return self._payload(ids, result)
        return self._payload(ids, self._decode(ids, max_new, sampling, pre, on_token))

    def _generate_release(self, body: dict, on_token=None) -> dict:
        """One request when prefill and decode share a card. Only one of those processes is alive at a time."""
        self._acquire_release()
        try:
            ids = _prompt_ids(body)
            max_new = int(body.get("max_tokens", body.get("max_new", 16)))
            if max_new < 1:
                raise RouterError("max_new must be at least 1")
            sampling = _sampling(body)
            self._park(self.decode_pool)
            self._ensure(self.prefill_pool)
            pre = self._prefill(ids, max_new, sampling, on_token)
            if pre["early"] is not None:
                result = pre["early"]
                result["prefill_worker"] = pre["prefill_worker"]
                return self._payload(ids, result)
            self._park(self.prefill_pool)
            self._ensure(self.decode_pool)
            return self._payload(ids, self._decode(ids, max_new, sampling, pre, on_token))
        finally:
            self._release_lock.release()

    def generate(self, body: dict, on_token=None) -> dict:
        """One JSON-shaped answer. `on_token(token_id)` runs as each `T` line arrives, before this returns."""
        if self.release:
            return self._generate_release(body, on_token)
        return self._generate_resident(body, on_token)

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
        for worker in self.decode_pool.snapshot():
            stop_decode_pump(worker)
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

        def _begin_sse(self) -> None:
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def _chunk(self, data: bytes) -> None:
            self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
            self.wfile.flush()

        def _end_chunks(self) -> None:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def _sse(self, obj) -> None:
            if obj == "[DONE]":
                raw = b"data: [DONE]\n\n"
            else:
                raw = b"data: " + json.dumps(obj).encode() + b"\n\n"
            self._chunk(raw)

        def _sse_error(self, message: str) -> None:
            """Headers are already out. An error object, then [DONE]. No finish_reason: that would look like a finished answer."""
            try:
                self._sse({"error": {"type": "server_error", "message": message}})
                self._sse("[DONE]")
                self._end_chunks()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def _stream_reply(self, body: dict) -> None:
            headers_sent = False
            failed_write = False
            sent_ids: list[int] = []

            def on_token(token: int) -> None:
                nonlocal headers_sent, failed_write
                if failed_write:
                    return
                try:
                    if not headers_sent:
                        self._begin_sse()
                        headers_sent = True
                    sent_ids.append(int(token))
                    self._sse({
                        "id": "edp",
                        "object": "text_completion",
                        "model": "qwen4-35b-a3b",
                        "choices": [{
                            "index": 0,
                            "text": str(int(token)),
                            "token_ids": [int(token)],
                            "finish_reason": None,
                        }],
                    })
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    failed_write = True

            try:
                payload = router.generate(body, on_token)
            except (RouterBusy, RouterUnavailable) as exc:
                if not headers_sent:
                    self._json(503, {"error": str(exc)})
                    return
                if not failed_write:
                    self._sse_error(str(exc))
                return
            except (RouterError, EdpError, ValueError) as exc:
                if not headers_sent:
                    self._json(400, {"error": str(exc)})
                    return
                if not failed_write:
                    self._sse_error(str(exc))
                return
            if failed_write:
                return
            ids = payload["choices"][0]["token_ids"]
            if ids[:len(sent_ids)] != sent_ids:
                if not headers_sent:
                    self._begin_sse()
                    headers_sent = True
                self._sse_error("the tokens already sent do not match the answer")
                return
            if not headers_sent:
                self._begin_sse()
            try:
                for token in ids[len(sent_ids):]:
                    self._sse({
                        "id": "edp",
                        "object": "text_completion",
                        "model": "qwen4-35b-a3b",
                        "choices": [{
                            "index": 0,
                            "text": str(int(token)),
                            "token_ids": [int(token)],
                            "finish_reason": None,
                        }],
                    })
                choice = payload["choices"][0]
                self._sse({
                    "id": payload["id"],
                    "object": payload["object"],
                    "model": payload["model"],
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "token_ids": [],
                        "finish_reason": choice["finish_reason"],
                    }],
                    "usage": payload["usage"],
                    "edp": payload["edp"],
                })
                self._sse("[DONE]")
                self._end_chunks()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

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
            except json.JSONDecodeError as exc:
                self._json(400, {"error": str(exc)})
                return
            if not isinstance(body, dict):
                self._json(400, {"error": "the body must be a JSON object"})
                return
            if "stream" in body and not isinstance(body["stream"], bool):
                self._json(400, {"error": "stream must be true or false"})
                return
            if body.get("stream") is True:
                self._stream_reply(body)
                return
            try:
                payload = router.generate(body)
            except (RouterBusy, RouterUnavailable) as exc:
                self._json(503, {"error": str(exc)})
                return
            except (RouterError, EdpError, ValueError) as exc:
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
    batch_wait = float(getattr(args, "prefill_batch_wait", 0.02))
    decode_wait = float(getattr(args, "decode_batch_wait", 0.02))
    try:
        described = plan(args.prefill_cmd, args.decode_cmd, args.host, args.port, queue_timeout, batch_wait, decode_wait)
    except (RouterError, ValueError) as exc:
        sys.stderr.write(f"edp: {exc}\n")
        return 2
    if args.edp_command == "plan":
        sys.stdout.write(json.dumps(described, indent=2) + "\n")
        return 0
    for note in described.get("gpu_warnings", []):
        sys.stderr.write(f"edp: {note}\n")
    kv = None
    family = getattr(args, "family", "") or ""
    kv_names = DS41_KV_ID if family in ("deepseek41", "ds41") else KV_ID
    if getattr(args, "kv", ""):
        if args.kv not in kv_names:
            if family in ("deepseek41", "ds41"):
                sys.stderr.write("edp: --family deepseek41 --kv must be fp8 or fp16\n")
            else:
                sys.stderr.write("edp: --kv must be fp16, int8, fp8, k8v4, q4_0, seal4, seal2 or nvfp4\n")
            return 2
        kv = kv_names[args.kv]
    timeout = float(args.ready_timeout)
    release = described["schedule"] == "release"
    prefills: list[Worker] = []
    decodes: list[Worker] = []
    try:
        prefills = _start_role(described["prefill_cmds"], "prefill", timeout)
        if release:
            sys.stderr.write(
                "edp: the layer-split prefill uses a card the decode worker also uses. "
                "Decode starts after that prefill process exits.\n"
            )
            for index, argv in enumerate(described["decode_cmds"]):
                parked = Worker("decode", index, None, argv)
                parked.alive = False
                decodes.append(parked)
        else:
            decodes = _start_role(described["decode_cmds"], "decode", timeout)
    except (RouterError, OSError) as exc:
        for worker in prefills:
            if worker.engine is not None:
                worker.engine.close()
        sys.stderr.write(f"edp: {exc}\n")
        return 1
    router = Router(
        prefills[0].engine, decodes[0].engine, _eos(args.eos), timeout, kv, args.api_key or "",
        queue_timeout, prefills=prefills, decodes=decodes, release=release,
        prefill_batch_wait=batch_wait, decode_batch_wait=decode_wait,
    )
    serve_http(router, args.host, args.port)
    return 0


def _add_edp_arguments(item) -> None:
    item.add_argument("--prefill-cmd", action="append", required=True,
                      help="worker command with --serve --edp-role prefill (strata-q4-lite or basalt). Repeat once per prefill worker")
    item.add_argument("--decode-cmd", action="append", required=True,
                      help="worker command with --serve --edp-role decode. Repeat once per decode worker")
    item.add_argument("--host", default="127.0.0.1")
    item.add_argument("--port", type=int, default=8090)
    item.add_argument("--api-key", default="")
    item.add_argument("--eos", default="248046,248044")
    item.add_argument("--ready-timeout", type=float, default=1800)
    item.add_argument("--queue-timeout", type=float, default=600,
                      help="seconds to wait for a free worker (0 fails at once when all of that role are busy)")
    item.add_argument("--prefill-batch-wait", type=float, default=0.02,
                      help="seconds to wait for a second prompt when only one is queued with --edp-prefill-batch "
                           "(0 starts at once; two or more already waiting start without this wait)")
    item.add_argument("--decode-batch-wait", type=float, default=0.02,
                      help="kept for compatibility; continuous decode admission does not wait to form a closed batch")
    item.add_argument("--kv", default="")
    item.add_argument("--family", default="",
                      help="qwen4 (default) or deepseek41: DeepSeek uses DS41 snapshots and --kv fp8|fp16")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Qwen4-35B-A3B prefill-decode router")
    sub = ap.add_subparsers(dest="edp_command", required=True)
    for name in ("plan", "serve"):
        _add_edp_arguments(sub.add_parser(name))
    raise SystemExit(main(ap.parse_args()))
