"""A GPU-free stand-in for `strata-q4-lite --serve --edp-role`.

Tests spawn one process per worker. It speaks the same lines and the same localhost
hand-off as the engine. It does not load a model. A prefill stand-in also accepts
`EBATCH n` followed by n GEN lines, and pushes one snapshot per prompt. A decode
stand-in with `--edp-decode-batch N` (N>1) runs a continuous pump: `BGEN` / `BSTOP`,
`BT` / `BDONE` per slot, and a stdin reader so a second `EDP_PULL` can arrive mid-decode.

  python serve/edp_fake_worker.py prefill LOG [SENTINEL]
  python serve/edp_fake_worker.py decode LOG [--edp-decode-batch N]

If SENTINEL is a path that exists, the first GEN deletes it and the process exits.
The router starts the same command again; the file is gone, so the new process stays up.
"""

from __future__ import annotations

import sys
if sys.platform == "win32":
    # CPython 3.12's WMI helper (_wmi, behind platform.system() / uname()) takes an access violation in a worker thread when WMI refuses the
    # account (0x80041003) and the caller has already gone (DIAG-WINHOST-0216). Without _wmi, platform uses the registry and the environment.
    sys.modules["_wmi"] = None

import os
import queue
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import edp_format as fmt
from serve import edp_wire as wire


def _ids_of(line: str) -> list[int]:
    return [int(x) for x in line.split()[-1].split(",")]


def _emit_prefill(line: str, framed: bool, slot: int) -> None:
    parts = line.split()
    ids = _ids_of(line)
    push = next(p.split("=", 1)[1] for p in parts if p.startswith("edp_push="))
    host, port_s = push.rsplit(":", 1)
    token = 1000 + (sum(ids) % 50)
    blob = _blob(ids, token)
    wire.push_blob(host, int(port_s), blob, 5)
    if framed:
        sys.stdout.write(f"EITEM {slot}\n")
    sys.stdout.write(f"T {token}\n")
    sys.stdout.write(f"EDP_KV {len(blob)} {len(ids)} {token}\n")
    sys.stdout.write(f"DONE 1 {len(ids)} 1.0 0.0 length 0 0 0 0 0\n")
    sys.stdout.flush()


def _blob(ids: list[int], token: int) -> bytes:
    info = {
        "kv_format": 1, "n_layers": 40, "pos": len(ids), "max_ctx": 8192, "first_token": token,
        "ple0": ids[-2] if len(ids) > 1 else 0, "ple1": ids[-1],
        "gdn_s_bytes": 8, "gdn_hist_bytes": 4, "ple_hist_bytes": 4,
    }
    prime = fmt.pack_mtp_prime(2, 6, [token, 0], [1.0])
    meta = fmt.pack_df2_meta(1, 1, 1, 1, 1, [token])
    return fmt.pack(info, [
        (fmt.KIND_GDN_S, 0, 0, b"state"),
        (fmt.KIND_MTP_PRIME, fmt.MTP_LAYER, 0, prime),
        (fmt.KIND_DF2_META, -1, 0, meta),
    ])


def _held_count(slots: list) -> int:
    return sum(1 for slot in slots if slot is not None)


def _free_slot(slots: list) -> int:
    for index, slot in enumerate(slots):
        if slot is None:
            return index
    slots.append(None)
    return len(slots) - 1


def _lowest_free(slots: list) -> int:
    for index, slot in enumerate(slots):
        if slot is None:
            return index
    return -1


def _arm_line(kind: str, slot: int, pos: int, token: int, named: bool) -> str:
    if named:
        return f"{kind} {slot} {pos} {token}\n"
    return f"{kind} {pos} {token}\n"


def _match_slot(slots: list, ids: list[int]) -> int | None:
    found = None
    for index, slot in enumerate(slots):
        if slot is None or not slot.get("armed"):
            continue
        held_ids = slot.get("ids") or []
        info = slot["info"]
        if len(ids) != info["pos"] + 1:
            continue
        if ids[-1] != info["first_token"]:
            continue
        if held_ids != ids[:-1]:
            continue
        if found is not None:
            return -1
        found = index
    if found is not None:
        return found
    armed = [index for index, slot in enumerate(slots) if slot is not None and slot.get("armed")]
    if len(armed) == 1:
        return armed[0]
    return None


def _emit_solo_decode(slot: dict) -> None:
    info = slot["info"]
    sys.stdout.write(f"T {info['first_token']}\n")
    sys.stdout.write("T 12\n")
    sys.stdout.write("DONE 2 5 1.0 2.0 length 0 0 4 0 0\n")
    sys.stdout.flush()


def _emit_batch_decode(index: int, slot: dict) -> None:
    info = slot["info"]
    sys.stdout.write(f"BT {index} {info['first_token']}\n")
    sys.stdout.write(f"BT {index} 12\n")
    sys.stdout.write(f"BDONE {index} 2 length 1.0\n")
    sys.stdout.flush()


def _flag(argv: list[str], name: str) -> str | None:
    if name not in argv:
        return None
    i = argv.index(name)
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        return None
    return argv[i + 1]


def _decode_batch_n(argv: list[str]) -> int:
    raw = _flag(argv, "--edp-decode-batch")
    if raw is None or not raw.isdigit():
        return 1
    return max(1, int(raw))


def _log(log_path: str, text: str) -> None:
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


def _parse_bgen(line: str) -> tuple[int, int, list[int]]:
    parts = line.split()
    if len(parts) < 4:
        raise ValueError("expected: BGEN <slot> <max_new> [key=value ...] <ids>")
    slot = int(parts[1])
    max_new = int(parts[2])
    ids = [int(x) for x in parts[-1].split(",")]
    return slot, max_new, ids


def _ids_match(slot: dict, ids: list[int]) -> bool:
    info = slot["info"]
    held = slot.get("ids") or []
    return (slot.get("armed") and len(ids) == info["pos"] + 1
            and ids[-1] == info["first_token"] and held == ids[:-1])


def _run_decode_pump(n: int, log_path: str) -> int:
    """Continuous decode: poll stdin between fake tokens so another slot can join."""
    inbox: queue.Queue = queue.Queue()

    def reader() -> None:
        while True:
            line = sys.stdin.readline()
            inbox.put(line)
            if not line:
                return

    threading.Thread(target=reader, daemon=True).start()
    delay = float(os.environ.get("EDP_FAKE_BT_DELAY", "0.08"))
    slots: list = [None] * n
    pending_arm = -1
    named_slots = True

    def handle(line: str) -> bool:
        nonlocal pending_arm
        if line == "QUIT":
            return True
        if not line:
            return False
        if line.startswith("EDP_PULL "):
            index = _lowest_free(slots)
            if index < 0:
                sys.stdout.write(
                    f"ERR EDP_FULL: every decode slot is held ({n}); wait for BDONE or raise --edp-decode-batch\n")
                sys.stdout.flush()
                _log(log_path, "EDP_FULL")
                return False
            _verb, host, port_s = line.split()
            blob = wire.pull_blob(host, int(port_s), 5)
            info, sections = fmt.unpack(blob)
            slots[index] = {"info": info, "sections": sections, "ids": None, "armed": False,
                            "active": False, "made": 0, "limit": 0, "cancel": False, "started": 0.0}
            pending_arm = index
            sys.stdout.write(_arm_line("EDP_NEED_ARM", index, info["pos"], info["first_token"], named_slots))
            sys.stdout.flush()
            _log(log_path, f"PULL slot {index}")
            return False
        if line.startswith("EDP_ARM "):
            ids = [int(x) for x in line.split(" ", 1)[1].split(",")]
            if pending_arm < 0 or pending_arm >= len(slots) or slots[pending_arm] is None:
                sys.stdout.write("ERR EDP_ARM: pull a hand-off first\n")
                sys.stdout.flush()
                return False
            slot = slots[pending_arm]
            info = slot["info"]
            if len(ids) != info["pos"]:
                sys.stdout.write("ERR EDP_ARM length\n")
                sys.stdout.flush()
                return False
            slot["ids"] = ids
            slot["armed"] = True
            sys.stdout.write(_arm_line("EDP_OK", pending_arm, info["pos"], info["first_token"], named_slots))
            sys.stdout.flush()
            pending_arm = -1
            return False
        if line.startswith("BGEN "):
            try:
                slot_i, max_new, ids = _parse_bgen(line)
            except ValueError as exc:
                sys.stdout.write(f"ERR {exc}\n")
                sys.stdout.flush()
                return False
            if slot_i < 0 or slot_i >= n or slots[slot_i] is None:
                sys.stdout.write(f"ERR BGEN: no such slot ({n} slots)\n")
                sys.stdout.flush()
                return False
            slot = slots[slot_i]
            if slot.get("active"):
                sys.stdout.write(f"ERR BGEN: slot {slot_i} is already decoding\n")
                sys.stdout.flush()
                return False
            if not slot.get("armed"):
                sys.stdout.write(f"ERR BGEN: slot {slot_i} is not armed\n")
                sys.stdout.flush()
                return False
            if not _ids_match(slot, ids):
                sys.stdout.write(f"ERR BGEN: slot {slot_i} hand-off does not match these ids\n")
                sys.stdout.flush()
                return False
            slot["active"] = True
            slot["made"] = 0
            slot["limit"] = max(1, min(max_new, 2) if max_new > 0 else 1)
            slot["cancel"] = False
            slot["started"] = time.monotonic()
            _log(log_path, f"BGEN {slot_i}")
            return False
        if line.startswith("BSTOP "):
            try:
                slot_i = int(line.split()[1])
            except (IndexError, ValueError):
                sys.stdout.write(f"ERR BSTOP: no such slot ({n} slots)\n")
                sys.stdout.flush()
                return False
            if slot_i < 0 or slot_i >= n or slots[slot_i] is None or not slots[slot_i].get("active"):
                sys.stdout.write(f"ERR BSTOP: slot {slot_i} is not decoding\n")
                sys.stdout.flush()
                return False
            slots[slot_i]["cancel"] = True
            return False
        if line.startswith("GEN ") or line.startswith("EBATCH_DECODE "):
            sys.stdout.write("ERR EDP decode batch: use BGEN <slot> <max_new> [key=value ...] <ids>\n")
            sys.stdout.flush()
            return False
        sys.stdout.write("ERR expected EDP_PULL, EDP_ARM, BGEN, BSTOP or QUIT\n")
        sys.stdout.flush()
        return False

    def finish(index: int, reason: str) -> None:
        slot = slots[index]
        if slot is None:
            return
        made = slot.get("made") or 0
        ms = (time.monotonic() - slot.get("started", time.monotonic())) * 1000.0
        sys.stdout.write(f"BDONE {index} {made} {reason} {ms:.1f}\n")
        sys.stdout.flush()
        _log(log_path, f"BDONE {index}")
        slots[index] = None

    def emit_window() -> None:
        for index, slot in enumerate(slots):
            if slot is None or not slot.get("active"):
                continue
            if slot.get("cancel"):
                finish(index, "cancel")
                continue
            info = slot["info"]
            tok = info["first_token"] if slot["made"] == 0 else 12
            sys.stdout.write(f"BT {index} {tok}\n")
            sys.stdout.flush()
            slot["made"] += 1
            if slot["made"] >= slot["limit"]:
                finish(index, "length")

    def drain_nowait() -> bool:
        while True:
            try:
                raw = inbox.get_nowait()
            except queue.Empty:
                return False
            if not raw:
                return True
            if handle(raw.rstrip("\r\n")):
                return True

    def wait_stdin(timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                try:
                    raw = inbox.get_nowait()
                except queue.Empty:
                    return False
            else:
                try:
                    raw = inbox.get(timeout=remaining)
                except queue.Empty:
                    return False
            if not raw:
                return True
            if handle(raw.rstrip("\r\n")):
                return True
            if remaining <= 0:
                return False

    while True:
        if drain_nowait():
            return 0
        active = any(slot is not None and slot.get("active") for slot in slots)
        if not active:
            raw = inbox.get()
            if not raw:
                return 0
            if handle(raw.rstrip("\r\n")):
                return 0
            continue
        emit_window()
        if wait_stdin(delay):
            return 0


def main() -> int:
    role = sys.argv[1]
    log_path = sys.argv[2]
    extra = sys.argv[3:]
    sentinel = extra[0] if extra and not extra[0].startswith("--") else ""
    decode_n = _decode_batch_n(extra) if role == "decode" else 1
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"ready {role} {os.getpid()}\n")
    sys.stdout.write(f"INFO engine=edp-fake edp={role}\n")
    sys.stdout.write("READY 8192 stop\n")
    sys.stdout.flush()
    if role == "decode" and decode_n > 1:
        return _run_decode_pump(decode_n, log_path)
    slots: list = []
    pending_arm = -1
    named_slots = False
    while True:
        line = sys.stdin.readline()
        if not line:
            return 0
        line = line.rstrip("\r\n")
        if line == "QUIT":
            return 0
        if not line:
            continue
        if role == "prefill" and line.startswith("EBATCH "):
            n = int(line.split()[1])
            gens = []
            for _ in range(n):
                nxt = sys.stdin.readline()
                if not nxt:
                    return 0
                gens.append(nxt.rstrip("\r\n"))
            if sentinel and os.path.exists(sentinel):
                os.remove(sentinel)
                return 3
            for index, gen in enumerate(gens):
                _emit_prefill(gen, n > 1, index)
            sys.stdout.write(f"EBATCH_DONE {n}\n")
            sys.stdout.flush()
        elif role == "prefill" and line.startswith("GEN "):
            if sentinel and os.path.exists(sentinel):
                os.remove(sentinel)
                return 3
            _emit_prefill(line, False, 0)
        elif role == "decode" and line.startswith("EDP_PULL "):
            _verb, host, port_s = line.split()
            blob = wire.pull_blob(host, int(port_s), 5)
            info, sections = fmt.unpack(blob)
            index = _free_slot(slots)
            slots[index] = {"info": info, "sections": sections, "ids": None, "armed": False}
            pending_arm = index
            if _held_count(slots) > 1:
                named_slots = True
            sys.stdout.write(_arm_line("EDP_NEED_ARM", index, info["pos"], info["first_token"], named_slots))
            sys.stdout.flush()
        elif role == "decode" and line.startswith("EDP_ARM "):
            ids = [int(x) for x in line.split(" ", 1)[1].split(",")]
            if pending_arm < 0 or pending_arm >= len(slots) or slots[pending_arm] is None:
                sys.stdout.write("ERR EDP_ARM: pull a hand-off first\n")
                sys.stdout.flush()
                continue
            slot = slots[pending_arm]
            info = slot["info"]
            if len(ids) != info["pos"]:
                sys.stdout.write("ERR EDP_ARM length\n")
                sys.stdout.flush()
                continue
            slot["ids"] = ids
            slot["armed"] = True
            sys.stdout.write(_arm_line("EDP_OK", pending_arm, info["pos"], info["first_token"], named_slots))
            sys.stdout.flush()
            pending_arm = -1
        elif role == "decode" and line.startswith("EBATCH_DECODE "):
            n = int(line.split()[1])
            gens = []
            for _ in range(n):
                nxt = sys.stdin.readline()
                if not nxt:
                    return 0
                gens.append(nxt.rstrip("\r\n"))
            named_slots = True
            order = []
            bad = None
            for index, gen in enumerate(gens):
                ids = _ids_of(gen)
                found = _match_slot(slots, ids)
                if found is None or found < 0 or found in order:
                    bad = index
                    break
                order.append(found)
            if bad is not None:
                sys.stdout.write(f"ERR EBATCH_DECODE item {bad}: no armed hand-off matches this GEN\n")
                sys.stdout.flush()
                continue
            if n == 1:
                _emit_solo_decode(slots[order[0]])
                slots[order[0]] = None
                sys.stdout.write("EBATCH_DONE 1\n")
                sys.stdout.flush()
                continue
            for found in order:
                _emit_batch_decode(found, slots[found])
                slots[found] = None
            sys.stdout.write(f"EBATCH_DONE {n}\n")
            sys.stdout.flush()
        elif role == "decode" and line.startswith("GEN "):
            ids = _ids_of(line)
            found = _match_slot(slots, ids)
            if found is None or found < 0:
                sys.stdout.write("ERR EDP decode worker will not prefill; EDP_PULL and EDP_ARM a hand-off that is a "
                                 "prefix of this prompt\n")
                sys.stdout.flush()
                continue
            _emit_solo_decode(slots[found])
            slots[found] = None
        else:
            sys.stdout.write("ERR unexpected " + line.split()[0] + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(0)
