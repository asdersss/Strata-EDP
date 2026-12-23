"""A GPU-free stand-in for `strata-q4-lite --serve --edp-role`.

Tests spawn one process per worker. It speaks the same lines and the same localhost
hand-off as the engine. It does not load a model. A prefill stand-in also accepts
`EBATCH n` followed by n GEN lines, and pushes one snapshot per prompt. A decode
stand-in holds several imported snapshots and accepts `EBATCH_DECODE n`.

  python serve/edp_fake_worker.py prefill LOG [SENTINEL]
  python serve/edp_fake_worker.py decode LOG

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


def main() -> int:
    role = sys.argv[1]
    log_path = sys.argv[2]
    sentinel = sys.argv[3] if len(sys.argv) > 3 else ""
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"ready {role} {os.getpid()}\n")
    sys.stdout.write(f"INFO engine=edp-fake edp={role}\n")
    sys.stdout.write("READY 8192 stop\n")
    sys.stdout.flush()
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
