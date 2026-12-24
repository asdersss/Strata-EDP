"""CPU checks for DeepSeek EDP batch-prefill and continuous decode-batch. No GPU."""
from __future__ import annotations

import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))

from serve import edp_format as fmt  # noqa: E402
from serve import edp_router  # noqa: E402
from serve import edp_wire as wire  # noqa: E402


class Ds41BatchPlanTest(unittest.TestCase):
    def test_plan_reports_prefill_batch(self):
        pre = (
            "./engine/third_party/basalt/bin/basalt --serve --edp-role prefill "
            "--edp-prefill-batch 2 --model a.basalt --gpu 0,1,2,3 --gpu-mode peer "
            "--ple-io direct --spec 0 --max-context 8192 --kv fp8 --stop-eos"
        )
        dec = (
            "./engine/third_party/basalt/bin/basalt --serve --edp-role decode "
            "--model a.basalt --gpu 4,5,6,7 --gpu-mode peer "
            "--ple-io direct --spec 0 --max-context 8192 --kv fp8 --stop-eos"
        )
        plan = edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertEqual(plan["prefill_batch"], 2)
        self.assertEqual(plan["prefill_batches"], [2])
        self.assertIn("prefill batch 2", plan["wired"])

    def test_decode_refuses_prefill_batch(self):
        pre = "basalt --serve --edp-role prefill --model a.basalt --gpu 0"
        dec = "basalt --serve --edp-role decode --edp-prefill-batch 2 --model a.basalt --gpu 1"
        with self.assertRaises(edp_router.RouterError) as ctx:
            edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertIn("decode worker must not use --edp-prefill-batch", str(ctx.exception))

    def test_plan_refuses_mismatched_spec(self):
        pre = "basalt --serve --edp-role prefill --model a.basalt --gpu 0 --spec 3"
        dec = "basalt --serve --edp-role decode --model a.basalt --gpu 1 --spec 0"
        with self.assertRaises(edp_router.RouterError) as ctx:
            edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertIn("--spec", str(ctx.exception))

    def test_plan_reports_dspark_when_spec_3_on_both(self):
        pre = "basalt --serve --edp-role prefill --model a.basalt --gpu 0 --spec 3"
        dec = "basalt --serve --edp-role decode --model a.basalt --gpu 1 --spec 3"
        plan = edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertEqual(plan["drafter"], "dspark")
        self.assertEqual(plan["spec"], 3)
        self.assertIn("DSpark", plan["wired"])

    def test_plan_allows_decode_batch_above_8_with_spec(self):
        pre = "basalt --serve --edp-role prefill --model a.basalt --gpu 0 --spec 3"
        dec = "basalt --serve --edp-role decode --edp-decode-batch 32 --model a.basalt --gpu 1 --spec 3"
        plan = edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertEqual(plan["decode_batch"], 32)
        self.assertEqual(plan["drafter"], "dspark")
        self.assertEqual(plan["spec"], 3)

    def test_plan_counts_two_prefill_and_two_decode(self):
        prefills = [
            "basalt --serve --edp-role prefill --model a.basalt --gpu 0,1,2,3 --gpu-mode peer --spec 3",
            "basalt --serve --edp-role prefill --model a.basalt --gpu 4,5,6,7 --gpu-mode peer --spec 3",
        ]
        decodes = [
            "basalt --serve --edp-role decode --edp-decode-batch 32 --model a.basalt --gpu 8,9,10,11 --gpu-mode peer --spec 3",
            "basalt --serve --edp-role decode --edp-decode-batch 32 --model a.basalt --gpu 12,13,14,15 --gpu-mode peer --spec 3",
        ]
        plan = edp_router.plan(prefills, decodes, "127.0.0.1", 8090)
        self.assertEqual(plan["prefill_workers"], 2)
        self.assertEqual(plan["decode_workers"], 2)
        self.assertEqual(plan["decode_batch"], 32)
        self.assertEqual(plan["drafter"], "dspark")
        self.assertEqual(plan["spec"], 3)
        self.assertEqual(plan["pairing"], "any prefill worker to any decode worker")
        self.assertNotIn("gpu_warnings", plan)
        self.assertIn("2 prefill, 2 decode", plan["wired"])

    def test_plan_warns_when_peer_gpu_lists_overlap(self):
        prefills = [
            "basalt --serve --edp-role prefill --model a.basalt --gpu 0,1,2,3 --gpu-mode peer --spec 0",
        ]
        decodes = [
            "basalt --serve --edp-role decode --model a.basalt --gpu 3,4,5,6 --gpu-mode peer --spec 0",
        ]
        plan = edp_router.plan(prefills, decodes, "127.0.0.1", 8090)
        self.assertTrue(plan["gpu_warnings"])
        self.assertTrue(any("gpu 3 is on more than one worker" in note for note in plan["gpu_warnings"]))
        self.assertEqual(edp_router._gpu_ids(["basalt", "--gpu", "0,1,2,3"]), ["0", "1", "2", "3"])

    def test_deepseek_kv_accepts_fp8_and_fp16_only(self):
        # DeepSeek EDP uses DS41_KV_ID; Qwen's nvfp4 is in KV_ID only.
        self.assertEqual(set(fmt.DS41_KV_ID), {"fp8", "fp16"})
        self.assertIn("nvfp4", fmt.KV_ID)
        self.assertNotIn("nvfp4", fmt.DS41_KV_ID)
        pre = "basalt --serve --edp-role prefill --model a.basalt --gpu 0,1,2,3 --kv fp8"
        dec = "basalt --serve --edp-role decode --model a.basalt --gpu 4,5,6,7 --kv fp16"
        plan = edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertEqual(plan["prefill_workers"], 1)
        self.assertEqual(plan["decode_workers"], 1)

    def test_prefill_group_take_respects_tokens_and_off(self):
        short = [[1] * 8, [2] * 8, [3] * 8]
        self.assertEqual(edp_router.prefill_group_take(short, 1), 1)
        self.assertEqual(edp_router.prefill_group_take(short, 2), 2)
        long = [[1] * 5000, [2] * 5000, [3] * 8]
        self.assertEqual(edp_router.prefill_group_take(long, 16, 8192), 1)
        mixed = [[1] * 40, [2] * 40, [3] * 40]
        self.assertEqual(edp_router.prefill_group_take(mixed, 16, 100), 2)
        alone = [[1] * 9000, [2] * 4]
        self.assertEqual(edp_router.prefill_group_take(alone, 16, 8192), 1)

    def test_solo_plan_stays_batch_one(self):
        pre = "basalt --serve --edp-role prefill --model a.basalt --gpu 0"
        dec = "basalt --serve --edp-role decode --model a.basalt --gpu 1"
        plan = edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertEqual(plan["prefill_batch"], 1)

    def test_batch_reply_must_start_with_eitem(self):
        """A PP line before the first EITEM is an extra group; the engine must not emit it on EBATCH."""
        framed = [
            "EITEM 0",
            "T 3793",
            "EDP_KV 10 10 3793",
            "DONE 1 10 1.0 0.0 stop 0 0 0 0 0",
            "EITEM 1",
            "T 633",
            "EDP_KV 10 9 633",
            "DONE 1 9 1.0 0.0 stop 0 0 0 0 0",
            "EBATCH_DONE 2",
        ]
        groups, done_n = edp_router._batch_item_lines(framed)
        self.assertEqual(done_n, 2)
        self.assertEqual(len(groups), 2)
        bad = ["PP 2 19 1 1.0"] + framed
        bad_groups, _ = edp_router._batch_item_lines(bad)
        self.assertNotEqual(len(bad_groups), 2)

    def test_plan_reports_decode_batch(self):
        pre = (
            "./engine/third_party/basalt/bin/basalt --serve --edp-role prefill "
            "--model a.basalt --gpu 0,1,2,3 --gpu-mode peer "
            "--ple-io direct --spec 0 --max-context 8192 --kv fp8 --stop-eos"
        )
        dec = (
            "./engine/third_party/basalt/bin/basalt --serve --edp-role decode "
            "--edp-decode-batch 4 --model a.basalt --gpu 4,5,6,7 --gpu-mode peer "
            "--ple-io direct --spec 0 --max-context 8192 --kv fp8 --stop-eos"
        )
        plan = edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertEqual(plan["decode_batch"], 4)
        self.assertEqual(plan["decode_batches"], [4])
        self.assertIn("decode batch 4", plan["wired"])
        self.assertEqual(plan["prefill_batch"], 1)

    def test_prefill_refuses_decode_batch(self):
        pre = "basalt --serve --edp-role prefill --edp-decode-batch 2 --model a.basalt --gpu 0"
        dec = "basalt --serve --edp-role decode --model a.basalt --gpu 1"
        with self.assertRaises(edp_router.RouterError) as ctx:
            edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertIn("prefill worker must not use --edp-decode-batch", str(ctx.exception))

    def test_solo_plan_stays_decode_batch_one(self):
        pre = "basalt --serve --edp-role prefill --model a.basalt --gpu 0"
        dec = "basalt --serve --edp-role decode --model a.basalt --gpu 1"
        plan = edp_router.plan(pre, dec, "127.0.0.1", 8090)
        self.assertEqual(plan["decode_batch"], 1)
        self.assertEqual(plan["decode_batches"], [1])
        self.assertNotIn("decode batch", plan["wired"])

    def test_decode_batch_n_and_group_size(self):
        self.assertEqual(edp_router.decode_batch_n(["basalt", "--serve", "--edp-role", "decode"]), 1)
        self.assertEqual(
            edp_router.decode_batch_n(["basalt", "--serve", "--edp-role", "decode", "--edp-decode-batch", "4"]),
            4)
        self.assertEqual(edp_router.decode_group_size(0, 4), 0)
        self.assertEqual(edp_router.decode_group_size(3, 1), 1)
        self.assertEqual(edp_router.decode_group_size(3, 4), 3)
        self.assertEqual(edp_router.decode_group_size(5, 2), 2)
        self.assertEqual(edp_router.decode_group_size(2, 0), 1)
        self.assertEqual(
            edp_router.decode_batch_n(["basalt", "--serve", "--edp-role", "decode", "--edp-decode-batch", "64"]),
            64)
        with self.assertRaises(edp_router.RouterError):
            edp_router.decode_batch_n(["basalt", "--serve", "--edp-role", "decode", "--edp-decode-batch", "0"])
        with self.assertRaises(edp_router.RouterError):
            edp_router.decode_batch_n(["basalt", "--serve", "--edp-role", "decode", "--edp-decode-batch", "65"])

    def test_decode_batch_reply_groups_by_slot(self):
        framed = [
            "BT 0 11",
            "BT 1 21",
            "BT 0 12",
            "BDONE 0 2 length 1.0",
            "BT 1 22",
            "BDONE 1 2 stop 1.5",
            "EBATCH_DONE 2",
        ]
        items, done_n = edp_router._decode_batch_item_lines(framed)
        self.assertEqual(done_n, 2)
        self.assertEqual(items[0]["tokens"], [11, 12])
        self.assertEqual(items[0]["made"], 2)
        self.assertEqual(items[0]["finish"], "length")
        self.assertEqual(items[1]["tokens"], [21, 22])
        self.assertEqual(items[1]["finish"], "stop")
        multi = ["BT 0 7 8 9", "BDONE 0 3 length 0.5", "EBATCH_DONE 1"]
        one, n = edp_router._decode_batch_item_lines(multi)
        self.assertEqual(n, 1)
        self.assertEqual(one[0]["tokens"], [7, 8, 9])


def _blob(ids: list[int], token: int) -> bytes:
    info = {
        "kv_format": 1, "n_layers": 40, "pos": len(ids), "max_ctx": 8192, "first_token": token,
        "ple0": ids[-2] if len(ids) > 1 else 0, "ple1": ids[-1],
        "gdn_s_bytes": 8, "gdn_hist_bytes": 4, "ple_hist_bytes": 4,
    }
    return fmt.pack(info, [(fmt.KIND_GDN_S, 0, 0, b"state")])


def _pre(ids: list[int], token: int) -> dict:
    blob = _blob(ids, token)
    return {"blob": blob, "info": fmt.snapshot_info(blob), "token": token}


class DecodeBatchFramingTest(unittest.TestCase):
    def _decode_engine(self, named: bool, seen: list[str]):
        inbound: queue.Queue = queue.Queue()
        outbound: queue.Queue = queue.Queue()
        slots: list = []
        pending = {"i": -1}

        def write(line: str) -> None:
            inbound.put(line)

        def readline(timeout: float):
            try:
                return outbound.get(timeout=timeout)
            except queue.Empty as exc:
                raise edp_router.RouterError("the worker did not answer in time") from exc

        def arm_line(kind: str, slot: int, pos: int, token: int) -> str:
            if named:
                return f"{kind} {slot} {pos} {token}"
            return f"{kind} {pos} {token}"

        def lowest_free() -> int:
            for index, slot in enumerate(slots):
                if slot is None:
                    return index
            slots.append(None)
            return len(slots) - 1

        def worker() -> None:
            outbound.put("INFO engine=edp-fake edp=decode")
            outbound.put("READY 8192 stop")
            while True:
                line = inbound.get()
                seen.append(line)
                if line == "QUIT" or line is None:
                    return
                if line.startswith("EDP_PULL "):
                    _verb, host, port_s = line.split()
                    blob = wire.pull_blob(host, int(port_s), 5)
                    info = fmt.snapshot_info(blob)
                    index = lowest_free()
                    slots[index] = {"info": info, "ids": None, "armed": False}
                    pending["i"] = index
                    outbound.put(arm_line("EDP_NEED_ARM", pending["i"], info["pos"], info["first_token"]))
                elif line.startswith("EDP_ARM "):
                    ids = [int(x) for x in line.split(" ", 1)[1].split(",")]
                    slot = slots[pending["i"]]
                    slot["ids"] = ids
                    slot["armed"] = True
                    info = slot["info"]
                    outbound.put(arm_line("EDP_OK", pending["i"], info["pos"], info["first_token"]))
                    pending["i"] = -1
                elif line.startswith("GEN "):
                    outbound.put("T 11")
                    outbound.put("T 12")
                    outbound.put("DONE 2 5 1.0 2.0 length 0 0 4 0 0")
                    slots.clear()
                elif line.startswith("BGEN "):
                    slot = int(line.split()[1])
                    outbound.put(f"BT {slot} 11")
                    outbound.put(f"BT {slot} 12")
                    outbound.put(f"BDONE {slot} 2 length 1.0")
                    if 0 <= slot < len(slots):
                        slots[slot] = None
                elif line.startswith("EBATCH_DECODE ") or line.startswith("BSTOP "):
                    outbound.put("ERR EDP decode batch: use BGEN <slot> <max_new> [key=value ...] <ids>")
                else:
                    outbound.put("ERR unexpected " + line.split()[0])

        threading.Thread(target=worker, daemon=True).start()
        engine = edp_router.LineEngine(write, readline)
        edp_router.wait_ready(engine, 5, "decode")
        return engine

    def test_decode_phase_accepts_three_field_arm(self):
        seen: list[str] = []
        decode = self._decode_engine(True, seen)
        ids = [4, 5, 6, 7]
        pre = _pre(ids, 9)
        result = edp_router.decode_phase(decode, ids, 4, {"temperature": 0}, 5, pre)
        self.assertEqual(result["token_ids"], [9, 11, 12])
        self.assertTrue(seen[0].startswith("EDP_PULL "))
        self.assertEqual(seen[1], "EDP_ARM 4,5,6,7")
        self.assertTrue(seen[2].startswith("GEN 3 "))

    def test_decode_batch_phase_demuxes_bt_and_bdone(self):
        seen: list[str] = []
        decode = self._decode_engine(True, seen)
        prompts = [([1, 2, 3], 7), ([8, 8, 8, 8], 9)]
        got = [[], []]
        requests = []
        for (ids, token), box in zip(prompts, got):
            requests.append((ids, 4, {"temperature": 0}, _pre(ids, token), box.append))
        results = edp_router.decode_batch_phase(decode, requests, 5)
        self.assertEqual(results[0]["token_ids"], [7, 11, 12])
        self.assertEqual(results[1]["token_ids"], [9, 11, 12])
        self.assertEqual(got[0], [11, 12])
        self.assertEqual(got[1], [11, 12])
        self.assertTrue(any(line.startswith("BGEN ") for line in seen))
        self.assertFalse(any(line.startswith("EBATCH_DECODE ") for line in seen))
        self.assertFalse(any(line.startswith("GEN ") for line in seen))

    def test_decode_batch_phase_n1_uses_solo_gen(self):
        seen: list[str] = []
        decode = self._decode_engine(True, seen)
        ids = [1, 2, 3]
        pre = _pre(ids, 7)
        results = edp_router.decode_batch_phase(
            decode, [(ids, 4, {}, pre, None)], 5)
        self.assertEqual(results[0]["token_ids"], [7, 11, 12])
        self.assertFalse(any(line.startswith("EBATCH_DECODE ") for line in seen))
        self.assertTrue(any(line.startswith("GEN ") for line in seen))

    def test_err_decode_fails_the_round_and_the_pump_stays_up(self):
        inbound: queue.Queue = queue.Queue()
        outbound: queue.Queue = queue.Queue()
        seen: list[str] = []
        fail_once = {"left": 1}
        slots: list = []
        pending = {"i": -1}

        def write(line: str) -> None:
            inbound.put(line)

        def readline(timeout: float):
            try:
                return outbound.get(timeout=timeout)
            except queue.Empty as exc:
                raise edp_router.RouterError("the worker did not answer in time") from exc

        def lowest_free() -> int:
            for index, slot in enumerate(slots):
                if slot is None:
                    return index
            slots.append(None)
            return len(slots) - 1

        def worker() -> None:
            outbound.put("INFO engine=edp-fake edp=decode")
            outbound.put("READY 8192 stop")
            while True:
                line = inbound.get()
                seen.append(line)
                if line == "QUIT" or line is None:
                    return
                if line.startswith("EDP_PULL "):
                    _verb, host, port_s = line.split()
                    blob = wire.pull_blob(host, int(port_s), 5)
                    info = fmt.snapshot_info(blob)
                    index = lowest_free()
                    slots[index] = {"info": info}
                    pending["i"] = index
                    outbound.put(f"EDP_NEED_ARM {index} {info['pos']} {info['first_token']}")
                elif line.startswith("EDP_ARM "):
                    info = slots[pending["i"]]["info"]
                    outbound.put(f"EDP_OK {pending['i']} {info['pos']} {info['first_token']}")
                    pending["i"] = -1
                elif line.startswith("BGEN "):
                    slot = int(line.split()[1])
                    if fail_once["left"]:
                        fail_once["left"] -= 1
                        outbound.put("ERR decode: deepseek41: a batch of 66 rows (at most 64)")
                        for index in range(len(slots)):
                            slots[index] = None
                    else:
                        outbound.put(f"BT {slot} 11")
                        outbound.put(f"BT {slot} 12")
                        outbound.put(f"BDONE {slot} 2 length 1.0")
                        if 0 <= slot < len(slots):
                            slots[slot] = None
                else:
                    outbound.put("ERR unexpected " + line.split()[0])

        threading.Thread(target=worker, daemon=True).start()
        engine = edp_router.LineEngine(write, readline)
        edp_router.wait_ready(engine, 5, "decode")
        pump = edp_router.DecodePump(engine, 2, 5)
        self.addCleanup(pump.stop)
        ids = [1, 2, 3]
        with self.assertRaises(edp_router.RouterError) as ctx:
            pump.continue_one(ids, 4, {"temperature": 0}, 5, _pre(ids, 7))
        self.assertIn("66 rows", str(ctx.exception))
        self.assertIsNone(pump._dead)
        self.assertEqual(pump.free_slots, 2)
        result = pump.continue_one(ids, 4, {"temperature": 0}, 5, _pre(ids, 7))
        self.assertEqual(result["token_ids"], [7, 11, 12])
        self.assertTrue(any(line.startswith("BGEN ") for line in seen))


def _spawn_worker(role: str, log_path: str, extra: list[str] | None = None):
    argv = [sys.executable, "-u", str(ROOT / "terminal" / "serve" / "edp_fake_worker.py"), role, log_path]
    if extra:
        argv.extend(extra)
    engine = edp_router.SubprocessEngine(argv)
    edp_router.wait_ready(engine, 5, role)
    return argv, engine


class ContinuousDecodeProcessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="edp-decode-batch-")
        self.addCleanup(lambda: os.path.exists(self.tmp) and __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self._old_delay = os.environ.get("EDP_FAKE_BT_DELAY")
        os.environ["EDP_FAKE_BT_DELAY"] = "0.25"

    def tearDown(self):
        if self._old_delay is None:
            os.environ.pop("EDP_FAKE_BT_DELAY", None)
        else:
            os.environ["EDP_FAKE_BT_DELAY"] = self._old_delay

    def _router(self, decode_n: int):
        log_p = os.path.join(self.tmp, "prefill.log")
        log_d = os.path.join(self.tmp, "decode.log")
        argv_p, prefill = _spawn_worker("prefill", log_p)
        argv_d, decode = _spawn_worker("decode", log_d, ["--edp-decode-batch", str(decode_n)])
        router = edp_router.Router(
            prefill, decode, {1}, 8, 1, "", 8,
            prefills=[edp_router.Worker("prefill", 0, prefill, argv_p)],
            decodes=[edp_router.Worker("decode", 0, decode, argv_d)],
        )
        self.addCleanup(router.close)
        return router, log_d

    def test_plan_accepts_64_and_refuses_65(self):
        pre = "basalt --serve --edp-role prefill --model a.basalt --gpu 0"
        ok = "basalt --serve --edp-role decode --edp-decode-batch 64 --model a.basalt --gpu 1"
        plan = edp_router.plan(pre, ok, "127.0.0.1", 8090)
        self.assertEqual(plan["decode_batch"], 64)
        bad = "basalt --serve --edp-role decode --edp-decode-batch 65 --model a.basalt --gpu 1"
        with self.assertRaises(edp_router.RouterError) as ctx:
            edp_router.plan(pre, bad, "127.0.0.1", 8090)
        self.assertIn("1 to 64", str(ctx.exception))

    def test_request_joins_mid_decode(self):
        router, log_d = self._router(2)
        started = threading.Event()
        first_done = threading.Event()
        results = {}
        errors = []

        def run(name, prompt):
            try:
                if name == "a":
                    started.set()
                results[name] = router.generate({"prompt": prompt, "max_tokens": 4, "temperature": 0})
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
            finally:
                if name == "a":
                    first_done.set()

        a = threading.Thread(target=run, args=("a", [1, 2, 3]))
        a.start()
        self.assertTrue(started.wait(5))
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            text = Path(log_d).read_text(encoding="utf-8")
            if "BGEN 0" in text:
                break
            time.sleep(0.01)
        else:
            self.fail("the first request did not start a decode slot")
        b = threading.Thread(target=run, args=("b", [9, 9, 9]))
        b.start()
        b.join(8)
        a.join(8)
        self.assertEqual(errors, [])
        self.assertEqual(results["a"]["choices"][0]["token_ids"][1], results["a"]["choices"][0]["token_ids"][0])
        self.assertEqual(results["b"]["choices"][0]["token_ids"][2], 12)
        log = Path(log_d).read_text(encoding="utf-8")
        self.assertIn("BGEN 1", log)
        self.assertLess(log.index("BGEN 1"), log.index("BDONE 0"))
        self.assertTrue(first_done.is_set())

    def test_slot_reused_after_bdone(self):
        router, log_d = self._router(2)
        first = router.generate({"prompt": [1, 2, 3], "max_tokens": 4, "temperature": 0})
        second = router.generate({"prompt": [4, 5, 6], "max_tokens": 4, "temperature": 0})
        self.assertEqual(first["choices"][0]["token_ids"][2], 12)
        self.assertEqual(second["choices"][0]["token_ids"][2], 12)
        log = Path(log_d).read_text(encoding="utf-8")
        self.assertEqual(log.count("BGEN 0"), 2)
        self.assertNotIn("BGEN 1", log)
        self.assertIn("PULL slot 0", log)

    def test_full_then_succeeds_after_free(self):
        router, log_d = self._router(2)
        hold = threading.Barrier(3)
        errors = []
        bodies = []

        def run(prompt):
            try:
                hold.wait(5)
                bodies.append(router.generate({"prompt": prompt, "max_tokens": 4, "temperature": 0}))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=run, args=([i + 1, i + 2, i + 3],)) for i in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(errors, [])
        self.assertEqual(len(bodies), 3)
        for body in bodies:
            self.assertEqual(body["choices"][0]["token_ids"][2], 12)
        log = Path(log_d).read_text(encoding="utf-8")
        self.assertGreaterEqual(log.count("BGEN "), 3)

        # Direct protocol: fill both slots, a further PULL is EDP_FULL, then a free slot accepts again.
        log_direct = os.path.join(self.tmp, "decode-full.log")
        _argv, engine = _spawn_worker("decode", log_direct, ["--edp-decode-batch", "2"])
        self.addCleanup(engine.close)
        blobs = []
        for token, ids in ((7, [1, 2, 3]), (9, [4, 5, 6]), (11, [7, 8, 9])):
            blobs.append((_pre(ids, token), ids, token))

        def pull_arm_bgen(pre, ids, token):
            listener = edp_router.listen_localhost()
            port = listener.getsockname()[1]
            box = {}

            def serve():
                conn, _addr = listener.accept()
                try:
                    edp_router.send_blob(conn, pre["blob"])
                finally:
                    conn.close()

            thread = threading.Thread(target=serve, daemon=True)
            thread.start()
            engine.send(f"EDP_PULL 127.0.0.1 {port}")
            need = engine.read_until(("EDP_NEED_ARM ",), 5)[-1]
            thread.join(5)
            listener.close()
            slot = int(need.split()[1])
            engine.send("EDP_ARM " + ",".join(str(i) for i in ids))
            engine.read_until(("EDP_OK ",), 5)
            engine.send(f"BGEN {slot} 3 " + ",".join(str(i) for i in list(ids) + [token]))
            return slot

        slot0 = pull_arm_bgen(*blobs[0])
        slot1 = pull_arm_bgen(*blobs[1])
        self.assertEqual({slot0, slot1}, {0, 1})
        engine.send("EDP_PULL 127.0.0.1 9")
        err = engine.readline(5)
        self.assertTrue(err.startswith("ERR EDP_FULL"), err)
        deadline = time.monotonic() + 5
        saw_done = False
        while time.monotonic() < deadline:
            line = engine.readline(5)
            if line.startswith("BDONE "):
                saw_done = True
                break
        self.assertTrue(saw_done)
        slot2 = pull_arm_bgen(*blobs[2])
        self.assertIn(slot2, (0, 1))


if __name__ == "__main__":
    unittest.main()
