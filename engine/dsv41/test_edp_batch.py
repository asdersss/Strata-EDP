"""CPU checks for DeepSeek EDP batch-prefill and decode-batch planning. No GPU."""
from __future__ import annotations

import queue
import sys
import threading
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
        with self.assertRaises(edp_router.RouterError):
            edp_router.decode_batch_n(["basalt", "--serve", "--edp-role", "decode", "--edp-decode-batch", "0"])
        with self.assertRaises(edp_router.RouterError):
            edp_router.decode_batch_n(["basalt", "--serve", "--edp-role", "decode", "--edp-decode-batch", "17"])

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
                    slots.append({"info": info, "ids": None, "armed": False})
                    pending["i"] = len(slots) - 1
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
                elif line.startswith("EBATCH_DECODE "):
                    n = int(line.split()[1])
                    gens = []
                    for _ in range(n):
                        nxt = inbound.get()
                        seen.append(nxt)
                        gens.append(nxt)
                    if n == 1:
                        outbound.put("T 11")
                        outbound.put("T 12")
                        outbound.put("DONE 2 5 1.0 2.0 length 0 0 4 0 0")
                        outbound.put("EBATCH_DONE 1")
                    else:
                        for index in range(n):
                            outbound.put(f"BT {index} 11")
                            outbound.put(f"BT {index} 12")
                            outbound.put(f"BDONE {index} 2 length 1.0")
                        outbound.put(f"EBATCH_DONE {n}")
                    slots.clear()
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
        self.assertEqual(seen[4], "EBATCH_DECODE 2")
        self.assertTrue(seen[5].startswith("GEN "))
        self.assertTrue(seen[6].startswith("GEN "))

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


if __name__ == "__main__":
    unittest.main()
