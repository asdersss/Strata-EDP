"""CPU checks for DeepSeek EDP batch-prefill planning. No GPU."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))

from serve import edp_router  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
