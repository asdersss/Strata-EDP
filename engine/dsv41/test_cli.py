"""CPU checks for the DeepSeek-V4.1 wrapper. No GPU and no pack weights."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import strata_dsv41  # noqa: E402


class CliTest(unittest.TestCase):
    def test_parse_generated(self):
        out = "PP 0 3 1 1.0\nT 11\nT 22\nnoise\nT 33\n"
        self.assertEqual(strata_dsv41.parse_generated(out), [11, 22, 33])

    def test_chat_prompt_contains_user_text(self):
        text = strata_dsv41.render_prompt("Reply with the word ready.", chat=True, thinking=False)
        self.assertIn("Reply with the word ready.", text)
        self.assertIn(strata_dsv41.enc.bos_token, text)

    def test_raw_prompt_is_unchanged(self):
        self.assertEqual(strata_dsv41.render_prompt("abc", chat=False, thinking=False), "abc")

    def test_part_two_is_refused_before_open(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "DeepSeek-V4.1-Flash-1214-02.basalt"
            p.write_bytes(b"not-a-pack")
            rc = strata_dsv41.main(["--model", str(p), "--prompt", "hi", "--dry-tokenize"])
            self.assertEqual(rc, 2)

    def test_gpu_flags_peer(self):
        flags = strata_dsv41.gpu_flags("0,1,2")
        self.assertEqual(flags, ["--gpu", "0,1,2", "--gpu-mode", "peer"])

    def test_gpu_flags_one_card(self):
        self.assertEqual(strata_dsv41.gpu_flags("0"), ["--gpu", "0"])

    def test_too_many_peer_cards(self):
        with self.assertRaises(SystemExit):
            strata_dsv41.gpu_flags("0,1,2,3,4,5")


if __name__ == "__main__":
    unittest.main()
