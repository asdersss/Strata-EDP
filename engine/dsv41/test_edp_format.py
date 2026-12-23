"""CPU checks for the DeepSeek DS41 EDP blob. No GPU."""
from __future__ import annotations

import struct
import sys
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))

from serve.edp_format import (  # noqa: E402
    DS41_KV_ID,
    HEADER_BYTES,
    MAGIC,
    MODEL_DS41,
    EdpError,
    crc32,
    pack,
    snapshot_info,
    unpack,
)


def _ds41_pack(info: dict, sections: list[tuple]) -> bytes:
    """Same as edp_format.pack but with model tag DS41."""
    body = bytearray(HEADER_BYTES)
    for kind, layer, aux, payload in sections:
        raw = bytes(payload)
        body += struct.pack("<HhHH I", kind, layer, aux, 0, len(raw))
        body += raw
    header = struct.pack(
        "<4sHH4s IIIII i ii I III I",
        MAGIC,
        1,
        HEADER_BYTES,
        MODEL_DS41,
        int(info.get("flags", 0)),
        int(info["kv_format"]),
        int(info["n_layers"]),
        int(info["pos"]),
        int(info["max_ctx"]),
        int(info.get("first_token", -1)),
        0,
        0,
        len(sections),
        int(info.get("gdn_s_bytes", 0)),
        int(info.get("gdn_hist_bytes", 0)),
        0,
        0,
    )
    body[:HEADER_BYTES] = header
    return bytes(body) + struct.pack("<I", crc32(body))


class Ds41FormatTest(unittest.TestCase):
    def test_kv_map(self):
        self.assertEqual(DS41_KV_ID["fp16"], 0)
        self.assertEqual(DS41_KV_ID["fp8"], 1)

    def test_round_trip_header(self):
        running = b"\x01\x02\x03\x04"
        kv_meta = struct.pack("<i qq QQ", 1, 128, 128, 4, 4) + b"abcd" + b"efgh"
        blob = _ds41_pack(
            {
                "kv_format": 1,
                "n_layers": 40,
                "pos": 10,
                "max_ctx": 8192,
                "first_token": 3793,
                "gdn_s_bytes": len(running),
                "gdn_hist_bytes": 1,
            },
            [(1, -1, 0, running), (2, 0, 0, kv_meta)],
        )
        info = snapshot_info(blob)
        self.assertEqual(info["model"], "DS41")
        self.assertEqual(info["kv_format"], 1)
        self.assertEqual(info["pos"], 10)
        self.assertEqual(info["first_token"], 3793)
        self.assertEqual(info["n_sections"], 2)
        self.assertEqual(info["gdn_s_bytes"], 4)
        got, sections = unpack(blob)
        self.assertEqual(got["model"], "DS41")
        self.assertEqual(len(sections), 2)
        self.assertEqual(sections[0][3], running)

    def test_bad_crc_refused(self):
        blob = _ds41_pack(
            {"kv_format": 0, "n_layers": 1, "pos": 1, "max_ctx": 8, "first_token": 1},
            [(1, -1, 0, b"x")],
        )
        bad = bytearray(blob)
        bad[-1] ^= 0xFF
        with self.assertRaises(EdpError):
            snapshot_info(bytes(bad))

    def test_q4_pack_still_q4(self):
        blob = pack(
            {"kv_format": 0, "n_layers": 40, "pos": 2, "max_ctx": 8, "first_token": 1},
            [(1, 0, 0, b"abcd")],
        )
        info = snapshot_info(blob)
        self.assertEqual(info["model"], "Q4A3")


if __name__ == "__main__":
    unittest.main()
