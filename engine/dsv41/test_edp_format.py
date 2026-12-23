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
    DS41_DSPARK_LATENT,
    DS41_DSPARK_STAGES,
    DS41_DSPARK_WINDOW_SLOTS,
    DS41_KIND_DSPARK_META,
    DS41_KIND_DSPARK_RING,
    DS41_KV_ID,
    HEADER_BYTES,
    MAGIC,
    MODEL_DS41,
    EdpError,
    crc32,
    pack,
    pack_ds41_dspark_meta,
    snapshot_info,
    unpack,
    unpack_ds41_dspark_meta,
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

    def test_dspark_rings_round_trip(self):
        running = b"\x01\x02\x03\x04"
        kv_meta = struct.pack("<i qq QQ", 1, 128, 128, 4, 4) + b"abcd" + b"efgh"
        ring_pos = [-1] * DS41_DSPARK_WINDOW_SLOTS
        for pos in range(10):
            ring_pos[pos % DS41_DSPARK_WINDOW_SLOTS] = pos
        meta = pack_ds41_dspark_meta(3, ring_pos, window=0)
        ring_bytes = DS41_DSPARK_WINDOW_SLOTS * DS41_DSPARK_LATENT * 2
        rings = [bytes([(stage + 1) & 0xFF]) * ring_bytes for stage in range(DS41_DSPARK_STAGES)]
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
            [
                (1, -1, 0, running),
                (2, 0, 0, kv_meta),
                (DS41_KIND_DSPARK_META, -1, 0, meta),
                (DS41_KIND_DSPARK_RING, 0, 0, rings[0]),
                (DS41_KIND_DSPARK_RING, 1, 0, rings[1]),
                (DS41_KIND_DSPARK_RING, 2, 0, rings[2]),
            ],
        )
        info = snapshot_info(blob)
        self.assertEqual(info["n_sections"], 6)
        got, sections = unpack(blob)
        self.assertEqual(got["model"], "DS41")
        self.assertEqual(sections[2][0], DS41_KIND_DSPARK_META)
        parsed = unpack_ds41_dspark_meta(sections[2][3])
        self.assertEqual(parsed["spec"], 3)
        self.assertEqual(parsed["ring_pos"][:10], list(range(10)))
        self.assertEqual(parsed["ring_pos"][10], -1)
        for stage in range(DS41_DSPARK_STAGES):
            self.assertEqual(sections[3 + stage][0], DS41_KIND_DSPARK_RING)
            self.assertEqual(sections[3 + stage][1], stage)
            self.assertEqual(sections[3 + stage][3], rings[stage])

    def test_spec0_blob_without_dspark_still_loads(self):
        blob = _ds41_pack(
            {"kv_format": 1, "n_layers": 1, "pos": 2, "max_ctx": 8, "first_token": 1, "gdn_s_bytes": 1, "gdn_hist_bytes": 1},
            [(1, -1, 0, b"x"), (2, 0, 0, struct.pack("<i qq QQ", 1, 2, 2, 0, 0))],
        )
        info = snapshot_info(blob)
        self.assertEqual(info["n_sections"], 2)
        _, sections = unpack(blob)
        self.assertEqual([s[0] for s in sections], [1, 2])

    def test_q4_pack_still_q4(self):
        blob = pack(
            {"kv_format": 0, "n_layers": 40, "pos": 2, "max_ctx": 8, "first_token": 1},
            [(1, 0, 0, b"abcd")],
        )
        info = snapshot_info(blob)
        self.assertEqual(info["model"], "Q4A3")


if __name__ == "__main__":
    unittest.main()
