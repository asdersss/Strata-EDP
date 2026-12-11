"""EDP without a GPU: the Qwen4 blob, the localhost frame, and the router talking to two fake workers.

The fake workers speak the same lines as strata-q4-lite --edp-role. They do not run the model.
"""

from __future__ import annotations

import json
import queue
import threading
import unittest
import urllib.error
import urllib.request

from serve import edp_format as fmt
from serve import edp_router as rt
from serve import edp_wire as wire


def fixture() -> bytes:
    info = {
        "flags": 0, "kv_format": 1, "n_layers": 40, "pos": 4, "max_ctx": 8192,
        "first_token": 7, "ple0": 1, "ple1": 2, "gdn_s_bytes": 8, "gdn_hist_bytes": 4, "ple_hist_bytes": 4,
    }
    return fmt.pack(info, [(fmt.KIND_GDN_S, 3, 0, b"abcd")])


class Format(unittest.TestCase):
    def test_optional_drafter_sections_round_trip_and_old_blobs_stay_plain(self):
        plain = fixture()
        info, sections = fmt.unpack(plain)
        self.assertEqual(info["n_sections"], 1)
        prime = fmt.pack_mtp_prime(2, 6, [11, 12], [1.0, 0.5])
        self.assertEqual(len(prime), fmt.MTP_PRIME_BYTES)
        self.assertEqual(fmt.unpack_mtp_prime(prime)["drafts"][:2], [11, 12])
        tags = [0x100000001, -1]
        meta = fmt.pack_df2_meta(5, 2, 128, 2, 3, tags)
        self.assertEqual(fmt.unpack_df2_meta(meta)["tags"], tags)
        richer = fmt.pack(info, sections + [
            (fmt.KIND_MTP_PRIME, fmt.MTP_LAYER, 0, prime),
            (fmt.KIND_DF2_KV, 0, 0, b"\x00\x01"),
            (fmt.KIND_DF2_META, -1, 0, meta),
        ])
        got, got_sections = fmt.unpack(richer)
        self.assertEqual(got["n_sections"], 4)
        self.assertEqual(int.from_bytes(richer[4:6], "little"), 1)
        self.assertEqual(got_sections[0][0], fmt.KIND_GDN_S)
        self.assertEqual(got_sections[1][0], fmt.KIND_MTP_PRIME)
        self.assertEqual(fmt.unpack_mtp_prime(got_sections[1][3])["live"], 6)
        self.assertEqual(len(plain) + 12 + len(prime) + 12 + 2 + 12 + len(meta), len(richer))
        with self.assertRaises(fmt.EdpError):
            fmt.unpack_mtp_prime(prime[:4])
        with self.assertRaises(fmt.EdpError):
            fmt.unpack_df2_meta(meta[:-1])

    def test_crc_matches_zlib_and_the_header_layout(self):
        self.assertEqual(fmt.crc32(b"123456789"), 0xCBF43926)
        blob = fixture()
        self.assertEqual(blob[:4], b"EDP1")
        self.assertEqual(blob[4:8], b"\x01\x00\x40\x00")
        self.assertEqual(blob[8:12], b"Q4A3")
        self.assertEqual(int.from_bytes(blob[16:20], "little"), 1)
        self.assertEqual(int.from_bytes(blob[24:28], "little"), 4)
        self.assertEqual(int.from_bytes(blob[32:36], "little", signed=True), 7)
        info, sections = fmt.unpack(blob)
        self.assertEqual(info["pos"], 4)
        self.assertEqual(info["first_token"], 7)
        self.assertEqual(info["ple0"], 1)
        self.assertEqual(sections, [(fmt.KIND_GDN_S, 3, 0, b"abcd")])

    def test_bad_crc_and_other_model_are_refused(self):
        blob = bytearray(fixture())
        blob[20] ^= 1
        with self.assertRaises(fmt.EdpError) as raised:
            fmt.unpack(bytes(blob))
        self.assertIn("CRC", str(raised.exception))
        other = bytearray(fixture())
        other[8:12] = b"XXXX"
        other[-4:] = fmt.crc32(other[:-4]).to_bytes(4, "little")
        with self.assertRaises(fmt.EdpError) as raised:
            fmt.unpack(bytes(other))
        self.assertIn("Qwen4", str(raised.exception))

    def test_qwen4_kv_bytes_match_the_published_per_token_figures(self):
        # docs/QWEN4_35B.md: 10 full-attention layers, 2 KV heads, head dim 256.
        self.assertEqual(fmt.full_layers(), (3, 7, 11, 15, 19, 23, 27, 31, 35, 39))
        self.assertEqual(fmt.attention_kv_bytes(1, 0), 20480)   # fp16
        self.assertEqual(fmt.attention_kv_bytes(1, 1), 10560)   # int8
        self.assertEqual(fmt.attention_kv_bytes(1, 2), 10560)   # fp8, same pool sizes
        self.assertEqual(fmt.attention_kv_bytes(1, 3), 8160)    # k8v4
        self.assertEqual(fmt.attention_kv_bytes(1, 4), 5760)    # q4_0
        self.assertEqual(fmt.attention_kv_bytes(1, 5), 5680)    # seal4, 10 layers, pools only
        self.assertEqual(fmt.attention_kv_bytes(1, 6), 3120)    # seal2
        self.assertEqual(fmt.attention_kv_bytes(1000, 1), 10560 * 1000)
        self.assertEqual(fmt.seal_aux_bytes(), 786448)
        seal = fmt.section_plan(4, 5)
        self.assertEqual(sum(s[3] for s in seal if s[0] == fmt.KIND_SEAL_AUX), 786448 * 10)
        self.assertEqual(seal[-1][0], fmt.KIND_PLE_HIST)
        self.assertNotIn(fmt.KIND_IX_I8, [s[0] for s in fmt.section_plan(8, 1)])
        halo = fmt.section_plan(8, 1, halo_ix=True)
        i8 = [s for s in halo if s[0] == fmt.KIND_IX_I8]
        env = [s for s in halo if s[0] == fmt.KIND_IX_ENV]
        self.assertEqual(len(i8), 10)
        self.assertEqual(i8[0][3], 2 * 132)    # 8 tokens, two complete groups
        self.assertEqual(env[0][3], 260)
        state, hist = fmt.gdn_bytes()
        self.assertEqual(state, 32 * 128 * 128 * 4)
        self.assertEqual(hist, 8192 * 3 * 4)
        plan = fmt.section_plan(4, 1)
        gdn = [s for s in plan if s[0] == fmt.KIND_GDN_S]
        full = [s for s in plan if s[0] == fmt.KIND_ATTN_KV]
        self.assertEqual(len(gdn), 30)
        self.assertEqual(sum(s[3] for s in full), 10560 * 4)
        self.assertEqual(plan[-1][0], fmt.KIND_PLE_HIST)
        self.assertEqual(plan[-1][3], 4 * 2048 * 3 * 3 * 4)


class Wire(unittest.TestCase):
    def test_localhost_frame_round_trip(self):
        blob = fixture()
        listener = wire.listen_localhost()
        port = listener.getsockname()[1]
        got = []

        def accept():
            try:
                got.append(wire.accept_blob(listener, 5))
            finally:
                listener.close()

        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        wire.push_blob("127.0.0.1", port, blob, 5)
        thread.join(5)
        self.assertEqual(got, [blob])

    def test_a_public_host_is_refused(self):
        with self.assertRaises(fmt.EdpError):
            wire.push_blob("192.0.2.1", 9, b"x", 1)


class Router(unittest.TestCase):
    def _pair(self, role: str, seen: list[str]):
        inbound: queue.Queue = queue.Queue()
        outbound: queue.Queue = queue.Queue()

        def write(line: str) -> None:
            inbound.put(line)

        def readline(timeout: float):
            try:
                return outbound.get(timeout=timeout)
            except queue.Empty as exc:
                raise rt.RouterError("the worker did not answer in time") from exc

        def worker() -> None:
            outbound.put(f"INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite edp={role}")
            outbound.put("READY 8192 stop")
            while True:
                line = inbound.get()
                seen.append(line)
                if line == "QUIT" or line is None:
                    return
                if role == "prefill" and line.startswith("GEN "):
                    parts = line.split()
                    ids = [int(x) for x in parts[-1].split(",")]
                    push = next(p.split("=", 1)[1] for p in parts if p.startswith("edp_push="))
                    host, port_s = push.rsplit(":", 1)
                    token = 1000 + (sum(ids) % 50)
                    info = {
                        "kv_format": 1, "n_layers": 40, "pos": len(ids), "max_ctx": 8192, "first_token": token,
                        "ple0": ids[-2] if len(ids) > 1 else 0, "ple1": ids[-1],
                        "gdn_s_bytes": 8, "gdn_hist_bytes": 4, "ple_hist_bytes": 4,
                    }
                    blob = fmt.pack(info, [(fmt.KIND_GDN_S, 0, 0, b"state")])
                    wire.push_blob(host, int(port_s), blob, 5)
                    outbound.put(f"T {token}")
                    outbound.put(f"EDP_KV {len(blob)} {len(ids)} {token}")
                    outbound.put(f"DONE 1 {len(ids)} 1.0 0.0 length 0 0 0 0 0")
                elif role == "decode" and line.startswith("EDP_PULL "):
                    _verb, host, port_s = line.split()
                    blob = wire.pull_blob(host, int(port_s), 5)
                    info, _ = fmt.unpack(blob)
                    worker.state = info
                    outbound.put(f"EDP_NEED_ARM {info['pos']} {info['first_token']}")
                elif role == "decode" and line.startswith("EDP_ARM "):
                    ids = [int(x) for x in line.split(" ", 1)[1].split(",")]
                    info = worker.state
                    if len(ids) != info["pos"]:
                        outbound.put("ERR EDP_ARM length")
                        continue
                    outbound.put(f"EDP_OK {info['pos']} {info['first_token']}")
                elif role == "decode" and line.startswith("GEN "):
                    outbound.put("T 11")
                    outbound.put("T 12")
                    outbound.put("DONE 2 5 1.0 2.0 length 0 0 4 0 0")
                else:
                    outbound.put("ERR unexpected " + line.split()[0])

        threading.Thread(target=worker, daemon=True).start()
        engine = rt.LineEngine(write, readline)
        rt.wait_ready(engine, 5, role)
        return engine

    def test_a_request_goes_prefill_then_decode(self):
        pre_seen, dec_seen = [], []
        prefill = self._pair("prefill", pre_seen)
        decode = self._pair("decode", dec_seen)
        result = rt.handoff(prefill, decode, [4, 5, 6, 7], 4, {"temperature": 0}, {248046, 248044}, 5, kv_format=1)
        self.assertEqual(result["token_ids"][0], 1000 + (sum([4, 5, 6, 7]) % 50))
        self.assertEqual(result["token_ids"][1:], [11, 12])
        self.assertEqual(result["info"]["pos"], 4)
        self.assertTrue(pre_seen[0].startswith("GEN 4 "))
        self.assertIn("edp_push=127.0.0.1:", pre_seen[0])
        self.assertTrue(pre_seen[0].endswith("4,5,6,7"))
        self.assertTrue(dec_seen[0].startswith("EDP_PULL 127.0.0.1 "))
        self.assertEqual(dec_seen[1], "EDP_ARM 4,5,6,7")
        self.assertTrue(dec_seen[2].startswith("GEN 3 "))
        self.assertTrue(dec_seen[2].endswith("," + str(result["token_ids"][0])))

    def test_one_token_does_not_call_decode(self):
        pre_seen, dec_seen = [], []
        prefill = self._pair("prefill", pre_seen)
        decode = self._pair("decode", dec_seen)
        result = rt.handoff(prefill, decode, [9], 1, {}, set(), 5)
        self.assertEqual(len(result["token_ids"]), 1)
        self.assertEqual(dec_seen, [])

    def test_http_completions_returns_the_ids(self):
        prefill = self._pair("prefill", [])
        decode = self._pair("decode", [])
        router = rt.Router(prefill, decode, {248046}, 5, None, "secret")
        httpd = rt.bind_http(router, "127.0.0.1", 0)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        host, port = httpd.server_address
        body = json.dumps({"prompt": [1, 2, 3], "max_tokens": 3, "temperature": 0}).encode()
        denied = urllib.request.Request(f"http://{host}:{port}/v1/completions", data=body, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(denied, timeout=5)
        self.assertEqual(raised.exception.code, 401)
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions", data=body, method="POST",
            headers={"Authorization": "Bearer secret", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            payload = json.loads(resp.read().decode())
        self.assertEqual(payload["usage"]["prompt_tokens"], 3)
        self.assertEqual(payload["choices"][0]["token_ids"][1:], [11, 12])
        self.assertEqual(payload["model"], "qwen4-35b-a3b")
        text = urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5)
        self.assertEqual(json.loads(text.read().decode())["edp"], "qwen4-35b-a3b")
        httpd.shutdown()

    def test_text_prompts_and_a_missing_role_are_refused(self):
        router = rt.Router(rt.LineEngine(lambda _l: None, lambda _t: ""), rt.LineEngine(lambda _l: None, lambda _t: ""), set(), 1, None, "")
        with self.assertRaises(rt.RouterError):
            router.generate({"prompt": "hello", "max_tokens": 2})
        with self.assertRaises(rt.RouterError):
            rt.plan("strata-q4-lite --serve --model a.strata", "strata-q4-lite --serve --edp-role decode --model a.strata", "127.0.0.1", 8090)

    def test_plan_names_the_wired_path_and_does_not_start_a_worker(self):
        described = rt.plan(
            "strata-q4-lite --serve --edp-role prefill --model a.strata --gpu 0",
            "strata-q4-lite --serve --edp-role decode --model a.strata --gpu 1",
            "127.0.0.1", 8090)
        self.assertEqual(described["edp"], "qwen4-35b-a3b")
        self.assertEqual(described["kv_transport"], "tcp-localhost")
        self.assertIn("--edp-role", described["prefill_cmd"])
        self.assertIn("prefill", described["prefill_cmd"])
        self.assertIn("strata qwen4exp", described["not_wired"])
        self.assertNotIn("MTP", described["not_wired"])
        self.assertEqual(described["drafter"], "none")

    def test_plan_accepts_a_matching_drafter_and_refuses_a_mismatch(self):
        mtp = rt.plan(
            "strata-q4-lite --serve --edp-role prefill --model a.strata --mtp m.strata --spec 2",
            "strata-q4-lite --serve --edp-role decode --model a.strata --mtp m.strata --spec 2",
            "127.0.0.1", 8090)
        self.assertEqual(mtp["drafter"], "mtp")
        self.assertIn("MTP", mtp["wired"])
        df2 = rt.plan(
            "strata-q4-lite --serve --edp-role prefill --model a.strata --dflash2 d.pack",
            "strata-q4-lite --serve --edp-role decode --model a.strata --draft-model d.pack",
            "127.0.0.1", 8090)
        self.assertEqual(df2["drafter"], "dflash2")
        both = rt.plan(
            "strata-q4-lite --serve --edp-role prefill --model a.strata --mtp m.strata --dflash2 d.pack",
            "strata-q4-lite --serve --edp-role decode --model a.strata --dflash2 d.pack",
            "127.0.0.1", 8090)
        self.assertEqual(both["drafter"], "dflash2")
        with self.assertRaises(rt.RouterError):
            rt.plan(
                "strata-q4-lite --serve --edp-role prefill --model a.strata --mtp m.strata",
                "strata-q4-lite --serve --edp-role decode --model a.strata",
                "127.0.0.1", 8090)
        with self.assertRaises(rt.RouterError):
            rt.plan(
                "strata-q4-lite --serve --edp-role prefill --model a.strata --mtp m.strata --spec 2",
                "strata-q4-lite --serve --edp-role decode --model a.strata --mtp m.strata --spec 4",
                "127.0.0.1", 8090)


class Cli(unittest.TestCase):
    def test_plan_command_prints_json(self):
        from strata_cli import cli
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main([
                "edp", "plan",
                "--prefill-cmd", "strata-q4-lite --serve --edp-role prefill --model a.strata",
                "--decode-cmd", "strata-q4-lite --serve --edp-role decode --model a.strata",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["http"], "http://127.0.0.1:8090/v1/completions")
