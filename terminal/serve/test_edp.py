"""EDP without a GPU: the Qwen4 blob, the localhost frame, and the router talking to two fake workers.

The fake workers speak the same lines as strata-q4-lite --edp-role. They do not run the model.
"""

from __future__ import annotations

import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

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
        # The same values q4_edp_format_test expects from edp_crc32.
        self.assertEqual(fmt.crc32(b""), 0)
        self.assertEqual(fmt.crc32(b"a"), 0xE8B7BE43)
        self.assertEqual(fmt.crc32(b"123456789"), 0xCBF43926)
        self.assertEqual(fmt.crc32(b"1234567"), 0x5003699F)
        self.assertEqual(fmt.crc32(b"12345678"), 0x9AE0DAAF)
        self.assertEqual(fmt.crc32(bytes(i & 255 for i in range(10000))), 0xD1FFC4FC)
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

    def test_snapshot_info_matches_unpack_and_rejects_a_bad_crc(self):
        raw = bytearray(fixture())
        info, sections = fmt.unpack(raw)
        self.assertEqual(sections, [(fmt.KIND_GDN_S, 3, 0, b"abcd")])
        self.assertIsInstance(sections[0][3], bytes)
        self.assertEqual(fmt.snapshot_info(raw), info)
        self.assertEqual(fmt.snapshot_info(bytes(raw)), info)
        raw[-1] ^= 0xFF
        with self.assertRaises(fmt.EdpError) as raised:
            fmt.snapshot_info(raw)
        self.assertEqual(str(raised.exception), "CRC mismatch")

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
        self.assertEqual(fmt.attention_kv_bytes(1, 7), 5760)    # nvfp4, E2M1 + E4M3 per 16, not q4_0
        nv = fmt.section_plan(4, 7)
        gs = [s for s in nv if s[0] == fmt.KIND_NVFP4_GS]
        self.assertEqual(len(gs), 10)
        self.assertEqual(gs[0][3], 8)
        self.assertEqual(sum(s[3] for s in nv if s[0] == fmt.KIND_ATTN_KV), 5760 * 4)
        self.assertNotIn(fmt.KIND_NVFP4_GS, [s[0] for s in fmt.section_plan(4, 1)])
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

    def test_a_long_frame_is_read_in_bounded_steps(self):
        payload = bytes((i * 17) & 255 for i in range(wire.RECV_STEP + 100))

        class StepSock:
            def __init__(self):
                self.pos = 0
                self.into = []
                self.recv_calls = []

            def recv(self, n):
                self.recv_calls.append(n)
                raise AssertionError(f"recv({n}) allocates that many bytes before a short read")

            def recv_into(self, buf, nbytes=0):
                n = nbytes or len(buf)
                self.into.append(n)
                take = min(n, 1 << 16, len(payload) - self.pos)
                if take <= 0:
                    return 0
                buf[:take] = payload[self.pos:self.pos + take]
                self.pos += take
                return take

        sock = StepSock()
        got = wire.recv_exact(sock, len(payload))
        self.assertEqual(bytes(got), payload)
        self.assertEqual(sock.recv_calls, [])
        self.assertTrue(sock.into)
        self.assertTrue(all(n <= wire.RECV_STEP for n in sock.into))

        class SendSock:
            def __init__(self):
                self.parts = []

            def sendall(self, data):
                self.parts.append(bytes(data))

        out = SendSock()
        wire.send_blob(out, payload)
        self.assertEqual(len(out.parts[0]), 16)
        self.assertEqual(out.parts[1], payload)

        listener = wire.listen_localhost()
        port = listener.getsockname()[1]
        got_frame = []

        def accept():
            try:
                got_frame.append(wire.accept_blob(listener, 5))
            finally:
                listener.close()

        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        wire.push_blob("127.0.0.1", port, payload, 5)
        thread.join(5)
        self.assertEqual(got_frame, [payload])

    def test_a_public_host_is_refused(self):
        with self.assertRaises(fmt.EdpError):
            wire.push_blob("192.0.2.1", 9, b"x", 1)


class _ChunkReader:
    """HTTP/1.1 chunked body. One call returns one SSE event, so a test can see a token before the rest arrives."""

    def __init__(self, sock):
        self.sock = sock
        self.buf = b""
        while b"\r\n\r\n" not in self.buf:
            self.buf += sock.recv(4096)
        self.header, self.buf = self.buf.split(b"\r\n\r\n", 1)

    def event(self):
        while b"\r\n" not in self.buf:
            more = self.sock.recv(4096)
            if not more:
                raise AssertionError("stream closed")
            self.buf += more
        line, self.buf = self.buf.split(b"\r\n", 1)
        size = int(line.strip(), 16)
        if size == 0:
            return None
        while len(self.buf) < size + 2:
            more = self.sock.recv(4096)
            if not more:
                raise AssertionError("short chunk")
            self.buf += more
        payload = self.buf[:size]
        self.buf = self.buf[size + 2:]
        text = payload.decode().strip()
        if not text.startswith("data: "):
            raise AssertionError(text)
        return text[6:]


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

        def emit_prefill(line: str, framed: bool, slot: int) -> None:
            parts = line.split()
            ids = [int(x) for x in parts[-1].split(",")]
            if 999999 in ids:
                outbound.put("ERR EDP batch: non-finite logits")
                return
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
            if framed:
                outbound.put(f"EITEM {slot}")
            outbound.put(f"T {token}")
            outbound.put(f"EDP_KV {len(blob)} {len(ids)} {token}")
            outbound.put(f"DONE 1 {len(ids)} 1.0 0.0 length 0 0 0 0 0")

        def worker() -> None:
            outbound.put(f"INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite edp={role}")
            outbound.put("READY 8192 stop")
            while True:
                line = inbound.get()
                seen.append(line)
                if line == "QUIT" or line is None:
                    return
                if role == "prefill" and line.startswith("EBATCH "):
                    n = int(line.split()[1])
                    gens = []
                    for _ in range(n):
                        nxt = inbound.get()
                        seen.append(nxt)
                        gens.append(nxt)
                    if any(999999 in [int(x) for x in gen.split()[-1].split(",")] for gen in gens):
                        outbound.put("ERR EDP batch: non-finite logits")
                        continue
                    for index, gen in enumerate(gens):
                        emit_prefill(gen, n > 1, index)
                    outbound.put(f"EBATCH_DONE {n}")
                elif role == "prefill" and line.startswith("GEN "):
                    emit_prefill(line, False, 0)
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
        self.assertEqual(payload["edp"]["prefill_worker"], 0)
        self.assertEqual(payload["edp"]["decode_worker"], 0)
        text = urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5)
        health = json.loads(text.read().decode())
        self.assertEqual(health["edp"], "qwen4-35b-a3b")
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["prefill_workers"], 1)
        self.assertEqual(health["decode_workers"], 1)
        httpd.shutdown()

    def _serve(self, prefill, decode, timeout=5, decodes=None):
        router = rt.Router(prefill, decode, {248046}, timeout, None, "", decodes=decodes)
        httpd = rt.bind_http(router, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd

    def _events(self, raw: str) -> list:
        out = []
        for block in raw.split("\n\n"):
            line = block.strip()
            if line.startswith("data: "):
                out.append(line[6:])
        return out

    def _token_ids(self, events: list) -> tuple[list[int], str | None]:
        ids = []
        finish = None
        for item in events:
            if item == "[DONE]":
                break
            obj = json.loads(item)
            self.assertNotIn("error", obj)
            choice = obj["choices"][0]
            ids.extend(choice["token_ids"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
        return ids, finish

    def test_a_prefill_batch_delivers_each_token_to_its_request(self):
        prefill = self._pair("prefill", [])
        prompts = [([1, 2], 4, {}), ([8, 9, 10], 4, {})]
        got = [[], []]
        results = rt.prefill_batch_phase(
            prefill, prompts, set(), 5, None,
            [lambda tok, box=box: box.append(tok) for box in got])
        self.assertEqual(got[0], [results[0]["token"]])
        self.assertEqual(got[1], [results[1]["token"]])
        self.assertNotEqual(got[0][0], got[1][0])

    def test_one_streamed_token_does_not_call_decode(self):
        pre_seen, dec_seen = [], []
        prefill = self._pair("prefill", pre_seen)
        decode = self._pair("decode", dec_seen)
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        body = json.dumps({"prompt": [9], "max_tokens": 1, "stream": True}).encode()
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode()
        ids, finish = self._token_ids(self._events(raw))
        self.assertEqual(len(ids), 1)
        self.assertEqual(finish, "length")
        self.assertEqual(dec_seen, [])
        self.assertEqual(len(pre_seen), 1)
        httpd.shutdown()

    def test_stream_false_stays_one_json_body(self):
        prefill = self._pair("prefill", [])
        decode = self._pair("decode", [])
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        body = json.dumps({"prompt": [1, 2, 3], "max_tokens": 3, "stream": False}).encode()
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertIn("application/json", resp.headers.get("Content-Type", ""))
            payload = json.loads(resp.read().decode())
        self.assertEqual(payload["choices"][0]["token_ids"][1:], [11, 12])
        self.assertEqual(payload["choices"][0]["finish_reason"], "length")
        httpd.shutdown()

    def test_a_stream_returns_the_same_ids_as_one_json_body(self):
        prefill = self._pair("prefill", [])
        decode = self._pair("decode", [])
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        body = json.dumps({"prompt": [1, 2, 3], "max_tokens": 3, "temperature": 0, "stream": True}).encode()
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertIn("text/event-stream", resp.headers.get("Content-Type", ""))
            raw = resp.read().decode()
        events = self._events(raw)
        ids, finish = self._token_ids(events)
        self.assertEqual(ids[0], 1000 + (sum([1, 2, 3]) % 50))
        self.assertEqual(ids[1:], [11, 12])
        self.assertEqual(finish, "length")
        self.assertEqual(events[-1], "[DONE]")
        final = json.loads(events[-2])
        self.assertEqual(final["usage"]["prompt_tokens"], 3)
        self.assertEqual(final["usage"]["completion_tokens"], 3)
        self.assertEqual(final["choices"][0]["token_ids"], [])
        httpd.shutdown()

    def test_a_stream_sends_the_first_token_before_the_handoff(self):
        saw_first = threading.Event()
        saw_decode = threading.Event()
        pushed = threading.Event()
        second = threading.Event()
        pre_in, pre_out = queue.Queue(), queue.Queue()
        dec_in, dec_out = queue.Queue(), queue.Queue()

        def engine(role, inbound, outbound):
            def write(line):
                inbound.put(line)

            def readline(timeout):
                try:
                    return outbound.get(timeout=timeout)
                except queue.Empty as exc:
                    raise rt.RouterError("the worker did not answer in time") from exc

            threading.Thread(target=self._hold_worker, args=(role, inbound, outbound, saw_first, saw_decode, pushed, second), daemon=True).start()
            made = rt.LineEngine(write, readline)
            rt.wait_ready(made, 5, role)
            return made

        prefill = engine("prefill", pre_in, pre_out)
        decode = engine("decode", dec_in, dec_out)
        httpd = self._serve(prefill, decode, timeout=8)
        host, port = httpd.server_address
        sock = socket.create_connection((host, port), timeout=8)
        raw = json.dumps({"prompt": [4, 5, 6, 7], "max_tokens": 8, "temperature": 0, "stream": True}).encode()
        sock.sendall(
            f"POST /v1/completions HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode() + raw)
        sock.settimeout(8)
        reader = _ChunkReader(sock)
        self.assertIn(b" 200 ", reader.header.split(b"\r\n", 1)[0])
        first = json.loads(reader.event())
        self.assertEqual(first["choices"][0]["token_ids"], [42])
        self.assertFalse(pushed.is_set())
        saw_first.set()
        ids = [42]
        finish = None
        while True:
            data = reader.event()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            self.assertNotIn("error", obj)
            choice = obj["choices"][0]
            if choice["token_ids"] == [11]:
                self.assertFalse(second.is_set())
                saw_decode.set()
            ids.extend(choice["token_ids"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
        self.assertEqual(ids, [42, 11, 12])
        self.assertEqual(finish, "length")
        sock.close()
        httpd.shutdown()

    def _hold_worker(self, role, inbound, outbound, saw_first, saw_decode, pushed, second):
        outbound.put(f"INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite edp={role}")
        outbound.put("READY 8192 stop")
        while True:
            line = inbound.get()
            if line == "QUIT" or line is None:
                return
            if role == "prefill" and line.startswith("GEN "):
                parts = line.split()
                ids = [int(x) for x in parts[-1].split(",")]
                push = next(p.split("=", 1)[1] for p in parts if p.startswith("edp_push="))
                host, port_s = push.rsplit(":", 1)
                token = 42
                outbound.put(f"T {token}")
                saw_first.wait(3)
                pushed.set()
                info = {
                    "kv_format": 1, "n_layers": 40, "pos": len(ids), "max_ctx": 8192, "first_token": token,
                    "gdn_s_bytes": 8, "gdn_hist_bytes": 4, "ple_hist_bytes": 4,
                }
                blob = fmt.pack(info, [(fmt.KIND_GDN_S, 0, 0, b"state")])
                wire.push_blob(host, int(port_s), blob, 5)
                outbound.put(f"EDP_KV {len(blob)} {len(ids)} {token}")
                outbound.put(f"DONE 1 {len(ids)} 1.0 0.0 length 0 0 0 0 0")
            elif role == "decode" and line.startswith("EDP_PULL "):
                _verb, host, port_s = line.split()
                blob = wire.pull_blob(host, int(port_s), 5)
                info, _ = fmt.unpack(blob)
                outbound.put(f"EDP_NEED_ARM {info['pos']} {info['first_token']}")
            elif role == "decode" and line.startswith("EDP_ARM "):
                outbound.put("EDP_OK 4 42")
            elif role == "decode" and line.startswith("GEN "):
                outbound.put("T 11")
                saw_decode.wait(3)
                second.set()
                outbound.put("T 12")
                outbound.put("DONE 2 5 1.0 2.0 length 0 0 4 0 0")
            else:
                outbound.put("ERR unexpected " + line.split()[0])

    def test_a_push_failure_after_the_first_token_is_an_error(self):
        pre_seen, dec_seen = [], []
        prefill = self._scripted("prefill", pre_seen, self._push_then_fail)
        decode = self._pair("decode", dec_seen)
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        body = json.dumps({"prompt": [8, 9], "max_tokens": 4, "stream": True}).encode()
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            raw = resp.read().decode()
        self.assertIn('"token_ids": [77]', raw)
        self.assertIn("snapshot export failed", raw)
        self.assertNotIn('"finish_reason": "stop"', raw)
        self.assertNotIn('"finish_reason": "length"', raw)
        self.assertIn("data: [DONE]", raw)
        self.assertEqual(dec_seen, [])
        httpd.shutdown()

    def test_a_failure_before_any_token_stays_one_json_error(self):
        prefill = self._pair("prefill", [])
        decode = self._pair("decode", [])
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        body = json.dumps({"prompt": [999999], "max_tokens": 4, "stream": True}).encode()
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(raised.exception.code, 400)
        self.assertIn("application/json", raised.exception.headers.get("Content-Type", ""))
        self.assertIn("non-finite", raised.exception.read().decode())
        httpd.shutdown()

    def test_stream_must_be_a_boolean(self):
        seen = []
        prefill = self._pair("prefill", seen)
        decode = self._pair("decode", [])
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        body = json.dumps({"prompt": [1], "max_tokens": 1, "stream": "yes"}).encode()
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as raised:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(raised.exception.code, 400)
        self.assertIn("stream must be true or false", raised.exception.read().decode())
        self.assertEqual(seen, [])
        httpd.shutdown()

    def test_a_decode_failure_after_a_token_does_not_ask_the_next_worker(self):
        prefill = self._pair("prefill", [])
        first_seen, second_seen = [], []
        first = self._scripted("decode", first_seen, self._decode_then_die)
        second = self._pair("decode", second_seen)
        httpd = self._serve(prefill, first, decodes=[first, second])
        host, port = httpd.server_address
        body = json.dumps({"prompt": [1, 2, 3], "max_tokens": 4, "stream": True}).encode()
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions", data=body, method="POST",
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read().decode()
        self.assertIn('"token_ids": [11]', raw)
        self.assertIn("decode failed after 1 token", raw)
        self.assertNotIn('"finish_reason": "length"', raw)
        self.assertNotIn('"finish_reason": "stop"', raw)
        self.assertEqual(second_seen, [])
        httpd.shutdown()

    def _scripted(self, role, seen, step):
        inbound, outbound = queue.Queue(), queue.Queue()

        def write(line):
            inbound.put(line)

        def readline(timeout):
            try:
                return outbound.get(timeout=timeout)
            except queue.Empty as exc:
                raise rt.RouterError("the worker did not answer in time") from exc

        def worker():
            outbound.put(f"INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite edp={role}")
            outbound.put("READY 8192 stop")
            while True:
                line = inbound.get()
                seen.append(line)
                if line == "QUIT" or line is None:
                    return
                step(line, outbound)

        threading.Thread(target=worker, daemon=True).start()
        engine = rt.LineEngine(write, readline)
        rt.wait_ready(engine, 5, role)
        return engine

    def _push_then_fail(self, line, outbound):
        if line.startswith("GEN "):
            outbound.put("T 77")
            outbound.put("ERR snapshot export failed")
        else:
            outbound.put("ERR unexpected " + line.split()[0])

    def _decode_then_die(self, line, outbound):
        if line.startswith("EDP_PULL "):
            _verb, host, port_s = line.split()
            blob = wire.pull_blob(host, int(port_s), 5)
            self._die_info, _ = fmt.unpack(blob)
            info = self._die_info
            outbound.put(f"EDP_NEED_ARM {info['pos']} {info['first_token']}")
        elif line.startswith("EDP_ARM "):
            info = self._die_info
            outbound.put(f"EDP_OK {info['pos']} {info['first_token']}")
        elif line.startswith("GEN "):
            outbound.put("T 11")
            outbound.put(None)
        else:
            outbound.put("ERR unexpected " + line.split()[0])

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
        self.assertEqual(described["prefill_workers"], 1)
        self.assertEqual(described["decode_workers"], 1)
        self.assertEqual(described["pairing"], "any prefill worker to any decode worker")
        self.assertIn("1 prefill, 1 decode", described["wired"])
        self.assertNotIn("prefill batch", described["wired"])
        self.assertEqual(described["prefill_batch"], 1)
        self.assertEqual(described["prefill_batches"], [1])
        self.assertEqual(described["schedule"], "resident")
        self.assertNotIn("schedule_note", described)
        self.assertNotIn("gpu_warnings", described)

    def test_plan_accepts_a_prefill_batch_and_refuses_it_with_a_drafter(self):
        described = rt.plan(
            "strata-q4-lite --serve --edp-role prefill --model a.strata --gpu 0 --edp-prefill-batch 4",
            "strata-q4-lite --serve --edp-role decode --model a.strata --gpu 1",
            "127.0.0.1", 8090)
        self.assertEqual(described["prefill_batch"], 4)
        self.assertEqual(described["prefill_batches"], [4])
        self.assertIn("prefill batch 4", described["wired"])
        self.assertIn("1 prefill, 1 decode", described["wired"])
        self.assertEqual(rt.prefill_group_size(0, 4), 0)
        self.assertEqual(rt.prefill_group_size(3, 1), 1)
        self.assertEqual(rt.prefill_group_size(3, 4), 3)
        self.assertEqual(rt.prefill_group_size(5, 2), 2)
        self.assertEqual(rt.prefill_group_size(2, 0), 1)
        self.assertEqual(rt.prefill_group_take([[1, 2, 3], [4, 5, 6]], 1), 1)
        self.assertEqual(rt.prefill_group_take([[1, 2, 3], [4, 5, 6]], 4), 2)
        self.assertEqual(rt.prefill_group_take([[1] * 5000, [2] * 5000], 8, 8192), 1)
        refused = [
            ("strata-q4-lite --serve --edp-role prefill --model a.strata --edp-prefill-batch 4 --mtp m.strata",
             "strata-q4-lite --serve --edp-role decode --model a.strata --mtp m.strata"),
            ("strata-q4-lite --serve --edp-role prefill --model a.strata --edp-prefill-batch 4 --dflash2 d.pack",
             "strata-q4-lite --serve --edp-role decode --model a.strata --dflash2 d.pack"),
            ("strata-q4-lite --serve --edp-role prefill --model a.strata --edp-prefill-batch 4 --layer-split 0,1",
             "strata-q4-lite --serve --edp-role decode --model a.strata --gpu 2"),
            ("strata-q4-lite --serve --edp-role prefill --model a.strata --gpu 0",
             "strata-q4-lite --serve --edp-role decode --model a.strata --edp-prefill-batch 4"),
            ("strata-q4-lite --serve --edp-role prefill --model a.strata --edp-prefill-batch 0",
             "strata-q4-lite --serve --edp-role decode --model a.strata"),
            ("strata-q4-lite --serve --edp-role prefill --model a.strata --edp-prefill-batch 17",
             "strata-q4-lite --serve --edp-role decode --model a.strata"),
            ("strata-q4-lite --serve --edp-role prefill --model a.strata --edp-prefill-batch 4 --parallel 2",
             "strata-q4-lite --serve --edp-role decode --model a.strata"),
        ]
        for prefill, decode in refused:
            with self.assertRaises(rt.RouterError):
                rt.plan(prefill, decode, "127.0.0.1", 8090)

    def _batch_router(self, n=2, wait=0.05):
        pre_seen, dec_seen = [], []
        prefill = self._pair("prefill", pre_seen)
        decode = self._pair("decode", dec_seen)
        worker = rt.Worker(
            "prefill", 0, prefill,
            ["strata-q4-lite", "--serve", "--edp-role", "prefill", "--edp-prefill-batch", str(n)])
        decode_worker = rt.Worker("decode", 0, decode, ["strata-q4-lite", "--serve", "--edp-role", "decode"])
        router = rt.Router(
            prefill, decode, {248046, 248044}, 5, 1, "", 5,
            prefills=[worker], decodes=[decode_worker], prefill_batch_wait=wait)
        return router, pre_seen, dec_seen

    def test_one_request_with_the_batch_flag_stays_a_single_gen(self):
        router, pre_seen, dec_seen = self._batch_router(2, 0.05)
        result = router.generate({"prompt": [4, 5, 6, 7], "max_tokens": 4, "temperature": 0})
        self.assertTrue(pre_seen[0].startswith("GEN "))
        self.assertFalse(any(line.startswith("EBATCH ") for line in pre_seen))
        self.assertEqual(result["choices"][0]["token_ids"][0], 1000 + (sum([4, 5, 6, 7]) % 50))
        self.assertEqual(result["choices"][0]["token_ids"][1:], [11, 12])
        self.assertEqual(dec_seen[1], "EDP_ARM 4,5,6,7")
        self.assertEqual(router.health()["prefill_batch"], 2)

    def test_two_prompts_are_prefilled_together_and_keep_their_snapshots(self):
        router, pre_seen, dec_seen = self._batch_router(2, 1.0)
        prompts = [[1, 2, 3], [8, 8, 8, 8]]
        barrier = threading.Barrier(2)
        bodies = []
        errors = []

        def one(prompt):
            barrier.wait(5)
            try:
                bodies.append((prompt, router.generate({"prompt": prompt, "max_tokens": 4, "temperature": 0})))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=one, args=(prompt,)) for prompt in prompts]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(8)
        self.assertEqual(errors, [])
        self.assertEqual(pre_seen[0], "EBATCH 2")
        self.assertTrue(pre_seen[1].startswith("GEN "))
        self.assertTrue(pre_seen[2].startswith("GEN "))
        self.assertFalse(any(line.startswith("EBATCH ") for line in pre_seen[1:]))
        by_prompt = {tuple(prompt): body for prompt, body in bodies}
        for prompt in prompts:
            ids = by_prompt[tuple(prompt)]["choices"][0]["token_ids"]
            self.assertEqual(ids[0], 1000 + (sum(prompt) % 50))
            self.assertEqual(ids[1:], [11, 12])
            self.assertEqual(by_prompt[tuple(prompt)]["edp"]["pos"], len(prompt))
        arms = [line for line in dec_seen if line.startswith("EDP_ARM ")]
        self.assertEqual(sorted(arms), sorted("EDP_ARM " + ",".join(str(x) for x in prompt) for prompt in prompts))

    def test_two_waiting_prompts_start_without_the_full_batch_wait(self):
        # A long wait must not hold a concurrent wave once two prompts are already queued.
        router, pre_seen, _dec_seen = self._batch_router(4, 5.0)
        prompts = [[1, 2, 3], [4, 5, 6]]
        barrier = threading.Barrier(2)
        errors = []
        t0 = time.monotonic()

        def one(prompt):
            barrier.wait(5)
            try:
                router.generate({"prompt": prompt, "max_tokens": 4, "temperature": 0})
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=one, args=(prompt,)) for prompt in prompts]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(8)
        elapsed = time.monotonic() - t0
        self.assertEqual(errors, [])
        self.assertEqual(pre_seen[0], "EBATCH 2")
        self.assertLess(elapsed, 2.0, "two concurrent prompts must not wait out prefill-batch-wait")

    def test_three_prompts_fill_one_batch_and_leave_one_gen(self):
        router, pre_seen, _dec_seen = self._batch_router(2, 1.0)
        prompts = [[1, 1], [2, 2, 2], [3, 3, 3, 3]]
        barrier = threading.Barrier(3)
        errors = []
        tokens = []

        def one(prompt):
            barrier.wait(5)
            try:
                body = router.generate({"prompt": prompt, "max_tokens": 4, "temperature": 0})
                tokens.append((tuple(prompt), body["choices"][0]["token_ids"][0]))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=one, args=(prompt,)) for prompt in prompts]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(8)
        self.assertEqual(errors, [])
        self.assertEqual(pre_seen[0], "EBATCH 2")
        self.assertEqual(sum(1 for line in pre_seen if line.startswith("EBATCH ")), 1)
        self.assertEqual(sum(1 for line in pre_seen if line.startswith("GEN ")), 3)
        self.assertTrue(pre_seen[3].startswith("GEN "))
        self.assertEqual(sorted(tokens), sorted((tuple(prompt), 1000 + (sum(prompt) % 50)) for prompt in prompts))

    def test_a_batch_error_fails_each_prompt_and_the_worker_stays_up(self):
        router, pre_seen, _dec_seen = self._batch_router(2, 1.0)
        barrier = threading.Barrier(2)
        errors = []

        def one(prompt):
            barrier.wait(5)
            try:
                router.generate({"prompt": prompt, "max_tokens": 4, "temperature": 0})
            except rt.RouterError as exc:
                errors.append(str(exc))

        threads = [threading.Thread(target=one, args=(prompt,)) for prompt in ([1, 2], [999999, 3])]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(8)
        self.assertEqual(len(errors), 2)
        self.assertTrue(all("non-finite" in item for item in errors))
        self.assertEqual(pre_seen[0], "EBATCH 2")
        again = router.generate({"prompt": [4, 5], "max_tokens": 4, "temperature": 0})
        self.assertEqual(again["choices"][0]["token_ids"][0], 1000 + (sum([4, 5]) % 50))
        self.assertTrue(pre_seen[-1].startswith("GEN "))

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
        self.assertEqual(payload["prefill_workers"], 1)
        self.assertEqual(payload["decode_workers"], 1)

    def test_plan_counts_repeated_workers(self):
        from strata_cli import cli
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.main([
                "edp", "plan",
                "--prefill-cmd", "strata-q4-lite --serve --edp-role prefill --model a.strata --gpu 0 --mtp m.strata --spec 2",
                "--prefill-cmd", "strata-q4-lite --serve --edp-role prefill --model a.strata --gpu 1 --mtp m.strata --spec 2",
                "--decode-cmd", "strata-q4-lite --serve --edp-role decode --model a.strata --gpu 2 --mtp m.strata --spec 2",
                "--decode-cmd", "strata-q4-lite --serve --edp-role decode --model a.strata --gpu 3 --mtp m.strata --spec 2",
                "--decode-cmd", "strata-q4-lite --serve --edp-role decode --model a.strata --gpu 4 --mtp m.strata --spec 2",
                "--queue-timeout", "12",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["prefill_workers"], 2)
        self.assertEqual(payload["decode_workers"], 3)
        self.assertEqual(payload["drafter"], "mtp")
        self.assertEqual(payload["queue_timeout"], 12)
        self.assertEqual(len(payload["prefill_cmds"]), 2)
        self.assertEqual(len(payload["decode_cmds"]), 3)
        self.assertNotIn("gpu_warnings", payload)


def _http(router):
    httpd = rt.bind_http(router, "127.0.0.1", 0)
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd


def _post(httpd, prompt, max_tokens=4, timeout=5):
    host, port = httpd.server_address
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/completions", data=body, method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _post_stream(httpd, prompt, max_tokens=4, timeout=8):
    host, port = httpd.server_address
    body = json.dumps({
        "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True,
    }).encode()
    req = urllib.request.Request(
        f"http://{host}:{port}/v1/completions", data=body, method="POST",
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if "text/event-stream" not in resp.headers.get("Content-Type", ""):
            raise AssertionError(resp.headers.get("Content-Type", ""))
        raw = resp.read().decode()
    events = []
    for block in raw.split("\n\n"):
        line = block.strip()
        if line.startswith("data: "):
            events.append(line[6:])
    return events


def _stream_answer(events):
    ids = []
    finish = None
    final = None
    for item in events:
        if item == "[DONE]":
            break
        obj = json.loads(item)
        if "error" in obj:
            raise AssertionError(obj["error"])
        choice = obj["choices"][0]
        ids.extend(choice["token_ids"])
        if choice.get("finish_reason"):
            finish = choice["finish_reason"]
            final = obj
    return ids, finish, final


def _health(httpd):
    host, port = httpd.server_address
    with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as resp:
        return json.loads(resp.read().decode())


def _wait_health(httpd, pred, timeout=5):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = _health(httpd)
        if pred(last):
            return last
        time.sleep(0.02)
    raise AssertionError(last)


class Lane:
    """One fake worker. The lines match strata-q4-lite --edp-role, including MTP and DFlash2 sections."""

    def __init__(self, role, index, hold=None, entered=None, wave=None, wave_need=0, wave_event=None,
                 wave_lock=None, die_on=0, err_once=False, release=None, during=None):
        self.role = role
        self.index = index
        self.hold = hold
        self.entered = entered
        self.wave = wave
        self.wave_need = wave_need
        self.wave_event = wave_event
        self.wave_lock = wave_lock or threading.Lock()
        self.die_on = die_on
        self.err_once = err_once
        self.release = release
        self.during = during
        self.during_hit = False
        self.seen = []
        self.imported = []
        self.finished = 0
        self.spans = []
        self.inflight = 0
        self.max_inflight = 0
        self.commands = 0
        self._err_used = False
        self._lock = threading.Lock()
        self.inbound = queue.Queue()
        self.outbound = queue.Queue()
        self.state = None
        threading.Thread(target=self._run, daemon=True).start()

        def write(line):
            self.inbound.put(line)

        def readline(timeout):
            try:
                return self.outbound.get(timeout=timeout)
            except queue.Empty as exc:
                raise rt.RouterError("the worker did not answer in time") from exc

        self.engine = rt.LineEngine(write, readline)

    def _run(self):
        self.outbound.put(f"INFO engine=strata-q4-lite-serve-0 arch=qwen4exp_q4_lite edp={self.role}")
        self.outbound.put("READY 8192 stop")
        while True:
            line = self.inbound.get()
            if line == "QUIT" or line is None:
                return
            with self._lock:
                self.seen.append(line)
                self.commands += 1
                command_n = self.commands
                self.inflight += 1
                self.max_inflight = max(self.max_inflight, self.inflight)
            try:
                if self.die_on and command_n == self.die_on:
                    self.outbound.put(None)
                    return
                if self.err_once and not self._err_used and (line.startswith("GEN ") or line.startswith("EDP_PULL ")):
                    self._err_used = True
                    self.outbound.put("ERR boom")
                    continue
                self._handle(line)
            finally:
                with self._lock:
                    self.inflight -= 1

    def _note_wave(self):
        if self.wave is not None:
            with self.wave_lock:
                self.wave.append(self.index)
                full = self.wave_need and len(self.wave) >= self.wave_need
            if full and self.wave_event is not None:
                self.wave_event.set()
        if self.release is not None and not self.release.is_set():
            self.release.wait(5)

    def _emit_prefill(self, line, framed, slot):
        parts = line.split()
        ids = [int(x) for x in parts[-1].split(",")]
        push = next(p.split("=", 1)[1] for p in parts if p.startswith("edp_push="))
        host, port_s = push.rsplit(":", 1)
        token = sum(ids) * 100 + self.index
        prime = fmt.pack_mtp_prime(2, max(1, len(ids)), [self.index, token], [1.0])
        meta = fmt.pack_df2_meta(1, 1, 1, 1, self.index + 1, [self.index])
        info = {
            "kv_format": 1, "n_layers": 40, "pos": len(ids), "max_ctx": 8192, "first_token": token,
            "ple0": ids[-2] if len(ids) > 1 else 0, "ple1": ids[-1],
            "gdn_s_bytes": 8, "gdn_hist_bytes": 4, "ple_hist_bytes": 4,
        }
        blob = fmt.pack(info, [
            (fmt.KIND_GDN_S, 0, 0, b"state"),
            (fmt.KIND_MTP_PRIME, fmt.MTP_LAYER, 0, prime),
            (fmt.KIND_DF2_META, -1, 0, meta),
        ])
        wire.push_blob(host, int(port_s), blob, 5)
        if framed:
            self.outbound.put(f"EITEM {slot}")
        self.outbound.put(f"T {token}")
        self.outbound.put(f"EDP_KV {len(blob)} {len(ids)} {token}")
        self.outbound.put(f"DONE 1 {len(ids)} 1.0 0.0 length 0 0 0 0 0")
        with self._lock:
            self.finished += 1

    def _handle(self, line):
        if self.role == "prefill" and line.startswith("EBATCH "):
            n = int(line.split()[1])
            gens = []
            for _ in range(n):
                nxt = self.inbound.get()
                with self._lock:
                    self.seen.append(nxt)
                gens.append(nxt)
            self._note_wave()
            if self.hold is not None:
                self.hold.wait(5)
            for index, gen in enumerate(gens):
                self._emit_prefill(gen, n > 1, index)
            self.outbound.put(f"EBATCH_DONE {n}")
        elif self.role == "prefill" and line.startswith("GEN "):
            started = time.monotonic()
            if self.during is not None and self.during.is_set():
                self.during_hit = True
            if self.entered is not None:
                self.entered.set()
            self._note_wave()
            if self.hold is not None:
                self.hold.wait(5)
            parts = line.split()
            ids = [int(x) for x in parts[-1].split(",")]
            push = next(p.split("=", 1)[1] for p in parts if p.startswith("edp_push="))
            host, port_s = push.rsplit(":", 1)
            token = sum(ids) * 100 + self.index
            prime = fmt.pack_mtp_prime(2, max(1, len(ids)), [self.index, token], [1.0])
            meta = fmt.pack_df2_meta(1, 1, 1, 1, self.index + 1, [self.index])
            info = {
                "kv_format": 1, "n_layers": 40, "pos": len(ids), "max_ctx": 8192, "first_token": token,
                "ple0": ids[-2] if len(ids) > 1 else 0, "ple1": ids[-1],
                "gdn_s_bytes": 8, "gdn_hist_bytes": 4, "ple_hist_bytes": 4,
            }
            blob = fmt.pack(info, [
                (fmt.KIND_GDN_S, 0, 0, b"state"),
                (fmt.KIND_MTP_PRIME, fmt.MTP_LAYER, 0, prime),
                (fmt.KIND_DF2_META, -1, 0, meta),
            ])
            wire.push_blob(host, int(port_s), blob, 5)
            self.outbound.put(f"T {token}")
            self.outbound.put(f"EDP_KV {len(blob)} {len(ids)} {token}")
            self.outbound.put(f"DONE 1 {len(ids)} 1.0 0.0 length 0 0 0 0 0")
            self.spans.append((started, time.monotonic()))
            with self._lock:
                self.finished += 1
        elif self.role == "decode" and line.startswith("EDP_PULL "):
            _verb, host, port_s = line.split()
            blob = wire.pull_blob(host, int(port_s), 5)
            info, sections = fmt.unpack(blob)
            self.state = (info, sections)
            self.imported.append(info["first_token"])
            self.outbound.put(f"EDP_NEED_ARM {info['pos']} {info['first_token']}")
        elif self.role == "decode" and line.startswith("EDP_ARM "):
            ids = [int(x) for x in line.split(" ", 1)[1].split(",")]
            info, _sections = self.state
            if len(ids) != info["pos"]:
                self.outbound.put("ERR EDP_ARM length")
                return
            self.outbound.put(f"EDP_OK {info['pos']} {info['first_token']}")
        elif self.role == "decode" and line.startswith("GEN "):
            started = time.monotonic()
            if self.entered is not None:
                self.entered.set()
            self._note_wave()
            if self.hold is not None:
                self.hold.wait(5)
            info, sections = self.state
            kinds = [item[0] for item in sections]
            if fmt.KIND_MTP_PRIME not in kinds or fmt.KIND_DF2_META not in kinds:
                self.outbound.put("ERR hand-off is missing the drafter")
                return
            prime = fmt.unpack_mtp_prime(next(item[3] for item in sections if item[0] == fmt.KIND_MTP_PRIME))
            self.imported.append(prime["drafts"][0])
            self.outbound.put(f"T {info['first_token']}")
            self.outbound.put("T 12")
            self.outbound.put("DONE 2 5 1.0 2.0 length 0 0 4 0 0")
            self.spans.append((started, time.monotonic()))
            with self._lock:
                self.finished += 1
        else:
            self.outbound.put("ERR unexpected " + line.split()[0])

    def ready(self):
        rt.wait_ready(self.engine, 5, self.role)
        return self


def _router(prefills, decodes, queue_timeout=5, restart=None):
    for lane in prefills + decodes:
        lane.ready()
    return rt.Router(
        prefills[0].engine, decodes[0].engine, {248046, 248044}, 5, 1, "",
        queue_timeout, prefills=[lane.engine for lane in prefills], decodes=[lane.engine for lane in decodes],
        restart=restart,
    )


class Pool(unittest.TestCase):
    def test_plan_accepts_five_and_three_and_refuses_a_mismatch(self):
        prefill = [
            f"strata-q4-lite --serve --edp-role prefill --model a.strata --gpu {i} --mtp m.strata --spec 2"
            for i in range(5)
        ]
        decode = [
            f"strata-q4-lite --serve --edp-role decode --model a.strata --gpu {i} --mtp m.strata --spec 2"
            for i in range(5, 8)
        ]
        described = rt.plan(prefill, decode, "127.0.0.1", 8090)
        self.assertEqual(described["prefill_workers"], 5)
        self.assertEqual(described["decode_workers"], 3)
        self.assertEqual(described["drafter"], "mtp")
        self.assertIn("MTP", described["wired"])
        self.assertIn("5 prefill, 3 decode", described["wired"])
        self.assertEqual(len(described["prefill_cmds"]), 5)
        bad = list(decode)
        bad[2] = bad[2].replace("--spec 2", "--spec 4")
        with self.assertRaises(rt.RouterError):
            rt.plan(prefill, bad, "127.0.0.1", 8090)
        with self.assertRaises(rt.RouterError):
            rt.plan(prefill, decode[:-1] + ["strata-q4-lite --serve --edp-role decode --model a.strata --gpu 9"], "127.0.0.1", 8090)
        with self.assertRaises(rt.RouterError):
            rt.plan(prefill + ["strata-q4-lite --serve --edp-role prefill --model a.strata --gpu 9 --parallel 2 --mtp m.strata --spec 2"], decode, "127.0.0.1", 8090)
        shared = rt.plan(
            ["strata-q4-lite --serve --edp-role prefill --model a.strata --gpu 0"] * 2,
            ["strata-q4-lite --serve --edp-role decode --model a.strata --gpu 1"],
            "127.0.0.1", 8090)
        self.assertTrue(shared["gpu_warnings"])
        split = rt.plan(
            ["strata-q4-lite --serve --edp-role prefill --model a.strata --layer-split 0,1"],
            ["strata-q4-lite --serve --edp-role decode --model a.strata --gpu 1"],
            "127.0.0.1", 8090)
        self.assertTrue(split["gpu_warnings"])
        self.assertEqual(split["schedule"], "release")
        self.assertIn("quits the process", split["schedule_note"])
        implied = rt.plan(
            ["strata-q4-lite --serve --edp-role prefill --model a.strata --layer-split 0,1"],
            ["strata-q4-lite --serve --edp-role decode --model a.strata"],
            "127.0.0.1", 8090)
        self.assertEqual(implied["schedule"], "release")
        clear = rt.plan(
            ["strata-q4-lite --serve --edp-role prefill --model a.strata --layer-split 0,1:20"],
            ["strata-q4-lite --serve --edp-role decode --model a.strata --gpu 2"],
            "127.0.0.1", 8090)
        self.assertNotIn("gpu_warnings", clear)
        self.assertEqual(clear["schedule"], "resident")
        peer = rt.plan(
            ["basalt --serve --edp-role prefill --model a.basalt --gpu 0,1,2,3 --gpu-mode peer"],
            ["basalt --serve --edp-role decode --model a.basalt --gpu 3,4,5,6 --gpu-mode peer"],
            "127.0.0.1", 8090)
        self.assertTrue(peer["gpu_warnings"])
        self.assertTrue(any("gpu 3 is on more than one worker" in note for note in peer["gpu_warnings"]))
        self.assertEqual(rt._gpu_ids(["basalt", "--gpu", "0,1,2,3"]), ["0", "1", "2", "3"])

    def test_a_shared_card_quits_prefill_before_decode_starts(self):
        order = []

        def arm(lane, role):
            def close():
                order.append("quit-" + role)
                lane.inbound.put("QUIT")
            lane.engine._close = close
            return lane

        pre = arm(Lane("prefill", 0).ready(), "prefill")
        spawned = []

        def restart(worker):
            order.append("start-" + worker.role)
            lane = arm(Lane(worker.role, worker.index).ready(), worker.role)
            spawned.append(lane)
            return rt.Worker(worker.role, worker.index, lane.engine, list(worker.argv or [worker.role]))

        pre_worker = rt.Worker("prefill", 0, pre.engine, ["prefill"])
        dec_worker = rt.Worker("decode", 0, None, ["decode"])
        dec_worker.alive = False
        router = rt.Router(
            pre.engine, None, {248046, 248044}, 5, 1, "", 5,
            prefills=[pre_worker], decodes=[dec_worker], restart=restart, release=True,
        )
        health = router.health()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["schedule"], "release")
        self.assertEqual(health["prefill_alive"], 1)
        self.assertEqual(health["decode_alive"], 0)
        result = router.generate({"prompt": [1, 2, 3, 4], "max_tokens": 4, "temperature": 0})
        self.assertEqual(order, ["quit-prefill", "start-decode"])
        ids = result["choices"][0]["token_ids"]
        self.assertEqual(ids[0], 1000)
        self.assertEqual(result["edp"]["prefill_worker"], 0)
        self.assertEqual(result["edp"]["decode_worker"], 0)
        self.assertGreater(spawned[0].imported[0], 0)
        order.clear()
        again = router.generate({"prompt": [1, 2, 3, 4], "max_tokens": 4, "temperature": 0})
        self.assertEqual(order, ["quit-decode", "start-prefill", "quit-prefill", "start-decode"])
        self.assertEqual(again["choices"][0]["token_ids"][0], ids[0])
        router.close()

    def test_shutdown_returns_after_the_process_exits(self):
        script = (
            "import sys\n"
            "sys.stdout.write('INFO engine=x edp=prefill\\nREADY 8 stop\\n')\n"
            "sys.stdout.flush()\n"
            "for line in sys.stdin:\n"
            "    if line.strip() == 'QUIT':\n"
            "        break\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "worker.py")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(script)
            engine = rt.SubprocessEngine([sys.executable, "-u", path])
            try:
                rt.wait_ready(engine, 5, "prefill")
                engine.shutdown(5)
                self.assertIsNotNone(engine.proc.poll())
            finally:
                if engine.proc.poll() is None:
                    engine.proc.kill()

    def test_any_prefill_can_hand_off_to_any_decode(self):
        prefills = [Lane("prefill", i).ready() for i in range(3)]
        decodes = [Lane("decode", i).ready() for i in range(2)]
        for p in prefills:
            for d in decodes:
                prompt = [p.index + 1, d.index + 3, 9]
                result = rt.handoff(p.engine, d.engine, prompt, 4, {"temperature": 0}, set(), 5, kv_format=1)
                token = sum(prompt) * 100 + p.index
                self.assertEqual(result["token_ids"][0], token)
                self.assertEqual(result["token_ids"][1], token)
                self.assertEqual(d.imported[-2], token)
                self.assertEqual(d.imported[-1], p.index)
        self.assertTrue(all(lane.max_inflight == 1 for lane in prefills + decodes))

    def test_several_workers_run_at_once_and_a_later_request_waits(self):
        release_prefill = threading.Event()
        release_decode = threading.Event()
        prefills_in = []
        decodes_in = []
        three = threading.Event()
        two = threading.Event()
        prefill_lock = threading.Lock()
        decode_lock = threading.Lock()
        prefills = [
            Lane("prefill", i, wave=prefills_in, wave_need=3, wave_event=three, wave_lock=prefill_lock, release=release_prefill)
            for i in range(3)
        ]
        decodes = [
            Lane("decode", i, wave=decodes_in, wave_need=2, wave_event=two, wave_lock=decode_lock, release=release_decode)
            for i in range(2)
        ]
        router = _router(prefills, decodes, queue_timeout=5)
        httpd = _http(router)
        prompts = [[i + 1, i + 8, i + 3] for i in range(4)]
        errors = []
        bodies = []

        def one(prompt):
            try:
                bodies.append((prompt, _post(httpd, prompt, timeout=8)))
            except Exception as exc:  # noqa: BLE001 - the assertion below reports it
                errors.append(exc)

        threads = [threading.Thread(target=one, args=(prompt,)) for prompt in prompts]
        for thread in threads:
            thread.start()
        self.assertTrue(three.wait(5), "three prefill workers did not take a request together")
        self.assertEqual(len(set(prefills_in)), 3)
        health = _wait_health(httpd, lambda item: item["prefill_waiting"] >= 1)
        self.assertGreaterEqual(health["prefill_waiting"], 1)
        self.assertEqual(health["prefill_idle"], 0)
        release_prefill.set()
        self.assertTrue(two.wait(5), "two decode workers did not take a request together")
        self.assertEqual(len(set(decodes_in)), 2)
        release_decode.set()
        for thread in threads:
            thread.join(8)
        self.assertEqual(errors, [])
        self.assertEqual(len(bodies), 4)
        used_p, used_d = set(), set()
        for prompt, body in bodies:
            ids = body["choices"][0]["token_ids"]
            worker = body["edp"]["prefill_worker"]
            self.assertEqual(ids[0], sum(prompt) * 100 + worker)
            self.assertEqual(ids[1], ids[0])
            self.assertEqual(ids[2], 12)
            used_p.add(worker)
            used_d.add(body["edp"]["decode_worker"])
        self.assertEqual(used_p, {0, 1, 2})
        self.assertEqual(used_d, {0, 1})
        self.assertTrue(all(lane.max_inflight == 1 for lane in prefills + decodes))
        httpd.shutdown()
        router.close()

    def test_the_next_prefill_starts_while_the_snapshot_is_checked(self):
        prefill = Lane("prefill", 0)
        decode = Lane("decode", 0)
        router = _router([prefill], [decode])
        started = threading.Event()
        release = threading.Event()
        seen = {}
        calls = {"n": 0}
        real = rt.snapshot_info

        def slow(blob):
            calls["n"] += 1
            if calls["n"] == 1:
                seen["idle"] = router.prefill_pool.stats()["idle"]
                started.set()
                if not release.wait(5):
                    raise rt.RouterError("the snapshot check was not released")
            return real(blob)

        rt.snapshot_info = slow
        results = {}

        def run(name, prompt):
            try:
                results[name] = router.generate({"prompt": prompt, "max_tokens": 4, "temperature": 0})
            except Exception as exc:  # noqa: BLE001
                results[name] = exc

        first = threading.Thread(target=run, args=("a", [1, 2, 3, 4]))
        second = threading.Thread(target=run, args=("b", [5, 6, 7]))
        try:
            first.start()
            self.assertTrue(started.wait(5), "the snapshot check did not start")
            self.assertEqual(seen["idle"], 1)
            second.start()
            deadline = time.monotonic() + 5
            while prefill.commands < 2:
                if time.monotonic() > deadline:
                    self.fail("the next prompt did not start while the snapshot was being checked")
                time.sleep(0.01)
            release.set()
            first.join(5)
            second.join(5)
            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
        finally:
            release.set()
            rt.snapshot_info = real
            router.close()
        self.assertNotIsInstance(results.get("a"), Exception)
        self.assertNotIsInstance(results.get("b"), Exception)
        for name, prompt in (("a", [1, 2, 3, 4]), ("b", [5, 6, 7])):
            ids = results[name]["choices"][0]["token_ids"]
            self.assertEqual(ids[0], sum(prompt) * 100)
            self.assertEqual(ids[1], ids[0])
            self.assertEqual(results[name]["edp"]["prefill_worker"], 0)
            self.assertEqual(results[name]["edp"]["decode_worker"], 0)

    def test_a_bad_snapshot_frees_the_prefill_worker(self):
        prefill = Lane("prefill", 0)
        decode = Lane("decode", 0)
        router = _router([prefill], [decode])
        httpd = _http(router)
        real = rt.snapshot_info
        state = {"n": 0, "idle": None}

        def reject_once(blob):
            state["n"] += 1
            if state["n"] == 1:
                state["idle"] = router.prefill_pool.stats()["idle"]
                raise fmt.EdpError("CRC mismatch")
            return real(blob)

        rt.snapshot_info = reject_once
        try:
            try:
                _post(httpd, [1, 2, 3])
                self.fail("a bad snapshot should fail the request")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 400)
                self.assertIn("CRC mismatch", exc.read().decode())
            self.assertEqual(state["idle"], 1)
            body = _post(httpd, [1, 2, 3])
            self.assertEqual(body["choices"][0]["token_ids"][0], sum([1, 2, 3]) * 100)
            self.assertEqual(body["edp"]["prefill_worker"], 0)
            self.assertEqual(len(prefill.seen), 2)
        finally:
            rt.snapshot_info = real
            httpd.shutdown()
            router.close()

    def test_two_streams_use_both_workers(self):
        release_prefill = threading.Event()
        release_decode = threading.Event()
        prefills_in = []
        decodes_in = []
        two_p = threading.Event()
        two_d = threading.Event()
        prefill_lock = threading.Lock()
        decode_lock = threading.Lock()
        prefills = [
            Lane("prefill", i, wave=prefills_in, wave_need=2, wave_event=two_p, wave_lock=prefill_lock, release=release_prefill)
            for i in range(2)
        ]
        decodes = [
            Lane("decode", i, wave=decodes_in, wave_need=2, wave_event=two_d, wave_lock=decode_lock, release=release_decode)
            for i in range(2)
        ]
        router = _router(prefills, decodes, queue_timeout=5)
        httpd = _http(router)
        prompts = [[1, 2, 3], [4, 5, 6, 7]]
        errors = []
        bodies = []

        def one(prompt):
            try:
                bodies.append((prompt, _post_stream(httpd, prompt, timeout=8)))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=one, args=(prompt,)) for prompt in prompts]
        for thread in threads:
            thread.start()
        try:
            self.assertTrue(two_p.wait(5), "two prefill workers did not take a streamed request together")
            release_prefill.set()
            self.assertTrue(two_d.wait(5), "two decode workers did not take a streamed request together")
            release_decode.set()
            for thread in threads:
                thread.join(8)
        finally:
            release_prefill.set()
            release_decode.set()
            httpd.shutdown()
            router.close()
        self.assertEqual(errors, [])
        self.assertEqual(len(bodies), 2)
        used_p, used_d = set(), set()
        for prompt, events in bodies:
            ids, finish, final = _stream_answer(events)
            worker = final["edp"]["prefill_worker"]
            self.assertEqual(ids[0], sum(prompt) * 100 + worker)
            self.assertEqual(ids[1], ids[0])
            self.assertEqual(ids[2], 12)
            self.assertEqual(finish, "length")
            self.assertEqual(events[-1], "[DONE]")
            self.assertEqual(final["usage"]["prompt_tokens"], len(prompt))
            self.assertEqual(final["choices"][0]["token_ids"], [])
            used_p.add(worker)
            used_d.add(final["edp"]["decode_worker"])
        self.assertEqual(used_p, {0, 1})
        self.assertEqual(used_d, {0, 1})

    def test_a_prefill_runs_while_another_request_is_decoding(self):
        release = threading.Event()
        entered = threading.Event()
        during = threading.Event()
        prefills = [Lane("prefill", i, during=during) for i in range(2)]
        decode = Lane("decode", 0, entered=entered, release=release)
        router = _router(prefills, [decode], queue_timeout=5)
        httpd = _http(router)
        got = {}

        def run(name, prompt):
            try:
                got[name] = _post(httpd, prompt, timeout=8)
            except Exception as exc:  # noqa: BLE001
                got[name] = exc

        first = threading.Thread(target=run, args=("a", [2, 2, 2]))
        first.start()
        self.assertTrue(entered.wait(5), "decode did not start")
        during.set()
        second = threading.Thread(target=run, args=("b", [5, 6, 7, 8]))
        second.start()
        deadline = time.monotonic() + 5
        while sum(lane.finished for lane in prefills) < 2:
            self.assertFalse(release.is_set())
            if time.monotonic() > deadline:
                self.fail("the second prefill did not finish while decode was held")
            time.sleep(0.01)
        release.set()
        first.join(5)
        second.join(5)
        self.assertNotIsInstance(got.get("a"), Exception)
        self.assertNotIsInstance(got.get("b"), Exception)
        for name, prompt in (("a", [2, 2, 2]), ("b", [5, 6, 7, 8])):
            ids = got[name]["choices"][0]["token_ids"]
            self.assertEqual(ids[0], sum(prompt) * 100 + got[name]["edp"]["prefill_worker"])
            self.assertEqual(ids[1], ids[0])
        self.assertTrue(any(lane.during_hit for lane in prefills), "no prefill ran while decode was held")
        httpd.shutdown()
        router.close()

    def test_a_busy_pool_queues_then_refuses_when_the_wait_expires(self):
        hold = threading.Event()
        entered = threading.Event()
        prefill = Lane("prefill", 0, hold=hold, entered=entered)
        decode = Lane("decode", 0)
        router = _router([prefill], [decode], queue_timeout=0.4)
        httpd = _http(router)
        first = {}

        def run_first():
            try:
                first["body"] = _post(httpd, [4, 5, 6], timeout=5)
            except Exception as exc:  # noqa: BLE001
                first["error"] = exc

        thread = threading.Thread(target=run_first)
        thread.start()
        self.assertTrue(entered.wait(5))
        self.assertEqual(len(prefill.seen), 1)
        try:
            _post(httpd, [7, 8, 9], timeout=5)
            self.fail("the queued request should have been refused")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 503)
            self.assertIn("every prefill worker is busy", exc.read().decode())
        self.assertEqual(len(prefill.seen), 1)
        hold.set()
        thread.join(5)
        self.assertIn("body", first)
        self.assertEqual(first["body"]["choices"][0]["token_ids"][0], sum([4, 5, 6]) * 100)
        again = _post(httpd, [1, 1, 1])
        self.assertEqual(again["choices"][0]["token_ids"][0], 300)
        self.assertEqual(len(prefill.seen), 2)
        httpd.shutdown()
        router.close()

    def test_an_err_returns_the_worker_and_the_next_request_runs(self):
        prefill = Lane("prefill", 0, err_once=True)
        decode = Lane("decode", 0)
        router = _router([prefill], [decode])
        httpd = _http(router)
        try:
            _post(httpd, [1, 2, 3])
            self.fail("ERR should fail the request")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)
            self.assertIn("boom", exc.read().decode())
        body = _post(httpd, [1, 2, 3])
        self.assertEqual(body["edp"]["prefill_worker"], 0)
        self.assertEqual(body["choices"][0]["token_ids"][0], sum([1, 2, 3]) * 100)
        self.assertEqual(len(prefill.seen), 2)
        httpd.shutdown()
        router.close()

    def test_a_dead_worker_is_left_out_and_another_finishes_the_request(self):
        prefills = [Lane("prefill", 0, die_on=1), Lane("prefill", 1)]
        decodes = [Lane("decode", 0, die_on=1), Lane("decode", 1)]
        router = _router(prefills, decodes)
        httpd = _http(router)
        try:
            _post(httpd, [3, 3, 3])
            self.fail("the dead prefill worker should fail the request")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)
            self.assertIn("closed its output", exc.read().decode())
        self.assertEqual(len(prefills[0].seen), 1)
        health = _health(httpd)
        self.assertEqual(health["prefill_alive"], 1)
        self.assertEqual(health["decode_alive"], 2)
        self.assertEqual(health["status"], "ok")
        # The first decode dies on the pull. The other decode takes the same blob.
        body = _post(httpd, [4, 4])
        self.assertEqual(body["edp"]["prefill_worker"], 1)
        self.assertEqual(body["edp"]["decode_worker"], 1)
        self.assertEqual(body["choices"][0]["token_ids"][0], sum([4, 4]) * 100 + 1)
        self.assertEqual(body["choices"][0]["token_ids"][1], body["choices"][0]["token_ids"][0])
        self.assertEqual(len(decodes[0].seen), 1)
        self.assertGreaterEqual(len(decodes[1].seen), 3)
        self.assertEqual(len(prefills[0].seen), 1)
        httpd.shutdown()
        router.close()

    def test_a_dead_worker_is_started_again(self):
        made = []

        def restart(worker):
            lane = Lane(worker.role, worker.index)
            made.append(lane)
            lane.ready()
            return rt.Worker(worker.role, worker.index, lane.engine, None)

        prefill = Lane("prefill", 0, die_on=1)
        decode = Lane("decode", 0)
        router = _router([prefill], [decode], restart=restart)
        httpd = _http(router)
        try:
            _post(httpd, [8, 8])
            self.fail("the dead worker should fail this request")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)
        health = _wait_health(httpd, lambda item: item["prefill_alive"] == 1 and item["prefill_restarting"] == 0 and item["status"] == "ok")
        self.assertEqual(health["prefill_idle"], 1)
        self.assertEqual(len(made), 1)
        body = _post(httpd, [8, 8])
        self.assertEqual(body["edp"]["prefill_worker"], 0)
        self.assertEqual(body["choices"][0]["token_ids"][0], sum([8, 8]) * 100)
        httpd.shutdown()
        router.close()


class Processes(unittest.TestCase):
    def _spawn(self, role, log_path, sentinel=""):
        argv = [sys.executable, "-u", str(Path(__file__).resolve().parent / "edp_fake_worker.py"), role, log_path]
        if sentinel:
            argv.append(sentinel)
        engine = rt.SubprocessEngine(argv)
        rt.wait_ready(engine, 5, role)
        return argv, engine

    def test_several_processes_and_a_restart(self):
        tmp = tempfile.mkdtemp(prefix="edp-pool-")
        self.addCleanup(lambda: os.path.exists(tmp) and __import__("shutil").rmtree(tmp, ignore_errors=True))
        sentinel = os.path.join(tmp, "die-once")
        open(sentinel, "w", encoding="utf-8").close()
        prefills = []
        decodes = []
        try:
            for index in range(3):
                log = os.path.join(tmp, f"prefill-{index}.log")
                argv, engine = self._spawn("prefill", log, sentinel if index == 0 else "")
                prefills.append(rt.Worker("prefill", index, engine, argv))
            for index in range(2):
                log = os.path.join(tmp, f"decode-{index}.log")
                argv, engine = self._spawn("decode", log)
                decodes.append(rt.Worker("decode", index, engine, argv))
            router = rt.Router(
                prefills[0].engine, decodes[0].engine, {248046, 248044}, 5, 1, "",
                5, prefills=prefills, decodes=decodes,
            )
            httpd = _http(router)
            try:
                _post(httpd, [1, 2, 3, 4])
                self.fail("the sentinel worker should have exited")
            except urllib.error.HTTPError as exc:
                self.assertEqual(exc.code, 400)
                self.assertIn("closed its output", exc.read().decode())
            _wait_health(httpd, lambda item: item["prefill_alive"] == 3 and item["prefill_restarting"] == 0 and item["status"] == "ok")
            ready = open(os.path.join(tmp, "prefill-0.log"), encoding="utf-8").read().strip().splitlines()
            self.assertEqual(len(ready), 2)
            self.assertNotEqual(ready[0].split()[-1], ready[1].split()[-1])
            prompts = [[i + 1, i + 5, i + 9] for i in range(6)]
            bodies = []
            errors = []

            def one(prompt):
                try:
                    bodies.append((prompt, _post(httpd, prompt, timeout=8)))
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=one, args=(prompt,)) for prompt in prompts]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(8)
            self.assertEqual(errors, [])
            self.assertEqual(len(bodies), 6)
            used_p, used_d = set(), set()
            for prompt, body in bodies:
                ids = body["choices"][0]["token_ids"]
                self.assertEqual(ids[0], 1000 + (sum(prompt) % 50))
                self.assertEqual(ids[1], ids[0])
                self.assertEqual(ids[2], 12)
                used_p.add(body["edp"]["prefill_worker"])
                used_d.add(body["edp"]["decode_worker"])
            self.assertTrue(used_p <= {0, 1, 2} and used_d <= {0, 1})
            self.assertGreaterEqual(len(used_p), 1)
            self.assertGreaterEqual(len(used_d), 1)
        finally:
            if "router" in locals():
                router.close()
            if "httpd" in locals():
                httpd.shutdown()

    def test_one_process_prefills_two_prompts_together(self):
        tmp = tempfile.mkdtemp(prefix="edp-batch-")
        self.addCleanup(lambda: os.path.exists(tmp) and __import__("shutil").rmtree(tmp, ignore_errors=True))
        log_p = os.path.join(tmp, "prefill.log")
        log_d = os.path.join(tmp, "decode.log")
        argv_p, prefill = self._spawn("prefill", log_p)
        argv_d, decode = self._spawn("decode", log_d)
        argv_p = argv_p + ["--edp-prefill-batch", "2"]
        router = rt.Router(
            prefill, decode, {248046, 248044}, 5, 1, "", 5,
            prefills=[rt.Worker("prefill", 0, prefill, argv_p)],
            decodes=[rt.Worker("decode", 0, decode, argv_d)],
            prefill_batch_wait=1.0,
        )
        prompts = [[1, 2, 3], [9, 9]]
        barrier = threading.Barrier(2)
        bodies = []
        errors = []

        def one(prompt):
            barrier.wait(5)
            try:
                bodies.append((prompt, router.generate({"prompt": prompt, "max_tokens": 4, "temperature": 0})))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=one, args=(prompt,)) for prompt in prompts]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(8)
        try:
            self.assertEqual(errors, [])
            by_prompt = {tuple(prompt): body for prompt, body in bodies}
            for prompt in prompts:
                ids = by_prompt[tuple(prompt)]["choices"][0]["token_ids"]
                self.assertEqual(ids[0], 1000 + (sum(prompt) % 50))
                self.assertEqual(ids[1], ids[0])
                self.assertEqual(ids[2], 12)
                self.assertEqual(by_prompt[tuple(prompt)]["edp"]["pos"], len(prompt))
                self.assertNotEqual(prompts[0], prompts[1])
            self.assertNotEqual(by_prompt[tuple(prompts[0])]["choices"][0]["token_ids"][0],
                                by_prompt[tuple(prompts[1])]["choices"][0]["token_ids"][0])
        finally:
            router.close()


class PrefixRouting(unittest.TestCase):
    def test_common_prefix_and_hashes(self):
        self.assertEqual(rt._common_prefix([1, 2, 3, 4], [1, 2, 9]), 2)
        self.assertEqual(rt._common_prefix([], [1]), 0)
        ids = list(range(300))
        hashes = rt.prefix_hashes(ids)
        self.assertIn(256, hashes)
        self.assertNotIn(1024, hashes)
        self.assertEqual(hashes[256], rt.prefix_hashes(ids[:256] + [99])[256])

    def test_shared_system_prompt_prefers_the_worker_that_holds_it(self):
        prefills = [Lane("prefill", 0), Lane("prefill", 1)]
        decodes = [Lane("decode", 0), Lane("decode", 1)]
        router = _router(prefills, decodes)
        httpd = _http(router)
        try:
            system = list(range(1, 33))
            first = _post(httpd, system + [100])
            holder = first["edp"]["prefill_worker"]
            other = 1 - holder
            second = _post(httpd, system + [200])
            self.assertEqual(second["edp"]["prefill_worker"], holder)
            third = _post(httpd, [9, 9, 9, 9])
            self.assertIn(third["edp"]["prefill_worker"], (holder, other))
        finally:
            httpd.shutdown()
            router.close()

    def test_multi_turn_affinity_and_fallback_when_the_holder_is_busy(self):
        hold = threading.Event()
        entered = threading.Event()
        prefills = [Lane("prefill", 0), Lane("prefill", 1)]
        decodes = [Lane("decode", 0), Lane("decode", 1)]
        router = _router(prefills, decodes)
        httpd = _http(router)
        try:
            turn1 = [1, 2, 3, 4, 5]
            warm = _post(httpd, turn1)
            holder = warm["edp"]["prefill_worker"]
            turn2 = turn1 + [6, 7]
            follow = _post(httpd, turn2)
            self.assertEqual(follow["edp"]["prefill_worker"], holder)
            # Occupy the holder, then a matching prompt must fall back to the idle worker.
            prefills[holder].hold = hold
            prefills[holder].entered = entered
            busy = threading.Thread(target=lambda: _post(httpd, turn2 + [8], timeout=8))
            busy.start()
            self.assertTrue(entered.wait(5), "the holder did not take the busy request")
            fallback = _post(httpd, turn2 + [9], timeout=8)
            self.assertEqual(fallback["edp"]["prefill_worker"], 1 - holder)
            hold.set()
            busy.join(8)
        finally:
            hold.set()
            httpd.shutdown()
            router.close()
