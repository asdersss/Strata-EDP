"""CPU checks for DeepSeek EDP streaming and CRC. No GPU.

The HTTP router already streams Qwen4 and DeepSeek on the same wire. These tests
pin DS41 blobs, first-token-before-handoff behaviour, batch callbacks, a push
failure after a token, and a client disconnect after the first event.
"""
from __future__ import annotations

import json
import queue
import socket
import struct
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "terminal"))

from serve import edp_router as rt  # noqa: E402
from serve import edp_wire as wire  # noqa: E402
from serve.edp_format import (  # noqa: E402
    HEADER_BYTES,
    KIND_GDN_S,
    MAGIC,
    MODEL_DS41,
    crc32,
    snapshot_info,
)


def _ds41_blob(token: int, pos: int) -> bytes:
    body = bytearray(HEADER_BYTES)
    payload = b"state"
    body += struct.pack("<HhHHI", KIND_GDN_S, -1, 0, 0, len(payload))
    body += payload
    header = struct.pack(
        "<4sHH4s IIIII i ii I III I",
        MAGIC,
        1,
        HEADER_BYTES,
        MODEL_DS41,
        0,
        1,  # fp8
        40,
        pos,
        8192,
        token,
        0,
        0,
        1,
        len(payload),
        0,
        0,
        0,
    )
    body[:HEADER_BYTES] = header
    return bytes(body) + struct.pack("<I", crc32(body))


class _ChunkReader:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buf = b""
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            self.buf += chunk
        self.header, self.buf = self.buf.split(b"\r\n\r\n", 1)

    def _read_chunk(self) -> bytes:
        while b"\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                return b""
            self.buf += chunk
        line, self.buf = self.buf.split(b"\r\n", 1)
        n = int(line.decode("ascii"), 16)
        if n == 0:
            return b""
        while len(self.buf) < n + 2:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            self.buf += chunk
        data, self.buf = self.buf[:n], self.buf[n + 2 :]
        return data

    def event(self) -> str:
        raw = b""
        while True:
            piece = self._read_chunk()
            if not piece:
                break
            raw += piece
            if b"\n\n" in raw:
                break
        text = raw.decode()
        for line in text.splitlines():
            if line.startswith("data: "):
                return line[6:]
        raise AssertionError("no SSE data line")


class Ds41StreamTest(unittest.TestCase):
    def _line_engine(self, role: str, inbound: queue.Queue, outbound: queue.Queue):
        def write(line):
            inbound.put(line)

        def readline(timeout):
            try:
                return outbound.get(timeout=timeout)
            except queue.Empty as exc:
                raise rt.RouterError("the worker did not answer in time") from exc

        made = rt.LineEngine(write, readline)
        rt.wait_ready(made, 5, role)
        return made

    def _hold_worker(self, role, inbound, outbound, saw_first, pushed):
        outbound.put(f"INFO engine=basalt-ds41 edp={role}")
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
                token = 3793
                outbound.put(f"T {token}")
                saw_first.wait(3)
                pushed.set()
                blob = _ds41_blob(token, len(ids))
                wire.push_blob(host, int(port_s), blob, 5)
                outbound.put(f"EDP_KV {len(blob)} {len(ids)} {token}")
                outbound.put(f"DONE 1 {len(ids)} 1.0 0.0 length 0 0 0 0 0")
            elif role == "decode" and line.startswith("EDP_PULL "):
                _verb, host, port_s = line.split()
                blob = wire.pull_blob(host, int(port_s), 5)
                info = snapshot_info(blob)
                self.assertEqual(info["model"], "DS41")
                outbound.put(f"EDP_NEED_ARM {info['pos']} {info['first_token']}")
            elif role == "decode" and line.startswith("EDP_ARM "):
                outbound.put("EDP_OK 10 3793")
            elif role == "decode" and line.startswith("GEN "):
                outbound.put("T 11")
                outbound.put("T 12")
                outbound.put("DONE 2 11 1.0 2.0 length 0 0 4 0 0")
            else:
                outbound.put("ERR unexpected " + line.split()[0])

    def _serve(self, prefill, decode, timeout=8):
        router = rt.Router(prefill, decode, {1}, timeout, 1, "")
        httpd = rt.bind_http(router, "127.0.0.1", 0)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        return httpd

    def test_ds41_stream_sends_first_token_before_handoff(self):
        saw_first = threading.Event()
        pushed = threading.Event()
        pre_in, pre_out = queue.Queue(), queue.Queue()
        dec_in, dec_out = queue.Queue(), queue.Queue()

        threading.Thread(
            target=self._hold_worker,
            args=("prefill", pre_in, pre_out, saw_first, pushed),
            daemon=True,
        ).start()
        threading.Thread(
            target=self._hold_worker,
            args=("decode", dec_in, dec_out, saw_first, pushed),
            daemon=True,
        ).start()
        prefill = self._line_engine("prefill", pre_in, pre_out)
        decode = self._line_engine("decode", dec_in, dec_out)
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        sock = socket.create_connection((host, port), timeout=8)
        raw = json.dumps(
            {
                "prompt": [0, 128803, 19905, 418, 270, 2004, 7692, 16, 128804, 128822],
                "max_tokens": 8,
                "temperature": 0,
                "stream": True,
            }
        ).encode()
        sock.sendall(
            f"POST /v1/completions HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode()
            + raw
        )
        sock.settimeout(8)
        reader = _ChunkReader(sock)
        self.assertIn(b" 200 ", reader.header.split(b"\r\n", 1)[0])
        first = json.loads(reader.event())
        self.assertEqual(first["choices"][0]["token_ids"], [3793])
        self.assertFalse(pushed.is_set())
        saw_first.set()
        ids = [3793]
        finish = None
        while True:
            data = reader.event()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            self.assertNotIn("error", obj)
            choice = obj["choices"][0]
            ids.extend(choice["token_ids"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
        self.assertEqual(ids, [3793, 11, 12])
        self.assertEqual(finish, "length")
        sock.close()
        httpd.shutdown()

    def test_client_disconnect_after_first_token_does_not_raise(self):
        saw_first = threading.Event()
        pushed = threading.Event()
        pre_in, pre_out = queue.Queue(), queue.Queue()
        dec_in, dec_out = queue.Queue(), queue.Queue()

        threading.Thread(
            target=self._hold_worker,
            args=("prefill", pre_in, pre_out, saw_first, pushed),
            daemon=True,
        ).start()
        threading.Thread(
            target=self._hold_worker,
            args=("decode", dec_in, dec_out, saw_first, pushed),
            daemon=True,
        ).start()
        prefill = self._line_engine("prefill", pre_in, pre_out)
        decode = self._line_engine("decode", dec_in, dec_out)
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        sock = socket.create_connection((host, port), timeout=8)
        raw = json.dumps(
            {"prompt": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "max_tokens": 8, "stream": True}
        ).encode()
        sock.sendall(
            f"POST /v1/completions HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n".encode()
            + raw
        )
        sock.settimeout(8)
        reader = _ChunkReader(sock)
        first = json.loads(reader.event())
        self.assertEqual(first["choices"][0]["token_ids"], [3793])
        sock.close()  # client disconnects; the router must keep draining the worker
        saw_first.set()
        time.sleep(0.5)
        self.assertTrue(pushed.wait(3))
        httpd.shutdown()

    def test_push_failure_after_token_ends_as_stream_error(self):
        inbound, outbound = queue.Queue(), queue.Queue()

        def write(line):
            inbound.put(line)

        def readline(timeout):
            try:
                return outbound.get(timeout=timeout)
            except queue.Empty as exc:
                raise rt.RouterError("the worker did not answer in time") from exc

        def worker():
            outbound.put("INFO engine=basalt-ds41 edp=prefill")
            outbound.put("READY 8192 stop")
            while True:
                line = inbound.get()
                if line == "QUIT" or line is None:
                    return
                if line.startswith("GEN "):
                    outbound.put("T 77")
                    outbound.put("ERR snapshot export failed")
                else:
                    outbound.put("ERR unexpected")

        threading.Thread(target=worker, daemon=True).start()
        prefill = self._line_engine("prefill", inbound, outbound)
        decode_in, decode_out = queue.Queue(), queue.Queue()

        def decode_worker():
            decode_out.put("INFO engine=basalt-ds41 edp=decode")
            decode_out.put("READY 8192 stop")
            while True:
                line = decode_in.get()
                if line == "QUIT" or line is None:
                    return
                decode_out.put("ERR unexpected")

        threading.Thread(target=decode_worker, daemon=True).start()
        decode = self._line_engine("decode", decode_in, decode_out)
        httpd = self._serve(prefill, decode)
        host, port = httpd.server_address
        body = json.dumps({"prompt": [8, 9], "max_tokens": 4, "stream": True}).encode()
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/completions",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            raw = resp.read().decode()
        self.assertIn('"token_ids": [77]', raw)
        self.assertIn("snapshot export failed", raw)
        self.assertNotIn('"finish_reason": "length"', raw)
        self.assertIn("data: [DONE]", raw)
        httpd.shutdown()

    def test_batch_stream_callbacks_receive_each_first_token(self):
        inbound, outbound = queue.Queue(), queue.Queue()

        def write(line):
            inbound.put(line)

        def readline(timeout):
            try:
                return outbound.get(timeout=timeout)
            except queue.Empty as exc:
                raise rt.RouterError("the worker did not answer in time") from exc

        def worker():
            outbound.put("INFO engine=basalt-ds41 edp=prefill edp_prefill_batch=2")
            outbound.put("READY 8192 stop")
            while True:
                line = inbound.get()
                if line == "QUIT" or line is None:
                    return
                if line.startswith("EBATCH "):
                    n = int(line.split()[1])
                    texts = [inbound.get() for _ in range(n)]
                    for i, text in enumerate(texts):
                        parts = text.split()
                        ids = [int(x) for x in parts[-1].split(",")]
                        push = next(p.split("=", 1)[1] for p in parts if p.startswith("edp_push="))
                        host, port_s = push.rsplit(":", 1)
                        token = 3793 if i == 0 else 633
                        blob = _ds41_blob(token, len(ids))
                        wire.push_blob(host, int(port_s), blob, 5)
                        outbound.put(f"EITEM {i}")
                        outbound.put(f"T {token}")
                        outbound.put(f"EDP_KV {len(blob)} {len(ids)} {token}")
                        outbound.put(f"DONE 1 {len(ids)} 1.0 0.0 stop 0 0 0 0 0")
                    outbound.put(f"EBATCH_DONE {n}")
                else:
                    outbound.put("ERR unexpected")

        threading.Thread(target=worker, daemon=True).start()
        prefill = self._line_engine("prefill", inbound, outbound)
        prompts = [([1, 2, 3], 4, {}), ([4, 5], 4, {})]
        got = [[], []]
        results = rt.prefill_batch_phase(
            prefill,
            prompts,
            {1},
            5,
            1,
            [lambda tok, box=box: box.append(tok) for box in got],
        )
        self.assertEqual(got[0], [results[0]["token"]])
        self.assertEqual(got[1], [results[1]["token"]])
        self.assertEqual(got[0][0], 3793)
        self.assertEqual(got[1][0], 633)
        self.assertEqual(snapshot_info(results[0]["blob"])["model"], "DS41")


class Ds41CrcEvidenceTest(unittest.TestCase):
    def test_crc_already_matches_zlib_and_is_not_a_bit_loop_in_python(self):
        # The engine CRC is slicing-by-8; the router uses zlib.crc32. Values must stay identical.
        self.assertEqual(crc32(b"123456789"), 0xCBF43926)
        blob = _ds41_blob(3793, 10)
        info = snapshot_info(blob)
        self.assertEqual(info["model"], "DS41")
        self.assertEqual(info["first_token"], 3793)
        # ~2.9 MiB is the measured DeepSeek hand-off size on pro6000. zlib on that size is far
        # below export/transfer time; this is evidence, not a forced engine change.
        big = bytes((i & 255) for i in range(2911936))
        t0 = time.perf_counter()
        _ = crc32(big)
        ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(ms, 50.0, f"zlib crc of a DS41-sized blob took {ms:.1f} ms")


if __name__ == "__main__":
    unittest.main()
