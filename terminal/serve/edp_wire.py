"""One localhost TCP frame around an EDP blob.

Frame, little-endian: magic "EDP1", version u32 = 1, nbytes u64, payload.
engine/src/q4lite/q4_edp_xfer.hpp sends the same frame. The payload is an edp_format blob.
The socket is only a transport; a later version can replace it without changing the blob.
"""

from __future__ import annotations

import socket
import struct

from serve.edp_format import EdpError

FRAME_MAGIC = b"EDP1"
FRAME_VERSION = 1
# A single hand-off. Qwen4 at a 1M context is a few GiB; this rejects a corrupt length.
MAX_BLOB = 16 << 30


def send_blob(sock: socket.socket, blob: bytes) -> None:
    if len(blob) > MAX_BLOB:
        raise EdpError("hand-off is larger than 16 GiB")
    sock.sendall(FRAME_MAGIC + struct.pack("<IQ", FRAME_VERSION, len(blob)) + blob)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EdpError("hand-off connection closed early")
        buf += chunk
    return bytes(buf)


def recv_blob(sock: socket.socket) -> bytes:
    head = recv_exact(sock, 4 + 4 + 8)
    if head[:4] != FRAME_MAGIC:
        raise EdpError("hand-off frame has a bad magic")
    version, nbytes = struct.unpack_from("<IQ", head, 4)
    if version != FRAME_VERSION:
        raise EdpError("hand-off frame version is not 1")
    if nbytes > MAX_BLOB:
        raise EdpError("hand-off frame is larger than 16 GiB")
    return recv_exact(sock, nbytes)


def listen_localhost() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    return sock


def accept_blob(listener: socket.socket, timeout: float) -> bytes:
    listener.settimeout(timeout)
    conn, addr = listener.accept()
    try:
        if addr[0] != "127.0.0.1":
            raise EdpError(f"refusing a hand-off from {addr[0]}")
        conn.settimeout(timeout)
        return recv_blob(conn)
    finally:
        conn.close()


def push_blob(host: str, port: int, blob: bytes, timeout: float) -> None:
    _check_local(host)
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        send_blob(sock, blob)


def pull_blob(host: str, port: int, timeout: float) -> bytes:
    """Connect and read one frame. The peer is listening and sends the blob."""
    _check_local(host)
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        return recv_blob(sock)


def _check_local(host: str) -> None:
    if host not in ("127.0.0.1", "localhost"):
        raise EdpError("EDP v1 only transfers on localhost")
