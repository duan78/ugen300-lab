"""ugen300.ws - Minimal RFC 6455 WebSocket server-side helpers (no external dependency).

Only what /v1/ws/live needs: the upgrade handshake, text-frame read/write, close.
Ping -> pong is answered; client frames are treated as unfragmented (our client
never fragments). Not a general-purpose WebSocket implementation.
"""
from __future__ import annotations

import base64
import hashlib
import json
import struct

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"  # RFC 6455


def accept_key(client_key: str) -> str:
    digest = hashlib.sha1((client_key + _WS_MAGIC).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def is_upgrade_request(headers) -> bool:
    return (headers.get("Upgrade", "").lower() == "websocket"
            and headers.get("Connection", "").lower().find("upgrade") != -1)


def handshake(socket, headers) -> None:
    key = headers.get("Sec-WebSocket-Key", "")
    resp = (
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Accept: {accept_key(key)}\r\n"
        "\r\n"
    )
    socket.sendall(resp.encode("ascii"))


def _read_exact(socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = socket.recv_into(mv[got:])
        if r == 0:
            raise ConnectionError("websocket closed")
        got += r
    return bytes(buf)


def _unmask(payload: bytes, mask: bytes) -> bytes:
    """Zero-alloc-index uint32 XOR unmasking (O4: avoids 38 MB np.arange index on 2 MB frames)."""
    if not payload:
        return payload
    n = len(payload)
    try:
        import numpy as np
        buf = bytearray(payload)
        n4 = n & ~3
        if n4:
            m4 = np.frombuffer(mask, dtype=np.uint32)[0]
            arr4 = np.frombuffer(buf, dtype=np.uint32, count=n4 >> 2)
            arr4 ^= m4
        for i in range(n4, n):
            buf[i] ^= mask[i & 3]
        return bytes(buf)
    except ImportError:
        return bytes(b ^ mask[i & 3] for i, b in enumerate(payload))


def _read_single(socket, max_bytes: int = 16 * 1024 * 1024) -> tuple[bool, int, bytes]:
    h = _read_exact(socket, 2)
    fin = bool(h[0] & 0x80)
    opcode = h[0] & 0x0F
    masked = h[1] & 0x80
    length = h[1] & 0x7F
    if length == 126:
        length = struct.unpack(">H", _read_exact(socket, 2))[0]
    elif length == 127:
        length = struct.unpack(">Q", _read_exact(socket, 8))[0]
    if length > max_bytes:
        raise ValueError(f"ws frame too large ({length} > {max_bytes})")
    mask = _read_exact(socket, 4) if masked else None
    payload = _read_exact(socket, length) if length else b""
    if mask:
        payload = _unmask(payload, mask)
    return fin, opcode, payload


def read_message(socket, max_bytes: int = 16 * 1024 * 1024) -> tuple[int, bytes]:
    """Read one WebSocket message (supports fragmented frames).

    Returns (opcode, payload) where opcode is 1 (text), 2 (binary), or 8 (close, empty bytes).
    Answers ping with pong automatically.
    """
    parts: list[bytes] = []
    total = 0
    msg_opcode = 1
    while True:
        fin, opcode, payload = _read_single(socket, max_bytes=max(0, max_bytes - total))
        if opcode == 8:  # close
            try:
                _write_frame(socket, 8, payload[:2])
            except OSError:
                pass
            return 8, b""
        if opcode == 9:  # ping
            _write_frame(socket, 10, payload)
            continue
        if opcode == 10:  # pong
            continue
        if opcode in (1, 2):
            msg_opcode = opcode
        parts.append(payload)
        total += len(payload)
        if total > max_bytes:
            raise ValueError(f"ws message too large ({total} > {max_bytes})")
        if fin and opcode in (0, 1, 2):
            break
    return msg_opcode, b"".join(parts)


def read_text(socket, max_bytes: int = 16 * 1024 * 1024) -> str:
    """Read one text message (supports fragmented frames). Answers ping with pong; returns "" on close.

    Raises ValueError if a binary frame (opcode=2) is received — use read_message() for binary support.
    """
    opcode, payload = read_message(socket, max_bytes=max_bytes)
    if opcode == 8:
        return ""
    if opcode == 2:
        raise ValueError("unexpected binary websocket frame; use read_message() for opcode=2")
    return payload.decode("utf-8", "replace")


def write_binary(socket, data: bytes) -> None:
    _write_frame(socket, 2, data)


def write_text(socket, text: str) -> None:
    _write_frame(socket, 1, text.encode("utf-8"))


def write_json(socket, obj) -> None:
    write_text(socket, json.dumps(obj, ensure_ascii=False))


def _write_frame(socket, opcode: int, payload: bytes) -> None:
    header = bytes([0x80 | opcode])  # FIN set, no fragmentation
    n = len(payload)
    if n < 126:
        header += bytes([n])
    elif n < 65536:
        header += bytes([126]) + struct.pack(">H", n)
    else:
        header += bytes([127]) + struct.pack(">Q", n)
    socket.sendall(header)
    if payload:
        socket.sendall(payload)


def write_close(socket, code: int = 1000) -> None:
    try:
        _write_frame(socket, 8, struct.pack(">H", code))
    except OSError:
        pass
