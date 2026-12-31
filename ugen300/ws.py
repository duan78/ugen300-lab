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
    buf = b""
    while len(buf) < n:
        chunk = socket.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("websocket closed")
        buf += chunk
    return buf


def _read_single(socket) -> tuple[int, bytes]:
    h = _read_exact(socket, 2)
    opcode = h[0] & 0x0F
    masked = h[1] & 0x80
    length = h[1] & 0x7F
    if length == 126:
        length = struct.unpack(">H", _read_exact(socket, 2))[0]
    elif length == 127:
        length = struct.unpack(">Q", _read_exact(socket, 8))[0]
    mask = _read_exact(socket, 4) if masked else None
    payload = _read_exact(socket, length) if length else b""
    if mask:
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return opcode, payload


def read_text(socket, max_bytes: int = 16 * 1024 * 1024) -> str:
    """Read one text message. Answers ping with pong; returns "" on close."""
    parts: list[bytes] = []
    while True:
        opcode, payload = _read_single(socket)
        if opcode == 8:  # close
            try:
                _write_frame(socket, 8, payload[:2])
            except OSError:
                pass
            return ""
        if opcode == 9:  # ping
            _write_frame(socket, 10, payload)
            continue
        if opcode == 10:  # pong
            continue
        parts.append(payload)
        total = sum(len(p) for p in parts)
        if total > max_bytes:
            raise ValueError(f"ws message too large ({total} > {max_bytes})")
        if opcode in (1, 2):
            break
    return b"".join(parts).decode("utf-8", "replace")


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
    socket.sendall(header + payload)


def write_close(socket, code: int = 1000) -> None:
    try:
        _write_frame(socket, 8, struct.pack(">H", code))
    except OSError:
        pass
