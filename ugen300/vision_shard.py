"""ugen300.vision_shard - multi-process vision serving on Linux (M3 follow-up, perf 2027-01-02).

M3 proved `group_id="SHARED"` on Linux: 1/2/4 processes give 605 / 2x544 / 4x420 fps each
(1681 fps cumulative, where Windows refuses the 2nd process outright). This module turns that
into a serving form: any number of standalone shard HTTP servers, each owning one SHARED
VDevice share and serving the FULL /v1/vision/infer task set (detect/pose/face/segment/
depth/restore/ocr/hand) through the same `_vision_task_impl` as the main server, plus a
round-robin dispatcher client.

Linux: start shards with --group-id SHARED (env UGEN_GROUP_ID is applied before the VDevice
opens). Windows: run ONE shard without --group-id; a second one is refused by the HailoRT
Windows stack (HAILO_LIBUSB_FAILURE 98) - rule 1.

Usage:
  python -m ugen300.vision_shard --port 9501 --group-id SHARED
  python -m ugen300.vision_shard --port 9502 --group-id SHARED
  (clients) ShardDispatcher(["http://127.0.0.1:9501", "http://127.0.0.1:9502"]).infer({...})
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from .device import ROOT

MAX_BODY_BYTES = 32 * 1024 * 1024


class _ShardHandler(BaseHTTPRequestHandler):
    engine_state: dict[str, Any] = {}

    def log_message(self, fmt, *args):  # noqa: A002 - silence default stderr spam
        pass

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path in ("/health", "/v1/health"):
            self._send_json(200, {"ok": True, "pid": os.getpid()})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path not in ("/infer", "/v1/vision/infer"):
            self._send_json(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY_BYTES:
                self._send_json(400, {"error": "bad content length"})
                return
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            img_raw = base64.b64decode(str(req.get("image_b64", ""))) if req.get("image_b64") else None
            state = _ShardHandler.engine_state
            with state["lock"]:
                res = state["impl"](req, state["dev"], state["engines"], img_raw=img_raw)
                res.setdefault("task", str(req.get("task") or "detect"))
                res["pid"] = os.getpid()
            self._send_json(200, res)
        except Exception as e:  # noqa: BLE001
            self._send_json(500, {"error": f"{type(e).__name__}: {e}"})


def make_shard_server(port: int = 0, group_id: Optional[str] = None, host: str = "127.0.0.1") -> "ThreadingHTTPServer":
    """Build (not serve) one shard HTTP server; returns it with .server_address bound."""
    if group_id:
        os.environ["UGEN_GROUP_ID"] = group_id  # read by UGenDevice BEFORE the VDevice opens
    from .device import get_device
    from .server import _vision_task_impl

    dev = get_device()
    dev.open()
    _ShardHandler.engine_state = {
        "dev": dev,
        "engines": {},
        "impl": _vision_task_impl,
        "lock": threading.Lock(),  # one request at a time per shard (per-device share)
    }
    srv = ThreadingHTTPServer((host, port), _ShardHandler)
    return srv


def run_shard(port: int = 0, group_id: Optional[str] = None, host: str = "127.0.0.1") -> int:
    """Run one shard until Ctrl-C; returns the bound port (useful with port=0)."""
    srv = make_shard_server(port=port, group_id=group_id, host=host)
    bound = srv.server_address[1]
    print(f"[vision-shard] pid={os.getpid()} group_id={group_id or 'default'} port={bound}", flush=True)
    srv.serve_forever()
    return bound


class ShardDispatcher:
    """Round-robin client over N shard URLs; per-shard lock (each shard is single-request)."""

    def __init__(self, urls: list[str], timeout_s: float = 60.0) -> None:
        if not urls:
            raise ValueError("ShardDispatcher needs at least one URL")
        self.urls = list(urls)
        self.timeout_s = timeout_s
        self._locks = [threading.Lock() for _ in self.urls]
        self._i = 0
        self._i_lock = threading.Lock()

    def _post(self, url: str, payload: dict) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(f"{url}/infer", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def infer(self, payload: dict) -> tuple[dict, int]:
        """Send one request to the next shard; on connection error, fail over to the others."""
        errors: list[str] = []
        for _ in range(len(self.urls)):
            with self._i_lock:
                idx = self._i
                self._i = (self._i + 1) % len(self.urls)
            try:
                with self._locks[idx]:
                    return self._post(self.urls[idx], payload), idx
            except (urllib.error.URLError, socket.timeout, ConnectionError, OSError) as e:
                errors.append(f"{self.urls[idx]}: {type(e).__name__}")
        raise RuntimeError("all shards failed: " + " | ".join(errors))

    def wait_healthy(self, deadline_s: float = 30.0) -> list[int]:
        """Return indexes of shards answering /health within the deadline."""
        ok: list[int] = []
        deadline = time.time() + deadline_s
        while time.time() < deadline and len(ok) < len(self.urls):
            for i, url in enumerate(self.urls):
                if i in ok:
                    continue
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=2.0) as r:
                        if r.status == 200:
                            ok.append(i)
                except Exception:  # noqa: BLE001
                    pass
            if len(ok) < len(self.urls):
                time.sleep(0.3)
        return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="UGen300 vision shard (multi-process serving, Linux SHARED)")
    ap.add_argument("--port", type=int, default=9501)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--group-id", default=None, help='e.g. SHARED (Linux only; Windows refuses a 2nd process)')
    a = ap.parse_args()
    run_shard(port=a.port, group_id=a.group_id, host=a.host)


if __name__ == "__main__":
    main()
