"""ugen300.server - Persistent OpenAI-compatible HTTP/SSE server & live Web UI.

Architecture: Supervisor (HTTP server) + 1 isolated NPU Worker subprocess.
  - Solves HailoRT's single-process USB lock (LIBUSB_FAILURE 98).
  - Solves HailoRT 5.5.0's `llm.release()` leak (~75 MB freed of 1.9 GB):
    hot-swapping models cleanly exits the Worker via os._exit(0) and spawns a fresh one.
  - Preserves warm KV-cache prefix snapshots across requests via `save_context/load_context`.
  - Pure Python stdlib (zero FastAPI/Uvicorn dependency, ideal for minimal 4 GB hosts).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator, Optional

from .device import ROOT, get_device, is_mock
from .embeddings import NpuEmbedder
from .llm import KVCacheStore, LLMEngine, _clean_text

DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>UGen300 Server — Hailo-10H</title>
<style>
  :root { --bg:#0f1117; --card:#171a23; --bd:#2a2f3d; --fg:#e6e9f0; --mut:#8b93a7; --acc:#7c5cff; --ok:#2ecc71; }
  * { box-sizing:border-box; }
  body { margin:0; font:14px/1.5 system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--fg); }
  header { padding:14px 20px; border-bottom:1px solid var(--bd); display:flex; align-items:center; justify-content:space-between; background:var(--card); }
  header h1 { margin:0; font-size:16px; }
  .badge { padding:3px 8px; border-radius:99px; background:#232838; color:var(--mut); font-size:12px; }
  .badge.ok { color:var(--ok); }
  main { max-width:980px; margin:20px auto; padding:0 16px; display:grid; grid-template-columns:280px 1fr; gap:16px; }
  .card { background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:14px; }
  .stat { display:flex; justify-content:space-between; margin:6px 0; font-size:13px; }
  .bar { height:8px; background:#252a38; border-radius:4px; overflow:hidden; margin:4px 0 12px; }
  .bar > div { height:100%; background:var(--acc); width:0%; transition:width .3s; }
  select, input, textarea, button { width:100%; background:#10131a; color:var(--fg); border:1px solid var(--bd); border-radius:6px; padding:8px; font:inherit; }
  button { background:var(--acc); border:none; cursor:pointer; font-weight:600; margin-top:8px; }
  button:disabled { opacity:.5; cursor:default; }
  #chat { height:420px; overflow:auto; display:flex; flex-direction:column; gap:10px; margin-bottom:10px; }
  .msg { padding:10px 12px; border-radius:8px; white-space:pre-wrap; }
  .user { background:#232838; align-self:flex-end; max-width:80%; }
  .assistant { background:#1d2230; border:1px solid var(--bd); align-self:flex-start; max-width:90%; }
  .meta { font-size:11px; color:var(--mut); margin-top:4px; }
  .row { display:flex; gap:8px; }
  .row input { flex:1; }
  .row button { width:auto; margin:0; padding:8px 16px; }
</style>
</head>
<body>
<header>
  <h1>UGen300 Server <span style="color:var(--mut);font-weight:400">· Hailo-10H NPU</span></h1>
  <span id="status" class="badge">connecting...</span>
</header>
<main>
  <section class="card">
    <div style="font-weight:600;margin-bottom:8px">Active Model</div>
    <select id="modelSel"></select>
    <button id="swapBtn">Load / Swap Model</button>
    <hr style="border:none;border-top:1px solid var(--bd);margin:14px 0"/>
    <div style="font-weight:600;margin-bottom:6px">SoC Telemetry</div>
    <div class="stat"><span>DRAM Used</span><span id="ramTxt">-</span></div>
    <div class="bar"><div id="ramBar"></div></div>
    <div class="stat"><span>Temp (max)</span><span id="tempTxt">-</span></div>
    <div class="stat"><span>NNC Util / Clock</span><span id="nncTxt">-</span></div>
    <div class="stat"><span>KV Cache Hits / Miss</span><span id="kvTxt">-</span></div>
    <div class="stat"><span>Last TTFT / Decode</span><span id="perfTxt">-</span></div>
  </section>
  <section class="card">
    <div id="chat"></div>
    <div class="row">
      <input id="prompt" placeholder="Ask the Hailo-10H NPU..." />
      <button id="sendBtn">Send</button>
    </div>
  </section>
</main>
<script>
const statusEl = document.getElementById('status');
const chatEl = document.getElementById('chat');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('sendBtn');
const modelSel = document.getElementById('modelSel');
const history = [];

async function refresh() {
  try {
    const r = await fetch('/v1/telemetry');
    const d = await r.json();
    statusEl.textContent = d.active_model ? `ready · ${d.active_model}` : 'idle';
    statusEl.className = 'badge ok';
    const t = d.telemetry || {};
    const pct = t.ram_total_mb ? Math.min(100, (t.ram_used_mb / t.ram_total_mb) * 100) : 0;
    document.getElementById('ramTxt').textContent = `${t.ram_used_mb ?? '-'} / ${t.ram_total_mb ?? '-'} MB`;
    document.getElementById('ramBar').style.width = `${pct.toFixed(1)}%`;
    document.getElementById('tempTxt').textContent = t.temp_max_c != null ? `${t.temp_max_c} °C` : '-';
    document.getElementById('nncTxt').textContent = `${t.nnc_util_pct ?? '-'}% @ ${t.nnc_mhz ?? '-'} MHz`;
    const kv = d.kv_cache || {};
    document.getElementById('kvTxt').textContent = `${kv.hits ?? 0} / ${kv.misses ?? 0} (${kv.ram_mb ?? 0} MB)`;
    const ls = d.last_stats || {};
    if (ls.ttft_ms != null) document.getElementById('perfTxt').textContent = `${ls.ttft_ms} ms / ${ls.decode_tok_s} tok/s`;
  } catch (e) {
    statusEl.textContent = 'offline';
    statusEl.className = 'badge';
  }
}

async function loadModels() {
  const r = await fetch('/v1/models');
  const d = await r.json();
  modelSel.innerHTML = '';
  for (const m of (d.data || [])) {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = `${m.id} (${m.size_mb ?? '?'} MB)`;
    if (m.active) opt.selected = true;
    modelSel.appendChild(opt);
  }
}

document.getElementById('swapBtn').onclick = async () => {
  statusEl.textContent = 'swapping...';
  await fetch('/v1/swap', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({model: modelSel.value})});
  await loadModels();
  await refresh();
};

function addMsg(role, text) {
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.textContent = text;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
  return div;
}

async function send() {
  const text = promptEl.value.trim();
  if (!text) return;
  promptEl.value = '';
  sendBtn.disabled = true;
  addMsg('user', text);
  history.push({role:'user', content:text});
  const bot = addMsg('assistant', '...');
  let acc = '';
  try {
    const resp = await fetch('/v1/chat/completions', {
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body: JSON.stringify({model: modelSel.value, messages: history, stream: true, max_tokens: 256}),
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    bot.textContent = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      const chunk = dec.decode(value, {stream:true});
      for (const line of chunk.split('\n')) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const j = JSON.parse(payload);
          const delta = j.choices?.[0]?.delta?.content || '';
          acc += delta;
          bot.textContent = acc;
          chatEl.scrollTop = chatEl.scrollHeight;
        } catch {}
      }
    }
    history.push({role:'assistant', content: acc});
  } catch (e) {
    bot.textContent = 'Error: ' + e;
  } finally {
    sendBtn.disabled = false;
    refresh();
  }
}

sendBtn.onclick = send;
promptEl.onkeydown = e => { if (e.key === 'Enter') send(); };
loadModels().then(refresh);
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def _worker_main(
    model_path: str,
    kv_dir: Optional[str] = None,
    embed_hef: Optional[str] = None,
    embed_tables: Optional[str] = None,
    embed_tokenizer: Optional[str] = None,
) -> None:
    """Isolated NPU Worker process communicating via JSON-lines on stdin/stdout."""
    dev = get_device()
    kv = KVCacheStore(disk_dir=Path(kv_dir) if kv_dir else None)
    engine: Optional[LLMEngine] = None
    embedder: Optional[NpuEmbedder] = None

    def send(obj: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    try:
        # Load non-GenAI infer models FIRST (creating them after GenAI fails on Hailo-10H USB)
        if embed_hef or dev.mock:
            if dev.mock:
                embedder = NpuEmbedder(embed_hef or "mock-embed.hef", device=dev)
            elif embed_tables and embed_tokenizer:
                embedder = NpuEmbedder(
                    embed_hef,
                    tables_npz=embed_tables,
                    tokenizer_json=embed_tokenizer,
                    device=dev,
                )
        if model_path:
            engine = LLMEngine(model_path, device=dev, kv_cache=kv)
        send({
            "event": "ready",
            "model": engine.model_name if engine else None,
            "embedder_ready": embedder is not None,
            "telemetry": dev.telemetry().to_dict(),
        })
    except Exception as e:  # noqa: BLE001
        send({"event": "error", "error": f"{type(e).__name__}: {e}"})
        os._exit(1)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:  # noqa: BLE001
            send({"event": "error", "error": "bad json"})
            continue

        cmd = req.get("cmd")
        if cmd == "shutdown":
            send({"event": "bye"})
            os._exit(0)
        elif cmd == "telemetry":
            send({
                "event": "telemetry",
                "active_model": engine.model_name if engine else None,
                "embedder_ready": embedder is not None,
                "telemetry": dev.telemetry().to_dict(),
                "kv_cache": kv.stats(),
                "last_stats": engine.last_stats if engine else {},
            })
        elif cmd == "embed":
            if embedder is None:
                send({"event": "error", "error": "no embedder configured (pass --embed-hef/--embed-tables/--embed-tokenizer)"})
                continue
            try:
                inputs = req.get("input", [])
                if isinstance(inputs, str):
                    inputs = [inputs]
                vecs = embedder.embed_async(inputs, depth=min(8, max(1, len(inputs))))
                send({"event": "embeddings", "data": [v.tolist() for v in vecs]})
            except Exception as e:  # noqa: BLE001
                send({"event": "error", "error": f"{type(e).__name__}: {e}"})
        elif cmd == "chat":
            if engine is None:
                send({"event": "error", "error": "no LLM model loaded"})
                continue
            try:
                if req.get("json_mode"):
                    last_user = str(req["messages"][-1].get("content", ""))
                    res = engine.generate_json(
                        last_user,
                        required_keys=req.get("required_keys"),
                        max_tokens=int(req.get("max_tokens", 192)),
                    )
                    content = json.dumps(res["data"], ensure_ascii=False) if res["data"] is not None else res["raw"]
                    send({"event": "chunk", "delta": content})
                    send({"event": "done", "stats": engine.last_stats, "json_result": res})
                else:
                    for chunk in engine.stream(
                        req["messages"],
                        max_tokens=int(req.get("max_tokens", 256)),
                        temperature=float(req.get("temperature", 0.2)),
                        prefix_messages=req.get("prefix_messages"),
                    ):
                        send({"event": "chunk", "delta": chunk})
                    send({"event": "done", "stats": engine.last_stats, "kv_cache": kv.stats()})
            except Exception as e:  # noqa: BLE001
                send({"event": "error", "error": f"{type(e).__name__}: {e}"})
        else:
            send({"event": "error", "error": f"unknown cmd: {cmd}"})
    os._exit(0)


class WorkerSupervisor:
    """Owns the single NPU Worker subprocess and handles clean os._exit respawn hot-swaps."""

    def __init__(
        self,
        initial_model: Optional[str] = None,
        kv_dir: Optional[str] = None,
        embed_hef: Optional[str] = None,
        embed_tables: Optional[str] = None,
        embed_tokenizer: Optional[str] = None,
        auto_recover: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self.kv_dir = kv_dir
        self.embed_hef = embed_hef
        self.embed_tables = embed_tables
        self.embed_tokenizer = embed_tokenizer
        self.auto_recover = auto_recover
        self.recover_count = 0
        self.active_model: Optional[str] = None
        self.active_path: Optional[str] = None
        self.embedder_ready = False
        self.models = self._discover_models()
        if initial_model:
            self.swap_model(initial_model)
        elif self.models:
            # Prefer a compact fast LLM if available
            preferred = next((m for m in self.models if "llama3.2-1b" in m["id"].lower()), self.models[0])
            self.swap_model(preferred["path"])
        elif is_mock():
            self.swap_model("mock-llm.hef")

    def _discover_models(self) -> list[dict[str, Any]]:
        dev = get_device()
        cat = dev.list_models()
        out = []
        for kind in ("llm", "vlm"):
            for item in cat.get(kind, []):
                out.append({"id": item["name"], "kind": kind, "path": str(ROOT / item["path"]), "size_mb": item["size_mb"]})
        if is_mock() and not out:
            out.append({"id": "mock-llm", "kind": "llm", "path": "mock-llm.hef", "size_mb": 0.0})
        return out

    def resolve_model_path(self, name_or_path: str) -> str:
        p = Path(name_or_path)
        if p.exists():
            return str(p.resolve())
        for m in self.models:
            if name_or_path in (m["id"], Path(m["path"]).name):
                return m["path"]
        return name_or_path

    def _stop_worker_unlocked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                self._proc.kill()
            except Exception:  # noqa: BLE001
                pass
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001
                    pass
        self._proc = None

    def swap_model(self, name_or_path: str) -> dict[str, Any]:
        with self._lock:
            target = self.resolve_model_path(name_or_path)
            self._stop_worker_unlocked()
            cmd = [sys.executable, "-m", "ugen300.server", "--worker", target]
            if self.kv_dir:
                cmd += ["--kv-dir", self.kv_dir]
            if self.embed_hef:
                cmd += ["--embed-hef", self.embed_hef]
            if self.embed_tables:
                cmd += ["--embed-tables", self.embed_tables]
            if self.embed_tokenizer:
                cmd += ["--embed-tokenizer", self.embed_tokenizer]
            env = os.environ.copy()
            env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
            )
            line = self._proc.stdout.readline() if self._proc.stdout else ""
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"Worker failed to start: {err[-400:]}")
            msg = json.loads(line)
            if msg.get("event") != "ready":
                raise RuntimeError(f"Worker init error: {msg}")
            self.active_model = msg.get("model")
            self.active_path = target
            self.embedder_ready = bool(msg.get("embedder_ready", False))
            return msg

    def embed(self, inputs: list[str] | str) -> list[list[float]]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                if self.auto_recover and self.active_path:
                    self.recover_count += 1
                    self._stop_worker_unlocked()
                    # Re-spawn outside lock avoided via inline start
                else:
                    raise RuntimeError("No active NPU worker")
            assert self._proc and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(json.dumps({"cmd": "embed", "input": inputs}) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError("worker exited unexpectedly during embed")
            msg = json.loads(line)
            if msg.get("event") != "embeddings":
                raise RuntimeError(msg.get("error", "embed failed"))
            return msg["data"]

    def _maybe_recover(self) -> bool:
        if not (self.auto_recover and self.active_path):
            return False
        self.recover_count += 1
        try:
            self.swap_model(self.active_path)
            return True
        except Exception:  # noqa: BLE001
            return False

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return {"active_model": None, "telemetry": {}, "kv_cache": {}, "last_stats": {}}
            assert self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(json.dumps({"cmd": "telemetry"}) + "\n")
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            return json.loads(line) if line else {"active_model": self.active_model}

    def chat_stream(self, req: dict[str, Any]) -> Iterator[dict[str, Any]]:
        requested = req.get("model")
        if requested:
            target = self.resolve_model_path(requested)
            if target != self.active_path and requested != self.active_model:
                self.swap_model(target)
        if self._proc is None or self._proc.poll() is not None:
            if not self._maybe_recover():
                yield {"event": "error", "error": "No active NPU worker"}
                return
        with self._lock:
            assert self._proc and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(json.dumps({"cmd": "chat", **req}) + "\n")
            self._proc.stdin.flush()
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    yield {"event": "error", "error": "worker exited unexpectedly"}
                    break
                msg = json.loads(line)
                yield msg
                if msg.get("event") in ("done", "error"):
                    break

    def shutdown(self) -> None:
        with self._lock:
            self._stop_worker_unlocked()


def create_server(
    host: str = "127.0.0.1",
    port: int = 8470,
    model: Optional[str] = None,
    kv_dir: Optional[str] = None,
    embed_hef: Optional[str] = None,
    embed_tables: Optional[str] = None,
    embed_tokenizer: Optional[str] = None,
) -> tuple[ThreadingHTTPServer, WorkerSupervisor]:
    sup = WorkerSupervisor(
        initial_model=model,
        kv_dir=kv_dir,
        embed_hef=embed_hef,
        embed_tables=embed_tables,
        embed_tokenizer=embed_tokenizer,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                self._send_json(200, {"ok": True, "active_model": sup.active_model, "mock": is_mock()})
            elif self.path == "/v1/telemetry":
                self._send_json(200, sup.telemetry())
            elif self.path == "/v1/kv/stats":
                self._send_json(200, sup.telemetry().get("kv_cache", {}))
            elif self.path == "/v1/models":
                data = [
                    {
                        "id": m["id"],
                        "object": "model",
                        "owned_by": "ugen300",
                        "size_mb": m["size_mb"],
                        "kind": m["kind"],
                        "active": m["id"] == sup.active_model,
                    }
                    for m in sup.models
                ]
                self._send_json(200, {"object": "list", "data": data})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_json()
            except Exception as e:  # noqa: BLE001
                self._send_json(400, {"error": f"invalid json: {e}"})
                return

            if self.path == "/v1/embeddings":
                try:
                    inputs = body.get("input", [])
                    if isinstance(inputs, str):
                        inputs = [inputs]
                    vecs = sup.embed(inputs)
                    data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]
                    self._send_json(200, {"object": "list", "model": body.get("model", "ugen300-embed"), "data": data})
                except Exception as e:  # noqa: BLE001
                    self._send_json(500, {"error": str(e)})
                return

            if self.path == "/v1/swap":
                try:
                    info = sup.swap_model(body["model"])
                    self._send_json(200, {"ok": True, **info})
                except Exception as e:  # noqa: BLE001
                    self._send_json(500, {"ok": False, "error": str(e)})
                return

            if self.path == "/v1/chat/completions":
                stream = bool(body.get("stream", False))
                rf = body.get("response_format") or {}
                json_mode = isinstance(rf, dict) and rf.get("type") == "json_object"
                req = {
                    "model": body.get("model"),
                    "messages": body.get("messages", []),
                    "max_tokens": int(body.get("max_tokens", 256)),
                    "temperature": float(body.get("temperature", 0.2)),
                    "prefix_messages": body.get("prefix_messages"),
                    "json_mode": json_mode,
                    "required_keys": rf.get("required_keys") if isinstance(rf, dict) else None,
                }
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                model_id = sup.active_model or body.get("model") or "ugen300"

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    for ev in sup.chat_stream(req):
                        if ev.get("event") == "chunk":
                            pkt = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {"content": ev["delta"]}, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(pkt, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        elif ev.get("event") == "done":
                            end_pkt = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            }
                            self.wfile.write(f"data: {json.dumps(end_pkt)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                            self.wfile.flush()
                        elif ev.get("event") == "error":
                            self.wfile.write(f"data: {json.dumps({'error': ev.get('error')})}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    return

                parts: list[str] = []
                stats: dict[str, Any] = {}
                err: Optional[str] = None
                for ev in sup.chat_stream(req):
                    if ev.get("event") == "chunk":
                        parts.append(ev["delta"])
                    elif ev.get("event") == "done":
                        stats = ev.get("stats", {})
                    elif ev.get("event") == "error":
                        err = ev.get("error")
                if err:
                    self._send_json(500, {"error": err})
                    return
                text = _clean_text("".join(parts))
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": sup.active_model or model_id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "ugen300_stats": stats,
                    },
                )
                return

            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer((host, port), Handler)
    return server, sup


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="UGen300 OpenAI-compatible server")
    ap.add_argument("--worker", help="internal worker mode with model HEF path")
    ap.add_argument("--kv-dir", help="optional disk directory for KV-cache snapshots")
    ap.add_argument("--embed-hef", help="optional NPU embedder HEF path")
    ap.add_argument("--embed-tables", help="optional static embedding tables .npz")
    ap.add_argument("--embed-tokenizer", help="optional HuggingFace tokenizer.json")
    ap.add_argument("--model", help="initial LLM HEF name or path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8470)
    a = ap.parse_args()

    if a.worker:
        _worker_main(
            a.worker,
            kv_dir=a.kv_dir,
            embed_hef=a.embed_hef,
            embed_tables=a.embed_tables,
            embed_tokenizer=a.embed_tokenizer,
        )
        return

    server, sup = create_server(
        host=a.host,
        port=a.port,
        model=a.model,
        kv_dir=a.kv_dir,
        embed_hef=a.embed_hef,
        embed_tables=a.embed_tables,
        embed_tokenizer=a.embed_tokenizer,
    )
    print(f"[ugen300] OpenAI API + Web UI listening on http://{a.host}:{a.port} (active={sup.active_model})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sup.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
