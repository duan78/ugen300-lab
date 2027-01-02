"""ugen300.server - Hardened OpenAI-compatible HTTP/SSE server & live Web UI.

Architecture: Supervisor (HTTP server) + 1 isolated NPU Worker subprocess.
  - Reader-thread IPC: worker stdout lines are consumed through a bounded queue with per-line
    timeouts, so a wedged generation can no longer block the whole server (watchdog kill + respawn).
  - SSE disconnect-safe IPC (drains/respawns worker on aborted stream, zero desync).
  - Unknown model names answer OpenAI-style 404 model_not_found WITHOUT killing the worker
    (previously a bad "model" field respawned the worker on a non-existent HEF).
  - Streaming deltas are scrubbed of stop/recovery markers (StopTokenFilter); responses carry
    OpenAI finish_reason + usage derived from on-device generation_status / context usage.
  - Non-blocking cached /v1/telemetry (never blocks behind 30s LLM generation).
  - Zero-PyTorch /v1/embeddings powered by NpuEmbedder async pipeline.
  - OpenAI /v1/chat/completions with ThinkSplitter reasoning_content, prefilled JSON mode,
    resident KV prefix caching (correctness-guarded), CORS, Content-Length cap, optional API key,
    and clean hot-swap via os._exit(0).
"""
from __future__ import annotations

import hmac
import json
import math
import os
import queue
import re
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

from . import ws
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from .device import ROOT, get_device, is_mock
from .embeddings import NpuEmbedder
from .ipc import ArenaFull, attach_arena, make_arena
from .llm import ContextLengthError, KVCacheStore, LLMEngine, StopTokenFilter, ThinkSplitter, _clean_text

MAX_REQUEST_BYTES = 16 * 1024 * 1024  # 16 MB safety cap

# generation watchdog: a healthy worker answers the first line after prefill and then one line
# per token; anything slower than these bounds means the worker/USB is wedged -> kill + respawn.
GEN_FIRST_LINE_TIMEOUT_S = float(os.environ.get("UGEN_FIRST_TOKEN_TIMEOUT_S", "300"))
GEN_LINE_STALL_TIMEOUT_S = float(os.environ.get("UGEN_LINE_STALL_TIMEOUT_S", "120"))

# 2.2 adaptive STT routing: window-by-window pipelining only pays off when NPU encode is the
# slow half (turbo HEF, long clips). On npu-ct2 Small (~88 ms/window encode) the per-window
# IPC dispatch dominates and a single batch encode + one CT2 decode is faster (25x vs 22x RT).
STT_PIPELINE_MIN_S = 10.0


def _estimate_audio_seconds(audio: bytes, filename: str) -> float:
    """Best-effort duration for the pipeline-vs-batch routing decision. Parses the WAV header
    when possible; otherwise assumes 16 kHz mono s16 PCM (10 s ~ 320 kB). Compressed inputs
    fall back to the byte heuristic, which only skews short clips toward the batch path."""
    if filename.lower().endswith(".wav") and len(audio) >= 44 \
            and audio[:4] == b"RIFF" and audio[8:12] == b"WAVE":
        try:
            pos = 12
            rate, channels, bits = 16000, 1, 16
            while pos + 8 <= len(audio):
                cid = audio[pos:pos + 4]
                csz = int.from_bytes(audio[pos + 4:pos + 8], "little")
                if cid == b"fmt " and pos + 24 <= len(audio):
                    channels = int.from_bytes(audio[pos + 10:pos + 12], "little")
                    rate = int.from_bytes(audio[pos + 12:pos + 16], "little")
                    bits = int.from_bytes(audio[pos + 22:pos + 24], "little")
                elif cid == b"data":
                    data_len = min(csz, len(audio) - pos - 8)
                    return data_len / max(1, rate * channels * max(1, bits // 8))
                pos += 8 + csz + (csz & 1)
        except Exception:  # noqa: BLE001
            pass
    return len(audio) / 32000.0


class ModelNotFoundError(ValueError):
    """Raised when a request names a model that is neither a known HEF nor an existing path."""


class SwapValidationError(ValueError):
    """8-C11: the swap target is not a loadable GenAI HEF (client error, param 'model')."""


class UnsupportedTaskError(ValueError):
    """8-C10: STT `task` is neither transcribe nor translate."""


def _int_arg(val: Any, name: str) -> int:
    """8-C03: an integer query field: absent/null -> 0, bool/float/garbage -> ValueError (400)."""
    if val is None or val == "":
        return 0
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"'{name}' must be an integer")
    return int(val)


class _BodyTooLarge(ValueError):
    """Request body above MAX_REQUEST_BYTES -> HTTP 413."""


class ClientGoneError(RuntimeError):
    """8-N01: the HTTP peer went away while a non-stream request was running; it was cancelled."""


_HOST_STT_BACKENDS = ("host", "faster-whisper", "fw")


def _status_name_of(exc: BaseException) -> Optional[str]:
    """Name the HailoRT status hidden in an exception: `status_code` attr or `HailoRTStatusException: N`."""
    sc = getattr(exc, "status_code", None)
    if not isinstance(sc, int):
        m = re.search(r"HailoRTStatusException: (\d+)", str(exc))
        sc = int(m.group(1)) if m else None
    if sc is None:
        return None
    try:
        from hailo_platform.pyhailort import _pyhailort

        return str(_pyhailort.get_status_message(sc))
    except Exception:  # noqa: BLE001
        return None


def _error_response(e: BaseException, param: Optional[str] = None) -> tuple[int, dict[str, Any]]:
    """7-C09/8-C11: ONE exception -> (HTTP status, OpenAI error body) mapping for every route."""
    msg = str(e)
    if isinstance(e, _BodyTooLarge):
        return 413, {"error": {"message": msg, "type": "invalid_request_error", "code": "request_too_large"}}
    named = _status_name_of(e)
    if named and named not in msg:
        msg = f"{msg} ({named})"  # B6-10: no raw status number reaches the client
    if isinstance(e, ModelNotFoundError):
        return 404, {"error": {"message": msg, "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}
    if isinstance(e, SwapValidationError):
        return 400, {"error": {"message": msg, "type": "invalid_request_error", "param": "model", "code": "invalid_swap_target"}}
    if isinstance(e, UnsupportedTaskError):
        return 400, {"error": {"message": msg, "type": "invalid_request_error", "param": "task", "code": "unsupported_task"}}
    if isinstance(e, ClientGoneError):
        return 499, {"error": {"message": "client closed request", "type": "client_closed_request"}}
    if isinstance(e, ContextLengthError) or "exceeds context window" in msg:
        return 400, {"error": {"message": msg, "type": "invalid_request_error", "param": param, "code": "context_length_exceeded"}}
    if isinstance(e, ValueError):
        return 400, {"error": {"message": msg, "type": "invalid_request_error", "param": param}}
    if isinstance(e, WorkerTimeout):
        return 504, {"error": {"message": msg, "type": "server_error", "code": "generation_timeout"}}
    if isinstance(e, RuntimeError) and ("no VLM resident" in msg or "no LLM resident" in msg or "wrong engine" in msg.lower()):
        return 409, {"error": {"message": msg, "type": "invalid_request_error", "code": "wrong_engine_resident"}}
    return 500, {"error": {"message": msg, "type": "server_error"}}


def _sse_error_body(msg: str) -> dict[str, Any]:
    """Error frame for an open SSE stream: classified by content (the HTTP status is already 200)."""
    m = str(msg or "")
    payload: dict[str, Any] = {"message": m, "type": "server_error"}
    if "exceeds context window" in m or "ContextLengthError" in m:
        payload["type"] = "invalid_request_error"
        payload["code"] = "context_length_exceeded"
    elif "does not exist" in m or "model_not_found" in m:
        payload["type"] = "invalid_request_error"
        payload["code"] = "model_not_found"
    elif "not a GenAI" in m or "Target must be" in m or "Speech2Text" in m:
        payload["type"] = "invalid_request_error"
        payload["code"] = "invalid_swap_target"
    return {"error": payload}


class WorkerTimeout(RuntimeError):
    """Raised when the NPU worker stops answering within the watchdog bounds."""


# R2 (PERF_PLAN): name the native exit codes a worker can die with, so a silent crash becomes a
# typed diagnosis in the error payload. Windows codes observed/possible on this stack.
_EXIT_CAUSES = {
    -1073740791: "0xC0000409 STATUS_STACK_BUFFER_OVERRUN (abort()/fail-fast — the known native "
                 "abort family: HailoRT abort, callback TypeError in a C++ wrapper)",
    -1073741819: "0xC0000005 ACCESS_VIOLATION (native segfault — DLL ordering or HailoRT bug)",
    -1073741795: "0xC000041D unhandled exception in a native callback",
    -2147483645: "0x80000003 native breakpoint",
    -6: "SIGABRT (Linux: native abort() — same family as the 0xC0000409 Windows abort)",
    -11: "SIGSEGV (Linux: native segfault)",
}


def _worker_exit_cause(proc, stderr_tail: Optional[list[str]] = None) -> str:
    rc = proc.poll() if proc is not None else None
    if rc is None or rc == 0:
        return "worker exited unexpectedly"
    cause = _EXIT_CAUSES.get(rc)
    tail = ""
    if stderr_tail:
        tail = "\n".join(stderr_tail[-12:])[-600:]
    else:
        try:
            tail = ("".join(proc.stderr or []) if hasattr(proc.stderr, "__iter__") and not isinstance(proc.stderr, str) else "")[-300:]
        except Exception:  # noqa: BLE001 — diagnostics only
            pass
    msg = f"worker died with exit code {rc}"
    if cause:
        msg += f" — {cause}"
    if tail.strip():
        msg += f" | stderr tail: {tail.strip()}"
    return msg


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
  .badge.err { color:#e74c3c; }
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
    <div style="font-weight:600;margin-bottom:8px">Active LLM Model</div>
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
    <div class="stat"><span>Auto-Recoveries</span><span id="recTxt">0</span></div>
    <hr style="border:none;border-top:1px solid var(--bd);margin:14px 0"/>
    <div style="font-weight:600;margin-bottom:6px">Options</div>
    <label style="display:flex;align-items:center;gap:6px;font-size:13px;cursor:pointer;margin-bottom:8px">
      <input type="checkbox" id="thinkChk" style="width:auto" /> Enable &lt;think&gt; reasoning
    </label>
    <div style="font-size:12px;color:var(--mut);margin-bottom:4px">NNC Clock (MHz)</div>
    <div class="row">
      <select id="clockSel"><option value="300">300</option><option value="450">450</option><option value="600" selected>600</option></select>
      <button id="clockBtn">Set</button>
    </div>
    <div style="font-size:12px;color:var(--mut);margin:10px 0 4px">API Key (optional)</div>
    <input type="password" id="apiKeyInput" placeholder="Bearer token (stored locally)" style="font-size:12px;padding:6px" />
    <div style="font-size:12px;color:var(--mut);margin:10px 0 4px">Image (VLM / Vision)</div>
    <input type="file" id="imgInput" accept="image/*" style="font-size:12px;padding:4px" />
    <div id="imgPreview" style="font-size:11px;color:var(--mut);margin-top:4px"></div>
  </section>
  <section class="card">
    <div id="chat"></div>
    <div class="row">
      <input id="prompt" placeholder="Ask the Hailo-10H NPU..." />
      <button id="sendBtn">Send</button>
      <button id="stopBtn" disabled style="background:#7f1d1d">Stop</button>
    </div>
  </section>
</main>
<script>
const statusEl = document.getElementById('status');
const chatEl = document.getElementById('chat');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('sendBtn');
const stopBtn = document.getElementById('stopBtn');
const modelSel = document.getElementById('modelSel');
const thinkChk = document.getElementById('thinkChk');
const apiKeyInput = document.getElementById('apiKeyInput');
if (apiKeyInput) {
  apiKeyInput.value = localStorage.getItem('ugen300_api_key') || '';
  apiKeyInput.onchange = () => localStorage.setItem('ugen300_api_key', apiKeyInput.value.trim());
}
function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  const k = (localStorage.getItem('ugen300_api_key') || '').trim();
  if (k) h['Authorization'] = `Bearer ${k}`;
  return h;
}
const imgInput = document.getElementById('imgInput');
const imgPreview = document.getElementById('imgPreview');
const history = [];
let pendingImgB64 = null;
imgInput.onchange = () => {
  const f = imgInput.files?.[0];
  if (!f) { pendingImgB64 = null; imgPreview.textContent = ''; return; }
  const r = new FileReader();
  r.onload = () => { pendingImgB64 = r.result; imgPreview.textContent = `Attached: ${f.name}`; };
  r.readAsDataURL(f);
};
document.getElementById('clockBtn').onclick = async () => {
  const mhz = parseInt(document.getElementById('clockSel').value, 10);
  await fetch('/v1/clock', {method:'POST', headers:authHeaders({'Content-Type':'application/json'}), body:JSON.stringify({mhz})});
  refresh();
};

async function refresh() {
  try {
    const [r, hr] = await Promise.all([
      fetch('/v1/telemetry', {headers: authHeaders()}),
      fetch('/health'),
    ]);
    const d = await r.json();
    const h = await hr.json().catch(() => ({}));
    if (h.worker_alive === false || hr.status === 503) {
      statusEl.textContent = 'worker stopped';
      statusEl.className = 'badge err';
    } else {
      const stateTag = d.busy ? 'streaming · live telemetry' : 'ready';
      statusEl.textContent = d.active_model ? `${stateTag} · ${d.active_model}` : 'idle';
      statusEl.className = 'badge ok';
    }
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
    document.getElementById('recTxt').textContent = d.recover_count ?? 0;
  } catch (e) {
    statusEl.textContent = 'offline';
    statusEl.className = 'badge';
  }
}

async function loadModels() {
  const r = await fetch('/v1/models', {headers: authHeaders()});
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
  await fetch('/v1/swap', {method:'POST', headers:authHeaders({'Content-Type':'application/json'}), body:JSON.stringify({model: modelSel.value})});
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
  stopBtn.disabled = false;
  addMsg('user', pendingImgB64 ? `[image] ${text}` : text);
  if (pendingImgB64) {
    history.push({role:'user', content:[{type:'text', text},{type:'image_url', image_url:{url:pendingImgB64}}]});
    pendingImgB64 = null; imgInput.value = ''; imgPreview.textContent = '';
  } else {
    history.push({role:'user', content:text});
  }
  const bot = addMsg('assistant', '...');
  let reasonEl = null;
  let reasonAcc = '';
  let acc = '';
  try {
    const resp = await fetch('/v1/chat/completions', {
      method:'POST',
      headers:authHeaders({'Content-Type':'application/json'}),
      body: JSON.stringify({model: modelSel.value, messages: history, stream: true, max_tokens: 256, enable_thinking: thinkChk.checked}),
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    bot.textContent = '';
    let buf = '';                       // TCP reads can split an SSE line: buffer partial lines
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream:true});
      const lines = buf.split('\n');
      buf = lines.pop();                // keep the trailing partial line for the next read
      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const j = JSON.parse(payload);
          if (j.error) { bot.textContent = 'Error: ' + (j.error.message || JSON.stringify(j.error)); continue; }
          const rdelta = j.choices?.[0]?.delta?.reasoning_content || '';
          if (rdelta) {
            if (!reasonEl) {
              reasonEl = document.createElement('details');
              reasonEl.style.cssText = 'margin-bottom:6px;font-size:12px;color:#8b93a7';
              const s = document.createElement('summary'); s.textContent = 'Thinking...';
              const p = document.createElement('div'); p.className = 'rbody'; p.style.whiteSpace = 'pre-wrap';
              reasonEl.appendChild(s); reasonEl.appendChild(p);
              bot.parentNode.insertBefore(reasonEl, bot);
            }
            reasonAcc += rdelta;
            reasonEl.querySelector('.rbody').textContent = reasonAcc;
          }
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
    stopBtn.disabled = true;
    refresh();
  }
}

stopBtn.onclick = () => fetch('/v1/abort', {method:'POST', headers: authHeaders()}).catch(() => {});
sendBtn.onclick = send;
promptEl.onkeydown = e => { if (e.key === 'Enter') send(); };
loadModels().then(refresh);
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def _parse_multipart(body: bytes, content_type: str) -> dict[str, tuple[Optional[str], bytes]]:
    """Minimal multipart/form-data parser: {field: (filename|None, bytes)}."""
    import re

    m = re.search(r'boundary="?([^";]+)"?', content_type)
    if not m:
        raise ValueError("multipart body without boundary")
    delim = b"--" + m.group(1).encode("utf-8")
    fields: dict[str, tuple[Optional[str], bytes]] = {}
    for part in body.split(delim):
        # R-08: strip only the exact single multipart CRLF delimiter around each part
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        if not part or part == b"--" or part == b"--\r\n":
            continue
        header_blob, _, payload = part.partition(b"\r\n\r\n")
        if not _:
            continue
        disp = ""
        for line in header_blob.decode("utf-8", errors="replace").split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                disp = line
                break
        name_m = re.search(r'name="([^"]*)"', disp)
        file_m = re.search(r'filename="([^"]*)"', disp)
        if name_m:
            fields[name_m.group(1)] = (file_m.group(1) if file_m else None, payload)
    return fields


_UINT32_MAX = 4294967295
_MAX_TOKENS_LIMIT = 65536
_ROLES = {"system", "user", "assistant", "tool", "function", "developer"}


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _finite(val: Any) -> bool:
    # 8-R04: math.isfinite() raises OverflowError on JSON ints with > 308 digits; an int is always finite
    return isinstance(val, int) or (isinstance(val, float) and math.isfinite(val))


def validate_chat_body(body: Any) -> Optional[tuple[str, str]]:
    """Validate OpenAI /v1/chat/completions parameters (6-C03 / 7-C08 / 8-C03).

    `null` means "not provided" for every optional field (OpenAI SDKs send it), integer fields must
    be real ints inside the C++ uint32 range, a zero penalty is accepted (= disabled) and fields
    this server does not implement (`n`, `logprobs`, `tool_choice` other than auto/none, unknown
    response_format types) are rejected with 400 instead of being ignored in silence.
    Returns (message, param) or None."""
    import math

    if not isinstance(body, dict):
        return ("Request body must be a JSON object", "body")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) == 0:
        return ("'messages' must be a non-empty list of objects", "messages")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            return ("Each entry in 'messages' must be an object", "messages")
        role = m.get("role")
        if not isinstance(role, str) or role not in _ROLES:
            return (f"messages[{i}].role must be one of {sorted(_ROLES)}", "messages")
        content = m.get("content")
        if content is not None and not isinstance(content, (str, list)):
            return (f"messages[{i}].content must be a string, an array of parts or null", "messages")
    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list) or not tools:
            return ("'tools' must be a non-empty list of objects", "tools")
        for i, t in enumerate(tools):
            fn = t.get("function") if isinstance(t, dict) else None
            if not isinstance(t, dict) or t.get("type", "function") != "function" or not isinstance(fn, dict)                     or not isinstance(fn.get("name"), str) or not fn["name"]:
                return (f"tools[{i}] must be {{'type': 'function', 'function': {{'name': ...}}}}", "tools")
            params = fn.get("parameters")
            if params is not None and not isinstance(params, dict):
                return (f"tools[{i}].function.parameters must be an object (JSON schema)", "tools")
    tc = body.get("tool_choice")
    if tc is not None and tc not in ("auto", "none"):
        return ("'tool_choice' supports only 'auto' or 'none' on this server", "tool_choice")
    if "stream" in body and body["stream"] is not None and not isinstance(body["stream"], bool):
        return ("'stream' must be a boolean", "stream")
    so = body.get("stream_options")
    if so is not None and not isinstance(so, dict):
        return ("'stream_options' must be an object", "stream_options")
    for key in ("max_tokens", "max_completion_tokens"):
        val = body.get(key)
        if val is not None and (not _is_int(val) or not (1 <= val <= _MAX_TOKENS_LIMIT)):
            return (f"'{key}' must be an integer in [1, {_MAX_TOKENS_LIMIT}]", key)
    val = body.get("temperature")
    if val is not None and (not _is_num(val) or not _finite(val) or not (0.0 <= float(val) <= 2.0)):
        return ("'temperature' must be a number between 0.0 and 2.0", "temperature")
    val = body.get("top_p")
    if val is not None and (not _is_num(val) or not _finite(val) or not (0.0 < float(val) <= 1.0)):
        return ("'top_p' must be a number in (0.0, 1.0]", "top_p")
    val = body.get("top_k")
    if val is not None and (not _is_int(val) or not (1 <= val <= 200000)):
        return ("'top_k' must be an integer in [1, 200000]", "top_k")
    for pen in ("frequency_penalty", "presence_penalty"):
        val = body.get(pen)
        if val is not None and (not _is_num(val) or not _finite(val) or not (-2.0 <= float(val) <= 2.0)):
            return (f"'{pen}' must be a number between -2.0 and 2.0", pen)
    val = body.get("seed")
    if val is not None and (not _is_int(val) or not (0 <= val <= _UINT32_MAX)):
        return (f"'seed' must be an integer in [0, {_UINT32_MAX}]", "seed")
    val = body.get("n")
    if val is not None and (not _is_int(val) or val != 1):
        return ("'n' must be 1 (multiple choices are not supported)", "n")
    val = body.get("logprobs")
    if val:
        return ("'logprobs' is not supported", "logprobs")
    rf = body.get("response_format")
    if rf is not None:
        if not isinstance(rf, dict) or rf.get("type", "text") not in ("text", "json_object", "json_schema"):
            return ("'response_format.type' must be 'text', 'json_object' or 'json_schema'", "response_format")
        if rf.get("type") == "json_schema":
            js = rf.get("json_schema")
            if not isinstance(js, dict) or not isinstance(js.get("schema", {}), dict):
                return ("'response_format.json_schema' must be an object with a 'schema'", "response_format")
    pm = body.get("prefix_messages")
    if pm is not None and (not isinstance(pm, list) or not all(isinstance(m, dict) for m in pm)):
        return ("'prefix_messages' must be a list of message objects", "prefix_messages")
    for owner, obj in (("required_keys", body), ("response_format.required_keys", body.get("response_format") if isinstance(body.get("response_format"), dict) else {})):
        rk = obj.get("required_keys")
        if rk is not None and (not isinstance(rk, list) or not all(isinstance(k, str) for k in rk)):
            return (f"'{owner}' must be a list of strings", "required_keys")
    et = body.get("enable_thinking")
    if et is not None and not isinstance(et, bool) and et not in ("yes", "no", "true", "false", "auto"):
        return ("'enable_thinking' must be a boolean", "enable_thinking")
    stop = body.get("stop")
    if stop is not None:
        if isinstance(stop, str):
            pass
        elif isinstance(stop, list) and 0 < len(stop) <= 4 and all(isinstance(s, str) for s in stop):
            pass
        else:
            return ("'stop' must be a string or a list of at most 4 strings", "stop")
    return None


def _is_hailo_fatal(e: BaseException) -> bool:
    """True for HailoRT exceptions that leave the device/engine unusable (S-18 / 6-C02 / 7-C05).

    Fail-closed on numeric status_code: only explicitly client-triggerable/non-fatal codes
    return False; unknown/hardware/driver status codes kill the worker so it respawns cleanly.
    Generic HailoRTException with NO status_code (Python/C++ validation) is never fatal.
    """
    sc = getattr(e, "status_code", None)
    if not isinstance(sc, int) and e.args and isinstance(e.args[0], int) and type(e).__name__.startswith("Hailo"):
        sc = e.args[0]  # 8-C12: raw HailoRTStatusException carries the code in args[0] only
    if isinstance(sc, int):
        # 8-C12: the former list left zombie codes non-fatal: 4 NOT_IMPLEMENTED, 69/70/72
        # *_NOT_ACTIVATED (model deactivated under us), 73 DEVICE_IN_USE, 83/84 (auto-destruct /
        # firmware), and 6 INVALID_OPERATION which kills the LLM object (llm_concurrent_generate.json).
        from .device import HAILO_RESPAWN_CODES

        if sc in HAILO_RESPAWN_CODES:
            return True
        non_fatal = {
            2, 7, 9, 10, 26, 41, 61, 63, 65,
            75, 76, 78, 79, 80, 82, 91, 92, 93, 94, 95,
        }
        return sc not in non_fatal
    n = type(e).__name__
    if n in (
        "HailoRTInvalidArgumentException",
        "HailoRTNotFoundException",
        "HailoRTInvalidHEFException",
        "HailoRTHEFNotCompatibleWithDevice",
        "HailoRTInvalidOperationException",
        "HailoRTTimeout",
        "HailoRTException",
    ):
        return False
    return n.startswith("Hailo") or "hailo" in type(e).__module__.lower()




_TASK_DEFAULT_HEF = {
    "detect": "yolov8n",
    "pose": "yolov8s_pose",
    "face": "scrfd_10g",
    "segment": "yolo26s_sem",
    "instance_seg": "yolo26s_seg",
    "depth": "depth_anything_v2_vits",
    "restore": "zero_dce",
    "upscale": "spanf_x4",
    "clip_embed": "siglip2_b_32_256_image_encoder",
    "hand": "hand_landmark_lite",
}

_RESTORE_PRESETS = {
    "denoise": "dncnn_color_blind",
    "lowlight": "zero_dce",
    "lowlight_pp": "zero_dce_pp",
    "upscale_x2": "real_esrgan_x2",
    "upscale_x4": "spanf_x4",
}

_VISION_TASKS_CATALOG = [
    {"task": "detect", "default_hef": "yolov8n", "description": "Object detection with on-chip NMS (COCO-80)"},
    {"task": "pose", "default_hef": "yolov8s_pose", "description": "17-keypoint human pose estimation"},
    {"task": "face", "default_hef": "scrfd_10g", "description": "Face detection + optional batched ArcFace embeddings"},
    {"task": "segment", "default_hef": "yolo26s_sem", "description": "Semantic segmentation mask (zero-dequant argmax)"},
    {"task": "instance_seg", "default_hef": "yolo26s_seg", "description": "Instance segmentation with masks"},
    {"task": "depth", "default_hef": "depth_anything_v2_vits", "description": "Monocular depth estimation (affine-invariant norm)"},
    {"task": "ocr", "default_hef": "paddle_ocr_v6", "description": "DB text detection + CTC recognition (v6 preferred)"},
    {"task": "restore", "default_hef": "zero_dce", "description": "Image enhancement/denoising (presets: denoise, lowlight, lowlight_pp)"},
    {"task": "upscale", "default_hef": "spanf_x4", "description": "Super-resolution with async8 tile_blend (presets: upscale_x2, upscale_x4)"},
    {"task": "clip_embed", "default_hef": "siglip2_b_32_256_image_encoder", "description": "768-D L2-normalized image embedding"},
    {"task": "hand", "default_hef": "hand_landmark_lite", "description": "21-keypoint hand landmark tracking"},
]


def _find_ocr_dict() -> str:
    """PaddleOCR charset (checks bundled path first, then repos/ugen300-demos/Traffic)."""
    for p in (
        ROOT / "ugen300" / "data" / "ppocrv5_dict.txt",
        ROOT / "custom_models" / "embed_tables" / "ppocrv5_dict.txt",
        ROOT / "repos" / "ugen300-demos" / "Traffic" / "ppocrv5_dict.txt",
    ):
        if p.exists():
            return str(p)
    raise FileNotFoundError("ppocrv5_dict.txt not found (checked ugen300/data, custom_models/embed_tables, repos/ugen300-demos/Traffic)")


def _encode_png_b64(arr) -> str:
    import base64

    import cv2
    import numpy as np

    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", a)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _encode_image_b64(arr, fmt: str = "png") -> str:
    """3.4: PNG by default; 'jpeg'/'webp' cut the 2048x2048 base64 payload when PNG encoding
    or transfer dominates the upscale pipeline (cv2 lossy, quality 95)."""
    import base64

    import cv2
    import numpy as np

    a = np.asarray(arr)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.ndim == 3 and a.shape[2] == 3:
        a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)  # PIL decodes RGB; cv2.imencode expects BGR
    fmt = str(fmt or "png").lower()
    ext, params = ".png", []
    if fmt in ("jpeg", "jpg"):
        ext, params = ".jpeg", [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    elif fmt == "webp":
        ext, params = ".webp", [int(cv2.IMWRITE_WEBP_QUALITY), 95]
    ok, buf = cv2.imencode(ext, a, params)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _dequant_outputs(eng, outs: dict) -> dict:
    """Dequantize native outputs with the engine's per-output (scale, zp) — zero double-copy (O2)."""
    if hasattr(eng, "dequantize_outputs"):
        return eng.dequantize_outputs(outs)
    import numpy as np

    from .vision import dequantize

    res = {}
    for nm, arr in outs.items():
        a = np.asarray(arr)
        if a.dtype == object:
            continue
        qp = getattr(eng, "output_quant", {}).get(nm)
        if qp is not None and a.dtype != np.float32:
            a = dequantize(a, qp[0], qp[1])
        res[nm] = a if a.dtype == np.float32 else a.astype(np.float32)
    return res


def _letterbox_params(canvas_hw, img_hw):
    """(scale, nw, nh, pl, pt) of the centered letterbox VisionEngine applies."""
    ih, iw = img_hw
    th, tw = canvas_hw
    scale = min(tw / iw, th / ih)
    nh, nw = int(round(ih * scale)), int(round(iw * scale))
    pl, pt = (tw - nw) // 2, (th - nh) // 2
    return scale, nw, nh, pl, pt


def _remap_box(b, pl, pt, iw, nw, ih, nh):
    x1, y1, x2, y2 = b
    return [round(max(0, x1 - pl) * iw / max(1, nw), 1),
            round(max(0, y1 - pt) * ih / max(1, nh), 1),
            round(max(0, x2 - pl) * iw / max(1, nw), 1),
            round(max(0, y2 - pt) * ih / max(1, nh), 1)]


def _vision_task_impl(req: dict, dev, vision_engines: dict,
                      img_raw: Optional[bytes] = None,
                      img_arr: Optional["np.ndarray"] = None) -> dict:
    """V1: task=detect|pose|face|segment|depth|restore|ocr|hand on the NPU worker.

    All engines are non-GenAI InferModels and coexist with the resident LLM; they are
    created lazily and cached per HEF stem. Returns the event payload (without 'event').
    Z2: img_arr (RGB uint8, decoded by the SUPERVISOR) skips PIL entirely in this process.
    """
    import numpy as np

    from .postprocess import (decode_hand_landmark, decode_scrfd, decode_yolo_nms,
                              decode_yolov8_pose, load_ocr_dict, ocr_ctc_decode, ocr_db_boxes,
                              semantic_argmax)
    from .vision import VisionEngine

    task = str(req.get("task") or "detect").lower()
    preset = str(req.get("preset") or "").lower()
    default_stem = _RESTORE_PRESETS.get(preset) or _TASK_DEFAULT_HEF.get(task, "yolov8n")
    hef_stem = str(req.get("hef") or default_stem)
    score_thresh = float(req.get("score_thresh", 0.25))

    # P10: low-latency scheduler priority for interactive tasks vs background tiled tasks
    def _task_priority(t: str) -> Optional[int]:
        if dev.mock:
            return None
        try:
            from hailo_platform import HailoSchedulingAlgorithm  # noqa: F401
        except Exception:  # noqa: BLE001
            return None
        if t in ("detect", "pose", "face", "hand", "clip_embed"):
            return 24  # interactive
        if t in ("upscale", "restore", "ocr"):
            return 12  # heavy / tiled
        return 16

    def get_engine(stem: str, native: bool, pool: int = 4):
        key = f"{stem}:native={int(native)}"
        eng = vision_engines.get(key)
        if eng is None:
            # R-07: guard USB context-switch table against unbounded vision engine accumulation
            max_ve = int(os.environ.get("UGEN_MAX_VISION_ENGINES", "16"))
            if not dev.mock and max_ve > 0 and len(vision_engines) >= max_ve:
                raise RuntimeError(
                    f"too many vision models resident ({len(vision_engines)}/{max_ve}); "
                    "POST /v1/swap to reset the worker context table"
                )
            cand = stem if dev.mock else _find_vision_hef(stem)
            eng = VisionEngine(
                cand,
                device=dev,
                pool_size=pool,
                native_output=native,
                scheduler_priority=_task_priority(task),
            )
            vision_engines[key] = eng
        return eng

    if dev.mock:
        img = img_arr if img_arr is not None else (_decode_image_raw(img_raw) if img_raw is not None else _decode_image_b64(req.get("image_b64", "")))
        ih, iw = img.shape[0], img.shape[1]
        base = {"task": task, "hef": hef_stem, "mock": True}
        if task == "pose":
            k = [[float(i * 10), float(20 + (i % 5) * 10), 0.9] for i in range(17)]
            base["persons"] = [{"label": "person", "score": 0.9, "bbox": [10, 10, 100, 200],
                                "keypoints": k}]
        elif task == "face":
            base["faces"] = [{"label": "face", "score": 0.9, "bbox": [10, 10, 60, 60],
                              "kps": [[20, 30], [40, 30], [30, 40], [25, 50], [35, 50]]}]
            if req.get("embed"):
                base["faces"][0]["embedding"] = [0.5] * 8
        elif task == "depth":
            base["depth_png_b64"] = "bW9jaw=="
            base["depth_range"] = [0.0, 1.0]
        elif task == "restore":
            base["image_b64"] = "bW9jaw=="
            base["model"] = hef_stem
            base["out_format"] = str(req.get("out_format") or "png").lower()
            base["stages"] = {"prep_ms": 0.0, "infer_ms": 0.0, "encode_ms": 0.0}
        elif task == "upscale":
            base["image_b64"] = "bW9jaw=="
            base["model"] = hef_stem
            base["output_hw"] = [2048, 2048]
            base["out_format"] = str(req.get("out_format") or "png").lower()
            base["stages"] = {"prep_ms": 0.0, "infer_ms": 0.0, "encode_ms": 0.0}
        elif task == "clip_embed":
            base["model"] = hef_stem
            base["dim"] = 768
            base["embedding"] = [0.0] * 768
        elif task in ("segment", "instance_seg"):
            base["classes"] = [0, 1]
            base["histogram"] = {"0": 10, "1": 20}
            base["mask_png_b64"] = "bW9jaw=="
            base["instances"] = []
        elif task == "ocr":
            base["text_regions"] = [{"box": [1, 2, 50, 20], "text": "mock-ocr", "conf": 0.9}]
            base["text"] = "mock-ocr"
        elif task == "hand":
            base["hands"] = [{"label": "hand", "score": 1.0, "bbox": [0, 0, 40, 40],
                              "keypoints": [[float(i), 1.0, 0.5] for i in range(21)]}]
        else:
            base["detections"] = []
        return base

    img = img_arr if img_arr is not None else (_decode_image_raw(img_raw) if img_raw is not None else _decode_image_b64(req.get("image_b64", "")))
    ih, iw = img.shape[0], img.shape[1]

    if task == "ocr":
        import cv2

        # X4: prefer paddle_ocr_v6_small_recognition when present on disk (falls back to v5)
        rec_stem = "paddle_ocr_v5_mobile_recognition"
        try:
            _find_vision_hef("paddle_ocr_v6_small_recognition")
            rec_stem = "paddle_ocr_v6_small_recognition"
        except FileNotFoundError:
            pass
        rec = get_engine(rec_stem, native=True, pool=16)
        rec_in_shape = tuple(int(d) for d in rec.input_shapes.get(rec.input_names[0], (48, 320, 3)))
        charset = load_ocr_dict(_find_ocr_dict())

        def _iou(a, b):
            ax1, ay1, ax2, ay2 = a["box"]
            bx1, by1, bx2, by2 = b["box"]
            ix = max(0, min(ax2, bx2) - max(ax1, bx1))
            iy = max(0, min(ay2, by2) - max(ay1, by1))
            inter = ix * iy
            ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
            return inter / ua if ua > 0 else 0.0

        det_mode = str(req.get("ocr_det") or "full").lower()
        try:
            det_full = _find_vision_hef("paddle_ocr_v6_small_detection") if det_mode != "tiled" else None
        except FileNotFoundError:
            det_full = None

        if det_full is not None:
            # perf: ONE detection pass at the native 544x960 canvas (v6_small) instead of the
            # 10-tile grid - measured 26.2 ms det on the invoice (vs the tiled v5 pass), same
            # letterboxed canvas as the zoo model, boxes remapped through the letterbox params
            det = get_engine("paddle_ocr_v6_small_detection", native=True, pool=8)
            prep = det.prepare_image(img).copy()
            dout = det.infer(prep)
            prob = np.asarray(dout[det.output_names[0]]).reshape(
                prep.shape[0], prep.shape[1]).astype(np.float32) / 255.0
            scale, nw, nh, pl, pt = _letterbox_params((prep.shape[0], prep.shape[1]), (ih, iw))
            crop_meta: list[tuple[list[int], np.ndarray]] = []
            for x1, y1, x2, y2, _s in sorted(
                ocr_db_boxes(prob, thresh=0.25, box_thresh=0.35, unclip=2.0),
                key=lambda b: (round(b[1] / 20), b[0]),
            ):
                # letterboxed det canvas (nw,nh) -> original image coords (detect remap contract)
                gx1, gy1, gx2, gy2 = _remap_box([x1, y1, x2, y2], pl, pt, iw, nw, ih, nh)
                crop = img[max(0, int(gy1)):int(gy2), max(0, int(gx1)):int(gx2)]
                if crop.size == 0:
                    continue
                rh, rw = crop.shape[0], crop.shape[1]
                if min(rh, rw) < 6:
                    continue
                nww = min(320, max(8, int(rw * 48 / max(1, rh))))
                rs = cv2.resize(crop, (nww, 48))
                canvas = np.full((48, 320, 3), 255, np.uint8)
                canvas[:, :nww] = rs
                # P12: skip redundant letterbox + copy when canvas matches rec input shape
                rec_inp = canvas if canvas.shape == rec_in_shape else rec.prepare_image(canvas).copy()
                crop_meta.append(([int(gx1), int(gy1), int(gx2), int(gy2)], rec_inp))
            regions = []
            if crop_meta:
                rec_outs = rec.infer_batch_async([c for _, c in crop_meta], depth=min(16, len(crop_meta)))
                rec_nm = rec.output_names[0]
                rec_qp = getattr(rec, "output_quant", {}).get(rec_nm)
                for (box, _), rout in zip(crop_meta, rec_outs):
                    logits = np.asarray(rout[rec_nm]).reshape(-1, 18385)
                    text, conf = ocr_ctc_decode(logits, charset, quant=rec_qp)
                    if not text:
                        continue
                    r = {"box": box, "text": text, "conf": round(conf, 3)}
                    dup = next((k for k, q in enumerate(regions) if _iou(r, q) > 0.5), None)
                    if dup is None:
                        regions.append(r)
                    elif r["conf"] > regions[dup]["conf"]:
                        regions[dup] = r
            regions.sort(key=lambda r: (round(r["box"][1] / 20), r["box"][0]))
            return {"task": "ocr", "hef": "paddle_ocr_v6", "ocr_det": "full",
                    "text_regions": regions, "text": " ".join(r["text"] for r in regions)}

        det = get_engine("paddle_ocr_v5_mobile_detection", native=True, pool=8)
        # argmax of an affine-quantized tensor equals the float argmax, so native UINT8
        # logits decode identically while moving 4x fewer bytes over USB!

        # full image first (big text), then a 3x3 grid of overlapping tiles so small
        # document text keeps ~3x more resolution on the det canvas
        tiles = [(img, 0, 0)]
        th_, tw_ = ih // 3, iw // 3
        ov_y, ov_x = int(th_ * 0.2), int(tw_ * 0.2)
        for ty in range(3):
            for tx in range(3):
                y0 = max(0, min(ih - 1, ty * th_ - (ov_y if ty else 0)))
                x0 = max(0, min(iw - 1, tx * tw_ - (ov_x if tx else 0)))
                y1 = min(ih, y0 + th_ + ov_y)
                x1 = min(iw, x0 + tw_ + ov_x)
                t_arr = img[y0:y1, x0:x1]
                if t_arr.size > 0:
                    tiles.append((t_arr, x0, y0))

        # Pass 1: batched async detection across all tiles (.copy() because prepare_image reuses _canvas)
        det_preps = [det.prepare_image(t_arr).copy() for t_arr, _, _ in tiles]
        det_outs = det.infer_batch_async(det_preps, depth=min(8, len(det_preps)))

        # Collect all crops across all tiles for Pass 2
        crop_meta: list[tuple[list[int], np.ndarray]] = []
        for (tile, ox, oy), tprep, dout in zip(tiles, det_preps, det_outs):
            prob = np.asarray(dout[det.output_names[0]]).reshape(
                tprep.shape[0], tprep.shape[1]).astype(np.float32) / 255.0
            t_h, t_w = tile.shape[0], tile.shape[1]
            sx, sy = t_w / prob.shape[1], t_h / prob.shape[0]
            for x1, y1, x2, y2, _s in sorted(
                ocr_db_boxes(prob, thresh=0.25, box_thresh=0.35, unclip=2.0),
                key=lambda b: (round(b[1] / 20), b[0]),
            ):
                gx1, gy1 = int(x1 * sx) + ox, int(y1 * sy) + oy
                gx2, gy2 = int(x2 * sx) + ox, int(y2 * sy) + oy
                crop = tile[max(0, int(y1 * sy)):int(y2 * sy), max(0, int(x1 * sx)):int(x2 * sx)]
                if crop.size == 0:
                    continue
                rh, rw = crop.shape[0], crop.shape[1]
                if min(rh, rw) < 6:
                    continue
                nw = min(320, max(8, int(rw * 48 / max(1, rh))))
                rs = cv2.resize(crop, (nw, 48))
                canvas = np.full((48, 320, 3), 255, np.uint8)
                canvas[:, :nw] = rs
                crop_meta.append(([gx1, gy1, gx2, gy2], rec.prepare_image(canvas).copy()))

        # Pass 2: batched async recognition in native UINT8
        regions = []
        if crop_meta:
            rec_outs = rec.infer_batch_async([c for _, c in crop_meta], depth=min(16, len(crop_meta)))
            rec_nm = rec.output_names[0]
            rec_qp = getattr(rec, "output_quant", {}).get(rec_nm)
            for (box, _), rout in zip(crop_meta, rec_outs):
                logits = np.asarray(rout[rec_nm]).reshape(-1, 18385)
                text, conf = ocr_ctc_decode(logits, charset, quant=rec_qp)
                if not text:
                    continue
                r = {"box": box, "text": text, "conf": round(conf, 3)}
                dup = next((k for k, q in enumerate(regions) if _iou(r, q) > 0.5), None)
                if dup is None:
                    regions.append(r)
                elif r["conf"] > regions[dup]["conf"]:
                    regions[dup] = r
        regions.sort(key=lambda r: (round(r["box"][1] / 20), r["box"][0]))
        return {"task": "ocr", "hef": "paddle_ocr_v5", "text_regions": regions,
                "text": " ".join(r["text"] for r in regions)}

    eng = get_engine(hef_stem, native=(task != "detect"), pool=4)
    if task in ("restore", "upscale"):
        # B3: short-circuit oversized images BEFORE running a discarded full-canvas inference!
        from .postprocess import tile_blend
        in_sh = eng.input_shapes[eng.input_names[0]]
        th, tw = int(in_sh[0]), int(in_sh[1])
        out_nm = eng.output_names[0]
        qp = getattr(eng, "output_quant", {}).get(out_nm)
        # 6-C05 (S-16): static per-model [0,1] output detection from output_quant (never per-tile max/min!)
        _out_is_unit = False
        if qp is not None:
            try:
                _scale, _zp = float(qp[0]), float(qp[1])
                _out_is_unit = ((255.0 - _zp) * _scale) <= 2.0
            except Exception:
                _out_is_unit = False

        def _post_tile(arr):
            a = np.asarray(arr)
            if a.dtype != np.uint8 and qp is not None:
                from .vision import dequantize
                a = dequantize(a, qp[0], qp[1])
            if a.dtype != np.uint8 and _out_is_unit:
                a = a * 255.0
            return np.clip(np.rint(a), 0, 255).astype(np.uint8)

        _t0 = time.perf_counter()
        if ih > th or iw > tw:
            _prep_ms = 0.0
            out_arr = tile_blend(
                img,
                tile_fn=lambda tile: _post_tile(eng.infer(tile)[out_nm]),
                tile_hw=(th, tw),
                overlap=16,
                batch_tile_fn=lambda tiles: [_post_tile(r[out_nm]) for r in eng.infer_batch_async(tiles, depth=min(8, len(tiles)))],
            )
            _infer_ms = round((time.perf_counter() - _t0) * 1000.0, 1)
        else:
            prep = eng.prepare_image(img)
            _t1 = time.perf_counter()
            outs = eng.infer(prep)
            _t2 = time.perf_counter()
            _prep_ms = round((_t1 - _t0) * 1000.0, 1)
            _infer_ms = round((_t2 - _t1) * 1000.0, 1)
            out_arr = _post_tile(outs[out_nm])
        _t3 = time.perf_counter()
        fmt = str(req.get("out_format") or "png").lower()
        image_b64 = _encode_image_b64(out_arr, fmt)
        return {"task": task, "hef": hef_stem, "model": hef_stem,
                "image_b64": image_b64, "out_format": fmt,
                "output_hw": [int(out_arr.shape[0]), int(out_arr.shape[1])],
                "out_bytes": len(image_b64) * 3 // 4,
                "stages": {"prep_ms": _prep_ms, "infer_ms": _infer_ms,
                           "encode_ms": round((time.perf_counter() - _t3) * 1000.0, 1)}}

    _t0 = time.perf_counter()
    prep = eng.prepare_image(img)
    _t1 = time.perf_counter()
    outs = eng.infer(prep)
    _t2 = time.perf_counter()
    _prep_ms = round((_t1 - _t0) * 1000.0, 1)
    _infer_ms = round((_t2 - _t1) * 1000.0, 1)

    if task == "pose":
        # O3: pass native uint8 tensors + quant dict so pose only dequantizes surviving cells
        persons = decode_yolov8_pose(outs, img_hw=(prep.shape[0], prep.shape[1]),
                                     conf_thresh=score_thresh, quant=getattr(eng, "output_quant", None))
        scale, nw, nh, pl, pt = _letterbox_params(prep.shape[:2], (ih, iw))
        for p in persons:
            p["bbox"] = _remap_box(p["bbox"], pl, pt, iw, nw, ih, nh)
            p["keypoints"] = [[max(0, (k[0] - pl) * iw / max(1, nw)),
                               max(0, (k[1] - pt) * ih / max(1, nh)), k[2]] for k in p["keypoints"]]
        return {"task": "pose", "hef": hef_stem, "persons": persons}

    if task == "face":
        # P4/S-07: native uint8 + quant, then invert the centered letterbox onto original image coords
        in_h, in_w = prep.shape[0], prep.shape[1]
        faces = decode_scrfd(outs, img_hw=(in_h, in_w), input_hw=(in_h, in_w),
                             conf_thresh=score_thresh, quant=getattr(eng, "output_quant", None))
        _sc, nw, nh, pl, pt = _letterbox_params((in_h, in_w), (ih, iw))
        for f in faces:
            f["bbox"] = _remap_box(f["bbox"], pl, pt, iw, nw, ih, nh)
            f["kps"] = [
                [round(max(0.0, (p[0] - pl) * iw / max(1, nw)), 1),
                 round(max(0.0, (p[1] - pt) * ih / max(1, nh)), 1)]
                for p in f["kps"]
            ]
        if req.get("embed") and faces:
            emb_eng = get_engine("arcface_mobilefacenet", native=True, pool=8)
            from .postprocess import arcface_align
            from .vision import dequantize

            aligned_faces: list[tuple[dict, np.ndarray]] = []
            for f in faces:
                aligned = arcface_align(img, f["kps"])
                if aligned is not None:
                    aligned_faces.append((f, aligned))
            if aligned_faces:
                nm = emb_eng.output_names[0]
                qp = getattr(emb_eng, "output_quant", {}).get(nm)
                # P6: batch ArcFace asynchronously (depth up to 8) when multiple faces appear
                if len(aligned_faces) > 1 and hasattr(emb_eng, "infer_batch_async"):
                    eouts = emb_eng.infer_batch_async([a for _, a in aligned_faces], depth=min(8, len(aligned_faces)))
                else:
                    eouts = [emb_eng.infer(a) for _, a in aligned_faces]
                for (f, _), eout in zip(aligned_faces, eouts):
                    v = np.asarray(eout[nm]).ravel().astype(np.float32)
                    if qp is not None:
                        v = dequantize(v, qp[0], qp[1])
                    n = float(np.linalg.norm(v)) + 1e-6
                    f["embedding"] = [round(float(x) / n, 4) for x in v]
        return {"task": "face", "hef": hef_stem, "faces": faces}

    if task == "instance_seg":
        from .postprocess import decode_yolo_instance_seg
        dq = _dequant_outputs(eng, outs)
        inst = decode_yolo_instance_seg(dq, img_hw=(prep.shape[0], prep.shape[1]), conf_thresh=score_thresh)
        scale, nw, nh, pl, pt = _letterbox_params(prep.shape[:2], (ih, iw))
        for d in inst:
            d["bbox"] = _remap_box(d["bbox"], pl, pt, iw, nw, ih, nh)
        return {"task": "instance_seg", "hef": hef_stem, "instances": inst}

    if task == "segment":
        # P4: argmax is invariant under positive affine quantization -> skip full-tensor dequant
        raw_seg = np.asarray(outs[eng.output_names[0]])
        qp = getattr(eng, "output_quant", {}).get(eng.output_names[0])
        if raw_seg.dtype != np.float32 and qp is not None and qp[0] > 0:
            cls_map, hist = semantic_argmax(raw_seg)
        else:
            dq = _dequant_outputs(eng, outs)
            cls_map, hist = semantic_argmax(dq[eng.output_names[0]])
        return {"task": "segment", "hef": hef_stem, "classes": sorted(hist),
                "histogram": {str(k): v for k, v in hist.items()},
                "mask_png_b64": _encode_png_b64(cls_map)}

    if task == "depth":
        # P4: min-max normalization is invariant under positive affine quantization
        raw_d = np.asarray(outs[eng.output_names[0]]).squeeze()
        qp = getattr(eng, "output_quant", {}).get(eng.output_names[0])
        if raw_d.dtype != np.float32 and qp is not None and qp[0] > 0:
            rmin, rmax = float(raw_d.min()), float(raw_d.max())
            dmin = (rmin - qp[1]) * qp[0]
            dmax = (rmax - qp[1]) * qp[0]
            dn = (raw_d.astype(np.float32) - rmin) / max(1e-6, rmax - rmin)
        else:
            dq = _dequant_outputs(eng, outs)
            d = dq[eng.output_names[0]].squeeze()
            dmin, dmax = float(d.min()), float(d.max())
            dn = (d - dmin) / max(1e-6, dmax - dmin)
        return {"task": "depth", "hef": hef_stem, "depth_png_b64": _encode_png_b64(dn * 255.0),
                "depth_range": [round(dmin, 3), round(dmax, 3)]}

    if task == "clip_embed":
        dq = _dequant_outputs(eng, outs)
        vec = np.asarray(dq[eng.output_names[0]], dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec = vec / norm
        return {"task": "clip_embed", "hef": hef_stem, "model": hef_stem,
                "dim": int(vec.size),
                "embedding": [round(float(x), 6) for x in vec]}

    if task == "hand":
        dq = _dequant_outputs(eng, outs)
        _sc, nw, nh, pl, pt = _letterbox_params(prep.shape[:2], (ih, iw))
        return {"task": "hand", "hef": hef_stem,
                "hands": decode_hand_landmark(dq, img_hw=(ih, iw), letterbox_params=(pl, pt, nw, nh))}

    # detect (default): flat 501-layout on-chip NMS + letterbox remap
    dets = decode_yolo_nms(outs, img_hw=(prep.shape[0], prep.shape[1]), score_thresh=score_thresh)
    scale, nw, nh, pl, pt = _letterbox_params(prep.shape[:2], (ih, iw))
    for d in dets:
        d["bbox"] = _remap_box(d["bbox"], pl, pt, iw, nw, ih, nh)
    out_payload: dict[str, Any] = {"task": "detect", "hef": hef_stem, "detections": dets}
    if req.get("draw"):
        out_payload["annotated_image_b64"] = _draw_detections_overlay(img, dets, str(req.get("out_format") or "jpeg"))
    return out_payload


def _draw_detections_overlay(img_rgb: "np.ndarray", dets: list[dict], fmt: str = "jpeg") -> str:
    """D-07: render detection bounding boxes, labels & scores onto a copy of the image."""
    import cv2

    canvas = img_rgb.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(round(v)) for v in d.get("bbox", (0, 0, 0, 0)))
        lbl = f"{d.get('label', 'obj')} {float(d.get('score', 0.0)):.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 230, 120), 2)
        cv2.putText(canvas, lbl, (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 120), 1, cv2.LINE_AA)
    return _encode_image_b64(canvas, fmt)


def _extract_vision_request(messages: list[dict]) -> tuple[str, Optional[str]]:
    """V2/S-02: pull the first image_url (data URL) and the LAST user text question."""
    image_b64: Optional[str] = None
    last_user_text = ""
    for m in messages or []:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, str):
            if role == "user" and content.strip():
                last_user_text = content.strip()
            continue
        if not isinstance(content, list):
            continue
        parts_text: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                t = str(part.get("text", "")).strip()
                if t:
                    parts_text.append(t)
            elif part.get("type") == "image_url" and image_b64 is None:
                url = str((part.get("image_url") or {}).get("url", ""))
                if "base64," in url:
                    image_b64 = url.split("base64,", 1)[1]
        if role == "user" and parts_text:
            last_user_text = " ".join(parts_text)
    return (last_user_text or "Describe the image.", image_b64)


def _vision_chat_answer(sup: "WorkerSupervisor", body: dict, question: str,
                        image_b64: str) -> dict:
    """V2: answer a chat request carrying an image through the resident VLM.

    Hot-swaps when body["model"] names a -vl HEF; raises ModelNotFoundError /
    RuntimeError (wrong_engine_resident) with the same ladder as /v1/vlm/analyze.
    """
    requested = body.get("model")
    if requested:
        target = sup.require_model_path(str(requested))
        if target != sup.active_path and str(requested) != sup.active_model:
            sup.swap_model(target)
    mt = body.get("max_tokens") if body.get("max_tokens") is not None else body.get("max_completion_tokens")
    temp = body.get("temperature")
    return sup.vlm_analyze(image_b64, question,
                           max_tokens=int(mt) if mt is not None else 128,
                           temperature=float(temp) if temp is not None else 0.2)


def _tool_names(tools: Any) -> set:
    return {(t.get("function") or {}).get("name") for t in (tools or []) if isinstance(t, dict) and isinstance(t.get("function"), dict)}


def _usage(stats: dict[str, Any]) -> dict[str, int]:
    """OpenAI usage object from engine stats: prompt_tokens = context - output (8-F02)."""
    out_tokens = int((stats or {}).get("output_tokens") or 0)
    usage = {"completion_tokens": out_tokens, "prompt_tokens": 0, "total_tokens": out_tokens}
    ctx_tokens = (stats or {}).get("context_tokens")
    if isinstance(ctx_tokens, int):
        usage["prompt_tokens"] = max(0, ctx_tokens - out_tokens)
        usage["total_tokens"] = max(ctx_tokens, out_tokens)
    return usage


def _worker_main(
    model_path: str,
    kv_dir: Optional[str] = None,
    embed_hef: Optional[str] = None,
    embed_tables: Optional[str] = None,
    embed_tokenizer: Optional[str] = None,
    lora_name: str = "",
    stt_backend: Optional[str] = None,
    stt_model: Optional[str] = None,
    abort_fd: Optional[int] = None,
    ipc_shm: Optional[str] = None,
) -> None:
    """Isolated NPU Worker process communicating via JSON-lines on stdin/stdout.

    stdout is a strict JSON protocol channel: diagnostics go to stderr only. Every exit path
    goes through os._exit (HailoRT destructors can wedge the USB dongle).

    abort_fd (N2): an inherited read-end of a control pipe. The supervisor writes "abort"
    there while the main loop is busy streaming a chat — the main loop cannot read stdin
    mid-stream, so barge-in needs this side channel (read by a daemon thread).
    """
    # R2 (PERF_PLAN): a NATIVE death (abort()/access violation — the 0xC0000409 family) never
    # reaches Python's excepthook. faulthandler dumps every thread's stack to stderr at the
    # moment of the crash, which is the difference between a silent exit code and a stack that
    # names the culprit. stderr is captured by the supervisor's _stderr_tail, so it lands in
    # the error payload and the logs without a separate file to manage.
    try:
        import faulthandler
        faulthandler.enable(all_threads=True)
    except Exception:  # noqa: BLE001 — diagnostics only, never block worker startup
        pass
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # supervisor owns Ctrl-C; a worker must not die by teardown
    except (ValueError, OSError):  # noqa: BLE001
        pass

    # CRITICAL Windows DLL ordering rule: onnxruntime MUST be imported BEFORE hailo_platform
    # (otherwise loading onnxruntime after hailo_platform segfaults with 0xC0000005).
    if stt_backend in ("npu-ct2", "npu-turbo-ct2") and not is_mock():
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            pass

    dev = get_device()
    arena = attach_arena(ipc_shm) if ipc_shm else None  # V5 zero-copy payloads (read-only from supervisor)
    # Single-writer output arena (worker -> STT process): avoids cross-process allocator races
    # and the 5 s ArenaFull wait on the read-only attached supervisor arena.
    # S-12: wait_s=0.0 so a full STT output arena fast-fails to base64 instead of sleeping 5s/window
    stt_out_arena = make_arena(32.0, wait_s=0.0) if (ipc_shm and stt_backend in ("npu-ct2", "npu-turbo-ct2")) else None
    kv = KVCacheStore(disk_dir=Path(kv_dir) if kv_dir else None)
    reranker = None  # E6: lazy NpuReranker (first /v1/rerank pays the load)
    engine: Any = None
    if abort_fd is not None:
        def _abort_pipe_reader() -> None:
            print(f"[worker] abort pipe armed (handle={abort_fd})", file=sys.stderr, flush=True)
            try:
                if os.name == "nt":
                    import msvcrt

                    fd = msvcrt.open_osfhandle(abort_fd, os.O_RDONLY)  # raw HANDLE -> CRT fd
                else:
                    fd = abort_fd
                with os.fdopen(fd, "r", buffering=1) as ctrl:
                    for line in ctrl:
                        print(f"[worker] ctrl line: {line.strip()!r}", file=sys.stderr, flush=True)
                        if line.strip() == "abort" and engine is not None:
                            ok = False
                            try:
                                ok = bool(engine.abort())
                            except Exception as e:  # noqa: BLE001
                                print(f"[worker] abort failed: {type(e).__name__}: {e}",
                                      file=sys.stderr, flush=True)
                            print(f"[worker] abort applied={ok}", file=sys.stderr, flush=True)
            except OSError as e:
                print(f"[worker] abort pipe error: {e}", file=sys.stderr, flush=True)

        threading.Thread(target=_abort_pipe_reader, daemon=True).start()
    engine_type: Optional[str] = None  # "llm" | "vlm"
    embedder: Optional[NpuEmbedder] = None
    mm_embedder: Any = None  # X3: lazy SigLIP2Embedder
    vision_engines: dict[str, Any] = {}  # hef stem -> VisionEngine (non-GenAI: several coexist)
    transcriber: Any = None

    def load_engine(model_path: str) -> Any:
        """LLM HEF -> LLMEngine; VLM HEF (-vl) -> VLMEngine (one GenAI per VDevice: hot-swap)."""
        nonlocal engine, engine_type
        stem = Path(model_path).stem.lower()
        if "-vl" in stem or stem.startswith("vlm"):
            from .llm import VLMEngine

            engine = VLMEngine(model_path, device=dev)
            engine_type = "vlm"
        else:
            engine = LLMEngine(model_path, device=dev, kv_cache=kv, lora_name=lora_name)
            engine_type = "llm"
        return engine

    def get_transcriber():
        """Lazy STT backend (npu-hybrid loads HEFs/torch on first request, not at worker start)."""
        nonlocal transcriber
        if transcriber is None:
            from .transcribe import create_transcriber
            kw: dict[str, Any] = {"device": dev}
            real = stt_backend
            if stt_backend == "npu-ct2":
                # S2: the worker only ENCODES (zero-PyTorch ORT INT8 when available + b00_05 NPU);
                # the CTranslate2 decode runs in the dedicated STT process (rule 12)
                real = "npu-hybrid"
                kw["decoder"] = "ort-ct2"
            elif stt_backend == "npu-turbo-ct2":
                # Turbo v4: zero-PyTorch ORT stem + b00_15 NPU + ORT INT8 b16-31 + ln_post
                real = "npu-turbo"
            elif stt_backend == "npu-hybrid":
                kw["decoder"] = "hf"  # torch decoder: the only one proven to coexist with GenAI
            if stt_model and stt_backend != "npu-turbo-ct2":
                # R-24: npu-genai expects hef_path, npu-hybrid expects ct2_dir, host expects model
                if stt_backend == "npu-genai":
                    kw["hef_path"] = stt_model
                elif stt_backend == "npu-hybrid":
                    kw["ct2_dir"] = stt_model
                else:
                    kw["model"] = stt_model
            transcriber = create_transcriber(real if not dev.mock else "mock", **kw)
        return transcriber

    send_lock = threading.Lock()
    import concurrent.futures as _cf
    genai_exec = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="npu-genai")
    infer_exec = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="npu-infer")
    # P-01 (validated on metal by S-25: Llama3.2-1B || Whisper-Small both ok:true on same VDevice)
    stt_exec = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="npu-stt")
    aux_exec = _cf.ThreadPoolExecutor(max_workers=2, thread_name_prefix="aux")  # 8-C03: tokenize never blocks stdin
    # S-05: per-request cancellation tracking so cancelling B never kills A's active stream
    cancel_lock = threading.Lock()
    active_rid: list[Any] = [None]
    queued_futures: dict[Any, Any] = {}

    def send(obj: dict[str, Any], req_id: Any = None) -> None:
        if req_id is not None:
            obj = {"_id": req_id, **obj}
        raw = json.dumps(obj, ensure_ascii=False) + "\n"
        with send_lock:
            sys.stdout.write(raw)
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
            load_engine(model_path)
        stt_note = None
        if stt_backend in ("npu-hybrid", "npu-ct2", "npu-turbo-ct2", "npu-genai"):
            # eager warm-up removes cold-start from the first /v1/audio/transcriptions request
            try:
                tr = get_transcriber()
                stt_note = getattr(tr, "backend", stt_backend)
            except Exception as e:  # noqa: BLE001
                stt_note = f"stt init failed: {type(e).__name__}: {str(e)[:120]}"
        if reranker is None and os.environ.get("UGEN_PRELOAD_RERANK", "1") != "0":
            # perf: preload the reranker at worker start (the lazy path taxed the first
            # /v1/rerank with the configure); no HEF on disk -> stays lazy as before
            try:
                from .rerank import NpuReranker
                rr = NpuReranker(device=dev)
                if not rr.mock:
                    reranker = rr
            except Exception as e:  # noqa: BLE001
                print(f"[worker] reranker preload skipped: {type(e).__name__}: {str(e)[:120]}",
                      file=sys.stderr, flush=True)
        send({
            "event": "ready",
            "model": engine.model_name if engine else None,
            "engine_type": engine_type,
            "embedder_ready": embedder is not None,
            "stt": stt_note,
            "telemetry": dev.telemetry().to_dict(),
        })
    except Exception as e:  # noqa: BLE001
        send({"event": "error", "error": f"{type(e).__name__}: {e}"})
        os._exit(1)

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception:  # noqa: BLE001
                send({"event": "error", "error": "bad json"})
                continue

            try:
                cmd = req.get("cmd")
                req_id = req.get("_id")
                if cmd == "shutdown":
                    try:
                        kv.flush(timeout_s=5.0)
                    except Exception:  # noqa: BLE001
                        pass
                    if stt_out_arena is not None:
                        stt_out_arena.close()
                    send({"event": "bye"}, req_id)
                    os._exit(0)
                elif cmd == "cancel":
                    # S-05: cancel a specific request by _id without killing another client's active stream
                    target_id = req.get("target_id", req_id)
                    cancelled = False
                    with cancel_lock:
                        fut = queued_futures.pop(target_id, None)
                        if fut is not None and fut.cancel():
                            cancelled = True
                            send({"event": "done", "stats": {"finish_reason": "cancelled"}}, target_id)
                        elif active_rid[0] == target_id and engine is not None:
                            try:
                                cancelled = bool(engine.abort())
                            except Exception:  # noqa: BLE001
                                cancelled = False
                    send({"event": "cancelled", "cancelled": cancelled, "target_id": target_id}, req_id)
                elif cmd == "abort":
                    # N2: barge-in on the in-flight chat stream (requires the rebuilt binding).
                    # The stream's stats/status land in the interrupted request's done event.
                    aborted = False
                    try:
                        if engine is not None:
                            aborted = bool(engine.abort())
                    except Exception as e:  # noqa: BLE001
                        if _is_hailo_fatal(e):
                            raise
                        aborted = False
                    send({"event": "aborted", "aborted": aborted}, req_id)
                elif cmd == "set_clock":
                    # S-01: execute NNC clock change inside the worker (which owns the USB lock & _ctrl)
                    try:
                        mhz = int(req.get("mhz", 600))
                        if mhz not in (300, 450, 600):
                            send({"event": "error", "error": "mhz must be 300, 450, or 600"}, req_id)
                        else:
                            ok = bool(dev.set_nnc_clock_mhz(mhz))
                            send({"event": "clock", "ok": ok, "nnc_mhz": mhz}, req_id)
                    except Exception as e:  # noqa: BLE001
                        send({"event": "error", "error": f"{type(e).__name__}: {e}"}, req_id)
                elif cmd == "tokenize":
                    # D-03: expose token count / ids for 2048-token budget planning.
                    # 8-C03: a 2-MiB tokenize took 24 s on the stdin thread and starved telemetry/cancel
                    # -> runs on aux_exec, and oversized payloads are refused without tokenizing.
                    if engine is None:
                        send({"event": "error", "error": "no LLM model loaded"}, req_id)
                    else:
                        text = str(req.get("text") or "")
                        if len(text.encode("utf-8", "replace")) > 256 * 1024:
                            send({"event": "error", "error": "text too large for tokenize (256 KiB max)"}, req_id)
                            continue

                        def _run_tokenize(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                            text = str(_req.get("text") or "")
                            try:
                                if dev.mock:
                                    toks = list(range(max(1, len(text.split())))) if text.strip() else []
                                elif hasattr(engine, "_llm") and hasattr(engine._llm, "tokenize"):
                                    toks = [int(t) for t in engine._llm.tokenize(text)]
                                elif hasattr(engine, "_vlm") and hasattr(engine._vlm, "tokenize"):
                                    toks = [int(t) for t in engine._vlm.tokenize(text)]
                                else:
                                    toks = []
                                send({"event": "tokens", "tokens": toks, "count": len(toks)}, _rid)
                            except Exception as e:  # noqa: BLE001
                                send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                        aux_exec.submit(_run_tokenize)
                elif cmd == "complete":
                    # D-03: raw completion / FIM endpoint
                    if engine is None or engine_type != "llm":
                        send({"event": "error", "error": "no LLM model loaded"}, req_id)
                        continue

                    def _run_complete(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        try:
                            prompt = str(_req.get("prompt") or "")
                            suffix = _req.get("suffix")
                            max_tok = int(_req.get("max_tokens", 128))
                            temp = float(_req.get("temperature", 0.2))
                            stop = _req.get("stop")
                            if isinstance(stop, str):
                                stop = [stop] if stop else []
                            if suffix is not None:
                                text = engine.complete_fim(prompt, str(suffix), max_tokens=max_tok)
                            else:
                                text = engine.generate_raw(prompt, max_tokens=max_tok, temperature=temp, stop=stop)
                            send({"event": "completion", "text": text, "stats": engine.last_stats}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    with cancel_lock:
                        queued_futures[req_id] = genai_exec.submit(_run_complete)
                elif cmd == "telemetry":
                    # 8-C02: VLMEngine had no last_stats -> AttributeError on the stdin thread -> the
                    # outer BaseException handler -> os._exit(1): one GET /v1/telemetry killed the VLM worker.
                    try:
                        tel = dev.telemetry().to_dict()
                    except Exception as e:  # noqa: BLE001
                        tel = {"error": f"{type(e).__name__}: {e}"}
                    try:
                        kv_s = kv.stats()
                    except Exception as e:  # noqa: BLE001
                        kv_s = {"error": f"{type(e).__name__}: {e}"}
                    send({
                        "event": "telemetry",
                        "active_model": engine.model_name if engine else None,
                        "engine_type": engine_type,
                        "embedder_ready": embedder is not None,
                        "queue_depth": int(req.get("queue_depth", 0)),
                        "telemetry": tel,
                        "kv_cache": kv_s,
                        "last_stats": getattr(engine, "last_stats", {}) or {},
                    }, req_id)
                elif cmd == "embed":
                    if embedder is None:
                        send({"event": "error", "error": "no embedder configured (pass --embed-hef/--embed-tables/--embed-tokenizer)"}, req_id)
                        continue

                    def _run_embed(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        try:
                            inputs = _req.get("input", [])
                            if isinstance(inputs, str):
                                inputs = [inputs]
                            vecs = embedder.embed_async(inputs, depth=min(8, max(1, len(inputs))))
                            send({"event": "embeddings", "data": [v.tolist() for v in vecs]}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    infer_exec.submit(_run_embed)
                elif cmd == "multimodal_embed":
                    def _run_mm_embed(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        nonlocal mm_embedder
                        try:
                            if mm_embedder is None:
                                from .multimodal import SigLIP2Embedder
                                mm_embedder = SigLIP2Embedder(device=dev)
                            mode = str(_req.get("mode") or "text").lower()
                            if mode == "image":
                                import numpy as _np
                                if _req.get("img_shm") and arena is not None:
                                    d = _req["img_shm"]
                                    if d.get("rgb_shape"):
                                        img = arena.get_array(d, _np.uint8, tuple(d["rgb_shape"]))
                                    else:
                                        img = _decode_image_raw(bytes(arena.get(d)))
                                else:
                                    img = _decode_image_b64(_req.get("image_b64", ""))
                                vec = mm_embedder.embed_image(img)
                                send({"event": "multimodal_embeddings", "dim": int(vec.size),
                                      "data": [vec.tolist()]}, _rid)
                            else:
                                texts = _req.get("input", [])
                                if isinstance(texts, str):
                                    texts = [texts]
                                vecs = mm_embedder.embed_texts(texts)
                                send({"event": "multimodal_embeddings", "dim": int(mm_embedder.dim),
                                      "data": [v.tolist() for v in vecs]}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    infer_exec.submit(_run_mm_embed)
                elif cmd == "transcribe":
                    def _run_transcribe(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        try:
                            import base64

                            if _req.get("audio_shm") and arena is not None:
                                audio = bytes(arena.get(_req["audio_shm"]))
                            else:
                                audio = base64.b64decode(_req.get("audio_b64", ""))
                            filename = str(_req.get("filename") or "audio.wav")
                            language = str(_req.get("language") or "fr")
                            stt_task = str(_req.get("task") or "transcribe").lower()
                            from .transcribe import load_audio

                            pcm = load_audio(audio, filename)
                            tr = get_transcriber()
                            res = tr.transcribe(pcm, language=language, task=stt_task)  # 8-R04: no silent fallback
                            res["language"] = language
                            send({"event": "transcription", **res}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    stt_exec.submit(_run_transcribe)
                elif cmd == "stt_encode":
                    # P-01/S2: encode on stt_exec so stdin stays non-blocking during long clips
                    def _run_stt_encode(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        try:
                            import base64

                            import numpy as np

                            if _req.get("audio_shm") and arena is not None:
                                audio = bytes(arena.get(_req["audio_shm"]))
                            else:
                                audio = base64.b64decode(_req.get("audio_b64", ""))
                            filename = str(_req.get("filename") or "audio.wav")
                            from .transcribe import load_audio

                            pcm = load_audio(audio, filename)
                            t0 = time.perf_counter()
                            if dev.mock:
                                encs = [np.zeros((1, 500, 768), dtype=np.float32) for _ in range(2)]
                                speech_s = [5.0, 5.0]
                                backend = "mock-encode"
                            else:
                                tr = get_transcriber()
                                encs, speech_s = tr.encode_windows(pcm)
                                backend = getattr(tr, "backend", "npu-hybrid")
                            enc_descs: Optional[list[dict[str, Any]]] = None
                            if stt_out_arena is not None and encs:
                                stt_out_arena.free_all()
                                _placed: list[dict[str, Any]] = []
                                try:
                                    for e in encs:
                                        _placed.append(stt_out_arena.put(e.astype(np.float32, copy=False)))
                                    enc_descs = _placed
                                except ArenaFull:
                                    for d in _placed:
                                        try:
                                            stt_out_arena.release(d)
                                        except Exception:  # noqa: BLE001
                                            pass
                                    enc_descs = None
                            base_msg = {
                                "speech_s": [round(s, 3) for s in speech_s],
                                "audio_s": round(len(pcm) / 16000.0, 2),
                                "encode_s": round(time.perf_counter() - t0, 3),
                                "backend": backend,
                            }
                            if enc_descs is not None:
                                send({"event": "stt_embeddings", "enc_shm": enc_descs, **base_msg}, _rid)
                            else:
                                send({"event": "stt_embeddings",
                                      "enc": [base64.b64encode(e.astype(np.float32).tobytes()).decode("ascii")
                                              for e in encs], **base_msg}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    stt_exec.submit(_run_stt_encode)
                elif cmd == "stt_encode_stream":
                    # P-01: pipelined STT on stt_exec so stdin stays free for chat/vision/telemetry
                    def _run_stt_stream(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        try:
                            import base64

                            import numpy as np

                            if _req.get("audio_shm") and arena is not None:
                                audio = bytes(arena.get(_req["audio_shm"]))
                            else:
                                audio = base64.b64decode(_req.get("audio_b64", ""))
                            filename = str(_req.get("filename") or "audio.wav")
                            from .transcribe import load_audio

                            pcm = load_audio(audio, filename)
                            t0 = time.perf_counter()
                            if stt_out_arena is not None:
                                stt_out_arena.free_all()
                            if dev.mock:
                                win_iter = iter([(np.zeros((1, 500, 768), dtype=np.float32), 5.0) for _ in range(2)])
                                backend = "mock-encode"
                            else:
                                tr = get_transcriber()
                                if hasattr(tr, "iter_encode_windows"):
                                    win_iter = tr.iter_encode_windows(pcm)
                                else:
                                    _es, _sp = tr.encode_windows(pcm)
                                    win_iter = zip(_es, _sp)
                                backend = getattr(tr, "backend", "npu-hybrid")
                            n_win = 0
                            for e, spk in win_iter:
                                desc = None
                                if stt_out_arena is not None:
                                    try:
                                        desc = stt_out_arena.put(e.astype(np.float32, copy=False))
                                    except ArenaFull:
                                        desc = None
                                msg_w: dict[str, Any] = {
                                    "event": "stt_window",
                                    "index": n_win,
                                    "speech_s": round(float(spk), 3),
                                }
                                if desc is not None:
                                    msg_w["enc_shm"] = desc
                                else:
                                    msg_w["enc"] = base64.b64encode(
                                        e.astype(np.float32, copy=False).tobytes()).decode("ascii")
                                send(msg_w, _rid)
                                n_win += 1
                            send({
                                "event": "stt_stream_done",
                                "n_windows": n_win,
                                "audio_s": round(len(pcm) / 16000.0, 2),
                                "encode_s": round(time.perf_counter() - t0, 3),
                                "backend": backend,
                            }, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    stt_exec.submit(_run_stt_stream)
                elif cmd == "rerank":
                    # E6: cross-encoder rerank on the NPU (ms_marco_reranker.hef) on infer_exec (P3)
                    def _run_rerank(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        nonlocal reranker
                        try:
                            q = str(_req.get("query") or "")
                            docs = [str(d) for d in (_req.get("documents") or [])]
                            top_n = int(_req.get("top_n") or 0)
                            if reranker is None:
                                from .rerank import NpuReranker

                                reranker = NpuReranker(device=dev)  # auto: b8 HEF when present, base otherwise
                            res = {"results": reranker.rank_async(q, docs, top_n or None, depth=8),
                                   "model": reranker.model_name}
                            if reranker.mock:
                                res["mock"] = True
                            send({"event": "rerank", **res}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    infer_exec.submit(_run_rerank)
                elif cmd == "vision_infer":
                    # V1 business tasks on infer_exec (P3) so stdin stays 100% non-blocking
                    def _run_vision(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        try:
                            import numpy as _np

                            img_raw = None
                            img_arr = None
                            if _req.get("img_shm") and arena is not None:
                                try:
                                    d = _req["img_shm"]
                                    if d.get("rgb_shape"):
                                        img_arr = arena.get_array(d, _np.uint8, tuple(d["rgb_shape"]))
                                    else:
                                        img_raw = bytes(arena.get(d))
                                except Exception:  # noqa: BLE001
                                    img_raw = None
                            res = _vision_task_impl(_req, dev, vision_engines, img_raw=img_raw, img_arr=img_arr)
                            send({"event": "vision", **res}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    infer_exec.submit(_run_vision)
                elif cmd == "vlm_analyze":
                    if engine is None or engine_type != "vlm":
                        send({"event": "error",
                              "error": "no VLM resident (POST /v1/swap with a -vl HEF first; one GenAI per VDevice)"}, req_id)
                        continue

                    def _run_vlm_analyze(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        try:
                            import numpy as np

                            if _req.get("img_shm") and arena is not None:
                                try:
                                    d = _req["img_shm"]
                                    if d.get("rgb_shape"):
                                        img = arena.get_array(d, np.uint8, tuple(d["rgb_shape"]))
                                    else:
                                        img = _decode_image_raw(bytes(arena.get(d)))
                                except Exception:  # noqa: BLE001
                                    img = _decode_image_b64(_req.get("image_b64", ""))
                            else:
                                img = _decode_image_b64(_req.get("image_b64", ""))
                            res = engine.analyze(img, str(_req.get("question") or "Describe the image."),
                                                 max_tokens=int(_req.get("max_tokens", 128)),
                                                 temperature=float(_req.get("temperature", 0.2)),
                                                 reuse_hot=bool(_req.get("reuse_hot", True)))
                            send({"event": "vlm", **res}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    def _run_vlm_analyze_wrapped() -> None:
                        with cancel_lock:
                            queued_futures.pop(req_id, None)
                            active_rid[0] = req_id
                        try:
                            _run_vlm_analyze()
                        finally:
                            with cancel_lock:
                                if active_rid[0] == req_id:
                                    active_rid[0] = None

                    with cancel_lock:
                        queued_futures[req_id] = genai_exec.submit(_run_vlm_analyze_wrapped)
                elif cmd == "vlm_stream":
                    # X1: real token-by-token VLM streaming on genai_exec (optional videos)
                    if engine is None or engine_type != "vlm":
                        send({"event": "error",
                              "error": "no VLM resident (POST /v1/swap with a -vl HEF first; one GenAI per VDevice)"}, req_id)
                        continue

                    def _run_vlm_stream(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        with cancel_lock:
                            queued_futures.pop(_rid, None)
                            active_rid[0] = _rid
                        try:
                            import numpy as np

                            img = None
                            if _req.get("img_shm") and arena is not None:
                                try:
                                    d = _req["img_shm"]
                                    if d.get("rgb_shape"):
                                        img = arena.get_array(d, np.uint8, tuple(d["rgb_shape"]))
                                    else:
                                        img = _decode_image_raw(bytes(arena.get(d)))
                                except Exception:  # noqa: BLE001
                                    img = _decode_image_b64(_req.get("image_b64", "")) if _req.get("image_b64") else None
                            elif _req.get("image_b64"):
                                img = _decode_image_b64(_req["image_b64"])
                            videos_b64 = _req.get("videos_b64")
                            videos = [[_decode_image_b64(fb) for fb in seq] for seq in videos_b64] if videos_b64 else None
                            for chunk in engine.stream(
                                img,
                                str(_req.get("question") or "Describe the image."),
                                max_tokens=int(_req.get("max_tokens", 128)),
                                temperature=float(_req.get("temperature", 0.2)),
                                clear=bool(_req.get("clear", True)),
                                videos=videos,
                            ):
                                if chunk:
                                    send({"event": "chunk", "kind": "content", "delta": chunk}, _rid)
                            send({"event": "done", "stats": getattr(engine, "last_stats", {})}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    def _run_vlm_stream_wrapped() -> None:
                        try:
                            _run_vlm_stream()
                        finally:
                            with cancel_lock:
                                if active_rid[0] == req_id:
                                    active_rid[0] = None

                    with cancel_lock:
                        queued_futures[req_id] = genai_exec.submit(_run_vlm_stream_wrapped)
                elif cmd == "vlm_followup":
                    # N3: text-only question on the image already encoded in the live context (on genai_exec)
                    if engine is None or engine_type != "vlm":
                        send({"event": "error",
                              "error": "no VLM resident (POST /v1/swap with a -vl HEF first; one GenAI per VDevice)"}, req_id)
                        continue

                    def _run_vlm_followup(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        with cancel_lock:
                            queued_futures.pop(_rid, None)
                            active_rid[0] = _rid
                        try:
                            res = engine.ask_followup(str(_req.get("question") or "Describe the image."),
                                                      max_tokens=int(_req.get("max_tokens", 128)),
                                                      temperature=float(_req.get("temperature", 0.2)))
                            send({"event": "vlm", **res}, _rid)
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)

                    def _run_vlm_followup_wrapped() -> None:
                        try:
                            _run_vlm_followup()
                        finally:
                            with cancel_lock:
                                if active_rid[0] == req_id:
                                    active_rid[0] = None

                    with cancel_lock:
                        queued_futures[req_id] = genai_exec.submit(_run_vlm_followup_wrapped)
                elif cmd == "chat":
                    if engine is None:
                        send({"event": "error", "error": "no LLM model loaded"}, req_id)
                        continue
                    if engine_type == "vlm":
                        # B4: avoid TypeError crashing against VLMEngine.stream(image_rgb, question, ...)
                        send({"event": "error",
                              "error": "wrong_engine_resident: active model is a VLM; send image_url or POST /v1/swap to an LLM"}, req_id)
                        continue

                    def _run_chat(_req: dict[str, Any] = req, _rid: Any = req_id) -> None:
                        with cancel_lock:
                            queued_futures.pop(_rid, None)
                            active_rid[0] = _rid
                        send({"event": "started"}, _rid)
                        try:
                            stop = _req.get("stop")
                            if isinstance(stop, str):
                                stop = [stop] if stop else []
                            if _req.get("json_mode"):
                                msgs = _req.get("messages") or []
                                if not msgs:
                                    send({"event": "error", "error": "messages must be non-empty in json_mode"}, _rid)
                                    return
                                last_user = str(msgs[-1].get("content", ""))
                                if _req.get("prefill_json", False):
                                    res = engine.generate_json_prefilled(
                                        last_user,
                                        required_keys=_req.get("required_keys"),
                                        max_tokens=int(_req.get("max_tokens", 192)),
                                    )
                                else:
                                    res = engine.generate_json(
                                        last_user,
                                        required_keys=_req.get("required_keys"),
                                        max_tokens=int(_req.get("max_tokens", 192)),
                                    )
                                content = json.dumps(res["data"], ensure_ascii=False) if res["data"] is not None else res["raw"]
                                send({"event": "chunk", "kind": "content", "delta": content}, _rid)
                                send({"event": "done", "stats": engine.last_stats, "kv_cache": kv.stats(), "json_result": res}, _rid)
                            else:
                                splitter = ThinkSplitter()
                                stop_list = list(engine.default_stop_tokens) + list(stop or [])
                                scrubbers = {
                                    "reasoning": StopTokenFilter(stop_list),
                                    "content": StopTokenFilter(stop_list),
                                }
                                for chunk in engine.stream(
                                    _req["messages"],
                                    max_tokens=int(_req.get("max_tokens", 256)),
                                    temperature=float(_req.get("temperature", 0.2)),
                                    prefix_messages=_req.get("prefix_messages"),
                                    stop=stop,
                                    seed=_req.get("seed"),
                                    tools=_req.get("tools"),
                                    enable_thinking=_req.get("enable_thinking"),
                                    top_p=_req.get("top_p"),
                                    top_k=_req.get("top_k"),
                                    frequency_penalty=_req.get("frequency_penalty"),
                                ):
                                    for kind, text in splitter.feed(chunk):
                                        clean = scrubbers[kind].feed(text)
                                        if clean:
                                            send({"event": "chunk", "kind": kind, "delta": clean}, _rid)
                                for kind, text in splitter.flush():
                                    clean = scrubbers[kind].feed(text)
                                    if clean:
                                        send({"event": "chunk", "kind": kind, "delta": clean}, _rid)
                                for kind, sc in scrubbers.items():
                                    tail = sc.flush()
                                    if tail:
                                        send({"event": "chunk", "kind": kind, "delta": tail}, _rid)
                                send({"event": "done", "stats": engine.last_stats, "kv_cache": kv.stats()}, _rid)
                            engine.start_pending_build()
                        except Exception as e:  # noqa: BLE001
                            if _is_hailo_fatal(e):
                                send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"}, _rid)
                                os._exit(1)
                            send({"event": "error", "error": f"{type(e).__name__}: {e}"}, _rid)
                        finally:
                            with cancel_lock:
                                if active_rid[0] == _rid:
                                    active_rid[0] = None

                    # O1/S-05: run GenAI on genai_exec with per-request cancel tracking
                    send({"event": "queued"}, req_id)
                    with cancel_lock:
                        fut = genai_exec.submit(_run_chat)
                        queued_futures[req_id] = fut
                else:
                    send({"event": "error", "error": f"unknown cmd: {cmd}"})
            except Exception as e:  # noqa: BLE001  (8-C02: a non-fatal error must not kill the worker)
                if _is_hailo_fatal(e):
                    raise
                try:
                    send({"event": "error", "error": f"{type(e).__name__}: {e}"}, req_id if "req_id" in locals() else None)
                except Exception:  # noqa: BLE001
                    pass
    except BaseException as e:  # noqa: BLE001  (SystemExit/KeyboardInterrupt must not run HailoRT destructors)
        if not _is_hailo_fatal(e) and not isinstance(e, (SystemExit, KeyboardInterrupt)) and "req_id" in locals():
            # defensive: the per-line handler above already catches this; never exit on a Python error
            try:
                send({"event": "error", "error": f"{type(e).__name__}: {e}"}, req_id)
            except Exception:  # noqa: BLE001
                pass
            return
        try:
            send({"event": "error", "error": f"worker fatal: {type(e).__name__}: {e}"})
        except Exception:  # noqa: BLE001
            pass
        os._exit(1)
    os._exit(0)


def _find_vision_hef(stem: str) -> str:
    """Resolve a vision HEF by stem under models/vision then models/zoo_bench."""
    for sub in ("vision", "zoo_bench"):
        p = ROOT / "models" / sub / f"{stem}.hef"
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"vision HEF {stem!r} not found under models/vision or models/zoo_bench")


def _decode_image_raw(raw: bytes, max_dim: Optional[int] = None) -> "np.ndarray":
    """P-06/P-07/P-17: Decode raw image bytes (png/jpg) to RGB uint8 via cv2.imdecode first
    (fast + native EXIF orientation), falling back to PIL + ImageOps.exif_transpose.
    """
    from io import BytesIO

    import numpy as np

    try:
        import cv2
        buf = np.frombuffer(raw, dtype=np.uint8)
        flags = cv2.IMREAD_COLOR
        if max_dim is not None and max_dim <= 640 and raw[:2] == b"\xff\xd8":
            wh = _jpeg_header_hw(raw)
            if wh is not None:
                dim = max(wh[0], wh[1])
                if dim // 8 >= max_dim:
                    flags = cv2.IMREAD_REDUCED_COLOR_8
                elif dim // 4 >= max_dim:
                    flags = cv2.IMREAD_REDUCED_COLOR_4
                elif dim // 2 >= max_dim:
                    flags = cv2.IMREAD_REDUCED_COLOR_2
        bgr = cv2.imdecode(buf, flags)
        if bgr is not None:
            return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    except Exception:  # noqa: BLE001
        pass
    from PIL import Image, ImageOps

    img = Image.open(BytesIO(raw))
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:  # noqa: BLE001
        pass
    return np.ascontiguousarray(np.array(img.convert("RGB"), dtype=np.uint8))


def _jpeg_header_hw(raw: bytes) -> Optional[tuple[int, int]]:
    """P-06: fast JPEG SOF parser returning (height, width) without decoding pixels."""
    i = 2
    n = len(raw)
    while i + 9 < n:
        if raw[i] != 0xFF:
            break
        while i < n and raw[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = raw[i]
        i += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
            continue
        if i + 2 > n:
            break
        seglen = (raw[i] << 8) | raw[i + 1]
        if marker in (0xC0, 0xC1, 0xC2) and i + 7 <= n:
            h = (raw[i + 3] << 8) | raw[i + 4]
            w = (raw[i + 5] << 8) | raw[i + 6]
            return h, w
        i += seglen
    return None


def _decode_image_b64(b64: str) -> "np.ndarray":
    """Decode base64 image bytes (png/jpg) to an RGB uint8 numpy array."""
    import base64

    return _decode_image_raw(base64.b64decode(b64))


def _stt_worker_main(backend: str, model: Optional[str], ipc_shm: Optional[str] = None) -> None:
    """Auxiliary STT process (host backends). NEVER opens the VDevice: ctranslate2 natively
    crashes when a VDevice is open in the same process (verified 2026-12-31), so audio runs
    here while the NPU worker keeps the module. JSON-lines IPC on stdin/stdout, os._exit only."""
    try:
        import faulthandler
        faulthandler.enable(all_threads=True)
    except Exception:  # noqa: BLE001
        pass
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except (ValueError, OSError):  # noqa: BLE001
        pass

    send_lock = threading.Lock()

    def send(obj: dict[str, Any], req_id: Any = None) -> None:
        if req_id is not None:
            obj = {"_id": req_id, **obj}
        raw = json.dumps(obj, ensure_ascii=False) + "\n"
        with send_lock:
            sys.stdout.write(raw)
            sys.stdout.flush()

    arena = attach_arena(ipc_shm) if ipc_shm else None  # V5 zero-copy payloads
    try:
        from .transcribe import create_transcriber

        kw: dict[str, Any] = {}
        if backend == "ct2-decode":
            # S2: decode PRE-ENCODED Whisper hidden states from the NPU worker (rule 12:
            # CTranslate2 lives only in this process, which never opens the VDevice)
            if model:
                kw["ct2_dir"] = model
        elif model:
            kw["model"] = model
        tr = create_transcriber(backend, **kw)
        if backend == "ct2-decode" and hasattr(tr, "warmup"):
            tr.warmup()  # eager CT2 load: the first request pays no model-load latency
        send({"event": "ready", "backend": getattr(tr, "backend", backend)})
    except Exception as e:  # noqa: BLE001
        send({"event": "error", "error": f"{type(e).__name__}: {e}"})
        os._exit(1)

    try:
        extra_arenas: dict[str, Any] = {}
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except Exception:  # noqa: BLE001
                send({"event": "error", "error": "bad json"})
                continue
            if req.get("cmd") == "shutdown":
                for a_ in extra_arenas.values():
                    a_.close()
                if arena is not None:
                    arena.close()
                send({"event": "bye"})
                os._exit(0)
            elif req.get("cmd") == "transcribe":
                try:
                    import base64

                    from .transcribe import load_audio

                    if req.get("audio_shm") and arena is not None:
                        audio = bytes(arena.get(req["audio_shm"]))
                    else:
                        audio = base64.b64decode(req.get("audio_b64", ""))
                    pcm = load_audio(audio, str(req.get("filename") or "audio.wav"))
                    stt_task = str(req.get("task") or "transcribe").lower()
                    res = tr.transcribe(pcm, language=str(req.get("language") or "fr"), task=stt_task)
                    send({"event": "transcription", **res})
                except Exception as e:  # noqa: BLE001
                    if _is_hailo_fatal(e):
                        raise  # engine/device unusable: outer handler -> worker fatal -> respawn
                    send({"event": "error", "error": f"{type(e).__name__}: {e}"})
            elif req.get("cmd") == "decode":
                # S2 (`ct2-decode` mode): hidden states from the NPU worker -> CTranslate2
                try:
                    enc_shm = req.get("enc_shm")
                    if enc_shm:
                        import numpy as np

                        encs = []
                        for d in enc_shm:
                            sname = d.get("shm")
                            if arena is not None and sname == arena.name:
                                src = arena
                            else:
                                src = extra_arenas.get(sname)
                                if src is None and sname:
                                    src = attach_arena(sname)
                                    if src is not None:
                                        extra_arenas[sname] = src
                            if src is None:
                                raise RuntimeError(f"cannot attach shm arena {sname!r}")
                            # .copy() is REQUIRED: encs outlive the arena view (CT2 StorageView
                            # keeps them for the whole decode) — Z1 keeps this copy deliberate
                            encs.append(np.frombuffer(src.get(d), dtype=np.float32).copy())
                    else:
                        encs = req.get("enc") or []
                    res = tr.decode_windows(
                        encs,
                        [float(s) for s in (req.get("speech_s") or [])],
                        language=str(req.get("language") or "fr"),
                        task=str(req.get("task") or "transcribe"),
                    )
                    send({"event": "transcription", **res})
                except Exception as e:  # noqa: BLE001
                    send({"event": "error", "error": f"{type(e).__name__}: {e}"})
            else:
                send({"event": "error", "error": f"unknown cmd: {req.get('cmd')}"})
    except BaseException as e:  # noqa: BLE001
        try:
            send({"event": "error", "error": f"stt worker fatal: {type(e).__name__}: {e}"})
        except Exception:  # noqa: BLE001
            pass
        os._exit(1)
    os._exit(0)


class WorkerSupervisor:
    """Owns the single NPU Worker subprocess with watchdog IPC, safe SSE abort & auto-recovery."""

    def __init__(
        self,
        initial_model: Optional[str] = None,
        kv_dir: Optional[str] = None,
        embed_hef: Optional[str] = None,
        embed_tables: Optional[str] = None,
        embed_tokenizer: Optional[str] = None,
        auto_recover: bool = True,
        lora_name: str = "",
        stt_backend: Optional[str] = None,
        stt_model: Optional[str] = None,
        stt_pipeline: str = "auto",
        ipc_arena_mb: float = 96.0,
    ) -> None:
        self._lock = threading.Lock()
        self._stdin_lock = threading.Lock()
        self._mux_lock = threading.Lock()
        # B2: lightweight RW lock — concurrent muxed requests & chat_stream hold shared read
        # access; swap_model / shutdown / respawn acquire exclusive write access.
        self._rw_cond = threading.Condition(threading.Lock())
        self._rw_readers = 0
        self._rw_writer = False
        self._pending: dict[int, "queue.Queue[Optional[str]]"] = {}
        self._next_id = 0
        self._inflight = 0
        self._inflight_lock = threading.Lock()
        self.ipc_arena_mb = ipc_arena_mb
        self._arena = make_arena(ipc_arena_mb) if ipc_arena_mb > 0 else None
        self._proc: Optional[subprocess.Popen[str]] = None
        self._resp_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr_tail: list[str] = []
        self._last_telemetry: dict[str, Any] = {"active_model": None, "telemetry": {}, "kv_cache": {}, "last_stats": {}}
        self.kv_dir = kv_dir
        self.embed_hef = embed_hef
        self.embed_tables = embed_tables
        self.embed_tokenizer = embed_tokenizer
        self.auto_recover = auto_recover
        self.lora_name = lora_name
        self.stt_backend = stt_backend
        self.stt_model = stt_model
        self.stt_pipeline = stt_pipeline if stt_pipeline in ("auto", "on", "off") else "auto"
        self._stt_proc: Optional[subprocess.Popen[str]] = None
        self._stt_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stt_lock = threading.Lock()
        self._queue_depth = 0
        self._queue_lock = threading.Lock()
        self.stt_ready = False
        self._resolve_stt_architecture()
        self.recover_count = 0
        self.active_model: Optional[str] = None
        self.active_path: Optional[str] = None
        self.embedder_ready = False
        self.models = self._discover_models()
        try:
            if initial_model:
                self.swap_model(initial_model)
            elif self.models:
                preferred = next((m for m in self.models if "llama3.2-1b" in m["id"].lower()), self.models[0])
                self.swap_model(preferred["path"])
            elif is_mock():
                self.swap_model("mock-llm.hef")
        except Exception:
            # 6-N09: ensure STT subprocess is never orphaned if initial swap_model fails
            try:
                self._stop_stt_worker_unlocked()
            except Exception:  # noqa: BLE001
                pass
            if self._arena is not None:
                self._arena.close()
                self._arena = None
            raise

    # ---------- model resolution ----------

    def _discover_models(self) -> list[dict[str, Any]]:
        dev = get_device()
        cat = dev.list_models()
        cat = {k: [i for i in v if not str(i.get("name", "")).lower().startswith("smollm2_135m_4l")]
               for k, v in cat.items() if isinstance(v, list)}  # 8-C09: no __prefill/__tbt networks
        # C5 (FULL-AUDIT): include BOTH llm and vlm models so /v1/models, /v1/swap,
        # /v1/vlm/analyze and multimodal /v1/chat/completions resolve VLMs by id.
        out = [
            {"id": item["name"], "kind": "llm", "path": str(ROOT / item["path"]), "size_mb": item["size_mb"]}
            for item in cat.get("llm", [])
        ]
        out.extend(
            {"id": item["name"], "kind": "vlm", "path": str(ROOT / item["path"]), "size_mb": item["size_mb"]}
            for item in cat.get("vlm", [])
        )
        if is_mock() and not out:
            out.append({"id": "mock-llm", "kind": "llm", "path": "mock-llm.hef", "size_mb": 0.0})
        return out

    def _known_model_path(self, name_or_path: str) -> Optional[str]:
        p = Path(name_or_path)
        if p.exists():
            return str(p.resolve())
        for m in self.models:
            if name_or_path in (m["id"], Path(m["path"]).name):
                return m["path"]
        return None

    def resolve_model_path(self, name_or_path: str) -> str:
        p = self._known_model_path(name_or_path)
        return p if p is not None else name_or_path

    def require_model_path(self, name_or_path: str) -> str:
        p = self._known_model_path(name_or_path)
        if p is None:
            if is_mock():
                return name_or_path  # the mock worker accepts any path (CI / dev without hardware)
            raise ModelNotFoundError(
                f"The model `{name_or_path}` does not exist. Available: {', '.join(m['id'] for m in self.models[:8])}"
                + (" ..." if len(self.models) > 8 else "")
            )
        return p

    # ---------- worker IPC ----------

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                line = line.rstrip()
                if line:
                    self._stderr_tail.append(line)
                    if len(self._stderr_tail) > 50:
                        self._stderr_tail.pop(0)
        except Exception:  # noqa: BLE001
            pass

    def _pump_stdout(self, proc: subprocess.Popen[str]) -> None:
        """Reader thread: worker stdout lines -> muxed _pending[req_id] or legacy _resp_q.

        P-02a: extracts `_id` from the JSON prefix slice so 16 MB upscale replies are never
        parsed twice.
        """
        import re as _re

        _id_re = _re.compile(r'^\s*\{\s*"_id"\s*:\s*(\d+)')
        try:
            for line in proc.stdout:
                routed = False
                m = _id_re.match(line[:48])
                if m is not None:
                    rid = int(m.group(1))
                    with self._mux_lock:
                        q = self._pending.get(rid)
                    if q is not None:
                        q.put(line)
                        routed = True
                if not routed:
                    self._resp_q.put(line)
        except Exception:  # noqa: BLE001
            pass
        self._resp_q.put(None)
        with self._mux_lock:
            for q in self._pending.values():
                q.put(None)

    def _read_line(self, timeout_s: float) -> str:
        try:
            line = self._resp_q.get(timeout=timeout_s)
        except queue.Empty:
            raise WorkerTimeout(
                f"NPU worker did not answer within {timeout_s:.0f}s (stalled generation or wedged USB)"
            )
        if line is None:
            raise RuntimeError(_worker_exit_cause(self._proc, self._stderr_tail))
        return line

    def _stop_worker_unlocked(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        try:
            if proc.poll() is None and proc.stdin:
                self._write_stdin({"cmd": "shutdown"})
                proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001
                    pass
        self._proc = None
        self._resp_q = queue.Queue()  # drop any stale lines from the dead worker
        # B2: immediately wake any blocked muxed callers instead of waiting for timeout_s
        with self._mux_lock:
            pending_qs = list(self._pending.values())
            self._pending.clear()
        for q in pending_qs:
            q.put(None)

    def _spawn_worker_unlocked(self, target: str) -> dict[str, Any]:
        self._stderr_tail.clear()
        # R3: -P keeps PYTHONPATH (set below in env) but stops the CWD/script dir from entering
        # sys.path — a planted module there can no longer shadow a stdlib import in the worker
        cmd = [sys.executable, "-P", "-m", "ugen300.server", "--worker", target]
        if self.kv_dir:
            cmd += ["--kv-dir", self.kv_dir]
        if self.embed_hef:
            cmd += ["--embed-hef", self.embed_hef]
        if self.embed_tables:
            cmd += ["--embed-tables", self.embed_tables]
        if self.embed_tokenizer:
            cmd += ["--embed-tokenizer", self.embed_tokenizer]
        if self.lora_name:
            cmd += ["--lora", self.lora_name]
        # B5: forward npu-genai as well as npu-hybrid/mock/npu-ct2/npu-turbo-ct2
        if self.stt_backend in ("npu-hybrid", "mock", "npu-ct2", "npu-turbo-ct2", "npu-genai"):
            cmd += ["--stt-backend", self.stt_backend]
            if self.stt_model:
                cmd += ["--stt-model", self.stt_model]
        if self._arena is not None:
            self._arena.free_all()  # a dead child can no longer hold a reader
            cmd += ["--ipc-shm", self._arena.name]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        # N2 barge-in: a dedicated control pipe (read by a daemon thread in the worker)
        # because the worker's main loop cannot read stdin while it streams a chat.
        abort_r, abort_w = os.pipe()
        popen_extra: dict[str, Any]
        if os.name == "nt":
            import msvcrt

            abort_handle = msvcrt.get_osfhandle(abort_r)
            os.set_handle_inheritable(abort_handle, True)  # pipe handles are non-inheritable by default
            # the child inherits the raw Windows HANDLE; it converts it back to an fd with
            # msvcrt.open_osfhandle (an fd number from the parent is meaningless there)
            cmd += ["--abort-fd", str(abort_handle)]
            popen_extra = {"close_fds": False}
        else:
            os.set_inheritable(abort_r, True)
            cmd += ["--abort-fd", str(abort_r)]
            popen_extra = {"pass_fds": (abort_r,)}
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
            **popen_extra,
        )
        os.close(abort_r)  # keep only the write end here
        if getattr(self, "_abort_w", None) is not None:
            try:
                os.close(self._abort_w)
            except OSError:
                pass
        self._abort_w = abort_w
        self._resp_q = queue.Queue()
        threading.Thread(target=self._pump_stdout, args=(proc,), daemon=True).start()
        threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True).start()
        try:
            line = self._read_line(GEN_FIRST_LINE_TIMEOUT_S)  # model load can take minutes on large HEFs
        except WorkerTimeout:
            self._proc = proc
            self._stop_worker_unlocked()
            raise
        msg = json.loads(line)
        if msg.get("event") != "ready":
            self._proc = proc
            self._stop_worker_unlocked()
            raise RuntimeError(f"Worker init error: {msg}")
        self._proc = proc
        self.active_model = msg.get("model")
        self.active_path = target
        self.embedder_ready = bool(msg.get("embedder_ready", False))
        self._last_telemetry = {
            "active_model": self.active_model,
            "embedder_ready": self.embedder_ready,
            "telemetry": msg.get("telemetry", {}),
            "kv_cache": {},
            "last_stats": {},
            "recover_count": self.recover_count,
        }
        return msg

    def _ensure_worker_unlocked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        if self.auto_recover and self.active_path:
            self.recover_count += 1
            self._stop_worker_unlocked()
            self._spawn_worker_unlocked(self.active_path)
            return
        raise RuntimeError("No active NPU worker")

    # ---------- public operations ----------

    def _acquire_read(self) -> None:
        with self._rw_cond:
            while self._rw_writer:
                self._rw_cond.wait()
            self._rw_readers += 1

    def _release_read(self) -> None:
        with self._rw_cond:
            self._rw_readers -= 1
            if self._rw_readers == 0:
                self._rw_cond.notify_all()

    def _acquire_write(self) -> None:
        with self._rw_cond:
            while self._rw_writer or self._rw_readers > 0:
                self._rw_cond.wait()
            self._rw_writer = True

    def _release_write(self) -> None:
        with self._rw_cond:
            self._rw_writer = False
            self._rw_cond.notify_all()

    def _validate_swap_target(self, target: str) -> None:
        """6-C07 / 7-C06 (R-04): validate swap target by HEF content BEFORE stopping a healthy worker."""
        p = Path(target)
        if p.suffix.lower() != ".hef":
            raise SwapValidationError(f"Target must be a .hef file: {target}")
        if p.name.lower().startswith("whisper"):
            raise SwapValidationError(f"Target HEF is a Speech2Text model, not an LLM/VLM: {p.name}")
        norm_parts = {part.lower() for part in p.parts}
        if ("zoo_bench" in norm_parts or "vision" in norm_parts) and "genai" not in norm_parts:
            raise SwapValidationError(f"Target HEF is not a GenAI LLM/VLM model: {p.name}")
        # 8-C09: the content check comes FIRST whenever the file exists; the directory heuristic above
        # only runs for a path that cannot be opened (mock / CI). A name-based catalogue match
        # ("smollm" in a network name) accepted SmolLM2-135M, whose HEF has NO __prefill/__tbt
        # GenAI networks: the swap then killed the healthy worker and left no resident model.
        if p.is_file():
            try:
                from hailo_platform import HEF
            except ImportError:
                return  # no parser in this environment (mock build): nothing more to verify
            try:
                ng_names = [n.lower() for n in HEF(str(p)).get_network_group_names()]
            except Exception as e:  # noqa: BLE001
                raise SwapValidationError(f"Invalid or unreadable HEF ({p.name}): {e}") from e
            joined = " ".join(ng_names)
            if "__prefill" not in joined or "__tbt" not in joined:
                raise SwapValidationError(
                    f"Target HEF is not a GenAI LLM/VLM model (needs __prefill + __tbt networks, got {ng_names}): {p.name}")
        elif is_mock():
            return

    def swap_model(self, name_or_path: str, lora_name: Optional[str] = None) -> dict[str, Any]:
        target = self.require_model_path(name_or_path)
        if Path(target).name.lower().startswith("smollm2_135m_4l"):
            raise SwapValidationError("smollm2_135m_4L is not a GenAI LLM (no __prefill/__tbt networks): it cannot be resident")
        self._validate_swap_target(target)
        self._acquire_write()
        try:
            with self._lock:
                # S-22: idempotent — skip double respawn if another caller already swapped to target
                if (
                    self._proc is not None
                    and self._proc.poll() is None
                    and target == self.active_path
                    and (lora_name is None or str(lora_name) == self.lora_name)
                ):
                    return {"event": "ready", "model": self.active_model, "embedder_ready": self.embedder_ready, "reused": True}
                old_lora = self.lora_name
                old_path = self.active_path
                old_model = self.active_model
                if lora_name is not None:
                    self.lora_name = str(lora_name)
                self._stop_worker_unlocked()
                try:
                    return self._spawn_worker_unlocked(target)
                except Exception:
                    self.lora_name = old_lora
                    self.active_path = old_path
                    self.active_model = old_model
                    # 8-C09: a failed swap must not leave NO resident model -> respawn the previous one
                    try:
                        self._spawn_worker_unlocked(old_path)
                    except Exception as e2:  # noqa: BLE001
                        print(f"[ugen300] rollback respawn failed too: {type(e2).__name__}: {e2}", file=sys.stderr, flush=True)
                    raise
        finally:
            self._release_write()

    def _alloc_req(self) -> tuple[int, "queue.Queue[Optional[str]]"]:
        with self._mux_lock:
            self._next_id += 1
            rid = self._next_id
            q: "queue.Queue[Optional[str]]" = queue.Queue()
            self._pending[rid] = q
            return rid, q

    def _free_req(self, rid: int) -> None:
        with self._mux_lock:
            self._pending.pop(rid, None)

    def _write_stdin(self, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._stdin_lock:
            proc = self._proc
            if proc is None or proc.stdin is None:
                raise RuntimeError("No active NPU worker")
            proc.stdin.write(raw)
            proc.stdin.flush()

    def _read_q(self, q: "queue.Queue[Optional[str]]", timeout_s: float) -> str:
        try:
            line = q.get(timeout=timeout_s)
        except queue.Empty:
            raise WorkerTimeout(
                f"NPU worker did not answer within {timeout_s:.0f}s (stalled generation or wedged USB)"
            )
        if line is None:
            raise RuntimeError(_worker_exit_cause(self._proc, self._stderr_tail))
        return line

    def _read_q_alive(self, q: "queue.Queue[Optional[str]]", timeout_s: float,
                      is_alive: Optional[Callable[[], bool]], rid: Any) -> str:
        """_read_q polled in 250 ms slices: when `is_alive()` turns False (peer gone) the request is
        cancelled by _id and ClientGoneError is raised instead of letting the NPU finish for nobody."""
        deadline = time.monotonic() + timeout_s
        last_poll = 0.0
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise WorkerTimeout(
                    f"NPU worker did not answer within {timeout_s:.0f}s (stalled generation or wedged USB)"
                )
            # the peer is polled on EVERY turn (at most every 250 ms), not only when the queue is
            # empty: during decode a chunk arrives every ~90 ms and the Empty branch never ran
            # (measured on the module: a 200-token generation ran to its end after the client left)
            if is_alive is not None and time.monotonic() - last_poll >= 0.25:
                last_poll = time.monotonic()
                try:
                    gone = not is_alive()
                except Exception:  # noqa: BLE001
                    gone = False
                if gone:
                    self.cancel(rid)
                    self._drain_after_cancel(q)
                    raise ClientGoneError("client disconnected") from None
            try:
                line = q.get(timeout=min(rem, 0.25))
                break
            except queue.Empty:
                continue
        if line is None:
            raise RuntimeError(_worker_exit_cause(self._proc, self._stderr_tail))
        return line

    def _drain_after_cancel(self, q: "queue.Queue[Optional[str]]", budget_s: float = 3.0) -> bool:
        """After a cancel: consume the remainder so the IPC stays synchronized. False = worker stopped."""
        deadline = time.monotonic() + budget_s
        drained = False
        try:
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                ev = json.loads(self._read_q(q, max(0.05, rem))).get("event")
                if ev in ("done", "error"):
                    drained = True
                    break
        except Exception:  # noqa: BLE001
            drained = False
        if not drained:
            self._stop_worker_unlocked()  # the reply stream lost sync: respawn (same rule as chat_stream)
        return drained

    def _worker_request_mux(self, payload: dict[str, Any], event: str, timeout_s: float,
                            is_alive: Optional[Callable[[], bool]] = None) -> dict[str, Any]:
        """O1/B2/P-14: multiplexed IPC request — runs alongside chat_stream, synchronized against swap_model.
        8-N01: `is_alive` lets long non-stream calls (completions, vlm_analyze) be cancelled on disconnect."""
        track_busy = payload.get("cmd") != "telemetry"
        self._acquire_read()
        if track_busy:
            with self._inflight_lock:
                self._inflight += 1
        try:
            if self._proc is None or self._proc.poll() is not None:
                with self._lock:
                    self._ensure_worker_unlocked()
            rid, q = self._alloc_req()
            try:
                self._write_stdin({"_id": rid, **payload})
                msg = json.loads(self._read_q_alive(q, timeout_s, is_alive, rid))
                if msg.get("event") != event:
                    raise RuntimeError(msg.get("error", f"{event} failed"))
                msg.pop("_id", None)
                msg.pop("event", None)  # 8-F01: IPC bookkeeping never reaches an HTTP body
                return msg
            finally:
                self._free_req(rid)
        finally:
            if track_busy:
                with self._inflight_lock:
                    self._inflight = max(0, self._inflight - 1)
            self._release_read()

    def set_clock(self, mhz: int) -> dict[str, Any]:
        """S-01: set Hailo-10H NNC clock inside the worker (never open a 2nd VDevice in supervisor)."""
        return self._worker_request_mux({"cmd": "set_clock", "mhz": int(mhz)}, event="clock", timeout_s=15.0)

    def tokenize(self, text: str) -> dict[str, Any]:
        """D-03: tokenize text via the resident GenAI model (2048-token budget planning)."""
        return self._worker_request_mux({"cmd": "tokenize", "text": text}, event="tokens", timeout_s=15.0)

    def complete(self, prompt: str, suffix: Optional[str] = None, max_tokens: int = 128,
                 temperature: float = 0.2, stop: Optional[list[str]] = None,
                 is_alive: Optional[Callable[[], bool]] = None) -> dict[str, Any]:
        """D-03: raw completion / FIM via the resident LLMEngine."""
        payload: dict[str, Any] = {
            "cmd": "complete", "prompt": prompt, "max_tokens": int(max_tokens),
            "temperature": float(temperature), "stop": stop,
        }
        if suffix is not None:
            payload["suffix"] = str(suffix)
        return self._worker_request_mux(payload, event="completion", timeout_s=GEN_FIRST_LINE_TIMEOUT_S,
                                        is_alive=is_alive)

    def embed(self, inputs: list[str] | str) -> list[list[float]]:
        return self._worker_request_mux({"cmd": "embed", "input": inputs}, event="embeddings", timeout_s=120.0)["data"]

    def multimodal_embed(self, mode: str = "text", texts: Optional[list[str] | str] = None,
                         image_b64: str = "") -> dict[str, Any]:
        """X3: SigLIP-2 dual-tower multimodal embedding (image or text, 768-D)."""
        import base64

        payload: dict[str, Any] = {"cmd": "multimodal_embed", "mode": mode}
        desc = None
        if mode == "image":
            desc = self._put_rgb(image_b64, max_dim=512)
            if desc is None and image_b64:
                desc = self._put_payload(base64.b64decode(image_b64))
            if desc is not None:
                payload["img_shm"] = desc
            else:
                payload["image_b64"] = image_b64
        else:
            payload["input"] = texts if texts is not None else []
        try:
            return self._worker_request_mux(payload, event="multimodal_embeddings", timeout_s=120.0)
        finally:
            self._release_payload(desc)

    # ---------- STT architecture ----------

    def _resolve_stt_architecture(self) -> None:
        """Choose where audio runs:
        - host backends -> dedicated process that never opens the VDevice (ctranslate2 and an
          open VDevice natively crash in one process — verified 2026-12-31);
        - npu-hybrid    -> inside the NPU worker, with the torch (hf) decoder, since torch is
          the only decoder proven to coexist with GenAI inference;
        - mock          -> inside the NPU worker (CI stub).
        """
        if self.stt_backend is None:
            try:
                import faster_whisper  # noqa: F401
                self.stt_backend = "host"
            except ImportError:
                self.stt_backend = "mock"
        if self.stt_backend in ("host", "faster-whisper", "fw", "npu-ct2", "npu-turbo-ct2"):
            # npu-ct2 spawns the STT process too (in ct2-decode mode): it holds the only
            # CTranslate2 copy, the NPU worker holds the device — rule 12 respected on both sides
            try:
                self._spawn_stt_worker_unlocked()
            except Exception as e:  # noqa: BLE001
                self.stt_backend = "mock"  # fall back to the NPU-worker mock stub
                print(f"[ugen300] STT process unavailable ({e}); /v1/audio/transcriptions will answer mock",
                      file=sys.stderr, flush=True)

    def _spawn_stt_worker_unlocked(self) -> None:
        proc_backend = "ct2-decode" if self.stt_backend in ("npu-ct2", "npu-turbo-ct2") else self.stt_backend
        # R3: -P + explicit PYTHONPATH (see _spawn_worker_unlocked)
        cmd = [sys.executable, "-P", "-m", "ugen300.server", "--stt-worker", proc_backend]
        stt_model = self.stt_model
        if not stt_model and self.stt_backend == "npu-turbo-ct2":
            from .transcribe import DEFAULT_TURBO_CT2
            stt_model = str(DEFAULT_TURBO_CT2)
        if stt_model:
            cmd += ["--stt-model", stt_model]
        if self._arena is not None:
            # S-13: NEVER call self._arena.free_all() here — in-flight vision/VLM requests share this arena!
            cmd += ["--ipc-shm", self._arena.name]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
        stt_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stt_q = stt_q

        def _drain_stt_stderr():
            import collections

            stt_tail = getattr(self, "_stt_stderr_tail", None)
            if stt_tail is None:
                stt_tail = collections.deque(maxlen=50)
                self._stt_stderr_tail = stt_tail
            try:
                for ln in proc.stderr:
                    try:
                        ln = ln.rstrip()
                        if ln:
                            stt_tail.append(f"[stt] {ln}")
                    except Exception:  # noqa: BLE001
                        continue
            except Exception:  # noqa: BLE001
                pass

        self._stt_stderr_tail = getattr(self, "_stt_stderr_tail", None) or __import__("collections").deque(maxlen=50)
        threading.Thread(target=_drain_stt_stderr, daemon=True).start()

        # 7-R03: capture LOCAL stt_q so an old dying pump can never push None into a new worker's queue
        def pump(_q: "queue.Queue[Optional[str]]" = stt_q):
            try:
                for line in proc.stdout:
                    _q.put(line)
            except Exception:  # noqa: BLE001
                pass
            _q.put(None)

        threading.Thread(target=pump, daemon=True).start()
        line = None
        try:
            line = stt_q.get(timeout=120.0)
        except queue.Empty:
            pass
        msg = json.loads(line) if line else {}
        if msg.get("event") != "ready":
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"STT worker failed to start: {str(msg)[:200]}")
        self._stt_proc = proc
        self.stt_ready = True

    # Z2: decode+letterbox-free RGB cap for the supervisor-side path (4K = 24.9 MB passes;
    # beyond that the RGB would crowd the 96 MB arena for little gain — fall back to JPEG)
    RGB_ARENA_MAX_BYTES = 32 * 1024 * 1024

    def _put_rgb(self, image_b64: str, max_dim: Optional[int] = None) -> Optional[dict[str, Any]]:
        """Z2/O4/P-06/P-07/P-17: decode image in SUPERVISOR via unified _decode_image_raw."""
        if not image_b64 or self._arena is None or os.environ.get("UGEN_Z2", "1") == "0":
            return None  # UGEN_Z2=0: A/B switch back to JPEG-in-arena (worker-side PIL)
        try:
            import base64

            raw = base64.b64decode(image_b64)
            arr = _decode_image_raw(raw, max_dim=max_dim)
            if arr.nbytes > self.RGB_ARENA_MAX_BYTES:
                return None
            desc = self._put_payload(arr)
            if desc is not None:
                desc["rgb_shape"] = [int(arr.shape[0]), int(arr.shape[1]), 3]
            return desc
        except Exception:  # noqa: BLE001 — any failure: the base64 path still works
            return None

    def _put_rgb_raw(self, raw: bytes, max_dim: Optional[int] = None) -> Optional[dict[str, Any]]:
        """P-08: decode raw JPEG/PNG bytes directly into the shared-memory arena (zero base64 round-trip)."""
        if not raw or self._arena is None or os.environ.get("UGEN_Z2", "1") == "0":
            return None
        try:
            arr = _decode_image_raw(raw, max_dim=max_dim)
            if arr.nbytes > self.RGB_ARENA_MAX_BYTES:
                return None
            desc = self._put_payload(arr)
            if desc is not None:
                desc["rgb_shape"] = [int(arr.shape[0]), int(arr.shape[1]), 3]
            return desc
        except Exception:  # noqa: BLE001
            return None

    def vision_infer(self, hef_stem: str, image_b64: str, score_thresh: float = 0.25,
                     task: str = "detect", embed: bool = False, out_format: str = "png",
                     ocr_det: str = "full", preset: str = "", draw: bool = False,
                     image_raw: Optional[bytes] = None,
                     timeout_s: float | None = None) -> dict[str, Any]:
        """V1/P-08/D-07 business-vision tasks (detect/pose/face/segment/depth/restore/ocr/hand)."""
        payload: dict[str, Any] = {
            "cmd": "vision_infer", "hef": hef_stem,
            "score_thresh": score_thresh, "task": task, "embed": bool(embed),
            "out_format": out_format, "ocr_det": ocr_det, "preset": preset, "draw": bool(draw),
        }
        import base64

        dct_max_dim = 640 if task in ("detect", "pose", "segment", "depth", "clip_embed", "hand") else None
        if image_raw is not None:
            desc = self._put_rgb_raw(image_raw, max_dim=dct_max_dim)
            if desc is None:
                desc = self._put_payload(image_raw)
        else:
            desc = self._put_rgb(image_b64, max_dim=dct_max_dim)
            if desc is None and image_b64:
                desc = self._put_payload(base64.b64decode(image_b64))
        if desc is not None:
            payload["img_shm"] = desc
        else:
            payload["image_b64"] = image_b64 if image_b64 else (base64.b64encode(image_raw).decode("ascii") if image_raw else "")
        try:
            return self._worker_request_mux(payload, event="vision",
                                            timeout_s=timeout_s or max(GEN_LINE_STALL_TIMEOUT_S, 120.0))
        finally:
            self._release_payload(desc)

    def vlm_analyze(self, image_b64: str, question: str, max_tokens: int = 128,
                    temperature: float = 0.2, reuse_hot: bool = True) -> dict[str, Any]:
        """VLM analysis against the currently resident VLM (hot-swapped via /v1/swap)."""
        import base64

        payload = {
            "cmd": "vlm_analyze", "question": question,
            "max_tokens": max_tokens, "temperature": temperature, "reuse_hot": bool(reuse_hot),
        }
        desc = self._put_rgb(image_b64)
        if desc is None and image_b64:
            desc = self._put_payload(base64.b64decode(image_b64))
        if desc is not None:
            payload["img_shm"] = desc
        else:
            payload["image_b64"] = image_b64
        try:
            return self._worker_request_mux(payload, event="vlm", timeout_s=GEN_FIRST_LINE_TIMEOUT_S)
        finally:
            self._release_payload(desc)

    def vlm_stream(self, image_b64: str, question: str, max_tokens: int = 128,
                   temperature: float = 0.2, clear: bool = True,
                   videos_b64: Optional[list[list[str]]] = None,
                   is_alive: Optional[Callable[[], bool]] = None) -> Iterator[dict[str, Any]]:
        """X1: real token-by-token VLM streaming via multiplexed worker IPC."""
        import base64

        payload: dict[str, Any] = {
            "cmd": "vlm_stream", "question": question,
            "max_tokens": max_tokens, "temperature": temperature, "clear": bool(clear),
        }
        if videos_b64:
            payload["videos_b64"] = videos_b64
        desc = self._put_rgb(image_b64, max_dim=1024) if image_b64 else None  # 8-O06: VLM input is 448 px
        if desc is None and image_b64:
            desc = self._put_payload(base64.b64decode(image_b64))
        if desc is not None:
            payload["img_shm"] = desc
        elif image_b64:
            payload["image_b64"] = image_b64
        self._acquire_read()
        self._enter_queue()
        entered = False
        try:
            with self._lock:
                self._leave_queue()
                entered = True
                self._ensure_worker_unlocked()
                rid, q = self._alloc_req()
                finished = False
                try:
                    self._write_stdin({"_id": rid, **payload})
                    first = True
                    while True:
                        try:
                            line = self._read_q_alive(q, GEN_FIRST_LINE_TIMEOUT_S if first else GEN_LINE_STALL_TIMEOUT_S,
                                                      is_alive, rid)
                        except ClientGoneError:
                            finished = True
                            raise
                        first = False
                        msg = json.loads(line)
                        ev = msg.get("event")
                        if ev in ("done", "error"):
                            finished = True
                        yield msg
                        if finished:
                            break
                finally:
                    # S-23: abort & drain on client disconnect so VLM stops generating into the void
                    if not finished and self._proc is not None and self._proc.poll() is None:
                        # 6-C01 (S-05): cancel only this request by _id instead of global pipe abort
                        if not self.cancel(rid):
                            self.abort()
                        self._drain_after_cancel(q)  # 8-C07: a lost reply stream respawns the worker
                    self._free_req(rid)
        finally:
            if not entered:
                self._leave_queue()
            self._release_payload(desc)
            self._release_read()

    def vlm_followup(self, question: str, max_tokens: int = 128,
                     temperature: float = 0.2) -> dict[str, Any]:
        """N3: text-only follow-up on the image already encoded in the resident VLM's context."""
        payload = {"cmd": "vlm_followup", "question": question,
                   "max_tokens": max_tokens, "temperature": temperature}
        return self._worker_request_mux(payload, event="vlm", timeout_s=GEN_FIRST_LINE_TIMEOUT_S)

    def _worker_request(self, payload: dict[str, Any], event: str, timeout_s: float) -> dict[str, Any]:
        return self._worker_request_mux(payload, event=event, timeout_s=timeout_s)

    def rerank(self, query: str, documents: list[str], top_n: int = 0,
               timeout_s: float | None = None) -> dict[str, Any]:
        """E6/O1: cross-encoder rerank on the NPU (runs alongside an active chat_stream)."""
        return self._worker_request_mux({
            "cmd": "rerank", "query": query, "documents": documents, "top_n": int(top_n),
        }, event="rerank", timeout_s=timeout_s or max(GEN_LINE_STALL_TIMEOUT_S, 300.0))

    def _stt_transcribe_batch(self, audio: bytes, filename: str, language: str,
                              timeout_s: float, task: str = "transcribe") -> dict[str, Any]:
        """2.2 batch STT: one `stt_encode` on the NPU worker, then a single CT2 `decode` carrying
        all windows (decode_windows joins/dedups internally). Wins on npu-ct2 Small, where the
        encode is so fast (~88 ms/window) that per-window IPC dispatch dominates."""
        import base64

        t_wall0 = time.perf_counter()
        audio_desc = self._put_payload(audio)
        enc_payload: dict[str, Any] = {"cmd": "stt_encode", "filename": filename}
        if audio_desc is not None:
            enc_payload["audio_shm"] = audio_desc
        else:
            enc_payload["audio_b64"] = base64.b64encode(audio).decode("ascii")
        enc_msg: dict[str, Any] = {}
        msg_d: dict[str, Any] = {}
        try:
            self._acquire_read()
            try:
                with self._lock:
                    self._ensure_worker_unlocked()
                rid, q = self._alloc_req()
                try:
                    self._write_stdin({"_id": rid, **enc_payload})
                    while True:
                        ev = json.loads(self._read_q(q, timeout_s=timeout_s))
                        etype = ev.get("event")
                        if etype == "stt_embeddings":
                            enc_msg = ev
                            break
                        if etype == "error":
                            raise RuntimeError(ev.get("error", "stt_encode failed"))
                finally:
                    self._free_req(rid)
            finally:
                self._release_read()

            dec_payload: dict[str, Any] = {
                "cmd": "decode",
                "speech_s": [float(s) for s in (enc_msg.get("speech_s") or [])],
                "language": language,
                "task": task,
            }
            if enc_msg.get("enc_shm") is not None:
                dec_payload["enc_shm"] = enc_msg["enc_shm"]
            else:
                dec_payload["enc"] = enc_msg.get("enc") or []

            with self._stt_lock:
                if self._stt_proc is None or self._stt_proc.poll() is not None:
                    self._spawn_stt_worker_unlocked()
                assert self._stt_proc and self._stt_proc.stdin
                self._stt_proc.stdin.write(json.dumps(dec_payload) + "\n")
                self._stt_proc.stdin.flush()
                try:
                    line = self._stt_q.get(timeout=timeout_s)
                except queue.Empty:
                    self._stop_stt_worker_unlocked()  # S-19: kill wedged STT worker so stale replies never bleed
                    raise WorkerTimeout(f"STT decode did not answer within {timeout_s:.0f}s")
                msg_d = json.loads(line) if line else {}
                if msg_d.get("event") != "transcription":
                    raise RuntimeError(msg_d.get("error", "decode failed"))
        finally:
            self._release_payload(audio_desc)

        wall_s = time.perf_counter() - t_wall0
        audio_s = float(enc_msg.get("audio_s") or 0.0)
        return {
            "text": str(msg_d.get("text") or ""),
            "backend": msg_d.get("backend") or self.stt_backend,
            "audio_s": audio_s,
            "windows": int(msg_d.get("windows") or len(dec_payload["speech_s"])),
            "s": round(wall_s, 3),
            "x_rt": round(audio_s / max(1e-6, wall_s), 2) if audio_s else None,
            "stages": {
                "encode_s": enc_msg.get("encode_s"),
                "decode_s": msg_d.get("s"),
                "encode_backend": enc_msg.get("backend"),
                "pipelined": False,
                "mode": "batch",
            },
            "language": language,
        }

    @staticmethod
    def _normalize_language(language: Optional[str]) -> str:
        """8-R03: 'FR'/'fr_fr'/'auto'/None -> a code the STT backends accept (engine helper when present)."""
        lang = "" if language is None else str(language).strip()
        try:
            from .stt import normalize_language  # engine-side normalizer; defensive import

            out = normalize_language(lang or None)
            if out:
                lang = str(out)
        except Exception:  # noqa: BLE001
            pass
        if lang.lower() in ("", "auto", "none"):
            return "auto"
        return lang.lower().replace("_", "-").split("-")[0] or "auto"

    def _stt_stderr_note(self) -> str:
        """8-R08: last lines of the STT process stderr, for the error body (never empty after a spawn)."""
        try:
            import collections

            tail = self.__dict__.get("_stt_stderr_tail")
            if tail is None:
                tail = collections.deque(maxlen=50)
                self._stt_stderr_tail = tail
            return (" | " + " / ".join(list(tail)[-3:])) if len(tail) else ""
        except Exception:  # noqa: BLE001
            return ""

    def _stop_stt_worker_unlocked(self) -> None:
        """S-19: kill and clean up the auxiliary STT process so late replies never serve the next caller."""
        proc = self._stt_proc
        self._stt_proc = None
        self.stt_ready = False
        self._stt_q = queue.Queue()
        if proc is None:
            return
        try:
            proc.kill()
            proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:  # noqa: BLE001
                    pass

    def transcribe(self, audio: bytes, filename: str = "audio.wav", language: str = "fr",
                   task: str = "transcribe") -> dict[str, Any]:
        """Speech-to-text (OpenAI-style response data). Host backends run in the dedicated STT
        process (safe alongside LLM streaming); npu-hybrid/npu-genai/mock run in the NPU worker."""
        import base64

        # 8-C10: validate for EVERY backend (the host path fell through to mock on bad input)
        task = str(task or "transcribe").strip().lower()
        if task not in ("transcribe", "translate"):
            raise UnsupportedTaskError(f"unsupported task '{task}' (expected transcribe or translate)")
        language = self._normalize_language(language)
        timeout_s = min(max(GEN_FIRST_LINE_TIMEOUT_S, 120.0) + len(audio) / (250 * 1024), 900.0)  # bounded deadline

        if self.stt_backend in ("npu-ct2", "npu-turbo-ct2"):
            # 2.2 adaptive routing (`--stt-pipeline auto|on|off`): pipelined window stream only
            # for npu-turbo-ct2 on clips > 10 s; npu-ct2 Small and short clips take the batch
            # path (single stt_encode + one CT2 decode). "on" = always pipeline (A3 behaviour,
            # reproducible benchmarks); "off" = always batch.
            want_stream = self.stt_pipeline == "on" or (
                self.stt_pipeline == "auto"
                and self.stt_backend == "npu-turbo-ct2"
                and _estimate_audio_seconds(audio, filename) > STT_PIPELINE_MIN_S
            )
            if not want_stream:
                return self._stt_transcribe_batch(audio, filename, language, timeout_s, task=task)

            # S2/A3 pipelined split pipeline: NPU worker streams each encoded window
            # (stt_encode_stream) while the STT process overlaps CTranslate2 decode on a
            # companion thread (rule 12: CT2 stays strictly out of the NPU process).
            from .stt import join_windows_dedup

            t_wall0 = time.perf_counter()
            audio_desc = self._put_payload(audio)
            enc_payload: dict[str, Any] = {"cmd": "stt_encode_stream", "filename": filename}
            if audio_desc is not None:
                enc_payload["audio_shm"] = audio_desc
            else:
                enc_payload["audio_b64"] = base64.b64encode(audio).decode("ascii")

            win_q: queue.Queue[Optional[dict[str, Any]]] = queue.Queue()
            dec_results: list[tuple[int, str]] = []
            dec_err: list[BaseException] = []
            dec_meta: dict[str, Any] = {"decode_s": 0.0, "backend": None}

            def _decode_loop() -> None:
                t_dec = 0.0
                try:
                    with self._stt_lock:
                        if self._stt_proc is None or self._stt_proc.poll() is not None:
                            self._spawn_stt_worker_unlocked()
                        while True:
                            item = win_q.get()
                            if item is None:
                                break
                            idx = int(item["index"])
                            payload: dict[str, Any] = {
                                "cmd": "decode",
                                "speech_s": [float(item.get("speech_s") or 0.0)],
                                "language": language,
                                "task": task,
                            }
                            if item.get("enc_shm") is not None:
                                payload["enc_shm"] = [item["enc_shm"]]
                            else:
                                payload["enc"] = [item.get("enc", "")]
                            td0 = time.perf_counter()
                            self._stt_proc.stdin.write(json.dumps(payload) + "\n")
                            self._stt_proc.stdin.flush()
                            try:
                                line = self._stt_q.get(timeout=timeout_s)
                            except queue.Empty:
                                self._stop_stt_worker_unlocked()  # S-19
                                raise WorkerTimeout(f"STT decode did not answer within {timeout_s:.0f}s")
                            t_dec += time.perf_counter() - td0
                            msg_d = json.loads(line) if line else {}
                            if msg_d.get("event") != "transcription":
                                raise RuntimeError(msg_d.get("error", "decode failed"))
                            dec_meta["backend"] = msg_d.get("backend")
                            dec_results.append((idx, str(msg_d.get("text") or "")))
                except BaseException as exc:  # noqa: BLE001
                    dec_err.append(exc)
                finally:
                    dec_meta["decode_s"] = round(t_dec, 3)

            dec_thread = threading.Thread(target=_decode_loop, daemon=True)
            dec_thread.start()
            done_msg: dict[str, Any] = {}
            try:
                self._acquire_read()
                try:
                    with self._lock:
                        self._ensure_worker_unlocked()
                    rid, q = self._alloc_req()
                    try:
                        self._write_stdin({"_id": rid, **enc_payload})
                        while True:
                            raw = self._read_q(q, timeout_s=timeout_s)
                            ev = json.loads(raw)
                            etype = ev.get("event")
                            if etype == "stt_window":
                                win_q.put(ev)
                            elif etype == "stt_stream_done":
                                done_msg = ev
                                break
                            elif etype == "error":
                                raise RuntimeError(ev.get("error", "stt_encode_stream failed"))
                    finally:
                        self._free_req(rid)
                finally:
                    self._release_read()
            finally:
                win_q.put(None)
                dec_thread.join(timeout=timeout_s + 5.0)
                self._release_payload(audio_desc)

            if dec_err:
                raise dec_err[0]
            dec_results.sort(key=lambda pair: pair[0])
            text = join_windows_dedup([t for _, t in dec_results])
            wall_s = time.perf_counter() - t_wall0
            audio_s = float(done_msg.get("audio_s") or 0.0)
            return {
                "text": text,
                "backend": dec_meta.get("backend") or self.stt_backend,
                "audio_s": audio_s,
                "windows": int(done_msg.get("n_windows") or len(dec_results)),
                "s": round(wall_s, 3),
                "x_rt": round(audio_s / max(1e-6, wall_s), 2) if audio_s else None,
                "stages": {
                    "encode_s": done_msg.get("encode_s"),
                    "decode_s": dec_meta.get("decode_s"),
                    "encode_backend": done_msg.get("backend"),
                    "pipelined": True,
                },
                "language": language,
            }

        breaker_open = self._stt_breaker_open()
        if (self._stt_proc is not None or self.stt_backend == "host") and not breaker_open:
            audio_desc = self._put_payload(audio)
            payload: dict[str, Any] = {"cmd": "transcribe", "filename": filename, "language": language, "task": task}
            if audio_desc is not None:
                payload["audio_shm"] = audio_desc
            else:
                payload["audio_b64"] = base64.b64encode(audio).decode("ascii")
            try:
                with self._stt_lock:
                    # 7-R03: respawn host STT worker if it was killed after a prior timeout/EOF
                    # instead of silently falling through to the NPU worker path.
                    if self._stt_proc is None or self._stt_proc.poll() is not None:
                        self._spawn_stt_worker_unlocked()
                    assert self._stt_proc and self._stt_proc.stdin
                    self._stt_proc.stdin.write(json.dumps(payload) + "\n")
                    self._stt_proc.stdin.flush()
                    try:
                        line = self._stt_q.get(timeout=timeout_s)
                    except queue.Empty:
                        self._stop_stt_worker_unlocked()  # S-19/6-C09: kill wedged STT worker so stale replies never bleed
                        raise WorkerTimeout(f"STT worker did not answer within {timeout_s:.0f}s")
                    if not line:
                        self._stop_stt_worker_unlocked()
                        raise RuntimeError("STT worker closed unexpectedly (EOF)" + self._stt_stderr_note())
                    try:
                        msg = json.loads(line)
                    except ValueError as e:
                        self._stop_stt_worker_unlocked()  # 8-R08: garbage on stdout = wedged STT process
                        raise RuntimeError(f"STT worker sent invalid JSON ({e})" + self._stt_stderr_note()) from e
                    if msg.get("event") != "transcription":
                        raise RuntimeError(str(msg.get("error") or "transcription failed") + self._stt_stderr_note())
                    msg.pop("_id", None)
                    msg.pop("event", None)
                    self.__dict__["_stt_failures"] = 0  # 8-N03: a success closes the breaker
                    return msg
            except (WorkerTimeout, RuntimeError) as e:  # 8-N03: circuit breaker on the host STT process
                self._stt_record_failure(type(e).__name__)
                breaker_open = True
            finally:
                self._release_payload(audio_desc)

        # npu-hybrid / npu-genai / mock (or host STT tripped): inside the NPU worker (owns the VDevice)
        audio_desc = self._put_payload(audio)
        payload = {"cmd": "transcribe", "filename": filename, "language": language, "task": task}
        if audio_desc is not None:
            payload["audio_shm"] = audio_desc
        else:
            payload["audio_b64"] = base64.b64encode(audio).decode("ascii")
        try:
            res = self._worker_request_mux(payload, event="transcription", timeout_s=timeout_s)
        finally:
            self._release_payload(audio_desc)
        if breaker_open:
            res = {**res, "stt_degraded": f"host STT unavailable ({self.__dict__.get('_stt_last_failure', 'circuit open')}), answered by the NPU worker"}
        return res

    STT_BREAKER_TRIP = 3
    STT_BREAKER_OPEN_S = 60.0

    def _stt_breaker_open(self) -> bool:
        d = self.__dict__
        until = d.get("_stt_open_until", 0.0)
        if until and time.monotonic() >= until:
            d["_stt_open_until"] = 0.0  # half-open: one probe request goes to the host process again
            d["_stt_failures"] = self.STT_BREAKER_TRIP - 1
            return False
        return bool(until)

    def _stt_record_failure(self, why: str) -> None:
        """8-N03: after STT_BREAKER_TRIP consecutive failures the host STT process is left alone for
        STT_BREAKER_OPEN_S and requests go to the NPU worker path (never 5 retries x 120 s in a row)."""
        d = self.__dict__
        d["_stt_failures"] = int(d.get("_stt_failures", 0)) + 1
        d["_stt_last_failure"] = why
        if d["_stt_failures"] >= self.STT_BREAKER_TRIP:
            d["_stt_open_until"] = time.monotonic() + self.STT_BREAKER_OPEN_S
            print(f"[ugen300] STT circuit open for {self.STT_BREAKER_OPEN_S:.0f}s after {d['_stt_failures']} failures ({why})",
                  file=sys.stderr, flush=True)

    def _put_payload(self, data: bytes) -> Optional[dict[str, Any]]:
        """V5: copy bytes into the shared arena; None -> caller falls back to base64."""
        if self._arena is None:
            return None
        try:
            return self._arena.put(data)
        except ArenaFull:
            return None

    def _release_payload(self, desc: Optional[dict[str, Any]]) -> None:
        if desc is not None and self._arena is not None:
            try:
                self._arena.release(desc)
            except Exception:  # noqa: BLE001
                pass

    def _is_busy(self) -> bool:
        with self._inflight_lock:
            return self._lock.locked() or self._inflight > 0

    def telemetry(self) -> dict[str, Any]:
        # P-02/P-14: multiplexed live telemetry with accurate busy flag for both streaming & muxed ops
        if self._proc is None or self._proc.poll() is not None:
            return {
                **self._last_telemetry,
                "active_model": None,
                "worker_alive": False,
                "queue_depth": int(getattr(self, "_queue_depth", 0)),
                "recover_count": self.recover_count,
            }
        try:
            data = self._worker_request_mux({"cmd": "telemetry", "queue_depth": int(getattr(self, "_queue_depth", 0))},
                                            event="telemetry", timeout_s=5.0)
            data.pop("event", None)
            data["recover_count"] = self.recover_count
            data["worker_alive"] = True
            data["ipc"] = self._arena.stats_snapshot() if self._arena else None
            data["busy"] = self._is_busy()
            data["inflight"] = self._inflight
            data["queue_depth"] = int(getattr(self, "_queue_depth", 0))
            self._last_telemetry = data
            return self._last_telemetry
        except WorkerTimeout:
            return {**self._last_telemetry, "busy": True, "stalled": True, "worker_alive": self._proc is not None and self._proc.poll() is None,
                    "queue_depth": int(getattr(self, "_queue_depth", 0)), "recover_count": self.recover_count}
        except RuntimeError:
            return {**self._last_telemetry, "busy": self._is_busy(),
                    "worker_alive": self._proc is not None and self._proc.poll() is None,
                    "queue_depth": int(getattr(self, "_queue_depth", 0)), "recover_count": self.recover_count}

    def abort(self) -> bool:
        """N2 barge-in: ask the worker to abort its in-flight generation. Fire-and-forget
        (the interrupted SSE stream ends early with finish_reason "aborted")."""
        w = getattr(self, "_abort_w", None)
        if w is None:
            return False
        try:
            os.write(w, b"abort\n")
            return True
        except OSError:
            return False

    def cancel(self, target_id: int) -> bool:
        """6-C01 / 7-R01: per-request cancellation via IPC without re-acquiring self._lock.

        Callers (chat_stream, vlm_stream) already hold self._lock (non-reentrant threading.Lock).
        Acquiring self._lock here caused an instant deadlock on mid-stream disconnect (Audit 7 P0).
        """
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return False
        cid, q = self._alloc_req()
        try:
            self._write_stdin({"_id": cid, "cmd": "cancel", "target_id": target_id})
            return bool(json.loads(self._read_q(q, 2.0)).get("cancelled"))
        except Exception:  # noqa: BLE001
            return False
        finally:
            self._free_req(cid)

    def _enter_queue(self) -> None:
        with self.__dict__.setdefault("_queue_lock", threading.Lock()):
            self.__dict__["_queue_depth"] = self.__dict__.get("_queue_depth", 0) + 1

    def _leave_queue(self) -> None:
        with self.__dict__.setdefault("_queue_lock", threading.Lock()):
            self.__dict__["_queue_depth"] = max(0, self.__dict__.get("_queue_depth", 0) - 1)

    def chat_stream(self, req: dict[str, Any],
                    is_alive: Optional[Callable[[], bool]] = None) -> Iterator[dict[str, Any]]:
        requested = req.get("model")
        if requested:
            target = self.require_model_path(requested)  # unknown model -> ModelNotFoundError, worker untouched
            if target != self.active_path and requested != self.active_model:
                self.swap_model(target)
        self._acquire_read()
        try:
            self._enter_queue()
            entered = False
            try:
                with self._lock:
                    self._leave_queue()
                    entered = True
                    self._ensure_worker_unlocked()
                    rid, q = self._alloc_req()
                    self._write_stdin({"_id": rid, "cmd": "chat", **req})
                    finished = False
                    first = True
                    try:
                        while True:
                            try:
                                line = self._read_q_alive(q, GEN_FIRST_LINE_TIMEOUT_S if first else GEN_LINE_STALL_TIMEOUT_S,
                                                          is_alive, rid)
                            except ClientGoneError:
                                finished = True  # cancelled + drained by _read_q_alive; nothing more to read
                                raise
                            first = False
                            msg = json.loads(line)
                            if msg.get("event") in ("queued", "started"):  # 8-C05: progress events (handler-side comments)
                                yield msg
                                continue
                            if msg.get("event") == "done":
                                finished = True
                                self._last_telemetry["last_stats"] = msg.get("stats", {})
                                if "kv_cache" in msg:
                                    self._last_telemetry["kv_cache"] = msg["kv_cache"]
                            elif msg.get("event") == "error":
                                finished = True
                            yield msg
                            if finished:
                                break
                    finally:
                        # If caller disconnected mid-SSE stream: N2 barge-in aborts the NPU decode
                        # (finish_reason "aborted"), then we drain the short remainder so the IPC
                        # stays synchronized. Falls back to a plain drain if abort is unavailable.
                        if not finished and self._proc is not None and self._proc.poll() is None:
                            # 6-C01 (S-05): cancel only this request by _id instead of global pipe abort
                            if not self.cancel(rid):
                                self.abort()
                            self._drain_after_cancel(q)
                        self._free_req(rid)
            finally:
                if not entered:
                    self._leave_queue()
        finally:
            self._release_read()

    def shutdown(self) -> None:
        with self._lock:
            self._stop_worker_unlocked()
        with self._stt_lock:
            if self._stt_proc is not None:
                proc = self._stt_proc
                try:
                    if proc.poll() is None and proc.stdin:
                        proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                        proc.stdin.flush()
                        proc.wait(timeout=5)
                except Exception:  # noqa: BLE001
                    try:
                        proc.kill()
                    except Exception:  # noqa: BLE001
                        pass
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    try:
                        if pipe is not None:
                            pipe.close()
                    except Exception:  # noqa: BLE001
                        pass
                self._stt_proc = None
        if getattr(self, "_abort_w", None) is not None:
            try:
                os.close(self._abort_w)
            except OSError:
                pass
            self._abort_w = None
        if self._arena is not None:  # V5: children are gone, release the mapping
            try:
                self._arena.close()
            except Exception:  # noqa: BLE001
                pass


def create_server(
    host: str = "127.0.0.1",
    port: int = 8470,
    model: Optional[str] = None,
    kv_dir: Optional[str] = None,
    embed_hef: Optional[str] = None,
    embed_tables: Optional[str] = None,
    embed_tokenizer: Optional[str] = None,
    api_key: Optional[str] = None,
    cors_origin: str = "*",
    lora_name: str = "",
    stt_backend: Optional[str] = None,
    stt_model: Optional[str] = None,
    stt_pipeline: str = "auto",
    ipc_arena_mb: float = 96.0,
    admin_key: Optional[str] = None,
    max_connections: int = 128,
) -> tuple[ThreadingHTTPServer, WorkerSupervisor]:
    # S-08: resolve UGEN_API_KEY inside create_server() so `ugen300 serve` and library callers honor it too
    api_key = api_key or os.environ.get("UGEN_API_KEY") or None
    admin_key = admin_key or os.environ.get("UGEN_ADMIN_KEY") or None
    max_connections = int(os.environ.get("UGEN_MAX_CONNS", str(max_connections or 128)))
    sup_ref: list[WorkerSupervisor] = []

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = (os.name != "nt")  # S-20: prevent double-bind on Windows
        request_queue_size = 64  # R-01: larger backlog than default 5

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._conn_sem = threading.BoundedSemaphore(max(max_connections, 2))
            super().__init__(*args, **kwargs)

        def process_request(self, request: Any, client_address: Any) -> None:
            # 8-F04: bounded thread count — above the cap the socket is closed at once (no thread spawned)
            if not self._conn_sem.acquire(blocking=False):
                try:
                    request.close()
                except OSError:
                    pass
                return
            try:
                super().process_request(request, client_address)
            except Exception:  # noqa: BLE001
                self._conn_sem.release()
                raise

        def process_request_thread(self, request: Any, client_address: Any) -> None:
            try:
                super().process_request_thread(request, client_address)
            finally:
                self._conn_sem.release()

    class Handler(BaseHTTPRequestHandler):
        disable_nagle_algorithm = True
        protocol_version = "HTTP/1.1"
        timeout = 60  # R-01: prevent idle HTTP/1.1 keep-alive connections from pinning threads forever

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
            pass

        def _cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

        def _bearer_ok(self, key: str) -> bool:
            auth = self.headers.get("Authorization", "")
            # R-02: compare UTF-8 bytes so non-ASCII headers never raise TypeError
            return hmac.compare_digest(auth.encode("utf-8", "replace"), f"Bearer {key}".encode("utf-8"))

        def _authorized(self) -> bool:
            """API key check for /v1/* when --api-key / UGEN_API_KEY is set (dashboard & /health stay open)."""
            if not api_key or not self.path.startswith("/v1/"):
                return True
            return self._bearer_ok(api_key) or bool(admin_key) and self._bearer_ok(admin_key)

        def _admin_authorized(self) -> bool:
            """8-F05: swap / clock / abort need --admin-key (UGEN_ADMIN_KEY) when one is set; the plain
            API key no longer grants model swaps or clock changes. Without an admin key: as before."""
            if not admin_key:
                return True
            if self._bearer_ok(admin_key):
                return True
            return hmac.compare_digest((self.headers.get("X-Admin-Key") or "").encode("utf-8", "replace"),
                                       admin_key.encode("utf-8"))

        def _require_admin(self) -> bool:
            if self._admin_authorized():
                return True
            self._send_json(403, {"error": {"message": "admin key required", "type": "invalid_request_error",
                                            "code": "admin_key_required"}})
            return False

        def _send_json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Request-Id", self.headers.get("X-Request-Id") or uuid.uuid4().hex[:16])
            self._cors_headers()
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # 8-N01: peer already gone (the request itself was cancelled upstream)

        def _request_id(self) -> str:
            return self.headers.get("X-Request-Id") or uuid.uuid4().hex[:16]

        def _sse_write(self, payload: Optional[dict[str, Any]]) -> None:
            """One SSE frame; None = the terminal `data: [DONE]`."""
            if payload is None:
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.wfile.write(("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8"))
            try:
                self.wfile.flush()
            except (OSError, ValueError):
                pass

        def _client_gone(self) -> bool:
            """True once the HTTP peer closed its side (readable + EOF). Polled, never blocking."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                if not r:
                    return False
                return self.connection.recv(1, socket.MSG_PEEK) == b""
            except (OSError, ValueError):
                return True

        def _peer_alive(self) -> bool:
            return not self._client_gone()

        def _read_json(self) -> dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length", "0") or 0)
            except ValueError:
                self.close_connection = True
                raise ValueError("invalid Content-Length")
            if length < 0:
                self.close_connection = True
                raise ValueError("invalid Content-Length")
            if length > MAX_REQUEST_BYTES:
                # 8-C03: uniform 413 + close (the unread body would otherwise be parsed as the next request).
                # The body is drained first: closing a Windows socket with unread data sends an RST
                # and the client never sees the 413.
                self.close_connection = True
                try:
                    self.connection.settimeout(2.0)
                    remaining = min(length, MAX_REQUEST_BYTES + 8 * 1024 * 1024)
                    while remaining > 0:
                        chunk = self.rfile.read(min(65536, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                except (OSError, ValueError):
                    pass
                raise _BodyTooLarge(f"Request body too large ({length} > {MAX_REQUEST_BYTES})")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):  # 8-C03: a JSON list/string root is a 400, never a 500
                raise ValueError("request body must be a JSON object")
            return body

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self._cors_headers()
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                self._send_json(401, {"error": {"message": "Invalid API key", "type": "invalid_request_error", "code": "invalid_api_key"}})
                return
            if self.path == "/v1/ws/live":
                # V4 (NEXT_WORKSTREAMS): live WebSocket — the CLIENT drives the phase
                # alternation (vision -> crop -> vlm, vad -> stt -> llm); the worker's
                # single-process serialization already enforces hardware rule 8.
                if not ws.is_upgrade_request(self.headers):
                    self._send_json(400, {"error": {"message": "websocket upgrade required", "type": "invalid_request_error"}})
                    return
                ws.handshake(self.connection, self.headers)
                # 6-C14: StreamRequestHandler.setup() sets a 60s socket timeout; clear it so idle WS stay open
                try:
                    self.connection.settimeout(None)
                except OSError:
                    pass
                self.close_connection = True  # we own the socket from here on
                try:
                    ws.write_json(self.connection, {"event": "ready", "model": sup.active_model})
                    while True:
                        opcode, raw_msg = ws.read_message(self.connection)
                        if opcode == 8 or not raw_msg:
                            break
                        if opcode == 2:
                            # X7: raw binary JPEG/PNG frame -> fast vision detect on default HEF
                            import base64 as _b64
                            try:
                                res = sup.vision_infer("", _b64.b64encode(raw_msg).decode("ascii"), task="detect")
                                ws.write_json(self.connection, {"event": "vision", **{k: v for k, v in res.items() if k != "event"}})
                            except Exception as e:  # noqa: BLE001
                                ws.write_json(self.connection, {"event": "error", "error": str(e)})
                            continue
                        try:
                            req = json.loads(raw_msg.decode("utf-8", "replace"))
                        except ValueError:
                            ws.write_json(self.connection, {"event": "error", "error": "bad json"})
                            continue
                        kind = str(req.get("type") or "").lower()
                        try:
                            if kind == "vision":
                                res = sup.vision_infer(str(req.get("hef") or ""),
                                                       str(req.get("image_b64") or ""),
                                                       score_thresh=float(req.get("score_thresh", 0.25)),
                                                       task=str(req.get("task") or "detect"),
                                                       embed=bool(req.get("embed", False)),
                                                       preset=str(req.get("preset") or ""),
                                                       timeout_s=max(GEN_LINE_STALL_TIMEOUT_S, 120.0))
                                ws.write_json(self.connection, {"event": "vision", **{k: v for k, v in res.items() if k != "event"}})
                            elif kind == "vlm":
                                events = []
                                for ev in sup.vlm_stream(
                                    str(req.get("image_b64") or ""),
                                    str(req.get("question") or "Describe the image."),
                                    max_tokens=int(req.get("max_tokens", 128)),
                                    temperature=float(req.get("temperature", 0.2)),
                                ):
                                    if ev.get("event") == "chunk":
                                        ws.write_json(self.connection, {"event": "chunk", "kind": "content", "delta": ev["delta"]})
                                    elif ev.get("event") in ("done", "error"):
                                        events.append(ev)
                                for ev in events:
                                    if ev.get("event") == "done":
                                        ws.write_json(self.connection, {"event": "done", "stats": ev.get("stats", {})})
                                    else:
                                        ws.write_json(self.connection, {"event": "error", "error": ev.get("error")})
                            elif kind == "embed":
                                inputs = req.get("input", [])
                                if isinstance(inputs, str):
                                    inputs = [inputs]
                                vecs = sup.embed(inputs)
                                ws.write_json(self.connection, {"event": "embeddings", "data": vecs})
                            elif kind == "rerank":
                                res = sup.rerank(str(req.get("query") or ""),
                                                 [str(d) for d in (req.get("documents") or [])],
                                                 int(req.get("top_n") or 0))
                                ws.write_json(self.connection, {"event": "rerank", **{k: v for k, v in res.items() if k != "event"}})
                            elif kind == "multimodal":
                                mode = str(req.get("mode") or "text").lower()
                                res = sup.multimodal_embed(
                                    mode=mode,
                                    texts=req.get("input"),
                                    image_b64=str(req.get("image_b64") or ""),
                                )
                                ws.write_json(self.connection, {"event": "multimodal_embeddings",
                                                                **{k: v for k, v in res.items() if k != "event"}})
                            elif kind == "stt":
                                import base64 as _b64

                                res = sup.transcribe(_b64.b64decode(req.get("audio_b64", "")),
                                                     filename=str(req.get("filename") or "audio.wav"),
                                                     language=str(req.get("language") or "fr"),
                                                     task=str(req.get("task") or "transcribe"))
                                ws.write_json(self.connection, {"event": "transcription", **{k: v for k, v in res.items() if k != "event"}})
                            elif kind == "chat":
                                events = []
                                for ev in sup.chat_stream(req):
                                    if ev.get("event") == "chunk":
                                        ws.write_json(self.connection, {"event": "chunk", "kind": ev.get("kind", "content"), "delta": ev["delta"]})
                                    elif ev.get("event") in ("done", "error"):
                                        events.append(ev)
                                for ev in events:
                                    if ev.get("event") == "done":
                                        ws.write_json(self.connection, {"event": "done", "stats": ev.get("stats", {})})
                                    else:
                                        ws.write_json(self.connection, {"event": "error", "error": ev.get("error")})
                            elif kind == "abort":
                                ws.write_json(self.connection, {"event": "abort_ack", "accepted": sup.abort()})
                            else:
                                ws.write_json(self.connection, {"event": "error", "error": f"unknown type: {kind!r} (vision|vlm|embed|rerank|multimodal|stt|chat|abort)"})
                        except ModelNotFoundError as e:
                            ws.write_json(self.connection, {"event": "error", "error": str(e), "code": "model_not_found"})
                        except WorkerTimeout as e:
                            ws.write_json(self.connection, {"event": "error", "error": str(e), "code": "timeout"})
                        except RuntimeError as e:
                            ws.write_json(self.connection, {"event": "error", "error": str(e)})
                except (ConnectionError, OSError, BrokenPipeError):
                    pass  # client hung up
                finally:
                    ws.write_close(self.connection)
                return
            if self.path in ("/", "/index.html"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                # R-03: reflect real worker liveness in /health
                worker_alive = sup._proc is not None and sup._proc.poll() is None
                if not worker_alive and sup.auto_recover and sup.active_path and not sup._lock.locked():
                    # 8-C08: a dead worker is respawned by the first liveness check instead of
                    # waiting for the next generation request; bounded so /health stays fast
                    if sup._lock.acquire(timeout=1.0):
                        try:
                            sup._ensure_worker_unlocked()
                        except Exception:  # noqa: BLE001
                            pass
                        finally:
                            sup._lock.release()
                    worker_alive = sup._proc is not None and sup._proc.poll() is None
                self._send_json(200 if worker_alive else 503, {
                    "ok": worker_alive,
                    "worker_alive": worker_alive,
                    "stt_ready": sup.stt_ready,
                    "recover_count": sup.recover_count,
                    "active_model": sup.active_model,
                    "embedder_ready": sup.embedder_ready,
                    "mock": is_mock(),
                })
            elif self.path == "/v1/telemetry":
                self._send_json(200, sup.telemetry())
            elif self.path == "/v1/kv/stats":
                # R-13: zero-RPC read from cached supervisor snapshot
                self._send_json(200, sup._last_telemetry.get("kv_cache", {}))
            elif self.path == "/metrics":
                if api_key and not self._bearer_ok(api_key):  # 8-F05: metrics expose model/RAM/thermal state
                    self._send_json(401, {"error": {"message": "Invalid API key", "type": "invalid_request_error", "code": "invalid_api_key"}})
                    return
                # D-09: Prometheus text exposition format (zero blocking RPC)
                tel = sup._last_telemetry.get("telemetry") or {}
                kv_s = sup._last_telemetry.get("kv_cache") or {}
                worker_alive = 1 if (sup._proc is not None and sup._proc.poll() is None) else 0
                lines = [
                    "# HELP ugen300_worker_alive Whether the NPU worker subprocess is alive.",
                    "# TYPE ugen300_worker_alive gauge",
                    f"ugen300_worker_alive {worker_alive}",
                    "# HELP ugen300_busy Whether any NPU request is currently in flight.",
                    "# TYPE ugen300_busy gauge",
                    f"ugen300_busy {1 if sup._is_busy() else 0}",
                    "# HELP ugen300_queue_depth Number of chat requests waiting for the NPU lock.",
                    "# TYPE ugen300_queue_depth gauge",
                    f"ugen300_queue_depth {int(getattr(sup, '_queue_depth', 0))}",
                    "# HELP ugen300_recover_total Total automatic worker recoveries.",
                    "# TYPE ugen300_recover_total counter",
                    f"ugen300_recover_total {sup.recover_count}",
                    "# HELP ugen300_ram_used_mb SoC DRAM used in MB.",
                    "# TYPE ugen300_ram_used_mb gauge",
                    f"ugen300_ram_used_mb {float(tel.get('ram_used_mb') or 0.0):.1f}",
                    "# HELP ugen300_nnc_util_pct NNC utilization percentage.",
                    "# TYPE ugen300_nnc_util_pct gauge",
                    f"ugen300_nnc_util_pct {float(tel.get('nnc_util_pct') or 0.0):.1f}",
                    "# HELP ugen300_temp_max_c Maximum SoC temperature in Celsius.",
                    "# TYPE ugen300_temp_max_c gauge",
                    f"ugen300_temp_max_c {float(tel.get('temp_max_c') or 0.0):.1f}",
                    "# HELP ugen300_kv_hits_total KV-cache hits.",
                    "# TYPE ugen300_kv_hits_total counter",
                    f"ugen300_kv_hits_total {int(kv_s.get('hits') or 0)}",
                    "# HELP ugen300_kv_misses_total KV-cache misses.",
                    "# TYPE ugen300_kv_misses_total counter",
                    f"ugen300_kv_misses_total {int(kv_s.get('misses') or 0)}",
                    "",
                ]
                data = "\n".join(lines).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Request-Id", self._request_id())
                self._cors_headers()
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/v1/vision/tasks":
                self._send_json(200, {"object": "list", "tasks": _VISION_TASKS_CATALOG, "presets": _RESTORE_PRESETS})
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
            if not self._authorized():
                self._send_json(401, {"error": {"message": "Invalid API key", "type": "invalid_request_error", "code": "invalid_api_key"}})
                return

            # multipart (OpenAI-style audio upload) must be read raw, before JSON parsing
            if self.path in ("/v1/audio/transcriptions", "/v1/audio/translations"):
                stt_task = "translate" if self.path.endswith("/translations") else "transcribe"
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > MAX_REQUEST_BYTES:
                        raise ValueError(f"Request body too large ({length} > {MAX_REQUEST_BYTES})")
                    raw = self.rfile.read(length) if length > 0 else b""
                    ctype = self.headers.get("Content-Type", "")
                    response_format = "json"
                    if ctype.startswith("multipart/form-data"):
                        fields = _parse_multipart(raw, ctype)
                        _, audio = fields.get("file", (None, b""))
                        filename = fields.get("file", (None, b""))[0] or "audio.wav"
                        language = (fields.get("language", (None, b""))[1] or b"").decode("utf-8", errors="replace").strip() or "fr"
                        rf_raw = (fields.get("response_format", (None, b""))[1] or b"").decode("utf-8", errors="replace").strip().lower()
                        if rf_raw:
                            response_format = rf_raw
                    else:
                        jbody = json.loads(raw.decode("utf-8")) if raw else {}
                        import base64 as _b64
                        audio = _b64.b64decode(jbody.get("audio_b64", ""))
                        filename = str(jbody.get("filename") or "audio.wav")
                        language = str(jbody.get("language") or "fr")
                        response_format = str(jbody.get("response_format") or "json").lower()
                    if not audio:
                        self._send_json(400, {"error": {"message": "no audio provided (multipart 'file' field or JSON 'audio_b64')", "type": "invalid_request_error"}})
                        return
                    res = sup.transcribe(audio, filename=filename, language=language, task=stt_task)
                    text = str(res.get("text", ""))
                    if response_format == "text":
                        data = text.encode("utf-8")
                        self.send_response(200)
                        self.send_header("X-Request-Id", self._request_id())
                        self.send_header("Content-Type", "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(len(data)))
                        self._cors_headers()
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    if response_format in ("srt", "vtt"):
                        from .transcribe import format_subtitles
                        segs = res.get("segments") or [{"start_sec": 0.0, "end_sec": float(res.get("audio_s") or 0.0), "text": text}]
                        data = format_subtitles(segs, fmt=response_format).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "text/vtt; charset=utf-8" if response_format == "vtt" else "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(len(data)))
                        self._cors_headers()
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    if response_format == "verbose_json":
                        self._send_json(200, {
                            "task": stt_task,
                            "language": language,
                            "duration": res.get("audio_s"),
                            "text": text,
                            "segments": res.get("segments") or [],
                            "ugen300_stt": {k: v for k, v in res.items() if k not in ("text", "event", "language", "segments")},
                        })
                        return
                    self._send_json(200, {"text": text, "language": language,
                                          "ugen300_stt": {k: v for k, v in res.items()
                                                          if k not in ("text", "event", "language")}})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            # P9: accept raw image/* binary uploads on /v1/vision/infer and /v1/vlm/analyze
            parsed_path, _, query_str = self.path.partition("?")
            req_ctype = (self.headers.get("Content-Type") or "").lower()
            if parsed_path == "/v1/vision/infer" and req_ctype.startswith("image/"):
                import base64 as _b64
                import urllib.parse as _up
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > MAX_REQUEST_BYTES:
                        raise ValueError(f"Request body too large ({length} > {MAX_REQUEST_BYTES})")
                    raw = self.rfile.read(length) if length > 0 else b""
                    qs = _up.parse_qs(query_str)
                    def _q(k: str, d: str = "") -> str:
                        return (qs.get(k) or [d])[0]
                    res = sup.vision_infer(
                        _q("hef", ""),
                        "",
                        score_thresh=float(_q("score_thresh", "0.25")),
                        task=_q("task", "detect"),
                        embed=_q("embed", "0").lower() in ("1", "true", "yes"),
                        out_format=_q("out_format", "png"),
                        ocr_det=_q("ocr_det", "full"),
                        preset=_q("preset", ""),
                        draw=_q("draw", "0").lower() in ("1", "true", "yes"),
                        image_raw=raw,
                    )
                    payload = {"object": "vision"}
                    payload.update({k: v for k, v in res.items() if k != "event"})
                    self._send_json(200, payload)
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            if parsed_path == "/v1/vlm/analyze" and req_ctype.startswith("image/"):
                import base64 as _b64
                import urllib.parse as _up
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > MAX_REQUEST_BYTES:
                        raise ValueError(f"Request body too large ({length} > {MAX_REQUEST_BYTES})")
                    raw = self.rfile.read(length) if length > 0 else b""
                    qs = _up.parse_qs(query_str)
                    def _qv(k: str, d: str = "") -> str:
                        return (qs.get(k) or [d])[0]
                    res = sup.vlm_analyze(
                        _b64.b64encode(raw).decode("ascii"),
                        _qv("question", "Describe the image."),
                        max_tokens=int(_qv("max_tokens", "128")),
                        temperature=float(_qv("temperature", "0.2")),
                    )
                    self._send_json(200, {"object": "vlm", "model": res.get("model"),
                                          "answer": res.get("answer"),
                                          "finish_reason": res.get("finish_reason", "stop"),
                                          "reused_image_kv": bool(res.get("reused_image_kv")),
                                          "ugen300_stats": {k: v for k, v in res.items()
                                                            if k in ("ttft_ms", "total_ms", "output_tokens", "reused_image_kv", "hot_turn")}})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            # S-26: accept multipart/form-data on /v1/vision/infer, /v1/vlm/analyze, /v1/multimodal/embed
            if parsed_path in ("/v1/vision/infer", "/v1/vlm/analyze", "/v1/multimodal/embed") and req_ctype.startswith("multipart/form-data"):
                import base64 as _b64
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if length > MAX_REQUEST_BYTES:
                        self._send_json(413, {"error": {"message": f"Request body too large ({length} > {MAX_REQUEST_BYTES})", "type": "invalid_request_error"}})
                        return
                    raw = self.rfile.read(length) if length > 0 else b""
                    fields = _parse_multipart(raw, self.headers.get("Content-Type", ""))
                    def _mf(k: str, d: str = "") -> str:
                        val = fields.get(k)
                        return val[1].decode("utf-8", errors="replace").strip() if val else d
                    img_bytes = fields.get("file", (None, b""))[1] or fields.get("image", (None, b""))[1]
                    if not img_bytes:
                        self._send_json(400, {"error": {"message": "missing 'file' or 'image' field", "type": "invalid_request_error"}})
                        return
                    img_b64 = _b64.b64encode(img_bytes).decode("ascii")
                    if parsed_path == "/v1/vision/infer":
                        task_name = _mf("task", "detect").lower()
                        known_tasks = {t["task"] for t in _VISION_TASKS_CATALOG}
                        if task_name not in known_tasks:
                            self._send_json(400, {"error": {"message": f"unknown task {task_name!r}", "type": "invalid_request_error"}})
                            return
                        res = sup.vision_infer(
                            _mf("hef", ""),
                            img_b64,
                            score_thresh=float(_mf("score_thresh", "0.25")),
                            task=task_name,
                            embed=_mf("embed", "0").lower() in ("1", "true", "yes"),
                            out_format=_mf("out_format", "png"),
                            ocr_det=_mf("ocr_det", "full"),
                            preset=_mf("preset", ""),
                        )
                        payload = {"object": "vision"}
                        payload.update({k: v for k, v in res.items() if k != "event"})
                        self._send_json(200, payload)
                    elif parsed_path == "/v1/vlm/analyze":
                        res = sup.vlm_analyze(
                            img_b64,
                            _mf("question", "Describe the image."),
                            max_tokens=int(_mf("max_tokens", "128")),
                            temperature=float(_mf("temperature", "0.2")),
                        )
                        self._send_json(200, {"object": "vlm", "model": res.get("model"),
                                              "answer": res.get("answer"),
                                              "finish_reason": res.get("finish_reason", "stop"),
                                              "reused_image_kv": bool(res.get("reused_image_kv")),
                                              "ugen300_stats": {k: v for k, v in res.items()
                                                                if k in ("ttft_ms", "total_ms", "output_tokens", "reused_image_kv", "hot_turn")}})
                    else:
                        res = sup.multimodal_embed(mode="image", image_b64=img_b64)
                        data = [{"object": "embedding", "index": i, "embedding": v}
                                for i, v in enumerate(res.get("data", []))]
                        self._send_json(200, {"object": "list", "model": "siglip2-b-32-256",
                                              "mode": "image", "dim": res.get("dim", 768), "data": data})
                except FileNotFoundError as e:
                    self._send_json(404, {"error": {"message": str(e), "type": "invalid_request_error"}})
                except ValueError as e:
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            try:
                body = self._read_json()
            except Exception as e:  # noqa: BLE001
                self._send_json(*_error_response(e))
                return

            if self.path == "/v1/rerank":
                # E6: {"query": str, "documents": [str], "top_n"?: int} -> ranked results
                # (body was already parsed by _read_json above)
                query = str(body.get("query") or "")
                documents = body.get("documents") or []
                if not query or not isinstance(documents, list) or not documents:
                    self._send_json(400, {"error": {"message":
                        "'query' and a non-empty 'documents' list are required", "type": "invalid_request_error"}})
                    return
                documents = [str(d) for d in documents[:200]]
                try:
                    res = sup.rerank(query, documents, _int_arg(body.get("top_n"), "top_n"))
                    self._send_json(200, {k: v for k, v in res.items() if k not in ("event", "_id")})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            if self.path == "/v1/tokenize":
                raw_text = body.get("text")
                msgs = body.get("messages")
                if isinstance(raw_text, str) and raw_text:
                    text = raw_text
                elif isinstance(msgs, list) and msgs and all(isinstance(m, dict) for m in msgs):
                    text = "\n".join(str(m.get("content", "")) for m in msgs)
                else:
                    self._send_json(400, {"error": {"message": "Provide non-empty 'text' or 'messages'", "type": "invalid_request_error", "param": "text"}})
                    return
                # 7-O05/8-C03: cap payload size so huge texts cannot stall genai_exec (the worker
                # refuses anything above 256 KiB: 8-C05 keeps /v1/tokenize off the stdin thread)
                if len(text.encode("utf-8")) > 256 * 1024:
                    self._send_json(413, {"error": {"message": "text exceeds 256 KiB limit", "type": "invalid_request_error",
                                                    "param": "text", "code": "request_too_large"}})
                    return
                try:
                    res = sup.tokenize(text)
                    self._send_json(200, {"object": "tokens", "tokens": res.get("tokens", []),
                                          "count": int(res.get("count", 0))})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            if self.path == "/v1/completions":
                prompt = str(body.get("prompt") or "")
                if not prompt:
                    self._send_json(400, {"error": {"message": "'prompt' is required", "type": "invalid_request_error"}})
                    return
                try:
                    res = sup.complete(
                        prompt,
                        suffix=body.get("suffix"),
                        max_tokens=int(body.get("max_tokens", 128)),
                        temperature=float(body.get("temperature", 0.2)),
                        stop=body.get("stop"),
                        is_alive=self._peer_alive,
                    )
                    stats = res.get("stats") or {}
                    self._send_json(200, {
                        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
                        "object": "text_completion",
                        "created": int(time.time()),
                        "model": body.get("model") or sup.active_model or "ugen300",
                        "choices": [{"index": 0, "text": res.get("text", ""),
                                     "finish_reason": stats.get("finish_reason", "stop")}],
                        "ugen300_stats": stats,
                    })
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            if self.path == "/v1/vision/infer":
                try:
                    task_name = str(body.get("task") or "detect").lower()
                    known_tasks = {t["task"] for t in _VISION_TASKS_CATALOG}
                    if task_name not in known_tasks:
                        # S-21: return 400 on unknown task instead of silently running detect
                        self._send_json(400, {"error": {"message": f"unknown task {task_name!r}", "type": "invalid_request_error"}})
                        return
                    res = sup.vision_infer(str(body.get("hef") or ""),
                                           str(body.get("image_b64") or ""),
                                           score_thresh=float(body.get("score_thresh", 0.25)),
                                           task=task_name,
                                           embed=bool(body.get("embed", False)),
                                           out_format=str(body.get("out_format") or "png"),
                                           ocr_det=str(body.get("ocr_det") or "full"),
                                           preset=str(body.get("preset") or ""),
                                           draw=bool(body.get("draw", False)))
                    payload = {"object": "vision"}
                    payload.update({k: v for k, v in res.items() if k != "event"})
                    self._send_json(200, payload)
                except FileNotFoundError as e:
                    self._send_json(404, {"error": {"message": str(e), "type": "invalid_request_error"}})
                except ValueError as e:
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                except Exception as e:  # noqa: BLE001
                    msg = str(e)
                    code = 404 if "FileNotFoundError" in msg else (400 if "ValueError" in msg else 500)
                    self._send_json(code, {"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error"}})
                return

            if self.path == "/v1/multimodal/embed":
                try:
                    image_b64 = str(body.get("image_b64") or "")
                    mode = str(body.get("mode") or ("image" if image_b64 else "text")).lower()
                    texts = body.get("input", [])
                    res = sup.multimodal_embed(mode=mode, texts=texts, image_b64=image_b64)
                    data = [{"object": "embedding", "index": i, "embedding": v}
                            for i, v in enumerate(res.get("data", []))]
                    self._send_json(200, {"object": "list", "model": "siglip2-b-32-256",
                                          "mode": mode, "dim": res.get("dim", 768), "data": data})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            if self.path == "/v1/vlm/analyze":
                try:
                    requested = body.get("model")
                    if requested:
                        target = sup.require_model_path(str(requested))
                        if target != sup.active_path and str(requested) != sup.active_model:
                            sup.swap_model(target)
                    res = sup.vlm_analyze(str(body.get("image_b64") or ""),
                                          str(body.get("question") or "Describe the image."),
                                          max_tokens=int(body.get("max_tokens", 128)),
                                          temperature=float(body.get("temperature", 0.2)),
                                          reuse_hot=bool(body.get("reuse_hot", True)))
                    self._send_json(200, {"object": "vlm", "model": res.get("model"),
                                          "answer": res.get("answer"),
                                          "finish_reason": res.get("finish_reason", "stop"),
                                          "reused_image_kv": bool(res.get("reused_image_kv")),
                                          "ugen300_stats": {k: v for k, v in res.items()
                                                            if k in ("ttft_ms", "total_ms", "output_tokens", "reused_image_kv", "hot_turn")}})
                except ModelNotFoundError as e:
                    self._send_json(404, {"error": {"message": str(e), "type": "invalid_request_error", "param": "model", "code": "model_not_found"}})
                except ValueError as e:
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error", "param": "model"}})
                except WorkerTimeout as e:
                    self._send_json(504, {"error": {"message": str(e), "type": "server_error", "code": "generation_timeout"}})
                except RuntimeError as e:
                    # worker-level typed errors (e.g. "no VLM resident") -> 409, not a crash
                    self._send_json(409, {"error": {"message": str(e), "type": "invalid_request_error", "code": "wrong_engine_resident"}})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            if self.path == "/v1/vlm/followup":
                # N3: same image, new question -> answered on the live image KV (no re-encode)
                try:
                    res = sup.vlm_followup(str(body.get("question") or "Describe the image."),
                                           max_tokens=int(body.get("max_tokens", 128)),
                                           temperature=float(body.get("temperature", 0.2)))
                    self._send_json(200, {"object": "vlm", "model": res.get("model"),
                                          "answer": res.get("answer"),
                                          "finish_reason": res.get("finish_reason", "stop"),
                                          "ugen300_stats": {k: v for k, v in res.items()
                                                            if k in ("ttft_ms", "total_ms", "output_tokens")}})
                except WorkerTimeout as e:
                    self._send_json(504, {"error": {"message": str(e), "type": "server_error", "code": "generation_timeout"}})
                except RuntimeError as e:
                    self._send_json(409, {"error": {"message": str(e), "type": "invalid_request_error", "code": "wrong_engine_resident"}})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            if self.path == "/v1/embeddings":
                try:
                    inputs = body.get("input", [])
                    if isinstance(inputs, str):
                        inputs = [inputs]
                    enc_fmt = str(body.get("encoding_format") or "float").lower()
                    vecs = sup.embed(inputs)
                    if enc_fmt == "base64":
                        import base64 as _b64
                        import struct as _st
                        data = [
                            {
                                "object": "embedding",
                                "index": i,
                                "embedding": _b64.b64encode(_st.pack(f"<{len(v)}f", *v)).decode("ascii"),
                            }
                            for i, v in enumerate(vecs)
                        ]
                    else:
                        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]
                    self._send_json(200, {"object": "list", "model": body.get("model", "ugen300-embed"), "data": data})
                except Exception as e:  # noqa: BLE001
                    self._send_json(*_error_response(e))
                return

            if self.path == "/v1/swap":
                if not self._require_admin():
                    return
                if not body.get("model"):
                    self._send_json(400, {"ok": False, "error": {"message": "'model' is required", "type": "invalid_request_error"}})
                    return
                try:
                    lora_arg = body.get("lora") if "lora" in body else None
                    info = sup.swap_model(body["model"], lora_name=lora_arg)
                    self._send_json(200, {"ok": True, **info})
                except ModelNotFoundError as e:
                    self._send_json(404, {"ok": False, "error": {"message": str(e), "type": "invalid_request_error", "code": "model_not_found"}})
                except ValueError as e:
                    self._send_json(400, {"ok": False, "error": {"message": str(e), "type": "invalid_request_error", "param": "model"}})
                except Exception as e:  # noqa: BLE001
                    self._send_json(500, {"ok": False, "error": {"message": str(e), "type": "server_error"}})
                return

            if self.path == "/v1/abort":
                if not self._require_admin():
                    return
                # N2 barge-in: abort the in-flight generation (fire-and-forget; the
                # interrupted SSE stream ends with finish_reason "aborted")
                accepted = sup.abort()
                self._send_json(200, {"ok": True, "accepted": accepted})
                return

            if self.path == "/v1/clock":
                if not self._require_admin():
                    return
                # S-01: route through the worker (which owns bench/.LOCK & _ctrl), never open a 2nd VDevice here!
                try:
                    mhz = int(body.get("mhz", 600))
                    if mhz not in (300, 450, 600):
                        self._send_json(400, {"ok": False, "error": {"message": "mhz must be 300, 450, or 600", "type": "invalid_request_error", "param": "mhz"}})
                        return
                    res = sup.set_clock(mhz)
                    self._send_json(200, {"ok": bool(res.get("ok")), "nnc_mhz": res.get("nnc_mhz", mhz)})
                except Exception as e:  # noqa: BLE001
                    self._send_json(500, {"ok": False, "error": {"message": str(e), "type": "server_error"}})
                return

            if self.path == "/v1/chat/completions":
                v_err = validate_chat_body(body)
                if v_err is not None:
                    msg, param = v_err
                    self._send_json(400, {"error": {"message": msg, "type": "invalid_request_error", "param": param}})
                    return
                stream = bool(body.get("stream") or False)
                rf = body.get("response_format") or {}
                rf_type = str(rf.get("type", "text")) if isinstance(rf, dict) else "text"
                json_mode = rf_type in ("json_object", "json_schema")
                # 8-F03: a JSON schema is honoured through the keys it requires (generate_json retry path)
                required_keys = rf.get("required_keys") if isinstance(rf, dict) and isinstance(rf.get("required_keys"), list) else None
                if rf_type == "json_schema" and not required_keys:
                    schema = (rf.get("json_schema") or {}).get("schema") if isinstance(rf.get("json_schema"), dict) else {}
                    _req_keys = schema.get("required")  # 8-C03: a malformed `required` is a 400, never a 500
                    if _req_keys is not None and not isinstance(_req_keys, list):
                        self._send_json(400, {"error": {"message": "response_format.json_schema.schema.required must be a list of strings",
                                                        "type": "invalid_request_error", "param": "response_format"}})
                        return
                    required_keys = [str(k) for k in _req_keys] if _req_keys else None
                stop = body.get("stop")
                if isinstance(stop, str):
                    stop = [stop] if stop else []
                enable_thinking = body.get("enable_thinking")
                if isinstance(enable_thinking, str):
                    enable_thinking = enable_thinking in ("yes", "true", "auto")
                if enable_thinking is None and body.get("reasoning_effort") == "none":
                    enable_thinking = False
                tools = body.get("tools")
                if body.get("tool_choice") == "none":
                    tools = None  # 8-C09: the client asked for plain text
                max_tokens = body.get("max_tokens")
                if max_tokens is None:
                    max_tokens = body.get("max_completion_tokens")  # 8-F01: the current OpenAI name
                temp = body.get("temperature")
                req = {
                    "model": body.get("model"),
                    "messages": body.get("messages", []),
                    "max_tokens": int(max_tokens or 256),
                    "temperature": float(temp) if temp is not None else 0.2,
                    "top_p": body.get("top_p"),
                    "top_k": body.get("top_k"),
                    "frequency_penalty": body.get("frequency_penalty") or None,  # 0 = disabled (8-R05)
                    "prefix_messages": body.get("prefix_messages"),
                    "stop": stop,
                    "seed": body.get("seed"),
                    "tools": tools,
                    "enable_thinking": enable_thinking,
                    "json_mode": json_mode,
                    "prefill_json": bool(rf.get("prefill", True)) if isinstance(rf, dict) else False,
                    "required_keys": required_keys,
                }
                include_usage = bool((body.get("stream_options") or {}).get("include_usage")) if isinstance(body.get("stream_options"), dict) else False
                cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                model_id = body.get("model") or sup.active_model or "ugen300"

                # V2/X1: an image in the messages routes to the resident VLM (real token-by-token streaming!)
                question, image_b64 = _extract_vision_request(body.get("messages") or [])
                if image_b64 is not None:
                    if stream:
                        try:
                            requested = body.get("model")
                            if requested:
                                target = sup.require_model_path(str(requested))
                                if target != sup.active_path and str(requested) != sup.active_model:
                                    sup.swap_model(target)
                        except ModelNotFoundError as e:
                            self._send_json(404, {"error": {"message": str(e), "type": "invalid_request_error", "param": "model", "code": "model_not_found"}})
                            return
                        except ValueError as e:
                            self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error", "param": "model"}})
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("X-Request-Id", cid)
                        self._cors_headers()
                        self.end_headers()
                        self.close_connection = True
                        try:
                            for ev in sup.vlm_stream(
                                image_b64,
                                question,
                                max_tokens=int(body.get("max_tokens", 128)),
                                temperature=float(body.get("temperature", 0.2)),
                            ):
                                if ev.get("event") == "chunk":
                                    pkt = {"id": cid, "object": "chat.completion.chunk", "created": created,
                                           "model": model_id,
                                           "choices": [{"index": 0, "delta": {"content": ev["delta"]}, "finish_reason": None}]}
                                    self.wfile.write(f"data: {json.dumps(pkt, ensure_ascii=False)}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                elif ev.get("event") == "done":
                                    finish = str((ev.get("stats") or {}).get("finish_reason", "stop"))
                                    end_pkt = {"id": cid, "object": "chat.completion.chunk", "created": created,
                                               "model": model_id,
                                               "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}
                                    self.wfile.write(f"data: {json.dumps(end_pkt)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                elif ev.get("event") == "error":
                                    self._sse_write(_sse_error_body(ev.get("error")))
                                    self._sse_write(None)  # [DONE]
                        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                            pass
                        except Exception as sse_err:  # noqa: BLE001 — 7-N01: never leave a 200 body empty
                            try:
                                self._sse_write(_sse_error_body(str(sse_err)))
                                self._sse_write(None)
                            except OSError:
                                pass
                        return
                    try:
                        res = _vision_chat_answer(sup, body, question, image_b64)
                    except Exception as e:  # noqa: BLE001
                        self._send_json(*_error_response(e))
                        return
                    answer = str(res.get("answer", ""))
                    finish = str(res.get("finish_reason", "stop"))
                    self._send_json(200, {
                        "id": cid, "object": "chat.completion", "created": created,
                        "model": model_id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": answer},
                                     "finish_reason": finish}],
                        "usage": {"completion_tokens": int(res.get("output_tokens") or 0)},
                        "ugen300_vlm": {k: v for k, v in res.items()
                                        if k in ("model", "ttft_ms", "total_ms")},
                    })
                    return

                try:
                    if stream:
                        # 6-C13: validate requested model BEFORE sending 200 SSE headers
                        req_model = req.get("model")
                        if req_model and str(req_model).lower() not in ("default", "active", ""):
                            sup.require_model_path(str(req_model))
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.send_header("X-Request-Id", cid)
                        self._cors_headers()
                        self.end_headers()
                        self.close_connection = True
                        finish_reason = None
                        stats: dict[str, Any] = {}
                        # 8-F04: with tools the text is buffered and re-emitted as delta.tool_calls
                        buffer_tools = bool(req.get("tools"))
                        buffered: list[str] = []

                        def _chunk(delta: dict[str, Any], finish: Optional[str] = None) -> None:
                            pkt = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                            self.wfile.write(f"data: {json.dumps(pkt, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        try:
                            for ev in sup.chat_stream(req, is_alive=self._peer_alive):
                                evn = ev.get("event")
                                if evn in ("queued", "started"):  # 8-O09: SSE comment, ignored by clients, visible on the wire
                                    self.wfile.write(f": {evn}\n\n".encode("utf-8"))
                                    self.wfile.flush()
                                elif evn == "chunk":
                                    key = "reasoning_content" if ev.get("kind") == "reasoning" else "content"
                                    if buffer_tools and key == "content":
                                        buffered.append(ev["delta"])
                                    else:
                                        _chunk({key: ev["delta"]})
                                elif evn == "done":
                                    stats = ev.get("stats", {})
                                    finish_reason = stats.get("finish_reason", "stop")
                                    if buffer_tools:
                                        from .llm import parse_tool_call
                                        hit = parse_tool_call(_clean_text("".join(buffered)), allowed_names=_tool_names(req.get("tools")))
                                        if hit:
                                            tc, prose = hit
                                            args = tc["arguments"] if isinstance(tc["arguments"], str) else json.dumps(tc["arguments"], ensure_ascii=False)
                                            _chunk({"role": "assistant", "content": prose or None})
                                            _chunk({"tool_calls": [{"index": 0, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                                                                    "function": {"name": tc["name"], "arguments": args}}]})
                                            finish_reason = "tool_calls"
                                        else:
                                            _chunk({"role": "assistant", "content": _clean_text("".join(buffered))})
                                    _chunk({}, finish_reason)
                                    if include_usage:  # 8-F02
                                        self.wfile.write(f"data: {json.dumps({'id': cid, 'object': 'chat.completion.chunk', 'created': created, 'model': model_id, 'choices': [], 'usage': _usage(stats)})}\n\n".encode("utf-8"))
                                        self.wfile.flush()
                                    self._sse_write(None)
                                elif evn == "error":
                                    self._sse_write(_sse_error_body(ev.get("error")))
                                    self._sse_write(None)
                        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                            pass
                        except Exception as sse_err:  # noqa: BLE001
                            # 6-C13: never write a second HTTP status line into an open 200 SSE body
                            try:
                                self.wfile.write(
                                    f"data: {json.dumps({'error': {'message': str(sse_err), 'type': 'server_error'}})}\n\ndata: [DONE]\n\n".encode("utf-8")
                                )
                                self.wfile.flush()
                            except OSError:
                                pass
                        return

                    parts: list[str] = []
                    reasoning_parts: list[str] = []
                    stats = {}
                    err: Optional[str] = None
                    for ev in sup.chat_stream(req, is_alive=self._peer_alive):
                        if ev.get("event") == "chunk":
                            if ev.get("kind") == "reasoning":
                                reasoning_parts.append(ev["delta"])
                            else:
                                parts.append(ev["delta"])
                        elif ev.get("event") == "done":
                            stats = ev.get("stats", {})
                        elif ev.get("event") == "error":
                            err = ev.get("error")
                    if err:
                        if "exceeds context window" in err:
                            self._send_json(400, {"error": {"message": err, "type": "invalid_request_error", "code": "context_length_exceeded"}})
                        else:
                            self._send_json(500, {"error": {"message": err, "type": "server_error"}})
                        return
                    content_clean = _clean_text("".join(parts))
                    msg_out: dict[str, Any] = {"role": "assistant", "content": content_clean}
                    finish_reason = stats.get("finish_reason", "stop")
                    # D-02/6-C15/8-C09: one parser for Llama <|python_tag|>, Qwen and Qwen3 tool-call formats
                    if req.get("tools"):
                        from .llm import parse_tool_call

                        hit = parse_tool_call(content_clean, allowed_names=_tool_names(req.get("tools")))
                        if hit:
                            tc, prose = hit
                            args = tc["arguments"] if isinstance(tc["arguments"], str) else json.dumps(tc["arguments"], ensure_ascii=False)
                            msg_out["content"] = prose or None  # 8-C09: keep legit assistant text around the call
                            msg_out["tool_calls"] = [{
                                "id": f"call_{uuid.uuid4().hex[:8]}",
                                "type": "function",
                                "function": {"name": tc["name"], "arguments": args},
                            }]
                            finish_reason = "tool_calls"
                    if reasoning_parts:
                        msg_out["reasoning_content"] = _clean_text("".join(reasoning_parts))
                    usage = _usage(stats)
                    self._send_json(
                        200,
                        {
                            "id": cid,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "message": msg_out,
                                "finish_reason": finish_reason,
                                "logprobs": None,
                            }],
                            "usage": usage,
                            "ugen300_stats": stats,
                        },
                    )
                    return
                except Exception as e:  # noqa: BLE001 — 7-C09/8-C11: one error mapper for the whole route
                    self._send_json(*_error_response(e))
                    return

            self._send_json(404, {"error": "not found"})

    # S-20: bind the HTTP socket FIRST; if the port is already taken we fail cleanly with zero orphan workers
    server = _Server((host, port), Handler)
    try:
        sup = WorkerSupervisor(
            initial_model=model,
            kv_dir=kv_dir,
            embed_hef=embed_hef,
            embed_tables=embed_tables,
            embed_tokenizer=embed_tokenizer,
            lora_name=lora_name,
            stt_backend=stt_backend,
            stt_model=stt_model,
            stt_pipeline=stt_pipeline,
            ipc_arena_mb=ipc_arena_mb,
        )
    except Exception:
        server.server_close()
        raise
    sup_ref.append(sup)
    return server, sup


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="UGen300 OpenAI-compatible server")
    ap.add_argument("--worker", help="internal worker mode with model HEF path")
    ap.add_argument("--stt-worker", help="internal STT-only worker mode (backend: host|mock); never opens the VDevice")
    ap.add_argument("--kv-dir", help="optional disk directory for KV-cache snapshots")
    ap.add_argument("--embed-hef", help="optional NPU embedder HEF path")
    ap.add_argument("--embed-tables", help="optional static embedding tables .npz")
    ap.add_argument("--embed-tokenizer", help="optional HuggingFace tokenizer.json")
    ap.add_argument("--model", help="initial LLM HEF name or path")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8470)
    ap.add_argument("--api-key", help="require 'Authorization: Bearer <key>' on /v1/* (env UGEN_API_KEY)")
    ap.add_argument("--cors-origin", default="*", help="Access-Control-Allow-Origin value (default *)")
    ap.add_argument("--lora", default="", help="LoRA adapter name to load with the LLM HEF")
    ap.add_argument("--stt-backend", choices=["host", "npu-hybrid", "npu-ct2", "npu-turbo-ct2", "npu-genai", "mock"],
                    help="STT backend for /v1/audio/transcriptions (default: auto). npu-genai = 100%% on-NPU "
                         "Whisper via genai.Speech2Text; npu-ct2 / npu-turbo-ct2 = split zero-PyTorch ORT INT8 "
                         "NPU encode + dedicated CTranslate2 decode process")
    ap.add_argument("--stt-model", help="CT2 model dir (host) or Whisper model dir for the npu-hybrid decoder")
    ap.add_argument("--stt-pipeline", choices=["auto", "on", "off"], default="auto",
                    help="2.2 adaptive STT routing (default auto): pipelined window stream only for "
                         "npu-turbo-ct2 on clips > 10 s, batch stt_encode otherwise. 'on'/'off' force "
                         "one path for reproducible benchmarks")
    ap.add_argument("--abort-fd", type=int, help="internal: inherited control pipe for mid-stream abort")
    ap.add_argument("--ipc-shm", help="internal: attach this shared-memory arena (children)")
    ap.add_argument("--ipc-arena-mb", type=float, default=96.0,
                    help="zero-copy payload arena size in MB (0 disables; UGEN_IPC_SHM=0 too)")
    ap.add_argument("--certfile", help="optional TLS certificate PEM path (D-09 HTTPS)")
    ap.add_argument("--keyfile", help="optional TLS private key PEM path (D-09 HTTPS)")
    ap.add_argument("--config", help="optional JSON config file supplying defaults (D-09; allowlisted keys)")
    ap.add_argument("--admin-key", help="optional key for /v1/swap, /v1/clock, /v1/abort (8-F05; UGEN_ADMIN_KEY)")
    ap.add_argument("--max-connections", type=int, default=128, help="max simultaneous HTTP connections (8-F04)")
    a = ap.parse_args()

    if a.config:
        # 8-F06: allowlist — a config file must never switch the internal worker modes, the bind host
        # beyond what the operator typed, or the TLS material
        allowed = {
            "port", "model", "kv-dir", "embed-hef", "embed-tables", "embed-tokenizer", "api-key", "admin-key",
            "cors-origin", "lora", "stt-backend", "stt-model", "stt-pipeline", "ipc-arena-mb",
            "certfile", "keyfile",
        }
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            raise SystemExit("--config file must contain a JSON object")
        rejected = sorted(set(cfg) - allowed)
        if rejected:
            raise SystemExit(f"--config: keys not allowed: {', '.join(rejected)} (allowed: {', '.join(sorted(allowed))})")
        for k, v in cfg.items():
            attr = k.replace("-", "_")
            if hasattr(a, attr) and getattr(a, attr) in (None, "", ap.get_default(attr)):
                setattr(a, attr, v)

    if a.stt_worker:
        _stt_worker_main(a.stt_worker, a.stt_model, ipc_shm=a.ipc_shm)
        return

    if a.worker:
        _worker_main(
            a.worker,
            kv_dir=a.kv_dir,
            embed_hef=a.embed_hef,
            embed_tables=a.embed_tables,
            embed_tokenizer=a.embed_tokenizer,
            lora_name=a.lora or "",
            stt_backend=a.stt_backend,
            stt_model=a.stt_model,
            abort_fd=a.abort_fd,
            ipc_shm=a.ipc_shm,
        )
        return

    # 8-F07: a bad/missing certificate must abort BEFORE the worker (and the NPU) is started
    tls_ctx = None
    if a.certfile:
        import ssl

        tls_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls_ctx.load_cert_chain(certfile=a.certfile, keyfile=a.keyfile)

    server, sup = create_server(
        host=a.host,
        port=a.port,
        model=a.model,
        kv_dir=a.kv_dir,
        embed_hef=a.embed_hef,
        embed_tables=a.embed_tables,
        embed_tokenizer=a.embed_tokenizer,
        api_key=a.api_key or os.environ.get("UGEN_API_KEY") or None,
        cors_origin=a.cors_origin,
        lora_name=a.lora or "",
        stt_backend=a.stt_backend,
        stt_model=a.stt_model,
        stt_pipeline=a.stt_pipeline,
        ipc_arena_mb=a.ipc_arena_mb,
        admin_key=a.admin_key or os.environ.get("UGEN_ADMIN_KEY") or None,
        max_connections=a.max_connections,
    )
    scheme = "http"
    if tls_ctx is not None:
        server.socket = tls_ctx.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    print(f"[ugen300] OpenAI API + Web UI listening on {scheme}://{a.host}:{a.port} (active={sup.active_model})", flush=True)

    # R-09: handle SIGTERM cleanly so systemd / container stops flush KV caches & kill workers
    def _on_sigterm(_signum, _frame) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except (ValueError, OSError):  # noqa: BLE001
        pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sup.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
