"""Committed live metal verification probe for UGEN300-AUDIT-7 & UGEN300-AUDIT-8 (8-N02).

Starts an isolated private server on port 8712 (NEVER 8499; refuses port 8499 explicitly),
runs all probes (I, 7-C08 validation, V2, Latin boundary, K, M, X2, H, D, T, final health),
and writes ``bench/results/audit7_metal_probe.json`` (``all_ok`` is the conjunction of every probe).

Usage (hardware required — one process on the module at a time):
    env -u MOCKUGEN -u UGEN_API_KEY .venv/Scripts/python.exe bench/audit7_metal_probe.py --port 8712 --api-key auditkey
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 8712
DEFAULT_KEY = "auditkey"
DEFAULT_MODEL = "Llama3.2-1B-Instruct.hef"
FORBIDDEN_PORT = 8499

DENSE_ZH_TEXT = (
    "今天天气很好，我们一起去公园散步，看到很多小朋友在草地上玩耍，鸟儿在树上唱歌，湖水清澈见底，微风拂面非常舒服。" * 200
)[:3700]

_FR_UNIT = "Le chat noir dort sur le canapé pendant que la pluie tombe doucement sur la fenêtre. "
_FR_EXTRA = "La maison est grande et le jardin fleuri sent bon la lavande."


# ---------------------------------------------------------------------------
# Pure evaluation helpers (unit-testable without hardware)
# ---------------------------------------------------------------------------

def eval_probe_i(status: Any, elapsed_s: float, recover_count: Any, max_elapsed_s: float = 5.0) -> dict[str, Any]:
    """Probe I (7-R01): mid-stream disconnect frees NPU cleanly in < 5 s with recover_count == 0."""
    ok = (
        status == 200
        and isinstance(elapsed_s, (int, float))
        and float(elapsed_s) < max_elapsed_s
        and recover_count == 0
    )
    return {
        "ok": ok,
        "status": status,
        "elapsed_s": round(float(elapsed_s), 2),
        "recover_count": recover_count,
        "max_elapsed_s": max_elapsed_s,
    }


def eval_probe_h(
    timeline: list[tuple[float, Any]],
    recover_count: Any,
    worker_alive: Any,
    max_idle_s: float = 3.0,
) -> dict[str, Any]:
    """Probe H (8-D03 / 7-O02): non-stream disconnect at 1.5 s frees NPU (busy=False) within 3 s."""
    t_idle = next((row[0] for row in timeline if row[1] is False), None)
    ok = (
        t_idle is not None
        and float(t_idle) <= max_idle_s
        and recover_count == 0
        and worker_alive is True
    )
    return {
        "ok": ok,
        "time_to_idle_s": t_idle,
        "max_idle_s": max_idle_s,
        "timeline": timeline[:12],
        "recover_count": recover_count,
        "worker_alive": worker_alive,
    }


def eval_probe_d(
    yolo_status: Any,
    yolo_worker_alive: Any,
    smol_status: Any,
    smol_worker_alive: Any,
    recover_count: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Probe D (7-C06 / 8-R06): non-GenAI HEF -> 400 + worker alive; smollm2_135m_4L -> 400/404 + worker alive."""
    d_yolo = {
        "ok": yolo_status == 400 and yolo_worker_alive is True and recover_count == 0,
        "status": yolo_status,
        "worker_alive": yolo_worker_alive,
        "recover_count": recover_count,
    }
    d_smol = {
        "ok": smol_status in (400, 404) and smol_worker_alive is True and recover_count == 0,
        "status": smol_status,
        "worker_alive": smol_worker_alive,
        "recover_count": recover_count,
    }
    return d_yolo, d_smol


def eval_probe_k(status: Any, body: Any) -> dict[str, Any]:
    """Probe K (8-R01 / 8-C01): 3 700 Chinese chars must be rejected 400 context_length_exceeded, never 200."""
    code = (body.get("error") or {}).get("code") if isinstance(body, dict) else None
    ok = status == 400 and code == "context_length_exceeded"
    return {
        "ok": ok,
        "status": status,
        "code": code,
        "chars": len(DENSE_ZH_TEXT),
    }


def eval_probe_m(status: Any, body: Any, est_content_tokens: int | None) -> dict[str, Any]:
    """Probe M (8-R02 / 8-C01): 41-message conversation (~1 940 tokens) -> 400 or context_tokens <= 2048."""
    stats = body.get("ugen300_stats") if isinstance(body, dict) else None
    ctx_tokens = stats.get("context_tokens") if isinstance(stats, dict) else None
    code = (body.get("error") or {}).get("code") if isinstance(body, dict) else None
    ok = (status == 400) or (
        status == 200
        and isinstance(ctx_tokens, int)
        and ctx_tokens <= 2048
    )
    return {
        "ok": ok,
        "status": status,
        "code": code,
        "est_content_tokens": est_content_tokens,
        "context_tokens": ctx_tokens,
    }


def eval_probe_x2(
    st1: Any,
    st2: Any,
    ttft2_ms: float | None,
    st_rej: Any,
    st3: Any,
    ttft3_ms: float | None,
    fast_turn_threshold_ms: float = 500.0,
    after_reject_max_ms: float = 1000.0,
) -> dict[str, Any]:
    """Probe X2 (8-D02 / 8-C06): rejected long prompt must not slow the next turn of a live conversation.

    When turn 2 TTFT < 500 ms (incremental prefill active), turn 3 TTFT after the rejected prompt
    must remain < 1 000 ms.
    """
    statuses_ok = st1 == 200 and st2 == 200 and st_rej == 400 and st3 == 200
    if not statuses_ok or ttft2_ms is None or ttft3_ms is None:
        ok = False
    elif float(ttft2_ms) < fast_turn_threshold_ms:
        ok = float(ttft3_ms) < after_reject_max_ms
    else:
        ok = False  # turn 2 did not hit incremental prefill (< 500 ms), precondition unmet
    return {
        "ok": ok,
        "turn1_status": st1,
        "turn2_status": st2,
        "turn2_ttft_ms": ttft2_ms,
        "rejected_status": st_rej,
        "turn3_status": st3,
        "turn3_ttft_ms": ttft3_ms,
        "fast_turn_threshold_ms": fast_turn_threshold_ms,
        "after_reject_max_ms": after_reject_max_ms,
    }


def eval_probe_t(
    swap_vlm_status: Any,
    tel_status: Any,
    tel_worker_alive: Any,
    health_status: Any,
    health_worker_alive: Any,
    swap_back_status: Any,
    health_back_status: Any,
    health_back_alive: Any,
) -> dict[str, Any]:
    """Probe T (8-D01 / 8-C02): /v1/telemetry after swap to Qwen2-VL-2B-Instruct.hef -> 200 + worker_alive."""
    ok = (
        swap_vlm_status == 200
        and tel_status == 200
        and tel_worker_alive is True
        and health_status == 200
        and health_worker_alive is True
        and swap_back_status == 200
        and health_back_status == 200
        and health_back_alive is True
    )
    return {
        "ok": ok,
        "swap_vlm_status": swap_vlm_status,
        "telemetry_status": tel_status,
        "telemetry_worker_alive": tel_worker_alive,
        "health_status": health_status,
        "health_worker_alive": health_worker_alive,
        "swap_back_status": swap_back_status,
        "health_back_status": health_back_status,
        "health_back_alive": health_back_alive,
    }


def eval_probe_v2_case(name: str, status: Any, body: Any = None) -> dict[str, Any]:
    """Probe V2 (8-R04 / 8-R05 / 8-C03): validation of null, huge int 10**400, and frequency_penalty 0.0.

    - ``max_tokens: 10**400`` must return HTTP 400 (never a closed connection or 5xx).
    - ``frequency_penalty: 0.0`` must return HTTP 200.
    - ``max_tokens: null`` and ``temperature: null`` must NEVER close the connection or 5xx:
      returns HTTP 200 (per 8-C03 OpenAI SDK ``null`` = absent) or HTTP 400 (if rejected).
    """
    if status == "closed_connection" or not isinstance(status, int):
        ok = False
    elif name == "max_tokens_10pow400":
        ok = status == 400
    elif name == "frequency_penalty_zero":
        ok = status == 200
    elif name in ("max_tokens_null", "temperature_null"):
        ok = status in (200, 400)
    else:
        ok = status in (200, 400)
    return {
        "ok": ok,
        "status": status,
        "error": body.get("error") if isinstance(body, dict) else None,
    }


def compute_all_ok(results: dict[str, dict[str, Any]]) -> bool:
    """``all_ok`` must be the conjunction of every recorded probe."""
    return bool(results) and all(bool(v.get("ok")) for v in results.values())


def build_41_message_conversation(
    tokenize_fn: Callable[[str], int],
    target_tokens: int = 1940,
) -> tuple[list[dict[str, str]], int]:
    """Construct a 41-message conversation whose content totals ~1 940 tokens (~1900..1980)."""
    msgs: list[dict[str, str]] = []
    for i in range(41):
        role = "user" if i % 2 == 0 else "assistant"
        msgs.append({"role": role, "content": (_FR_UNIT * 2).strip()})
    k = 0
    while k < len(msgs):
        est = int(tokenize_fn("\n".join(m["content"] for m in msgs)))
        if est >= target_tokens:
            break
        msgs[k]["content"] += " " + _FR_EXTRA
        k += 1
    # If still below target (e.g. short tokenizer), extend proportionally
    extra_rounds = 0
    while int(tokenize_fn("\n".join(m["content"] for m in msgs))) < target_tokens and extra_rounds < 20:
        for m in msgs:
            m["content"] += " " + _FR_UNIT.strip()
        extra_rounds += 1
    msgs[-1] = {
        "role": "user",
        "content": "Écris maintenant une longue histoire de deux cents mots sur un renard qui apprend à nager.",
    }
    est = int(tokenize_fn("\n".join(m["content"] for m in msgs)))
    return msgs, est


# ---------------------------------------------------------------------------
# HTTP & server lifecycle helpers (isolated private port, never 8499)
# ---------------------------------------------------------------------------

class _Client:
    def __init__(self, port: int, api_key: str) -> None:
        self.port = port
        self.api_key = api_key

    def req(
        self,
        method: str,
        path: str,
        body: Any = None,
        key: str | None = "__DEFAULT__",
        timeout: float = 60.0,
    ) -> tuple[Any, Any]:
        hdr_key = self.api_key if key == "__DEFAULT__" else key
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        headers: dict[str, str] = {}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if hdr_key:
            headers["Authorization"] = f"Bearer {hdr_key}"
        try:
            c.request(method, path, body=data, headers=headers)
            r = c.getresponse()
            raw = r.read()
            status: Any = r.status
        except (http.client.HTTPException, OSError) as exc:
            return "closed_connection", {"_exc": f"{type(exc).__name__}: {exc}"}
        finally:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:  # noqa: BLE001
            parsed = {"_raw": raw[:300].decode("utf-8", "replace")}
        return status, parsed

    def raw_post_and_close_after(self, path: str, body: dict[str, Any], delay_s: float, timeout: float = 15.0) -> None:
        """Send a POST request over a raw TCP socket, sleep *delay_s*, then abruptly close the socket."""
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdr = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Authorization: Bearer {self.api_key}\r\n"
            f"Content-Length: {len(data)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8")
        s = socket.create_connection(("127.0.0.1", self.port), timeout=timeout)
        try:
            s.sendall(hdr + data)
            time.sleep(delay_s)
        finally:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass

    def stream_disconnect_after_first_chunk(self, messages: list[dict[str, Any]], max_tokens: int = 120) -> None:
        body = {"messages": messages, "max_tokens": max_tokens, "stream": True}
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        hdr = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Authorization: Bearer {self.api_key}\r\n"
            f"Content-Length: {len(data)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8")
        s = socket.create_connection(("127.0.0.1", self.port), timeout=30.0)
        try:
            s.sendall(hdr + data)
            buf = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                buf += chunk
                if b"\r\n\r\n" in buf:
                    _, buf = buf.split(b"\r\n\r\n", 1)
                    while b"\n\n" not in buf:
                        more = s.recv(4096)
                        if not more:
                            break
                        buf += more
                    for block in buf.split(b"\n\n"):
                        for line in block.split(b"\n"):
                            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                                return
        finally:
            try:
                s.close()
            except Exception:  # noqa: BLE001
                pass

    def tokenize_count(self, text: str) -> int:
        st, js = self.req("POST", "/v1/tokenize", {"text": text}, timeout=60.0)
        if st != 200 or not isinstance(js, dict):
            raise RuntimeError(f"/v1/tokenize failed: status={st} body={js}")
        return int(js.get("count", 0))

    def text_with_tokens(self, target_n: int) -> str:
        text = _FR_UNIT * (target_n // 12 + 20)
        words = text.split(" ")
        lo, hi = 0, len(words)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.tokenize_count(" ".join(words[:mid])) <= target_n:
                lo = mid
            else:
                hi = mid - 1
        return " ".join(words[:lo])

    def busy_timeline(self, max_seconds: float = 15.0, step: float = 0.25, stop_after_idle: int = 2) -> list[tuple[float, Any]]:
        tl: list[tuple[float, Any]] = []
        t0 = time.perf_counter()
        idle_seen = 0
        while time.perf_counter() - t0 < max_seconds:
            _st, tel = self.req("GET", "/v1/telemetry", timeout=10.0)
            busy_val = tel.get("busy") if isinstance(tel, dict) else None
            elapsed = round(time.perf_counter() - t0, 2)
            if not tl or tl[-1][1] != busy_val:
                tl.append((elapsed, busy_val))
            if busy_val is False:
                idle_seen += 1
                if idle_seen >= stop_after_idle:
                    break
            else:
                idle_seen = 0
            time.sleep(step)
        return tl


def _kill_process_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            subprocess.run(["pkill", "-9", "-P", str(proc.pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            pass
        try:
            os.kill(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        proc.wait(timeout=10.0)
    except Exception:  # noqa: BLE001
        pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Live metal probe for UGEN300-AUDIT-7 & UGEN300-AUDIT-8 fixes.")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Private server port (default: {DEFAULT_PORT}; never 8499)")
    ap.add_argument("--api-key", default=DEFAULT_KEY, help=f"API key passed via --api-key (default: {DEFAULT_KEY})")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Initial LLM model (default: {DEFAULT_MODEL})")
    ap.add_argument("--out", default=str(ROOT / "bench" / "results" / "audit7_metal_probe.json"),
                    help="Output JSON path")
    args = ap.parse_args(argv)
    if args.port == FORBIDDEN_PORT:
        ap.error(f"Port {FORBIDDEN_PORT} is forbidden — use a private port such as {DEFAULT_PORT}")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    client = _Client(args.port, args.api_key)

    env = dict(os.environ)
    env.pop("MOCKUGEN", None)
    env.pop("UGEN_API_KEY", None)
    popen_kw: dict[str, Any] = {
        "cwd": str(ROOT),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ugen300.server",
            "--model",
            args.model,
            "--port",
            str(args.port),
            "--stt-backend",
            "mock",
            "--api-key",
            args.api_key,
        ],
        **popen_kw,
    )
    results: dict[str, dict[str, Any]] = {}
    try:
        ready = False
        for _ in range(180):
            try:
                st, d = client.req("GET", "/health", key=None, timeout=3.0)
                if st == 200 and isinstance(d, dict) and d.get("worker_alive"):
                    ready = True
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        assert ready, "server failed to become ready"

        # 1. Probe I (7-R01): mid-stream disconnect must NOT deadlock server (< 5 s & recover_count == 0)
        t0 = time.perf_counter()
        client.stream_disconnect_after_first_chunk(
            [{"role": "user", "content": "Count slowly from 1 to 100 in words."}],
            max_tokens=120,
        )
        time.sleep(0.5)
        st, _d = client.req(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 8},
            timeout=20.0,
        )
        dt = round(time.perf_counter() - t0, 2)
        _hst, hd = client.req("GET", "/health", key=None, timeout=10.0)
        rec_i = hd.get("recover_count") if isinstance(hd, dict) else None
        results["probe_i_disconnect_no_deadlock"] = eval_probe_i(st, dt, rec_i, max_elapsed_s=5.0)

        # 2. Strict validation (7-C08)
        for name, payload in (
            ("stream_str", {"messages": [{"role": "user", "content": "hi"}], "stream": "false"}),
            ("max_tokens_bool", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": True}),
            ("top_k_huge", {"messages": [{"role": "user", "content": "hi"}], "top_k": 10**9}),
            ("freq_pen_10", {"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": 10.0}),
        ):
            st, _d = client.req("POST", "/v1/chat/completions", payload, timeout=30.0)
            results[f"bad_{name}"] = {"ok": st == 400, "status": st}

        # 3. Probe V2 (8-R04 / 8-R05 / 8-C03): null params, 10**400 never close connection; frequency_penalty 0.0 -> 200
        base_msg = [{"role": "user", "content": "Say OK."}]
        for v2_name, payload in (
            ("max_tokens_null", {"messages": base_msg, "max_tokens": None}),
            ("temperature_null", {"messages": base_msg, "max_tokens": 8, "temperature": None}),
            ("max_tokens_10pow400", {"messages": base_msg, "max_tokens": 10**400}),
            ("frequency_penalty_zero", {"messages": base_msg, "max_tokens": 8, "frequency_penalty": 0.0}),
        ):
            st, body = client.req("POST", "/v1/chat/completions", payload, timeout=30.0)
            results[f"v2_{v2_name}"] = eval_probe_v2_case(v2_name, st, body)

        # 4. Context boundary (7-R05 / 7-C04): ~2000 tokens Latin must be rejected cleanly with 400
        prompt_2000 = "hello " * 2000
        st, d = client.req(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": prompt_2000}], "max_tokens": 16},
            timeout=20.0,
        )
        code = (d.get("error") or {}).get("code") if isinstance(d, dict) else None
        results["context_boundary_2000_rejected"] = {
            "ok": st == 400 and code == "context_length_exceeded",
            "status": st,
            "code": code,
        }

        # 5. Probe K (8-R01 / 8-C01): 3 700 chars of Chinese must be rejected 400 context_length_exceeded
        st, body = client.req(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": DENSE_ZH_TEXT}], "max_tokens": 16},
            timeout=30.0,
        )
        results["probe_k_dense_script_zh"] = eval_probe_k(st, body)

        # 6. Probe M (8-R02 / 8-C01): 41-message conversation of ~1 940 content tokens
        msgs_41, est_41 = build_41_message_conversation(client.tokenize_count, target_tokens=1940)
        st, body = client.req(
            "POST",
            "/v1/chat/completions",
            {"messages": msgs_41, "max_tokens": 64, "temperature": 0.0},
            timeout=60.0,
        )
        results["probe_m_multiturn_41msgs"] = eval_probe_m(st, body, est_41)

        # 7. Probe X2 (8-D02 / 8-C06): rejected long prompt must not slow the next turn of a live conversation
        prefix_1500 = client.text_with_tokens(1500)
        m1 = [{"role": "user", "content": prefix_1500 + " Retiens bien : mon chien s'appelle Rex."}]
        st1, a = client.req(
            "POST",
            "/v1/chat/completions",
            {"messages": m1, "max_tokens": 200, "temperature": 0.0, "stream": False},
            timeout=120.0,
        )
        ans1 = ""
        if isinstance(a, dict) and a.get("choices"):
            ans1 = str(a["choices"][0]["message"].get("content") or "")
        hist = m1 + [{"role": "assistant", "content": ans1}]
        st2, b = client.req(
            "POST",
            "/v1/chat/completions",
            {
                "messages": hist + [{"role": "user", "content": "Réponds court : quel est son nom ?"}],
                "max_tokens": 40,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=60.0,
        )
        ttft2 = (b.get("ugen300_stats") or {}).get("ttft_ms") if isinstance(b, dict) else None
        long_text = client.text_with_tokens(9604)
        st_rej, _r = client.req(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": long_text + " Résume."}], "max_tokens": 30},
            timeout=60.0,
        )
        st3, c = client.req(
            "POST",
            "/v1/chat/completions",
            {
                "messages": hist + [{"role": "user", "content": "Réponds court : et son surnom ?"}],
                "max_tokens": 40,
                "temperature": 0.0,
                "stream": False,
            },
            timeout=60.0,
        )
        ttft3 = (c.get("ugen300_stats") or {}).get("ttft_ms") if isinstance(c, dict) else None
        results["probe_x2_reject_preserves_live_conversation"] = eval_probe_x2(
            st1, st2, ttft2, st_rej, st3, ttft3
        )

        # 8. Probe H (8-D03 / 7-O02): non-stream disconnect at 1.5 s must free NPU within 3 s
        client.raw_post_and_close_after(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Écris un très long essai sur l'océan."}],
                "max_tokens": 200,
                "stream": False,
            },
            delay_s=1.5,
        )
        tl_h = client.busy_timeline(max_seconds=15.0, step=0.25, stop_after_idle=2)
        _hst, hd_h = client.req("GET", "/health", key=None, timeout=10.0)
        results["probe_h_nonstream_disconnect"] = eval_probe_h(
            tl_h,
            recover_count=hd_h.get("recover_count") if isinstance(hd_h, dict) else None,
            worker_alive=hd_h.get("worker_alive") if isinstance(hd_h, dict) else None,
            max_idle_s=3.0,
        )

        # 9. Probe D (7-C06 / 8-R06): swap to non-GenAI HEF -> 400 + alive; swap to smollm2_135m_4L -> 400/404 + alive
        st_yolo, _dy = client.req("POST", "/v1/swap", {"model": "models/community/yolo11s_kitti.hef"}, timeout=30.0)
        _hy, hy_body = client.req("GET", "/health", key=None, timeout=10.0)
        yolo_alive = hy_body.get("worker_alive") if isinstance(hy_body, dict) else None
        yolo_rec = hy_body.get("recover_count") if isinstance(hy_body, dict) else None

        st_smol, _ds = client.req("POST", "/v1/swap", {"model": "smollm2_135m_4L"}, timeout=30.0)
        _hs, hs_body = client.req("GET", "/health", key=None, timeout=10.0)
        smol_alive = hs_body.get("worker_alive") if isinstance(hs_body, dict) else None
        smol_rec = hs_body.get("recover_count") if isinstance(hs_body, dict) else None

        d_yolo, d_smol = eval_probe_d(st_yolo, yolo_alive, st_smol, smol_alive, smol_rec)
        d_yolo["recover_count"] = yolo_rec
        results["probe_d_swap_non_genai_yolo"] = d_yolo
        results["probe_d_swap_smollm2_rejected"] = d_smol

        # 10. Probe T (8-D01 / 8-C02): swap to Qwen2-VL-2B-Instruct.hef -> /v1/telemetry 200 worker_alive & /health 200 -> swap back
        st_swap_vlm, _ = client.req("POST", "/v1/swap", {"model": "Qwen2-VL-2B-Instruct.hef"}, timeout=180.0)
        st_tel_vlm, tel_vlm = client.req("GET", "/v1/telemetry", timeout=20.0)
        tel_vlm_alive = tel_vlm.get("worker_alive") if isinstance(tel_vlm, dict) else None
        st_h_vlm, h_vlm = client.req("GET", "/health", key=None, timeout=10.0)
        h_vlm_alive = h_vlm.get("worker_alive") if isinstance(h_vlm, dict) else None
        st_swap_back, _ = client.req("POST", "/v1/swap", {"model": args.model}, timeout=180.0)
        st_h_back, h_back = client.req("GET", "/health", key=None, timeout=10.0)
        h_back_alive = h_back.get("worker_alive") if isinstance(h_back, dict) else None
        results["probe_t_vlm_swap_telemetry"] = eval_probe_t(
            st_swap_vlm,
            st_tel_vlm,
            tel_vlm_alive,
            st_h_vlm,
            h_vlm_alive,
            st_swap_back,
            st_h_back,
            h_back_alive,
        )

        # 11. Final health
        hst, hd = client.req("GET", "/health", key=None, timeout=10.0)
        results["final_health"] = {
            "ok": hst == 200 and isinstance(hd, dict) and bool(hd.get("worker_alive")) and hd.get("recover_count") == 0,
            "status": hst,
            "worker_alive": hd.get("worker_alive") if isinstance(hd, dict) else None,
            "recover_count": hd.get("recover_count") if isinstance(hd, dict) else None,
        }

        all_ok = compute_all_ok(results)
        out = {
            "all_ok": all_ok,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "port": args.port,
            "model": args.model,
            "results": results,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(out, indent=2, ensure_ascii=False))
        assert all_ok, "One or more audit7/audit8 metal probes failed"
    finally:
        _kill_process_tree(proc)


if __name__ == "__main__":
    main()
