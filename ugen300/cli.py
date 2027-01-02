"""ugen300.cli - Unified command-line interface for the ASUS UGen300 (Hailo-10H)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .device import get_device, exit_now

ROOT = Path(__file__).resolve().parent.parent


def cmd_doctor(args: argparse.Namespace) -> int:
    dev = get_device()
    tel = dev.telemetry().to_dict()
    cats = dev.list_models()
    counts = {k: len(v) for k, v in cats.items()}
    print(json.dumps({"ok": True, "telemetry": tel, "models": counts}, indent=2, ensure_ascii=False))
    if not dev.mock:
        exit_now(0)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    if getattr(args, "models_cmd", None) == "pull":
        return cmd_models_pull(args)
    if getattr(args, "models_cmd", None) == "manifest":
        return cmd_models_manifest(args)
    dev = get_device()
    cats = dev.list_models()
    for kind in ("llm", "vlm", "stt", "vision", "other"):
        items = cats.get(kind, [])
        if args.kind and args.kind != kind:
            continue
        print(f"== {kind} ({len(items)}) ==")
        for m in items[: args.limit]:
            print(f"  {m['name']:42s} {m['size_mb']:7.1f} MB  {m['path']}")
    return 0


def cmd_models_manifest(args: argparse.Namespace) -> int:
    from . import models as umodels

    man = umodels.build_manifest(ROOT / "models", hash_files=args.hash)
    out = Path(args.manifest)
    out.write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    n = len(man["models"])
    hashed = sum(1 for e in man["models"].values() if e.get("sha256"))
    print(f"[ugen300] manifest: {n} models -> {out} ({hashed} hashed)")
    return 0


def cmd_models_pull(args: argparse.Namespace) -> int:
    from . import models as umodels

    man = umodels.load_manifest(args.manifest)
    if not man["models"] and not args.names:
        print("[ugen300] empty/missing manifest — run `ugen300 models manifest` first", flush=True)
        return 1
    rows = umodels.pull(args.names, args.manifest, ROOT / "models", manifest=None, fetch_all=args.all)
    for r in rows:
        mark = {"ok": "pulled", "exists": "already present", "error": "ERROR"}.get(r["status"], r["status"])
        extra = f" sha256={r['sha256'][:16]}…" if r.get("sha256") else ""
        err = f" ({r['error']})" if r.get("error") else ""
        print(f"  {mark:15s} {r['name']}{extra}{err}", flush=True)
    bad = sum(1 for r in rows if r["status"] == "error")
    return 1 if bad else 0


_SERVE_FORWARD_FLAGS = (
    "model", "host", "port", "kv_dir", "embed_hef", "embed_tables", "embed_tokenizer",
    "lora", "stt_backend", "stt_model", "stt_pipeline", "api_key", "cors_origin",
    "ipc_arena_mb", "certfile", "keyfile", "config",
)


def _serve_forward_argv(args: argparse.Namespace) -> list[str]:
    """Rebuild a `python -m ugen300.server` argv from the parsed `serve` namespace."""
    av: list[str] = []
    for name in _SERVE_FORWARD_FLAGS:
        v = getattr(args, name, None)
        if v is None or v is False:
            continue
        av += [f"--{name.replace('_', '-')}", str(v)]
    return av


def cmd_serve(args: argparse.Namespace) -> int:
    if getattr(args, "certfile", None) or getattr(args, "keyfile", None) or getattr(args, "config", None):
        # 8-D06: TLS + --config wiring lives in ugen300.server — re-exec it with the
        # forwarded argv instead of duplicating (and diverging from) it here.
        import subprocess
        r = subprocess.run([sys.executable, "-m", "ugen300.server"] + _serve_forward_argv(args))
        return int(r.returncode)
    from .server import create_server
    server, sup = create_server(
        host=args.host,
        port=args.port,
        model=args.model,
        kv_dir=args.kv_dir,
        embed_hef=args.embed_hef,
        embed_tables=args.embed_tables,
        embed_tokenizer=args.embed_tokenizer,
        lora_name=args.lora,
        stt_backend=args.stt_backend,
        stt_model=args.stt_model,
        stt_pipeline=getattr(args, "stt_pipeline", "auto"),
        api_key=args.api_key,
        cors_origin=args.cors_origin,
        ipc_arena_mb=getattr(args, "ipc_arena_mb", 96.0),
    )
    print(f"[ugen300] Serving OpenAI API + Dashboard at http://{args.host}:{args.port} (model={sup.active_model})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sup.shutdown()
        server.server_close()
    return 0


def cmd_bench_vision(args: argparse.Namespace) -> int:
    from .vision import VisionEngine
    eng = VisionEngine(args.hef, pool_size=max(16, args.async_depth), native_output=not args.float32)
    res = eng.benchmark(frames=args.frames, warmup=args.warmup, async_depth=args.async_depth)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not eng.mock:
        exit_now(0)
    return 0


def cmd_bench_kv(args: argparse.Namespace) -> int:
    from .llm import LLMEngine
    eng = LLMEngine(args.hef)
    filler = "The ASUS UGen300 USB AI Accelerator integrates a Hailo-10H NPU with 8 GB LPDDR4X memory and 40 TOPS INT4. " * args.reps
    sys_msg = [{"role": "system", "content": "Answer concisely using the knowledge base:\n" + filler}]
    q_msg = [{"role": "user", "content": "How much memory does the ASUS UGen300 have?"}]

    # Cold prefill + generate
    eng.clear_context()
    cold_ans = eng.generate(sys_msg + q_msg, max_tokens=24, temperature=0.0)
    cold_stats = dict(eng.last_stats)

    # Build snapshot & save
    eng.clear_context()
    _ = eng.generate(sys_msg + [{"role": "user", "content": "Acknowledge."}], max_tokens=2, temperature=0.0)
    t_sv = time.perf_counter()
    blob = eng.save_context()
    save_ms = (time.perf_counter() - t_sv) * 1000.0

    # Reload snapshot & ask new question
    eng.clear_context()
    t_ld = time.perf_counter()
    eng.load_context(blob)
    load_ms = (time.perf_counter() - t_ld) * 1000.0
    warm_ans = eng.generate(q_msg, max_tokens=24, temperature=0.0, clear=False)
    warm_stats = dict(eng.last_stats)
    warm_total_ttft = load_ms + warm_stats["ttft_ms"]
    speedup = cold_stats["ttft_ms"] / max(1.0, warm_total_ttft)

    out = {
        "model": eng.model_name,
        "load_s": round(eng.load_s, 2),
        "snapshot_mb": round(len(blob) / (1024 * 1024), 2),
        "save_ms": round(save_ms, 1),
        "load_ms": round(load_ms, 1),
        "cold_ttft_ms": cold_stats["ttft_ms"],
        "warm_ttft_ms": warm_stats["ttft_ms"],
        "warm_total_ttft_ms": round(warm_total_ttft, 1),
        "ttft_speedup": round(speedup, 2),
        "cold_answer": cold_ans,
        "warm_answer": warm_ans,
        "telemetry": eng.device.telemetry().to_dict(),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    if args.save:
        Path(args.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    if not eng.mock:
        exit_now(0)
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    from .hef import inspect_hef
    print(json.dumps(inspect_hef(args.hef), indent=2, ensure_ascii=False))
    return 0


def cmd_clock(args: argparse.Namespace) -> int:
    dev = get_device()
    ok = dev.set_nnc_clock_mhz(args.mhz)
    print(json.dumps({"ok": ok, "nnc_mhz": args.mhz, "telemetry": dev.telemetry().to_dict()}, indent=2))
    if not dev.mock:
        exit_now(0)
    return 0


def cmd_export_embed(args: argparse.Namespace) -> int:
    from .embeddings import export_embedding_tables
    out = export_embedding_tables(args.model_id, args.out_npz, out_tokenizer=args.tokenizer_json)
    print(f"[ugen300] exported {out} ({out.stat().st_size / 1e6:.2f} MB)")
    return 0


def cmd_recover(args: argparse.Namespace) -> int:  # noqa: ARG001
    import subprocess
    try:
        r = subprocess.run(
            ["hailortcli", "fw-control", "reset", "--reset-type", "reboot"],
            capture_output=True, text=True, timeout=60,
        )
        print((r.stdout + r.stderr).strip())
        return int(r.returncode)
    except subprocess.TimeoutExpired:
        print("[ugen300] recover timed out after 60s", file=sys.stderr)
        return 1
    except OSError as e:  # covers FileNotFoundError: hailortcli not on PATH, spawn failure
        print(f"[ugen300] recover failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


def cmd_transcribe(args: argparse.Namespace) -> int:
    from .transcribe import create_transcriber, format_subtitles, load_audio
    raw = Path(args.audio).read_bytes()
    pcm = load_audio(raw, args.audio)
    tr = create_transcriber(args.backend, device=get_device())
    try:
        res = tr.transcribe(pcm, language=args.language, task=args.task)
    except TypeError:
        res = tr.transcribe(pcm, language=args.language)
    fmt = str(args.format).lower()
    if fmt == "text":
        print(res.get("text", ""))
    elif fmt in ("srt", "vtt"):
        segs = res.get("segments") or [{"start_sec": 0.0, "end_sec": float(res.get("audio_s") or 0.0), "text": res.get("text", "")}]
        print(format_subtitles(segs, fmt=fmt), end="")
    else:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    if not get_device().mock:
        exit_now(0)
    return 0


def cmd_vision(args: argparse.Namespace) -> int:
    from .server import _decode_image_raw, _vision_task_impl
    dev = get_device()
    img = _decode_image_raw(Path(args.image).read_bytes())
    res = _vision_task_impl(
        {"task": args.task, "hef": args.hef or "", "score_thresh": args.score_thresh,
         "embed": args.embed, "preset": args.preset or ""},
        dev, {}, img_arr=img,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not dev.mock:
        exit_now(0)
    return 0


def cmd_vlm(args: argparse.Namespace) -> int:
    from .llm import VLMEngine
    from .server import _decode_image_raw
    dev = get_device()
    img = _decode_image_raw(Path(args.image).read_bytes())
    eng = VLMEngine(args.hef, device=dev)
    if args.stream:
        for ch in eng.stream(img, args.question, max_tokens=args.max_tokens, temperature=args.temperature):
            print(ch, end="", flush=True)
        print()
    else:
        res = eng.analyze(img, args.question, max_tokens=args.max_tokens, temperature=args.temperature)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    if not dev.mock:
        exit_now(0)
    return 0


def _public(obj):
    """8-D06: strip internal IPC keys (_id/event) from anything we print."""
    if isinstance(obj, dict):
        return {k: _public(v) for k, v in obj.items() if k not in ("_id", "event")}
    if isinstance(obj, list):
        return [_public(v) for v in obj]
    return obj


def _http_client_call(server_url: str, method: str, path: str, body: dict | None = None,
                      api_key: str | None = None, timeout: float = 60.0) -> int:
    """8-D06: HTTP client commands must honor --api-key / UGEN_API_KEY, send the Bearer
    header, and fail with ONE clean stderr line (never a traceback)."""
    import socket
    import urllib.error
    import urllib.request
    url = server_url.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        print(f"[ugen300] {method} {path} failed: HTTP {e.code} {e.reason}", file=sys.stderr)
        return 1
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as e:
        print(f"[ugen300] {method} {path} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    try:
        print(json.dumps(_public(json.loads(raw)), indent=2, ensure_ascii=False))
    except ValueError:
        print(raw)
    return 0


def _resolve_api_key(args: argparse.Namespace) -> str | None:
    return getattr(args, "api_key", None) or os.environ.get("UGEN_API_KEY") or None


def cmd_status(args: argparse.Namespace) -> int:
    # 8-D06: surface the live telemetry fields the server now exposes
    return _http_client_call(args.server, "GET", "/v1/telemetry",
                             api_key=_resolve_api_key(args), timeout=args.timeout)


def cmd_swap(args: argparse.Namespace) -> int:
    body: dict = {"model": args.model}
    if args.lora is not None:
        body["lora"] = args.lora
    return _http_client_call(args.server, "POST", "/v1/swap", body,
                             api_key=_resolve_api_key(args), timeout=args.timeout)


def cmd_abort(args: argparse.Namespace) -> int:
    return _http_client_call(args.server, "POST", "/v1/abort", {},
                             api_key=_resolve_api_key(args), timeout=args.timeout)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ugen300", description="ASUS UGen300 (Hailo-10H) SDK & Server CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # 8-D06: shared options for every HTTP client command (Bearer key + bounded wait)
    net = argparse.ArgumentParser(add_help=False)
    net.add_argument("--server", default="http://127.0.0.1:8470", help="ugen300 server base URL")
    net.add_argument("--api-key", help="Bearer key (env fallback: UGEN_API_KEY)")
    net.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds (default 60)")

    sub.add_parser("doctor", help="Show live SoC telemetry and model counts").set_defaults(func=cmd_doctor)

    pm = sub.add_parser("models", help="List discovered .hef models (or manage them: pull/manifest)")
    pm.add_argument("--kind", choices=["llm", "vlm", "stt", "vision", "other"])
    pm.add_argument("--limit", type=int, default=30)
    pm_sub = pm.add_subparsers(dest="models_cmd")
    pp = pm_sub.add_parser("pull", help="Download HEFs from models/manifest.json with sha256 verification")
    pp.add_argument("names", nargs="*", help="model file names, e.g. yolov8n.hef (or --all for everything missing)")
    pp.add_argument("--all", action="store_true", help="download every manifest entry missing locally")
    pp.add_argument("--manifest", default=str(ROOT / "models" / "manifest.json"))
    pmn = pm_sub.add_parser("manifest", help="(Re)build models/manifest.json from the local models tree")
    pmn.add_argument("--hash", action="store_true", help="also compute each HEF's sha256 (slow on 41 GB)")
    pmn.add_argument("--manifest", default=str(ROOT / "models" / "manifest.json"))
    pm.set_defaults(func=cmd_models)

    ps = sub.add_parser("serve", help="Start OpenAI-compatible HTTP/SSE server + Web UI")
    ps.add_argument("--model", help="Initial LLM HEF name or path")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8470)
    ps.add_argument("--kv-dir", help="Disk directory for persistent KV-cache snapshots")
    ps.add_argument("--embed-hef", help="Optional NPU embedder HEF for /v1/embeddings")
    ps.add_argument("--embed-tables", help="Optional static embedding tables .npz")
    ps.add_argument("--embed-tokenizer", help="Optional tokenizer.json for zero-PyTorch embeddings")
    ps.add_argument("--lora", default="", help="LoRA adapter name to load with the LLM HEF")
    ps.add_argument("--stt-backend", choices=["host", "npu-hybrid", "npu-ct2", "npu-turbo-ct2", "npu-genai", "mock"],
                    help="STT backend for /v1/audio/transcriptions (default: auto)")
    ps.add_argument("--stt-model", help="CT2 model dir (host) or Whisper model dir (npu-hybrid decoder)")
    ps.add_argument("--stt-pipeline", choices=["auto", "on", "off"], default="auto",
                    help="Adaptive STT routing (auto|on|off)")
    ps.add_argument("--api-key", help="Require 'Authorization: Bearer <key>' on /v1/* endpoints "
                                     "(env fallback: UGEN_API_KEY)")
    ps.add_argument("--cors-origin", default="*", help="Access-Control-Allow-Origin value (default: *)")
    ps.add_argument("--ipc-arena-mb", type=float, default=96.0,
                    help="Zero-copy shared-memory payload arena size in MB (0 disables)")
    ps.add_argument("--certfile", help="optional TLS certificate PEM path (forwarded to ugen300.server, D-09 HTTPS)")
    ps.add_argument("--keyfile", help="optional TLS private key PEM path (forwarded to ugen300.server)")
    ps.add_argument("--config", help="optional JSON config file supplying defaults (forwarded to ugen300.server)")
    ps.set_defaults(func=cmd_serve)

    pv = sub.add_parser("bench-vision", help="Benchmark vision HEF with reused bindings + async pipeline")
    pv.add_argument("hef")
    pv.add_argument("--frames", type=int, default=60)
    pv.add_argument("--warmup", type=int, default=10)
    pv.add_argument("--async-depth", type=int, default=16)
    pv.add_argument("--float32", action="store_true")
    pv.set_defaults(func=cmd_bench_vision)

    pk = sub.add_parser("bench-kv", help="Benchmark native KV-cache save_context/load_context speedup")
    pk.add_argument("hef")
    pk.add_argument("--reps", type=int, default=35)
    pk.add_argument("--save", help="Optional output JSON path")
    pk.set_defaults(func=cmd_bench_kv)

    pi = sub.add_parser("inspect", help="Inspect HEF v0-v3 binary metadata without opening USB device")
    pi.add_argument("hef")
    pi.set_defaults(func=cmd_inspect)

    pc = sub.add_parser("clock", help="Set Hailo-10H NNC clock frequency (300, 450, 600 MHz)")
    pc.add_argument("mhz", type=int, choices=[300, 450, 600])
    pc.set_defaults(func=cmd_clock)

    pe = sub.add_parser("export-embed", help="Export HF BERT/E5 static embeddings to compact .npz for zero-PyTorch runtime")
    pe.add_argument("model_id")
    pe.add_argument("out_npz")
    pe.add_argument("tokenizer_json")
    pe.set_defaults(func=cmd_export_embed)

    pr = sub.add_parser("recover", help="Non-elevated firmware reset via hailortcli fw-control reset")
    pr.set_defaults(func=cmd_recover)

    pt = sub.add_parser("transcribe", help="Transcribe or translate an audio file (json|text|srt|vtt)")
    pt.add_argument("audio")
    pt.add_argument("--backend", default="npu-genai",
                    choices=["mock", "host", "npu-hybrid", "npu-ct2", "npu-turbo-ct2", "npu-genai"])
    pt.add_argument("--language", default="fr")
    pt.add_argument("--task", default="transcribe", choices=["transcribe", "translate"])
    pt.add_argument("--format", default="json", choices=["json", "text", "srt", "vtt"])
    pt.set_defaults(func=cmd_transcribe)

    pvis = sub.add_parser("vision", help="Run a vision task on an image (detect|pose|face|segment|depth|ocr|restore|upscale|hand)")
    pvis.add_argument("image")
    pvis.add_argument("--task", default="detect")
    pvis.add_argument("--hef", default="")
    pvis.add_argument("--preset", default="")
    pvis.add_argument("--score-thresh", type=float, default=0.25)
    pvis.add_argument("--embed", action="store_true")
    pvis.set_defaults(func=cmd_vision)

    pvlm = sub.add_parser("vlm", help="Analyze an image with a Hailo-10H VLM HEF")
    pvlm.add_argument("hef")
    pvlm.add_argument("image")
    pvlm.add_argument("question")
    pvlm.add_argument("--max-tokens", type=int, default=128)
    pvlm.add_argument("--temperature", type=float, default=0.2)
    pvlm.add_argument("--stream", action="store_true")
    pvlm.set_defaults(func=cmd_vlm)

    pst = sub.add_parser("status", parents=[net], help="Show live telemetry from a running ugen300 server")
    pst.set_defaults(func=cmd_status)

    psw = sub.add_parser("swap", parents=[net], help="Hot-swap the active model on a running ugen300 server")
    psw.add_argument("model")
    psw.add_argument("--lora", default=None)
    psw.set_defaults(func=cmd_swap)

    pab = sub.add_parser("abort", parents=[net], help="Abort the in-flight generation on a running ugen300 server")
    pab.set_defaults(func=cmd_abort)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
