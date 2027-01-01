"""ugen300.cli - Unified command-line interface for the ASUS UGen300 (Hailo-10H)."""
from __future__ import annotations

import argparse
import json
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


def cmd_serve(args: argparse.Namespace) -> int:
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ugen300", description="ASUS UGen300 (Hailo-10H) SDK & Server CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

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
    ps.add_argument("--stt-backend", choices=["host", "npu-hybrid", "npu-ct2", "npu-turbo-ct2", "mock"],
                    help="STT backend for /v1/audio/transcriptions (default: auto)")
    ps.add_argument("--stt-model", help="CT2 model dir (host) or Whisper model dir (npu-hybrid decoder)")
    ps.add_argument("--api-key", help="Require 'Authorization: Bearer <key>' on /v1/* endpoints "
                                     "(env fallback: UGEN_API_KEY)")
    ps.add_argument("--cors-origin", default="*", help="Access-Control-Allow-Origin value (default: *)")
    ps.add_argument("--ipc-arena-mb", type=float, default=96.0,
                    help="Zero-copy shared-memory payload arena size in MB (0 disables)")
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

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
