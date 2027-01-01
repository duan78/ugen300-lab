"""bench_stt_matrix.py - unified STT matrix over the six reference clips (S0, NEXT_WORKSTREAMS).

Two modes:
  aggregate (default) : read the existing bench/results/*.json runs (module, hybrid, parakeet,
                        faster-whisper CPU, whisper penalty/turbo_cpu) and write ONE comparable
                        table -> bench/results/stt_matrix.json. No device needed.
  --run BACKEND[,...] : run the listed backends live (one subprocess per backend, bench/.LOCK
                        respected; the CT2-CPU backends run in a device-free process per rule 12).
                        Results are merged into the same stt_matrix.json.

Backends:
  module-small, module-medium   Speech2Text HEFs on the module (models/genai/Whisper-{S,M}.hef)
  fw-small, fw-medium, fw-turbo faster-whisper INT8 on the host CPU (custom_models/_downloads/fw_*_ct2)
  hybrid-v2                     bench_whisper_hybrid_v2.py (NPU b00_05 + torch tail + CT2 decoder)
  parakeet                      bench_fluid_parakeet.py (6 HEFs)

Usage:
  python bench/bench_stt_matrix.py                       # aggregate existing results
  python bench/bench_stt_matrix.py --run fw-small,module-small
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

RES = ROOT / "bench" / "results"
OUT = RES / "stt_matrix.json"
CLIPS = ["en_5s", "en_30s", "en_60s", "fr_5s", "fr_30s", "fr_60s"]

# rows in the existing result JSONs: (file, backend label, x_rt key, wer key, row key)
SOURCES = [
    ("stt_whisper_small_ort_ct2.json", "sm-ort-ct2", "x_rt", "wer_pct", "clips"),
    ("stt_server_pipelined_small.json", "http-sm-pipe", "x_rt", "wer_pct", "rows"),
    ("stt_whisper_small_npu_ct2.json", "sm-npu-ct2", "x_rt", "wer_pct", "clips"),
    ("stt_whisper_turbo_ort_ct2.json", "turbo-v4", "x_rt", "wer_pct", "clips"),
    ("stt_server_pipelined_turbo.json", "http-turbo-pipe", "x_rt", "wer_pct", "rows"),
    ("stt_server_npu_ort_ct2.json", "http-sm-ort-ct2", "x_rt", "wer_pct", "rows"),
    ("stt_server_npu_turbo_ct2.json", "http-turbo-v4", "x_rt", "wer_pct", "rows"),
    ("stt_Whisper-Small.json", "module-small", "speed_x_realtime", "wer", "results"),
    ("stt_Whisper-Medium.json", "module-medium", "speed_x_realtime", "wer", "results"),
    ("unlock_whisper_small_hybrid_v2.json", "hybrid-v2", "x_rt", "wer_pct", "results"),
    ("stt_fluid_parakeet_tdt.json", "parakeet-fp32", "speed_x_realtime", "wer", "results"),
    ("stt_fluid_parakeet_native_pipeline.json", "parakeet", "speed_x_realtime", "wer", "results"),
    ("stt_whisper_turbo_hybrid.json", "turbo-v2", "speed_x_realtime", "wer", "results"),
    ("stt_whisper_turbo_hybrid_v3.json", "turbo-v3", "x_rt", "wer_pct", "rows"),
    ("turbo_cpu.json", "fw-turbo-cpu", "realtime_factor", "wer", "clips"),
]

RUNNERS = {
    "module-small": (str(ROOT / "models" / "genai" / "Whisper-Small.hef"), "bench_whisper_penalty.py"),
    "module-medium": (str(ROOT / "models" / "genai" / "Whisper-Medium.hef"), "bench_whisper_penalty.py"),
    "fw-small": (str(ROOT / "custom_models" / "_downloads" / "fw_small_ct2"), "bench_fw_stt.py"),
    "fw-medium": (str(ROOT / "custom_models" / "_downloads" / "fw_medium_ct2"), "bench_fw_stt.py"),
    "fw-turbo": (str(ROOT / "custom_models" / "_downloads" / "fw_turbo_ct2"), "bench_fw_stt.py"),
}


def _clip_key(audio: str) -> str:
    return str(audio).removesuffix(".wav")


def aggregate() -> dict:
    table: dict[str, dict[str, dict]] = {}
    for fname, backend, k_rt, k_wer, rows_key in SOURCES:
        p = RES / fname
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, list):
            # bench convention: a list of run records, the rows live in the first one
            data = next((d for d in data if isinstance(d, dict) and rows_key in d), data[0] if data else {})
        rows = data.get(rows_key, data) if isinstance(data, dict) else data
        for r in rows:
            if not isinstance(r, dict):
                continue
            audio = _clip_key(r.get("clip") or r.get("audio") or "")
            rt = r.get(k_rt)
            wer = r.get(k_wer)
            if rt is None or wer is None:
                continue
            table.setdefault(audio, {})[backend] = {
                "x_rt": round(float(rt), 2),
                "wer_pct": round(float(wer) * 100 if float(wer) <= 1 else float(wer), 1),
            }
    return table


def run_backends(backends: list[str]) -> dict:
    """Run each backend in its own subprocess and collect rows (device-free for CT2 backends)."""
    bench_dir = ROOT / "bench"
    out: dict[str, dict[str, dict]] = {}
    for b in backends:
        if b not in RUNNERS:
            print(f"[stt-matrix] unknown backend {b} (known: {', '.join(RUNNERS)})", flush=True)
            continue
        model, script = RUNNERS[b]
        if not Path(model).exists():
            print(f"[stt-matrix] {b}: model missing ({model}), skipped", flush=True)
            continue
        out_name = f"stt_matrix_run_{b}.json"
        cmd = [sys.executable, str(bench_dir / script), model,
               "--clips", ",".join(CLIPS), "--out", str(RES / out_name)]
        print(f"[stt-matrix] running {b}: {' '.join(cmd)}", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, cwd=str(bench_dir), capture_output=True, text=True)
        print(f"[stt-matrix] {b}: rc={r.returncode} in {time.perf_counter()-t0:.0f}s", flush=True)
        if r.returncode != 0:
            print(r.stdout[-1500:], r.stderr[-1500:], sep="\n", flush=True)
            continue
        p = RES / out_name
        if p.exists():
            for row in json.loads(p.read_text(encoding="utf-8")):
                audio = _clip_key(row.get("clip", row.get("audio", "")))
                out.setdefault(audio, {})[b] = {
                    "x_rt": round(float(row.get("x_rt", 0)), 2),
                    "wer_pct": round(float(row.get("wer_pct", 0)), 1),
                }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="", help="comma-separated backends to run live (see docstring)")
    ap.add_argument("--save", default=str(OUT))
    a = ap.parse_args()

    table = aggregate()
    if a.run:
        table.update(run_backends([b.strip() for b in a.run.split(",") if b.strip()]))

    # markdown summary, same shape as the plan's baseline table
    backends = sorted({b for clip in table.values() for b in clip})
    lines = ["| clip | " + " | ".join(backends) + " |",
             "|---|" + "---|" * len(backends)]
    for clip in CLIPS + sorted(set(table) - set(CLIPS)):
        cells = []
        for b in backends:
            d = table.get(clip, {}).get(b)
            cells.append(f"{d['x_rt']}x / {d['wer_pct']}%" if d else "-")
        lines.append(f"| `{clip}` | " + " | ".join(cells) + " |")

    out = {"clips": CLIPS, "table": table, "markdown": "\n".join(lines),
           "sources": [s[0] for s in SOURCES if (RES / s[0]).exists()], "host": bc.host_info()}
    Path(a.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[stt-matrix] wrote {a.save}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
