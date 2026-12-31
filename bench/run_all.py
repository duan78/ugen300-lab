"""
run_all.py - runs every benchmark, one model per process, then builds the report.

Usage: python run_all.py [--only vision|llm|vlm|stt] [--model NAME] [--quick]
Each model runs in its own interpreter because a large model occupies most of the 8 GB
of device memory, and because the device is never released explicitly (see bench_common).
Model kind: models/vision/ -> vision; otherwise "Whisper" -> stt, "-vl" -> vlm, else llm.
Results: bench/results/*.json and bench/results/REPORT.md.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import bench_common as bc

HERE = Path(__file__).resolve().parent


def reset_device():
    """Optional pause between models (HailoRT 5.5.0 no longer requires a reboot/re-flash)."""
    import os
    import time as _t
    wait_s = float(os.environ.get("UGEN_RESET_SLEEP", "0"))
    if wait_s > 0:
        _t.sleep(wait_s)
    return True
def classify(path):
    if path.parent.name == "vision":
        return "vision"
    n = path.stem.lower()
    if "whisper" in n:
        return "stt"
    if "-vl" in n:
        return "vlm"
    return "llm"


# Per-kind wall-clock caps: a wedged configure() on a large GenAI HEF must not block the whole
# suite and the device lock forever. On expiry the child is killed and an error row is recorded.
BENCH_TIMEOUT_S = {
    "vision": float(os.environ.get("UGEN_BENCH_TIMEOUT_VISION", "600")),
    "stt": float(os.environ.get("UGEN_BENCH_TIMEOUT_STT", "1800")),
    "vlm": float(os.environ.get("UGEN_BENCH_TIMEOUT_VLM", "2400")),
    "llm": float(os.environ.get("UGEN_BENCH_TIMEOUT_LLM", "2400")),
}


def run(script, hef, extra=(), kind="llm"):
    cmd = [sys.executable, str(HERE / script), str(hef), *extra]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=str(HERE), timeout=BENCH_TIMEOUT_S.get(kind, 1800.0))
        rc = p.returncode
    except subprocess.TimeoutExpired as e:
        print(f"<<< TIMEOUT after {BENCH_TIMEOUT_S.get(kind, 1800.0):.0f}s — child killed", flush=True)
        out = (e.stdout or b"") + b"\n" + (e.stderr or b"")
        try:
            bc.fail(kind, str(hef), f"timeout after {BENCH_TIMEOUT_S.get(kind, 1800.0):.0f}s")
        except Exception:
            pass
        rc = -9
    print(f"<<< exit={rc} in {time.time() - t:.0f}s", flush=True)
    return rc


def _load_result(f):
    """Return the first result dict of a result file, or None for aggregates/invalid files."""
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        return data[0]
    return None


def build_report():
    rows = [r for r in (_load_result(f) for f in sorted(bc.RESULTS.glob("*.json"))
                        if f.name != "host.json")
            if r is not None]
    info = bc.host_info()
    md = ["# Benchmark ASUS UGen300 USB (Hailo-10H)", ""]
    md += [f"- Machine : {info.get('machine')} - {info.get('cpu')} - {info.get('ram_gb')} Go RAM",
           f"- Système : {info.get('os')}, Python {info.get('python')}, HailoRT {info.get('hailort_python')}",
           f"- HailoRT Python : {info.get('hailort_python')}", ""]

    def by_prefix(prefix):
        out = []
        for f in sorted(bc.RESULTS.glob(f"{prefix}_*.json")):
            r = _load_result(f)
            if r is not None:
                out.append((f.stem[len(prefix) + 1:], r))
        return out

    def table(title, prefix, header, line):
        md.extend([f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)])
        for name, r in by_prefix(prefix):
            md.append("| " + " | ".join(str(c) for c in ([name] + line(r))) + " |"
                       if r.get("status") == "ok" else f"| {name} | ERREUR : {r.get('error', '')[:120]} |")
        md.append("")

    table("Vision (détection, pose, OCR, restauration)", "vision",
          ["Modèle", "Taille Mo", "Entrée", "Latence moy. ms", "p95 ms", "img/s", "img/s (lot de 8)", "Chargement s"],
          lambda r: [r["size_mb"], "x".join(map(str, r["input_shape"])), f"{r['latency_ms']['mean']:.2f}",
                     f"{r['latency_ms']['p95']:.2f}", f"{r['fps_sync']:.1f}", f"{r['fps_batch8']:.1f}", f"{r['load_s']:.2f}"])

    md.extend(["## LLM (texte)", "",
               "| Modèle | Taille Mo | Contexte max | Charge s | Prompt | Tokens entrée | Préfill tok/s | 1er token ms | Décodage tok/s | Global tok/s | Tokens sortie |",
               "|---|---|---|---|---|---|---|---|---|---|---|"])
    for name, r in by_prefix("llm"):
        if r.get("status") != "ok":
            md.append(f"| {name} | ERREUR : {r.get('error', '')[:120]} |")
            continue
        first = True
        for c in r["cases"]:
            md.append(f"| {name if first else ''} | {r['size_mb'] if first else ''} | {r['max_context'] if first else ''} | "
                      f"{r['load_s']:.1f} | {c['case']} | {c['input_tokens']:.0f} | {c['prefill_tok_s']:.0f} | "
                      f"{c['ttft_s'] * 1000:.0f} | {c['decode_tok_s']:.1f} | {c['tok_s_end_to_end']:.1f} | {c['output_tokens']:.0f} |")
            first = False
    md.append("")

    md.extend(["## VLM (image + texte)", "",
               "| Modèle | Taille Mo | Charge s | Question | 1er token ms | Décodage tok/s | Temps total s | Réponse |",
               "|---|---|---|---|---|---|---|---|"])
    for name, r in by_prefix("vlm"):
        if r.get("status") != "ok":
            md.append(f"| {name} | ERREUR : {r.get('error', '')[:120]} |")
            continue
        for c in r["cases"]:
            answer = c["runs"][0]["answer"].replace("|", "/").replace("\n", " ")[:160]
            md.append(f"| {name} | {r['size_mb']} | {r['load_s']:.1f} | {c['case']} | {c['ttft_s'] * 1000:.0f} | "
                      f"{c['decode_tok_s']:.1f} | {c['total_s']:.2f} | {answer} |")
    md.append("")

    md.extend(["## Reconnaissance vocale (Whisper)", "",
               "| Modèle | Taille Mo | Charge s | Audio | Tâche | Durée s | Traitement s | x temps réel | Taux d'erreur mots | Transcription |",
               "|---|---|---|---|---|---|---|---|---|---|"])
    for name, r in by_prefix("stt"):
        if r.get("status") != "ok":
            md.append(f"| {name} | ERREUR : {r.get('error', '')[:120]} |")
            continue
        for x in r["results"]:
            text = x["transcript"].replace("|", "/").replace("\n", " ")[:120]
            md.append(f"| {name} | {r['size_mb']} | {r['load_s']:.1f} | {x['audio']} | {x['task']} | {x['duration_s']:.1f} | "
                      f"{x['process_s']['mean']:.2f} | {x['speed_x_realtime']:.1f} | "
                      + (f"{x['wer']:.1%}" if x.get('wer') is not None else "—") + f" | {text} |")
    md.append("")

    # Quality probe in French (bench_llm_fr.py): speed says nothing about answers
    fr = by_prefix("fr")
    if fr:
        md.extend(["## Qualité en français (LLM)", "",
                   "34 questions à choix multiple posées en français (10 culture, 10 langue, 8 logique, 6 lecture), "
                   "réponse attendue sous forme de lettre. Indicatif seulement : un item vaut près de 3 points.", "",
                   "| Modèle | Score | Culture | Langue | Logique | Lecture | Décodage tok/s |",
                   "|---|---|---|---|---|---|---|"])
        decode = {n: c["decode_tok_s"] for n, r in by_prefix("llm") if r.get("status") == "ok"
                  for c in r["cases"] if c["case"] == "short"}
        for name, r in fr:
            if r.get("status") != "ok":
                md.append(f"| {name} | ERREUR : {r.get('error', '')[:120]} |")
                continue
            cat = r["by_category"]
            md.append(f"| {name} | {r['score']:.0%} | {cat['culture']:.0%} | {cat['langue']:.0%} | "
                      f"{cat['logique']:.0%} | {cat['lecture']:.0%} | {decode.get(name, 0):.1f} |")
        md.extend(["", "DeepSeek-R1 est un modèle de raisonnement : il réfléchit à voix haute avant de répondre, "
                    "donc sa lettre arrive après la limite de tokens. Son 0 % n'est pas une mesure.", ""])
        md.append("")

    # Encoder / decoder cost split of the Whisper models (bench_whisper_scaling.py)
    sc = by_prefix("scaling")
    if sc:
        md.extend(["## Whisper : coût de l'encodeur et du décodeur", "",
                   "Mesuré par `bench_whisper_scaling.py` : clips silencieux de 5 à 60 s, puis huit clips de 4 à 30 mots "
                   "tenant dans une seule fenêtre ; la droite qui les traverse donne le coût d'une fenêtre "
                   "(ordonnée) et celui d'un token (pente).", "",
                   "| Modèle | Couches enc. / déc. | Encodeur s par fenêtre de 10 s | Décodeur ms par token |",
                   "|---|---|---|---|"])
        for name, r in sc:
            if r.get("status") != "ok":
                md.append(f"| {name} | ERREUR : {r.get('error', '')[:120]} |")
                continue
            md.append(f"| {name} | {r['encoder_layers']} / {r['decoder_layers']} | "
                      f"{r['encoder_s_per_window']:.2f} | {r['decoder_s_per_token'] * 1000:.1f} |")
        med = next((r for n, r in sc if n.lower().endswith("medium") and r.get("status") == "ok"), None)
        if med:
            # same architecture family: time scaled by layers x d_model^2 of each stage
            k_enc = (32 * 1280 ** 2) / (24 * 1024 ** 2)
            k_dec = (4 * 1280 ** 2) / (24 * 1024 ** 2)
            enc, dec = med["encoder_s_per_window"], med["decoder_s_per_token"]
            tok = 230  # about what a 60 s comment contains
            t_med, t_turbo = 6 * enc + tok * dec, 6 * enc * k_enc + tok * dec * k_dec
            md.extend(["",
                       f"Projection pour **whisper-large-v3-turbo** (32 couches encodeur, 4 décodeur, même largeur que large-v3) "
                       f"à partir de Whisper-Medium, en supposant le temps proportionnel à couches × largeur² : "
                       f"encodeur × {k_enc:.2f}, décodeur × {k_dec:.2f}. Pour 60 s de parole (~{tok} tokens) : "
                       f"Medium {t_med:.0f} s, turbo estimé {t_turbo:.0f} s ({60 / t_turbo:.1f}× temps réel). "
                       "Hypothèse non vérifiée : ce modèle n'existe pas au format HEF.", ""])
        md.append("")

    bc.RESULTS.mkdir(parents=True, exist_ok=True)
    (bc.RESULTS / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    (bc.RESULTS / "host.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport: {bc.RESULTS / 'REPORT.md'}", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", default=["vision", "llm", "vlm", "stt"])
ap.add_argument("--model", help="substring filter on the model file name")
ap.add_argument("--quick", action="store_true", help="fewer frames / repeats, for a smoke test")
ap.add_argument("--isolated", action="store_true",
                help="run each bench script in an isolated child process (watchdog)")
a = ap.parse_args()

if not bc.AUDIO.glob("*.wav"):
    sys.exit("No audio in bench/audio - run: powershell -File bench/make_audio.ps1")

targets = sorted((bc.MODELS / "vision").glob("*.hef")) + sorted((bc.MODELS / "genai").glob("*.hef"))
targets = [t for t in targets if classify(t) in a.only and (not a.model or a.model.lower() in t.name.lower())]
print(f"{len(targets)} model(s): {[t.name for t in targets]}", flush=True)

extra = {"vision": ["--frames", "30", "--warmup", "5"], "llm": ["--repeat", "1"],
         "vlm": ["--repeat", "1"], "stt": ["--repeat", "1"]} if a.quick else {}
codes = []
for t in targets:
    kind = classify(t)
    if codes:
        print(">>> device reset between models", flush=True)
        reset_device()
    script = "bench_whisper.py" if kind == "stt" else f"bench_{kind}.py"
    extra_args = extra.get(kind, []) + (["--isolated"] if a.isolated else [])
    codes.append(run(script, t, extra_args, kind=kind))

build_report()
sys.exit(max(codes) if codes else 0)
