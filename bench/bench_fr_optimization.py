"""bench_fr_optimization.py - Optimisation STT français sur UGen300

Explore différentes options pour améliorer les résultats FR:
- Différents repetition_penalty
- Différents seuils VAD
- Différents modèles
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc
from hailo_platform import FormatType
from hailo_platform.genai import Speech2Text, Speech2TextTask

SR = 16000


def load_wav(p: Path) -> np.ndarray:
    import wave
    w = wave.open(str(p), "rb")
    a = np.frombuffer(w.readframes(-1), dtype=np.int16).astype(np.float32) / 32768.0
    if w.getnchannels() > 1:
        a = a.reshape(-1, w.getnchannels()).mean(1)
    return a


def normalise(t: str) -> str:
    import unicodedata, re
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ]+", " ", t)


def wer(ref: str, hyp: str) -> float:
    r, h = normalise(ref).split(), normalise(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(len(r), 1)


def energy_vad(x: np.ndarray, frame=320, thr_db=-42.0, min_speech=0.3, hang=0.4):
    n = len(x) // frame
    e = 10 * np.log10((x[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    rel = e - np.percentile(e, 99)
    on = rel > thr_db
    return mask_to_segments(on, frame, min_speech, hang)


def mask_to_segments(on: np.ndarray, hop: int, min_speech: float, hang: float, pad: float = 0.25):
    segs, start, last = [], None, -1
    hang_f = int(hang * SR / hop)
    for i, v in enumerate(on):
        if v:
            if start is None:
                start = i
            last = i
        elif start is not None and i - last > hang_f:
            segs.append((start, last + 1))
            start = None
    if start is not None:
        segs.append((start, last + 1))
    out = []
    for s, e in segs:
        if (e - s) * hop / SR >= min_speech:
            out.append((max(0, int(s * hop - pad * SR)), int(e * hop + pad * SR)))
    merged = []
    for s, e in out:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    return merged


def build_fr_track():
    """Construit un track FR réaliste avec des clips variés."""
    clips = ["fr_30s", "fr_5s", "fr_60s"]
    parts, refs = [], []
    rng = np.random.default_rng(0)
    
    gaps = [
        ("silence", 12.0, lambda n: np.zeros(n, np.float32)),
        ("noise", 15.0, lambda n: (0.004 * rng.standard_normal(n)).astype(np.float32)),
        ("hum", 10.0, lambda n: (0.02 * np.sin(2 * np.pi * 120 * np.arange(n) / SR)).astype(np.float32)),
    ]
    
    pos = 0
    for i, c in enumerate(clips):
        name, dur, gen = gaps[i]
        g = gen(int(dur * SR))
        parts.append(g)
        pos += len(g)
        a = load_wav(ROOT / "bench" / "audio" / f"{c}.wav")
        parts.append(a)
        pos += len(a)
        refs.append((ROOT / "bench" / "audio" / f"{c}.txt").read_text(encoding="utf-8").strip())
    
    tail = (0.004 * rng.standard_normal(int(8 * SR))).astype(np.float32)
    parts.append(tail)
    return np.concatenate(parts), " ".join(refs)


def run_fr_optimization():
    """Explore différentes options pour améliorer les résultats FR."""
    
    vd = bc.get_vdevice()
    
    # Modèles à tester
    models = ["Whisper-Small", "Whisper-Medium"]
    
    # Options à explorer
    repetition_penalties = [1.0, 1.2, 1.4, 1.6]
    vad_thresholds = [-42.0, -45.0, -48.0, -51.0]
    
    results = {}
    
    for hef_name in models:
        print(f"\n{'='*60}", flush=True)
        print(f"Test {hef_name}", flush=True)
        print(f"{'='*60}", flush=True)
        
        stt = Speech2Text(vd, str(ROOT / "models" / "genai" / f"{hef_name}.hef"))
        bc.keep(stt)
        
        track, ref = build_fr_track()
        dur = len(track) / SR
        
        # Test sans VAD
        print(f"\n--- Test sans VAD ---", flush=True)
        for rep_penalty in repetition_penalties:
            t0 = time.perf_counter()
            texts = []
            for seg in [(0, len(track))]:
                seg_audio = track[seg[0]:seg[1]]
                if len(seg_audio) < SR // 2:
                    continue
                texts.append(stt.generate_all_text(
                    audio_data=seg_audio.astype("<f4"),
                    task=Speech2TextTask.TRANSCRIBE,
                    language="fr",
                    repetition_penalty=rep_penalty
                ))
            tot = time.perf_counter() - t0
            hyp = " ".join(t.strip() for t in texts)
            wer_value = 100 * wer(ref, hyp)
            
            key = f"{hef_name}_no_vad_rep{rep_penalty}"
            results[key] = {
                "model": hef_name,
                "vad": "none",
                "repetition_penalty": rep_penalty,
                "total_s": round(tot, 2),
                "x_realtime": round(dur / tot, 2),
                "wer": round(wer_value, 1),
                "hyp_head": hyp[:160]
            }
            print(f"  rep_penalty={rep_penalty}: WER={wer_value:.1f}% ({tot:.2f}s, {dur/tot:.2f}x RT)", flush=True)
        
        # Test avec VAD énergie (différents seuils)
        print(f"\n--- Test avec VAD énergie ---", flush=True)
        for thr_db in vad_thresholds:
            segs = energy_vad(track, thr_db=thr_db)
            t0 = time.perf_counter()
            texts = []
            for s, e in segs:
                seg_audio = track[s:e]
                if len(seg_audio) < SR // 2:
                    continue
                texts.append(stt.generate_all_text(
                    audio_data=seg_audio.astype("<f4"),
                    task=Speech2TextTask.TRANSCRIBE,
                    language="fr",
                    repetition_penalty=1.2
                ))
            tot = time.perf_counter() - t0
            hyp = " ".join(t.strip() for t in texts)
            wer_value = 100 * wer(ref, hyp)
            
            key = f"{hef_name}_vad_thr{thr_db}"
            results[key] = {
                "model": hef_name,
                "vad": f"energy_thr{thr_db}",
                "repetition_penalty": 1.2,
                "total_s": round(tot, 2),
                "x_realtime": round(dur / tot, 2),
                "wer": round(wer_value, 1),
                "segments": len(segs),
                "hyp_head": hyp[:160]
            }
            print(f"  thr_db={thr_db}: WER={wer_value:.1f}% ({tot:.2f}s, {dur/tot:.2f}x RT) segs={len(segs)}", flush=True)
        
        stt.release()
    
    # Sauvegarder les résultats
    out_path = ROOT / "bench" / "results" / "fr_optimization.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n[saved] {out_path}", flush=True)
    
    # Afficher le meilleur résultat
    print(f"\n{'='*60}", flush=True)
    print("MEILLEURS RÉSULTATS", flush=True)
    print(f"{'='*60}", flush=True)
    
    best_results = sorted(results.values(), key=lambda x: x["wer"])
    for r in best_results[:10]:
        print(f"  {r['model']} {r['vad']} rep={r['repetition_penalty']}: "
              f"WER={r['wer']}% ({r['total_s']}s, {r['x_realtime']}x RT)", flush=True)
    
    bc.exit_now(0)


if __name__ == "__main__":
    run_fr_optimization()
