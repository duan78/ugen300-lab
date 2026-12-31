"""Test qualité FR de Qwen3-ASR-0.6B sur les clips de référence ugen300-lab.

Compare le WER aux résultats UGen300 existants :
- Whisper-Small FR (NPU) : 20.9%
- Parakeet TDT v3 (NPU)  : 27.6-30.2%
Réfs : ~/ugen300-lab/bench/audio/fr_{5,30,60}s.txt (sans accents, normalisées)
"""
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

AUDIO_DIR = Path("/home/mini/ugen300-lab/bench/audio")
OUT = Path("/home/mini/qwen3-asr-test/results_qwen3_asr_fr.json")
CLIPS = ["fr_5s", "fr_30s", "fr_60s"]


def normalize(text: str) -> str:
    """Lowercase, strip accents, remove punctuation — même normalisation que les réfs."""
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def wer(reference: str, hypothesis: str) -> float:
    """WER standard (Levenshtein au niveau des mots)."""
    ref = normalize(reference).split()
    hyp = normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    n, m = len(ref), len(hyp)
    # matrice DP
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m] / n


def main():
    from qwen_asr import Qwen3ASRModel

    print("Chargement du modèle Qwen3-ASR-0.6B...", flush=True)
    t0 = time.time()
    model = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-0.6B")
    load_s = time.time() - t0
    print(f"Modèle chargé en {load_s:.1f}s", flush=True)

    langs = model.get_supported_languages()
    print(f"Langues supportées: {langs if isinstance(langs, (list, tuple)) else list(langs)[:40]}", flush=True)

    results = []
    for clip in CLIPS:
        wav = AUDIO_DIR / f"{clip}.wav"
        ref_file = AUDIO_DIR / f"{clip}.txt"
        if not wav.exists() or not ref_file.exists():
            print(f"[skip] {clip}: fichiers manquants", flush=True)
            continue
        reference = ref_file.read_text(encoding="utf-8").strip()

        t0 = time.time()
        out = model.transcribe(str(wav), language="French")
        process_s = time.time() - t0

        text = out[0].text if out else ""
        w = wer(reference, text)

        # durée audio
        import soundfile as sf
        info = sf.info(str(wav))
        duration = info.duration
        x_rt = duration / process_s if process_s > 0 else 0

        results.append({
            "clip": clip,
            "duration_s": round(duration, 2),
            "process_s": round(process_s, 3),
            "x_realtime": round(x_rt, 2),
            "wer": round(w, 4),
            "transcript": text,
        })
        print(f"\n=== {clip} ===", flush=True)
        print(f"Durée audio: {duration:.1f}s | Traitement: {process_s:.2f}s | {x_rt:.2f}x temps réel", flush=True)
        print(f"WER: {w*100:.1f}%", flush=True)
        print(f"Transcript: {text[:300]}", flush=True)

    OUT.write_text(json.dumps({
        "model": "Qwen/Qwen3-ASR-0.6B",
        "load_s": round(load_s, 2),
        "device": str(next(model.parameters()).device) if hasattr(model, "parameters") else "unknown",
        "results": results,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRésultats sauvegardés: {OUT}", flush=True)


if __name__ == "__main__":
    main()
