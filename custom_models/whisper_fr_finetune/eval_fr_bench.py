"""eval_fr_bench.py - WER of the fine-tuned Whisper-Small FR on repo bench/audio clips.

Chunks at 10 s like the NPU pipeline (no-chunk generation caps at 448 tokens and tanks on
long clips). Usage: python eval_fr_bench.py [--model-dir .../whisper_small_fr_lora]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DL = ROOT / "custom_models" / "_downloads"
sys.path.insert(0, str(HERE.parent / "whisper_turbo"))
from whisper_turbo_hybrid import load_wav, split_audio_smart, word_error_rate  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(DL / "whisper_small_fr_lora"))
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    processor = WhisperProcessor.from_pretrained(a.model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(a.model_dir).eval()
    print(f"[eval] model={a.model_dir}", flush=True)

    rows = []
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        ref = wav.with_suffix(".txt")
        if not ref.exists():
            continue
        lang = wav.with_suffix(".lang").read_text().strip()
        text_ref = ref.read_text(encoding="utf-8").strip()
        audio = load_wav(wav)
        segs = split_audio_smart(audio, max_sec=10.0)
        hyp = []
        for seg in segs:
            seg = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            inp = processor.feature_extractor(seg, sampling_rate=16000, return_tensors="pt").input_features
            gen = model.generate(inp, language=lang, task="transcribe", max_new_tokens=224)
            hyp.append(processor.batch_decode(gen, skip_special_tokens=True)[0])
        hyp = " ".join(hyp)
        w = word_error_rate(text_ref, hyp)
        rows.append({"audio": wav.stem, "lang": lang, "wer": round(w, 4), "hyp": hyp[:150]})
        print(f"[eval] {wav.stem} ({lang}): WER {w*100:.1f}%", flush=True)

    out = {"model": a.model_dir, "mean_wer": round(float(np.mean([r["wer"] for r in rows])), 4), "clips": rows}
    p = DL / "whisper_small_fr_lora" / "eval_bench.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval] mean WER {out['mean_wer']*100:.1f}% -> {p}", flush=True)


if __name__ == "__main__":
    main()
