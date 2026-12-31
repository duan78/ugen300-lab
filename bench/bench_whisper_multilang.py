"""
bench_whisper_multilang.py - Benchmark Whisper sur ES/DE/IT avec clips audio
Usage:
  python bench/bench_whisper_multilang.py --model Whisper-Small.hef --lang es

Structure des données :
  bench/assets/audio_multilang/
    es/  # Clips espagnols
    de/  # Clips allemands
    it/  # Clips italiens
    en/  # Clips anglais (existant)
    fr/  # Clips français (existant)
    labels/  # Transcriptions de référence
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

# Import bench_common
import bench.bench_common as bc
from hailo_platform.genai import Speech2Text, Speech2TextTask


def load_audio(audio_path: Path) -> np.ndarray:
    """Charge un fichier audio et le convertit en numpy array à 16kHz."""
    audio, sr = sf.read(audio_path)
    if sr != 16000:
        # Simple resampling (in production, use librosa or similar)
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000
    return audio.astype(np.float32)


def load_reference_text(ref_path: Path) -> str:
    """Charge le texte de référence pour une clip audio."""
    if not ref_path.exists():
        return ""
    return ref_path.read_text(encoding="utf-8").strip()


def compute_wer(reference: str, hypothesis: str) -> float:
    """Calcule le Word Error Rate (WER) entre référence et hypothèse."""
    if not reference or not hypothesis:
        return 0.0
    
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    
    # Simple edit distance calculation
    # For production, use jiwer library
    try:
        from jiwer import wer
        return wer(reference, hypothesis)
    except ImportError:
        # Fallback: simple word overlap
        ref_set = set(ref_words)
        hyp_set = set(hyp_words)
        if ref_set:
            overlap = len(ref_set & hyp_set) / len(ref_set)
            return 1.0 - overlap
        return 0.0


def run_whisper_multilang(hef_path: Path, out_json: Path, lang: str = "es"):
    """Benchmark Whisper sur clips multilingues."""
    
    audio_dir = ROOT / "bench" / "assets" / "audio_multilang" / lang
    labels_dir = ROOT / "bench" / "assets" / "audio_multilang" / "labels"
    results_dir = ROOT / "bench" / "results" / "whisper_multilang"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    if not audio_dir.exists():
        print(f"[WARNING] Directory {audio_dir} not found. Please add {lang} audio clips.")
        return
    
    # Find all audio files
    audio_files = list(audio_dir.glob("*.wav")) + list(audio_dir.glob("*.mp3")) + list(audio_dir.glob("*.flac"))
    
    if not audio_files:
        print(f"[WARNING] No audio files found in {audio_dir}. Please add {lang} audio clips.")
        return
    
    print(f"[whisper-multilang] Found {len(audio_files)} audio files in {audio_dir}", flush=True)
    
    # Initialize VDevice and STT
    vd = bc.get_vdevice()
    bc.keep(vd)
    
    t0 = time.perf_counter()
    stt = Speech2Text(vd, str(hef_path.resolve()))
    bc.keep(stt)
    load_s = time.perf_counter() - t0
    print(f"[whisper-multilang] {hef_path.name} loaded in {load_s:.2f}s", flush=True)
    
    results = []
    
    for audio_path in audio_files:
        print(f"\n[whisper-multilang] Processing: {audio_path.name}", flush=True)
        
        # Load audio
        audio = load_audio(audio_path)
        
        # Load reference text if available
        ref_path = labels_dir / f"{audio_path.stem}.txt"
        reference = load_reference_text(ref_path)
        
        # Transcribe
        t0 = time.perf_counter()
        transcript = stt.generate_all_text(
            audio_data=audio.astype("<f4"),
            task=Speech2TextTask.TRANSCRIBE,
        )
        stt_s = time.perf_counter() - t0
        
        # Compute WER if reference available
        wer_value = compute_wer(reference, transcript) if reference else None
        
        # Compute real-time factor
        duration_s = len(audio) / 16000
        x_rt = duration_s / stt_s if stt_s > 0 else 0
        
        result = {
            "audio": audio_path.name,
            "lang": lang,
            "transcript": transcript,
            "reference": reference,
            "wer": round(wer_value, 4) if wer_value is not None else None,
            "stt_s": round(stt_s, 2),
            "duration_s": round(duration_s, 2),
            "x_rt": round(x_rt, 2),
            "hef": hef_path.name,
            "load_s": round(load_s, 2),
        }
        
        results.append(result)
        print(f"  Transcript: {transcript[:100]}...", flush=True)
        if wer_value is not None:
            print(f"  WER: {wer_value:.2%}", flush=True)
        print(f"  Time: {stt_s:.2f}s ({x_rt:.2f}x RT)", flush=True)
    
    # Save results
    output = {
        "model": hef_path.name,
        "load_s": round(load_s, 2),
        "lang": lang,
        "total_clips": len(results),
        "results": results,
    }
    
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    print(f"\n[saved] {out_json}", flush=True)
    bc.exit_now(0)


def main():
    ap = argparse.ArgumentParser(description="Benchmark Whisper sur ES/DE/IT")
    ap.add_argument("--hef", required=True, help="Chemin du HEF Whisper")
    ap.add_argument("--lang", default="es", choices=["es", "de", "it"], help="Langue")
    ap.add_argument("--save", default=None, help="Chemin de sortie JSON")
    a = ap.parse_args()
    
    save_path = a.save or str(ROOT / "bench" / "results" / f"whisper_multilang_{a.lang}.json")
    
    run_whisper_multilang(Path(a.hef), Path(save_path), a.lang)


if __name__ == "__main__":
    main()
