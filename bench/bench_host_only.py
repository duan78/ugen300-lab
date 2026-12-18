"""bench_host_only.py - Host-only (NO NPU) benchmark: what runs on a bare CPU host.

The UGen300 will move to a much weaker machine; this measures the pure-host fallback
so we know what works without the module. Stages:
  1. STT faster-whisper (ct2 int8 CPU): small + medium on bench/audio clips (WER + xRT)
  2. LLM CPU: SmolLM2-135M-Instruct via transformers generate (tok/s)
  3. Embeddings: all-MiniLM-L6-v2 (sentence-transformers) docs/s
  4. VAD énergie (numpy) ms/clip

Usage:
  python bench/bench_host_only.py                 # full cores
  OMP_NUM_THREADS=4 python bench/bench_host_only.py --tag weak4   # emulate weak host
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "custom_models" / "whisper_turbo"))
from whisper_turbo_hybrid import load_wav, word_error_rate  # noqa: E402


def bench_stt():
    from faster_whisper import WhisperModel
    rows = []
    for model_dir, name in [("custom_models/_downloads/fw_small_ct2", "small"),
                            ("custom_models/_downloads/fw_medium_ct2", "medium")]:
        m = WhisperModel(str(ROOT / model_dir), device="cpu", compute_type="int8")
        for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
            ref = wav.with_suffix(".txt")
            if not ref.exists():
                continue
            lang = wav.with_suffix(".lang").read_text().strip()
            audio = load_wav(wav)
            t0 = time.perf_counter()
            segs, _ = m.transcribe(audio, language=lang, vad_filter=False)
            hyp = " ".join(s.text for s in segs)
            dt = time.perf_counter() - t0
            dur = len(audio) / 16000
            w = word_error_rate(ref.read_text(encoding="utf-8").strip(), hyp)
            rows.append({"model": name, "audio": wav.stem, "lang": lang, "wer": round(w, 4),
                         "x_rt": round(dur / dt, 2), "s": round(dt, 2)})
            print(f"[host-stt] {name} {wav.stem}: WER {w*100:.1f}% {dur/dt:.2f}x RT ({dt:.1f}s)", flush=True)
    return rows


def bench_llm():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_grad_enabled(False)
    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    prompt = "<|im_start|>user" + chr(10) + "List 5 French cities, one per line.<|im_end|>" + chr(10) + "<|im_start|>assistant" + chr(10)
    ids = tok(prompt, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    out = model.generate(ids, max_new_tokens=48, do_sample=False)
    dt = time.perf_counter() - t0
    seq = out.sequences if hasattr(out, 'sequences') else out
    n = seq.shape[1] - ids.shape[1]
    print(f"[host-llm] SmolLM2-135M CPU: {n} tok en {dt:.1f}s = {n/dt:.1f} tok/s", flush=True)
    return {"model": name, "tok_s": round(n / dt, 2), "n_tok": int(n), "gen_s": round(dt, 2),
            "text": tok.decode(seq[0, ids.shape[1]:], skip_special_tokens=True)[:150]}


def bench_embed():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    docs = [f"document technique numéro {i} sur les capteurs de la ligne de production" for i in range(200)]
    t0 = time.perf_counter()
    m.encode(docs, batch_size=32)
    dt = time.perf_counter() - t0
    print(f"[host-embed] MiniLM-L6 CPU: {200/dt:.1f} docs/s", flush=True)
    return {"model": "all-MiniLM-L6-v2", "docs_per_s": round(200 / dt, 1)}


def bench_vad():
    sys.path.insert(0, str(ROOT / "apps"))
    from voice_qa import vad_energy
    audio = load_wav(ROOT / "bench/audio/fr_60s.wav")
    t0 = time.perf_counter()
    for _ in range(10):
        vad_energy(audio)
    dt = (time.perf_counter() - t0) / 10
    print(f"[host-vad] énergie numpy: {dt*1000:.1f} ms/clip(60s)", flush=True)
    return {"vad_ms_per_60s_clip": round(dt * 1000, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full")
    ap.add_argument("--skip-stt", action="store_true")
    a = ap.parse_args()
    import torch
    res = {"tag": a.tag, "threads": torch.get_num_threads()}
    if not a.skip_stt:
        res["stt"] = bench_stt()
    res["llm"] = bench_llm()
    res["embed"] = bench_embed()
    res["vad"] = bench_vad()
    out = ROOT / f"bench/results/host_only_{a.tag}.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
