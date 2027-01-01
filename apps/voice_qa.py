"""apps/voice_qa.py - Voice Q&A pipeline on the UGen300: VAD -> STT (hybrid NPU) -> LLM (genai).

Stages:
  1. VAD par énergie (numpy, host, quasi gratuit) -> segments de parole
  2. STT Whisper-Small hybride : stem host -> b00_05 NPU INT8 -> b6-11 CPU FP32 ->
     layer_norm host -> décodeur HF CPU (10 s windows)
  3. LLM genai Hailo (models/genai/*.hef, 1 seul par VDevice) -> réponse

Tout le calcul LLM/vision est sur le module ; le host ne fait que l'I/O + le VAD énergie
et la queue b6-11 (le sink ±790 du bloc 6 rend les chunks INT8 infidèles).

Usage:
  python apps/voice_qa.py bench/audio/fr_30s.wav "Résume cette réunion en 3 points."
  python apps/voice_qa.py bench/audio/en_30s.wav "Summarize in 3 bullets." --llm Qwen3-4B-Instruct-2507.hef
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "custom_models" / "_downloads"
sys.path.insert(0, str(ROOT / "custom_models" / "whisper_turbo"))
sys.path.insert(0, str(ROOT / "custom_models" / "whisper_fr_finetune"))
from whisper_turbo_hybrid import load_wav, split_audio_smart, word_error_rate  # noqa: E402
from whisper_turbo_quarot_eval2 import run_stages  # noqa: E402
from export_whisper_small_chunks import Body  # noqa: E402

HEF_RAW = DL / "whisper_small_enc_chunks/b00_05/build/wtsm_enc_b00_05.hef"


def vad_energy(audio: np.ndarray, sr: int = 16000, win_s: float = 0.03, thresh_db: float = -45.0):
    """VAD énergie pure : retourne les segments [start, end) en samples où l'énergie > seuil."""
    win = int(win_s * sr)
    n = len(audio) // win
    e = np.sqrt(np.mean(audio[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(e + 1e-12)
    active = db > thresh_db
    # lissage : min 0.25 s actif, gap < 0.3 s fusionné
    segs, start = [], None
    for i, a in enumerate(active):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, n))
    merged = []
    for s, e in segs:
        if merged and (s - merged[-1][1]) * win_s < 0.3:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return [(s * win, min(e * win + win, len(audio))) for s, e in merged if (e - s) * win_s >= 0.25]


def stt_hybrid(wav_path: Path, hf_model_dir: str, tmp: Path):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    torch.set_grad_enabled(False)
    hf = WhisperForConditionalGeneration.from_pretrained(hf_model_dir).float().eval()
    processor = WhisperProcessor.from_pretrained(hf_model_dir)
    enc = hf.model.encoder
    allblocks = Body(hf, 0, 12).eval()

    audio = load_wav(wav_path)
    t_vad = time.perf_counter()
    speech = vad_energy(audio)
    vad_s = time.perf_counter() - t_vad
    if not speech:  # fallback: tout l'audio
        speech = [(0, len(audio))]
    # découpe en fenêtres <=10 s sur silences (on garde la durée de parole réelle
    # de chaque fenêtre pour le budget de tokens du décodeur — pipeline S1)
    wins, win_speech = [], []
    for s, e in speech:
        seg = audio[s:e]
        for w in split_audio_smart(seg, max_sec=10.0):
            win_speech.append(len(w) / 16000.0)
            wins.append(np.pad(w, (0, max(0, 160000 - len(w))))[:160000])

    X0 = []
    t0 = time.perf_counter()
    for seg in wins:
        mel = processor.feature_extractor(seg, sampling_rate=16000, return_tensors="pt").input_features[0]
        h = F.gelu(enc.conv1(mel.unsqueeze(0)))
        h = F.gelu(enc.conv2(h))
        h = h.squeeze(0).permute(1, 0)[:500] + enc.embed_positions.weight[:500]
        X0.append(h.numpy())
    X0 = np.stack(X0)
    stem_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    X6, _ = run_stages([HEF_RAW], X0, tmp, "r", max_per_worker=4, dim=768)
    npu_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    h = torch.from_numpy(X6)
    for i in range(6, 12):
        h = allblocks.blocks[i](h)
    Y = h.numpy().astype(np.float32)
    enc_out = enc.layer_norm(torch.from_numpy(Y)).numpy()
    cpu_tail_s = time.perf_counter() - t0

    # S6: CTranslate2 INT8 decode (the S1 winner) instead of HF greedy — ~6x faster at
    # equal quality. The decoder lives ONLY here: this function must destroy it before
    # llm_answer() opens the VDevice in-process (rule 12: CT2 + open VDevice = crash).
    import gc as _gc
    import sys as _sys

    p = str(ROOT / "ugen300")
    if p not in _sys.path:
        _sys.path.insert(0, p)
    from ugen300.stt import CTranslate2WhisperDecoder

    ct2_dir = ROOT / "custom_models" / "_downloads" / "fw_small_ct2"
    t0 = time.perf_counter()
    dec = CTranslate2WhisperDecoder(ct2_dir, compute_type="int8")
    dec_load_s = time.perf_counter() - t0
    lang = wav_path.with_suffix(".lang").read_text().strip() if wav_path.with_suffix(".lang").exists() else "fr"
    t0 = time.perf_counter()
    texts = []
    for i in range(len(wins)):
        budget = max(32, min(224, int(win_speech[i] * 13.0) + 8))
        texts.append(dec.decode(enc_out[i:i + 1].astype(np.float32), language=lang,
                                max_length=budget, repetition_penalty=1.0))
    dec_s = time.perf_counter() - t0
    dec = None  # release the CT2 model BEFORE the VDevice opens (rule 12)
    _gc.collect()
    return " ".join(texts), {"vad_s": vad_s, "n_windows": len(wins), "stem_s": stem_s,
                             "npu_enc_s": npu_s, "cpu_tail_s": cpu_tail_s, "decode_s": dec_s,
                             "ct2_load_s": round(dec_load_s, 2), "decoder": "ct2-int8"}


def llm_answer(question: str, transcript: str, llm_hef: str, max_tokens: int = 96):
    sys.path.insert(0, str(ROOT / "bench"))
    import bench_common as bc
    from hailo_platform.genai import LLM
    vdevice = bc.get_vdevice()
    t0 = time.perf_counter()
    llm = LLM(vdevice, str(ROOT / "models/genai" / llm_hef), optimize_memory_on_device=True)
    bc.keep(llm)
    load_s = time.perf_counter() - t0
    prompt = [{"role": "user", "content": f"Transcript: {transcript}\n\nQuestion: {question}\nAnswer briefly in the transcript's language."}]
    t0 = time.perf_counter()
    chunks = []
    with llm.generate(prompt=prompt, max_generated_tokens=max_tokens) as g:
        for c in g:
            chunks.append(c)
    gen_s = time.perf_counter() - t0
    text = "".join(chunks)
    n_tok = len(llm.tokenize(text))
    return text, {"load_s": load_s, "gen_s": gen_s, "tok_s": round(n_tok / gen_s, 1) if gen_s else 0, "n_tok": n_tok}


def stt_host_only(wav_path: Path):
    """STT sans NPU : faster-whisper small int8 CPU."""
    from faster_whisper import WhisperModel
    m = WhisperModel(str(ROOT / "custom_models/_downloads/fw_small_ct2"), device="cpu", compute_type="int8")
    audio = load_wav(wav_path)
    lang = wav_path.with_suffix(".lang").read_text().strip() if wav_path.with_suffix(".lang").exists() else "fr"
    t0 = time.perf_counter()
    segs, _ = m.transcribe(audio, language=lang, vad_filter=False)
    text = " ".join(s.text for s in segs)  # consomme le générateur
    dt = time.perf_counter() - t0
    return text, {"mode": "host_only_fw_small", "s": round(dt, 2), "x_rt": round(len(audio) / 16000 / dt, 2)}


def llm_answer_host(question: str, transcript: str, max_tokens: int = 96):
    """LLM sans NPU : SmolLM2-135M transformers CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_grad_enabled(False)
    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).eval()
    load_s = time.perf_counter() - t0
    prompt = ("<|im_start|>user" + chr(10) + f"Transcript: {transcript}" + chr(10) + chr(10)
              + f"Question: {question}" + chr(10) + "Answer briefly in the transcript's language.<|im_end|>"
              + chr(10) + "<|im_start|>assistant" + chr(10))
    ids = tok(prompt, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    out = model.generate(ids, max_new_tokens=max_tokens, do_sample=False)
    gen_s = time.perf_counter() - t0
    n = out.shape[1] - ids.shape[1]
    text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return text, {"mode": "host_only_smollm2_135m", "load_s": round(load_s, 2),
                  "gen_s": round(gen_s, 2), "tok_s": round(n / gen_s, 1), "n_tok": int(n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("question", nargs="?", default="Résume en 3 points.")
    ap.add_argument("--llm", default="Llama3.2-1B-Instruct.hef")
    ap.add_argument("--stt-model", default="openai/whisper-small")
    ap.add_argument("--host-only", action="store_true", help="sans NPU : faster-whisper small CPU + SmolLM2-135M CPU")
    a = ap.parse_args()

    wav = Path(a.wav)
    t0 = time.perf_counter()
    if a.host_only:
        transcript, st = stt_host_only(wav)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="voiceqa_"))
        transcript, st = stt_hybrid(wav, a.stt_model, tmp)
    stt_s = time.perf_counter() - t0
    print(f"[voice_qa] transcript ({stt_s:.1f}s): {transcript[:300]}", flush=True)
    print(f"[voice_qa] stt stages: {json.dumps(st, default=lambda x: round(x,3))}", flush=True)

    if a.host_only:
        answer, lst = llm_answer_host(a.question, transcript)
    else:
        answer, lst = llm_answer(a.question, transcript, a.llm)
    print(f"[voice_qa] answer ({lst['gen_s']:.1f}s, {lst['tok_s']} tok/s): {answer[:400]}", flush=True)
    print(f"[voice_qa] TOTAL {time.perf_counter()-t0:.1f}s | stt={stt_s:.1f}s llm_load={lst['load_s']:.1f}s llm_gen={lst['gen_s']:.1f}s", flush=True)

    ref = wav.with_suffix(".txt")
    wer = word_error_rate(ref.read_text(encoding="utf-8").strip(), transcript) if ref.exists() else None
    out = {"wav": str(wav), "llm": a.llm, "transcript": transcript, "answer": answer,
           "wer": round(wer, 4) if wer is not None else None, "stt": st, "llm_stages": lst,
           "total_s": round(time.perf_counter() - t0, 2)}
    (ROOT / "bench/results/voice_qa.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    if not a.host_only and tmp.exists():
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    print("[saved] bench/results/voice_qa.json", flush=True)
    if not a.host_only:
        sys.path.insert(0, str(ROOT / "bench"))
        import bench_common as bc
        bc.exit_now(0)


if __name__ == "__main__":
    main()
