"""apps/voice_qa.py - Voice Q&A pipeline on the UGen300: VAD -> STT (zero-PyTorch NPU) -> LLM (genai).

Stages (2.4, REMAINING_WORKSTREAMS — zero PyTorch on the NPU path):
  1. VAD par énergie (ugen300.stt.vad_energy_causal, numpy, host) -> segments de parole
  2. STT Whisper hybride zéro-torch, encodé dans un process enfant qui possède le VDevice :
     - Whisper-Small : ORT INT8 stem -> b00_05 NPU INT8 -> ORT tail b6-11 -> LN
       (HybridWhisperTranscriber(prefer_ort=True, decoder="ort-ct2"), le chemin serveur éprouvé)
     - --turbo       : ORT stem -> b00_07 + b08_15 NPU -> ORT INT8 b16-31 -> LN (HybridTurboEncoder)
  3. Le parent (SANS VDevice pendant le STT, rule 12) décode avec CTranslate2 INT8, détruit le
     décodeur, PUIS ouvre le VDevice genai pour le LLM.

Tout le calcul LLM est sur le module ; le host ne fait que l'I/O, le VAD énergie et le décodage CT2.

Usage:
  python apps/voice_qa.py bench/audio/fr_30s.wav "Résume cette réunion en 3 points."
  python apps/voice_qa.py bench/audio/en_30s.wav "Summarize in 3 bullets." --llm Qwen3-4B-Instruct-2507.hef
  python apps/voice_qa.py bench/audio/fr_30s.wav "..." --turbo
  python apps/voice_qa.py ... --host-only   # sans NPU : faster-whisper small CPU + SmolLM2-135M CPU
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "custom_models" / "_downloads"
CT2_SMALL = DL / "fw_small_ct2"
CT2_TURBO = DL / "fw_turbo_ct2"


def _read_wav16k(path: Path) -> np.ndarray:
    """16 kHz mono s16 WAV -> float32 [-1, 1] (le format des clips bench ; zéro torch)."""
    with wave.open(str(path), "rb") as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"[voice_qa] {path}: WAV 16 kHz mono s16 attendu (voir bench/audio)")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def stt_hybrid(wav_path: Path, tmp: Path, turbo: bool = False):
    """VAD + encodage NPU zéro-torch dans un enfant, décodage CT2 dans ce parent (rule 12)."""
    # ugen300 n'est pas pip-installé dans le venv : la racine du repo doit être dans
    # sys.path avant tout import ugen300 (ce module est lancé depuis apps/).
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ugen300.stt import split_audio_smart, vad_energy_causal

    audio = _read_wav16k(wav_path)
    t_vad = time.perf_counter()
    speech = vad_energy_causal(audio)
    vad_s = time.perf_counter() - t_vad
    if not speech:  # fallback: tout l'audio
        speech = [(0, len(audio))]
    # découpe en fenêtres <=10 s sur silences (même pipeline que le serveur), pad à 30 s de
    # référence comme le serveur le fait côté iter_encode_windows : fenêtres fixes de 10 s max,
    # chaque fenêtre est passée telle quelle par le split_audio_smart de l'enfant.
    wins = []
    for s, e in speech:
        for w in split_audio_smart(audio[s:e], max_sec=10.0):
            wins.append(np.pad(w, (0, max(0, 160000 - len(w))))[:160000])
    if not wins:
        wins = [np.zeros(160000, dtype=np.float32)]
    win_speech = [min(len(w), 160000) / 16000.0 for w in wins]

    # Encodage dans un process enfant qui possède le VDevice : le parent reste SANS VDevice
    # pendant tout le STT (rule 12 : CTranslate2 + VDevice ouvert dans le même process = crash).
    pcm_npy = tmp / "pcm.npy"
    out_npy = tmp / "encs.npy"
    out_json = tmp / "encs.json"
    np.save(pcm_npy, np.concatenate(wins))
    cmd = [sys.executable, str(Path(__file__).resolve()), "--stt-child",
           "--pcm-npy", str(pcm_npy), "--out-npy", str(out_npy), "--out-json", str(out_json)]
    if turbo:
        cmd.append("--turbo")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=600)
    enc_s = time.perf_counter() - t0
    if p.returncode != 0 or not out_npy.exists():
        raise RuntimeError(f"STT encode child failed (rc={p.returncode}): {p.stderr[-500:]}")
    enc_out = np.load(out_npy)
    # child windows come out as [N, 1, 500, D] (batch dim from _encode_window) — flatten to
    # [N, 500, D] for the CT2 decoder (3D expected)
    enc_out = enc_out.reshape(enc_out.shape[0], enc_out.shape[-2], enc_out.shape[-1])
    meta = json.loads(out_json.read_text(encoding="utf-8"))
    if "speech_s" in meta and len(meta["speech_s"]) == len(enc_out):
        win_speech = [float(s) for s in meta["speech_s"]]

    # S6: CTranslate2 INT8 decode dans ce parent (sans VDevice ouvert — rule 12). Le décodeur
    # doit être détruit AVANT que llm_answer() n'ouvre le VDevice genai.
    import gc as _gc

    from ugen300.stt import CTranslate2WhisperDecoder

    ct2_dir = CT2_TURBO if turbo else CT2_SMALL
    t0 = time.perf_counter()
    dec = CTranslate2WhisperDecoder(ct2_dir, compute_type="int8")
    ct2_load_s = time.perf_counter() - t0
    lang = wav_path.with_suffix(".lang").read_text().strip() if wav_path.with_suffix(".lang").exists() else "fr"
    t0 = time.perf_counter()
    texts = []
    for i in range(len(enc_out)):
        budget = max(32, min(224, int(win_speech[i] * 13.0) + 8))
        texts.append(dec.decode(enc_out[i:i + 1].astype(np.float32), language=lang,
                                max_length=budget, repetition_penalty=1.15 if turbo else 1.0))
    dec_s = time.perf_counter() - t0
    dec = None  # release the CT2 model BEFORE the VDevice opens (rule 12)
    _gc.collect()
    return " ".join(texts), {"vad_s": vad_s, "n_windows": len(enc_out), "encode_s": enc_s,
                             "encode_backend": meta.get("backend"), "decode_s": dec_s,
                             "ct2_load_s": round(ct2_load_s, 2),
                             "decoder": "ct2-int8-turbo" if turbo else "ct2-int8",
                             "zero_pytorch": True}


def _stt_child_main() -> None:
    """Internal: owns the VDevice, encodes the windows with the zero-PyTorch hybrid, exits clean."""
    import argparse as _ap

    ap = _ap.ArgumentParser()
    ap.add_argument("--stt-child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--pcm-npy", required=True)
    ap.add_argument("--out-npy", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--turbo", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    # CRITICAL Windows DLL ordering rule (same as the server worker): onnxruntime MUST be
    # imported BEFORE hailo_platform or native init crashes with 0xC0000005.
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        pass
    from ugen300.device import UGenDevice, exit_now
    from ugen300.transcribe import HybridTurboEncoder, HybridWhisperTranscriber

    pcm = np.load(a.pcm_npy)
    dev = UGenDevice()
    dev.open()
    if a.turbo:
        tr = HybridTurboEncoder(device=dev)
    else:
        tr = HybridWhisperTranscriber(device=dev, prefer_ort=True, decoder="ort-ct2")
    encs, speech_s = tr.encode_windows(pcm)
    import json as _json

    (Path(a.out_json)).write_text(_json.dumps(
        {"speech_s": [round(float(s), 3) for s in speech_s], "backend": tr.backend}), encoding="utf-8")
    np.save(a.out_npy, np.stack(encs))
    exit_now(0)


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
    m = WhisperModel(str(CT2_SMALL), device="cpu", compute_type="int8")
    audio = _read_wav16k(wav_path)
    lang = wav_path.with_suffix(".lang").read_text().strip() if wav_path.with_suffix(".lang").exists() else "fr"
    t0 = time.perf_counter()
    segs, _ = m.transcribe(audio, language=lang, vad_filter=False)
    text = " ".join(s.text for s in segs)  # consomme le générateur
    dt = time.perf_counter() - t0
    return text, {"mode": "host_only_fw_small", "s": round(dt, 2), "x_rt": round(len(audio) / 16000 / dt, 2)}


def llm_answer_host(question: str, transcript: str, max_tokens: int = 96):
    """LLM sans NPU : SmolLM2-135M transformers CPU (seul chemin volontairement torch)."""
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
    ap.add_argument("wav", nargs="?", help="WAV 16 kHz mono s16 (bench/audio/*.wav)")
    ap.add_argument("question", nargs="?", default="Résume en 3 points.")
    ap.add_argument("--llm", default="Llama3.2-1B-Instruct.hef")
    ap.add_argument("--turbo", action="store_true",
                    help="encodeur Whisper-large-v3-turbo zéro-torch (HybridTurboEncoder) + CT2 turbo")
    ap.add_argument("--host-only", action="store_true", help="sans NPU : faster-whisper small CPU + SmolLM2-135M CPU")
    a = ap.parse_known_args()[0]
    if "--stt-child" in sys.argv:
        _stt_child_main()
        return
    if not a.wav:
        ap.error("wav is required")

    wav = Path(a.wav)
    tmp = Path(tempfile.mkdtemp(prefix="voiceqa_"))
    t0 = time.perf_counter()
    if a.host_only:
        transcript, st = stt_host_only(wav)
    else:
        transcript, st = stt_hybrid(wav, tmp, turbo=a.turbo)
    stt_s = time.perf_counter() - t0
    if not a.host_only:
        assert "torch" not in sys.modules, "2.4: torch must not be imported on the NPU path"
    print(f"[voice_qa] transcript ({stt_s:.1f}s): {transcript[:300]}", flush=True)
    print(f"[voice_qa] stt stages: {json.dumps(st, default=lambda x: round(x,3))}", flush=True)

    if a.host_only:
        answer, lst = llm_answer_host(a.question, transcript)
    else:
        answer, lst = llm_answer(a.question, transcript, a.llm)
    print(f"[voice_qa] answer ({lst['gen_s']:.1f}s, {lst['tok_s']} tok/s): {answer[:400]}", flush=True)
    print(f"[voice_qa] TOTAL {time.perf_counter()-t0:.1f}s | stt={stt_s:.1f}s llm_load={lst['load_s']:.1f}s llm_gen={lst['gen_s']:.1f}s", flush=True)

    sys.path.insert(0, str(ROOT / "bench"))
    import bench_common as bc

    ref = wav.with_suffix(".txt")
    wer = bc.wer(ref.read_text(encoding="utf-8").strip(), transcript) if ref.exists() else None
    out = {"wav": str(wav), "llm": a.llm, "turbo": a.turbo, "transcript": transcript, "answer": answer,
           "wer": round(wer, 4) if wer is not None else None, "stt": st, "llm_stages": lst,
           "zero_pytorch_stt": not a.host_only,
           "total_s": round(time.perf_counter() - t0, 2)}
    (ROOT / "bench/results/voice_qa.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("[saved] bench/results/voice_qa.json", flush=True)
    bc.exit_now(0)


if __name__ == "__main__":
    main()
