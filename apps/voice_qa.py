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

Modes :
  par défaut    : NPU (process enfant qui possède le VDevice pendant l'encodage).
  --host-only   : sans NPU, faster-whisper small CPU + SmolLM2-135M CPU.
  --server URL  : utilise l'API HTTP d'un `ugen300 serve` en marche (le serveur possède le
                  VDevice, 8-N06) : /v1/audio/transcriptions ou /v1/audio/translations
                  (selon --task) puis /v1/chat/completions. urllib seul, aucun VDevice ici.

`--task` (8-C10) : transcribe | translate, validé par ugen300.stt.validate_task ; Whisper
`translate` traduit TOUJOURS vers l'anglais quelle que soit la langue demandée.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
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


def stt_hybrid(wav_path: Path, turbo: bool = False, task: str = "transcribe"):
    """VAD + encodage NPU zéro-torch dans un enfant, décodage CT2 dans ce parent (rule 12).

    8-N06 : le parent n'effectue AUCUN re-découpage ni padding — la parole brute (VAD) est
    envoyée telle quelle à l'enfant, qui découpe en fenêtres <=10 s via encode_windows()
    (split_audio_smart) et pad à 30 s de référence lui-même. Les textes de fenêtres sont
    joints avec join_windows_dedup (pas un " ".join naïf). Le répertoire voiceqa_* est un
    tempfile.TemporaryDirectory : supprimé même en cas d'exception.
    """
    # ugen300 n'est pas pip-installé dans le venv : la racine du repo doit être dans
    # sys.path avant tout import ugen300 (ce module est lancé depuis apps/).
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ugen300.stt import CTranslate2WhisperDecoder, join_windows_dedup, vad_energy_causal

    audio = _read_wav16k(wav_path)
    t_vad = time.perf_counter()
    speech = vad_energy_causal(audio)
    vad_s = time.perf_counter() - t_vad
    if not speech:  # fallback: tout l'audio
        speech = [(0, len(audio))]
    speech_audio = np.concatenate([audio[s:e] for s, e in speech])

    with tempfile.TemporaryDirectory(prefix="voiceqa_") as _td:
        tmp = Path(_td)
        # Encodage dans un process enfant qui possède le VDevice : le parent reste SANS
        # VDevice pendant tout le STT (rule 12 : CTranslate2 + VDevice ouvert dans le même
        # process = crash). -P + PYTHONPATH explicite : l'enfant ne doit rien importer
        # depuis apps/ ou le cwd, uniquement ugen300 depuis la racine du repo.
        pcm_npy = tmp / "pcm.npy"
        out_npy = tmp / "encs.npy"
        out_json = tmp / "encs.json"
        np.save(pcm_npy, speech_audio)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [sys.executable, "-P", str(Path(__file__).resolve()), "--stt-child",
               "--pcm-npy", str(pcm_npy), "--out-npy", str(out_npy), "--out-json", str(out_json)]
        if turbo:
            cmd.append("--turbo")
        t0 = time.perf_counter()
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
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
        else:
            # fallback: répartition uniforme du temps de parole si l'enfant ne l'a pas rapporté
            total_s = len(speech_audio) / 16000.0
            win_speech = [total_s / max(1, len(enc_out))] * max(1, len(enc_out))

        # S6: CTranslate2 INT8 decode dans ce parent (sans VDevice ouvert — rule 12). Le décodeur
        # doit être détruit AVANT que llm_answer() n'ouvre le VDevice genai.
        import gc as _gc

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
                                    max_length=budget, repetition_penalty=1.15 if turbo else 1.0,
                                    task=task))
        dec_s = time.perf_counter() - t0
        dec = None  # release the CT2 model BEFORE the VDevice opens (rule 12)
        _gc.collect()

    return join_windows_dedup(texts), {"vad_s": vad_s, "n_windows": len(enc_out), "encode_s": enc_s,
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


def stt_host_only(wav_path: Path, task: str = "transcribe"):
    """STT sans NPU : faster-whisper small int8 CPU. language "auto"/"" -> détection (8-C10)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ugen300.stt import normalize_language

    from faster_whisper import WhisperModel
    m = WhisperModel(str(CT2_SMALL), device="cpu", compute_type="int8")
    audio = _read_wav16k(wav_path)
    lang = wav_path.with_suffix(".lang").read_text().strip() if wav_path.with_suffix(".lang").exists() else "fr"
    t0 = time.perf_counter()
    segs, _ = m.transcribe(audio, language=normalize_language(lang), task=task, vad_filter=False)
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


class UgenServerClient:
    """8-N06: --server mode — HTTP client for a running `ugen300 serve` (which owns the
    VDevice). urllib only: no hailo_platform / ugen300.device import, no VDevice here, so
    the app runs while the server holds the module.

    Routes used (all existing, no task field on the STT routes — the task IS the route):
      - POST /v1/audio/transcriptions (task=transcribe) or /v1/audio/translations
        (task=translate), multipart 'file' + 'language'.
      - POST /v1/chat/completions for the LLM answer.
    """

    def __init__(self, base_url: str, api_key: str = "") -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("UGEN_API_KEY", "")

    def _post(self, path: str, body: bytes, ctype: str, timeout: float = 600.0) -> dict:
        headers = {"Content-Type": ctype}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + path, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def transcribe_wav(self, wav_path: Path, language: str = "fr", task: str = "transcribe") -> str:
        from ugen300.stt import normalize_language, validate_task

        task = validate_task(task)
        path = "/v1/audio/translations" if task == "translate" else "/v1/audio/transcriptions"
        lang = normalize_language(language)
        boundary = "ugen300qa" + uuid.uuid4().hex
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"{wav_path.name}\"\r\nContent-Type: audio/wav\r\n\r\n".encode("utf-8"),
            wav_path.read_bytes(), b"\r\n",
        ]
        if lang:
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n"
                f"{lang}\r\n".encode("utf-8"))
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        res = self._post(path, b"".join(parts), f"multipart/form-data; boundary={boundary}")
        return str(res.get("text", ""))

    def chat_answer(self, question: str, transcript: str, max_tokens: int = 96) -> str:
        payload = {
            "messages": [{"role": "user",
                          "content": f"Transcript: {transcript}\n\nQuestion: {question}\n"
                                     f"Answer briefly in the transcript's language."}],
            "max_tokens": int(max_tokens),
        }
        res = self._post("/v1/chat/completions", json.dumps(payload).encode("utf-8"),
                         "application/json")
        return str(res["choices"][0]["message"]["content"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="?", help="WAV 16 kHz mono s16 (bench/audio/*.wav)")
    ap.add_argument("question", nargs="?", default="Résume en 3 points.")
    ap.add_argument("--llm", default="Llama3.2-1B-Instruct.hef")
    ap.add_argument("--task", default="transcribe",
                    help="STT task: transcribe | translate (validé par ugen300.stt.validate_task ; "
                         "Whisper translate traduit TOUJOURS vers l'anglais)")
    ap.add_argument("--server", metavar="URL", default="",
                    help="use the HTTP API of a running `ugen300 serve` (e.g. "
                         "http://127.0.0.1:8499) instead of opening the VDevice in this process")
    ap.add_argument("--api-key", default="", help="API key for --server (env UGEN_API_KEY)")
    ap.add_argument("--turbo", action="store_true",
                    help="encodeur Whisper-large-v3-turbo zéro-torch (HybridTurboEncoder) + CT2 turbo")
    ap.add_argument("--host-only", action="store_true", help="sans NPU : faster-whisper small CPU + SmolLM2-135M CPU")
    a = ap.parse_known_args()[0]
    if "--stt-child" in sys.argv:
        _stt_child_main()
        return
    if not a.wav:
        ap.error("wav is required")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ugen300.stt import validate_task

    task = validate_task(a.task)
    server_mode = bool(a.server)
    wav = Path(a.wav)
    t0 = time.perf_counter()
    if server_mode:
        client = UgenServerClient(a.server, a.api_key)
        lang = wav.with_suffix(".lang").read_text().strip() if wav.with_suffix(".lang").exists() else "fr"
        transcript = client.transcribe_wav(wav, language=lang, task=task)
        st = {"mode": "server", "url": a.server, "task": task}
    elif a.host_only:
        transcript, st = stt_host_only(wav, task=task)
    else:
        transcript, st = stt_hybrid(wav, turbo=a.turbo, task=task)
    stt_s = time.perf_counter() - t0
    if not server_mode and not a.host_only:
        assert "torch" not in sys.modules, "2.4: torch must not be imported on the NPU path"
    print(f"[voice_qa] transcript ({stt_s:.1f}s): {transcript[:300]}", flush=True)
    print(f"[voice_qa] stt stages: {json.dumps(st, default=lambda x: round(x,3))}", flush=True)

    if server_mode:
        t1 = time.perf_counter()
        answer = client.chat_answer(a.question, transcript)
        lst = {"load_s": 0.0, "gen_s": round(time.perf_counter() - t1, 2), "tok_s": 0.0, "n_tok": None}
    elif a.host_only:
        answer, lst = llm_answer_host(a.question, transcript)
    else:
        answer, lst = llm_answer(a.question, transcript, a.llm)
    print(f"[voice_qa] answer ({lst['gen_s']:.1f}s, {lst['tok_s']} tok/s): {answer[:400]}", flush=True)
    print(f"[voice_qa] TOTAL {time.perf_counter()-t0:.1f}s | stt={stt_s:.1f}s llm_load={lst['load_s']:.1f}s llm_gen={lst['gen_s']:.1f}s", flush=True)

    sys.path.insert(0, str(ROOT / "bench"))
    import bench_common as bc

    ref = wav.with_suffix(".txt")
    wer = bc.wer(ref.read_text(encoding="utf-8").strip(), transcript) if ref.exists() else None
    out = {"wav": str(wav), "llm": a.llm, "turbo": a.turbo, "task": task, "server": a.server,
           "transcript": transcript, "answer": answer,
           "wer": round(wer, 4) if wer is not None else None, "stt": st, "llm_stages": lst,
           "zero_pytorch_stt": not server_mode and not a.host_only,
           "total_s": round(time.perf_counter() - t0, 2)}
    (ROOT / "bench/results/voice_qa.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[saved] bench/results/voice_qa.json", flush=True)
    if not server_mode:
        # exit_now skips HailoRT destructors — only needed when this process owned the VDevice
        bc.exit_now(0)


if __name__ == "__main__":
    main()
