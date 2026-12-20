"""apps/voice_qa_normalized.py - Voice Q&A pipeline normalisé sur UGen300.

Sépare l'initialisation froide (imports, chargement modèles) du régime établi.
Permet de mesurer le temps de traitement réel sans inclure l'initialisation.

Stages:
  1. VAD par énergie (numpy, host)
  2. STT Whisper-Small hybride : stem host -> NPU INT8 -> CPU FP32 -> décodeur HF CPU
  3. LLM genai Hailo -> réponse

Usage:
  # Mode normalisé (recommandé pour les benchmarks)
  python apps/voice_qa_normalized.py bench/audio/fr_30s.wav "Résume cette réunion en 3 points."

  # Mode legacy (comme voice_qa.py)
  python apps/voice_qa_normalized.py bench/audio/fr_30s.wav "Résume cette réunion en 3 points." --legacy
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


class VoiceQAPipeline:
    """Pipeline Voice QA normalisé : sépare init du régime établi."""
    
    def __init__(self, llm_hef: str, stt_model: str = "openai/whisper-small"):
        self.llm_hef = llm_hef
        self.stt_model = stt_model
        self._initialized = False
        self._hf = None
        self._processor = None
        self._allblocks = None
        self._vdevice = None
        self._llm = None
    
    def initialize(self):
        """Initialise le pipeline (imports, chargement modèles)."""
        if self._initialized:
            return
        
        print("[init] Chargement STT Whisper-Small...", flush=True)
        t0 = time.perf_counter()
        
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        torch.set_grad_enabled(False)
        
        self._hf = WhisperForConditionalGeneration.from_pretrained(self.stt_model).float().eval()
        self._processor = WhisperProcessor.from_pretrained(self.stt_model)
        self._allblocks = Body(self._hf, 0, 12).eval()
        
        stt_init_s = time.perf_counter() - t0
        print(f"[init] STT chargé en {stt_init_s:.1f}s", flush=True)
        
        print("[init] Chargement LLM...", flush=True)
        t0 = time.perf_counter()
        
        sys.path.insert(0, str(ROOT / "bench"))
        import bench_common as bc
        from hailo_platform.genai import LLM
        
        self._vdevice = bc.get_vdevice()
        self._llm = LLM(self._vdevice, str(ROOT / "models/genai" / self.llm_hef))
        
        llm_init_s = time.perf_counter() - t0
        print(f"[init] LLM chargé en {llm_init_s:.1f}s", flush=True)
        
        self._initialized = True
        self._init_s = stt_init_s + llm_init_s
    
    def transcribe(self, wav_path: Path) -> tuple[str, dict]:
        """Transcrit un fichier audio."""
        if not self._initialized:
            self.initialize()
        
        tmp = Path(tempfile.mkdtemp(prefix="voiceqa_"))
        audio = load_wav(wav_path)
        
        # VAD
        t_vad = time.perf_counter()
        speech = vad_energy(audio)
        vad_s = time.perf_counter() - t_vad
        if not speech:
            speech = [(0, len(audio))]
        
        # Découpe en fenêtres 10 s
        wins = []
        for s, e in speech:
            seg = audio[s:e]
            for w in split_audio_smart(seg, max_sec=10.0):
                wins.append(np.pad(w, (0, max(0, 160000 - len(w))))[:160000])
        
        # Stem (CPU)
        enc = self._hf.model.encoder
        X0 = []
        t0 = time.perf_counter()
        for seg in wins:
            mel = self._processor.feature_extractor(seg, sampling_rate=16000, return_tensors="pt").input_features[0]
            h = F.gelu(enc.conv1(mel.unsqueeze(0)))
            h = F.gelu(enc.conv2(h))
            h = h.squeeze(0).permute(1, 0)[:500] + enc.embed_positions.weight[:500]
            X0.append(h.numpy())
        X0 = np.stack(X0)
        stem_s = time.perf_counter() - t0
        
        # NPU encoder
        t0 = time.perf_counter()
        X6, _ = run_stages([HEF_RAW], X0, tmp, "r", max_per_worker=4, dim=768)
        npu_s = time.perf_counter() - t0
        
        # CPU tail
        t0 = time.perf_counter()
        h = torch.from_numpy(X6)
        for i in range(6, 12):
            h = self._allblocks.blocks[i](h)
        Y = h.numpy().astype(np.float32)
        enc_out = enc.layer_norm(torch.from_numpy(Y)).numpy()
        cpu_tail_s = time.perf_counter() - t0
        
        # Décodeur HF
        from transformers.modeling_outputs import BaseModelOutput
        t0 = time.perf_counter()
        lang = wav_path.with_suffix(".lang").read_text().strip() if wav_path.with_suffix(".lang").exists() else "fr"
        texts = []
        for i in range(len(wins)):
            gen = self._hf.generate(encoder_outputs=BaseModelOutput(last_hidden_state=torch.from_numpy(enc_out[i:i + 1])),
                                  language=lang, task="transcribe", max_new_tokens=224)
            texts.append(self._processor.batch_decode(gen, skip_special_tokens=True)[0])
        dec_s = time.perf_counter() - t0
        
        transcript = " ".join(texts)
        st = {
            "vad_s": round(vad_s, 3),
            "n_windows": len(wins),
            "stem_s": round(stem_s, 3),
            "npu_enc_s": round(npu_s, 3),
            "cpu_tail_s": round(cpu_tail_s, 3),
            "decode_s": round(dec_s, 3),
        }
        return transcript, st
    
    def answer(self, question: str, transcript: str, max_tokens: int = 96) -> tuple[str, dict]:
        """Génère une réponse LLM."""
        if not self._initialized:
            self.initialize()
        
        prompt = [{"role": "user", "content": f"Transcript: {transcript}\n\nQuestion: {question}\nAnswer briefly in the transcript's language."}]
        
        t0 = time.perf_counter()
        chunks = []
        with self._llm.generate(prompt=prompt, max_generated_tokens=max_tokens) as g:
            for c in g:
                chunks.append(c)
        gen_s = time.perf_counter() - t0
        
        text = "".join(chunks)
        n_tok = len(self._llm.tokenize(text))
        
        lst = {
            "gen_s": round(gen_s, 2),
            "tok_s": round(n_tok / gen_s, 1) if gen_s else 0,
            "n_tok": n_tok,
        }
        return text, lst
    
    def run(self, wav_path: Path, question: str = "Résume en 3 points."):
        """Exécute le pipeline complet."""
        if not self._initialized:
            self.initialize()
        
        t0 = time.perf_counter()
        
        # STT
        transcript, st = self.transcribe(wav_path)
        stt_s = time.perf_counter() - t0
        print(f"[voice_qa] transcript ({stt_s:.1f}s): {transcript[:300]}", flush=True)
        print(f"[voice_qa] stt stages: {json.dumps(st, default=lambda x: round(x,3))}", flush=True)
        
        # LLM
        t1 = time.perf_counter()
        answer, lst = self.answer(question, transcript)
        llm_s = time.perf_counter() - t1
        print(f"[voice_qa] answer ({llm_s:.1f}s, {lst['tok_s']} tok/s): {answer[:400]}", flush=True)
        
        total_s = time.perf_counter() - t0
        print(f"[voice_qa] TOTAL {total_s:.1f}s | stt={stt_s:.1f}s llm_gen={llm_s:.1f}s", flush=True)
        
        # WER
        ref = wav_path.with_suffix(".txt")
        wer = word_error_rate(ref.read_text(encoding="utf-8").strip(), transcript) if ref.exists() else None
        
        return {
            "wav": str(wav_path),
            "llm": self.llm_hef,
            "transcript": transcript,
            "answer": answer,
            "wer": round(wer, 4) if wer is not None else None,
            "stt": st,
            "llm_stages": lst,
            "total_s": round(total_s, 2),
            "init_s": round(self._init_s, 2),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("question", nargs="?", default="Résume en 3 points.")
    ap.add_argument("--llm", default="Llama3.2-1B-Instruct.hef")
    ap.add_argument("--stt-model", default="openai/whisper-small")
    ap.add_argument("--legacy", action="store_true", help="Utiliser l'ancien mode (voice_qa.py)")
    a = ap.parse_args()

    wav = Path(a.wav)
    
    if a.legacy:
        # Mode legacy : importer voice_qa et l'exécuter
        sys.path.insert(0, str(ROOT / "apps"))
        from voice_qa import main as voice_qa_main
        sys.argv = ["voice_qa.py", str(wav), a.question, "--llm", a.llm, "--stt-model", a.stt_model]
        voice_qa_main()
        return
    
    # Mode normalisé
    pipeline = VoiceQAPipeline(a.llm, a.stt_model)
    result = pipeline.run(wav, a.question)
    
    out_path = ROOT / "bench/results/voice_qa_normalized.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
