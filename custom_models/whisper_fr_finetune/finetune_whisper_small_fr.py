"""finetune_whisper_small_fr.py - LoRA fine-tune of openai/whisper-small on FLEURS FR.

CPU-only host (Ryzen 9950X-ish 32 threads, no ROCm torch in this venv). FLEURS fr train
= 3193 clips (~9 h, 16 kHz wav). LoRA r=16 on attention q/k/v/out of encoder+decoder.
Eval WER on FLEURS fr test + repo bench/audio/fr_*.wav.

Usage:
  python finetune_whisper_small_fr.py --smoke        # 16 train / 8 eval samples, 1 epoch
  python finetune_whisper_small_fr.py --epochs 3     # full run
Outputs: custom_models/_downloads/whisper_small_fr_lora/ (merged model + processor)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from peft import LoraConfig, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

ROOT = Path(__file__).resolve().parents[2]
DL = ROOT / "custom_models" / "_downloads"
OUT = DL / "whisper_small_fr_lora"


def load_fleurs(parquet: Path, limit: int | None = None):
    t = pq.read_table(str(parquet))
    n = t.num_rows if limit is None else min(limit, t.num_rows)
    aud = t.column("audio").to_pylist()[:n]
    txt = t.column("transcription").to_pylist()[:n]
    out = []
    for a, s in zip(aud, txt):
        arr, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        if sr != 16000:
            import librosa
            arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
        out.append((arr.astype(np.float32), s.strip().lower()))
    return out


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    d[:, 0], d[0, :] = np.arange(len(r) + 1), np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1, -1] / max(len(r), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    a = ap.parse_args()

    torch.set_grad_enabled(True)
    device = "cpu"
    print("[ft] loading whisper-small + processor", flush=True)
    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    model.config.forced_decoder_ids = None  # free multilingual -> we force fr at decode
    model.config.suppress_tokens = []
    model.to(device)

    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "out_proj"])
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    train = load_fleurs(DL / "fleurs_fr_train.parquet", 16 if a.smoke else None)
    test = load_fleurs(DL / "fleurs_fr_test.parquet", 8 if a.smoke else 64)
    print(f"[ft] train={len(train)} test={len(test)}", flush=True)

    def collate(batch):
        feats, labels = [], []
        for arr, txt in batch:
            inp = processor.feature_extractor(arr, sampling_rate=16000, return_tensors="pt").input_features[0]
            lab = processor.tokenizer(txt, return_tensors="pt").input_ids[0]
            feats.append(inp)
            labels.append(lab)
        feats = torch.stack(feats)
        labels = [torch.cat([l, torch.tensor([processor.tokenizer.eos_token_id])]) for l in labels]
        maxlen = max(len(l) for l in labels)
        pad = processor.tokenizer.pad_token_id
        labels = torch.stack([torch.cat([l, torch.full((maxlen - len(l),), pad)]) for l in labels])
        labels[labels == pad] = -100
        return feats, labels

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    steps_per_epoch = max(1, len(train) // (a.batch * a.grad_accum))
    total_steps = int(steps_per_epoch * a.epochs)
    print(f"[ft] steps/epoch={steps_per_epoch} total={total_steps}", flush=True)

    model.train()
    step = 0
    log = []
    import time
    for epoch in range(int(a.epochs) + 1):
        if epoch >= a.epochs:
            break
        for i in range(0, len(train), a.batch * a.grad_accum):
            batch = train[i:i + a.batch * a.grad_accum]
            micro = [batch[j:j + a.batch] for j in range(0, len(batch), a.batch)]
            t0 = time.time()
            loss_acc = 0.0
            for mb in micro:
                feats, labels = collate(mb)
                out = model(input_features=feats, labels=labels)
                (out.loss / a.grad_accum).backward()
                loss_acc += float(out.loss)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 5 == 0 or step == total_steps:
                dt = time.time() - t0
                print(f"[ft] epoch {epoch} step {step}/{total_steps} loss {loss_acc/len(micro):.4f} ({dt:.0f}s)", flush=True)
                log.append({"step": step, "loss": loss_acc / len(micro)})
        # quick eval every epoch
        model.eval()
        wers = []
        with torch.no_grad():
            for arr, txt in test:
                inp = processor.feature_extractor(arr, sampling_rate=16000, return_tensors="pt").input_features
                gen = model.generate(inp, language="fr", task="transcribe", max_new_tokens=128)
                hyp = processor.batch_decode(gen, skip_special_tokens=True)[0]
                wers.append(wer(txt, hyp.lower()))
        model.train()
        print(f"[ft] EVAL epoch {epoch}: WER {np.mean(wers)*100:.1f}% (n={len(wers)})", flush=True)
        log.append({"epoch": epoch, "wer": float(np.mean(wers))})

    OUT.mkdir(parents=True, exist_ok=True)
    model = model.merge_and_unload()
    model.save_pretrained(str(OUT))
    processor.save_pretrained(str(OUT))
    (OUT / "train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"[ft] saved merged model to {OUT}", flush=True)

    # final eval on repo bench fr clips
    import whisper as _w
    wers = []
    for wav in sorted((ROOT / "bench/audio").glob("fr_*.wav")):
        ref = wav.with_suffix(".txt").read_text(encoding="utf-8").strip().lower()
        arr = _w.load_audio(str(wav))
        inp = processor.feature_extractor(arr, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            gen = model.generate(inp, language="fr", task="transcribe", max_new_tokens=224)
        hyp = processor.batch_decode(gen, skip_special_tokens=True)[0].lower()
        w = wer(ref, hyp)
        wers.append(w)
        print(f"[ft] bench {wav.stem}: WER {w*100:.1f}% | {hyp[:80]}", flush=True)
    print(f"[ft] BENCH FR mean WER {np.mean(wers)*100:.1f}% (baseline zoo small: 33-42%)", flush=True)
    (OUT / "bench_fr_wer.json").write_text(json.dumps({"mean_wer": float(np.mean(wers)), "per_clip": wers}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
