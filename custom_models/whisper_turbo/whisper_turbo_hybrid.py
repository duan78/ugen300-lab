"""
whisper_turbo_hybrid.py - Hybrid Whisper large-v3-turbo runner on ASUS UGen300 (Hailo-10H).

Architecture:
  - Encoder (32 layers, 10s window): runs on ASUS UGen300 via HailoRT (.hef)
  - Decoder (4 layers): runs on host CPU (PyTorch float32)

Supports single WAV transcription or full benchmark against bench/audio/*.wav
matching bench/bench_whisper.py WER & realtime-factor metrics.
"""
import argparse
import json
import sys
import time
import unicodedata
import wave
from pathlib import Path

import numpy as np
import torch
import whisper

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def load_wav(path):
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, path
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def normalise(text):
    text = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return " ".join("".join(c for c in text if c.isalnum() or c in " '-").split())


def word_error_rate(ref, hyp):
    r, h = normalise(ref).split(), normalise(hyp).split()
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(prev + (r[i - 1] != h[j - 1]), d[j] + 1, d[j - 1] + 1)
            prev, d[j] = d[j], cur
    return float(d[len(h)] / max(1, len(r)))


def split_audio_smart(audio, sr=16000, max_sec=10.0, min_sec=6.0):
    """Split audio into <=10s chunks cutting on lowest-energy pause in [min_sec, max_sec]."""
    max_n = int(max_sec * sr)
    min_n = int(min_sec * sr)
    chunks = []
    pos = 0
    total = len(audio)
    while pos < total:
        if total - pos <= max_n:
            seg = audio[pos:total]
            if len(seg) >= int(0.15 * sr):
                chunks.append(seg)
            break
        # Search lowest RMS energy in 50ms windows between min_n and max_n
        win = int(0.05 * sr)
        best_cut = pos + max_n
        best_e = float("inf")
        for c in range(pos + min_n, pos + max_n - win, win):
            e = float(np.mean(audio[c : c + win] ** 2))
            if e < best_e:
                best_e = e
                best_cut = c + win // 2
        chunks.append(audio[pos:best_cut])
        pos = best_cut
    return chunks


class HailoEncoder:
    def __init__(self, hef_paths):
        import bench_common as bc
        from hailo_platform import FormatType

        self.bc = bc
        if isinstance(hef_paths, str):
            hef_paths = [p.strip() for p in hef_paths.split(",") if p.strip()]
        t0 = time.perf_counter()
        vd = bc.get_vdevice()
        self.stages = []
        for p in hef_paths:
            model = vd.create_infer_model(str(Path(p).resolve()))
            inp = model.input()
            inp.set_format_type(FormatType.FLOAT32)
            out = model.output()
            out.set_format_type(FormatType.FLOAT32)
            in_shape = tuple(int(d) for d in inp.shape)
            out_shape = tuple(int(d) for d in out.shape)
            cfg = model.configure()
            bc.keep(model, cfg)
            bindings = cfg.create_bindings()
            out_buf = np.zeros(out_shape, dtype=np.float32)
            bindings.output().set_buffer(out_buf)
            self.stages.append((in_shape, out_shape, cfg, bindings, out_buf))
        self.in_shape = self.stages[0][0]
        self.out_shape = self.stages[-1][1]
        self.load_s = time.perf_counter() - t0

    def encode(self, x_nhwc):
        cur = x_nhwc
        for in_shape, _out_shape, cfg, bindings, out_buf in self.stages:
            buf = np.ascontiguousarray(cur.reshape(in_shape), dtype=np.float32)
            bindings.input().set_buffer(buf)
            cfg.run([bindings], 30000)
            cur = out_buf
        return np.array(cur, copy=True).reshape(1, -1, 1280)


def decode_cpu(model, enc_out_np, language="fr", max_tokens=60):
    tok = whisper.tokenizer.get_tokenizer(
        multilingual=True, num_languages=model.num_languages, language=language, task="transcribe"
    )
    sot = list(tok.sot_sequence_including_notimestamps)
    enc_t = torch.from_numpy(enc_out_np).float()
    tokens = list(sot)
    with torch.no_grad():
        for _ in range(max_tokens):
            tin = torch.tensor([tokens], dtype=torch.long)
            logits = model.decoder(tin, enc_t)[0, -1]
            # Suppress timestamps & simple immediate 3-gram loop guard
            nxt = int(logits.argmax())
            if nxt == tok.eot:
                break
            tokens.append(nxt)
            if len(tokens) >= len(sot) + 12:
                # Break if exact 4-token phrase repeats 3 times consecutively
                tail = tokens[-12:]
                if tail[:4] == tail[4:8] == tail[8:12]:
                    tokens = tokens[:-8]
                    break
    return tok.decode(tokens[len(sot):]).strip()


def transcribe_hybrid(hailo_enc, pt_model, audio, language="fr", frames=1000, body_only=True):
    win_samples = frames * 160
    chunks = split_audio_smart(audio, max_sec=frames / 100.0)
    t_enc = 0.0
    t_dec = 0.0
    texts = []
    for seg in chunks:
        if len(seg) < win_samples:
            seg_pad = np.pad(seg, (0, win_samples - len(seg)))
        else:
            seg_pad = seg[:win_samples]
        t0 = time.perf_counter()
        if body_only:
            mel = whisper.log_mel_spectrogram(seg_pad, n_mels=128)[:, :frames].unsqueeze(0)
            with torch.no_grad():
                h = torch.nn.functional.gelu(pt_model.encoder.conv1(mel))
                h = torch.nn.functional.gelu(pt_model.encoder.conv2(h)).permute(0, 2, 1)
                h = h + pt_model.encoder.positional_embedding[: frames // 2]
            body_out = hailo_enc.encode(h.numpy())
            with torch.no_grad():
                enc_out = pt_model.encoder.ln_post(torch.from_numpy(body_out)).numpy()
        else:
            mel = whisper.log_mel_spectrogram(seg_pad, n_mels=128).numpy()[:, :frames]
            mel_nhwc = mel.T[None, :, :].astype(np.float32)
            enc_out = hailo_enc.encode(mel_nhwc)
        t_enc += time.perf_counter() - t0
        t1 = time.perf_counter()
        txt = decode_cpu(pt_model, enc_out, language=language)
        t_dec += time.perf_counter() - t1
        if txt:
            texts.append(txt)
    return " ".join(texts), t_enc, t_dec, len(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", required=True)
    ap.add_argument("--pt-dir", default=str(ROOT / "custom_models/_downloads/whisper_openai_pt"))
    ap.add_argument("--wav", default="", help="single wav file, or empty to run full bench/audio")
    ap.add_argument("--lang", default="fr")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--save", default="")
    a = ap.parse_args()

    pt_model = whisper.load_model("large-v3-turbo", download_root=a.pt_dir).float().eval()
    hailo_enc = HailoEncoder(a.hef)
    print(f"[hybrid] HEF loaded in {hailo_enc.load_s:.2f}s | in={hailo_enc.in_shape} out={hailo_enc.out_shape}", flush=True)

    if a.wav:
        audio = load_wav(a.wav)
        dur = len(audio) / 16000.0
        txt, te, td, nc = transcribe_hybrid(hailo_enc, pt_model, audio, language=a.lang, frames=a.frames)
        tot = te + td
        print(f"[{Path(a.wav).name}] {dur:.1f}s in {tot:.2f}s ({dur/tot:.2f}x RT) | enc={te:.2f}s dec={td:.2f}s chunks={nc}")
        print(f"  {txt}")
        hailo_enc.bc.exit_now(0)

    rows = []
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        ref_file = wav.with_suffix(".txt")
        if not ref_file.exists():
            continue
        lang_file = wav.with_suffix(".lang")
        lang = lang_file.read_text().strip() if lang_file.exists() else "en"
        audio = load_wav(wav)
        dur = len(audio) / 16000.0
        txt, te, td, nc = transcribe_hybrid(hailo_enc, pt_model, audio, language=lang, frames=a.frames)
        tot = te + td
        ref = ref_file.read_text(encoding="utf-8").strip()
        wer = word_error_rate(ref, txt)
        rows.append({
            "audio": wav.stem,
            "language": lang,
            "duration_s": dur,
            "enc_s": te,
            "dec_s": td,
            "total_s": tot,
            "chunks": nc,
            "speed_x_realtime": dur / tot,
            "wer": wer,
            "transcript": txt,
        })
        print(f"[{wav.stem} ({lang})] {dur:.1f}s in {tot:.2f}s ({dur/tot:.2f}x RT | enc={te:.2f}s dec={td:.2f}s) WER={wer:.1%}", flush=True)
        print(f"    heard: {txt[:160]}", flush=True)

    if a.save:
        Path(a.save).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[saved] {a.save}", flush=True)
    hailo_enc.bc.exit_now(0)


if __name__ == "__main__":
    main()
