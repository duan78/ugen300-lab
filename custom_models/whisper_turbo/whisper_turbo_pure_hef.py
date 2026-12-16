"""
whisper_turbo_pure_hef.py - 100% UGen300 (Hailo-10H) Whisper large-v3-turbo runner.

Runs BOTH:
  - Encoder (.hef, 10s window, 32 Transformer blocks on UGen300)
  - Decoder (.hef, 4-layer static 10s_no_kqs_decoder, seq_len=64 on UGen300)
on a SINGLE shared VDevice (ROUND_ROBIN hardware scheduler, following ASUS hailo_vdevice rules).

Only tiny host ops remain: log-mel spectrogram + 2-conv stem + ln_post (<3 ms) and
embedding lookup + argmax (<0.5 ms).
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
import torch.nn.functional as F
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


class PureHefWhisperTurbo:
    def __init__(self, enc_hef, dec_hef, emb_npz, pt_dir, dec_host_ln=False):
        import bench_common as bc
        from hailo_platform import FormatType

        self.bc = bc
        self.dec_host_ln = dec_host_ln
        self.pt_model = whisper.load_model("large-v3-turbo", download_root=str(pt_dir)).float().eval()
        npz = np.load(emb_npz)
        self.tok_emb = npz["token_embedding"].astype(np.float32)      # [51866, 1280]
        self.pos_emb = npz["positional_embedding"].astype(np.float32)  # [64, 1280]
        self.seq_len = self.pos_emb.shape[0]

        t0 = time.perf_counter()
        vd = bc.get_vdevice()

        # Encoder HEF(s) - single or comma-separated multi-chunk body HEFs on shared VDevice
        enc_paths = [p.strip() for p in enc_hef.split(",") if p.strip()]
        self.enc_stages = []
        for p in enc_paths:
            im = vd.create_infer_model(str(Path(p).resolve()))
            im.input().set_format_type(FormatType.FLOAT32)
            im.output().set_format_type(FormatType.FLOAT32)
            in_sh = tuple(int(d) for d in im.input().shape)
            out_sh = tuple(int(d) for d in im.output().shape)
            cfg = im.configure()
            bc.keep(im, cfg)
            b = cfg.create_bindings()
            obuf = np.zeros(out_sh, dtype=np.float32)
            b.output().set_buffer(obuf)
            self.enc_stages.append((in_sh, out_sh, cfg, b, obuf))

        # Decoder HEF(s) (multi-input; supports single 4-layer or comma-separated multi-chunk body HEFs)
        dec_paths = [p.strip() for p in dec_hef.split(",") if p.strip()]
        self.dec_stages = []
        for p in dec_paths:
            im = vd.create_infer_model(str(Path(p).resolve()))
            in_enc = in_tok = None
            for nm in im.input_names:
                inp = im.input(nm)
                inp.set_format_type(FormatType.FLOAT32)
                sh = tuple(int(d) for d in inp.shape)
                if 500 in sh:
                    in_enc = (nm, sh)
                else:
                    in_tok = (nm, sh)
            outs = []
            for nm in sorted(im.output_names):
                o = im.output(nm)
                o.set_format_type(FormatType.FLOAT32)
                outs.append((nm, tuple(int(d) for d in o.shape)))
            cfg = im.configure()
            bc.keep(im, cfg)
            b = cfg.create_bindings()
            obufs = []
            for nm, sh in outs:
                buf = np.zeros(sh, dtype=np.float32)
                b.output(nm).set_buffer(buf)
                obufs.append(buf)
            self.dec_stages.append((in_enc, in_tok, outs, cfg, b, obufs))
        last_outs = self.dec_stages[-1][2]
        self.dec_is_body_only = (len(last_outs) == 1 and last_outs[0][1][-1] == 1280)
        self.load_s = time.perf_counter() - t0

    def encode_chunk(self, seg_10s):
        mel = whisper.log_mel_spectrogram(seg_10s, n_mels=128)[:, :1000].unsqueeze(0)
        with torch.no_grad():
            h = F.gelu(self.pt_model.encoder.conv1(mel))
            h = F.gelu(self.pt_model.encoder.conv2(h)).permute(0, 2, 1)
            h = h + self.pt_model.encoder.positional_embedding[:500]
            cur = h.numpy()
        for in_sh, _out_sh, cfg, b, obuf in self.enc_stages:
            in_buf = np.ascontiguousarray(cur.reshape(in_sh), dtype=np.float32)
            b.input().set_buffer(in_buf)
            cfg.run([b], 30000)
            cur = obuf
        # Apply final ln_post (<0.1 ms)
        with torch.no_grad():
            enc_out = self.pt_model.encoder.ln_post(torch.from_numpy(np.array(cur, copy=True).reshape(1, 500, 1280))).numpy()
        return enc_out

    def decode_chunk(self, enc_out, language="fr"):
        tok = whisper.tokenizer.get_tokenizer(
            multilingual=True, num_languages=self.pt_model.num_languages, language=language, task="transcribe"
        )
        sot = list(tok.sot_sequence_including_notimestamps)
        tokens = list(sot)
        enc_bufs = []
        for in_enc, _in_tok, _outs, _cfg, b, _obufs in self.dec_stages:
            eb = np.ascontiguousarray(enc_out.reshape(in_enc[1]), dtype=np.float32)
            b.input(in_enc[0]).set_buffer(eb)
            enc_bufs.append(eb)

        steps = 0
        for _ in range(self.seq_len - len(sot)):
            pos = len(tokens) - 1
            padded = tokens + [tok.eot] * (self.seq_len - len(tokens))
            cur_tok = self.tok_emb[padded] + self.pos_emb  # [64, 1280]
            for _in_enc, in_tok, _outs, cfg, b, obufs in self.dec_stages:
                tb = np.ascontiguousarray(cur_tok.reshape(in_tok[1]), dtype=np.float32)
                b.input(in_tok[0]).set_buffer(tb)
                cfg.run([b], 30000)
                cur_tok = obufs[0]
            steps += 1
            last_obufs = self.dec_stages[-1][5]
            if self.dec_is_body_only:
                h_last = last_obufs[0].reshape(self.seq_len, 1280)[pos]  # [1280]
                if self.dec_host_ln:
                    with torch.no_grad():
                        h_last = self.pt_model.decoder.ln(torch.from_numpy(h_last)).numpy()
                logits = h_last @ self.tok_emb.T  # [51866] in <0.5 ms
            else:
                logits = np.concatenate([b.reshape(self.seq_len, -1)[pos] for b in last_obufs], axis=-1)
            nxt = int(np.argmax(logits))
            if nxt == tok.eot:
                break
            tokens.append(nxt)
            if len(tokens) >= len(sot) + 12:
                tail = tokens[-12:]
                if tail[:4] == tail[4:8] == tail[8:12]:
                    tokens = tokens[:-8]
                    break
        return tok.decode(tokens[len(sot):]).strip(), steps

    def transcribe(self, audio, language="fr"):
        chunks = split_audio_smart(audio, max_sec=10.0)
        t_enc = 0.0
        t_dec = 0.0
        total_steps = 0
        texts = []
        for seg in chunks:
            seg_pad = np.pad(seg, (0, max(0, 160000 - len(seg))))[:160000]
            t0 = time.perf_counter()
            enc_out = self.encode_chunk(seg_pad)
            t_enc += time.perf_counter() - t0
            t1 = time.perf_counter()
            txt, st = self.decode_chunk(enc_out, language=language)
            t_dec += time.perf_counter() - t1
            total_steps += st
            if txt:
                texts.append(txt)
        return " ".join(texts), t_enc, t_dec, len(chunks), total_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc-hef", required=True)
    ap.add_argument("--dec-hef", required=True)
    ap.add_argument("--emb-npz", default=str(ROOT / "custom_models/_downloads/whisper_turbo_dec_10s/decoder_embeddings.npz"))
    ap.add_argument("--pt-dir", default=str(ROOT / "custom_models/_downloads/whisper_openai_pt"))
    ap.add_argument("--dec-host-ln", action="store_true", help="apply final decoder.ln on host (<0.05 ms)")
    ap.add_argument("--save", default="")
    a = ap.parse_args()

    runner = PureHefWhisperTurbo(a.enc_hef, a.dec_hef, a.emb_npz, a.pt_dir, dec_host_ln=a.dec_host_ln)
    print(f"[pure-hef] Loaded enc+dec in {runner.load_s:.2f}s", flush=True)
    rows = []
    for wav in sorted((ROOT / "bench/audio").glob("*.wav")):
        ref_file = wav.with_suffix(".txt")
        if not ref_file.exists():
            continue
        lang = wav.with_suffix(".lang").read_text().strip() if wav.with_suffix(".lang").exists() else "en"
        audio = load_wav(wav)
        dur = len(audio) / 16000.0
        txt, te, td, nc, st = runner.transcribe(audio, language=lang)
        tot = te + td
        wer = word_error_rate(ref_file.read_text(encoding="utf-8").strip(), txt)
        rows.append({
            "audio": wav.stem, "language": lang, "duration_s": dur,
            "enc_s": te, "dec_s": td, "total_s": tot, "chunks": nc, "steps": st,
            "speed_x_realtime": dur / tot, "wer": wer, "transcript": txt,
        })
        print(f"[{wav.stem} ({lang})] {dur:.1f}s in {tot:.2f}s ({dur/tot:.2f}x RT | enc={te:.2f}s dec={td:.2f}s, {st} tok) WER={wer:.1%}", flush=True)
        print(f"    heard: {txt[:160]}", flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    runner.bc.exit_now(0)


if __name__ == "__main__":
    main()
