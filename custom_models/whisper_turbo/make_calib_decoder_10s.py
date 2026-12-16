"""
make_calib_decoder_10s.py - Build real calibration inputs (enc_out, tok_emb) for the 4-layer
Whisper large-v3-turbo static decoder (10s_no_kqs_decoder).

Saves calib_decoder.npz with:
  enc_out : (N, 1, 500, 1280) float32  (NHWC: H=1, W=500, C=1280)
  tok_emb : (N, 1, 64, 1280)  float32  (NHWC: H=1, W=64,  C=1280)
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import whisper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt-dir", default="custom_models/_downloads/whisper_openai_pt")
    ap.add_argument("--audio-dir", default="bench/audio")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=64)
    a = ap.parse_args()

    model = whisper.load_model("large-v3-turbo", download_root=a.pt_dir).float().eval()
    wavs = sorted(Path(a.audio_dir).glob("*.wav"))
    enc_list, tok_list = [], []

    for wav in wavs:
        lang_f = wav.with_suffix(".lang")
        lang = lang_f.read_text().strip() if lang_f.exists() else "en"
        tok = whisper.tokenizer.get_tokenizer(
            multilingual=True, num_languages=model.num_languages, language=lang, task="transcribe"
        )
        sot = list(tok.sot_sequence_including_notimestamps)
        ref_f = wav.with_suffix(".txt")
        ref_txt = ref_f.read_text(encoding="utf-8").strip() if ref_f.exists() else "hello world"
        ref_ids = tok.encode(" " + ref_txt)

        aud = whisper.load_audio(str(wav))
        win_n = 160000  # 10s
        for start in range(0, len(aud), win_n):
            if len(enc_list) >= a.n:
                break
            seg = aud[start : start + win_n]
            if len(seg) < win_n:
                seg = np.pad(seg, (0, win_n - len(seg)))
            mel = whisper.log_mel_spectrogram(seg, n_mels=128)[:, :1000].unsqueeze(0)
            with torch.no_grad():
                x = F.gelu(model.encoder.conv1(mel))
                x = F.gelu(model.encoder.conv2(x)).permute(0, 2, 1)
                x = x + model.encoder.positional_embedding[:500]
                for blk in model.encoder.blocks:
                    x = blk(x)
                enc_out = model.encoder.ln_post(x).numpy()[0]  # [500, 1280]

                # Take a realistic prefix of ref_ids padded to seq_len
                chunk_idx = start // win_n
                ids = (sot + ref_ids[chunk_idx * 20 : chunk_idx * 20 + a.seq_len])[: a.seq_len]
                while len(ids) < a.seq_len:
                    ids.append(tok.eot)
                tid = torch.tensor([ids], dtype=torch.long)
                temb = (model.decoder.token_embedding(tid) + model.decoder.positional_embedding[: a.seq_len]).numpy()[0]

            enc_list.append(enc_out[None, :, :].astype(np.float32))  # [1, 500, 1280]
            tok_list.append(temb[None, :, :].astype(np.float32))     # [1, 64, 1280]
        if len(enc_list) >= a.n:
            break

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    enc_arr = np.stack(enc_list, axis=0)
    tok_arr = np.stack(tok_list, axis=0)
    np.savez(out / "calib_decoder.npz", enc_out=enc_arr, tok_emb=tok_arr)
    print(f"[calib-dec] saved {out / 'calib_decoder.npz'} | enc_out={enc_arr.shape} tok_emb={tok_arr.shape}")


if __name__ == "__main__":
    main()
