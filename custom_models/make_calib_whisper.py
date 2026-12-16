"""
make_calib_whisper.py - calibration set (log-mel windows) + float references for the Whisper
encoder, from the bench audio clips.

  calib_set.npy   N x 128 x 3000 float32, the encoder's expected input (log-mel of 16 kHz
                  audio, padded to 30 s). Short clips are repeated with small time shifts to
                  reach N windows.
  test_set.npz    a few windows with the float encoder's outputs (float16), to measure what
                  quantization cost (cosine similarity per window).

Usage: python -I make_calib_whisper.py <model info.json or .pt dir> <audio files...> <out dir>
       [--n 24] [--test 4]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import whisper

ap = argparse.ArgumentParser()
ap.add_argument("pt_dir")
ap.add_argument("audios", nargs="+")
ap.add_argument("out_dir")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--test", type=int, default=4)
ap.add_argument("--sample-rate", type=int, default=16000)
a = ap.parse_args()

model = whisper.load_model("large-v3-turbo", download_root=a.pt_dir).float().eval()


def window(path, shift_s=0.0):
    wav = whisper.load_audio(str(path))
    if shift_s:
        wav = wav[int(shift_s * a.sample_rate):]
    wav = whisper.pad_or_trim(wav)  # every window exactly 30 s, like the module expects
    return whisper.log_mel_spectrogram(wav, n_mels=128).numpy()  # [128, 3000]


clips = []
for p in a.audios:
    clips.append(p)
    clips.append(p)  # every clip twice: once whole, once shifted by 1.4 s
wins = []
i = 0
while len(wins) < a.n:
    c = clips[i % len(clips)]
    wins.append(window(c, shift_s=0.0 if (i // len(clips)) % 2 == 0 else 1.4))
    i += 1
calib = np.stack(wins).astype(np.float32)
out = Path(a.out_dir)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "calib_set.npy", calib)
print(f"calib_set.npy {calib.shape} {calib.dtype} min {calib.min():.2f} max {calib.max():.2f}")

test_files = (Path(a.audios[0]).parent / "fr_30s.wav", Path(a.audios[0]).parent / "en_30s.wav",
              Path(a.audios[0]).parent / "fr_60s.wav")
test = np.stack([window(f) for f in test_files[:a.test]]).astype(np.float32)
with torch.no_grad():
    refs = model.encoder(torch.from_numpy(test)).numpy()
np.savez(out / "test_set.npz", images=test, logits=refs.astype(np.float16),
         files=np.array([f.name for f in test_files[:a.test]]))
print(f"test_set.npz windows {test.shape}, float encoder outputs {refs.shape} "
      f"(cos of window 0 with itself: 1.000)")
