"""
make_calib_10s.py - Build NHWC calibration set (N, 1, 1000, 128) float32 for the 10s Whisper encoder.

Hailo DFC translates NCHW [1, 128, 1, 1000] to NHWC [1, 1, 1000, 128].
Passing (N, 128, 1000) caused AccelerasValueError (128 vs 1).
Here we save exact NHWC (N, 1, 1000, 128) float32 windows from bench/audio/*.wav.
"""
import argparse
from pathlib import Path

import numpy as np
import whisper


def extract_windows(wav_paths, n_windows=64, frames=1000, sr=16000):
    win_samples = int(frames * 160)  # 1000 frames * 160 hop = 160,000 samples (10.0 s)
    wins = []
    # Collect natural 10s slices + shifted slices across all audio clips
    raw_audios = [whisper.load_audio(str(p)) for p in wav_paths]
    step_shifts = [0, 16000, 32000, 48000, 64000, 80000, 96000, 112000, 128000, 144000]
    for shift in step_shifts:
        for aud in raw_audios:
            pos = shift
            while pos < max(len(aud), 1) and len(wins) < n_windows:
                seg = aud[pos : pos + win_samples]
                if len(seg) < win_samples:
                    seg = np.pad(seg, (0, win_samples - len(seg)))
                mel = whisper.log_mel_spectrogram(seg, n_mels=128).numpy()[:, :frames]  # [128, 1000]
                # Convert to NHWC: [H=1, W=1000, C=128]
                mel_nhwc = mel.T[None, :, :].astype(np.float32)  # [1, 1000, 128]
                wins.append(mel_nhwc)
                pos += win_samples
                if len(wins) >= n_windows:
                    break
        if len(wins) >= n_windows:
            break
    return np.stack(wins[:n_windows], axis=0).astype(np.float32)  # [N, 1, 1000, 128]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", default="bench/audio")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--frames", type=int, default=1000)
    a = ap.parse_args()

    wavs = sorted(Path(a.audio_dir).glob("*.wav"))
    assert wavs, f"No wavs in {a.audio_dir}"
    calib = extract_windows(wavs, n_windows=a.n, frames=a.frames)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "calib_nhwc.npy", calib)
    print(f"[calib] saved {out / 'calib_nhwc.npy'} shape={calib.shape} dtype={calib.dtype} "
          f"min={calib.min():.2f} max={calib.max():.2f}")


if __name__ == "__main__":
    main()
