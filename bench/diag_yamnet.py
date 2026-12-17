"""Diagnose yamnet.hef as a VAD: top classes on silence / noise / hum / speech patches,
for several feature variants (log-mel of magnitude vs power, input scaling)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import bench.bench_common as bc  # noqa: E402
from bench_vad_stt import SR, load_wav  # noqa: E402
from hailo_platform import FormatType  # noqa: E402
import librosa  # noqa: E402

vd = bc.get_vdevice()
m = vd.create_infer_model(str(ROOT / "models/zoo_bench/yamnet.hef"))
m.input().set_format_type(FormatType.FLOAT32)
m.output().set_format_type(FormatType.FLOAT32)
cm = m.configure()
bc.keep(m, cm)
out = np.empty(m.output().shape, np.float32)
b = cm.create_bindings(output_buffers={m.output().name: out})
fb = librosa.filters.mel(sr=SR, n_fft=512, n_mels=64, fmin=125, fmax=7500, htk=True, norm=None)
rng = np.random.default_rng(0)
speech = load_wav(ROOT / "bench/audio/en_30s.wav")[SR * 3: SR * 4]
sigs = {"silence": np.zeros(SR, np.float32), "noise": (0.004 * rng.standard_normal(SR)).astype(np.float32),
        "hum": (0.02 * np.sin(2 * np.pi * 120 * np.arange(SR) / SR)).astype(np.float32), "speech": speech,
        "music": (0.2 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR) + 0.1 * np.sin(2 * np.pi * 660 * np.arange(SR) / SR)).astype(np.float32)}


def feat(x, power):
    S = np.abs(librosa.stft(x, n_fft=512, hop_length=160, win_length=400, center=False, window="hann"))
    if power:
        S = S ** 2
    return np.log(fb @ S + 0.001).T[:96].astype(np.float32)


for variant in ("magnitude", "power"):
    print(f"== {variant}")
    for k, x in sigs.items():
        f = feat(x, variant == "power")
        if f.shape[0] < 96:
            f = np.pad(f, ((0, 96 - f.shape[0]), (0, 0)), constant_values=np.log(0.001))
        b.input().set_buffer(np.ascontiguousarray(f.reshape(m.input().shape)))
        cm.run([b], 10000)
        s = out.ravel()
        top = np.argsort(-s)[:5]
        print(f"  {k:8s} feat[min={f.min():.2f} max={f.max():.2f}] top5={top.tolist()} scores={np.round(s[top], 3).tolist()} speech(0)={s[0]:.3f}")
bc.exit_now(0)
