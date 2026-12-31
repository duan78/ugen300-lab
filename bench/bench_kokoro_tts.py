"""bench_kokoro_tts.py - E1 (NEXT_WORKSTREAMS): Kokoro TTS end-to-end, real audio out.

The community HEF (kokoro-albert-encoder.hef) covers ONLY the ALBERT encoder subgraph
(input = post-embedding-LayerNorm hidden states [tokens,768], output = the bert_encoder
MatMul projection). Real audio needs the rest on the host:
  pre  : text -> misaki phonemes -> tokens -> style vec -> embedding + LayerNorm (CPU)
  npu  : kokoro-albert-encoder.hef (the subgraph the HEF covers)
  post : duration/pitch predictor + decoder + iSTFT vocoder -> waveform (CPU)

Phases:
  split  one-time: cut the full HF onnx (kokoro_full/model.onnx) at the encoder boundary
         -> kokoro_pre.onnx (embedding+LN) and kokoro_post.onnx (everything after the
         encoder MatMul), written next to the full model.
  cpu    reference audio WITHOUT the module: tokens -> full ONNX (ORT, CPU) -> WAV.
         Proves the phonemizer/tokenizer/style wiring produces real audio.
  npu    the real thing: pre (CPU) -> HEF (module) -> post (CPU) -> WAV; also runs the
         encoder block on CPU for the cos metric (INT8-NPU vs FP32-CPU on the same
         subgraph), xRT and duration. Needs the module.
Results: bench/results/kokoro_tts.json + bench/results/kokoro_tts_<mode>.wav
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# CRITICAL import order: onnxruntime BEFORE hailo_platform. hailort.dll loaded first makes
# EVERY subsequent ort.InferenceSession creation segfault on this machine (measured).
import onnxruntime  # noqa: E402  (must precede any hailo import; bench_common loads hailo)

FULL = ROOT / "custom_models" / "_downloads" / "kokoro_full" / "model.onnx"
VOICE = ROOT / "custom_models" / "_downloads" / "kokoro_full" / "af_heart.pt"
PRE = ROOT / "custom_models" / "_downloads" / "kokoro_full" / "kokoro_pre.onnx"
POST = ROOT / "custom_models" / "_downloads" / "kokoro_full" / "kokoro_post.onnx"
ENC_CPU = ROOT / "custom_models" / "_downloads" / "kokoro_full" / "kokoro_enc_cpu.onnx"
HEF = ROOT / "models" / "community" / "kokoro_82m_enc" / "kokoro-albert-encoder.hef"
LN_OUT = "/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0"
MATMUL_OUT = "/encoder/bert_encoder/MatMul_output_0"
SEQ = 128

TOKENIZER_JSON = ROOT / "custom_models" / "_downloads" / "kokoro_full" / "tokenizer.json"


def _load_vocab() -> dict:
    """The model's own phoneme -> id map (authoritative; ships with the HF ONNX export)."""
    import json

    return json.load(open(TOKENIZER_JSON, encoding="utf-8"))["model"]["vocab"]


def tokens_from_text(text: str) -> np.ndarray:
    """Text -> misaki (en) phonemes -> token ids padded to SEQ, via the model's own vocab.

    Longest-match over the vocab: multi-char entries (e.g. diphthongs) win over single chars."""
    from misaki.en import G2P

    vocab = _load_vocab()
    g2p = G2P()
    got = g2p(text)
    ps = (got[0] if isinstance(got, tuple) else got)
    keys = sorted(vocab, key=len, reverse=True)
    ids = []
    i = 0
    while i < len(ps) and len(ids) < SEQ - 2:
        for k in keys:
            if k and ps.startswith(k, i):
                ids.append(vocab[k])
                i += len(k)
                break
        else:
            i += 1  # symbol outside the vocab: drop
    ids = ids[:SEQ - 2]
    out = [0] + ids + [0]
    out += [0] * (SEQ - len(out))
    return np.asarray([out], dtype=np.int64)


def style_vec(n_tokens: int) -> np.ndarray:
    """Kokoro voices are indexed by phoneme count: [510, 1, 256], row n = style for n tokens."""
    import torch

    ref = torch.load(str(VOICE), map_location="cpu", weights_only=True)
    row = ref[max(0, min(int(n_tokens), len(ref) - 1))]
    return row.float().numpy()  # [1, 256]


def write_wav(path: Path, pcm: np.ndarray, sr: int = 24000) -> None:
    x = np.clip(pcm.reshape(-1), -1.0, 1.0)
    data = (x * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(data)


def phase_split() -> None:
    import onnx

    onnx.utils.extract_model(str(FULL), str(PRE), ["input_ids", "style", "speed"], [LN_OUT])
    print(f"[kokoro] pre -> {PRE}", flush=True)
    # the post half re-embeds the tokens (StyleTTS2 decoder path) -> declare input_ids too
    onnx.utils.extract_model(str(FULL), str(POST), [MATMUL_OUT, "input_ids", "style", "speed"],
                             ["waveform"])
    print(f"[kokoro] post -> {POST}", flush=True)
    # FP32 encoder reference for the cos metric (input_ids reaches a Shape node inside)
    onnx.utils.extract_model(str(FULL), str(ENC_CPU), [LN_OUT, "input_ids"], [MATMUL_OUT])
    print(f"[kokoro] enc_cpu -> {ENC_CPU}", flush=True)


def phase_cpu(text: str) -> dict:
    import onnxruntime as ort

    ids = tokens_from_text(text)
    style = style_vec(int((ids[0] > 0).sum()))
    speed = np.asarray([1.0], dtype=np.float32)
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(FULL), providers=["CPUExecutionProvider"])
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    wav = sess.run(None, {"input_ids": ids, "style": style, "speed": speed})[0]
    gen_s = time.perf_counter() - t0
    out = ROOT / "bench" / "results" / "kokoro_tts_cpu.wav"
    write_wav(out, wav)
    res = {"mode": "cpu", "text": text, "wav": out.name, "samples": int(wav.reshape(-1).shape[0]),
           "duration_s": round(wav.reshape(-1).shape[0] / 24000.0, 2),
           "load_s": round(load_s, 1), "gen_s": round(gen_s, 2),
           "x_rt": round(gen_s / max(wav.reshape(-1).shape[0] / 24000.0, 1e-6), 2)}
    print(json.dumps(res, indent=1), flush=True)
    return res


def phase_npu(text: str) -> dict:
    import onnxruntime as ort

    if not (PRE.exists() and POST.exists()):
        raise SystemExit("run `split` first")
    if not HEF.exists():
        raise SystemExit(f"encoder HEF missing: {HEF}")
    import sys as _sys

    _sys.path.insert(0, str(ROOT / "bench"))
    import bench.bench_common as bc  # loads hailo AFTER onnxruntime: safe order

    from hailo_platform import FormatType

    ids = tokens_from_text(text)
    style = style_vec(int((ids[0] > 0).sum()))
    speed = np.asarray([1.0], dtype=np.float32)
    sess_pre = ort.InferenceSession(str(PRE), providers=["CPUExecutionProvider"])
    hidden = sess_pre.run(None, {"input_ids": ids, "style": style, "speed": speed})[0]
    print(f"[kokoro] pre out: {hidden.shape} {hidden.dtype}", flush=True)

    # FP32 CPU reference for the encoder block (the cos metric: INT8-NPU vs FP32-CPU)
    ref_enc = ort.InferenceSession(str(ENC_CPU), providers=["CPUExecutionProvider"])
    ref_out = ref_enc.run(None, {LN_OUT: hidden.astype(np.float32), "input_ids": ids})[0]
    ref_sess = ort.InferenceSession(str(POST), providers=["CPUExecutionProvider"])

    vd = bc.get_vdevice()
    m = vd.create_infer_model(str(HEF))
    for i in m.inputs:
        i.set_format_type(FormatType.FLOAT32)
    for o in m.outputs:
        o.set_format_type(FormatType.FLOAT32)
    cm = m.configure()
    bc.keep(m, cm)
    b = cm.create_bindings()
    for i in m.inputs:
        b.input(i.name).set_buffer(np.ascontiguousarray(
            hidden.reshape(i.shape).astype(np.float32)))
    npu_out = {}
    for o in m.outputs:
        buf = np.empty(o.shape, np.float32)
        b.output(o.name).set_buffer(buf)
        npu_out[o.name] = buf
    t0 = time.perf_counter()
    cm.run([b], 60000)
    enc_s = time.perf_counter() - t0
    raw = npu_out[next(iter(npu_out))]
    enc = raw.reshape(-1, SEQ, 512)[0]  # [128, 512] (HEF may pack channels; real shapes logged)
    wav = ref_sess.run(None, {MATMUL_OUT: enc[None, ...], "input_ids": ids,
                              "style": style, "speed": speed})[0]
    out = ROOT / "bench" / "results" / "kokoro_tts_npu.wav"
    write_wav(out, wav)
    # real cos: NPU encoder output vs FP32 CPU reference, flattened
    cos = float(np.dot(enc.reshape(-1), ref_out.reshape(-1)) / (
        np.linalg.norm(enc) * np.linalg.norm(ref_out) + 1e-9))
    res = {"mode": "npu", "text": text, "wav": out.name,
           "samples": int(wav.reshape(-1).shape[0]),
           "duration_s": round(wav.reshape(-1).shape[0] / 24000.0, 2),
           "encoder_s": round(enc_s, 3), "hef": HEF.name, "enc_cos_vs_cpu": round(cos, 4),
           "hef_io": {"input_shape": list(m.inputs[0].shape),
                      "output_shape": [list(o.shape) for o in m.outputs]}}
    print(json.dumps(res, indent=1), flush=True)
    return res


def phase_calib(n: int = 32, out: str = "kokoro_calib.npy") -> None:
    """E2: calibration set from REAL misaki sequences (pre-half outputs, [1,128,128])."""
    import onnxruntime as ort

    texts = [
        "The UGen300 runs this text-to-speech encoder directly on the neural module.",
        "Bonjour, ceci est une phrase de calibration pour le synthetiseur vocal.",
        "Neural processing units accelerate transformer inference on edge devices.",
        "Kokoro is a StyleTTS2-based model with an ALBERT phoneme encoder.",
        "Le chat noir dort sur le canape pres de la fenetre du salon.",
        "Speech synthesis pipelines split into phoneme, acoustic and vocoder stages.",
        "Quantization-aware calibration should match the real input distribution.",
        "Les embeddings de phonemes traversent douze couches d'attention partagees.",
        "Hailo dataflow compiler quantizes float models into INT8 for the NPU.",
        "A quick brown fox jumps over the lazy dog near the river bank.",
        "Les energies renouvelables transforment le paysage electrique europeen.",
        "Token embeddings are layer-normalized before the hidden mapping projection.",
        "Real-time factors below 0.1 mean nine times faster than live audio.",
        "Le silence entre les mots compte autant que les mots eux-memes.",
        "Duration and pitch predictors shape the prosody of every sentence.",
        "The decoder upscales acoustic features into raw waveform samples.",
        "Cette phrase sert uniquement a remplir le lot de calibration numero seize.",
        "Attention heads share one set of weights across every transformer layer.",
        "Micro-budget hardware needs models measured in single-digit megabytes.",
        "La synthese vocale embarquee doit rester rapide et comprehensible.",
        "Spectrogram frames are converted back to audio by inverse STFT.",
        "Un modele de 82 millions de parametres tient largement sur un accelerateur.",
        "Deterministic decoding helps compare two compilers on the same inputs.",
        "Chaque echantillon de calibration doit ressembler aux vraies entrees.",
        "The encoder projects one hundred twenty-eight tokens to hidden states.",
        "La precipitation de cet hiver depasse les moyennes des dix dernieres annees.",
        "On-chip non-maximum suppression saves host bandwidth on detections.",
        "Le vent du nord glace les rues deste la gare jusqu'au port.",
        "Weighted quaternion rotations describe the headset orientation.",
        "Ces trente phrases couvrent les distributions de phonemes courantes.",
        "Every calibration batch is written as float32 NHWC for the compiler.",
        "La fin de ce lot marque le nombre minimum d'echantillons requis.",
    ][:n]
    sess = ort.InferenceSession(str(PRE), providers=["CPUExecutionProvider"])
    rows = []
    for txt in texts:
        ids = tokens_from_text(txt)
        style = style_vec(int((ids[0] > 0).sum()))
        speed = np.asarray([1.0], dtype=np.float32)
        hidden = sess.run(None, {"input_ids": ids, "style": style, "speed": speed})[0]
        rows.append(hidden.astype(np.float32)[0])  # [128, 128] (seq, dim)
    arr = np.stack(rows)
    outp = ROOT / "custom_models" / "_downloads" / "kokoro_full" / out
    np.save(outp, arr)
    print(f"[kokoro] calib {arr.shape} {arr.dtype} -> {outp}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["split", "cpu", "npu", "calib"])
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--text", default="The UGen300 runs this text-to-speech encoder directly on the neural module.")
    a = ap.parse_args()
    if a.phase == "split":
        phase_split()
    elif a.phase == "calib":
        phase_calib(a.n)
    elif a.phase == "cpu":
        res = phase_cpu(a.text)
        sys.path.insert(0, str(ROOT / "bench"))
        import bench.bench_common as bc
        (ROOT / "bench" / "results" / "kokoro_tts.json").write_text(
            json.dumps({"cpu": res, "host": bc.host_info()}, indent=2), encoding="utf-8")
    else:
        res = phase_npu(a.text)
        p = ROOT / "bench" / "results" / "kokoro_tts.json"
        d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        d["npu"] = res
        p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    sys.path.insert(0, str(ROOT / "bench"))
    import bench.bench_common as bc  # after ORT work: safe hailo import order
    bc.exit_now()


if __name__ == "__main__":
    main()
