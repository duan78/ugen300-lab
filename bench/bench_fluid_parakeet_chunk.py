"""Benchmark Fluid Speech Pro (Parakeet TDT 0.6B v3, 6 HEFs) on ASUS UGen300."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "community" / "fluid_speech_pro"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODEL_DIR / "runtime"))

import bench.bench_common as bc  # noqa: E402
from hailo_platform import FormatType  # noqa: E402
import mel  # noqa: E402
import transcribe as tr  # noqa: E402


def norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9àâäéèêëîïôöùûüç']+", s.lower())


def wer(ref: str, hyp: str) -> float:
    r, h = norm_words(ref), norm_words(hyp)
    if not r:
        return 0.0
    dp = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(h) + 1):
            cur = dp[j]
            dp[j] = prev if r[i - 1] == h[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1] / len(r)


class PyHailoRTNet:
    """Drop-in pyhailort replacement for fluid_speech_pro's HailoNet."""

    def __init__(self, vd, hef_path: Path, info: dict):
        self.info = info
        self.in_names = [x["name"] for x in info["onnx_inputs"]]
        self.in_shapes = [x["shape"] for x in info["onnx_inputs"]]
        self.in_streams = [x["hn"] for x in info["inputs"]]
        self.out_names = [x["name"] for x in info["onnx_outputs"]]
        self.stream_by_out = {v: k for k, v in info["output_map"].items()}

        self.model = vd.create_infer_model(str(hef_path))
        for inp in self.model.inputs:
            inp.set_format_type(FormatType.FLOAT32)
        for out in self.model.outputs:
            out.set_format_type(FormatType.FLOAT32)
        self.cm = self.model.configure()
        bc.keep(self.model, self.cm)

        self.hw_in_shapes = {i.name: tuple(i.shape) for i in self.model.inputs}
        self.out_bufs = {o.name: np.empty(o.shape, dtype=np.float32) for o in self.model.outputs}
        self.bindings = self.cm.create_bindings(output_buffers=self.out_bufs)

    def __call__(self, **kwargs):
        for onnx_name, stream_name in zip(self.in_names, self.in_streams):
            arr = np.asarray(kwargs[onnx_name], dtype=np.float32)
            arr = np.ascontiguousarray(arr.reshape(self.hw_in_shapes[stream_name]))
            self.bindings.input(stream_name).set_buffer(arr)
        self.cm.run([self.bindings], 30000)
        outs = [self.out_bufs[self.stream_by_out[n]].copy() for n in self.out_names]
        return outs[0] if len(outs) == 1 else tuple(outs)

    def close(self):
        pass


CHUNK_DIV = int(__import__("os").environ.get("CHUNK_DIV", "1"))


def main():
    from tokenizers import Tokenizer

    vd = bc.get_vdevice()
    bc.keep(vd)
    try:
        meta = json.loads((MODEL_DIR / "parakeet.json").read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(MODEL_DIR / meta["tokenizer"]))
        fb = mel.load_filterbank(MODEL_DIR / meta["mel_filters"])

        t_load0 = time.perf_counter()
        front = PyHailoRTNet(vd, MODEL_DIR / meta["front"]["hef"], tr._info(meta["front"]))
        cleaner = PyHailoRTNet(vd, MODEL_DIR / meta["cleaner"]["hef"], tr._info(meta["cleaner"]))
        blocks = [PyHailoRTNet(vd, MODEL_DIR / b["hef"], tr._info(b)) for b in meta["blocks"]]
        dec_net = PyHailoRTNet(vd, MODEL_DIR / meta["decoder"]["hef"], tr._info(meta["decoder"]))
        load_s = time.perf_counter() - t_load0

        E = np.fromfile(MODEL_DIR / meta["embed"], "<f4")
        D = dec_net.in_shapes[dec_net.in_names.index("emb")][-1]
        decoder = tr.ChipDecoder(dec_net, E.reshape(-1, D), meta["durations"], meta["max_symbols"])
        T = front.in_shapes[front.in_names.index("feats_t")][2]
        S = cleaner.in_shapes[0][1]

        def transcribe_wav(wav: np.ndarray) -> tuple[str, dict]:
            tm = {"mel": 0.0, "encoder": 0.0, "decoder": 0.0}
            texts, windows, calls0 = [], 0, decoder.calls
            for s0, s1, silent in tr.plan_chunks(wav, max(1, T * tr.HOP // CHUNK_DIV)):
                if silent:
                    continue
                windows += 1
                t0 = time.perf_counter()
                f = mel.features(wav[s0:s1], fb)
                n = f.shape[0]
                ft = np.zeros((1, 1, T, f.shape[1]), np.float32)
                ft[0, 0, :n] = f
                n1 = tr.sub_len(n)
                n2 = tr.sub_len(n1)
                n3 = tr.sub_len(n2)
                m1 = (np.arange(T // 2) < n1).astype(np.float32).reshape(1, 1, -1, 1)
                m2 = (np.arange(T // 4) < n2).astype(np.float32).reshape(1, 1, -1, 1)
                fm = (np.arange(S) < n3).astype(np.float32)
                t1 = time.perf_counter()
                x = front(feats_t=ft, m1=m1, m2=m2)
                x = cleaner(x=x, cleaner_mask=np.broadcast_to(fm.reshape(1, S, 1), (1, S, x.shape[-1])))
                km = np.broadcast_to(np.tile(fm, 8).reshape(1, 1, -1), (1, S, 8 * S))
                for net in blocks:
                    x = net(x=x, frame_mask=fm.reshape(1, S, 1), key_mask=km)
                t2 = time.perf_counter()
                tm["mel"] += t1 - t0
                tm["encoder"] += t2 - t1
                enc = np.asarray(x, np.float32).reshape(S, -1)
                ids = decoder.decode(enc, n3)
                tm["decoder"] += time.perf_counter() - t2
                txt = tok.decode(ids).strip()
                if txt:
                    texts.append(txt)
            tm = {k: round(v * 1000.0, 1) for k, v in tm.items()}
            tm["windows"] = windows
            tm["decoder_calls"] = decoder.calls - calls0
            return " ".join(texts), tm

        # Warmup on en_5s
        w0 = tr.read_wav(ROOT / "bench" / "audio" / "en_5s.wav")
        transcribe_wav(w0)

        clips = ["en_5s", "en_30s", "en_60s", "fr_5s", "fr_30s", "fr_60s"]
        rows = []
        for cid in clips:
            wav_p = ROOT / "bench" / "audio" / f"{cid}.wav"
            ref_txt = (ROOT / "bench" / "audio" / f"{cid}.txt").read_text(encoding="utf-8").strip()
            wav = tr.read_wav(wav_p)
            dur = len(wav) / tr.SR
            ts = time.perf_counter()
            hyp, tm = transcribe_wav(wav)
            tot = time.perf_counter() - ts
            w = wer(ref_txt, hyp)
            rows.append({
                "audio": cid,
                "language": cid[:2],
                "duration_s": round(dur, 2),
                "process_s": round(tot, 3),
                "speed_x_realtime": round(dur / tot, 2),
                "wer": round(w, 4),
                "timings_ms": tm,
                "transcript": hyp,
            })
            print(f"[parakeet] {cid}: {dur:.2f}s -> {tot:.3f}s ({dur/tot:.2f}x RT) | WER={w*100:.1f}% | {hyp[:90]}", flush=True)

        out = {
            "model": "ademasi/fluid-speech-pro-hailo10h (Parakeet TDT 0.6B v3, 6 HEFs)",
            "total_hef_mb": round(sum(p.stat().st_size for p in (MODEL_DIR / "nets").glob("*.hef")) / 1e6, 2),
            "load_s": round(load_s, 2),
            "results": rows,
        }
        (ROOT / "bench" / "results" / f"stt_fluid_parakeet_tdt_c{CHUNK_DIV}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    finally:
        bc.exit_now(0)


if __name__ == "__main__":
    main()
