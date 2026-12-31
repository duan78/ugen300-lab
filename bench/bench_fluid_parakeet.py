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
    # canonical shared convention (bench_common): NFKD accent fold, lowercase
    return bc.normalize_text(s).split()


def wer(ref: str, hyp: str) -> float:
    # canonical shared WER (bench_common) so WERs are comparable across scripts
    return bc.wer(ref, hyp)


class PyHailoRTNet:
    """Drop-in pyhailort replacement for fluid_speech_pro's HailoNet.

    native=True (default, S3): keep the HEFs' compiled quantized I/O (int16/uint8 with
    scale/zp) and quantize/dequantize on the host — the float32-forced mode makes HailoRT
    insert conversion layers and moves 4x the bytes over the USB link.
    """

    _DTYPE = {"UINT8": np.uint8, "INT8": np.int8, "INT16": np.int16, "UINT16": np.uint16,
              "FLOAT32": np.float32}

    def __init__(self, vd, hef_path: Path, info: dict, native: bool = True):
        self.info = info
        self.in_names = [x["name"] for x in info["onnx_inputs"]]
        self.in_shapes = [x["shape"] for x in info["onnx_inputs"]]
        self.in_streams = [x["hn"] for x in info["inputs"]]
        self.out_names = [x["name"] for x in info["onnx_outputs"]]
        self.stream_by_out = {v: k for k, v in info["output_map"].items()}

        self.model = vd.create_infer_model(str(hef_path))
        # per-stream native dtype: NEVER assume one dtype for the whole net — a wrong-size
        # or wrong-typed buffer on an integer stream crashes the USB link (seen 2026-12-31)
        self.native = native
        self.in_qp = {}
        self.out_qp = {}
        if self.native:
            for i in self.model.inputs:
                fmt = str(i.format.type).split(".")[-1]
                dt = self._DTYPE.get(fmt)
                if dt is None or not issubclass(dt, np.integer):
                    self.in_qp[i.name] = None  # float32-native stream: pass through
                else:
                    self.in_qp[i.name] = (float(i.quant_infos[0].qp_scale) if len(i.quant_infos) else 1.0,
                                          float(i.quant_infos[0].qp_zp) if len(i.quant_infos) else 0.0, dt)
            for o in self.model.outputs:
                fmt = str(o.format.type).split(".")[-1]
                dt = self._DTYPE.get(fmt)
                if dt is None or not issubclass(dt, np.integer):
                    self.out_qp[o.name] = None
                else:
                    self.out_qp[o.name] = (float(o.quant_infos[0].qp_scale) if len(o.quant_infos) else 1.0,
                                           float(o.quant_infos[0].qp_zp) if len(o.quant_infos) else 0.0, dt)
            if any(q is None for q in self.in_qp.values()) or any(q is None for q in self.out_qp.values()):
                # mixed float/integer I/O: forcing float32 on ALL streams is the only way the
                # runtime type-checks cleanly (set_format_type must be uniform in practice)
                self.native = False
        if not self.native:
            for inp in self.model.inputs:
                inp.set_format_type(FormatType.FLOAT32)
            for out in self.model.outputs:
                out.set_format_type(FormatType.FLOAT32)
        self.cm = self.model.configure()
        bc.keep(self.model, self.cm)

        self.hw_in_shapes = {i.name: tuple(i.shape) for i in self.model.inputs}
        if self.native:
            self.out_bufs = {o.name: np.empty(o.shape, dtype=self.out_qp[o.name][2])
                             for o in self.model.outputs}
        else:
            self.out_bufs = {o.name: np.empty(o.shape, dtype=np.float32) for o in self.model.outputs}
        self.bindings = self.cm.create_bindings(output_buffers=self.out_bufs)

    def __call__(self, **kwargs):
        for onnx_name, stream_name in zip(self.in_names, self.in_streams):
            arr = np.asarray(kwargs[onnx_name], dtype=np.float32)
            arr = np.ascontiguousarray(arr.reshape(self.hw_in_shapes[stream_name]))
            qp = self.in_qp.get(stream_name)
            if qp is not None:
                scale, zp, dt = qp
                info = np.iinfo(dt)
                q = np.clip(np.round(arr / scale + zp), info.min, info.max)
                arr = np.ascontiguousarray(q.astype(dt))
            self.bindings.input(stream_name).set_buffer(arr)
        self.cm.run([self.bindings], 30000)
        outs = []
        for n in self.out_names:
            buf = self.out_bufs[self.stream_by_out[n]]
            qp = self.out_qp.get(self.stream_by_out[n])
            if qp is not None:
                scale, zp, _dt = qp
                buf = (buf.astype(np.float32) - zp) * scale
            outs.append(np.asarray(buf, dtype=np.float32).copy())
        return outs[0] if len(outs) == 1 else tuple(outs)

    def close(self):
        pass


def main():
    import argparse
    from tokenizers import Tokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", action="store_true",
                    help="force float32 I/O (the pre-S3 behaviour) instead of native quantized I/O")
    ap.add_argument("--pipeline", action="store_true",
                    help="cross-window encoder/decoder pipeline (helper thread)")
    ap.add_argument("--out", default="stt_fluid_parakeet_native.json",
                    help="result JSON name under bench/results (baseline kept in stt_fluid_parakeet_tdt.json)")
    a = ap.parse_args()
    native = not a.fp32
    pipeline = a.pipeline

    vd = bc.get_vdevice()
    bc.keep(vd)
    try:
        meta = json.loads((MODEL_DIR / "parakeet.json").read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(MODEL_DIR / meta["tokenizer"]))
        fb = mel.load_filterbank(MODEL_DIR / meta["mel_filters"])

        t_load0 = time.perf_counter()
        front = PyHailoRTNet(vd, MODEL_DIR / meta["front"]["hef"], tr._info(meta["front"]), native=native)
        cleaner = PyHailoRTNet(vd, MODEL_DIR / meta["cleaner"]["hef"], tr._info(meta["cleaner"]), native=native)
        blocks = [PyHailoRTNet(vd, MODEL_DIR / b["hef"], tr._info(b), native=native) for b in meta["blocks"]]
        dec_net = PyHailoRTNet(vd, MODEL_DIR / meta["decoder"]["hef"], tr._info(meta["decoder"]), native=native)
        load_s = time.perf_counter() - t_load0

        E = np.fromfile(MODEL_DIR / meta["embed"], "<f4")
        D = dec_net.in_shapes[dec_net.in_names.index("emb")][-1]
        decoder = tr.ChipDecoder(dec_net, E.reshape(-1, D), meta["durations"], meta["max_symbols"])
        T = front.in_shapes[front.in_names.index("feats_t")][2]
        S = cleaner.in_shapes[0][1]

        def encode_one(wav: np.ndarray, s0: int, s1: int):
            """mel features + masks + front -> cleaner -> 3 enc blocks (the NPU chain)."""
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
            x = front(feats_t=ft, m1=m1, m2=m2)
            x = cleaner(x=x, cleaner_mask=np.broadcast_to(fm.reshape(1, S, 1), (1, S, x.shape[-1])))
            km = np.broadcast_to(np.tile(fm, 8).reshape(1, 1, -1), (1, S, 8 * S))
            for net in blocks:
                x = net(x=x, frame_mask=fm.reshape(1, S, 1), key_mask=km)
            return np.asarray(x, np.float32).reshape(S, -1), n3

        def transcribe_wav(wav: np.ndarray) -> tuple[str, dict]:
            tm = {"mel": 0.0, "encoder": 0.0, "decoder": 0.0}
            texts, windows, calls0 = [], 0, decoder.calls
            chunks = [(s0, s1) for s0, s1, silent in tr.plan_chunks(wav, T * tr.HOP) if not silent]
            windows = len(chunks)
            if pipeline:
                # cross-window pipeline: the encoder chain of window k+1 runs in a helper
                # thread while the TDT decoder consumes window k (the scheduler interleaves
                # the two configured nets on the module)
                import queue as _q
                import threading as _th

                out_q: "_q.Queue" = _q.Queue(maxsize=3)
                stop = object()

                def producer():
                    try:
                        for s0, s1 in chunks:
                            t0 = time.perf_counter()
                            item = encode_one(wav, s0, s1)
                            t1 = time.perf_counter()
                            out_q.put((item, t1 - t0, t0))
                        out_q.put((stop, 0.0, 0.0))
                    except BaseException as e:  # noqa: BLE001
                        out_q.put((e, 0.0, 0.0))

                th = _th.Thread(target=producer, daemon=True)
                th.start()
                while True:
                    item, enc_s, t_start = out_q.get()
                    if item is stop:
                        break
                    if isinstance(item, BaseException):
                        raise item
                    (enc, n3), _, _ = item, enc_s, t_start
                    tm["encoder"] += enc_s
                    t2 = time.perf_counter()
                    ids = decoder.decode(enc, n3)
                    tm["decoder"] += time.perf_counter() - t2
                    txt = tok.decode(ids).strip()
                    if txt:
                        texts.append(txt)
            else:
                for s0, s1 in chunks:
                    t0 = time.perf_counter()
                    (enc, n3) = encode_one(wav, s0, s1)
                    t2 = time.perf_counter()
                    tm["mel"] += 0.0
                    tm["encoder"] += t2 - t0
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
            "io_mode": "native-quantized" if native else "float32-forced",
            "pipeline": pipeline,
            "total_hef_mb": round(sum(p.stat().st_size for p in (MODEL_DIR / "nets").glob("*.hef")) / 1e6, 2),
            "load_s": round(load_s, 2),
            "results": rows,
        }
        (ROOT / "bench" / "results" / a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    except BaseException:
        import traceback
        traceback.print_exc()   # exit_now() os._exits in the finally and would mask this
        raise
    finally:
        bc.exit_now()


if __name__ == "__main__":
    main()
