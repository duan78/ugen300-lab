"""bench_parakeet_tdt_interleave.py - is the Parakeet TDT decoder USB-overhead-bound? (perf 2027-01-02)

S3 left en_60s at 12.7x vs the 13x DoD; the noted lever was "batching the TDT decoder calls".
The decoder is a stateful LSTM at ONE call per emitted token (batch=1 HEF), so the only real
lever is INTERLEAVING two windows' state chains to hide the per-call fixed cost. This bench
measures, on synthetic encoder outputs:
  seq_1  : one full decode()                                (baseline, ~283 ms / 10 s window)
  seq_2  : two full decode() in sequence                    (2x work)
  inter  : the two decode loops INTERLEAVED step-by-step    (2x work, alternating chains)
If inter ~= seq_2, the per-call cost is NPU compute (nothing to hide -> S3 ceiling confirmed);
if inter < seq_2, the fixed cost is real and worth porting into the pipeline runtime.

A copy of ChipDecoder.decode as an explicit two-chain step machine lives HERE (bench-only);
models/community/fluid_speech_pro/runtime is untouched.

Usage: python bench/bench_parakeet_tdt_interleave.py
Output: bench/results/parakeet_tdt_interleave.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
import bench.bench_common as bc  # noqa: E402

MODEL_DIR = ROOT / "models" / "community" / "fluid_speech_pro"
MAX_TOKENS = 384


def main() -> None:
    from bench.bench_fluid_parakeet_chunk import PyHailoRTNet

    sys.path.insert(0, str(MODEL_DIR / "runtime"))
    import transcribe as tr  # fluid runtime

    meta = json.loads((MODEL_DIR / "parakeet.json").read_text(encoding="utf-8"))
    vd = bc.get_vdevice()
    dec_net = PyHailoRTNet(vd, MODEL_DIR / meta["decoder"]["hef"], tr._info(meta["decoder"]))
    E = np.fromfile(MODEL_DIR / meta["embed"], "<f4")
    D = dec_net.in_shapes[dec_net.in_names.index("emb")][-1]
    decoder = tr.ChipDecoder(dec_net, E.reshape(-1, D), meta["durations"], meta["max_symbols"])
    V = len(E) // D
    W = decoder.W

    # synthetic encoder outputs for two 10 s windows (500 frames @ 80 ms)
    rng = np.random.default_rng(0)
    enc_a = rng.standard_normal((500, D)).astype(np.float32) * 0.5
    enc_b = rng.standard_normal((500, D)).astype(np.float32) * 0.5

    def pad(enc):
        return np.concatenate([enc, np.zeros((W, D), np.float32)])

    def chain_init():
        return (np.zeros(D, np.float32), [np.zeros(D, np.float32)] * 4)

    def full_decode(enc, nv):
        t0 = time.perf_counter()
        toks = decoder.decode(enc, nv)
        return toks, time.perf_counter() - t0

    # baselines
    toks_a, dt_a = full_decode(enc_a, 500)
    toks_b, dt_b = full_decode(enc_b, 500)
    seq_1 = dt_a
    seq_2 = dt_a + dt_b
    calls_seq2 = decoder.calls

    # interleaved two-chain step machine (copy of the ChipDecoder logic)
    pa, pb = pad(enc_a), pad(enc_b)
    chains = []
    for p in (pa, pb):
        emb, st = np.zeros(D, np.float32), [np.zeros(D, np.float32)] * 4
        st_out, lt, ld = decoder.call(emb, st, p[:W])
        chains.append({"p": p, "emb": emb, "st": st, "st_out": st_out, "lt": lt, "ld": ld,
                       "t": 0, "t0": 0, "sym": 0, "toks": []})
    t0 = time.perf_counter()
    active = len(chains)
    while active:
        active = 0
        for ch in chains:
            t, nv = ch["t"], 500
            if t >= nv or len(ch["toks"]) >= MAX_TOKENS:
                continue
            active += 1
            if t >= ch["t0"] + W:
                ch["t0"] = t
                ch["st_out"], ch["lt"], ch["ld"] = decoder.call(ch["emb"], ch["st"], ch["p"][ch["t0"]: ch["t0"] + W])
            k, d = int(np.argmax(ch["lt"][t - ch["t0"]])), decoder.durations[int(np.argmax(ch["ld"][t - ch["t0"]]))]
            if k == decoder.blank:
                ch["t"] = t + max(d, 1)
                ch["sym"] = 0
                continue
            ch["toks"].append(k)
            if d == 0:
                ch["sym"] += 1
                if ch["sym"] >= decoder.max_symbols:
                    ch["t"], ch["sym"] = t + 1, 0
            else:
                ch["t"], ch["sym"] = t + d, 0
            ch["emb"], ch["st"] = decoder.E[k], ch["st_out"]
    dt_inter = time.perf_counter() - t0
    calls_inter = decoder.calls - calls_seq2

    same_tokens = (toks_a == chains[0]["toks"]) and (toks_b == chains[1]["toks"])
    out = {
        "status": "ok",
        "hailo_rt": "5.5.0",
        "seq_1_s": round(seq_1, 3),
        "seq_2_s": round(seq_2, 3),
        "inter_2_s": round(dt_inter, 3),
        "calls_seq_2": calls_seq2,
        "calls_inter": calls_inter,
        "same_tokens_vs_sequential": bool(same_tokens),
        "overhead_share_pct": round(100.0 * (seq_2 - dt_inter) / seq_2, 1),
        "verdict": ("compute-bound: nothing to hide, S3 ceiling confirmed"
                    if (seq_2 - dt_inter) / seq_2 < 0.10 else
                    "per-call fixed cost is real: worth porting the interleave into the runtime"),
    }
    (ROOT / "bench" / "results" / "parakeet_tdt_interleave.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    bc.exit_now()


if __name__ == "__main__":
    main()
