"""predict.py - performance predictor fitted on the UGen300 measurements (AMELIORATIONS §0).

Laws fitted from bench/results/*.json (re-fit on every run, nothing hard-coded):
  * LLM/VLM decode:   tok/s ~= BW_eff / hef_size   -> BW_eff (GB/s) = median(tok/s x size)
  * Vision sync latency: lat_ms ~= a + b * input_MB(UINT8) + c * GOPS   (least squares on the
    Zoo models measured on the module, GOPS from the Zoo docs)
Usage:
  python bench/predict.py                        # fit + report (bench/results/predict_model.json)
  python bench/predict.py --llm-size-mb 4000     # predicted decode tok/s for a 4 GB .hef
  python bench/predict.py --input 640x640x3 --gops 8.7
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "bench" / "results"


def fit_llm():
    pts = []
    for p in list(RES.glob("llm_*.json")) + list(RES.glob("vlm_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        d = d[0] if isinstance(d, list) else d
        if d.get("status") != "ok":
            continue
        c = d["cases"][0]
        pts.append((d["model"], d["size_mb"], c["decode_tok_s"]))
    bw = np.array([s * t / 1000 for _, s, t in pts])  # GB/s
    BW = float(np.median(bw))
    pred = np.array([BW * 1000 / s for _, s, _ in pts])
    meas = np.array([t for _, _, t in pts])
    mape = float(np.mean(np.abs(pred - meas) / meas) * 100)
    return {"bw_eff_gb_s": round(BW, 2), "bw_min": round(float(bw.min()), 2), "bw_max": round(float(bw.max()), 2),
            "mape_pct": round(mape, 1), "points": [{"model": m, "size_mb": s, "tok_s": round(t, 2),
                                                    "pred": round(BW * 1000 / s, 2)} for m, s, t in pts]}


def fit_vision():
    zm = json.loads((ROOT / "bench" / "zoo_catalog_hailo10h_metrics.json").read_text(encoding="utf-8"))
    X, y, names = [], [], []
    for p in RES.glob("vision_*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        r = d[0] if isinstance(d, list) else d
        stem = p.stem.removeprefix("vision_")
        meta = zm.get(stem)
        if r.get("status") != "ok" or not meta or not isinstance(meta.get("OPS (G)"), (int, float)):
            continue
        if not isinstance(r["input_shape"], list) or r.get("extra_inputs"):
            continue
        in_mb = float(np.prod(r["input_shape"])) / 1e6
        X.append([1.0, in_mb, meta["OPS (G)"]])
        y.append(r["latency_ms"]["mean"])
        names.append(stem)
    X, y = np.array(X), np.array(y)
    # log-log fit: lat = k * in_MB^p * GOPS^q (latencies span 1-600 ms, a linear fit is dominated by outliers)
    L = np.column_stack([np.ones(len(y)), np.log(X[:, 1]), np.log(np.maximum(X[:, 2], 1e-3))])
    coef, *_ = np.linalg.lstsq(L, np.log(y), rcond=None)
    pred = np.exp(L @ coef)
    ly, lp = np.log(y), L @ coef
    r2_log = 1 - float(((ly - lp) ** 2).sum()) / float(((ly - ly.mean()) ** 2).sum())
    return {"n": len(y), "k_ms": round(float(np.exp(coef[0])), 3), "p_input_MB": round(float(coef[1]), 3),
            "q_GOPS": round(float(coef[2]), 3), "r2_log": round(r2_log, 3),
            "median_rel_err_pct": round(float(np.median(np.abs(pred - y) / y) * 100), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-size-mb", type=float)
    ap.add_argument("--input")
    ap.add_argument("--gops", type=float)
    a = ap.parse_args()
    llm, vis = fit_llm(), fit_vision()
    model = {"llm_decode": llm, "vision_sync_latency": vis}
    (RES / "predict_model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"[predict] LLM/VLM decode: tok/s = {llm['bw_eff_gb_s']} GB/s / size  (range {llm['bw_min']}-{llm['bw_max']}, MAPE {llm['mape_pct']}%, n={len(llm['points'])})")
    print(f"[predict] vision: lat_ms = {vis['k_ms']} * input_MB^{vis['p_input_MB']} * GOPS^{vis['q_GOPS']}  (R2 log={vis['r2_log']}, median rel. err {vis['median_rel_err_pct']}%, n={vis['n']})")
    if a.llm_size_mb:
        print(f"  -> {a.llm_size_mb:.0f} MB .hef: ~{llm['bw_eff_gb_s'] * 1000 / a.llm_size_mb:.2f} tok/s")
    if a.input and a.gops is not None:
        mb = float(np.prod([int(v) for v in a.input.split('x')])) / 1e6
        print(f"  -> {a.input}, {a.gops} GOPS: ~{vis['k_ms'] * mb ** vis['p_input_MB'] * max(a.gops, 1e-3) ** vis['q_GOPS']:.1f} ms sync")


if __name__ == "__main__":
    main()
