"""bench_vlm_cache.py - N3: same image, several questions, without re-encoding it.

The Python binding exposes no VLM::generate_from_embeddings() (C++ only) and no way to
extract the encoder output, so the image "embedding cache" is the live VLM context: the
first analyse encodes the frame, follow-ups on the same image run on the hot image KV.
Measures per-question TTFT (reused vs forced re-encode) and checks the follow-up answers
are still grounded in the image (image-specific questions).
Writes bench/results/vlm_embeddings_cache.json.
Usage: python bench/bench_vlm_cache.py [--hef models/genai/Qwen3-VL-2B-Instruct.hef]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402

IMG = ROOT / "bench" / "assets" / "zidane.jpg"
RES = ROOT / "bench" / "results"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", default=str(ROOT / "models" / "genai" / "Qwen3-VL-2B-Instruct.hef"))
    a = ap.parse_args()

    from PIL import Image
    from ugen300.llm import VLMEngine

    img = Image.open(IMG).convert("RGB")
    img_b = Image.fromarray(np.ascontiguousarray(np.array(img)[:, ::-1]))  # different bytes
    t0 = time.perf_counter()
    eng = VLMEngine(a.hef)
    load_s = time.perf_counter() - t0
    print(f"[n3] {eng.model_name} loaded in {load_s:.1f}s frame={eng.frame_shape}", flush=True)

    qs = ["Describe the image in one sentence.",
          "How many people are in the image? Answer with a number.",
          "What is the man on the left wearing on his head?",
          "What text is visible on the man's shirt?",
          "Is this an indoor or outdoor scene? One word."]
    rows = []
    # 1) the five questions on the same image, hot path
    for i, q in enumerate(qs):
        r = eng.analyze(img, q, max_tokens=48, temperature=0.0)
        rows.append({"step": f"hot#{i + 1}", "question": q, **{k: r[k] for k in ("answer", "ttft_ms", "total_ms", "output_tokens", "reused_image_kv", "hot_turn") if k in r}})
        print(f"[n3] {rows[-1]}", flush=True)
    # 2) the same questions, forced re-encode each time (reference latency + answers)
    ref = []
    for i, q in enumerate(qs):
        r = eng.analyze(img, q, max_tokens=48, temperature=0.0, reuse_hot=False)
        ref.append({"step": f"ref#{i + 1}", "question": q, **{k: r[k] for k in ("answer", "ttft_ms", "total_ms", "output_tokens")}})
        print(f"[n3] {ref[-1]}", flush=True)
    # 3) a different image must NOT reuse: flipped image -> re-encoded
    r = eng.analyze(img_b, qs[0], max_tokens=48, temperature=0.0)
    flip = {"step": "flipped", **{k: r[k] for k in ("answer", "ttft_ms", "reused_image_kv")}}
    # 4) text-only follow-up endpoint path (no image in the request at all)
    tf = time.perf_counter()
    r = eng.ask_followup("Answer with one word: what sport is this?", max_tokens=16, temperature=0.0)
    follow = {"answer": r["answer"], "ttft_ms": r["ttft_ms"], "total_ms": r["total_ms"]}

    enc_ttft = [x["ttft_ms"] for x in ref]
    hot_ttft = [x["ttft_ms"] for x in rows[1:]]
    out = {"model": eng.model_name, "load_s": round(load_s, 1), "frame_shape": list(eng.frame_shape),
           "hot": rows, "reencode_ref": ref, "flipped_image": flip, "text_only_followup": follow,
           "summary": {
               "reencode_ttft_ms_mean": round(float(np.mean(enc_ttft)), 1),
               "hot_ttft_ms_mean": round(float(np.mean(hot_ttft)), 1),
               "ttft_gain_pct": round((1 - float(np.mean(hot_ttft)) / float(np.mean(enc_ttft))) * 100.0, 1),
               "first_hot_reused": bool(rows[1]["reused_image_kv"]),
               "flipped_reencoded": not bool(flip["reused_image_kv"]),
           }}
    print(json.dumps(out["summary"], indent=1), flush=True)
    (RES / "vlm_embeddings_cache.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    bc.exit_now()


if __name__ == "__main__":
    main()
