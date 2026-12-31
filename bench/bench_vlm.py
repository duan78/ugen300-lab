"""
bench_vlm.py - image prefill, time to first token and decode speed for one VLM .hef.

Usage: python bench_vlm.py <hef> [--repeat N] [--image path] [--optimize-memory]
--optimize-memory enables client-side tokenization (less memory used on the module); needed
by the largest models on some modules.
Without --image a real photo (zidane.jpg from the ultralytics assets) is used; the input
is resized to the frame shape the model expects. Results go to bench/results/vlm_<name>.json.
"""
import argparse
import time
from pathlib import Path

import bench_common as bc

parser = argparse.ArgumentParser()
parser.add_argument("hef")
parser.add_argument("--repeat", type=int, default=3)
parser.add_argument("--max-tokens", type=int, default=128)
parser.add_argument("--image", default=str(bc.AUDIO.parent / "assets" / "zidane.jpg"))
parser.add_argument("--optimize-memory", action="store_true")
args = parser.parse_args()
hef = str(Path(args.hef).resolve())
name = Path(hef).stem

QUESTIONS = {
    "caption": "Describe this image in detail.",
    "count": "How many people are in the image? Answer with one sentence.",
}

try:
    import cv2
    import numpy as np
    from hailo_platform.genai import VLM

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(args.image)

    t0 = time.perf_counter()
    vlm = VLM(bc.get_vdevice(), hef, optimize_memory_on_device=args.optimize_memory)
    bc.keep(vlm)
    load_s = time.perf_counter() - t0

    shape = vlm.input_frame_shape()
    h, w = int(shape[0]), int(shape[1])
    # cv2.imread returns BGR; VLMs expect RGB frames.
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    frame = np.ascontiguousarray(cv2.resize(img_rgb, (w, h)))

    cases = []
    for case, text in QUESTIONS.items():
        prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        n_in = len(vlm.tokenize(text))
        runs = []
        for _ in range(args.repeat):
            vlm.clear_context()
            t_start = time.perf_counter()
            t_first = None
            chunks = []
            with vlm.generate(prompt=prompt, frames=[frame], max_generated_tokens=args.max_tokens,
                              do_sample=False) as gen:
                for tok in gen:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunks.append(tok)
            t_end = time.perf_counter()
            n_out = len(chunks)
            decode_s = t_end - t_first
            runs.append({
                "text_tokens": n_in,
                "output_tokens": n_out,
                "ttft_s": t_first - t_start,
                "total_s": t_end - t_start,
                "decode_tok_s": (n_out - 1) / decode_s if n_out > 1 and decode_s > 0 else 0.0,
                "tok_s_end_to_end": n_out / (t_end - t_start),
                "answer": "".join(chunks).split("<|im_end|>")[0].strip(),
            })
        agg = {k: bc.summarize([r[k] for r in runs])["mean"] for k in runs[0] if k != "answer"}
        agg["runs"] = runs
        cases.append({"case": case, **agg})
        print(f"{name} [{case}] TTFT {agg['ttft_s'] * 1000:.0f} ms | decode {agg['decode_tok_s']:.1f} tok/s | "
              f"total {agg['total_s']:.2f} s ({agg['output_tokens']:.0f} tok)", flush=True)
        print(f"    answer: {runs[0]['answer'][:200]}", flush=True)

    bc.save(f"vlm_{name}", [{
        "model": name,
        "status": "ok",
        "size_mb": round(Path(hef).stat().st_size / 1e6, 1),
        "load_s": load_s,
        "frame_shape": [h, w, int(shape[2]) if len(shape) > 2 else 3],
        "max_generated_tokens": args.max_tokens,
        "cases": cases,
    }])
    bc.exit_now(0)
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    bc.fail("vlm", hef, e)
    bc.exit_now(1)
