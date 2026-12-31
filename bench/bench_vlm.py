"""
bench_vlm.py - image prefill, time to first token and decode speed for one VLM .hef.

Usage: python bench_vlm.py <hef> [--repeat N] [--image path] [--optimize-memory] [--isolated]
--optimize-memory enables client-side tokenization (less memory used on the module); needed
by the largest models on some modules.
Without --image a real photo (zidane.jpg from the ultralytics assets) is used; the input
is resized to the frame shape the model expects. Results go to bench/results/vlm_<name>.json.

--isolated : run the whole bench in a child process (watchdog.run_isolated),
so a USB drop kills only the child and the run is retried instead of losing
the whole session. Default: run in-process (historical behaviour).
"""
import argparse
import time
from pathlib import Path

import bench_common as bc

QUESTIONS = {
    "caption": "Describe this image in detail.",
    "count": "How many people are in the image? Answer with one sentence.",
}


def bench_vlm_run(hef: str, repeat: int = 3, max_tokens: int = 128,
                  image: str | None = None, optimize_memory: bool = False) -> dict:
    """Run one VLM bench and return the result row (no save, no exit).

    Isolated-friendly: safe to call from a child process (watchdog).
    """
    import cv2
    import numpy as np
    from hailo_platform.genai import VLM

    if image is None:
        image = str(bc.AUDIO.parent / "assets" / "zidane.jpg")
    hef = str(Path(hef).resolve())
    name = Path(hef).stem

    img = cv2.imread(image)
    if img is None:
        raise FileNotFoundError(image)

    t0 = time.perf_counter()
    vlm = VLM(bc.get_vdevice(), hef, optimize_memory_on_device=optimize_memory)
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
        for _ in range(repeat):
            vlm.clear_context()
            t_start = time.perf_counter()
            t_first = None
            chunks = []
            with vlm.generate(prompt=prompt, frames=[frame], max_generated_tokens=max_tokens,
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
                "answer": "".join(chunks).split("< |im_end|>")[0].strip(),
            })
        agg = {k: bc.summarize([r[k] for r in runs])["mean"] for k in runs[0] if k != "answer"}
        agg["runs"] = runs
        cases.append({"case": case, **agg})
        print(f"{name} [{case}] TTFT {agg['ttft_s'] * 1000:.0f} ms | decode {agg['decode_tok_s']:.1f} tok/s | "
              f"total {agg['total_s']:.2f} s ({agg['output_tokens']:.0f} tok)", flush=True)
        print(f"    answer: {runs[0]['answer'][:200]}", flush=True)

    return {
        "model": name,
        "status": "ok",
        "size_mb": round(Path(hef).stat().st_size / 1e6, 1),
        "load_s": load_s,
        "frame_shape": [h, w, int(shape[2]) if len(shape) > 2 else 3],
        "max_generated_tokens": max_tokens,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("hef")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--image", default=None)
    parser.add_argument("--optimize-memory", action="store_true")
    parser.add_argument("--isolated", action="store_true",
                        help="run the bench in an isolated child process (watchdog)")
    parser.add_argument("--timeout", type=float, default=600.0,
                        help="child timeout in seconds (isolated mode)")
    parser.add_argument("--retries", type=int, default=2,
                        help="child retries on USB drop (isolated mode)")
    args = parser.parse_args()

    try:
        if args.isolated:
            from watchdog import run_isolated
            row = run_isolated(bench_vlm_run,
                               (args.hef, args.repeat, args.max_tokens, args.image,
                                args.optimize_memory),
                               timeout_s=args.timeout, max_retries=args.retries,
                               label=f"vlm-{Path(args.hef).stem}")
        else:
            row = bench_vlm_run(args.hef, args.repeat, args.max_tokens, args.image,
                                args.optimize_memory)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        bc.fail("vlm", args.hef, e)
        bc.exit_now(1)

    bc.save(f"vlm_{row['model']}", [row])
    bc.exit_now(0)


if __name__ == "__main__":
    main()
