"""
bench_llm.py - prefill speed, time to first token and decode speed for one LLM .hef.

Usage: python bench_llm.py <hef> [--repeat N]
For several prompt lengths the same prompt is run N times; each run clears the context
so the KV cache is cold. Token counts come from the model tokenizer and from the number
of streamed chunks. Results go to bench/results/llm_<name>.json.
"""
import argparse
import time
from pathlib import Path

import bench_common as bc

parser = argparse.ArgumentParser()
parser.add_argument("hef")
parser.add_argument("--repeat", type=int, default=3)
parser.add_argument("--max-tokens", type=int, default=256)
args = parser.parse_args()
hef = str(Path(args.hef).resolve())
name = Path(hef).stem

FILLER = (
    "The industrial monitoring system collects vibration, temperature and current data from "
    "every motor on the line. Each sample is timestamped and compared with a reference profile. "
    "When a deviation exceeds its threshold the operator receives an alert with the likely cause. "
)


def user_msg(text):
    # Llama's chat template expects "content" to be a plain string (the typed list
    # form makes HailoRT fail with HAILO_INTERNAL_FAILURE); the others take the list.
    content = text if "llama" in name.lower() else [{"type": "text", "text": text}]
    return [{"role": "user", "content": content}]


CASES = {
    "short": "List five renewable energy sources and explain one benefit of each.",
    "medium": "Summarise the following notes in five bullet points.\n\n" + FILLER * 6,
    "long": "Summarise the following notes in five bullet points.\n\n" + FILLER * 30,
}

try:
    from hailo_platform.genai import LLM

    t0 = time.perf_counter()
    llm = LLM(bc.get_vdevice(), hef)
    bc.keep(llm)
    load_s = time.perf_counter() - t0

    cases = []
    for case, prompt_text in CASES.items():
        prompt = user_msg(prompt_text)
        n_in = len(llm.tokenize(prompt_text))
        runs = []
        for _ in range(args.repeat):
            llm.clear_context()
            t_start = time.perf_counter()
            t_first = None
            chunks = []
            with llm.generate(prompt=prompt, max_generated_tokens=args.max_tokens,
                              do_sample=False) as gen:
                for tok in gen:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    chunks.append(tok)
            t_end = time.perf_counter()
            n_out = len(chunks)
            # The first chunk is produced by prefill; the others by decode.
            decode_s = t_end - t_first
            runs.append({
                "input_tokens": n_in,
                "output_tokens": n_out,
                "ttft_s": t_first - t_start,
                "prefill_tok_s": n_in / (t_first - t_start),
                "total_s": t_end - t_start,
                "decode_tok_s": (n_out - 1) / decode_s if n_out > 1 and decode_s > 0 else 0.0,
                "tok_s_end_to_end": n_out / (t_end - t_start),
            })
        agg = {k: bc.summarize([r[k] for r in runs])["mean"] for k in runs[0]}
        agg["runs"] = runs
        cases.append({"case": case, **agg})
        print(f"{name} [{case}] in={n_in} tok | prefill {agg['prefill_tok_s']:.0f} tok/s | "
              f"TTFT {agg['ttft_s'] * 1000:.0f} ms | decode {agg['decode_tok_s']:.1f} tok/s | "
              f"end-to-end {agg['tok_s_end_to_end']:.1f} tok/s ({agg['output_tokens']:.0f} tok)", flush=True)

    try:
        max_ctx = llm.max_context_capacity()
    except Exception:  # noqa: BLE001
        max_ctx = None
    bc.save(f"llm_{name}", [{
        "model": name,
        "status": "ok",
        "size_mb": round(Path(hef).stat().st_size / 1e6, 1),
        "load_s": load_s,
        "max_context": max_ctx,
        "max_generated_tokens": args.max_tokens,
        "cases": cases,
    }])
    bc.exit_now(0)
except Exception as e:  # noqa: BLE001
    import traceback
    traceback.print_exc()
    bc.fail("llm", hef, e)
    bc.exit_now(1)
