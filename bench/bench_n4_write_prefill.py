"""bench_n4_write_prefill.py - N4: is LLMGenerator::write() a native incremental prefill?

Source facts (HailoRT 5.5.0, bindings/python/src/llm_api.cpp L80-90, llm.hpp L298-345):
the Python wrapper does create_generator() -> write(prompt) -> generate() inside ONE call,
and the generator dies with that call ("inputs written are discarded if the generator is
destructed before generate()"). So the only native incremental path is the LLM context
persisting across generate() calls until clear_context() — the workaround LLMEngine uses.

This bench measures it on the module (greedy, Llama3.2-1B):
  A. call latency: time for llm.generate(prompt) to RETURN vs prompt length — shows the
     prefill is NOT executed in write()/generate() synchronously but in the completion.
  B. turn 2 on the persisted context (tail only) vs the full replay after clear_context():
     TTFT + answer identity.
Writes bench/results/n4_write_prefill.json.
Usage: python bench/bench_n4_write_prefill.py [--hef models/genai/Llama3.2-1B-Instruct.hef]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bench.bench_common as bc  # noqa: E402


def tpl(user: str) -> str:
    return ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "You are a concise assistant.<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n")


TAIL = ("<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        "Now summarise your answer in one short sentence.<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n")


def run(llm, prompt: str, max_tokens: int):
    t0 = time.perf_counter()
    gen = llm.generate(prompt=prompt, max_generated_tokens=max_tokens, do_sample=False)
    t_call = (time.perf_counter() - t0) * 1e3
    t_first, chunks = None, []
    with gen as g:
        for c in g:
            if t_first is None:
                t_first = (time.perf_counter() - t0) * 1e3
            chunks.append(c)
    text = "".join(chunks).replace("<|eot_id|>", "")
    return {"call_ms": round(t_call, 1), "ttft_ms": round(t_first or 0.0, 1), "text": text}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hef", default=str(ROOT / "models" / "genai" / "Llama3.2-1B-Instruct.hef"))
    a = ap.parse_args()
    from hailo_platform.genai import LLM

    vd = bc.get_vdevice()
    llm = LLM(vd, a.hef)
    bc.keep(llm)
    out = {"model": Path(a.hef).name, "source_facts": {
        "wrapper": "create_generator() -> write(prompt) -> generate() in one Python call (llm_api.cpp L80-90)",
        "header": "llm.hpp L313-345: writes are discarded if the generator is destructed before generate()",
    }}

    # A. call latency vs prompt length (context cleared before each)
    out["call_latency"] = []
    for n_words in (20, 400, 1200):
        llm.clear_context()
        filler = " ".join(f"point{i} is a short technical remark about edge accelerators." for i in range(n_words // 10))
        r = run(llm, tpl(f"Read this: {filler}\nHow many points are listed? Answer with a number only."), 8)
        r["prompt_words"] = n_words
        out["call_latency"].append(r)
        print(f"[n4] call-latency words={n_words}: call={r['call_ms']} ms ttft={r['ttft_ms']} ms", flush=True)

    # B. turn 2: persisted context (tail only) vs full replay
    q1 = ("List four practical advantages of running a language model on a small NPU stick "
          "instead of a cloud API, with one sentence each.")
    out["turn2"] = []
    for trial in range(3):
        llm.clear_context()
        t1 = run(llm, tpl(q1), 120)
        # B1: incremental — only the tail is written, context persisted
        r_inc = run(llm, TAIL, 60)
        # B2: full replay from an empty context
        llm.clear_context()
        full = tpl(q1) + t1["text"] + TAIL
        r_full = run(llm, full, 60)
        row = {"trial": trial + 1, "turn1_ttft_ms": t1["ttft_ms"], "turn1_tokens_est": len(t1["text"]) // 4,
               "incremental": r_inc, "full_replay": r_full,
               "same_answer": r_inc["text"].strip() == r_full["text"].strip()}
        out["turn2"].append(row)
        print(f"[n4] trial {trial + 1}: inc ttft={r_inc['ttft_ms']} ms | full ttft={r_full['ttft_ms']} ms | "
              f"same={row['same_answer']}", flush=True)

    inc = [r["incremental"]["ttft_ms"] for r in out["turn2"]]
    full = [r["full_replay"]["ttft_ms"] for r in out["turn2"]]
    out["summary"] = {
        "inc_ttft_ms_mean": round(sum(inc) / len(inc), 1),
        "full_ttft_ms_mean": round(sum(full) / len(full), 1),
        "answers_identical": all(r["same_answer"] for r in out["turn2"]),
        "call_ms_longest_prompt": out["call_latency"][-1]["call_ms"],
        "ttft_ms_longest_prompt": out["call_latency"][-1]["ttft_ms"],
    }
    print(json.dumps(out["summary"], indent=1), flush=True)
    (ROOT / "bench" / "results" / "n4_write_prefill.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    bc.exit_now()


if __name__ == "__main__":
    main()
