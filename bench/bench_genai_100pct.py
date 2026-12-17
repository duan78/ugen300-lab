"""100% GenAI & VLM capability benchmarks on ASUS UGen300:
1) Executable Python coding unit-tests across all 10 official LLMs.
2) Real photo + Receipt arithmetic JSON + Multi-turn visual KV-cache across all 3 VLMs.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LLMS = [
    "Llama3.2-1B-Instruct.hef",
    "Qwen2-1.5B-Instruct.hef",
    "Qwen2.5-Coder-1.5B-Instruct.hef",
    "DeepSeek-R1-Distill-Qwen-1.5B.hef",
    "Qwen2.5-1.5B-Instruct.hef",
    "Qwen3-1.7B-Instruct.hef",
    "Gemma4-E2B-Instruct.hef",
    "Qwen2-1.5B-Instruct-Function-Calling-v1.hef",
    "Llama3.2-3B-Instruct-v5.1.1.hef",
    "Qwen3-4B-Instruct-2507.hef",
]

VLMS = [
    "Qwen2-VL-2B-Instruct.hef",
    "Qwen3-VL-2B-Instruct.hef",
    "Qwen3-VL-4B-Instruct.hef",
]

CODE_TASKS = [
    {
        "name": "is_prime",
        "prompt": "Write ONLY a Python function `def is_prime(n: int) -> bool:` returning True if n is prime and False otherwise. No explanation.",
        "tests": "assert is_prime(2) and is_prime(17) and not is_prime(1) and not is_prime(0) and not is_prime(15)",
    },
    {
        "name": "valid_parens",
        "prompt": "Write ONLY a Python function `def valid_parens(s: str) -> bool:` checking balanced (), [], {}. No explanation.",
        "tests": "assert valid_parens('({[]})') and not valid_parens('([)]') and valid_parens('') and not valid_parens('((')",
    },
    {
        "name": "merge_intervals",
        "prompt": "Write ONLY a Python function `def merge_intervals(iv: list[list[int]]) -> list[list[int]]:` merging overlapping [start,end] intervals sorted by start. No explanation.",
        "tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]] and merge_intervals([[1,4],[4,5]]) == [[1,5]]",
    },
    {
        "name": "binary_search",
        "prompt": "Write ONLY a Python function `def binary_search(nums: list[int], target: int) -> int:` returning index of target in sorted nums or -1. No explanation.",
        "tests": "assert binary_search([1,3,5,7,9], 7) == 3 and binary_search([1,3,5,7,9], 4) == -1 and binary_search([], 1) == -1",
    },
    {
        "name": "word_freq_top2",
        "prompt": "Write ONLY a Python function `def word_freq_top2(text: str) -> list[str]:` returning the 2 most frequent lowercase words (ties broken alphabetically). No explanation.",
        "tests": "assert word_freq_top2('a b a c b a d') == ['a', 'b'] and word_freq_top2('dog cat dog bird cat') == ['cat', 'dog']",
    },
]


def extract_python(raw: str) -> str:
    # Strip <think>...</think> if present
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    m = re.search(r"```(?:python)?\s*(.*?)```", raw, flags=re.S)
    code = m.group(1) if m else raw
    for tok in ("<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<eos>"):
        code = code.replace(tok, "")
    return code.strip()


def find_hef(fname: str) -> Path:
    for d in (ROOT / "models" / "genai", ROOT / "models" / "genai_extra"):
        p = d / fname
        if p.exists():
            return p
    raise FileNotFoundError(fname)


def make_receipt_img(shape: tuple[int, int, int]) -> np.ndarray:
    h, w, _ = shape
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    lines = [
        "TECH CAFE RECEIPT #402",
        "----------------------",
        "1x Espresso       $4.50",
        "2x Sandwich      $16.00",
        "1x Orange Juice   $4.50",
        "----------------------",
        "SUBTOTAL:        $25.00",
        "TAX (10%):        $2.50",
        "TOTAL:           $27.50",
    ]
    y = 14
    for ln in lines:
        d.text((16, y), ln, fill=(0, 0, 0))
        y += max(18, h // 13)
    return np.ascontiguousarray(np.array(im, dtype=np.uint8))


def worker_llm(fname: str) -> None:
    import bench.bench_common as bc
    from hailo_platform.genai import LLM

    vd = bc.get_vdevice(); bc.keep(vd)
    try:
        p = find_hef(fname)
        t0 = time.perf_counter()
        llm = LLM(vd, str(p)); bc.keep(llm)
        load_s = round(time.perf_counter() - t0, 2)
        max_tok = 384 if "DeepSeek" in fname else 140
        passed = 0
        rows = []
        for task in CODE_TASKS:
            llm.clear_context()
            ts = time.perf_counter()
            chunks = []
            with llm.generate(
                prompt=[{"role": "user", "content": task["prompt"]}],
                max_generated_tokens=max_tok,
                temperature=0.01,
            ) as g:
                for tok in g:
                    chunks.append(tok)
            el = round(time.perf_counter() - ts, 2)
            raw = "".join(chunks)
            code = extract_python(raw)
            ok = False
            err = None
            try:
                ns = {}
                exec(code, ns)
                exec(task["tests"], ns)
                ok = True
                passed += 1
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
            rows.append({"task": task["name"], "pass": ok, "time_s": el, "err": err, "code_preview": code[:160]})
        out = {"model": fname, "load_s": load_s, "pass_count": passed, "total": len(CODE_TASKS), "pass_rate": round(passed / len(CODE_TASKS), 3), "rows": rows}
        print("JSON_RESULT:" + json.dumps(out), flush=True)
    finally:
        bc.exit_now(0)


def worker_vlm(fname: str) -> None:
    import cv2
    import bench.bench_common as bc
    from hailo_platform.genai import VLM

    vd = bc.get_vdevice(); bc.keep(vd)
    try:
        p = find_hef(fname)
        t0 = time.perf_counter()
        vlm = VLM(vd, str(p)); bc.keep(vlm)
        load_s = round(time.perf_counter() - t0, 2)
        fsh = tuple(vlm.input_frame_shape())
        h, w, _ = fsh

        zid = cv2.cvtColor(cv2.imread(str(ROOT / "bench" / "assets" / "zidane.jpg")), cv2.COLOR_BGR2RGB)
        zid_rs = np.ascontiguousarray(cv2.resize(zid, (w, h)).astype(np.uint8))
        rec_img = make_receipt_img(fsh)

        # 1. Real photo scene understanding
        vlm.clear_context()
        t1 = time.perf_counter()
        with vlm.generate(
            prompt=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "How many men are in this photo, what are they wearing, and what color are their ties?"}]}],
            frames=[zid_rs],
            max_generated_tokens=80,
            temperature=0.05,
        ) as g:
            a_zid = "".join(g).replace("<|im_end|>", "").strip()
        s_zid = round(time.perf_counter() - t1, 2)

        # 2 & 3. Receipt OCR + JSON + Multi-turn follow-up without re-sending image!
        vlm.clear_context()
        t2 = time.perf_counter()
        with vlm.generate(
            prompt=[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Extract subtotal, tax, and total from this receipt as JSON."}]}],
            frames=[rec_img],
            max_generated_tokens=96,
            temperature=0.05,
        ) as g:
            a_rec1 = "".join(g).replace("<|im_end|>", "").strip()
        s_rec1 = round(time.perf_counter() - t2, 2)

        t3 = time.perf_counter()
        with vlm.generate(
            prompt=[{"role": "user", "content": [{"type": "text", "text": "If I pay with a $50 bill, how much change should I receive?"}]}],
            frames=[],
            max_generated_tokens=48,
            temperature=0.05,
        ) as g:
            a_rec2 = "".join(g).replace("<|im_end|>", "").strip()
        s_rec2 = round(time.perf_counter() - t3, 2)

        out = {
            "model": fname,
            "load_s": load_s,
            "frame_shape": list(fsh),
            "zidane": {"time_s": s_zid, "answer": a_zid},
            "receipt_turn1_json": {"time_s": s_rec1, "answer": a_rec1},
            "receipt_turn2_multiturn_kv": {"time_s": s_rec2, "answer": a_rec2},
        }
        print("JSON_RESULT:" + json.dumps(out), flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        bc.exit_now(0)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--llm":
        worker_llm(sys.argv[2])
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--vlm":
        worker_vlm(sys.argv[2])
        return

    code_path = ROOT / "bench" / "results" / "genai_coding_10llms.json"
    code_res = json.loads(code_path.read_text(encoding="utf-8")) if code_path.exists() else []
    done_llms = {r["model"] for r in code_res if "pass_count" in r}
    for m in LLMS:
        if m in done_llms:
            print(f"[coding] SKIP {m} (already saved)", flush=True)
            continue
        print(f"\n[coding] {m} ...", flush=True)
        p = subprocess.run([sys.executable, __file__, "--llm", m], capture_output=True, text=True, timeout=900)
        row = next((json.loads(l.removeprefix("JSON_RESULT:")) for l in p.stdout.splitlines() if l.startswith("JSON_RESULT:")), {"model": m, "rc": p.returncode, "err": p.stderr[-300:]})
        code_res.append(row)
        code_path.write_text(json.dumps(code_res, indent=2), encoding="utf-8")
        print(f"  -> {row.get('pass_count')}/{row.get('total')}", flush=True)

    vlm_path = ROOT / "bench" / "results" / "genai_vlm_3models_deep.json"
    vlm_res = []
    for m in VLMS:
        print(f"\n[vlm-deep] {m} ...", flush=True)
        p = subprocess.run([sys.executable, __file__, "--vlm", m], capture_output=True, text=True, timeout=450)
        row = next((json.loads(l.removeprefix("JSON_RESULT:")) for l in p.stdout.splitlines() if l.startswith("JSON_RESULT:")), {"model": m, "rc": p.returncode, "err": p.stderr[-300:]})
        vlm_res.append(row)
        vlm_path.write_text(json.dumps(vlm_res, indent=2), encoding="utf-8")
        print(f"  -> zid={row.get('zidane', {}).get('time_s')}s | rec2={row.get('receipt_turn2_multiturn_kv', {}).get('answer', '')[:60]}", flush=True)
        time.sleep(3)


if __name__ == "__main__":
    main()
