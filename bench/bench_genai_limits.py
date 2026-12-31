"""
bench_genai_limits.py - Deep GenAI stress & capability suite on ASUS UGen300 (Hailo-10H).

Subcommands (run one per process to respect HailoRT Windows USB VDevice lifecycle):
  - context-scaling : Measure TTFT, prefill tok/s, decode tok/s from 128 to 1800 prompt tokens
  - json-tools      : Benchmark strict JSON & tool-calling reliability across 8 real schemas
  - vlm-deep        : Benchmark VLM on 3 synthetic ground-truth images (OCR, Chart/Table, Counting/Spatial)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))


def run_context_scaling(hef_path: Path, out_json: Path):
    import bench_common as bc
    from hailo_platform.genai import LLM

    vd = bc.get_vdevice()
    t0 = time.perf_counter()
    llm = LLM(vd, str(hef_path.resolve()))
    bc.keep(llm)
    load_s = time.perf_counter() - t0
    max_ctx = llm.max_context_capacity()
    print(f"[ctx-scale] {hef_path.name} loaded in {load_s:.2f}s | max_context_capacity={max_ctx}", flush=True)

    # Repeating factual filler + needle at the end to verify real attention at long context!
    filler_unit = "The ASUS UGen300 uses a Hailo-10H neural processor with 8 GB LPDDR4X memory over USB 3.2. "
    targets = [128, 384, 768, 1200, 1650]
    rows = []
    for target_tok in targets:
        if target_tok >= max_ctx - 120:
            continue
        # Approx ~20 tokens per filler_unit
        reps = max(1, (target_tok - 40) // 20)
        needle = f"SECRET_CODE_{target_tok}=HAILO-{target_tok*3}"
        body = (filler_unit * (reps // 2)) + f" IMPORTANT: {needle}. " + (filler_unit * (reps - reps // 2))
        prompt = [
            {"role": "system", "content": "Answer concisely with the exact code requested."},
            {"role": "user", "content": f"{body}\nWhat is the value of SECRET_CODE_{target_tok}?"},
        ]
        llm.clear_context()
        t_start = time.perf_counter()
        ttft = None
        chunks = []
        with llm.generate(prompt=prompt, max_generated_tokens=32, temperature=0.01) as gen:
            for tok in gen:
                if ttft is None:
                    ttft = time.perf_counter() - t_start
                chunks.append(tok)
        tot_s = time.perf_counter() - t_start
        text = "".join(chunks).replace("<|im_end|>", "").strip()
        used_ctx = llm.get_context_usage_size()
        out_toks = max(1, len(chunks))
        in_toks = max(1, used_ctx - out_toks)
        dec_s = max(1e-4, tot_s - (ttft or 0.0))
        needle_ok = f"HAILO-{target_tok*3}" in text
        row = {
            "target_tokens": target_tok,
            "actual_prompt_tokens": in_toks,
            "generated_tokens": out_toks,
            "ttft_s": round(ttft or tot_s, 3),
            "prefill_tok_s": round(in_toks / max(1e-4, ttft or tot_s), 1),
            "decode_tok_s": round(max(0, out_toks - 1) / dec_s, 2),  # shared convention: prefill chunk excluded
            "needle_found": needle_ok,
            "reply": text[:120],
        }
        rows.append(row)
        print(f"  ctx~{in_toks:4d} tok | TTFT={row['ttft_s']:.2f}s ({row['prefill_tok_s']:6.1f} tok/s) | dec={row['decode_tok_s']:5.2f} tok/s | needle={needle_ok} -> {text[:60]}", flush=True)

    out_json.write_text(json.dumps({
        "model": hef_path.name, "load_s": round(load_s, 2),
        "max_context_capacity": max_ctx, "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_json}", flush=True)
    bc.exit_now()


def run_json_tools(hef_path: Path, out_json: Path):
    import bench_common as bc
    from hailo_platform.genai import LLM

    vd = bc.get_vdevice()
    t0 = time.perf_counter()
    llm = LLM(vd, str(hef_path.resolve()))
    bc.keep(llm)
    load_s = time.perf_counter() - t0
    print(f"[json-tools] {hef_path.name} loaded in {load_s:.2f}s", flush=True)

    tests = [
        ("weather_tool", "Call get_weather for Paris in celsius. Output ONLY valid JSON: {\"tool\": \"get_weather\", \"city\": ..., \"unit\": ...}", ["tool", "city", "unit"]),
        ("extract_invoice", "Extract from 'Invoice #4821 from Acme Corp for 1299.50 EUR due 2026-05-01' as JSON with keys invoice_id, vendor, amount, currency.", ["invoice_id", "vendor", "amount", "currency"]),
        ("sql_plan", "Return JSON with keys table, columns (list), limit (int) to fetch top 5 users by score from table players.", ["table", "columns", "limit"]),
        ("fr_sentiment", "Analyse en JSON uniquement avec clés sentiment (positif/negatif/neutre), score (0-1), mots_cles (liste): 'Ce petit NPU USB consomme peu et tourne vite!'", ["sentiment", "score", "mots_cles"]),
        ("device_cmd", "Convert 'Set living room thermostat to 21 degrees and turn off kitchen light' to JSON with key actions (list of objects with room, device, value).", ["actions"]),
        ("bug_triage", "Classify bug 'Crash with HAILO_RESOURCE_EXHAUSTED(81) when loading 18 models' into JSON with keys severity, component, error_code.", ["severity", "component", "error_code"]),
    ]

    rows = []
    valid_cnt = 0
    schema_cnt = 0
    for name, prompt_txt, req_keys in tests:
        llm.clear_context()
        ts = time.perf_counter()
        raw = llm.generate_all(
            prompt=[
                {"role": "system", "content": "You output ONLY raw valid JSON. No markdown fences, no explanation."},
                {"role": "user", "content": prompt_txt},
            ],
            max_generated_tokens=128,
            temperature=0.05,
        )
        dt = time.perf_counter() - ts
        txt = str(raw).replace("<|im_end|>", "").strip()
        # Extract JSON block if wrapped in ```json
        m = re.search(r"\{.*\}", txt, re.S)
        parsed = None
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None
        is_valid = isinstance(parsed, dict)
        has_keys = is_valid and all(k in parsed for k in req_keys)
        valid_cnt += int(is_valid)
        schema_cnt += int(has_keys)
        rows.append({"test": name, "valid_json": is_valid, "schema_match": has_keys, "time_s": round(dt, 2), "raw": txt[:200]})
        print(f"  [{name:16s}] json={is_valid} schema={has_keys} ({dt:.2f}s) -> {txt[:90]}", flush=True)

    summary = {
        "model": hef_path.name, "load_s": round(load_s, 2),
        "valid_json_rate": round(valid_cnt / len(tests), 3),
        "schema_match_rate": round(schema_cnt / len(tests), 3),
        "rows": rows,
    }
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[json-tools] valid={valid_cnt}/{len(tests)}, schema={schema_cnt}/{len(tests)} -> {out_json}", flush=True)
    bc.exit_now()


def make_vlm_test_images(img_dir: Path):
    from PIL import Image, ImageDraw
    img_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    # 1. Dense OCR Receipt / Technical Label (336x336 RGB)
    im1 = Image.new("RGB", (336, 336), (255, 255, 255))
    d = ImageDraw.Draw(im1)
    d.rectangle([12, 12, 324, 324], outline=(0, 0, 0), width=3)
    lines = [
        "ASUS UGEN300 LAB REPORT",
        "CHIP: HAILO-10H (40 TOPS)",
        "MEMORY: 8 GB LPDDR4X",
        "SERIAL: UGEN-2026-9042",
        "TOTAL POWER: 4.8 WATTS",
        "STATUS: PASSED",
    ]
    y = 40
    for ln in lines:
        d.text((28, y), ln, fill=(0, 0, 0))
        y += 42
    p1 = img_dir / "vlm_ocr_label.png"
    im1.save(p1)
    paths["ocr"] = (p1, "Read all text in this image verbatim, especially the SERIAL number and TOTAL POWER.")

    # 2. Bar Chart (336x336 RGB)
    im2 = Image.new("RGB", (336, 336), (250, 250, 250))
    d = ImageDraw.Draw(im2)
    d.text((70, 14), "FPS BY MODEL (UGEN300)", fill=(0, 0, 0))
    bars = [("YOLO", 220, (50, 120, 220)), ("POSE", 150, (60, 180, 90)), ("DEPTH", 90, (220, 100, 50))]
    x = 55
    for lbl, h, col in bars:
        d.rectangle([x, 280 - h, x + 55, 280], fill=col, outline=(0, 0, 0))
        d.text((x + 8, 288), lbl, fill=(0, 0, 0))
        d.text((x + 12, 260 - h), str(h), fill=(0, 0, 0))
        x += 90
    p2 = img_dir / "vlm_chart.png"
    im2.save(p2)
    paths["chart"] = (p2, "Which bar is the tallest and what are the numeric values for YOLO, POSE, and DEPTH?")

    # 3. Counting & Spatial Colors (336x336 RGB)
    im3 = Image.new("RGB", (336, 336), (240, 240, 240))
    d = ImageDraw.Draw(im3)
    # 3 red circles on top, 2 blue squares on bottom
    for cx in (70, 168, 266):
        d.ellipse([cx - 28, 50, cx + 28, 106], fill=(220, 30, 30), outline=(0, 0, 0), width=2)
    for cx in (110, 226):
        d.rectangle([cx - 30, 200, cx + 30, 260], fill=(30, 80, 220), outline=(0, 0, 0), width=2)
    p3 = img_dir / "vlm_shapes.png"
    im3.save(p3)
    paths["counting"] = (p3, "Count how many red circles and how many blue squares are in this image, and describe their positions (top vs bottom).")

    return paths


def run_vlm_deep(hef_path: Path, out_json: Path):
    import bench_common as bc
    from hailo_platform.genai import VLM
    from PIL import Image

    img_dir = ROOT / "bench/assets/vlm_deep"
    tasks = make_vlm_test_images(img_dir)

    vd = bc.get_vdevice()
    t0 = time.perf_counter()
    vlm = VLM(vd, str(hef_path.resolve()))
    bc.keep(vlm)
    load_s = time.perf_counter() - t0
    in_shape = vlm.input_frame_shape()  # (H, W, C)
    print(f"[vlm-deep] {hef_path.name} loaded in {load_s:.2f}s | input_frame_shape={in_shape}", flush=True)

    rows = []
    for name, (img_path, question) in tasks.items():
        im = Image.open(img_path).convert("RGB").resize((in_shape[1], in_shape[0]))
        frame = np.ascontiguousarray(np.array(im, dtype=np.uint8))
        vlm.clear_context()
        ts = time.perf_counter()
        ttft = None
        chunks = []
        prompt = [
            {"role": "system", "content": "Be concise and accurate."},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
        ]
        with vlm.generate(prompt=prompt, frames=[frame], max_generated_tokens=96, temperature=0.05) as gen:
            for tok in gen:
                if ttft is None:
                    ttft = time.perf_counter() - ts
                chunks.append(tok)
        tot_s = time.perf_counter() - ts
        ans = "".join(chunks).replace("<|im_end|>", "").strip()
        dec_s = max(1e-4, tot_s - (ttft or 0.0))
        rows.append({
            "task": name, "question": question,
            "ttft_s": round(ttft or tot_s, 2), "total_s": round(tot_s, 2),
            "tokens": len(chunks), "decode_tok_s": round(max(0, len(chunks) - 1) / dec_s, 2),  # shared convention: prefill chunk excluded
            "answer": ans,
        })
        print(f"  [{name:10s}] TTFT={rows[-1]['ttft_s']}s, {rows[-1]['decode_tok_s']} tok/s -> {ans[:160]}", flush=True)

    out_json.write_text(json.dumps({
        "model": hef_path.name, "load_s": round(load_s, 2),
        "input_frame_shape": list(in_shape), "rows": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {out_json}", flush=True)
    bc.exit_now()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["context-scaling", "json-tools", "vlm-deep"])
    ap.add_argument("--hef", required=True)
    ap.add_argument("--save", required=True)
    a = ap.parse_args()
    try:
        if a.cmd == "context-scaling":
            run_context_scaling(Path(a.hef), Path(a.save))
        elif a.cmd == "json-tools":
            run_json_tools(Path(a.hef), Path(a.save))
        elif a.cmd == "vlm-deep":
            run_vlm_deep(Path(a.hef), Path(a.save))
    finally:
        import bench_common as bc
        bc.exit_now()


if __name__ == "__main__":
    main()
