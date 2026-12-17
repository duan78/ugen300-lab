"""bench_json_retry.py - JSON reliability with parse->retry loop on the module (AUDIT §10, AMELIORATIONS §3).

Hailo-10H GenAI exposes no logits / constrained decoding, so the production workaround is
"parse, and if invalid re-ask with the error appended (multi-turn, warm KV-cache)".
Measures per model: first-pass valid/schema rate, final rate after <= 2 retries, mean
attempts and mean wall time, on the 6 schemas of bench_genai_limits.py json-tools.
Usage: python bench/bench_json_retry.py <model.hef> [...]   (one subprocess per model)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TESTS = [
    ("weather_tool", "Call get_weather for Paris in celsius. Output ONLY valid JSON: {\"tool\": \"get_weather\", \"city\": ..., \"unit\": ...}", ["tool", "city", "unit"]),
    ("extract_invoice", "Extract from 'Invoice #4821 from Acme Corp for 1299.50 EUR due 2026-05-01' as JSON with keys invoice_id, vendor, amount, currency.", ["invoice_id", "vendor", "amount", "currency"]),
    ("sql_plan", "Return JSON with keys table, columns (list), limit (int) to fetch top 5 users by score from table players.", ["table", "columns", "limit"]),
    ("fr_sentiment", "Analyse en JSON uniquement avec clés sentiment (positif/negatif/neutre), score (0-1), mots_cles (liste): 'Ce petit NPU USB consomme peu et tourne vite!'", ["sentiment", "score", "mots_cles"]),
    ("device_cmd", "Convert 'Set living room thermostat to 21 degrees and turn off kitchen light' to JSON with key actions (list of objects with room, device, value).", ["actions"]),
    ("bug_triage", "Classify bug 'Crash with HAILO_RESOURCE_EXHAUSTED(81) when loading 18 models' into JSON with keys severity, component, error_code.", ["severity", "component", "error_code"]),
]
STOP = ("<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<eos>", "<turn|>", "<end_of_turn>")


def parse(txt, keys):
    for s in STOP:
        txt = txt.replace(s, "")
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        return False, False, "no JSON object found"
    try:
        obj = json.loads(m.group(0))
    except Exception as e:  # noqa: BLE001
        return False, False, f"invalid JSON: {e}"
    if not isinstance(obj, dict):
        return False, False, "top-level JSON is not an object"
    missing = [k for k in keys if k not in obj]
    return True, not missing, (f"missing keys: {missing}" if missing else "ok")


def worker(hef: str):
    import bench.bench_common as bc
    from hailo_platform.genai import LLM
    vd = bc.get_vdevice()
    try:
        llm = LLM(vd, str(Path(hef).resolve()))
        bc.keep(llm)
        rows = []
        for name, prompt, keys in TESTS:
            llm.clear_context()
            msgs = [{"role": "system", "content": "You output ONLY raw valid JSON. No markdown fences, no explanation."},
                    {"role": "user", "content": prompt}]
            t0 = time.perf_counter()
            attempts, first = 0, None
            while True:
                attempts += 1
                txt = str(llm.generate_all(prompt=msgs, max_generated_tokens=128, temperature=0.05 if attempts == 1 else 0.3))
                valid, schema, why = parse(txt, keys)
                if first is None:
                    first = (valid, schema)
                if schema or attempts >= 3:
                    break
                # warm KV-cache: only the correction turn is new context
                msgs = [{"role": "user", "content": f"Your previous answer was rejected ({why}). Reply again with ONLY one JSON object containing exactly the keys {keys}."}]
            rows.append({"test": name, "first_valid": first[0], "first_schema": first[1], "final_valid": valid,
                         "final_schema": schema, "attempts": attempts, "time_s": round(time.perf_counter() - t0, 2)})
            print(f"  [{name}] first={first} final=({valid},{schema}) attempts={attempts} {rows[-1]['time_s']}s", flush=True)
        n = len(rows)
        out = {"model": Path(hef).name,
               "first_pass_schema_rate": round(sum(r["first_schema"] for r in rows) / n, 3),
               "final_schema_rate": round(sum(r["final_schema"] for r in rows) / n, 3),
               "mean_attempts": round(sum(r["attempts"] for r in rows) / n, 2),
               "mean_time_s": round(sum(r["time_s"] for r in rows) / n, 2), "rows": rows}
        print("JSON_RESULT:" + json.dumps(out), flush=True)
    finally:
        bc.exit_now(0)


def main():
    if sys.argv[1] == "--worker":
        worker(sys.argv[2])
        return
    res_p = ROOT / "bench" / "results" / "genai_json_retry.json"
    res = json.loads(res_p.read_text(encoding="utf-8")) if res_p.exists() else {}
    for hef in sys.argv[1:]:
        name = Path(hef).name
        if name in res:
            continue
        print(f"[json-retry] {name}", flush=True)
        p = subprocess.run([sys.executable, __file__, "--worker", hef], capture_output=True, text=True, timeout=1500)
        line = next((l for l in p.stdout.splitlines() if l.startswith("JSON_RESULT:")), None)
        res[name] = json.loads(line[12:]) if line else {"error": (p.stderr or p.stdout)[-400:]}
        print(json.dumps({k: v for k, v in res[name].items() if k != "rows"}), flush=True)
        res_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
