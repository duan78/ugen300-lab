"""aggregate_json_prefilled.py - P1: aggregate the per-model json_prefilled_*.json into
one summary table (first-pass rate, retry rescue, latency) -> json_prefilled_summary.json.
"""
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "bench" / "results"


def main() -> None:
    rows = []
    for p in sorted(RES.glob("json_prefilled_*.json")):
        if p.stem == "json_prefilled_summary":
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "model": d["model"],
            "first_pass_ok": d["first_pass_ok"],
            "schemas": d["schemas"],
            "retry_rescued": d["retry_rescued"],
            "first_pass_rate": d["first_pass_rate"],
            "load_s": d.get("load_s"),
            "think_probe": d.get("enable_thinking_probe"),
        })
    rows.sort(key=lambda r: -r["first_pass_rate"])
    n_models = len(rows)
    total_schemas = sum(r["schemas"] for r in rows)
    total_first = sum(r["first_pass_ok"] for r in rows)
    total_rescued = sum(r["retry_rescued"] for r in rows)
    out = {
        "models": n_models, "schemas_per_model": rows[0]["schemas"] if rows else 0,
        "total_first_pass_ok": total_first,
        "total_retries_rescued": total_rescued,
        "overall_first_pass_rate": round(total_first / max(1, total_schemas), 2),
        "overall_any_pass_rate": round((total_first + total_rescued) / max(1, total_schemas), 2),
        "rows": rows,
    }
    (RES / "json_prefilled_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
    for r in rows:
        print(f"  {r['model']:42s} first {r['first_pass_ok']}/{r['schemas']}  retry+{r['retry_rescued']}  rate {r['first_pass_rate']:.0%}")
    print(f"[saved] {RES / 'json_prefilled_summary.json'} — overall first-pass "
          f"{out['overall_first_pass_rate']}, with retry {out['overall_any_pass_rate']}")


if __name__ == "__main__":
    main()
