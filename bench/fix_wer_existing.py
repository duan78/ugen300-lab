"""fix_wer_existing.py - recompute the word error rates of stored Whisper results with the
corrected metric (accents ignored, no rate for translations). Reruns nothing on the module."""
import json
import unicodedata
from pathlib import Path


def normalise(text):
    text = "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))
    return " ".join("".join(c for c in text if c.isalnum() or c in " '-").split())


def wer(ref, hyp):
    r, h = normalise(ref).split(), normalise(hyp).split()
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(prev + (r[i - 1] != h[j - 1]), d[j] + 1, d[j - 1] + 1)
    return d[len(h)] / max(1, len(r))


for f in sorted(Path("results").glob("stt_*.json")):
    rows = json.loads(f.read_text(encoding="utf-8"))
    for x in rows[0]["results"]:
        if x["task"] == "translate":
            x["wer"] = None
        else:
            x["wer"] = wer(x["reference"], x["transcript"])
    f.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f.stem, " ".join(f"{x['audio']}/{x['task'][:5]}=" + ("-" if x["wer"] is None else f"{x['wer']:.0%}") for x in rows[0]["results"]))
