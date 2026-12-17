#!/usr/bin/env python3
"""Extract per-model metrics (float/HW accuracy, Hailo PCIe FPS bs1/bs8, params, OPS, input)
from the Hailo Model Zoo HAILO10H .rst docs (run inside ugen300_dfc).
Output: /ugen300/bench/zoo_catalog_hailo10h_metrics.json
"""
import glob
import json
import re

DOCS = "/local/workspace/hailo_model_zoo/hailo_model_zoo/docs/public_models/HAILO10H"
out = {}
for f in sorted(glob.glob(f"{DOCS}/HAILO10H_*.rst")):
    cat = f.split("HAILO10H_", 1)[1][:-4]
    lines = open(f, encoding="utf-8").read().splitlines()
    header, i, dataset = None, 0, None
    while i < len(lines):
        ln = lines[i]
        if i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1].strip()) and ln.strip() and "Legend" not in ln:
            dataset = ln.strip()
        m = re.match(r"^\s*\* - (.*)$", ln)
        if m:
            cells = [m.group(1).strip()]
            j = i + 1
            while j < len(lines) and re.match(r"^\s{5,}- ", lines[j]):
                cells.append(re.sub(r"^\s*- ", "", lines[j]).strip())
                j += 1
            if cells[0] == "Network Name":
                header = cells
            elif header and len(cells) >= 3 and not cells[0].startswith("**"):
                name = re.sub(r"[⭐\s]", "", cells[0]).strip("*` ")
                row = {"category": cat, "dataset": dataset}
                for h, c in zip(header[1:], cells[1:]):
                    if h == "Links":
                        continue
                    try:
                        row[h] = float(c)
                    except ValueError:
                        row[h] = c
                out[name] = row
            i = j
            continue
        i += 1
json.dump(out, open("/ugen300/bench/zoo_catalog_hailo10h_metrics.json", "w"), indent=1, ensure_ascii=False)
print(len(out), "models;", sorted({k for r in out.values() for k in r})[:30])
