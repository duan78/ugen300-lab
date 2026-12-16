"""
extract_qwen2_blueprint.py - Extract the exact architectural blueprint from
qwen2_1.5b_instruct_compilation.alls:
  - What layers exist in block0 (__prefill and __tbt)
  - How each layer is defused (defuse_type, split counts)
  - How block0 is split into contexts (7 contexts in prefill, 4 in tbt)
  - How mirror() clones block0 -> block1..27
  - How block28 (LM head, conv225) is split into 8 contexts
"""
import collections
import re
from pathlib import Path

p = Path(r"c:\Users\Arnaud\Desktop\ugen300\custom_models\llm_compiler\reference\qwen2_1.5b_instruct_compilation.alls")
lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]

for ng in ("__prefill", "__tbt"):
    print(f"\n==================== {ng} ====================")
    ng_lines = [l for l in lines if f"LORA_NAME_PLACEHOLDER{ng}" in l]

    # 1. Context definitions
    ctxs = [l for l in ng_lines if "= context(" in l]
    print(f"Contexts ({len(ctxs)}):")
    for c in ctxs:
        name = c.split("=")[0].strip()
        items = c.split("[", 1)[1].rsplit("]", 1)[0].split(",")
        # extract unique base layer types inside this context
        short = sorted({re.sub(r".*/", "", it.strip()).split("_d")[0].split("_fs")[0] for it in items})
        print(f"  {name}: {len(items)} nodes -> sample: {short[:8]}")

    # 2. Mirror command
    mirrors = [l for l in ng_lines if l.startswith("mirror(")]
    for m in mirrors:
        print(f"Mirror: {m[:140]} ... (len={len(m)})")

    # 3. Block0 defuse summary
    b0_defuses = [l for l in ng_lines if "block0__" in l and "= defuse" in l]
    print(f"block0 defuse commands ({len(b0_defuses)}):")
    by_type = collections.Counter()
    for d in b0_defuses:
        mt = re.search(r"defuse_type=([A-Z0-9_]+)", d)
        dt = mt.group(1) if mt else "OUTPUT_FEATURES_DEFAULT"
        by_type[dt] += 1
    for k, v in by_type.most_common():
        print(f"  {k:28s}: {v}")
    for d in b0_defuses[:20]:
        rhs = d.split("=", 1)[1].strip()
        print("   ", rhs.replace(f"LORA_NAME_PLACEHOLDER{ng}/", ""))

    # 4. Block1 sample (all 6 lines)
    b1_lines = [l for l in ng_lines if "block1__" in l and not l.startswith("mirror(")]
    print(f"block1 non-mirror lines ({len(b1_lines)}):")
    for l in b1_lines:
        print("   ", l.replace(f"LORA_NAME_PLACEHOLDER{ng}/", "")[:160])
