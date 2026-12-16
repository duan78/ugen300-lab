"""
dissect_qwen2_alls.py - Structural dissection of Hailo's official qwen2_1.5b_instruct_compilation.alls.
"""
import collections
import re
from pathlib import Path

p = Path(r"c:\Users\Arnaud\Desktop\ugen300\custom_models\llm_compiler\reference\qwen2_1.5b_instruct_compilation.alls")
lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]

print(f"Total non-empty lines: {len(lines)}")

cmd_counts = collections.Counter()
ng_counts = collections.Counter()
block_lines = collections.defaultdict(list)
global_lines = []

for ln in lines:
    # classify command
    m = re.search(r"=\s*([a-zA-Z0-9_]+)\(", ln)
    if m:
        cmd = m.group(1)
    else:
        m2 = re.match(r"^(?:[A-Za-z0-9_.]+\.)?([a-zA-Z0-9_]+)\(", ln)
        cmd = m2.group(1) if m2 else "OTHER"
    cmd_counts[cmd] += 1

    if "__prefill" in ln:
        ng_counts["__prefill"] += 1
    elif "__tbt" in ln:
        ng_counts["__tbt"] += 1
    else:
        ng_counts["global"] += 1

    bm = re.search(r"block(\d+)", ln)
    if bm:
        block_lines[int(bm.group(1))].append(ln)
    else:
        global_lines.append(ln)

print("\n=== Command Counts ===")
for k, v in cmd_counts.most_common():
    print(f"  {k:35s} : {v}")

print("\n=== Network Group Distribution ===")
for k, v in ng_counts.items():
    print(f"  {k:15s} : {v}")

print(f"\n=== Blocks found: {len(block_lines)} (min={min(block_lines)}, max={max(block_lines)}) ===")
for b in sorted(block_lines)[:5]:
    pre = sum(1 for x in block_lines[b] if "__prefill" in x)
    tbt = sum(1 for x in block_lines[b] if "__tbt" in x)
    print(f"  block{b:2d}: total={len(block_lines[b]):4d} | prefill={pre:3d} | tbt={tbt:3d}")
for b in sorted(block_lines)[-3:]:
    pre = sum(1 for x in block_lines[b] if "__prefill" in x)
    tbt = sum(1 for x in block_lines[b] if "__tbt" in x)
    print(f"  block{b:2d}: total={len(block_lines[b]):4d} | prefill={pre:3d} | tbt={tbt:3d}")

# Check template invariance between block1 and block2..block26
def normalize_block(lns, b):
    out = []
    for x in lns:
        s = x.replace(f"block{b}", "blockX")
        # strip auto-generated numeric suffixes on shortcut names
        s = re.sub(r"_\d+\b", "_ID", s)
        out.append(s)
    return out

b1 = normalize_block(block_lines[1], 1)
identical = sum(1 for b in range(2, 27) if normalize_block(block_lines[b], b) == b1)
print(f"\n=== Template invariance: {identical}/25 blocks (block2..26) are 100% IDENTICAL to block1! ===")

print("\n=== Global / Non-block lines (first 25) ===")
for ln in global_lines[:25]:
    print(" ", ln[:160])

print("\n=== Context allocator_param lines ===")
ctx_lines = [ln for ln in lines if "context_" in ln and "allocator_param" in ln]
print(f"Total context allocator_param lines: {len(ctx_lines)}")
for ln in ctx_lines[:10]:
    print(" ", ln)
print("  ...")
for ln in ctx_lines[-10:]:
    print(" ", ln)
