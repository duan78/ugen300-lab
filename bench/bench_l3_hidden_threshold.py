"""bench_l3_hidden_threshold.py - L3: bisect the base-scope `hidden` threshold (288-576).

Finding 16 of hailo-10h-llm-compiler: base-scope generation is sound for every checkpoint
at hidden<=288 and degenerate from hidden>=576, with nothing on record in between — and
`hidden` is confounded with nothing else that varies among those 8 checkpoints... except
head_dim (16/48 pass, 32/64 fail). The checkpoints here are Llama-160M (MHA, head_dim 64,
12 layers) sliced along hidden (custom_models/tools/slice_hidden.py) to 384 / 512 / 640,
each compiled by the pipeline with --include-base-scope. Head_dim stays 64, so a pass at
hidden 384 would clear `hidden`; a fail at 384 would point at head_dim (or the slicing).

The sliced networks are NOT coherent text generators even in float32 (half the heads are
gone), so the judge is numerical: greedy tokens from the base scope on the module vs
float32 HF on the same sliced checkpoint — exact-token run, argmax agreement, logit cosine.
Writes bench/results/l3_hidden_threshold.json.
Usage: python bench/bench_l3_hidden_threshold.py [h768_L1 h768_L2 384 512 640 768]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "repos" / "hailo-10h-llm-compiler" / "runtime" / "diagnostics"))
import bench.bench_common as bc  # noqa: E402
import runtime_inputs as ri  # noqa: E402
import torch  # noqa: E402  (import before hailo_platform)

L3 = ROOT / "_dl" / "llm_l3"
SEQ, HD, VOCAB, NEW = 64, 64, 32000, 16
HEF_NAME = "model_basescope.hef"  # s6 --include-base-scope output
PROMPT = [1, 9038, 2501, 263, 931, 727, 471, 263, 2217, 7826, 4257, 28846, 29889, 2296, 18012, 304]


def hf_greedy(name: str, hidden: int) -> tuple[list[int], list[np.ndarray]]:
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(str(L3 / f"hf_{name}"), dtype=torch.float32).eval()
    toks, logits = list(PROMPT), []
    with torch.no_grad():
        for _ in range(NEW):
            lg = m(torch.tensor([toks])).logits[0, -1].numpy()
            logits.append(lg)
            toks.append(int(lg.argmax()))
    return toks, logits


def hw_greedy(name: str, hidden: int) -> tuple[list[int], list[np.ndarray]]:
    from hailo_platform import HEF, VDevice
    from hailo_platform.pyhailort import _pyhailort

    wdir = L3 / f"w_{name}"
    cfg = json.loads((wdir / "run_config.json").read_text(encoding="utf-8"))
    scope = cfg["NET_SCOPE"]
    wte = np.load(wdir / "wte.npy").astype(np.float32)
    theta = ri.rope_frequencies(HD, float(cfg["ROPE_THETA"]))
    nh = cfg["NHEAD"]
    hef = HEF(str(wdir / HEF_NAME))
    qi = next(v.quant_info for v in hef.get_input_vstream_infos(scope) if v.name.endswith("input_layer1"))
    vd = VDevice()
    model = vd.create_infer_model(str(wdir / HEF_NAME), scope)
    for name in model.input_names:
        if any(s in name for s in ("input_layer3", "input_layer4", "input_layer5", "input_layer6")):
            model.input(name).set_format_type(_pyhailort.FormatType.FLOAT32)
    for name in model.output_names:
        model.output(name).set_format_type(_pyhailort.FormatType.FLOAT32)
    conf = model.configure()

    def suffix(names, s):
        return next(n for n in names if n.endswith(s))

    toks, logits = list(PROMPT), []
    for step in range(NEW):
        n = len(toks)
        pad = SEQ - n
        emb = np.zeros((SEQ, hidden), dtype=np.float32)
        emb[pad:] = wte[toks]
        mask = ri.encode_mask_uint8(ri.build_mask(SEQ, n, SEQ, nh))
        pos = [0] * pad + list(range(n))
        cos_k, sin_k = ri.build_rope(pos, nh, theta)
        cos_q, sin_q = ri.build_rope(pos, nh, theta)
        infos = hef.get_output_vstream_infos(scope)
        ins = {
            suffix(model.input_names, "input_layer1"): ri.encode_embeddings_uint16(emb[np.newaxis], qi.qp_scale, qi.qp_zp),
            suffix(model.input_names, "input_layer2"): mask,
            suffix(model.input_names, "input_layer3"): cos_k,
            suffix(model.input_names, "input_layer4"): cos_q,
            suffix(model.input_names, "input_layer5"): sin_k,
            suffix(model.input_names, "input_layer6"): sin_q,
        }
        outs = {v.name: np.zeros((1, *v.shape), dtype=np.float32) for v in infos}
        b = conf.create_bindings(input_buffers=ins, output_buffers=outs)
        conf.run([b], 10000)
        lg = np.concatenate([b.output(v.name).get_buffer().ravel() for v in infos])
        logits.append(lg)
        toks.append(int(lg.argmax()))
    return toks, logits


def main() -> None:
    names = sys.argv[1:] or [384, 512, 640, 768]
    names = [n if n.startswith("h") else f"h{n}" for n in names]
    res_path = ROOT / "bench" / "results" / "l3_hidden_threshold.json"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {"prompt": PROMPT, "new_tokens": NEW, "seq": SEQ, "points": {}}
    for name in names:
        h = int(name.split("_")[0][1:])
        if not (L3 / f"w_{name}" / HEF_NAME).exists():
            print(f"[l3] {name}: no {HEF_NAME} yet, skipped", flush=True)
            continue
        hf_toks, hf_lg = hf_greedy(name, h)
        hw_toks, hw_lg = hw_greedy(name, h)
        run = 0
        for a, b in zip(hf_toks[len(PROMPT):], hw_toks[len(PROMPT):]):
            if a != b:
                break
            run += 1
        cos = [float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in zip(hf_lg, hw_lg)]
        point = {
            "hidden": h, "layers": json.loads((L3 / f"w_{name}" / "run_config.json").read_text(encoding="utf-8"))["NLAYERS"],
            "hef_mb": round((L3 / f"w_{name}" / HEF_NAME).stat().st_size / 1e6, 1),
            "exact_run": run, "exact_tokens_of": NEW,
            "argmax_agree": sum(int(a == b) for a, b in zip(hf_toks[len(PROMPT):], hw_toks[len(PROMPT):])),
            # cos over steps compared on the SAME prefix (meaningful); the plain mean mixes
            "cos_step0": round(cos[0], 4), "cos_same_prefix_mean": round(float(np.mean(cos[: run + 1])), 4),
            "cos_mean_all_steps": round(float(np.mean(cos)), 4),
            "hf_tokens": hf_toks[len(PROMPT):], "hw_tokens": hw_toks[len(PROMPT):],
            "pass": bool(run >= NEW - 1),
        }
        res["points"][name] = point
        print(f"[l3] {name}: exact_run={run}/{NEW} argmax={point['argmax_agree']}/{NEW} "
              f"cos0={point['cos_step0']} cos_same_prefix={point['cos_same_prefix_mean']} hef={point['hef_mb']}MB -> {'PASS' if point['pass'] else 'FAIL'}", flush=True)
        res_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    bc.exit_now()


if __name__ == "__main__":
    main()
