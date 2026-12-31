#!/usr/bin/env python3
"""E2 (NEXT_WORKSTREAMS): compile the Kokoro ALBERT encoder subgraph with an A/B recipe.

Variant plain : alls = optimization_level=1 ONLY (no matmul_correction zp_comp_block,
                no ew_add a16_w16 — the knobs the community HEF used).
Variant bert  : the original BERT recipe knobs (reference point, what the 5.3.0
                community HEF shipped with; cos 0.724 Gaussian / 0.767 misaki on it).
Both compile from the SAME encoder ONNX (extracted from the full HF model, static
seq 128) and the SAME REAL misaki calibration set (pre-half outputs).
Runs INSIDE the container: python3 tools/compile_kokoro_encoder_ab.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import os

FULL = os.environ.get("KO_FULL", "/ugen300/custom_models/_downloads/kokoro_full/model.onnx")
CALIB = os.environ.get("KO_CALIB", "/ugen300/custom_models/_downloads/kokoro_full/kokoro_calib.npy")
PREBUILT = os.environ.get("KO_ENC_ONNX", "")
OUTDIR = Path(os.environ.get("KO_OUT", "/ugen300/custom_models/_downloads/kokoro_encoder_ab"))
LN_OUT = "/encoder/bert/embeddings/LayerNorm/LayerNormalization_output_0"
MATMUL_OUT = "/encoder/bert_encoder/MatMul_output_0"


def encoder_onnx_static() -> Path:
    import onnx

    if PREBUILT:
        return Path(PREBUILT)  # docker-cp'd copy: immune to the virtiofs cache
    onnx_path = OUTDIR / "kokoro_encoder_seq128.onnx"
    if onnx_path.exists():
        return onnx_path
    tmp = OUTDIR / "kokoro_encoder_dyn.onnx"
    onnx.utils.extract_model(FULL, str(tmp), [LN_OUT, "input_ids"], [MATMUL_OUT])
    m = onnx.load(str(tmp))
    g = m.graph
    for i in g.input:
        if i.name == LN_OUT:
            d = i.type.tensor_type.shape.dim
            for k, v in ((0, 1), (1, 128), (2, 128)):
                d[k].Clear()
                d[k].dim_value = v
        elif i.name == "input_ids":
            d = i.type.tensor_type.shape.dim
            d[0].Clear()
            d[0].dim_value = 1
            d[1].Clear()
            d[1].dim_value = 128
    # DFC rejects start-node names starting with '/': rename the hidden input
    HIDDEN = "hidden"
    for i in g.input:
        if i.name == LN_OUT:
            i.name = HIDDEN
    for o in g.output:
        if o.name == MATMUL_OUT:
            o.name = "enc_out"
    for n in g.node:
        for k, x in enumerate(n.input):
            if x == LN_OUT:
                n.input[k] = HIDDEN
        for k, x in enumerate(n.output):
            if x == MATMUL_OUT:
                n.output[k] = "enc_out"
    onnx.checker.check_model(m)
    onnx.save(m, str(onnx_path))
    tmp.unlink(missing_ok=True)
    print(f"[e2] encoder ONNX -> {onnx_path}", flush=True)
    return onnx_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=128)
    args = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    # softmax fallback (faithful): DFC never propagates output_format to these
    # attention softmaxes; claim last-axis = CHANNELS in NHWC (see E3 unblock)
    from hailo_sdk_client.model_translator.exceptions import UnsupportedSoftmaxLayerError
    from hailo_sdk_client.model_translator.onnx_translator import onnx_graph as OG

    _orig_gsi = OG.ONNXGraphNode.get_softmax_info

    def _gsi_last_axis(self):
        try:
            return _orig_gsi(self)
        except UnsupportedSoftmaxLayerError:
            return (1, 3, None)

    OG.ONNXGraphNode.get_softmax_info = _gsi_last_axis

    from hailo_sdk_client import ClientRunner

    onnx_path = encoder_onnx_static()
    calib = np.load(CALIB).astype(np.float32)
    assert calib.shape[1:] == (args.seq, 128), calib.shape

    variants = {
        "plain": ("model_optimization_config(calibration, batch_size=1, calibset_size=32)\n"
                  "model_optimization_flavor(optimization_level=1)\n"),
        "bert": (
            "model_optimization_config(calibration, batch_size=1, calibset_size=32)\n"
            "model_optimization_config(globals, multiproc_policy=disabled)\n"
            "pre_quantization_optimization(equalization, policy=enabled)\n"
            "pre_quantization_optimization(ew_add_fusing, policy=disabled)\n"
            "model_optimization_flavor(optimization_level=1)\n"
            "pre_quantization_optimization(matmul_correction, layers={matmul*}, correction_type=zp_comp_block)\n"
            "model_optimization_config(negative_exponent, layers={*}, rank=0)\n"
            "quantization_param({ew_add*}, precision_mode=a16_w16)\n"
        ),
    }
    manifest = {"seq": args.seq, "calib_n": int(calib.shape[0]), "onnx": onnx_path.name, "variants": {}}
    for name, alls in variants.items():
        hef_path = OUTDIR / f"kokoro_enc_{name}.hef"
        if hef_path.exists():
            print(f"[e2] {name}: HEF exists, skip", flush=True)
            continue
        t0 = time.time()
        r = ClientRunner(hw_arch="hailo10h")
        from hailo_sdk_client.exposed_definitions import Dims

        r.translate_onnx_model(str(onnx_path), f"kokoro_enc_{name}",
                               start_node_names=["hidden"],
                               net_input_format={"hidden": [Dims.BATCH, Dims.WIDTH, Dims.CHANNELS]},
                               net_input_shapes={"hidden": (1, args.seq, 128)})
        print(f"[e2] {name}: parse {time.time()-t0:.0f}s", flush=True)
        # DFC renames start nodes to <net>/input_layerN — introspect for the calib key
        hn = r.get_hn_dict()
        ins = [k for k, v in hn["layers"].items()
               if isinstance(v, dict) and v.get("type") == "input_layer"]
        calib_map = {ins[0]: calib}
        print(f"[e2] {name}: calib key {ins[0]}", flush=True)
        r.load_model_script(alls)
        t0 = time.time()
        r.optimize(calib_map)
        print(f"[e2] {name}: optimize {time.time()-t0:.0f}s", flush=True)
        t0 = time.time()
        hef = r.compile()
        hef_path.write_bytes(hef)
        print(f"[e2] {name}: compiled {len(hef)/1e6:.1f} MB in {time.time()-t0:.0f}s -> {hef_path}", flush=True)
        manifest["variants"][name] = {"hef": hef_path.name, "hef_mb": round(len(hef) / 1e6, 2)}
    (OUTDIR / "ab_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("[e2] DONE", flush=True)


if __name__ == "__main__":
    main()
