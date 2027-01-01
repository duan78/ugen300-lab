"""Repro 2 (3.3): FLOAT32 + native-UINT8 InferModel coexistence on minilm_l6_v2_fixed.hef.

LOCAL REPRO - do NOT publish externally without Arnaud's explicit approval.

Environment: Windows 11 / HailoRT 5.5.0 / ASUS UGen300 (Hailo-10H, USB-C).
Model: custom_models/_downloads/minilm_l6_v2_fixed/build/minilm_l6_v2_fixed.hef
       (BERT embedder; the HEF exposes native UINT8 inputs/outputs).

Matrix explored (--mode):
  both     : load the FLOAT32 NpuEmbedder InferModel AND a second native-UINT8 InferModel
             in the SAME process (the configuration that crashed 0xC0000409 in the original
             bench_embed_native.py run).
  f32      : FLOAT32 InferModel alone, run_async (control).
  u8sync   : native-UINT8 InferModel alone, sync run() (control).
  u8async  : native-UINT8 InferModel alone, run_async (control).

Outcome of the matrix decides whether the crash is "double InferModel" or "UINT8 run_async"
(feedback loop with bench/bench_embed_native.py, which now runs each phase in a subprocess).

Usage: python bench/repros/repro_double_infer_model_crash.py [--mode both|f32|u8sync|u8async]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

HEF = ROOT / "custom_models/_downloads/minilm_l6_v2_fixed/build/minilm_l6_v2_fixed.hef"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="both", choices=["both", "f32", "u8sync", "u8async"])
    a = ap.parse_args()

    import numpy as np
    from hailo_platform import FormatType

    from ugen300.device import UGenDevice, exit_now

    assert HEF.exists(), f"missing {HEF}"
    dev = UGenDevice()
    dev.open()

    if a.mode in ("both", "f32"):
        # control model: the FLOAT32 NpuEmbedder configuration (ugen300.embeddings.NpuEmbedder)
        im32 = dev.vdevice.create_infer_model(str(HEF))
        for i in im32.inputs:
            i.set_format_type(FormatType.FLOAT32)
        im32.output().set_format_type(FormatType.FLOAT32)
        cm32 = im32.configure()
        dev.keep(im32, cm32)
        b32 = cm32.create_bindings(
            input_buffers={i.name: np.zeros([int(d) for d in i.shape], np.float32)
                           for i in im32.inputs},
            output_buffers={im32.output().name: np.empty(im32.output().shape, np.float32)})
        print(f"[repro] FLOAT32 model configured ({a.mode}); one async job ...", flush=True)
        j = cm32.run_async([b32], None)
        j.wait(30000)
        print("[repro] FLOAT32 async OK", flush=True)

    if a.mode in ("both", "u8sync", "u8async"):
        # second model in the SAME process: native UINT8 I/O (no set_format_type overrides)
        im8 = dev.vdevice.create_infer_model(str(HEF))
        cm8 = im8.configure()
        dev.keep(im8, cm8)
        b8 = cm8.create_bindings(
            input_buffers={i.name: np.zeros([int(d) for d in i.shape], np.uint8)
                           for i in im8.inputs},
            output_buffers={im8.output().name: np.empty(im8.output().shape, np.uint8)})
        print(f"[repro] UINT8 model configured on top ({a.mode}) ...", flush=True)
        if a.mode == "u8async" or a.mode == "both":
            print("[repro] UINT8 run_async() -> if THIS aborts 0xC0000409, the crash tracks "
                  "UINT8 run_async (not the model count)", flush=True)
            j8 = cm8.run_async([b8], None)
            j8.wait(30000)
            print("[repro] UINT8 async OK", flush=True)
        else:
            cm8.run([b8], 10000)
            print("[repro] UINT8 sync OK", flush=True)

    print(f"[repro] mode={a.mode} finished without native abort", flush=True)
    exit_now(0)


if __name__ == "__main__":
    main()
