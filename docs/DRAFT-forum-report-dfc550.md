# DRAFT — forum report (DO NOT POST without Arnaud's explicit go)

> Status: **POSTED 2027-01-01 soir** — soumis sur community.hailo.ai via le compte arnaud_boyer ; **en attente d'approbation modérateur** (1 post pending, flux premier post). Le corps publié est `docs/FORUM-POST-ready.md` (4 failures + 4 asks). Target: community.hailo.ai
> (Dataflow Compiler / Hailo-10H section). Written 2027-01-01 from the UGen300 (Hailo-10H)
> bring-up on Windows + Ubuntu 24.04, DFC `hailo_ai_sw_suite_2026-10:1` (5.5.0), HailoRT 5.5.0.
> Posting step: paste the body into a new topic, drop the repro models + calibration arrays as
> attachments, and link this repo's docs/E2-KOKORO-ENCODER-DFC-5.5.0.md.

---

## Title
Hailo-10H / DFC 5.5.0: four transformer compile failures (quantized-rebuild shape mismatch,
per-head quantization collapse, rank-5 Keras reshapes, level-2 fine-tune collapses on-device)
with float-exact graphs

## Environment
- hw_arch: hailo10h (ASUS UGen300 USB dongle, Hailo-10H)
- DFC: hailo_ai_sw_suite_2026-10:1 container, hailo_virtualenv (SDK 5.5.0), CPU-only host
- HailoRT 5.5.0 (host + device FW 5.5.0)
- Graphs: Kokoro-82M encoder subset (ALBERT-style, 12 layers, hidden 768, head_dim 64,
  seq 128), Moonshine-base encoder (8 MHA blocks, Keras/TF export)
- Calibration: 32 real phoneme-sequence inputs [1,128,128] (also tried 8)
- Float references: onnxruntime FP32, cos gate 1.0000 for every graph below

## Failure 1 — quantized rebuild gives attention-output consumers wrong keras shapes
`translate_onnx_model` parses fine (first build OK), but during optimize the **quantized
rebuild** produces keras shadow shapes `[1,128,128,C]` where the HN says `[1,1,128,C]` for
every attention-output consumer (conv after attention, mul_and_add, LayerNorm…).
`_verify_and_set_hn_io_shapes` raises after ~24 tolerated mismatches. Evidence that the
shadow really runs calibration data: neutralizing the check (monkeypatch) lets build
continue but then fails with BadInputsShape at input_layer1 during calibration.

Neutralized end-to-end, optimization_level=0, the model compiles, and judges diverge:

| judge | cos vs FP32 ref (8 real samples) |
|---|---|
| DFC SDK_NATIVE (float emulation of parsed HN) | 1.0000 |
| DFC SDK_QUANTIZED (DFC's own INT8 model) | 0.840 |
| **compiled HEF on Hailo-10H** | **0.180** (21.8 ms/call) |

The silicon tensor is not the tensor DFC's own quantized emulator computes — i.e. the
tolerated `[1,128,128,C]` vs `[1,1,128,C]` mismatch (extra seq dim in the packed-layout
reshape) is materialized by the compiler. Bias correction (level 1) ran > 6 h on CPU
without finishing (yolov8n-class graphs take ~5 min on the same host).

## Failure 2 — same encoder, per-head formulation: verify passes, quantization collapses
Rewriting the attention tail as per-head ops (`Gather(scores, axis=1, h)` `@`
`Gather(V, axis=1, h)`, 3-D matmul, `Concat(axis=2)` → `[1,128,768]`):
- float cos 1.0000
- **translates with the stock verify check ACTIVE** (first head_dim-64 attention that does)
- but SDK_QUANTIZED emulator: **0.132**, module HEF: **0.157** (26.7 ms)

So on this topology the INT8 quantization itself collapses while float is exact.

## Failure 3 — rank-5 Keras-style exports unmappable
Moonshine-base encoder (TF/Keras export) carries all activations as rank-5 `[B,T,C,1,1]`;
DFC raises `UnsupportedShuffleLayerError` on trivial reshapes such as `[100,416] →
[1,100,416,1,1]` (12+ nodes). A global squeeze pass (drop trailing `[1,1]` from every
Reshape target) passes onnx.checker but breaks ONNX Runtime parity inside the rope
broadcast chain — the export's arithmetic depends on the 5-D padding.

## Failure 4 — optimization level 2 (GPU fine-tune) compiles clean but collapses on-device
MobileNetV4-Conv-Small (timm export, ImageNet eval, 128 images), DFC 5.5.0 with
`model_optimization_flavor(optimization_level=2)` on a cloud T4 (TF 2.19.1 sees the GPU):
parse 2 s, optimize ~10 min, HEF compiles in 88 s — and the pipeline looks healthy:
float parse emulation 128/128 same-class as ONNX Runtime, +normalisation stage 128/128.
On the Hailo-10H module: **0/128 same-class** (complete collapse), while the SAME
`check_hef.py` invocation on the level-1 build of the same graph gives **89/128** in the
same session. Level 2 on a CPU host previously gave 1/128. So the level-2 fine-tune
produces a quantized model that is *worse than useless on silicon* on this
compiler/target pair — consistent with the emulator-vs-silicon divergence of Failure 1
and the per-layer drift below. Result JSON: `bench/results/e7_level2_verdict.json`.

## Context — the same build loses accuracy per layer in LLM compile
Same container, hailo-10h-llm-compiler pipeline, MHA LLaMA checkpoints with head_dim 64,
SDK-NATIVE (float!) last-position logit cosine vs HF: 1 layer = 1.000, 2 layers = 0.99991,
4 layers = 0.9967, 12 layers = 0.973, 30 layers (SmolLM2-135M, full model) = **0.964 at float parse**. On the module (w4a8 base scope), step-0 cos falls
0.9959 → 0.9749 → 0.9603 and greedy argmax diverges from HF already at 2 layers
(vs TinyStories-25M coherent + near-exact on published 5.3.0 numbers).

## Asks
1. Is the `[1,128,128,C]` keras-shape mismatch in the quantized rebuild a known 5.5.0
   issue, and is there a workaround short of an image downgrade?
2. Why does the per-head (transpose-free) formulation quantize to 0.13 while float is 1.0?
3. Is rank-5 `[B,T,C,1,1]` (Keras exports) supported anywhere on hailo10h, or should all
   TF/Keras models be re-exported rank-3?
4. Is the level-2 on-device collapse (0/128 after a clean 128/128 float emulation) a known
   5.5.0 issue? Should level 2 be avoided on hailo10h pending a fix, and do levels 3/4
   (AdaRound) hit the same wall?

## Repro assets (available on request / attached)
- `kokoro_encoder_qkv_masked.onnx` (cos 1.0), `kokoro_encoder_preflat.onnx` (per-head, cos 1.0)
- `kokoro_calib4.npy` (32×[1,128,128] real sequences), FP32 reference outputs
- moonshine `encode_wrapped_static.sim.onnx`, squeeze script + parity failing node
- compiled HEFs + the three-judge table per graph
- level-2 GPU experiment: HEF + alls + `bench/results/e7_level2_verdict.json` (0/128 on-device, control level-1 89/128)
