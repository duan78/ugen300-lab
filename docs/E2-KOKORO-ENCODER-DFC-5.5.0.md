# E2 — Kokoro encoder on DFC 5.5.0: diagnosis log

Tracked copy of `custom_models/_downloads/kokoro_encoder_ab/DFC-ATTENTION-BLOCK-5.5.0.md`
(artifacts stay untracked under `_downloads/`), plus the metal results.

# E2/E3 blocker on DFC 5.5.0 — fused attention matmul quantization wiring

## Symptom
optimize() fails on EVERY graph variant with:
    AccelerasValueError: Inference input shapes [[-1,128,128,768], [-1,128,128,768]]
    for layer <net>/conv5 (the first attention dense) does not match
    HN shapes [[-1,1,128,768], [-1,1,128,768]]

## What was ruled out (17 compile attempts + 4 instrumentation rounds)
- graph variants: unsimplified extraction (translate OK, optimize fails), onnxsim 0.9
  (parse fails on Softmax+Shuffle — Softmax FIXED by the get_softmax_info fallback in
  compile_kokoro_encoder_ab.py), old onnxsim 0.4.36 in the container (cos 1.0, single
  input, MatMul kept 3-D) — ALL hit the same optimize divergence
- optimization level 0 and 1 — identical failure
- breaking the MatMul_1->Transpose_3->Reshape_3 fusion with identity Casts — identical
  (DFC strips identity ops before its attention-pattern detection)
- calibration batch_size 1/32, net_input_format NWC — identical

## Precise mechanism (instrumented)
- _verify_and_set_hn_io_shapes (base_hailo_layer.py:1837) compares the KERAS-computed
  layer input shapes vs the HN translation shapes.
- conv5 verify call #1: keras input_shapes = [[None,1,128,768]] — CORRECT.
- conv5 verify call #2 (quantization-flow rebuild): [[1,128,128,768], (1,128,128,768)] —
  TWO inputs where there was one, with the H dim replaced by seq. The fused attention
  matmul layer's keras re-wiring during the quantization flow produces the wrong shape
  assembly. HN itself is correct — this is a DFC 5.5.0 internal bug (the community
  kokoro HEF was compiled on 5.3.0).

## Next step (the real attention-block rewrite)
Restructure the graph so the batched attention output needs NO fused repack: reshape
the V projection to 2-D [seq, heads*dim] BEFORE the scores x V matmul and produce the
attention output ALREADY flattened to [seq, 768] (permute per-head rows via a
constant permutation MatMul or pre-transposed V layout). The fused layer then
disappears from the HN entirely. Est. effort: a focused session; verified numerically
against kokoro_enc_cpu (cos gate 0.999+) at each step.

## Validated assets on disk (all reusable)
- custom_models/_downloads/kokoro_full/kokoro_calib.npy  — 32 real misaki sequences
- custom_models/tools/make_kokoro_encoder_sim.py         — extraction chain (cos 0.9995)
- /tmp/kokoro_encoder_oldsim_nopow3.onnx (container)     — cos 1.0, single input
- compile_kokoro_encoder_ab.py                           — softmax fallback + A/B alls
- bench_kokoro_tts.py calib phase                        — real-misaki calib builder


## Patch experiment (2027-01-01) — decision data
Neutralizing the verify-check (custom_models/tools/patch_dfc_verify.py, monkeypatch
of base_hailo_layer._verify_and_set_hn_io_shapes) let translate+build proceed past
the 24+ tolerated mismatches (conv5, mul_and_add*, conv7/11/13/17 — all attention-
output consumers, keras [1,128,128,C] vs HN [1,1,128,C]) — and then failed at
calibration INFERENCE: BadInputsShape at input_layer1. This PROVES:
1. the keras shadow model RUNS the calibration data (it is not bookkeeping-only);
2. neutralizing the check is not sufficient — the shadow's internal tensor shapes
   are genuinely wrong and the fix must repair the shape math itself;
3. the wrong hop is in the QUANTIZED rebuild: the quantized softmax/matmul keras
   impls produce [1,128,128,1536] where the HN says [1,1,128,1536] (extra seq dim
   in the packed-layout reshape), which propagates to every consumer.
Next probe: dump compute_output_shape of the quantized softmax/matmul ops
(acceleras/hailo_layers/hailo_matmul.py + the softmax impl) during the rebuild to
locate the exact reshape whose dims double-count the seq. The plain (fp32) shadow
shapes were CORRECT at first build (verify call #1) — the bug is introduced by the
quantization-flow re-wiring only.


## Metal results (2027-01-01) — the compiled HEF diverges from DFC's own quantized model
Graph: `kokoro_encoder_qkv_masked.onnx` (Concat(q,k,v) -> Reshape[1,128,3,12,64] -> Transpose -> 3 scalar
Gathers, score masks, pow3 folded; cos 1.0 in float), calib = 32 real misaki sequences with a batch dim
(`kokoro_calib4.npy` [32,1,128,128]), verify-check neutralized (`custom_models/tools/e2_find_origin.py`).

| Judge | Level 0 (no BC, calib 8) | Notes |
|---|---|---|
| ORT FP32 reference | 1.0 | `kokoro_enc_cpu.onnx` |
| DFC SDK_NATIVE (float emulation of the parsed HN) | **1.0000** (8/8 samples) | the parse of the restructured graph is right; the tolerated keras/HN shape mismatches are harmless in float |
| DFC SDK_QUANTIZED (DFC's own INT8 model) | **0.8398** mean (0.67-0.88) | quantization cost without bias correction |
| Module (compiled HEF, `bench_kokoro_e2_eval.py`) | **0.1802** mean (-0.20-0.32), 21.8 ms | `bench/results/kokoro_e2_eval_level0_nbc.json` |

The module is 0.66 below DFC's own quantized emulation of the same optimized model. The tensor the
compiler lays out is therefore NOT the tensor the quantized emulator computes — which is exactly what
the (neutralized) verify check was refusing: the quantized rebuild gives attention-output consumers
keras shapes `[1,128,128,C]` where the HN says `[1,1,128,C]`. Neutralizing the check lets a HEF come
out, but that HEF is wrong on silicon. **Tolerating the mismatch is not a workaround.**

Status of the level-1 run (bias correction, calib 32): optimize started 2027-01-01 00:31, in Bias
Correction since 00:52 (> 3 h, log silent, process alive). Its cos on the module is the last data point
of the 5.5.0-only route; anything near 0.2 confirms the above, and the remaining options are the
"attention output pre-flattened to [seq, 768]" graph restructure (section above) or a DFC image where
the rebuild is sane (5.3.0 declined for now).

Related: the LLM pipeline shows the same family signature on this DFC build (L0/L1/L3): per-layer error
that accumulates with depth, both in SDK-native float (1 layer 1.000 -> 2 layers 0.99991 -> 4 layers
0.9967 -> 12 layers 0.973) and on the module in w4a8 (step-0 cos 0.9959 -> 0.9749 from 1 to 2 layers).

## Per-head formulation + final freeze (2027-01-01 06:30) — E2 unachievable on DFC 5.5.0
New formulation (`custom_models/tools/e2_preflat_restructure.py`): attention tail as per-head
`Gather(scores,axis=1,h) @ Gather(V,axis=1,h)` (3-D matmuls) + `Concat(axis=2)` -> [1,128,768].
Float cos 1.0000; **translates with the stock verify check ACTIVE** (9 s, first head_dim-64
attention graph to pass the parse untolerated) — so the shape-mismatch bug is specific to the
packed Transpose layout, not to attention on this DFC in general. But:

| Graph | float | SDK_QUANTIZED (DFC's INT8) | module HEF | ms |
|---|---|---|---|---|
| HF original | 1.0 | — (verify raises) | — | — |
| qkv-concat (verify neutralized) | 1.0 | 0.840 | 0.180 | 21.8 |
| per-head gather (verify stock, passes) | 1.0 | **0.132** | **0.157** | 26.7 |

On the per-head topology the quantization itself collapses (DFC's own emulator 0.13), and the
module matches it (0.157) — the compile damage of the qkv graph is gone, but quantization is
broken instead. Conclusion: **no graph formulation yields a faithful Kokoro encoder on this
DFC 5.5.0 build**. The level-1 qkv run (bias correction, killed after 6 h in BC) could not
reach the target anyway: BC fixes layer biases, not the silicon layout error (0.84 -> 0.18 gap).
Remaining paths, all needing Arnaud's decision: 5.3.0 image (declined 2026-12-31), GPU-cloud
DFC (ticket E7), forum report of both bugs (packed-rebuild shapes; per-head quant collapse)
with the minimal repro (pending go). Assets stay on disk: kokoro_encoder_ab/ + /tmp container
copies; tools: e2_preflat_restructure.py, e2_emul.py, bench_kokoro_e2_eval.py.
