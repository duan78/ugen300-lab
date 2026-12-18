# Whisper-Small FR fine-tune + pipeline NPU hybride (17-18/12/2026)

## Résultat principal : Whisper-Small hybride sur l'UGen300

`whisper_small_npu_eval.py --model-dir openai/whisper-small --cpu-tail` :
- stem (conv1/conv2+pos) host → **b00_05 NPU INT8** (`wtsm_enc_b00_05.hef`, 39 Mo,
  cos_std 0,97) → **b6–b11 CPU FP32** (le sink ±790 du bloc 6 rend les chunks INT8
  infidèles, cos_std 0,22 même en QuaRot) → `layer_norm` host → décodeur HF CPU.
- **Encodeur : 59 ms/fenêtre 10 s** (vs 253 ms pour le stage A turbo) — `bench/results/stt_whisper_small_fr_npu.json`
- **WER : EN 0–3,5 % ; FR 11–21 % à 3,4–4,9× RT** — meilleur compromis FR rapide du module
  (Whisper-Medium zoo : 19 % WER FR à 1× RT).

## Fine-tune FR (expérience, résultat négatif documenté)

`finetune_whisper_small_fr.py` : LoRA r=16 sur FLEURS FR (3 193 clips ~9 h, parquet lus en
pyarrow + soundfile, torchcodec KO sur venv CPU). 3 epochs → overfit (FLEURS test WER
22,9 % epoch 0 → 44,2 % epoch 2). 1 epoch → 22,8 % FLEURS, mais **pas mieux que le base
sur les clips bench** (FT FR 19–22 % vs base 11–22 %, chunked) : FLEURS = parole lue, nos
clips = spontané. Common Voice (mieux adapté) est gated sur HF. Modèle sauvé dans
`_downloads/whisper_small_fr_lora/`.

## Fichiers

- `export_whisper_small_chunks.py` : export chunks (raw b00_05 + QuaRot 1-bloc b6–b11, d=768)
- `compile_sm_chunk.py` + `scripts/dfc/compile_sm_chunks.sh` : compile DFC (calib 4D `(N,1,500,768)` obligatoire)
- `whisper_small_npu_eval.py` : eval NPU (cos_std + WER + xRT), `--cpu-tail` pour la config hybride
- `eval_fr_bench.py` : WER chunké 10 s sur `bench/audio/*`
