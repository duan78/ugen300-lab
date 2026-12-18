# HOST_ONLY.md — Mode sans NPU : tout ce qui tourne sur un host CPU seul

Le module UGen300 sera déplacé sur une **machine beaucoup moins performante**.
Ce document mesure la voie **100 % host (sans NPU)** : `bench/bench_host_only.py`,
résultats dans `bench/results/host_only_full.json` (32 threads) et
`host_only_weak4.json` (émulation machine faible, `OMP_NUM_THREADS=4`).

## Résultats mesurés (18/12/2026)

| Usage | Stack host-only | plein CPU (32 thr) | machine faible (4 thr) |
|---|---|---|---|
| **STT** | faster-whisper **small** int8 CPU (ct2 local `fw_small_ct2`) | 2,3–4,4× RT, WER EN 0–1,7 %, **FR 18–19 %** | 2,7–4,7× RT, mêmes WER |
| STT qualité | faster-whisper **medium** int8 CPU | 0,9–1,9× RT, WER EN 2,3–5,2 %, FR 20,2 % | ~idem |
| **LLM** | **SmolLM2-135M-Instruct** (transformers, FP32 CPU) | **15,4 tok/s** | **23,8 tok/s** |
| Embeddings (RAG) | all-MiniLM-L6-v2 (sentence-transformers CPU) | 652 docs/s | 279 docs/s |
| VAD | énergie numpy | 3,2 ms/clip 60 s | 2,3 ms |
| Vision / VLM / LLM genai Hailo | — | **impossible sans NPU** (les .hef sont du NPU) | idem |

## Recommandation host-only

- **STT** : `faster-whisper` small int8 (`device="cpu", compute_type="int8"`) — meilleur
  compromis qualité/vitesse en pur CPU (FR ~18 % WER à ~3–4× RT). Medium si la qualité
  prime (FR ~20 %, ~1–2× RT). Modèles ct2 déjà téléchargés dans
  `custom_models/_downloads/fw_{small,medium,turbo}_ct2`.
- **LLM** : SmolLM2-135M en transformers FP32 CPU (~15–24 tok/s) — le seul LLM utilisable
  en host-only. Les modèles 1B+ tombent à < 1 tok/s en CPU FP32 (non mesuré, hors scope).
- **RAG** : BM25 (host, gratuit) + MiniLM-L6 CPU pour le dense — NDCG@5 0,474 mesuré sur
  corpus FR technique (voir `rag_hybrid_ndcg.json` ; le reranker cross-encoder CPU est
  lent, BM25 seul gagne).
- **VAD** : énergie numpy, quasi gratuit.
- **Vision/VLM** : rien sans NPU — les .hef Hailo ne tournent que sur le module. Sur un
  host faible, utiliser des modèles ONNX/TFLite CPU (hors scope de ce repo).

## Pipeline voix host-only

`apps/voice_qa.py --host-only` : STT faster-whisper small CPU + LLM SmolLM2-135M
transformers CPU, **zéro NPU**. Mesuré fr_30s (48 s) : STT ~9 s (~5× RT), LLM 20 tok/s,
**total 18,1 s ≈ 2,7× RT de bout en bout** (`apps/voice_qa_hostonly.log`).

## Quand rebrancher le NPU

Dès que le module est sur une machine avec USB 3.0 + 4 Go RAM : `bench/preflight.py
--probe`, puis les configs module-first du README (Parakeet 9–11× RT EN, Whisper-Small
hybride 3,4–4,9× RT FR, LLM 10 tok/s, vision async 2,4–4,5×).
