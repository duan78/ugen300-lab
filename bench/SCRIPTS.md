# Inventaire des scripts `bench/` (88 fichiers)

Généré 30/12/2026 à partir des docstrings. Classification par rôle ;
les scripts *expérimental* n'ont aucun résultat mesuré dans
`bench/results/` et ne doivent pas être présentés comme fonctionnels.
Les scripts de campagne produisent des JSON sous des noms différents
de leur fichier (ex. `bench_whisper.py` → `stt_whisper_*.json`) :
l'absence de fichier résultat au même nom n'est pas un doublon.
Aucun script de campagne n'a été supprimé : ce sont eux qui ont
produit les 393 fichiers de `bench/results/`.

## Core harness (utilisé par `run_all.py` / les campagnes)

| Script | Lignes | Rôle |
|---|---|---|
| `bench_common.py` | 157 | bench_common.py - shared helpers for the UGen300 benchmark suite. |
| `bench_llm.py` | 105 | bench_llm.py - prefill speed, time to first token and decode speed for one LLM .hef. |
| `bench_vision.py` | 137 | bench_vision.py - latency (ms) and throughput (img/s) for one vision .hef. |
| `bench_vlm.py` | 98 | bench_vlm.py - image prefill, time to first token and decode speed for one VLM .hef. |
| `bench_whisper.py` | 110 | bench_whisper.py - transcription speed and accuracy for one Whisper .hef. |
| `build_master_report.py` | 426 | Aggregate all verified ASUS UGen300 (Hailo-10H) benchmark JSONs into a master report. |
| `generate_benchmark_summary.py` | 125 | UGen300 Benchmark Summary Generator |
| `predict.py` | 90 | predict.py - performance predictor fitted on the UGen300 measurements (AMELIORATIONS §0). |
| `preflight.py` | 163 | preflight.py - 5-second health check before any UGen300 benchmark (AMELIORATIONS §0/§1). |
| `probe.py` | 70 | probe.py - isolates what breaks the UGen300 at inference. |
| `recommend.py` | 159 | recommend.py - automatic model recommender per use-case, generated from bench/results/*.json |
| `run_all.py` | 222 | run_all.py - runs every benchmark, one model per process, then builds the report. |
| `run_zoo_bench.py` | 60 | Run bench_vision.py sequentially on all HEFs in models/zoo_bench/ not yet benchmarked. |
| `smoke.py` | 85 | smoke.py - 2-minute end-to-end smoke test of the UGen300 (AMELIORATIONS §0). |

## Tests (7)

| Script | Lignes | Rôle |
|---|---|---|
| `test_french_model.py` | 75 | Importer les modules nécessaires |
| `test_qwen3_asr_fr.py` | 105 | Test qualité FR de Qwen3-ASR-0.6B sur les clips de référence ugen300-lab. |
| `test_ugen300.py` | 108 | Comprehensive test suite for UGen300. |
| `test_ugen300_integration.py` | 109 | Integration test for UGen300 optimizations. |
| `test_ugen300_mem0_integration.py` | 210 | Test d'intégration UGen300 × mem0 : comparatif embeddings NPU vs Ollama. |
| `test_ugen300_optimizations.py` | 134 | Comprehensive test suite for UGen300 optimizations. |
| `test_vlm_image_recognition.py` | 92 | Charger le modèle |

## Probes ciblées (inférence unique, diagnostic)

| Script | Lignes | Rôle |
|---|---|---|
| `probe_big_512p.py` | 79 | Probe big_512p — ONE inference to characterize an unknown model. |
| `probe_yolov8n_nms.py` | 93 | Probe yolov8n NMS output layout — ONE inference, read-only diagnostic. |
| `tryopen.py` | 21 | tryopen.py - opens the device, loads a model, runs N inferences; prints one line. For polling. |

## LLM / GenAI

| Script | Lignes | Rôle |
|---|---|---|
| `bench_coexist_genai.py` | 126 | bench_coexist_genai.py - GenAI LLM + custom STT HEF + vision HEF concurrently on one VDevice. |
| `bench_genai_100pct.py` | 254 | 100% GenAI & VLM capability benchmarks on ASUS UGen300: |
| `bench_genai_limits.py` | 274 | bench_genai_limits.py - Deep GenAI stress & capability suite on ASUS UGen300 (Hailo-10H). |
| `bench_genai_stress.py` | 140 | bench_genai_stress.py - GenAI stability stress: N successive LLM requests, per-request metrics. |
| `bench_llm_batch.py` | 98 | Add parent directory to path for imports |
| `bench_llm_enhanced.py` | 81 | Enhanced LLM benchmark with batch processing support. |
| `bench_llm_fr.py` | 122 | bench_llm_fr.py - small French knowledge/language/logic probe for one LLM .hef. |
| `bench_power_llm.py` | 126 | bench_power_llm.py - Mesure la puissance pendant l'inférence LLM. |
| `bench_thermal_genai.py` | 141 | bench_thermal_genai.py - sustained GenAI soak: LLM decode throughput + chip temperature. |
| `bench_vlm_llm_pipeline.py` | 169 | bench_vlm_llm_pipeline.py - Pipeline VLM→LLM : image → JSON → réponse. |

## STT / Whisper / Parakeet

| Script | Lignes | Rôle |
|---|---|---|
| `bench_fluid_parakeet.py` | 176 | Benchmark Fluid Speech Pro (Parakeet TDT 0.6B v3, 6 HEFs) on ASUS UGen300. |
| `bench_fluid_parakeet_chunk.py` | 179 | Benchmark Fluid Speech Pro (Parakeet TDT 0.6B v3, 6 HEFs) on ASUS UGen300. |
| `bench_vad_stt.py` | 231 | bench_vad_stt.py - VAD before Whisper, 100 % module (AMELIORATIONS §5 / AUDIT §12, P1). |
| `bench_whisper_multilang.py` | 182 | bench_whisper_multilang.py - Benchmark Whisper sur ES/DE/IT avec clips audio |
| `bench_whisper_penalty.py` | 50 | bench_whisper_penalty.py - effect of repetition_penalty on Whisper-Medium (module): |
| `bench_whisper_scaling.py` | 122 | bench_whisper_scaling.py - splits a Whisper model's processing time into an encoder part |
| `bench_whisper_turbo_cpu.py` | 69 | bench_whisper_turbo_cpu.py - whisper-large-v3-turbo on the HOST CPU (faster-whisper, INT8), |
| `diag_yamnet.py` | 50 | Diagnose yamnet.hef as a VAD: top classes on silence / noise / hum / speech patches, |

## Vision / VLM

| Script | Lignes | Rôle |
|---|---|---|
| `bench_vision_vlm_pipeline.py` | 171 | bench_vision_vlm_pipeline.py - Pipeline vision→VLM : détection → crop → description. |
| `bench_vlm_real_images.py` | 189 | bench_vlm_real_images.py - Benchmark VLM sur images réelles (factures, photos, captures d'écran) |
| `create_vlm_real_assets.py` | 142 | create_vlm_real_assets.py - Crée des images d'exemple pour le benchmark VLM sur images réelles. |

## RAG / embeddings

| Script | Lignes | Rôle |
|---|---|---|
| `bench_embedding_batch.py` | 99 | Add parent directory to path for imports |
| `bench_embedding_enhanced.py` | 60 | Enhanced embedding benchmark with batch processing support. |
| `bench_rag_hybrid.py` | 248 | bench_rag_hybrid.py - production-pattern RAG retrieval quality on the UGen300 (AUDIT §14, challenge #11). |
| `bench_rag_optimized.py` | 108 | Load corpus and questions |
| `bm25_benchmark.py` | 49 | Import the BM25 class from bench_rag_hybrid |
| `bm25_optimized.py` | 64 | Enhanced BM25 benchmark with parameter tuning support. |

## Stress / thermique / coexistence / plafond

| Script | Lignes | Rôle |
|---|---|---|
| `bench_8gb_matrix.py` | 123 | Test real 8 GB LPDDR4X coexistence limits on ASUS UGen300 across LLMs, VLMs, STT, and Vision. |
| `bench_async_pipeline.py` | 128 | bench_async_pipeline.py - deep async pipelining on the UGen300 (AMELIORATIONS Â§2 / AUDIT Â§5). |
| `bench_ceiling_refine.py` | 162 | B2: Affiner le plafond résident sur Linux 5.5.0 |
| `bench_fr_optimization.py` | 229 | bench_fr_optimization.py - Optimisation STT français sur UGen300 |
| `bench_host_loaded.py` | 82 | bench_host_loaded.py - Mesure les performances avec le host chargé à 100% CPU. |
| `bench_host_only.py` | 113 | bench_host_only.py - Host-only (NO NPU) benchmark: what runs on a bare CPU host. |
| `bench_json_retry.py` | 105 | bench_json_retry.py - JSON reliability with parse->retry loop on the module (AUDIT §10, AMELIORATIONS §3). |
| `bench_map_reduce_2048.py` | 164 | bench_map_reduce_2048.py - Map-reduce pour dépasser le cap de contexte 2048. |
| `bench_mixed_load_durable.py` | 142 | bench_mixed_load_durable.py - Charge mixte durable : alternance LLM↔STT↔vision. |
| `bench_multimodel_limits.py` | 134 | bench_multimodel_limits.py - Stress test ASUS UGen300 (Hailo-10H, 8 GB DRAM) multi-model |
| `bench_multinet.py` | 99 | bench_multinet.py - one HEF with 2 networks joined vs 2 separate HEFs (AUDIT §4, challenge #6). |
| `bench_multiprocess.py` | 127 | bench_multiprocess.py - can two host processes share the UGen300? (AUDIT §4, challenge #5) |
| `bench_multistream.py` | 168 | Multi-stream async queue scaling & 30s heterogeneous concurrent NPU pipeline test. |
| `bench_single_session.py` | 323 | bench_single_session.py - the whole benchmark in ONE device session. |
| `bench_thermal_soak.py` | 106 | bench_thermal_soak.py - sustained-load soak test (AUDIT §6 / §17, challenge #14). |
| `bench_ttft_cold_warm.py` | 104 | bench_ttft_cold_warm.py - Mesure TTFT (Time To First Token) froid vs chaud. |
| `bench_usb_conditions.py` | 90 | bench_usb_conditions.py - Vérifie les conditions USB du module. |
| `fit_scaling.py` | 55 | fit_scaling.py - encoder/decoder cost split of the Whisper models, read from the lines |
| `fix_wer_existing.py` | 31 | fix_wer_existing.py - recompute the word error rates of stored Whisper results with the |

## Expérimental — aucun résultat mesuré (voir README)

| Script | Lignes | Rôle |
|---|---|---|
| `advanced_cache.py` | 137 | Advanced caching for UGen300 with model reuse. |
| `advanced_optimizer.py` | 152 | Advanced optimization framework for UGen300. |
| `backtesting_framework.py` | 170 | Comprehensive backtesting framework for UGen300. |
| `batch_processor.py` | 105 | Production-ready batch processing for UGen300. |
| `caching_benchmark.py` | 109 | Caching implementation for UGen300 benchmarks. |
| `continuous_improvement.py` | 182 | Continuous improvement framework for UGen300. |
| `continuous_improvement_automation.py` | 172 | Continuous improvement automation for UGen300. |
| `hardware_optimizer.py` | 109 | Hardware constraint optimization for UGen300. |
| `llm_enhancer.py` | 160 | LLM enhancement framework for UGen300. |
| `memory_profiler.py` | 101 | Memory profiling for UGen300 benchmarks. |
| `model_selector.py` | 92 | Model selection logic for UGen300. |
| `performance_monitor.py` | 106 | Advanced performance monitoring for UGen300. |
| `scientific_validator.py` | 166 | Scientific validation framework for UGen300 performance claims. |
| `streaming_generator.py` | 62 | Streaming generation for UGen300. |
| `text_ia_benchmark.py` | 113 | Text IA benchmarking for UGen300. |
| `ugeng300_monitor.py` | 219 | UGen300 Real-Time Monitoring Dashboard |
| `ugeng300_scheduler.py` | 147 | UGen300 Automated Benchmark Scheduler |
| `web_research_validator.py` | 136 | Web research integration for UGen300 performance validation. |
