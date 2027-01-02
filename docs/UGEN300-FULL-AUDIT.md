# Audit Complémentaire Global `ugen300` — Exécution & Verdicts Mesurés (2027-01-02)

> **Périmètre** : correctifs C++ `pyhailort` 5.5.0 (`C1–C3`), correctifs de justesse SDK (`C4–C7`), câblage des fast-paths Phase 3 (`O2–O5`), multiplexage IPC parallèle GenAI ∥ Non-GenAI (`O1`), et nouvelles fonctionnalités/modèles (`F1–F5`).

---

## 1. Wheel `pyhailort` 5.5.0 reconstruit (C1 + C2 + C3)

- **Artifact** : `_dl/hailort-550/hailort-5.5.0/hailort/libhailort/bindings/python/platform/wheelout/hailort-5.5.0-cp312-cp312-win_amd64.whl` (`476 128` o, `sha256=24e2a4a615fab92d2c108f95496ef4fa0ceb77957bc8b502e37dc85b4b2a1b2f`, MSVC `14.29.30133`, `pybind11==2.13.6`).
- **Patch consolidé** : [`docs/patches/pyhailort-5.5.0-ugen300.patch`](patches/pyhailort-5.5.0-ugen300.patch) (`19` fichiers, `3 074` lignes, régénéré par `scripts/windows/make_pyhailort_patch.sh`).
- **Validation métal propre (`_dl/hailort-550/testvenv` → `.venv`) : `11/11 OK`** :

| Vérification | Résultat | Détail mesuré |
|---|---|---|
| `save_context_is_bytes` | **OK** | `bytes 48.4 MB in 0.35s` |
| `load_context_accepts_bytes` / `rejects_list` | **OK** | `py::buffer` zéro-conversion |
| `roundtrip_kv_payload_identical` | **OK** | `48.4 MB`, `10` octets métadonnées |
| `generate_32_tokens` | **OK** | `33 tokens in 3.41s` |
| **`c1_no_dropped_final_token`** (**nouveau**) | **OK** | `1-tok=2`, **`iter == read_all` (`148 vs 148 chars`)** |
| `p8_save_context_buffer_zero_copy` | **OK** | `ndarray 48.4 MB`, `writeable=False`, **`tracemalloc peak 0.00 MB`**, identique |
| `p8_load_context_accepts_view` | **OK** | vue read-only chargée sans copie |
| `p10_next_token_streaming_gil_free` | **OK** | `25 tokens in 2.64s`, **interpréteur `182 %` libre** (stock `~25 %`) |
| `r8_methods_after_release_raise` | **OK** | `9/9` méthodes lèvent `StatusException(6)` |
| `l5_kv_cache_apis_bound` | **OK** | `update_cache_offset`, `init_cache`, `get_cache_buffers`, `update_cache_buffer` liés |

### Correctifs C++ livrés
- **C1** (`src/llm_api.cpp`) : `read_core()` retourne désormais `READ_TOKEN` si `have_chunk && !token.empty()` **avant** de vérifier `!generating`, supprimant la perte silencieuse du dernier token.
- **C2** (`src/session_api.cpp`, `src/network_group_api.{cpp,hpp}`) : suppression des doubles `gil_scoped_release` et appels C-API Python sans GIL sur `Session::{read,write}` et `ConfiguredNetworkGroup::{read_cache_buffer,write_cache_buffer}` (`write_cache_buffer` accepte désormais `py::buffer` zéro-copie).
- **C3** (`src/quantization_api.cpp`) : sous GCC/Clang, `cpu_has_avx2()` utilise `__builtin_cpu_supports("avx2")` (évite l'erreur `_xgetbv` sans `-mxsave` sur Ubuntu 24.04).

---

## 2. Sonde métal O1 — Parallélisme GenAI ∥ Vision sur le même `VDevice`

Test en direct sur l'ASUS UGen300 (`Llama3.2-1B-Instruct` streaming 33 tokens + `yolov8n` en boucle dans un thread concurrent sur le même `VDevice` `ROUND_ROBIN`) :

| Métrique | Mesure |
|---|---|
| `yolov8n` seul (référence) | `15.8 ms` |
| `LLM` streaming concurrent | `33 tok` en `3.51 s` (**`9.40 tok/s`**, ~`-8 %` vs seul) |
| **`yolov8n` pendant le stream LLM** | **`33` inférences réussies** (`médiane 51.6 ms`, `max 300.2 ms`, **`errs=[]`**) |

Verdict : **gain réel massif sur la latence en charge mixte** (de `3 510 ms` / `15–30 s` bloqués à `~51.6 ms` médiane). Le multiplexeur IPC (`_id` + `send_lock` + `genai_exec(max_workers=1)` + `_worker_request_mux`) est intégré dans [`ugen300/server.py`](../ugen300/server.py).

---

## 3. Correctifs SDK, Fast-Paths & Nouvelles Fonctionnalités livrés

| ID | Fichier(s) | Statut & détail |
|---|---|---|
| **C4** | `ugen300/llm.py` | `_build_snapshot_now()` ne pollue plus le KV-cache auto avec un tour synthétique `"Acknowledge."`. |
| **C5** | `ugen300/server.py` | `_discover_models()` expose les VLMs (`kind: "vlm"`) dans `/v1/models`, `/v1/swap`, `/v1/vlm/analyze`, `/v1/chat/completions`. |
| **C6** | `ugen300/postprocess.py`, `ugen300/server.py`, `ugen300/vision.py` | `decode_yolov8_pose` teste `min < 0 or max > 1` sur toutes les échelles ; `ocr_ctc_decode(..., quant=)` déquantifie la confiance `[0, 1]` ; `upscale`/`restore` utilisent `tile_blend(..., batch_tile_fn=async8)` (avec `np.rint` + rampes de bord `> 0`) ; `_find_ocr_dict` multi-chemins ; verrou sur `VisionEngine._canvas`. |
| **C7** | `ugen300/transcribe.py`, `ugen300/device.py`, `ugen300/embeddings.py`, `ugen300/rerank.py`, `ugen300/vision_shard.py` | `HybridWhisperTranscriber.transcribe` utilise `split_audio_smart` + `join_windows_dedup` ; `note_loaded_hef(..., optimize_memory=)` ; drain DMA sur erreur async (`embed_async`, `rank_async`) ; `ShardDispatcher.infer` saute les shards échoués en passe 2. |
| **O1** | `ugen300/server.py` | Multiplexage IPC `_id` + `genai_exec(max_workers=1)` + `_worker_request_mux` (`vision_infer`, `embed`, `rerank`). |
| **O2** | `ugen300/llm.py`, `ugen300/vision.py`, `ugen300/server.py`, `ugen300/dma.py`, `ugen300/device.py`, `ugen300/transcribe.py`, `apps/multimodal_search.py` | `_save_context_buffer()` zéro-copie + `async_disk=True` sur `_build_snapshot_now` ; `VisionEngine.dequantize_outputs()` avec tampons `out=` réutilisés (0 double-copy) ; `quantize_f32_to_u16` exposé dans `dma.py` ; `dma_array` + AVX2 dans `transcribe.py` et `multimodal_search.py` ; `free_dram_mb()` (`query_performance_stats(1)`) pour `check_oom_guard()` ; compteur silicium `L6` opt-in (`UGEN_HW_LATENCY=1`). |
| **O3** | `ugen300/postprocess.py`, `ugen300/server.py` | `decode_yolov8_pose` avec cache de grille et déquantification paresseuse des seules cellules survivantes ; `tile_blend(..., batch_tile_fn=)` asynchrone. |
| **O4** | `ugen300/server.py`, `ugen300/vision.py`, `ugen300/ws.py` | `cv2.imdecode` dans `_put_rgb` ; suppression `.copy()` SHM worker ; `letterbox` `dst=` direct + padding bandes seules ; `ws._unmask` XOR `uint32` et `_write_frame` sans concaténation. |
| **O5** | `ugen300/rerank.py`, `ugen300/transcribe.py`, `ugen300/stt.py` | `NpuReranker._w_emb` en `float16` (`-23.5 Mo`) ; `_resample` `float32` avec décimation anti-aliasing `2×`/`3×` ; `split_audio_smart` vectorisé. |
| **F1** | `ugen300/llm.py` | `VLMEngine.stream()` + `save_context()` / `load_context()` zéro-copie + `videos=` + `frequency_penalty`/`top_p`/`top_k` harmonisés dans `ask_followup` + invalidation `_hot_image` si `end_status != "LOGICAL_END_OF_GENERATION"`. |
| **F2** | `ugen300/llm.py`, `ugen300/server.py` | Toggle `enable_thinking` par requête (`reasoning_effort="none"` → `False`), isolé dans `_hash_prefix` ; template brut `Gemma4`. |
| **F3** | `ugen300/transcribe.py` | `NativeSpeech2TextTranscriber` (`--stt-backend npu-genai` pour `Whisper-{Tiny,Base,Small,Medium}.hef`) + `format_subtitles` (`SRT`/`VTT`). |
| **F4** | `ugen300/multimodal.py`, `ugen300/postprocess.py`, `ugen300/server.py` | `SigLIP2Embedder` promu dans le SDK (`dma_array` + AVX2 `u16`) ; `decode_yolo_instance_seg` + tâche `instance_seg` (`yolo26s_seg`). |
| **F5** | `scripts/linux/build_pyhailort_wheel.sh` | Script de build Ubuntu 24.04 clé en main du patch consolidé (`C1–C3` inclus). |

---

## 4. Tests & vérifications

- Suite de tests complète : `160` tests (`149` existants + `11` nouveaux dans [`tests/test_full_audit_fixes.py`](../tests/test_full_audit_fixes.py)).
- Validation wheel reconstruit sur métal : `11/11 OK` (`bench/validate_rebuilt_wheel.py`).
- Sonde métal `O1` : `33/33` inférences `yolov8n` exécutées **pendant** le streaming LLM avec `0` erreur.
