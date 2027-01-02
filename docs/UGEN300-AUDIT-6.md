# UGen300 — Audit complémentaire n°6 : état de l'audit 5, régressions, nouvelles pistes (2027-01-02)

**Base** : `main` = `d9680aa` (5 commits depuis `ac36352`, base de l'[audit 5](UGEN300-AUDIT-5.md)). **Suite** : 194 tests OK (2 skip, 55,8 s, `MOCKUGEN=1`). **Module** : ASUS UGen300 `usb/002:001`, fw 5.5.0 ; wheel reconstruit `_pyhailort.cp312-win_amd64.pyd` sha256 `e5b6455b…` validé **11/11** sur le module pendant cet audit (`_tmp/audit6/validate_wheel.log`, exit 0).

**Marques** : ✅ reproduit pendant cet audit (métal ou sans matériel, script dans `_tmp/audit6*/`) · 📖 confirmé par lecture croisée · 🤖 rapport d'agent, preuve citée puis relue · 🔬 à mesurer sur le module.

**Méthode** : diff complet `ac36352..HEAD` lu (server 1 661 l., core 376, STT/vision 295, patch + tests 953) ; quatre agents en lecture seule (binding, vision + tests, STT + inventaire, infra) ; 17 sondes sur un vrai serveur privé (port 8712, Llama-1B, clé API ; jamais le serveur 8499) ; repros sans matériel pour les hypothèses nouvelles. Chaque « appliqué » a été revérifié dans le code, pas dans les messages de commit.

## 1. Synthèse — ce qu'il faut savoir

| # | Constat | Gravité | Preuve |
|---|---|---|---|
| 1 | **B-01 (use-after-free dans `run_async` sans callback) n'est toujours pas appliqué.** | P0 | 🤖 B6-02, `infer_model_api.cpp:516-556` |
| 2 | **Le binding reconstruit a introduit deux régressions** : courses `release()` ∥ `abort()`/`next_token()`/`generation_status()` (déréférencement nul garanti dans un ordre d'exécution) et `read(0)`/`next_token(0)` qui renvoient toujours « timeout » sans appeler HailoRT. Le validateur 11/11 ne couvre pas ces chemins. | P0/P1 | 🤖 B6-03, B6-04 |
| 3 | **Le wheel 12:25 a été installé dans `.venv` sans la porte « venv propre d'abord »** (installé 8 s après le build ; `testvenv` contient encore le wheel 12:04) ; le validateur ne persiste aucun JSON ; `build_pyhailort_wheel.bat` annonce un sha et « 10 checks » périmés. | P1 (processus) | 🤖 B6-01 ; ma passe 11/11 couvre l'après-installation, pas la porte d'avant |
| 4 | **S-05 est à moitié câblé** : le handler `cancel` existe dans le worker mais **aucun code du superviseur ne l'envoie** ; l'abort global reste. Mesuré : une déconnexion en non-stream laisse le NPU décoder ≥ 23 s pour personne ; une complétion orpheline tourne 25 s ; un 2ᵉ chat attend 15,3 s sans un seul octet. | P0 | ✅ §2, 📖 `server.py:1231-1245` vs `3019-3035` |
| 5 | **Un client peut tuer le worker** : `tools: "pas-une-liste"` → `worker fatal` → `/health` 503 → respawn au coup suivant. La branche `prefix_messages` + `tools` (S-04) n'est toujours pas conditionnée à l'absence de `tools`. | P0 | ✅ §2 P11 ; 📖 `llm.py:759-780` |
| 6 | **Validation d'entrée absente** : `top_k: 0`, `top_p: 1.5`, `seed: -5`, `stop: [1,2]`, `messages: []` → 500 ; `messages: "chaîne"` → **aucune réponse HTTP** (thread handler tué). | P1 | ✅ §2 P11 |
| 7 | **R-05 ne rejette rien** : un prompt de 9 601 jetons (contexte 2 048) → HTTP 200, contenu `"\n"`, `finish_reason: "length"`, **34 s** de NPU. | P1 | ✅ §2 P4 |
| 8 | **R-04** : `/v1/swap` vers un HEF non-GenAI tue le worker sain **avant** de valider la cible → 500 avec un statut brut (`65`), `/health` 503, retour en 5,9 s au chat suivant. | P1 | ✅ §2 P12 |
| 9 | **Deux régressions HTTP** : `Handler.timeout = 60` ferme les WebSocket `/v1/ws/live` inactives au bout de 60 s ; en `stream=true`, une 2ᵉ réponse HTTP brute est écrite **dans le corps 200** quand `chat_stream` lève (modèle inconnu, timeout). | P1 | 🤖 I6-2, I6-5 ; 📖 `server.py:3853-3863` puis `3961-3969` |
| 10 | **Tableau de bord incohérent avec l'auth et la santé** : `/v1/clock` et `/v1/abort` partent sans `authHeaders()` → 401 dès qu'une clé est définie ; `/v1/telemetry` renvoie 200 `active_model: None` quand le worker est mort → badge « idle » **vert** pendant que `/health` est 503. | P1 | ✅ 401 sans clé ; 📖 `server.py:226, 353, 235-236, 2959-2960` |
| 11 | **S-03** : `/v1/audio/translations` ne traduit **pas** avec le backend `host` (c'est le défaut auto dès que `faster_whisper` est installé) — le payload hôte oublie `task` ; `npu-ct2`/`npu-turbo-ct2`/`npu-hybrid` non plus. Seuls `npu-genai` et `mock` traduisent. | P0 fonctionnel | 📖 `server.py:2902`, `stt.py:201` |
| 12 | **S-16** : la détection « sortie en [0, 1] » dépend du contenu de chaque tuile → tuile sombre × 255, tuile avec une valeur négative → noire ; la 2ᵉ moitié (petites images) n'est pas faite. | P1 | ✅ `repro_post_tile.py` |
| 13 | **S-13** : les processus attachés à l'arène ne détectent pas un descripteur périmé ; deux requêtes STT concurrentes → `stt_out_arena.free_all()` pendant la lecture de l'autre → corruption **silencieuse**. | P1 | 🤖 J1-6 (repro sans matériel) |
| 14 | **S-09** : `all(cand)` désactive la déduplication dès qu'une ponctuation détachée (`!`, `?`, `—`, `+`) tombe dans le recouvrement — régression sur le français. | P1 | 🤖 J1-2 (repro) |
| 15 | **Tests** : 19 tests nouveaux pour ~60 corrections ; 6 ne peuvent pas échouer si on annule la correction ; R-05 est structurellement non testable en mock. | P1 | §6 |
| 16 | **Docs** : `bench/check_readme_numbers.py` échoue (exit 1, compteur 503 vs 504 JSON) ; README « 175 tests » (réel 194) ; deux liens morts vers `PERF_PLAN.md` / `REMAINING_WORKSTREAMS.md`. | P2 | 🤖 I6-12 ; ✅ grep |
| 17 | **Cœurs de correction vérifiés** (détail §4) : S-01 clock par IPC (métal ✅), S-07, S-10 cœur, S-11, S-14, S-15, S-17, S-20, S-24, R-08, R-14, P-01, P-02a, P-03, P-05, P-07, P-17, B-03, B-09 (partie AVX2, désassemblée), B-10 (`status_code`). Seuls 16 items sont entièrement clos (bilan chiffré). | — | §4 |

**Bilan chiffré** : 99 items d'audit 5 → **16 appliqués** (S-01, S-07, S-08, S-11, S-14, S-15, S-17, S-24, R-08, R-14, R-27, P-03, P-05, P-07, P-17, B-03), **54 partiels** (dont 6 avec régression : S-09, S-16, S-18, S-21, R-01, B-02), **29 non appliqués** (R-04, R-06, R-10, R-11, R-15, R-17–R-21, R-23, R-29, R-30, P-10–P-13, P-15, B-01, B-05, B-07, B-08, B-11, B-12, B-15, D-01, D-04, D-06, D-11). Les non appliqués se concentrent dans les fichiers jamais touchés (`ws.py`, `vision.py`, `vision_shard.py`, `rerank.py`, `embeddings.py`, `dma.py`, `hef.py`, scripts Linux/CI) et les fonctionnalités D.

## 2. Sondes sur le module (faites pendant cet audit)

Serveur privé `python -m ugen300.server --model Llama3.2-1B-Instruct.hef --port 8712 --stt-backend mock --api-key audit6key`, un seul processus sur le module à la fois, arrêt propre par `taskkill /T`. Script : `_tmp/audit6/probe_module.py`, `probe_module2.py` ; résultats `_tmp/audit6/probe_module*_results.json`, `validate_wheel.log`.

| Sonde | Résultat | Verdict |
|---|---|---|
| `validate_rebuilt_wheel.py` (11 vérifications) | save 48,4 Mo en 0,35 s ; round-trip KV identique (10 octets de métadonnées) ; `save_context_buffer` zéro-copie (peak tracemalloc 0) ; interpréteur 182 % pendant le stream ; 9 méthodes après `release()` → statut 6 ; API KV liées | ✅ binaire installé validé |
| `/v1/clock` 300 / 450 / 600 / 333 | 200 `ok` + `nnc_mhz` reflété dans `/v1/telemetry` ; 400 sur 333 ; worker intact | ✅ S-01 |
| Auth surface | `/health` sans clé 200 ; `/metrics` sans clé **200** ; `/v1/models` mauvaise clé 401 ; `/v1/clock` sans clé **401** ; `X-Request-Id` présent | ⚠ `/metrics` ouvert, boutons dashboard sans clé |
| `/v1/tokenize` | court → 9 jetons ; 9 601 jetons en 29 ms ; forme `{"messages": …}` → **200 `count: 0`** | ⚠ piège silencieux |
| Chat de référence | 5 chunks, TTFB 869 ms, `stop` | ✅ |
| **P4** prompt de 9 601 jetons, `max_tokens` 50 | 200, 1 chunk `"\n"`, `finish_reason: "length"`, **34,35 s** ; worker vivant, chat suivant OK | ⚠ R-05 partiel |
| **P5** `/v1/tokenize` ×3 pendant un stream actif (dont un de 9 601 jetons) | 27 / 29 / 18 ms ; stream intact (62 chunks, `stop`) ; santé 200 | ✅ pas de conflit observé |
| **P6** déconnexion mid-stream (cas normal) | `/health` 200 à chaque 0,5 s pendant 4 s ; `recover_count` 0 → 0 ; `busy` retombé en < 0,1 s ; chat suivant TTFB 1,16 s | ✅ abort propre |
| **P7** `/v1/completions` (250 jetons) dont le client part à 0,3 s, derrière un chat | après la fin du chat : `busy True, inflight 1` pendant **25 s** | ⚠ travail orphelin |
| **P9** chat non-stream (300 jetons), client parti à 1,5 s | `busy True` pendant ≥ 23 s (jusqu'à la fin de la génération) | ⚠ aucune annulation en non-stream |
| **P10** deux chats simultanés (150 + 16 jetons) | 1ᵉʳ : 145 chunks / 15,4 s ; 2ᵉ : TTFB **15,35 s**, `inflight` 0 pendant l'attente | ⚠ file invisible |
| **P11** `tools` au tour 2 (contexte non frais) | 200 en 3,8 s, `recover_count` 0 | ✅ S-04 (branche `clear`) |
| **P11** `tools: "not-a-list"` | 500 `worker fatal: HailoRTException: tools must be a list of dicts` ; `/health` **503** ; respawn au coup suivant (`recover_count` 1) | ⚠ S-18 |
| **P11** `top_k: 0`, `top_p: 1.5`, `seed: -5`, `stop: [1,2]`, `messages: []` | 500 (`HailoRTInvalidArgumentException` ×3, `TypeError` pybind11 qui fuit la signature, `TypeError: object of type 'int' has no len()`) | ⚠ S-21 |
| **P11** `messages: "chaîne"` | connexion fermée sans réponse ; traceback `AttributeError` à `server.py:979` (`_extract_vision_request`) | ⚠ S-21 |
| **P11** `temperature: -1`, `frequency_penalty: 10`, `max_tokens: 0`, `enable_thinking: "yes"` | 200, acceptés silencieusement | ⚠ bornes non validées |
| **P12** `/v1/swap` vers `models/**/yolov8n.hef` | 1,63 s → 500 `Worker init error: {'event': 'error', 'error': 'HailoRTStatusException: 65'}` ; `/health` 503 (`worker_alive: False`, `stt_ready: False`, `active_model` encore Llama) ; chat suivant : respawn 5,9 s (TTFB 5,1 s, `recover_count` 1) | ⚠ R-04 |

Le module est resté sain du début à la fin (`hailortcli scan` → `usb/002:001`, aucun reset nécessaire). Aucune récupération n'a eu lieu hors celles déclenchées exprès (P11 `tools`, P12).

## 3. Corrections de l'audit 5 encore ouvertes ou régressives — détail

Les items « ⚠ partiel » et « ⚠▸ partiel avec régression » du §4 qui méritent plus qu'une ligne de table. Priorité dans l'ordre : 6-C01, 6-C02, 6-C08 et 6-C05 d'abord.

### 6-C01 · S-05 : `cancel` jamais envoyé, abort global conservé — P0 ✅
Le worker sait annuler par requête (`server.py:1231-1245` : `queued_futures`/`active_rid`, `future.cancel()` + `done/cancelled`, `engine.abort()` si même `_id`) mais **aucun site du superviseur n'émet `{"cmd": "cancel"}`** ; `chat_stream` (`3019-3035`) et `vlm_stream` (`2628`) gardent `self.abort()` (pipe global) + drain de 3 s + `_stop_worker_unlocked()`. `complete` (`1313`), `vlm_followup` (`1674`) et `vlm_analyze` ne sont ni dans `queued_futures` ni dans `active_rid`.
- **Effet mesuré** : P7 (complétion orpheline 25 s), P9 (non-stream : NPU jusqu'à `max_tokens`), P10 (2ᵉ client muet 15,3 s ; `GEN_FIRST_LINE_TIMEOUT_S` = 300 s compte l'attente en file). Reste théorique : un abort émis pendant qu'une opération GenAI multiplexée tourne coupe **la requête d'un autre client**, puis le drain de 3 s échoue si le chat repart → worker tué (🔬).
- **Correctif** : (a) dans les deux `finally`, écrire `{"_id": rid, "cmd": "cancel", "target_id": rid}` sur stdin au lieu du pipe ; (b) soumettre `complete`/`vlm_followup`/`vlm_analyze` via le même mécanisme ; (c) événements `queued`/`started` + heartbeat SSE `: ping` toutes les 10 s, chrono de première ligne relancé sur `started` ; (d) en non-stream, sonder le socket (`select`/`MSG_PEEK`) pour annuler dès le départ du client ; (e) `_worker_request_mux` : si le client est parti, envoyer `cancel` au lieu d'attendre `timeout_s`.
- **Vérification** : P7/P9/P10 reproduits avec `busy` qui retombe < 1 s après la déconnexion ; 2ᵉ client reçoit `queued` en < 100 ms.

### 6-C02 · S-18 : `_is_hailo_fatal` tue encore le worker sur des erreurs client — P0 ✅
`server.py:396-409` exclut 4 classes par nom mais toute autre `Hailo*` reste fatale : `HailoRTException` générique (mêmes statuts 91/92 HEF corrompu/non supporté), `HailoRTInvalidOperationException`, `HailoRTTimeout`. `status_code` (B-10) n'est pas consulté. **P11 : `tools: "str"` → `os._exit(1)`** → 503 + respawn ≈ 6 s (20 s+ sur un 8B), requêtes en cours tuées, KV et moteurs vision perdus.
- **Correctif** : décider sur `getattr(e, "status_code", None)` d'abord (non fatal : 4, 79, 91, 92, 94, 95 et tout statut d'argument ; fatal : 62, 71, 74, 77, 81, 96, 97, 98), nom de classe en repli ; une `HailoRTException` **sans** statut (validation Python/C++ côté binding) n'est jamais fatale ; valider `tools` (liste de dicts) côté superviseur → 400. Même travail dans `is_transient_error` (`device.py:48-57`) : statuts 73, 77, 96, 97.

### 6-C03 · Validation des paramètres : 500 et crash au lieu de 400 — P1 ✅
Aucune validation de schéma avant envoi au worker. P11 : `top_k: 0` / `top_p: 1.5` → `HailoRTInvalidArgumentException` (500) ; `seed: -5` → `TypeError` pybind11 avec la signature C++ dans le message ; `stop: [1,2]` → `TypeError: object of type 'int' has no len()` ; `messages: []` → 500 ; `messages: "chaîne"` → `AttributeError` (`server.py:979`, dans `_extract_vision_request`) → thread handler tué, connexion fermée sans réponse. 🤖 I6-5 : idem `max_tokens`/`temperature` non numériques, `top_n` non numérique sur `/v1/rerank`, racine JSON non-dict.
- **Correctif** : une fonction `validate_chat(body)` (types, bornes `0 < temperature ≤ 2`, `top_p ∈ ]0,1]`, `top_k ≥ 1`, `seed ≥ 0`, `stop: list[str]`, `messages: list[dict]` non vide, `tools: list[dict]`) → 400 `{"error": {"message", "type": "invalid_request_error", "param": "top_k"}}` ; enveloppe unique pour toutes les routes.

### 6-C04 · R-05 : le débordement de contexte n'est pas refusé — P1 ✅
`llm.py:663-671` et `851-861` : `avail = max(1, …)` → `max_tokens` silencieusement ramené à 1 et **le prompt entier est quand même soumis** à HailoRT. Mesuré : 9 601 jetons → 200 `"\n"` après 34 s. Le compte ignore les jetons de template et le schéma `tools` (300–1 000 jetons) ; `max_tokens ≤ 0` est remonté à 1 ; `VLMEngine` n'a aucune garde ; +1 à +2 RPC USB par requête (`tokenize`, `get_context_usage_size`).
- **Correctif** : si `est_in + base_ctx > max_ctx − 16` → `ContextLengthError` → **400 `context_length_exceeded`** avant tout appel NPU ; signaler `max_tokens_clamped` dans `ugen300_stats` ; ne compter `tokenize` que si `len(texte)//3 + max_tokens > max_ctx − 256` ; mettre en cache le compte du préfixe système (constant par modèle).

### 6-C05 · S-16 : heuristique dépendante du contenu — P1 ✅ (`_tmp/audit6/repro_post_tile.py`)
`server.py:804-805` : `if max ≤ 1.0+1e-4 and min ≥ -1e-4: a *= 255`. Deux modes de panne reproduits : (1) tuile sombre d'un modèle [0,255] (`{0, 0.4, 0.9}`) → `{0, 102, 230}` au lieu de `{0, 0, 1}` ; (2) modèle [0,1] avec **une** valeur négative (−0,004, brute 0 avec `zp = 1`) → pas de rescale → tuile `{0,1,0,0,1,1}` au lieu de `{0,229,51,0,255,178}` → blocs noirs au milieu de tuiles correctes. 2ᵉ moitié non faite : une entrée plus petite que la tuile est encore agrandie par `prepare_image` puis renvoyée à la taille du canvas (`808-826`).
- **Correctif** : décision **statique par modèle** depuis `output_quant` : `(255 − zp) × scale ≤ 2` ⇒ sortie [0,1] (les HEF [0,1] ont `255·scale ≈ 1`) ; sinon pas de rescale ; + pad (scale ≤ 1) puis recadrage `[:nh·s, :nw·s]`.

### 6-C06 · Tableau de bord : deux `fetch` sans clé, santé fausse — P1 ✅/📖
`server.py:226` (`/v1/clock`) et `353` (`/v1/abort`) n'utilisent pas `authHeaders()` → 401 avec une clé (mesuré : `/v1/clock` sans clé → 401). `refresh()` (`230-252`) lit `/v1/telemetry` qui, worker mort, renvoie 200 avec `active_model: None` (`2959-2960`) → « idle » + `badge ok` (vert).
- **Correctif** : `headers: authHeaders({...})` aux deux endroits ; dans `refresh()`, appeler `/health` (ou ajouter `worker_alive` à la réponse de télémétrie) et afficher « worker arrêté » en rouge ; `/v1/ws/live` sans fallback de jeton navigateur (`?token=` ou `Sec-WebSocket-Protocol`) — 🤖 I6-3.

### 6-C07 · R-04 : le swap tue le worker avant de valider la cible — P1 ✅
`swap_model` (`2294-2312`) : `_stop_worker_unlocked()` puis `_spawn_worker_unlocked(target)` ; `_known_model_path` (`2064-2071`) accepte tout chemin existant. P12 : HEF vision → 500 `HailoRTStatusException: 65` (statut brut : `LLM.__init__` n'est pas couvert par `ExceptionWrapper`, 🤖 B6-10), `/health` 503, `stt_ready: False`, retour en 5,9 s au coup suivant. 🤖 I6-6 : un swap échoué laisse aussi `self.lora_name` écrasé.
- **Correctif** : valider avant d'arrêter — suffixe `.hef`, sous `models/` (ou allowlist), `HEF(path)` se parse sans device et le réseau est GenAI ; restaurer `(active_path, lora_name)` sur échec ; enveloppe OpenAI + nom du statut ; restreindre `model` des requêtes à la liste `/v1/models`.

### 6-C08 · S-03 : `task` perdu sur la plupart des backends — P0 fonctionnel 📖 🤖 J1-4
Matrice `/v1/audio/translations` : `mock` ✅, `npu-genai` ✅ (`server.py:2927` → `transcribe.py:565-576`), **`host` ✗** (payload `2902` sans `"task": task` alors que `FasterWhisperTranscriber.transcribe(task=)` et `_stt_worker_main:1923` le supportent), `npu-ct2`/`npu-turbo-ct2` ✗ (`task` abandonné en `2663/2700/2819/1958`, `decode_windows` `transcribe.py:479`, `transcribe_id` codé `stt.py:201`), `npu-hybrid` ✗ (`transcribe.py:337` sans `task`, `361` codé). Aucun backend ne renvoie 400.
- **Correctif** : `"task": task` en `2902` (une ligne, récupère le défaut auto) ; propager `task` jusqu'à `CTranslate2WhisperDecoder` (`self.translate_id = tok("<|translate|>", 50358)`) ; 400 `unsupported_task` si le backend ne sait pas traduire.

### 6-C09 · S-19 : chemin STT hôte sans arrêt sur timeout — P1 📖
`server.py:2914-2917` : `queue.Empty` → `WorkerTimeout` sans `_stop_stt_worker_unlocked()` (fait en `2719`, `2834` pour les autres chemins) → la réponse tardive reste dans `_stt_q` et est servie à la requête suivante ; EOF (`line is None`) sans nettoyage ; `stt_ready` reste `True` après plantage. 🤖 J1-7 : le `pump()` écrit dans `self._stt_q` **attribut** → un ancien pump peut pousser `None` dans la file du worker neuf ; `_stt_worker_main` n'échoe jamais `_id`.
- **Correctif** : même traitement qu'en `2719` ; `q` locale capturée par le pump ; `_id` sur l'IPC STT.

### 6-C10 · S-09 : `all(cand)` casse la dédup française — P1 🤖 J1-2
`stt.py:77, 101` : tout jeton réduit à vide par `_norm_word` (ponctuation détachée `! ? : ; — +`) invalide le n-gramme entier. Repro : `["Bonjour ! Les trois dernières semaines", "! Les trois dernières semaines suivantes"]` → recouvrement **non** retiré. Le CJK/Japonais non segmenté ne déduplique pas non plus (`split()`).
- **Correctif** : faire correspondre les n-grammes sur le flux des jetons **non vides** en mémorisant leurs indices d'origine ; repli par préfixe/suffixe de caractères quand une fenêtre n'a pas d'espace.

### 6-C11 · S-13 : arène STT — attacheurs aveugles, course `free_all()` — P1 🤖 J1-6
`ipc.py:151-159` : `_live`/`_gen` vivent dans le heap du créateur ; le worker NPU (`server.py:1064`) et le STT (`1874, 1948`) s'attachent avec `create=False` → `attacher.get(descripteur_périmé)` renvoie les octets d'un **autre** payload sans erreur (repro). `_stt_transcribe_batch` relâche `_acquire_read()` (`2698`) **avant** `_stt_lock` (`2710`) : une 2ᵉ requête passe, `stt_exec` est libre, `stt_out_arena.free_all()` (`1433`) écrase les offsets que le processus STT lit encore. `extra_arenas` fuit toujours 32 MiB par respawn (`1895, 1950`).
- **Correctif** : compteur de génération atomique (ou en-tête `(gen, n)` par slot) dans une page d'en-tête du segment partagé, validée par `get()` des deux côtés ; un `_stt_job_lock` couvrant encode **et** décodage d'une requête ; fermer l'ancienne arène à l'arrivée d'un nouveau nom.

### 6-C12 · S-12 : repli massif au-delà de 13 fenêtres — P1 🤖 J1-5
`wait_s = 0` a supprimé les 5 s d'attente morte, mais aucun anneau/acquittement : fenêtre turbo `[1,500,1280]` float32 = 2,56 Mo → 13 dans 32 MiB. Clip turbo de 10 min (~60 fenêtres) : 47 fenêtres en JSON base64 (306 MiB de trafic pipe, ~1,8–2,2 s CPU mesurées) ; en **batch**, la 14ᵉ fenêtre déclenche `ArenaFull`, **jette les 13 descripteurs déjà posés** (`1439-1445`) et envoie les 60 fenêtres en **une seule ligne JSON de ~205 Mo** (×3 processus, > 1 Go de RAM transitoire).
- **Correctif** : anneau de 4 slots + acquittement par fenêtre décodée ; en batch, paquets de ≤ 12 fenêtres.

### 6-C13 · SSE : 2ᵉ réponse HTTP brute dans le corps 200 — P1 🤖 I6-5, 📖
`server.py:3853-3859` envoie `200` + en-têtes SSE **avant** `sup.chat_stream(req)` (`3863`) ; `ModelNotFoundError`/`WorkerTimeout`/`RuntimeError` tombent dans `3961-3969` → `_send_json(404/504/500)` écrit une ligne de statut complète dans le flux. Repro agent : `status=200, CT=text/event-stream, body=b'HTTP/1.1 404 Not Found\r\n…'`.
- **Correctif** : `require_model_path` avant `send_response(200)` ; après les en-têtes, toute erreur devient un événement SSE `{"error": …}` puis `[DONE]`.

### 6-C14 · `Handler.timeout = 60` ferme les WebSocket inactives — P1 🤖 I6-2
`StreamRequestHandler.setup()` pose `settimeout(60)` ; `/v1/ws/live` ne le retire pas → `TimeoutError` sur `recv` attrapé par `except (ConnectionError, OSError)` (`3255`) → fermeture après 60 s sans message. Le même `TimeoutError` n'est **pas** attrapé dans les boucles SSE (`3821, 3890` : seul `BrokenPipeError`/`ConnectionResetError`).
- **Correctif** : `self.connection.settimeout(None)` (ou ping WebSocket) après l'upgrade ; attraper `TimeoutError`/`OSError` dans les boucles SSE ; sémaphore `--max-connections` (503) car `ThreadingHTTPServer` crée un thread par connexion sans plafond.

### 6-C15 · D-02 : `tool_calls` — format Llama et streaming absents — P2 📖
`server.py:3914-3934` + `llm.py:157` : seul `<|python_tag|>{"name":…,"arguments":…}`/`{"name","arguments"}` est analysé (non-stream). Llama `{"type":"function","name":…,"parameters":…}` reste du texte ; aucun `delta.tool_calls` en streaming ; `content` garde le JSON brut quand `tool_calls` est émis ; pas de `tool_choice`.
- **Correctif** : accepter les trois formes (clés `parameters`/`arguments`, enveloppe `type`) ; en streaming, accumuler et émettre `tool_calls` dans le chunk final ; `content: None` quand `tool_calls`.

### 6-C16 · Divers serveur (petits correctifs) — P2
- `_VISION_TASKS_CATALOG["segment"]` annonce encore `yolo26s_seg` (`server.py:437`) alors que le défaut est `yolo26s_sem` (`416`).
- `/v1/tokenize` : `messages` → `count: 0` (✅) ; le compte se fait sur le texte brut sans template ; renvoie `[]` sans erreur si le moteur n'a pas `tokenize`. → 400 si ni `text` ni `messages` ; appliquer le template pour `messages` ; exposer `prompt_tokens` + marge.
- `/v1/completions` : `stream_raw(clear=True)` + `_context_dirty = True` (`llm.py:659, 701`) → la continuation incrémentale de la conversation chat suivante est perdue (📖). → documenter, ou `save_context`/`load_context` autour (0,35 s / 0,30 s avec le binding actuel).
- SSE sans `usage` : seul `finish_reason` est émis (`3875-3886`) ; pas de `stream_options.include_usage`, pas de chunk de rôle initial, pas de `ugen300_stats` en stream (D-11).
- `/v1/swap` et `/v1/clock` renvoient `{"error": "chaîne"}` (pas d'enveloppe OpenAI) — ✅ observé en P12.
- Chaque déconnexion testée a imprimé une traceback `ConnectionAbortedError 10053` complète dans stderr du serveur → `except OSError` autour de `end_headers`/`write` du handler.
- `_id`/`event` internes fuient dans `/v1/vision/infer` (JSON, brut, multipart), `/v1/rerank` et le WebSocket (🤖 I6-13) → filtrer partout.
- `image/*` brut sur `/v1/vision/infer` ne vérifie pas `known_tasks` → 200 sur `task=bogus` (🤖).
- R-07 : plafond `UGEN_MAX_VISION_ENGINES = 16` → `RuntimeError` → **500** (`576-580`) ; `MemoryError` → 500. → 503 + éviction LRU du moteur le moins récemment utilisé (sinon 16 tâches vision bloquent tout jusqu'à `/v1/swap`, qui tue le LLM et le KV).
- `_stderr_tail` partagé sans verrou entre `_drain_stderr` (`2094-2099`) et `_drain_stt_stderr` (`2461-2470`), lignes `[stt]` mélangées à la cause de mort du worker NPU ; `except Exception: pass` hors de la boucle → un incident tue le thread de drain et le pipe stderr de l'enfant se remplit (blocage). → `collections.deque(maxlen=50)` séparé pour le STT, inclus dans les erreurs STT.
- `decode_hand_landmark` : `cw = nw + 2·pl` sous-estime d'un pixel sur les cas `(tw − nw)` impairs (≤ 1,2 px, 🤖) → passer la vraie largeur de canvas.
- S-23 : `vlm_stream` n'a pas de repli `_stop_worker_unlocked()` si le drain de 3 s échoue (`2626-2643`, 📖) → IPC désynchronisé dans ce cas étroit.
- S-04 : `prefix_messages` + `tools` non conditionnée (`llm.py:759-780`, 📖 🔬) → ignorer le préfixe quand `tools` est fourni.

## 4. État de l'audit 5, item par item

Légende : ✅ appliqué · ⚠ partiel · ⚠▸ partiel **avec régression** · ✗ non appliqué. Les lignes « reste » citent le fichier et la ligne dans l'état actuel.

### 4.1 Corrections fonctionnelles (S)

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| S-01 | `/v1/clock` par IPC worker | ✅ | `server.py:1258-1268, 2372-2374` ; métal ✅ 300/450/600, 400 sur invalide |
| S-02 | question de suivi VLM | ⚠ | dernier `user` extrait (str ou liste) `974-1001` ; l'historique texte multi-tours n'est toujours pas transmis |
| S-03 | `/v1/audio/translations` | ⚠ | voir 6-C08 |
| S-04 | `tools` en conversation | ⚠ | branche `clear` conditionnée `llm.py:789` (métal ✅ tour 2 → 200) ; branche `prefix_messages` `759` non conditionnée |
| S-05 | abort global | ⚠ | voir 6-C01 |
| S-06 | défaut `segment` | ⚠ | `416` = `yolo26s_sem` ✅ ; catalogue `437` encore `yolo26s_seg` |
| S-07 | face/hand letterbox | ✅ | `516-531, 848-868, 945-948` ; `postprocess.py:688-717` ; repro 🤖 exact sur 1280×720 (nit 1 px main) |
| S-08 | `UGEN_API_KEY` | ✅ | `3093` ; test `s08` (401/200) ; manque le log `auth=on/off` et l'avertissement bind non-local sans clé |
| S-09 | transcripts non latins | ⚠▸ | `stt.py:55-61` ✅ (russe, arabe, grec, chinois) ; `all(cand)` → faux négatifs français (6-C10) |
| S-10 | `load_audio` | ⚠ | PyAV `AudioResampler` fltp/mono + flush ✅ (FLAC/MP3/OGG/Opus vérifiés 🤖) ; `_decode_wav` rejette encore WAV float32, 24-bit, µ/A-law sans repli PyAV ; WAV 0 trame → tableau vide sans erreur |
| S-11 | SigLIP `cv2.resize` | ✅ | `multimodal.py:99-118` ; invisible en mock ; float [0,1] en entrée → 0/1 (SDK seulement) |
| S-12 | arène STT | ⚠ | `wait_s=0.0` + fast-fail ✅ ; anneau absent, cliff batch 205 Mo (6-C12) |
| S-13 | `free_all()` STT + `get()` | ⚠ | retiré du spawn STT ✅, bornes/gen côté créateur ✅ ; attacheurs aveugles, course `free_all()`, fuite `extra_arenas` (6-C11) |
| S-14 | `$pid` PowerShell | ✅ | `configure_usb_power.ps1:4, 17-18` |
| S-15 | `is_transient_error` | ✅ | `device.py:48-57` ; test `s15` |
| S-16 | upscale petites images / dtype | ⚠▸ | `rint` ✅ ; heuristique par tuile (6-C05) ; pad+recadrage non fait |
| S-17 | NMS par classe / pose | ✅ | `postprocess.py:662-665, 368-370` ; repro 🤖 contre-factuel |
| S-18 | `_is_hailo_fatal` | ⚠▸ | 4 classes exclues ; générique toujours fatale (6-C02) |
| S-19 | réponse STT tardive | ⚠ | decode `2719, 2834` ✅ ; hôte `2916` sans arrêt (6-C09) |
| S-20 | ordre bind/spawn | ⚠ | `3097, 3974-3990` ✅ (`WinError 10048`, 0 orphelin 🤖) ; fuites : STT si `swap_model` échoue (`2025-2043`), `_spawn_worker_unlocked` sur EOF précoce (`2234-2245`), TLS chargé après `create_server` (`4071-4076`) ; `serve_supervised.py` sans sonde de port → 3 morts précoces → `usb_restart()` |
| S-21 | codes HTTP / réponses OpenAI | ⚠▸ | chat 400/404 ✅ ; 500 bruts sur embeddings, rerank, multimodal, tokenize, completions, swap, clock, audio, vision brute ; crash sans réponse ; 2ᵉ réponse SSE (6-C03, 6-C13) |
| S-22 | divers serveur | ⚠ | swap idempotent ✅ `2299-2306` ; swap échoué → sans worker + `lora_name` écrasé ; RW lock sans préférence écrivain ni `force` |
| S-23 | `vlm_stream` abort + drain | ⚠ | `2626-2643` ✅ mais abort global, pas de repli kill si drain échoue |
| S-24 | VLM analyze KV | ✅ | `llm.py:1312, 1420-1424` `cache_image_kv=False` ; test sur jumeau mock |
| S-25 | garde P-01 `npu-genai` ∥ LLM | ⚠ | `stt_exec` `1150` ; « validé sur métal » = 4 lignes de prose (`AUDIT-5.md:411-415`), **aucun** script ni JSON dans `bench/results/` ; `UGenDevice` sans verrou |
| S-26 | multipart | ⚠ | `3472-3557` ✅ ; `draw` ignoré, base64 conservé `3489` |

### 4.2 Robustesse et sécurité (R)

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| R-01 | timeout idle / limite | ⚠▸ | `Handler.timeout = 60`, backlog 64 ✅ ; pas de plafond de threads, Slowloris ~98 min par thread 🤖 ; **WS fermées à 60 s** (6-C14) |
| R-02 | API key, CORS, WS | ⚠ | env ✅, `compare_digest` ✅, 4 fetch dashboard ✅ ; `clock`/`abort` sans clé ✅, `/metrics` sans auth ✅, CORS `*`, WS sans `Origin` ni auth navigateur |
| R-03 | `/health` / `/v1/models` | ⚠ | 503 si worker mort ✅ métal ; respawn paresseux → 503 jusqu'à la prochaine requête `/v1/*` (orchestrateur externe = redémarrage inutile) ; télémétrie 200 « idle » vert ; `/v1/models` figé |
| R-04 | swap tout chemin | ✗ | voir 6-C07 |
| R-05 | garde de contexte | ⚠ | voir 6-C04 |
| R-06 | parties non textuelles | ✗ | `_normalize_messages` ne dépure que pour « llama » (`llm.py:524-533`) ; `http(s)` `image_url` passe aux autres LLM |
| R-07 | moteurs vision | ⚠ | plafond 16 → 500 (6-C16) |
| R-08 | multipart CRLF | ✅ | `375-392` ; test `r08` (`filename*=` RFC 5987 non géré) |
| R-09 | cycle de vie | ⚠ | stderr STT drainé ✅ (mais jamais montré sur plantage) ; `SIGTERM` dans `server.main()` mais **pas** dans `cli.py:cmd_serve` (ce que lance `ugen300-server.service`) ni `serve_supervised.py` (orphelins Linux) ; `subprocess.run(timeout=120)` non gardés `76, 82` |
| R-10 | watchdog / recovery | ✗ | fichiers intouchés |
| R-11 | `ws.py` RFC 6455 | ✗ | intouché (7 violations, repro 🤖) |
| R-12 | téléchargements | ⚠ | 416 corrigé `models.py:151-161` ; traversal `pull()` `115`, `.part` tronqué conservé puis complété `189`, `build_manifest` écrase sha256/URL `46-67`, `pull` sans nom → exit 0 (🤖) |
| R-13 | `UGenDevice` / télémétrie | ⚠ | `/v1/kv/stats` sans RPC ✅ ; pas de verrou interne (`_vdevice`, `_ctrl`, réservations manipulés par 4 threads), pas de cache TTL, mock saute `note_loaded_hef` |
| R-14 | `put()` arène | ✅ | rollback `ipc.py:135-146` ; test `s12` (nit : `put_mb` arrondi cumulatif) |
| R-15 | plafond upscale | ✗ | pas de `UGEN_UPSCALE_MAX_DIM` / 413 |
| R-16 | OCR codé en dur | ⚠ | `_find_ocr_dict` cherche `ugen300/data/` qui n'existe pas ; `18385` codé `706, 775` |
| R-17 | `VisionEngine` thread-safe | ✗ | `vision.py` intouché |
| R-18 | déquantification int8 | ✗ | `vision.py:292`, `dma.py:106` |
| R-19 | `vision_shard` 400 | ✗ | `vision_shard.py:62-70` |
| R-20 | `NpuReranker` mock silencieux | ✗ | `rerank.py` intouché |
| R-21 | draining DMA | ✗ | `embeddings.py`, `rerank.py` intouchés |
| R-22 | VAD / découpage | ⚠ | `split_audio_smart` : garde `max_sec`, énergies float32, clips < 0,15 s ✅ ; queue < 0,15 s perdue quand `chunks` non vide ; `vad_energy_causal` intouchée (décalage `(e+1)·win`, int16 non normalisé → 100 % parole à −60 dB, 🤖) |
| R-23 | `_resample` float32 | ✗ | précision perdue au-delà de 2²³ échantillons (200 s à 44,1 kHz), aucun anti-repliement (🤖) |
| R-24 | sous-titres / langue | ⚠ | `segments` hôte ✅, `--stt-model` GenAI ✅ ; `format_subtitles` NaN/Inf/inversé non gardés ; `"auto"`/`"FR"` → français forcé (`stt.py:200`) |
| R-25 | constructeurs STT | ⚠ | `create_transcriber(None)` respecte `is_mock()` ✅ ; `HybridWhisperTranscriber` ouvre le VDevice avant CT2, turbo détecté par nom de dossier |
| R-26 | PCM non assaini | ⚠ | `load_audio` + `NativeSpeech2Text` ✅ ; WAV 0 trame → vide silencieux |
| R-27 | `SigLIP2Embedder` init | ✅ | `multimodal.py:55-59` (nit : `NpuEmbedder.embed([])` lève `ValueError`) |
| R-28 | CI et tests | ⚠ | tests ajoutés ; `ci.yml` sans `pip wheel`/`check_readme_numbers`/lint |
| R-29 | `.gitignore` | ✗ | `*.log` écrase l'exception des logs de recompilation ; 22 Mo de poids suivis |
| R-30 | packaging / `hef.py` | ✗ | `ROOT` casse l'install non-editable ; varint non borné |

### 4.3 Performance (P)

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| P-01 | STT synchrone sur stdin | ⚠ | `stt_exec` `1150` ✅ ; `_inflight` non compté pour les chemins STT batch/stream/hôte (`busy` reste faux) |
| P-02 | IPC gros payloads | ⚠ | regex préfixe `_id` `2109-2124` ✅ ; arène shm worker→superviseur (P-02b) non faite |
| P-03 | VLM image chaude | ✅ | `llm.py:1182-1300` ; `analyze` opt-in ; pas d'A/B métal commité |
| P-04 | build KV différé | ⚠ | opt-in `UGEN_KV_SKIP_DEFER_CONTINUABLE` (`llm.py:394`), **défaut off** → la continuation incrémentale reste détruite par défaut |
| P-05 | KV disque compressé | ✅ | `compress_disk=False` ; A/B `kv_disk_compress_ab.json` (zlib ÷42 en écriture) ; `get()` sans mmap |
| P-06 | décodage JPEG réduit | ⚠ | SOF parser + `/2` `/4` ✅ (fuzz 11 cas 🤖) ; pas de `/8`, pas de canvas 224/256 par tâche |
| P-07 | EXIF | ✅ | `_decode_image_raw` cv2 puis PIL `exif_transpose` |
| P-08 | uploads binaires | ⚠ | `image_raw` sur `/v1/vision/infer` brut ✅ ; pas sur `/v1/vlm/analyze` brut, multipart, `multimodal_embed`, WS binaire |
| P-09 | post-processing | ⚠ | `semantic_argmax` sans cast ✅ ; `_post_tile` `dequantize()` sans `out=`, reste V-12/V-20 |
| P-10 | VLM ratio d'aspect | ✗ | `_to_frame` étire (`llm.py:1276-1299`) |
| P-11 | STT turbo NPU/CPU | ✗ | sorties FLOAT32, queues ORT séquentielles |
| P-12 | boucles embeddings/reranker | ✗ | fichiers intouchés |
| P-13 | SigLIP float16 / synchrone | ✗ | `_tok_emb` float32 (+393 Mo) |
| P-14 | télémétrie `busy` | ⚠ | `_inflight` ✅ ; un chat en attente du verrou n'est pas compté (✅ `inflight 0` pendant un stream) |
| P-15 | 2ᵉ `Device` au démarrage | ✗ | `pyhailort.py:3487-3495`, `VDevice.get_physical_devices()` non lié |
| P-16 | GIL / AVX2 | ⚠ | cache `cpu_has_avx2` ✅ ; destructeurs/`release()` GenAI, `hef_api`, `InferVStreams.infer` gardent le GIL (B6-09) |
| P-17 | décodage d'image unifié | ✅ | `_decode_image_raw` `1782-1848` partout |

### 4.4 Binding `pyhailort` reconstruit (B)

Chaîne vérifiée 🤖 : sources pristine + patch == disque == `_skbuild` == wheel == `.venv` octet pour octet (patch `3a11a5cc…` régénéré à l'identique, `.pyd` `e5b6455b…`, MSVC 19.29, pybind11 2.13.6, LTO off). Détail : §5.3.

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| B-01 | UAF `run_async` sans callback | ✗ | `infer_model_api.cpp:516-556` — B6-02 |
| B-02 | verrou du générateur | ⚠▸ | `release()` verrouillé ✅ ; courses et `timeout=0` — B6-03, B6-04 |
| B-03 | `Speech2Text` après `release()` | ✅ | `speech2text_api.cpp:34, 59, 84-95` |
| B-04 | gardes après `release()` | ⚠ | VLM `input_frame_*` ✅ ; `LLM/VLM/Speech2Text::create` sans GIL ni null-check — B6-07 |
| B-05 | dtypes / écriture non vérifiés | ✗ | B6-12 |
| B-06 | débordements / pointeurs ballants | ⚠ | `VStreamInfo.__setstate__` ✅ ; `create_dma_array`, `VDeviceParamsWrapper`, `read_memory`/`i2c_read` — B6-08 |
| B-07 | `ConfiguredNetworkGroup` weak_ptr | ✗ | B6-13 |
| B-08 | callback de notification / `Device.release()` | ✗ | B6-14 |
| B-09 | AVX2 saturation / NaN | ⚠ | clamp AVX2 ✅ (désassemblé, 0 dérive) ; `quantize_scalar` NaN UB — B6-05 |
| B-10 | statuts d'erreur | ⚠ | `status_code` ✅ (99/99) ; non utilisé par `server.py`/`device.py`, `__init__` GenAI sans `ExceptionWrapper` (✅ statut `65` brut en P12) — B6-10 |
| B-11 | diagnostics USB | ✗ | B6-15 |
| B-12 | métadonnées HEF | ✗ | B6-16 |
| B-13 | trous du wrapper `InferModel` | ⚠ | `set_nms_max_proposals_total` ✅ ; `get_frame_size`, `get_nms_shape`, cache HEF — B6-11 |
| B-14 | enums / structures | ⚠ | `py::arithmetic()` ✅ mais `FlagA\|FlagB` → `int` rejeté par les paramètres C++ — B6-06 |
| B-15 | divers binding | ✗ | B6-17 |

### 4.5 Fonctionnalités (D)

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| D-01 | `/v1/audio/speech` (TTS) | ✗ | aucune trace Kokoro |
| D-02 | `tool_calls` | ⚠ | voir 6-C15 |
| D-03 | completions / summarize / tokenize | ⚠ | `/v1/completions` (non-stream, FIM) et `/v1/tokenize` ✅ ; `/v1/summarize` ✗, completions stream ✗ ; `tokenize` sur le thread stdin (✅ sans conflit observé en P5) |
| D-04 | STT : modèle, hotwords, VAD, segments | ✗ | seulement `task` et `segments` |
| D-05 | embeddings : choix du modèle | ⚠ | `encoding_format: base64` ✅ ; `model` ignoré |
| D-06 | multimodal : autres tours | ✗ | SigLIP-2 image seule |
| D-07 | vision : modèles du zoo | ⚠ | `draw` sur `detect` JSON/brut uniquement |
| D-08 | dashboard v2 | ⚠ | clé API ✅ ; `max_tokens` figé à 256 (`304`), pas de panneaux vision/STT, `clock`/`abort` sans clé |
| D-09 | observabilité / déploiement | ⚠ | `/metrics` ✅, `X-Request-Id` (JSON seulement) ✅, TLS + WSS ✅, `--config` ✅ — mais **seulement dans `server.main()`**, absent de `cli.py serve` ; `--config` permet d'injecter `--worker`/`--stt-worker` et saute `choices` ; pas de logs JSON, socket Unix, `Type=notify` |
| D-10 | CLI | ⚠ | `status`/`swap`/`abort` ✅ ; sans `--api-key` (traceback 401), `timeout=60` trop court pour un swap 8B ; pas de `chat`/`embed`/`rerank`/`models --json` ; `--limit -1` |
| D-11 | réponses OpenAI | ✗ | pas de chunk de rôle initial, pas d'`include_usage`, `usage` absent en stream et sur le VLM |

## 5. Nouvelles pistes (hors audit 5)

### 5.1 Robustesse du processus et des scripts

- **6-N01 · Porte de validation du binding contournée — P1 (processus)** 🤖 B6-01. Timeline : `.pyd` 12:25:55, wheel 12:25:56, `.venv` 12:26:04 ; `_dl/hailort-550/testvenv` contient le wheel 12:04 (`4d854411…`, antérieur à B-09/B-10/B-13/B-06/P-16/B-14) ; `hailort.log` : zéro `VDevice::create` entre 12:04:30 et 12:35:23. README l.78 (« validated 11/11 in a clean venv before touching .venv ») ne tient pas pour `e5b6455b…`. **Correctif** : `validate_rebuilt_wheel.py` écrit `bench/results/validate_rebuilt_wheel.json` (sha256 wheel + `.pyd`, horodatage, venv) et corrige sa docstring (« 10 checks » → 11) ; `build_pyhailort_wheel.bat:14,20` (sha `6c7e694d…`, « 10 checks ») à rafraîchir ; réinstaller dans un testvenv neuf et archiver.
- **6-N02 · Versionnement des binaires — P2** 🤖 B6-19. Cinq binaires distincts tous `hailort==5.5.0` ; `wheelout/` écrase les wheels précédents (pas de retour arrière) ; `make_pyhailort_patch.sh:23` trie selon la locale (sha non reproductible sans `LC_ALL=C`). **Correctif** : `version = "5.5.0+ugen300.N"`, archivage `_dl/hailort-550/wheels/<sha>/`, `LC_ALL=C sort`.
- **6-N03 · `serve_supervised.py`** : pas de handler `SIGTERM` (Linux : `systemctl stop` orpheline le serveur qui garde le module, `start_new_session=True`) ; ne surveille que `proc.wait()` → un serveur vivant avec worker mort n'est jamais redémarré ; 3 morts < 60 s → **reset USB** même pour un HEF absent (erreur de config) ; pas de sonde de port avant lancement ; `subprocess.run(timeout=120)` non gardés (`76, 82`). **Correctif** : `signal.signal(SIGTERM, …)` → `_kill_process_tree` ; distinguer exit code / stderr de « config » (arrêt après 3) des erreurs device ; sonde `/health` en plus de `wait()` ; pré-sonde du port.
- **6-N04 · `watchdog.py`** : pas de `try/except` autour de `probe()`/`restart()` (R-10) ; ne lit jamais `/health`.
- **6-N05 · Plafond de connexions** : `ThreadingHTTPServer` = un thread par connexion, keep-alive 60 s, en-têtes lents ~98 min par thread (🤖 I6-2) → `BoundedSemaphore(--max-connections)` + délai total d'en-têtes.
- **6-N06 · STT hôte sérialisé** : `server.py:2908-2921` tient `_stt_lock` pendant toute la transcription → un fichier de 10 min bloque toutes les requêtes STT. → sémaphore N (2–3) pour le backend hôte (🔬 pour le meilleur N).
- **6-N07 · `/metrics` sans auth** (✅ 200 sans clé) → exposer sous `/v1/metrics` soumis à la clé, ou option `--metrics-open`.
- **6-N08 · `--config`** : contournement de `choices`/types et injection de drapeaux internes `--worker`/`--stt-worker` (🤖 I6-7) → allowlist de clés publiques + re-validation argparse.
- **6-N09 · Fuites au démarrage** (🤖 I6-1) : `WorkerSupervisor.__init__` laisse un STT orphelin si `swap_model` échoue ; `_spawn_worker_unlocked` laisse `_abort_w`/pipes sur EOF précoce ; TLS chargé après `create_server` (mauvais certificat → 2 enfants + arène orphelins) ; `sup_ref` (`3094, 3991`) mort. → `self.shutdown()` dans le `except`, charger le `SSLContext` avant `create_server`.
- **6-N10 · Fermeture de santé paresseuse** (🤖 I6-3) : `/health`, `/v1/telemetry`, `/v1/models` ne déclenchent pas le respawn → 503 persistant jusqu'à une requête d'inférence ; `post_soak_chain.sh:23` ignore le 503 (`curl` sans `-f`). → `/health` lance un respawn asynchrone (ou expose `recovering`), `curl -f`.
- **6-N11 · `UGenDevice` sans verrou** (R-13) : `_vdevice`, `_ctrl`, `_hef_reserved_mb`… touchés par `genai_exec`, `infer_exec`, `stt_exec` et le thread stdin (`telemetry`, `set_clock`, **`tokenize`**) → `RLock` (P5 n'a pas montré de conflit ; le reste 🔬).

### 5.2 Optimisations

- **6-O01 · Déconnexion non-stream = NPU jusqu'à `max_tokens`** (✅ ≥ 23 s) → détection précoce du socket ; gain direct de disponibilité, même code que 6-C01(d).
- **6-O02 · File d'attente invisible** (✅ 2ᵉ client 15,3 s) → `queued`/`started` + heartbeat ; compteur `queue_depth` dans `/v1/telemetry` et `/metrics`.
- **6-O03 · +1 à +2 RPC USB par requête** (R-05) → cache du compte du préfixe système, `tokenize` seulement si le texte est « assez long » ; `_ctx_usage` déjà connu après le tour précédent.
- **6-O04 · S-12/S-13** : anneau + acquittement (6-C11, 6-C12) ; à 47 fenêtres repli, ~2 s CPU et 306 MiB de pipes par clip de 10 min.
- **6-O05 · P-06 restant** : réduction `/8` et canvas par tâche (224/256 pour `depth`/`clip_embed`/`hand` au lieu de 640) → décodage 4× plus court sur les photos 12 MP.
- **6-O06 · P-04** : inverser le défaut (`UGEN_KV_SKIP_DEFER_CONTINUABLE`) après une mesure A/B sur conversation longue ; sinon le build différé continue de casser la continuation incrémentale par défaut.
- **6-O07 · `tokenize`** : 9 601 jetons en 29 ms — **pas** un goulot (✅), inutile d'optimiser.
- **6-O08 · KV disque** : `get()` lit `fp.read_bytes()` alors que `load_context(py::buffer)` accepte une vue mmap (P-05 reste).
- **6-O09 · P-14** : `_inflight` pour les chemins STT et pour un chat en attente du verrou (sinon `/metrics ugen300_busy 0` pendant qu'un client attend).

### 5.3 Binding (détail 🤖, `docs/patches/pyhailort-5.5.0-ugen300.patch` et sources sous `_dl/hailort-550/…/bindings/python/`)

| ID | Sévérité | Quoi | Où | Correctif |
|---|---|---|---|---|
| B6-02 | **haute** | B-01 non appliqué : `cb_wrapper_with_output_copy` capture des pointeurs bruts sur des tampons NumPy dont le seul propriétaire est `AsyncInferJob._keep_buffers` | `infer_model_api.cpp:516, 525-538, 555` ; `pyhailort.py:3163-3180` | capturer un `shared_ptr<vector<py::object>>` (deleter acquérant le GIL, motif `op_holder` `device_api.cpp:353-358`) |
| B6-03 | **haute** | courses `release()` ∥ `next_token()`/`abort()`/`generation_status()`/`read_all()` : `abort()` vérifie le nul **avant** de prendre `m_read_mutex` puis déréférence sans re-vérifier → segfault garanti si `release()` passe entre les deux | `llm_api.cpp:22-28, 132, 144, 153-167, 177-199` | tous les accès à `m_completion` sous `m_read_mutex` ; re-vérifier après le verrou ; `generation_status()` verrouillé |
| B6-04 | régression | `timeout = 0` : `now >= deadline` dès l'entrée → `READ_TIMED_OUT` sans jamais appeler `read()` ; `timeout = 1` tronque à 0 ms | `llm_api.cpp:53-78` | première tentative non bloquante ; `cur_slice ≥ 1 ms` tant que `now < deadline` |
| B6-05 | moyenne | NaN → `static_cast<uint8_t>(NaN)` (UB C++) dans la queue scalaire et sur CPU non-AVX2 (index 18 du test `b09` lui-même) | `quantization_api.cpp:331-339` | `return (!(q > lo)) ? 0 : (q < hi ? q : hi)` |
| B6-06 | moyenne | `py::arithmetic()` renvoie un `int` que les paramètres C++ enum rejettent (`TypeError`) ; `HAILO12L` absent de `DeviceArchitectureTypes` ; `NmsShape.max_bboxes_total` non lié | `pyhailort.cpp:676, 682, 717` ; `pyhailort.py:1421-1429` | `py::implicitly_convertible<py::int_, E>()` après chaque enum de drapeaux |
| B6-07 | robustesse | `LLM/VLM/Speech2Text::create` lisent `vdevice->m_vdevice` sans GIL ni null-check → segfault après `vdevice.release()` | `llm_api.cpp:217, 460` ; `vlm_api.cpp:33, 315` ; `speech2text_api.cpp:19, 143` | copier le shared_ptr sous le GIL, `VALIDATE_NOT_NULL`, libérer autour de `create` |
| B6-08 | robustesse | `create_dma_array` : débordement de `count * itemsize` ; `VDeviceParamsWrapper` copie des pointeurs bruts ; `read_memory`/`i2c_read` sans plafond | `infer_model_api.cpp:184-187` ; `pyhailort.cpp:744-807` ; `device_api.cpp:102, 149` | contrôle de multiplication, constructeur de copie, plafond 64 MiB |
| B6-09 | perf | GIL gardé dans les destructeurs/`release()` GenAI, `hef_api` (HEF multi-Go), `InferVStreams.infer` ; `quantize_*` retournent un `py::array` alors que `nogil` est actif (latent GCC/Clang, élidé par MSVC 14.29 | `llm_api.cpp:452-455` ; `hef_api.cpp:18-208` ; `quantization_api.cpp:493-559` | blocs `{ nogil }` autour des seules boucles |
| B6-10 | robustesse | 83 statuts → `HailoRTException` générique ; `__init__` GenAI non couverts par `ExceptionWrapper` (statut brut `65` ✅) ; `_is_hailo_fatal`/`is_transient_error` ignorent `status_code` | `pyhailort.py:116-153, 4361, 4881, 5524` ; `server.py:396-409` ; `device.py:48-57` | `with ExceptionWrapper()` sur les 3 `__init__` ; décider sur `status_code` (6-C02) |
| B6-11 | fonctionnalité | `get_frame_size`/`get_nms_shape` non liés | `infer_model_api.cpp:842-862` | lier |
| B6-12 | moyenne | B-05 : dtypes non vérifiés dans `quantize_input_buffer`/`dequantize_output_buffer*`, `set_buffer` accepte un tableau en lecture seule | `quantization_api.cpp:172-258` ; `infer_model_api.cpp:323-328` | vérifier `dtype()` et `writeable()` |
| B6-13 | moyenne | B-07 : `get()` renvoie une référence après destruction du `shared_ptr` local | `network_group_api.hpp:276-288` | renvoyer le `shared_ptr` |
| B6-14 | moyenne | B-08 : `callback` détruit sans GIL sur le thread de notification ; `DeviceWrapper::release()` sous GIL (deadlock possible) | `device_api.cpp:43-46, 348-373, 403` | deleter avec GIL ; `nogil_shared_ptr` |
| B6-15 | fonctionnalité | B-11 : `fetch_logs`, `get_max_logs_size`, `query_health_stats`, `echo_buffer_async`, `get_type`, `get_architecture`, `get_capabilities` non liés | `device_api.cpp:392-447` | lier |
| B6-16 | fonctionnalité | B-12 : `Hef.hash`, `get_compatible_device_archs`, `get_computational_ops` non liés | `hef_api.cpp:184-208` | lier |
| B6-17 | moyenne | B-15 : `out=None` → `TypeError` sur les 8 surcharges SIMD ; `dma_map_probe` sans validation ; axes de taille 1 à strides non canoniques rejetés par `load_context` ; script Linux saute la vérification du patch sur un dossier | `pyhailort.cpp:184-199` ; `vdevice_api.hpp:154-210` ; `build_pyhailort_wheel.sh:17-23` | `py::object out = py::none()` ; `is_c_contiguous` tolérant |
| B6-18 | perf | P-15 : 2ᵉ `Device` à chaque démarrage (`get_physical_devices()` non lié nativement) | `pyhailort.py:3487-3495` ; `vdevice_api.hpp:195-210` | lier `VDevice::get_physical_devices()` |

### 5.4 Fonctionnalités (rappel des trous D)

- `/v1/summarize` (`summarize_long` existe dans `llm.py`), `/v1/completions` en streaming, paramètre `model` sur `/v1/tokenize` et `/v1/completions`.
- `tool_choice`, `delta.tool_calls`, `stream_options.include_usage`, chunk de rôle initial, `usage` en stream et sur le VLM (`prompt_tokens`/`total_tokens`).
- STT : backend/modèle par requête, `initial_prompt`/`hotwords` CT2, `temperature`, VAD sililo/causal branché, horodatage CT2, `repetition_penalty` GenAI, `language: "auto"`.
- Embeddings : `model` par requête (3 modèles sur disque) ; multimodal : autres paires, lot d'images.
- Dashboard : `max_tokens` réglable (figé à 256), panneaux vision/OCR/STT, aperçu d'image, boutons avec clé.
- CLI : `--api-key`/`UGEN_API_KEY`, `--timeout`, `chat`/`embed`/`rerank`, `models --json`, `transcribe --backend npu-ct2|npu-turbo-ct2`.
- Déploiement : TLS et `--config` dans `cli.py serve` ; logs JSON ; socket Unix ; `Type=notify` systemd.

### 5.5 Documentation et chiffres

- `bench/check_readme_numbers.py` → **exit 1** (`FAIL compteur de résultats: '504 JSON'` : `kv_disk_compress_ab.json` ajouté sans mettre à jour le README) — l'outil installé pour empêcher la dérive ne passe plus (🤖 I6-12, ✅ grep).
- README : « 175 tests » (l.15, 44, 127, 207, 345) alors que la suite en a 194 ; « zlib disk store » alors que le défaut est devenu brut ; « OCR deskew » jamais appelé dans `server.py` ; `videos_b64` sur `/v1/chat/completions` jamais analysé ; sha256 du wheel périmé (l.340) ; `/v1/completions`, `/v1/tokenize`, `/metrics`, multipart, `draw`, TLS, `--config`, CLI `status/swap/abort` non documentés.
- Liens morts : `docs/LINUX-SESSION-RUNBOOK.md:20` (`../REMAINING_WORKSTREAMS.md`), `NEXT_WORKSTREAMS.md:487` (`PERF_PLAN.md`).
- `validate_rebuilt_wheel.py:16` : docstring « 10 checks » alors qu'il y en a 11.

## 6. Qualité des tests

19 tests nouveaux (`test_audit5_fixes.py`, `test_audit5_remaining.py`, `test_audit5_roadmap.py`, `test_next_wave_fixes.py`) pour ~60 corrections ; tous passent sans matériel (`MOCKUGEN=1`).

**Tests qui ne peuvent pas échouer si on annule la correction** (🤖, partie B du rapport vision) :
- `test_s07_hand_landmark_non_square_letterbox_remap` : le point testé `(0.5, 0.5)` est le point invariant de la transformation — l'ancienne formule passe aussi (seule la signature détecte la correction). Point discriminant : `(0.25, 0.75)` → `(320, 680)` corrigé vs `(320, 540)` ancien.
- `test_s24_vlm_no_kv_leak_by_default` et `test_x1` : exercent le **jumeau mock** de `analyze()` (`llm.py:1323-1363`) ; la vraie branche peut être supprimée sans les faire échouer.
- `test_d02_tool_calls_structured` : le mock émet exactement le JSON que l'analyseur accepte (circulaire) ; le format Llama et le streaming ne sont pas testés.
- `test_x3_multimodal_embed` : l'embedder mock retourne avant le code corrigé (S-11 jamais exécuté).
- `test_b9_kv_signature` : `inspect.signature` seulement ; `test_x5_native_s2t_translate_mock` : écho d'une chaîne codée.
- Faibles mais réels : `test_p06_jpeg_header_hw` (un seul JPEG de base), `test_d07_draw_detections_overlay` (magic PNG seulement — une inversion RGB/BGR passerait), `test_p4_scrfd_quant_parity` (640×640 : le cas dégénéré signalé par l'audit 5).

**Corrections sans aucun test** : S-16 (deux moitiés), S-05 (côté superviseur), R-05 (garde sous `if not self.mock` → structurellement non testable : injecter un faux `tokenize`), S-19, S-13 (seul `get()` validé), R-07, S-20 double bind, D-09 TLS/`--config`, D-02 streaming/Llama, `authHeaders()` du dashboard, S-26 `draw`/brut, P-06 cas limites (progressif, EXIF, APPn), S-07 branche `face`, S-25.

**Recommandation** : un test par sonde de §2 qui peut tourner en mock (annulation par requête, validation 400, `cancel` envoyé, `queued`/`started`, catalogue `segment`, `authHeaders`) ; pour le binding, étendre `validate_rebuilt_wheel.py` aux 11 + `release() ∥ abort()` ×50, `read(0)`, `run_async` sans callback + `del job` ×200 — et le faire écrire son JSON (6-N01).

## 7. Vérifié et écarté pendant cet audit — ne pas re-creuser

- **`tokenize` pendant un stream est sûr** (✅ P5 : 3 appels dont un de 9 601 jetons, 18–29 ms, stream intact, worker vivant). Aucun besoin de déplacer la commande.
- **La déconnexion mid-stream en streaming est propre dans le cas normal** (✅ P6 : abort, `busy` < 0,1 s, aucun kill, `recover_count` 0). Le problème est le non-stream, la file et les opérations multiplexées (6-C01), pas ce chemin.
- **Les deux chats simultanés ne se coupent pas** : `_lock` est tenu pendant tout le stream (`2994`), donc jamais deux `generate()` ; le défaut est l'attente muette (P10), pas une course.
- **Le binding reconstruit est cohérent** : patch régénéré à l'identique, 0 divergence disque/`_skbuild`/wheel/`.venv`, 11/11 sur le module.
- **`/health` 503 n'entraîne pas de boucle de redémarrage interne** : ni `serve_supervised.py` ni `watchdog.py` ne lisent `/health` (📖). Le risque est externe (orchestrateur).
- **`_post_tile` sur sorties uint8** : la heuristique n'intervient pas (le chemin uint8 est renvoyé tel quel) — le défaut touche les sorties float.
- **`_stderr_tail` partagé** : l'`IndexError` théorique sur `pop(0)` est pratiquement hors de portée ; le vrai risque est le `except` hors boucle qui tue le drain (6-C16).
- **B-09 AVX2** : clamp `_mm256_min_ps(vmax, _mm256_max_ps(a, 0))` correct au désassemblage, 0 dérive d'arrondi sur 100 003 valeurs ; seul `quantize_scalar` reste (B6-05).
- Pas d'inversion GIL/`m_read_mutex` AB-BA dans les hunks `llm_api.cpp` (🤖).

## 8. Murs déjà prouvés — rappel inchangé

GIL pour abort/tok/s · `dma_map`/HRT-15167 · lot natif `run(list)` · `get_cache_buffers()` · `run_async_for_duration` · `set_model` (LLMParams) · `write()` staging · reranker batch · murs de compilation DFC 5.5.0 · TDT compute-bound · un seul `generate()` par LLM · 2 048 jetons de contexte. Voir audit 5 §8.

## 9. Ordre d'exécution suggéré (ROI décroissant)

**Lot 0 — avant toute autre chose (sûreté)**
1. B6-03 + B6-04 (races `release()`, `timeout=0`) et B6-02 (B-01) dans le binding ; reconstruire ; **valider en venv propre puis sur le module** ; faire écrire son JSON au validateur (6-N01).
2. 6-C02 `_is_hailo_fatal` sur `status_code` + validation `tools` : plus aucun paramètre client ne doit pouvoir tuer le worker.

**Lot 1 — une ligne à quelques lignes, sans matériel**
3. 6-C08 `"task": task` en `server.py:2902` (traduction par défaut) ; 6-C09 arrêt STT hôte sur timeout.
4. 6-C06 `authHeaders()` sur `clock`/`abort` + `/health` dans `refresh()`.
5. 6-C14 `settimeout(None)` après upgrade WS + `TimeoutError` dans les boucles SSE.
6. 6-C13 `require_model_path` avant les en-têtes SSE.
7. 6-C16 : catalogue `segment`, filtre `_id`/`event`, 503 R-07, `except OSError` sur déconnexion, deque stderr STT.
8. 6-C10 dédup sur jetons non vides ; S-04 `prefix_messages` + `tools`.
9. Docs : README (194, 504 JSON, défauts), `check_readme_numbers.py` vert, 2 liens morts, docstring 11 checks, `.bat`.

**Lot 2 — quelques heures, tests mock possibles**
10. 6-C03 validation des paramètres (400) et enveloppe d'erreur unique (S-21).
11. 6-C04 R-05 : 400 `context_length_exceeded` + cache du compte de préfixe.
12. 6-C07 validation du swap avant arrêt + rollback `lora_name`.
13. 6-C01 `cancel` câblé + `queued`/`started` + heartbeat + annulation non-stream/orpheline (reprendre P7/P9/P10 comme critères).
14. 6-C05 `_post_tile` statique + pad/recadrage petites images.
15. 6-C11/6-C12 : génération d'arène partagée, verrou de job STT, anneau 4 slots, paquets batch.

**Lot 3 — à mesurer sur le module avant de décider**
16. 6-O06 défaut P-04 (A/B conversation longue) ; 6-O05 `/8` + canvas par tâche ; 6-N06 parallélisme STT hôte.
17. S-25 : sonde réelle `npu-genai` ∥ LLM ∥ télémétrie, script + JSON dans `bench/results/`.
18. B6-05…B6-18 selon le besoin (diagnostics USB et métadonnées HEF en premier : ils servent au tri des pannes).

**À planifier ou fermer explicitement** : R-10, R-11, R-15, R-17–R-21, R-23, R-29, R-30, P-10–P-13, D-01, D-04, D-06.

## 10. Garde-fous pour l'exécution

- Un seul processus sur le module à la fois ; ne jamais toucher le serveur 8499 d'un autre agent ; arrêt par `taskkill /PID <pid> /T /F` de **son** arbre seulement.
- Le wheel reconstruit se valide **d'abord** dans un venv propre (`_dl/hailort-550/testvenv` réinstallé du wheel à valider), **ensuite** sur le module, **puis** s'installe dans `.venv` — avec un JSON daté et signé par les sha256.
- Chaque sonde écrit son résultat dans `bench/results/` (un claim « validé sur métal » sans artefact n'en est pas un : S-25).
- `acquire_lock()` est un no-op sous `MOCKUGEN=1` : tester un verrou sans MOCKUGEN et sans `open()`.
- Récupération d'un module coincé : `hailortcli fw-control reset --reset-type reboot` (sans élévation).

## Annexe — artefacts de cet audit (git-ignorés)

- `_tmp/audit6/validate_wheel.log` — 11/11, exit 0.
- `_tmp/audit6/probe_module.py`, `probe_module2.py` — sondes P2–P12 ; `probe_module.log`, `probe_module2.log`, `probe_module3.log`, `probe_module4.log`, `probe_module*_results.json`, `probe_server2.out` (tracebacks serveur).
- `_tmp/audit6/repro_post_tile.py` — S-16, deux modes de panne.
- `_tmp/audit6_vision/` (letterbox, NMS, `_jpeg_header_hw`), `_tmp/audit6_stt/` (PyAV, dédup, arène), `_tmp/audit6_infra/` (codes HTTP, WS, `/health`, CLI), `_tmp/audit6_binding/` (régénération du patch, désassemblage) — scripts des agents.
- `_tmp/audit6_server.diff`, `audit6_core.diff`, `audit6_stt_vis.diff`, `audit6_patch_tests.diff`, `audit6_tests_baseline.log` — diff lus et baseline 194 tests.

## 11. Contre-audit & vérifications complémentaires

Relecture et vérification ciblée sur le dépôt (`main @ d9680aa`) : **tous les constats vérifiés sont confirmés**.

- **Code confirmé à la ligne près** :
  - `6-C01` : `cmd == "cancel"` implémenté dans le worker (`ugen300/server.py:1231-1245`), mais jamais envoyé par le superviseur.
  - `6-C02` : `_is_hailo_fatal` (`ugen300/server.py:396-409`) filtre uniquement sur `type(e).__name__`, sans inspecter `status_code`.
  - `6-C06` : `fetch('/v1/clock', ...)` (`ugen300/server.py:226`) et `fetch('/v1/abort', ...)` (`ugen300/server.py:353`) omettent `authHeaders()`.
  - `6-C08` : `payload` STT hôte (`ugen300/server.py:2902`) omet `"task": task` ; `ugen300/stt.py:201` code en dur `self.transcribe_id`.
  - `6-C16` : `_VISION_TASKS_CATALOG` (`ugen300/server.py:437`) pointe encore `segment` vers `yolo26s_seg`.
- **Précisions docs / outillage (§5.5)** :
  - `bench/check_readme_numbers.py` confirme la dérive : `FAIL compteur de résultats: '504 JSON'` (`README.md:4, 31, 199, 344` affichent encore `503 JSON`).
  - `README.md` affiche `175` tests aux lignes `15, 44, 127, 207, 345` (contre 194 réels).
  - Liens morts confirmés : `docs/LINUX-SESSION-RUNBOOK.md` référence `REMAINING_WORKSTREAMS.md` aux lignes `9, 20, 274, 288, 289` ; `NEXT_WORKSTREAMS.md` (racine) référence `PERF_PLAN.md` aux lignes `487, 507`.
  - `bench/validate_rebuilt_wheel.py:16` : docstring `(10 checks)` pour 11 checks réels.

**Verdict** : audit extrêmement solide et actionnable — aucune fausse alerte détectée sur les points recoupés. L'ordre d'exécution de §9 (Lot 0 → Lot 1 → Lot 2 → Lot 3) est prêt à être déroulé tel quel.

## 12. Résolution & vérifications (2027-01-02)

- **Lot 0 (`pyhailort 5.5.0` reconstruit, validé en `testvenv` AVANT `.venv`)** :
  - `B6-02` (`B-01`) : `run_async` conserve `keep_buffers` via `std::shared_ptr<py::object>` à deleter GIL jusqu'à la fin du callback (`infer_model_api.hpp/.cpp`, `pyhailort.py`).
  - `B6-03` : tous les accès à `m_completion` (`read`, `read_sliced`, `next_token`, `read_all`, `generation_status`, `abort`) sont protégés par `mutable std::mutex m_read_mutex` (`llm_api.hpp/.cpp`).
  - `B6-04` : `read_core` tente toujours une première lecture non bloquante pour `timeout=0` et évite la troncature à 0 ms pour `timeout=1`.
  - `B6-05` : `quantize_scalar` est sûr face à `NaN` (`quantization_api.cpp`).
  - `B6-06` : `py::implicitly_convertible<py::int_, ...>` ajouté sur les 3 enums de drapeaux (`pyhailort.cpp`).
  - `B6-07` : `LLMWrapper::create` vérifie `vdevice` et `vdevice->m_vdevice`.
  - `6-N01` / `6-N02` : `bench/validate_rebuilt_wheel.py` étendu à **14 checks** (incl. `b6_03_release_abort_race`, `b6_04_read_zero_timeout`, `b6_02_run_async_drop_job_no_uaf`), écrit `bench/results/validate_rebuilt_wheel.json` (`pyd_sha256: b6118e3a…`), wheel archivé (`AUDIT6_bcecc07a.whl`), `LC_ALL=C sort` dans `make_pyhailort_patch.sh`, patch régénéré (19 fichiers, 3 352 lignes).
- **Lots 1 & 2 (serveur, STT, LLM, dashboard, doc)** :
  - `6-C01` : `WorkerSupervisor.cancel(target_id)` câblé dans `chat_stream` et `vlm_stream`.
  - `6-C02` : `_is_hailo_fatal` et `is_transient_error` décident d'abord sur `status_code` ; `HailoRTException` générique sans statut n'est plus fatale.
  - `6-C03` : `validate_chat_body` valide types et bornes → HTTP 400 OpenAI.
  - `6-C04` (`R-05`) : `ContextLengthError` levée explicitement → HTTP 400 `context_length_exceeded` (mesuré **0,013 s** sur métal contre 34,35 s avant).
  - `6-C05` (`S-16`) : `_post_tile` détecte `[0, 1]` statiquement depuis `output_quant`.
  - `6-C06` : `authHeaders()` ajouté sur `/v1/clock` et `/v1/abort`, `/health` interrogé dans `refresh()`.
  - `6-C07` (`R-04`) : `_validate_swap_target` refuse les HEF non-GenAI avant d'arrêter le worker sain et restaure `(lora_name, active_path, active_model)` sur échec ; enveloppe OpenAI sur `/v1/swap` et `/v1/clock`.
  - `6-C08` (`S-03`) : `"task": task` propagé au payload STT hôte et à `CTranslate2WhisperDecoder` (`translate_id`).
  - `6-C09` (`S-19`) : nettoyage `_stop_stt_worker_unlocked()` sur timeout/EOF du chemin STT hôte.
  - `6-C10` (`S-09`) : déduplication sur jetons non vides (ponctuation détachée française).
  - `6-C13` / `6-C14` : validation du modèle avant les en-têtes SSE + erreurs post-en-têtes en événement SSE ; `settimeout(None)` après upgrade WebSocket + `TimeoutError`/`OSError` dans les boucles SSE.
  - `6-C15` (`D-02`) : support `parameters` (format Llama) dans le parser de `tool_calls`.
  - `6-C16` : `_VISION_TASKS_CATALOG["segment"]` → `yolo26s_sem` ; `S-04` (`prefix_messages and not tools`).
  - Docs : liens morts corrigés (`docs/LINUX-SESSION-RUNBOOK.md`, `NEXT_WORKSTREAMS.md`), `README.md` resynchronisé (`205 tests`, `506 JSON`, `14/14 checks`), `bench/check_readme_numbers.py` vert.
- **Validation** :
  - Tests : **205/205 OK** (`skipped=2`, `MOCKUGEN=1`, dont 11 nouveaux tests non circulaires dans `tests/test_audit6_fixes.py`).
  - Métal : `bench/results/validate_rebuilt_wheel.json` (**14/14** dans `testvenv` propre) et `bench/results/audit6_metal_probe.json` (**all_ok: true**, `recover_count: 0`).
