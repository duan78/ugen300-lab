# UGen300 — Audit complémentaire n°8 : état de l'audit 7, régressions, nouvelles pistes (2027-01-02)

**Base** : `main` = `1c38602` (8 commits depuis `7afe211`, base de l'[audit 7](UGEN300-AUDIT-7.md), 1 423 lignes ajoutées dont 347 dans `server.py` et 147 dans `llm.py`). **Suite** : 214 tests OK (2 skip, 56,3 s, `MOCKUGEN=1`, `unittest discover`). **Module** : ASUS UGen300 `usb/002:001`, fw 5.5.0 ; binding inchangé (`.pyd` `b6118e3a…` = wheel `bcecc07a…`, patch régénéré à l'identique, 3 352 lignes / 19 fichiers).

**Marques** : ✅ reproduit pendant cet audit (métal ou sans matériel, script dans `_tmp/audit8*/`) · 📖 confirmé par lecture croisée · 🤖 rapport d'agent, preuve citée puis relue · 🔬 à mesurer sur le module.

**Méthode** : diff `7afe211..1c38602` lu en entier pour le noyau ; cinq agents en lecture seule (concurrence serveur, validation/swap/tests, LLM/STT/vision, binding/benchs, infra/docs/CLI) avec repros sans matériel et test de mutation des nouveaux tests ; 16 stages de sondes sur un vrai serveur privé (port 8712, `--api-key`, jamais le serveur 8499) avec Llama-1B, Qwen2-1.5B et Qwen2-VL-2B, un redémarrage à chaud avec `--kv-dir`, un worker VLM piloté à la main et un essai de double résidence GenAI. Les revendications des §12–§15 de l'audit 7 (« tous les bugs P0/P1/P2 traités ») ont été revérifiées une par une.

## 1. Synthèse — ce qu'il faut savoir

| # | Constat | Gravité | Preuve |
|---|---|---|---|
| 1 | **Le P0 de l'audit 7 est corrigé et tient sur le module.** `cancel()` ne reprend plus `_lock` (`server.py:3158-3174`). Cinq déconnexions de suite après le 1ᵉʳ chunk : NPU libre en 0,46–0,56 s, chat suivant servi en ~1,1 s, `recover_count` inchangé ; fermeture avant le 1ᵉʳ octet : libre en 1,4 s. | ✅ | §2 sonde D |
| 2 | **Régression (7-O03) : la garde de contexte est aveugle pour les écritures denses.** Le « skip tokenize » ne vérifie que si `len(texte)//2 + max_tokens ≥ 1 920`. **Mesuré** : 3 700 caractères chinois = 3 431 jetons → HTTP **200**, `context_tokens` **3 492** pour une fenêtre de 2 048, sortie charabia, 14 s de NPU ; idem japonais (2 667), coréen (2 182), base64 (2 726), emoji (7 253, 27 s). Le gain réel de l'optimisation est de **15 ms** par requête. | **P1** | ✅ §2 K, T2 |
| 3 | **Régression (7-C04) : la marge fixe de 64 jetons est dépassée dès ~14 tours.** Overhead du template mesuré : 195 jetons pour 41 messages. **Mesuré** : conversation de 41 messages (1 943 jetons de contenu) → HTTP **200**, `context_tokens` **2 219**, charabia. Avec `tools`, 55 à 80 jetons de boilerplate ne sont pas comptés. | P1 | ✅ §2 M ; 🤖 |
| 4 | **La garde de `stream()` reste après `clear_context()` et la chauffe KV** (contrairement à la revendication §12 : seul `stream_raw` a été déplacé). **Mesuré** : tour 2 en 342 ms (préfill incrémental) ; une requête rejetée plus loin, le tour 3 repart à 6 444 ms. `summarize_long` n'est pas protégé, `VLMEngine` n'a aucune garde. | P1 | ✅ §2 X2 ; 🤖 |
| 5 | **`/v1/telemetry` avec un VLM résident tue le worker** (défaut préexistant, jamais sondé) : `engine.last_stats` n'existe pas sur `VLMEngine` → `AttributeError` hors du fil `genai_exec` → `os._exit(1)`. **Mesuré** : 1 appel → `/health` 503 ; requête VLM suivante 13,9 s au lieu de 1,4 s ; `recover_count` +1 à chaque fois. Le dashboard rafraîchit toutes les 3 s → boucle de crash. | **P1** | ✅ §2 VL |
| 6 | **Validation stricte (7-C08) : `max_tokens: null` ou `temperature: null` ferment la connexion** (les SDK OpenAI envoient `null`) ; `max_tokens: 10⁴⁰⁰` → `OverflowError` non attrapé ; `seed: 1e30` → 500 (`TypeError` pybind11) ; **`frequency_penalty: 0.0` → 500** (HailoRT 5.5.0 refuse 0, `llm.cpp:601` ; préexistant). `n`, `logprobs`, `json_schema`, `tool_choice`, `max_completion_tokens` restent ignorés en silence. | P1 | ✅ §2 V, V2 |
| 7 | **Swap (7-C06) : faux positif sur un modèle du catalogue.** `smollm2_135m_4L` (HEF non-GenAI, 4 couches) passe le check par substring → **mesuré** : worker tué, 500 avec le statut brut `65`, `/health` 503 jusqu'à la requête suivante (5,4 s). Le check de contenu est sauté sous `MOCKUGEN=1` (donc jamais testé en CI) et l'heuristique de dossiers passe avant. | P1 | ✅ §2 W ; 🤖 |
| 8 | **`KVCacheStore.open_buffer` (6-O08) : quatre défauts.** Verrou non réentrant tenu pendant tout le `yield` sur hit RAM (stdin du worker bloqué 0,25–1 s ; toute une génération VLM si le store est partagé) ; `except OSError` autour du `yield` → le corps s'exécute deux fois puis `RuntimeError: generator didn't stop after throw()` ; les hits disque `.kv` ne sont jamais promus en RAM (`items: 0` mesuré après 3 hits) ; sous Windows `replace()` sur un fichier mmappé → écriture perdue + fuite `*.kv.tmp`. Le chemin lui-même est correct sur le module (hit disque 341–359 ms, réponses cohérentes). | P1 | ✅ §2 KV ; ✅ sans matériel |
| 9 | **Infra** : `serve_supervised.py` orphanise le serveur et le worker NPU sous Windows (vérifié), ne poll jamais `/health`, loggue `--api-key` en clair ; `--config` permet toujours d'injecter `--worker` (vérifié) ; `ugen300 status/swap/abort` ignorent `UGEN_API_KEY` (401) ; `watchdog.py` ne voit ni serveur mort ni serveur figé et court-circuite avec le superviseur sur le reset USB. | P1 | ✅ 🤖 |
| 10 | **Toujours pas annulable** : chat non-stream (19,0 s de NPU perdues), `/v1/completions` (20,2 s), et **le préfill ne s'interrompt pas** (déconnexion pendant un prompt de 1 900 jetons : NPU occupé jusqu'à 7,21 s). | P1/P2 | ✅ §2 D |
| 11 | **STT** : `language: "auto"` (standard OpenAI) → 500 sur `host`, forcé en français sur ct2 ; `task` propagé mais jamais validé (replis `except TypeError` conservés) ; `/v1/audio/translations` → toujours de l'anglais, non documenté. **`tool_calls`** : `<\|python_tag\|>` fuit dans `content`, prose + JSON non parsé, `content=None` efface la prose légitime, `parameters`→`arguments` non mappé, rien en streaming, `tool_choice` ignoré. | P1 | 🤖 reproduit |
| 12 | **Routes** : racine JSON non-dict → connexion fermée sur `/v1/rerank`, `/v1/completions`, `/v1/swap`, `/v1/tokenize` ; `top_n: "abc"` ; VLM non-stream + swap invalide → 500 ; branche VLM du SSE sans `except Exception` (200 corps vide) ; pas de mappeur d'erreur unique (7-C09). | P2 | 🤖 reproduit |
| 13 | **Preuves et docs** : `validate_rebuilt_wheel.json` committé **sans** `wheel_sha256` (le code a changé, le script n'a jamais été rejoué) ; checks #11/#12/#13 du validateur toujours incapables d'échouer ; `bench_p04` lit une clé inexistante (`incremental` au lieu de `incremental_prefill`) → A/B non concluant ; `check_readme_numbers.py` plante en console cp1252 (exit 1, boucle « interdit » jamais exécutée) ; version `5.5.0+ugen300.N` jamais créée ; README 214 tests vs doc 212. | P2 | ✅ |
| 14 | **Mur prouvé** : pas de second moteur GenAI sur le même VDevice — `HailoRTStatusException 6` « KV-Cache is already in use by another model ». Le changement de modèle reste un respawn (5,4–6,1 s mesuré pour 1–1,6 Go). | — | ✅ §2 |
| 15 | **Appliqué et vérifié** : P0 `cancel()` ; `/v1/tokenize` `messages` + plafond 2 MiB (413) ; swap par contenu (tous les HEF non-GenAI testés → 400 propre, worker intact ; l'analyse d'en-tête coûte 30–190 ms jusqu'à 6,2 Go) ; `ValueError` du swap → 400/404 au lieu d'une connexion fermée ; SSE : erreur avec `code` + `[DONE]` + `X-Request-Id` ; bande latine fermée (1 973 → 400, 1 972 → 1 jeton clampé) ; 9 cas de validation → 400 ; `queue_depth` vivant ; `/8` correct (PSNR 46–48 dB, détection inchangée) ; STT `task` de bout en bout ; `.badge.err`. | — | §4 |

**Bilan chiffré** : 45 items suivis (27 de l'audit 7 + 18 reports des audits 5/6) → **3 appliqués** (7-C01, 7-O05, 6-O05), **21 partiels** (dont **3 avec régression** : 7-C04, 7-O03, 6-O08), **21 non appliqués**. Aucun des items binding B6 n'a bougé.

## 2. Sondes sur le module (faites pendant cet audit)

Serveur privé `python -m ugen300.server --model <HEF> --port 8712 --stt-backend mock --api-key <clé jetable>`, un seul processus sur le module à la fois, arrêt par `taskkill /T`. Scripts : `_tmp/audit8/probe_module8.py` (stages S, V, V2, X, X2, K, M, Q, T, T2, W, D, KV, VL, J, J2), `probe_dual.py`, `probe_vlm_diag.py`, `probe_vlm_tel.py`, `worker_vlm_manual.py`, `vlm_inproc.py` ; journaux `probe_module8.log`, `probe_dual.log`, `vlm_telemetry_kill.log`.

| Sonde | Résultat | Verdict |
|---|---|---|
| **S** démarrage | sain en 4,1–5,5 s (Llama-1B), 12,9 s (Qwen2-VL-2B) ; `/v1/telemetry` expose `queue_depth`, `worker_alive` et toujours `_id`/`event` ; 14 modèles au catalogue dont `smollm2_135m_4L` ; `/metrics` sans clé → 200 | ✅ / ⚠ |
| **V** validation | `stream:"false"`, `max_tokens: Infinity`, `top_k: 10⁹`, `frequency_penalty: 10` → 400 avec `param` ; `seed: 1e30`, `10³⁰`, `2⁶³` → **500 `TypeError: incompatible function arguments`** ; `n: 5`, `logprobs`, `json_schema`, `role: banana`, `tool_choice:"banana"`, `enable_thinking:"yes"`, `max_completion_tokens` → 200 silencieux ; `max_tokens: 1e18` → 200 (clampé par la garde) | ✅ 400 ; ⚠ 500 / silencieux |
| **V2** null et bornes | `max_tokens: null`, `temperature: null`, `max_tokens: 10⁴⁰⁰`, `seed: 10⁴⁰⁰` → **connexion fermée** ; `frequency_penalty: 0.0` → **500 `HailoRTInvalidArgumentException`** (Llama-1B et Qwen2-1.5B) ; `presence_penalty: 0.0` → 200 ignoré ; `prefix_messages:"str"` → 500 `TypeError` ; `required_keys: 123` → 500 `TypeError` ; sur Qwen2-1.5B : `role: banana`, message sans `content`, `content` en liste, `tools:[{}]`, schéma invalide → 200, worker intact | 🔴 / ✅ (hypothèse « code 8 fatal » non reproduite) |
| **X** frontière latine | 1 900 → 200, `context_tokens` 1 962 ; 1 972 → 200, 1 jeton (clamp à 1), 2 019 ; 1 973 → 400 ; 1 998 → 400 ; 9 604 jetons → 400 en 37 ms (non-stream) ; en SSE : 200 + erreur `invalid_request_error` `code: context_length_exceeded` + `[DONE]` + `X-Request-Id` | ✅ 7-C04 côté latin |
| **X2** état incrémental | conversation de 1 500 jetons : tour 1 TTFT 5,78 s (fin naturelle), tour 2 **342 ms** ; requête de 9 604 jetons → 400 en 37 ms ; tour 3 **6 444 ms** | 🔴 garde après les effets de bord |
| **K** écritures denses | 3 700 car. (2 600 pour emoji) : zh 3 431 jetons (0,93/car.) → 200, ctx 3 492, `'selectiveёнiferoy mm, 8V et. B v G infFocus'`, 14,1 s ; ja 2 603 → ctx 2 667, charabia ; ko 2 120 → ctx 2 182 ; base64 2 668 → ctx 2 726 ; emoji 7 200 (2,77/car.) → ctx 7 253, `'I ce\nI ce\n…'`, 27 s ; th 0,50, hi 0,50, ar 0,40 → dans la fenêtre | 🔴 7-O03 |
| **M** multi-tour | overhead template de 41 messages = **195 jetons** ; 41 messages, `est_in` 1 943, `avail` 41 → 200, `context_tokens` **2 219**, 41 jetons `'aButtagerimlokpambaenplaoir p v loul…'` | 🔴 marge 64 |
| **Q** file | 3 flux concurrents : `queue_depth` 2 → 1 → 0, TTFB 0,95 s / 13,2 s / 25,6 s, `inflight` reste 0 ; `/metrics` : `ugen300_queue_depth` | ✅ |
| **T / T2** tokenize | 3 MiB → 413 ; 1,9 MiB → 536 717 jetons en 0,86 s ; `messages` → 6 jetons ; vide ou `text: 123` → 400 ; latence IPC ≈ **15 ms** de 12 à 7 500 caractères (min 3,8 ms pour 2 117 jetons) | ✅ / gain 7-O03 = 15 ms |
| **W** swap | `models/community/yolo11s_kitti.hef` → 400 (réseaux `['best_v8']`) en 0,1 s ; `Whisper-Small` → 400 ; `siglip2_l_16_256_text_encoder` (597 Mo) → 400 en 0,02 s (règle de dossier) ; `proto_tiny_4k` → 400 ; inexistant → 404 ; `README.md` → 400 ; chat avec `models/vision/yolov8n.hef` → 404 (non-stream et stream) ; aller-retour Qwen2-1.5B **6,06 s** / retour 5,36 s ; auto-swap par le chat 7,71 s | ✅ 7-R04, 7-C06 côté vrai négatif |
| **W** `smollm2_135m_4L` | `/v1/swap` → **500 `'HailoRTStatusException: 65'`** en 1,66 s, `/health` **503**, `worker_alive: false` ; chat suivant : respawn 5,38 s, `recover_count` 1 | 🔴 faux positif du catalogue |
| **D1** stream fermé ×5 | NPU libre en 0,46–0,56 s à chaque fois ; chat suivant 1,05–1,15 s ; `recover_count` inchangé | ✅ P0 corrigé |
| **D2** fermé avant le 1ᵉʳ octet ×2 | libre en 1,38–1,46 s ; chat suivant OK | ✅ |
| **D3 / D4** non-stream | chat non-stream : occupé **19,0 s** ; `/v1/completions` : occupé **20,2 s** (`inflight` 1) | ⚠ 7-O02 non appliqué |
| **D5** pendant le préfill | prompt de 1 900 jetons, fermeture à 1,0 s : NPU libre à **7,21 s** (= fin du préfill), aucun jeton décodé | ⚠ préfill non interruptible |
| **KV** RAM puis disque | `--kv-dir` vierge : 1ʳᵉ vue TTFT 1 709 ms (`miss`), 2ᵉ 1 693 ms (`deferred`), 3ᵉ/4ᵉ **340 ms** (`hit`, réponses cohérentes avec le prompt système) ; **redémarrage** : 1ʳᵉ requête `hit` disque via mmap **359 ms**, puis 343 / 341 ms ; blob 48,38 Mo ; `/v1/kv/stats` après 3 hits disque : `items: 0` | ✅ chemin correct ; ⚠ pas de promotion RAM |
| **VL** VLM | en processus direct : 3 `analyze()` OK, les 2ᵉ/3ᵉ réutilisent le KV image (TTFT 344 ms contre 1 034), processus vivant. **Dans le serveur** : `analyze` 1,42 s ; un `GET /v1/telemetry` → `/health` **503** ; `analyze` suivant **13,90 s** ; `/metrics` ne déclenche rien ; `analyze` suivant 0,64 s | 🔴 `telemetry` tue le worker |
| **J / J2** JPEG `/8` | 6000×3375 : décodage plein 37,2 ms (57,9 Mo RGB), `/4` 16,0 ms (3,6 Mo), `/8` 13,7 ms (0,9 Mo) ; PSNR vs plein : `/4` 52,5 dB (256) / 49,0 (640), `/8` 47,8 / 41,7 ; embeddings SigLIP-2 par le serveur : cos(`/8`, équivalent `/4`) = **0,974**, cos(`/8`, `/8`) = 1,000 ; vs référence 3000 px : `/4` 0,964, `/8` 0,957 ; détection yolov8n : 2 boîtes (0,81/0,76) contre 3 (0,81/0,76/0,26) | ✅ neutre en détection ; ⚠ à valider en retrieval |
| **Double résidence** | `LLMEngine(Llama-1B)` puis `VLMEngine(Qwen2-VL-2B)` sur le même `UGenDevice` : `HailoRTStatusException: 6` « Failed to acquire KV-Cache. KV-Cache is already in use by another model » ; 3ᵉ moteur : idem ; DRAM libre 7 058 Mo après `open()`, 6 149 Mo après Llama-1B ; module sain après | mur |

Le module est resté sain (`hailortcli scan` → `usb/002:001`) ; aucune récupération hors celles déclenchées exprès (`smollm2`, `telemetry` VLM).

## 3. Régressions et défauts mis au jour

### 8-R01 · Garde de contexte aveugle pour les écritures denses — P1 ✅
`llm.py:909-910` (et `:707-708` dans `stream_raw`) : `need_exact = bool(tools) or (len(est_text) // 2 + base_ctx + max_tokens >= self._max_ctx - 128)` ; sinon `est_in` reste `None` et **aucune** vérification ni clamp n'a lieu. L'hypothèse « ≤ 1 jeton pour 2 caractères » est fausse pour le chinois (0,93 jeton/caractère mesuré sur Llama-3.2-1B), le japonais (0,70), le base64 (0,72), le coréen (0,57), les emoji (2,77). La bande de charabia de l'audit 7, fermée pour le latin, est donc rouverte dès 2 200 jetons réels pour ces contenus, avec 10 à 27 s de NPU gaspillés par requête au lieu d'un 400 en 37 ms. Ce que l'optimisation économise : ~15 ms d'IPC (`T2`) ; la tokenisation elle-même est locale au CPU dans le worker (`llm.cpp:252-258`, 🤖). `summarize_long` (`llm.py:1151-1184`) découpe en morceaux de 3 200 caractères : chaque morceau dense passe sans vérification, et l'étape de réduction n'a aucun budget (🤖 reproduit).
- **Correctif** : toujours tokeniser, mais ne payer qu'une fois — cache `{hash(message) → nb jetons}` par modèle et ne tokeniser que les messages nouveaux d'un tour à l'autre ; ou compter le prompt **rendu** par le template (c'est ce qui part au NPU). Retirer l'heuristique `len//2`.

### 8-R02 · Marge fixe de 64 jetons — P1 ✅
`llm.py:918` : `avail = max_ctx − base_ctx − est_in − 64`. L'overhead réel dépend du nombre de tours (195 jetons mesuré pour 41 messages, soit ~4,8 par message ≈ 9 par tour ; +8 par tour retrouvé sur les tokeniseurs hors-ligne 🤖) et, avec `tools`, de 55 (Llama) à 80 (Qwen) jetons de boilerplate que `json.dumps(tools)` ne contient pas. Dès que l'overhead dépasse 64, le clamp `max_tokens = avail` conduit à `est_in + overhead + avail > max_ctx` par construction.
- **Correctif** : (a) `est_in = len(tokenize(prompt rendu))`, marge = 32 ; (b) sinon, mesurer au chargement de chaque modèle l'overhead d'une conversation factice à 1, 2, 10 et 40 messages et l'interpoler ; (c) pour `tools`, compter le rendu réel ou une constante par modèle.

### 8-R03 · `KVCacheStore.open_buffer` — P1 ✅
`llm.py:241-277`. (a) Sur hit RAM, `yield self._mem[key]` s'exécute **sous** `with self._lock:` : le verrou est tenu pendant `clear_context()` + `load_context()` (0,25–1 s), et pendant **toute** la génération dans `VLMEngine.analyze` si le store est partagé ; le fil stdin du worker (`kv.stats()` sur `telemetry`, `server.py:1415`) bloque → `cancel` et `abort` attendent (✅ `stats_wait_ms=350`). (b) `except OSError: pass` (`264-265`) entoure le `yield mm` : une `OSError` levée par le corps relance le corps avec `yield self.get(key)` puis lève `RuntimeError: generator didn't stop after throw()` (✅). (c) Un `.kv` de 0 octet → `ValueError: cannot mmap an empty file` non attrapée. (d) Les hits disque `.kv` ne sont plus promus en RAM (`items: 0` mesuré sur le module après 3 hits). (e) `_write_disk` : `tmp.replace(fp)` sous Windows lève `PermissionError` si `fp` est mmappé → avalé par `except OSError: pass`, le `.kv.tmp` (50–180 Mo) reste et `_prune_disk` l'ignore (suffixe `.tmp`) ; `p.unlink()` en échec fait `break` au lieu de `continue` (✅).
- **Correctif** :
  ```python
  with self._lock:                       # hit RAM : référencer, ne pas tenir
      blob = self._mem.get(key)
      if blob is not None:
          self._mem.move_to_end(key); self.hits += 1
  if blob is not None:
      yield blob                         # hors verrou : bytes immuable, le refcount suffit
      return
  # disque : try/except autour de open()+mmap() UNIQUEMENT, yield dans try/finally
  ```
  noms temporaires uniques (`f"{key}.{os.getpid()}.{threading.get_ident()}.tmp"`), suppression du `.tmp` en échec, nettoyage des `*.tmp` dans `_prune_disk`, `fp.stat().st_size == 0` → miss, promotion RAM après N hits (ou exposer `disk_items` dans `stats()`).

### 8-R04 · Validation stricte : `null` et grands entiers — P1 ✅
`server.py:424-460` : `math.isfinite(val)` sur un entier JSON à plus de 308 chiffres lève `OverflowError` hors de tout `try` ; `None` est accepté par `validate_chat_body` puis `int(body.get("max_tokens", 256))` (`3996`) lève `TypeError` → connexion fermée dans les deux cas. `seed` est transmis brut (`4003`) à un setter C++ `uint32_t` → 500 au-delà de 2³²−1 ou pour un flottant.
- **Correctif** : `isinstance(val, int) and not isinstance(val, bool)` pour `max_tokens`/`top_k`/`seed` (jamais `math.isfinite` sur un `int`) ; `0 ≤ seed ≤ 4 294 967 295` ; `x = 256 if body.get("max_tokens") is None else body["max_tokens"]` (idem `temperature`, `top_p`, `top_k`, `seed`, `stop`).

### 8-R05 · `frequency_penalty: 0.0` → 500 — P1 ✅
`llm.py:1031-1032` transmet `frequency_penalty` dès qu'il n'est pas `None`, alors que HailoRT 5.5.0 exige une valeur non nulle (`llm.cpp:601`, lu dans les sources `_dl/hailort-550`). `0` est la valeur par défaut d'OpenAI : tout client qui l'envoie explicitement reçoit un 500 (Llama-1B et Qwen2-1.5B mesurés). Préexistant, mais la nouvelle validation accepte `0.0` et l'achemine.
- **Correctif** : `if frequency_penalty: gen_kw["frequency_penalty"] = float(frequency_penalty)` ; documenter qu'une valeur nulle = désactivé.

### 8-R06 · Swap : faux positif du catalogue, contournement sous mock — P1 ✅
`server.py:2416-2430` : le contenu est accepté si un nom de réseau contient l'un de `("__prefill", "__tbt", "base_model__", "llama", "qwen", "gemma", "deepseek", "llm", "vlm", "phi", "mistral", "smollm")`. `smollm2_135m_4L.hef` (réseau `smollm2_135m_4L`, InferModel 4 couches) est accepté via `"smollm"` — et il figure dans `/v1/models`. Résultat mesuré : worker tué, 500 `HailoRTStatusException: 65` brut (B6-10), 503 jusqu'à la requête suivante. Le check est sauté quand `is_mock()` même pour un vrai fichier (impossible à tester en CI 🤖) ; la règle de dossier `vision`/`zoo_bench` passe **avant** le contenu ; `"phi"`/`"llm"`/`"vlm"` matchent n'importe quel nom (`delphi` 🤖) ; après rollback pas de respawn de l'ancien modèle (503 paresseux, 6-N10).
- **Correctif** : retirer `smollm2_135m_4L` du catalogue (ou le marquer `kind: other`) ; exiger `__prefill` **et** `__tbt` (ou une liste explicite de noms de réseaux GenAI connus) au lieu de substrings de famille ; exécuter le check dès que `p.is_file()`, avant la règle de dossier ; respawn de `old_path` après un échec ; nommer le statut dans l'erreur.

### 8-R07 · `queue_depth` / `worker_alive` périmés dans les replis — P2 🤖
`server.py:3139-3144` : `telemetry()` met en cache une réponse complète (avec `worker_alive: True`, `queue_depth`, `busy`) dans `_last_telemetry` puis la ressert telle quelle sur `WorkerTimeout`/`RuntimeError` → `worker_alive: True` sur un worker mort, `busy: True` périmé (reproduit). `queue_depth` ne compte que `chat_stream` (pas VLM, completions, STT).
- **Correctif** : ne pas cacher les champs volatils ; les recalculer dans chaque branche ; étendre le compteur aux autres routes GenAI.

### 8-R08 · `_stt_stderr_tail` écrit, jamais lu — P2 🤖
`server.py:2613-2622` : la deque STT est remplie mais plus aucun code ne la lit (l'ancien `[stt]` a été retiré de `_stderr_tail`) → plus aucun diagnostic sur un crash STT.
- **Correctif** : l'initialiser dans `__init__`, la vider au respawn, l'inclure dans les erreurs de démarrage/EOF STT.

### 8-R09 · Preuves non rafraîchies — P2 ✅
`bench/results/validate_rebuilt_wheel.json` (13:11:16) n'a pas de `wheel_sha256` : le code de `validate_rebuilt_wheel.py:287-299` n'a jamais été rejoué (§14 de l'audit 7 le prétend). `bench_p04_kv_defer_ab.py:36` lit `st.get("incremental")` alors que la clé est `incremental_prefill` (`llm.py:950`) et n'enregistre pas `kv_build_deferred` : l'A/B ne montre rien (`delta_ms: −7,7` sur 7 200 ms). `check_readme_numbers.py:81` imprime `→` et plante en cp1252 (exit 1, la boucle des sous-chaînes interdites ne s'exécute pas). `pyproject.toml` listé dans le script de patch mais `version = "5.5.0"` : `5.5.0+ugen300.N` n'existe nulle part.
- **Correctif** : rejouer le validateur (venv propre → module → `.venv`) et committer le JSON (sha wheel **et** `.pyd`, hôte, version HailoRT) ; corriger les clés du bench P-04 et documenter la décision ; `sys.stdout.reconfigure(encoding="utf-8")` ; bump de version local.

### Défauts préexistants mis au jour par cet audit
- **8-D01 · (P1) ✅ `telemetry` tue le worker quand le moteur est un VLM.** `server.py:1415` lit `engine.last_stats` ; `VLMEngine` ne définit cet attribut que dans `stream()` (`llm.py:1331`) et en mock (`1256`) → `AttributeError` dans la boucle stdin → `except BaseException … os._exit(1)` (`1865-1870`). Mesuré : 1 appel → 503 ; +12,5 s sur la requête suivante ; dashboard (3 s) → crash-loop. **Correctif** : `getattr(engine, "last_stats", {})` ; n'appeler `os._exit` que sur `_is_hailo_fatal(e)` dans la boucle stdin.
- **8-D02 · (P1) ✅ garde de `stream()` après les effets de bord** (voir synthèse 4, sonde X2). `generate_json` (`llm.py:1125`) efface avant de vérifier ; les essais 2–3 peuvent lever `ContextLengthError` non attrapée (🤖).
- **8-D03 · (P1/P2) ✅ non-stream, `/v1/completions`, préfill non annulables** (sondes D3–D5) ; `_run_complete` et `_run_vlm_analyze` ne s'inscrivent ni dans `active_rid` ni dans `queued_futures` ; `vlm_stream` n'a pas de `_stop_worker_unlocked()` après un drain échoué (🤖 reproduit : `genai_exec` occupé, chunks dans `_resp_q`).
- **8-D04 · (P1) 🤖 STT** : `language: "auto"` → `ValueError` sur `faster-whisper` (500) et `50265 <|fr|>` sur ct2 (`stt.py:227`) ; `task` non validé ; replis `except TypeError` (`server.py:1488-1491`, `2027-2030`) qui rejouent en `transcribe` ; `task=task` non lowercasé vers `hf.generate` ; `prompt`/hotwords, `temperature`, VAD, `timestamp_granularities` ignorés.
- **8-D05 · (P1) 🤖 `tool_calls`** : `<|python_tag|>{…}` (format natif Llama-3.2) non reconnu → fuit dans `content` ; `parse_qwen_tool_call` (`llm.py:162-188`) ne mappe pas `parameters`→`arguments` (émet `{}`), échoue sur son propre format mock `{"tool": "nom"}`, et `server.py:4194` met `content=None` même quand le modèle a écrit de la prose autour de l'appel autour de l'appel ; `json.dumps` double-encode des `arguments` déjà en chaîne (`4200`).
- **8-D06 · (P1) ✅ infra** : `scripts/serve_supervised.py` — sous Windows un `taskkill` sans `/T`, une déconnexion de session ou un crash du lanceur laisse `ugen300.server` + worker NPU orphelins (vérifié : port toujours occupé, `/health` 200 après `terminate()`), pas de Job Object, Ctrl+C atteint lanceur **et** serveur (`taskkill /T /F` pendant le `shutdown()` du serveur) ; aucun polling `/health` ; reset USB en boucle sur une erreur de config/port ; `--api-key` imprimé en clair (`:124`) et transmis sur argv. `ugen300 status/swap/abort` : 401 même avec `UGEN_API_KEY`, pas de `--api-key`, traceback brut, fuite `_id`/`event` (`cli.py:253-277`). `--config` : `setattr(a, attr, v)` après `parse_args()` → `{"worker": "x.hef"}` entre directement dans `_worker_main` (vérifié). `scripts/watchdog.py` : santé = `bench/.LOCK` + sonde squeezenet, jamais `/health` ni la table des processus ; TOCTOU sur le lock avant `probe()`/`restart()` ; pas de backoff ni plafond ; `--interval 0` non validé.
- **8-D07 · (P1/P2) 🤖 routes** : `_read_json()` n'exige pas un `dict` ; `top_n` de `/v1/rerank` hors `try` ; `/v1/completions` mappe tout sur 500 ; `/v1/embeddings` renvoie `{"error": str}` ; VLM non-stream : swap invalide → 500, crash worker → 400 ou 409 ; VLM SSE : pas de `except Exception` après les en-têtes ; `model: "default"` (`4099`) court-circuite `require_model_path` ; `X-Request-Id` absent sur `/metrics`, `/`, STT text/srt/vtt ; `_id`/`event` fuient sur rerank, vision, audio, WS.
- **8-D08 · (P1) 📖 `VLMEngine`** : aucun `_max_ctx`, aucune garde sur `stream`/`analyze`/`ask_followup` (8 tours d'image chaude, `/v1/vlm/followup` sans limite) ; `_run_vlm_analyze` non inscrit dans `active_rid` ; `active_rid[0]` jamais remis à `None` après `_run_vlm_stream`/`_run_vlm_followup` → un `cancel` tardif peut avorter une requête sans rapport (🤖 reproduit).

## 4. État de l'audit 7, item par item

Légende : ✅ appliqué · ⚠ partiel · ⚠▸ partiel **avec régression** · ✗ non appliqué. Lignes dans l'état `1c38602`.

### 4.1 Corrections (7-C)

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| 7-C01 | Deadlock `cancel()` | ✅ | `3158-3174` ; métal 5×/2× ; test avec vrai `Lock`. Reste : non-stream, completions, `_run_vlm_analyze` non couverts (8-D03) |
| 7-C02 | `active_rid` VLM | ⚠ | inscrit dans `_run_vlm_stream` (`1717`) et `_run_vlm_followup` (`1763`), jamais remis à `None` ; `complete`/`vlm_analyze` absents ; rien dans `queued_futures` |
| 7-C03 | Respawn STT hôte | ⚠ | respawn + file locale `2631`, `3058-3070` ; mais seuls `host` (pas `faster-whisper`/`fw`) respawn, pas de disjoncteur (respawn à chaque requête si l'enfant meurt, 120 s si il bloque), `json.loads(line)` non protégé → orphelin, délai non borné (120 s + `timeout_s`) ; aucun test |
| 7-C04 | Garde de contexte | ⚠▸ | marge 64 et `tools` comptés ; **mais** `stream()` toujours après `clear_context()` (8-D02), marge sous-évaluée (8-R02), skip dense (8-R01), VLM et `summarize_long` sans garde |
| 7-C05 | `_is_hailo_fatal` fail-closed | ⚠ | liste explicite `481-485` ; mais `4` (`TIMEOUT`), `69/70/72` (`*_NOT_ACTIVATED`), `73` (`DEVICE_IN_USE`), `83/84`, `76/78` restent non fatals → zombie ; `HailoRTStatusException` brut (sans `status_code`) toujours fatal ; `device.py:66` non synchronisé (`36`, `87`, `89`) ; test qui épingle 27 codes sur 99 |
| 7-C06 | Swap par contenu | ⚠▸ | `HEF()` sans device, 20–190 ms même à 6 Go ✅, tous les HEF non-GenAI → 400 ✅ ; faux positif `smollm2_135m_4L` (8-R06), contournement mock, dossier avant contenu, pas de respawn après rollback, statut `65` brut |
| 7-C07 | `task` de bout en bout | ⚠ | propagé sur les 6 backends ✅, `translate_id` dynamique ✅ ; aucun 400 `unsupported_task`, replis `except TypeError` conservés, `language: auto` cassé (8-D04) |
| 7-C08 | Validation stricte | ⚠▸ | `stream` bool, `isfinite`, `top_k ≤ 200 000`, pénalités ✅ ; `null`/`10⁴⁰⁰` ferment la connexion (8-R04), flottants acceptés pour des entiers, `seed` non borné, `frequency_penalty: 0` → 500 (8-R05), `n`/`logprobs`/`json_schema`/`tool_choice`/`max_completion_tokens` ignorés, autres routes non validées |
| 7-C09 | Mappeur d'erreur unique | ✗ | aucune route ne l'utilise ; incohérences listées en 8-D07 |
| 7-C10 | `_post_tile` 2ᵉ moitié | ✗ | `server.py:914-921` : images plus petites que la tuile letterboxées et non recadrées (🤖 reproduit, bord gris 114) ; `qp is None` sans `output_range` |
| 7-C11 | Petits | ⚠ | `.badge.err` ✅, `_decode_stt_stream_done` supprimé ✅, `X-Request-Id` SSE ✅ ; `_public()` ✗ (`_id`/`event` fuient toujours), `X-Request-Id` sur `/metrics`/STT ✗, docs ✗ |

### 4.2 Robustesse et optimisations (7-N, 7-O)

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| 7-N01 | Branche VLM du SSE | ✗ | pas de `except Exception` après en-têtes (`4038-4066`) ; `WorkerTimeout` → 200 corps vide (🤖) |
| 7-N02 | `serve_supervised`, `watchdog` | ⚠▸ | handler `SIGTERM` ajouté mais inefficace sous Windows (8-D06), pas de polling, pas de sonde « chat 4 jetons » ; watchdog : `try/except` seulement |
| 7-N03 | Plafond, `/metrics`, `--config`, fuites, santé, verrou | ✗ | aucun appliqué (confirmé sur le module : `/metrics` sans clé 200 ; `--config` → `--worker` ; 503 paresseux mesuré) |
| 7-N04 | Validateur du binding | ⚠▸ | `wheel_sha256` dans le code seulement ; #11/#12/#13 inchangés ; JSON committé périmé (8-R09) |
| 7-N05 | `pyproject.toml` dans le patch | ⚠▸ | listé dans le script, mais aucune version locale n'existe → aucun hunk ; patch == script (re-vérifié) |
| 7-N06 | Extras / CI | ⚠ | `onnxruntime` ✅ ; `soundfile` importé par rien ; `hailo_platform` dans aucun extra ; `full` sans `torch`/`transformers` ; CI toujours `pip install -e .` seul |
| 7-N07 | README et vérificateur | ⚠ | lignes 14/27/78/97/340 corrigées ; restent 66 (`zlib`), 104 (`deskew`, `videos_b64`), 350–355 ; nombres de perf absents ; 8 routes et 10 commandes CLI non documentées ; vérificateur plante en cp1252 et ne voit pas `214` vs `212` |
| 7-N08 | `prefix_messages` + `tools` | ✗ | `llm.py:812` inchangé ; `"not-a-list"` → 500 (mesuré) |
| 7-N09 | Divers serveur | ⚠▸ | deque STT mais jamais lue (8-R08) ; `pump()` local ✅ ; `_inflight` sans STT ni files ✗ ; `image/*` brut sans `known_tasks` ✗ ; R-07 ✗ |
| 7-N10 / 7-N11 | Binding, apps | ✗ | aucun fichier touché ; B6-07 aggravé : `call_guard<gil_scoped_release>` sur `create()` VLM/Speech2Text alors que `m_vdevice` est lu sans garde pendant que `release()` fait `std::exchange` sous GIL |
| 7-O01 | File visible | ⚠▸ | `queue_depth` + jauge ✅ (métal) ; pas d'événements `queued`/`started`, périmé dans les replis (8-R07) |
| 7-O02 | Annulation non-stream | ✗ | mesuré 19,0 s / 20,2 s perdus |
| 7-O03 | Compte sans RPC | ⚠▸ | appliqué avec l'heuristique `len//2` (8-R01) |
| 7-O04 | Normalisateur `tool_calls` | ✗ | le SSE avec `tools` émet le JSON brut dans `delta.content` (🤖) |
| 7-O05 | Bornes routes multiplexées | ✅ | 2 MiB → 413 (métal) ; 1,9 MiB coûte quand même 0,86 s de `genai_exec` |

### 4.3 Reports des audits 5 et 6

| ID | État | Preuve / reste |
|---|---|---|
| 6-C11 / 6-C12 | ✗ | arène et anneau STT intouchés |
| 6-O05 | ✅ | `/8` pour `vision_infer` (≥ 5 120 px) et `multimodal_embed` (≥ 4 096 px) ; jamais pour VLM/OCR/restore/upscale/face ; PSNR mesurés, détection inchangée ; bench sur bruit, sans précision (8-N02) |
| 6-O06 | ⚠ | bench P-04 cassé (8-R09), défaut non inversé — à juste titre sur cette preuve |
| 6-O08 | ⚠▸ | `open_buffer` appliqué avec quatre défauts (8-R03) ; gain « −48,37 Mo » mesuré au `tracemalloc`, n = 1, sans contrôle de sortie ; sur le module hit disque 341–359 ms ≈ hit RAM 340 ms |
| 6-N03 / 6-N04 | ⚠ / ⚠ | voir 7-N02 |
| 6-N05 / 6-N07 / 6-N08 / 6-N10 / 6-N11 | ✗ | plafond de connexions, `/metrics` sous clé, `--config`, santé paresseuse, verrou `UGenDevice` |
| 6-N09 | ⚠ | arrêt du STT si `swap_model` échoue à l'init ✅ ; l'arène fuit encore si `_resolve_stt_architecture()` lève, TLS chargé après `create_server()` (certificat invalide → workers orphelins), `sup_ref` mort |
| B6-06…B6-10, B6-18 | ✗ | inchangés ; `read_all` tient `m_read_mutex` pendant tout son délai (600 s) → `abort()` bloqué ; pas de `Py_IsInitialized()` dans les deleter |

### 4.4 Revendications des §12–§15 de l'audit 7

| Revendication | Réalité |
|---|---|
| « Garde déplacée **avant** `clear_context()` » | vrai dans `stream_raw` seulement (X2 : 6 444 ms) |
| « `wheel_sha256` enregistré dans meta » | vrai dans le code, faux dans le JSON committé |
| « `/v1/tokenize` accepte `messages` » | vrai, mais sans template, et une `content` en liste est convertie par `str()` (base64 d'image tokenisé 🤖) |
| « `_stt_stderr_tail` séparé » | vrai, mais jamais lu |
| « Handler SIGTERM arrêtant proprement l'arbre » | jamais déclenché sous Windows (orphelin vérifié) |
| « 210/210 » puis « 212/212 » | 214 au `unittest discover` (conforme au README) ; le §15 du doc dit 212 |
| « Tous les bugs P0/P1/P2 critiques traités » | non : 21 partiels, 21 non appliqués, 3 régressions, 9 défauts préexistants P1 (§3) |

## 5. Nouvelles pistes

### 5.1 Corrections

- **8-C01 · (P0) Garde de contexte sans heuristique** — toujours tokeniser avec un cache par message, ou compter le prompt rendu ; rejouer `probe_module8.py K M X X2` (zh/ja/emoji/base64, 41 messages, tour après rejet) comme critère d'acceptation.
- **8-C02 · (P0) `telemetry` sur VLM** — `getattr(engine, "last_stats", {})`, `self.last_stats = {}` dans `VLMEngine.__init__`, et dans la boucle stdin ne sortir que sur `_is_hailo_fatal(e)` ; test : worker mock avec `engine_type="vlm"` + `telemetry` doit répondre.
- **8-C03 · (P1) Validation v3** — `null` = absent ; `type(val) is int` + bornes uint32 pour `max_tokens`/`top_k`/`seed` ; `frequency_penalty` nul non transmis ; `prefix_messages`/`required_keys`/`tools[].function` typés ; 400 explicite pour `n > 1`, `logprobs`, `json_schema`, `tool_choice` non `"auto"` tant qu'ils ne sont pas implémentés (8-F).
- **8-C04 · (P1) `open_buffer`** — code proposé en 8-R03 ; test de mutation : un thread `stats()` ne doit pas attendre pendant `load_context` ; une `OSError` du corps ne doit pas relancer le corps.
- **8-C05 · (P1) Swap** — retirer le faux positif du catalogue, `__prefill` + `__tbt`, check même sous mock quand le fichier existe, respawn après rollback, statut nommé, test sur les 17 HEF de `models/genai*` (tous doivent passer) et 256 HEF vision/zoo (tous rejettés).
- **8-C06 · (P1) Garde avant effet de bord dans `stream()`, `generate_json`, `summarize_long` (découpe par jetons + budget de réduction), `VLMEngine` (`max_context_capacity()`).**
- **8-C07 · (P1) Infra Windows** — Job Object `KILL_ON_JOB_CLOSE` + `CREATE_NEW_PROCESS_GROUP` pour l'enfant ; polling `/health` + option « chat 4 jetons avec timeout » ; backoff et plafond de redémarrages ; sonde de port avant spawn ; `--api-key` via `UGEN_API_KEY` et masqué dans les logs ; `--config` avec allowlist et re-parse ; CLI `--api-key`/`UGEN_API_KEY` ; watchdog `--health-url` et verrou de redémarrage partagé.
- **8-C08 · (P1) Annulation** — sonder le socket dans la boucle non-stream (chat, VLM, `/v1/completions`) et envoyer `cancel` ; inscrire `complete`/`vlm_analyze` ; remettre `active_rid` à `None` en `finally` ; `_stop_worker_unlocked()` après un drain VLM échoué.
- **8-C09 · (P1) Parseur `tool_calls` partagé** — `<\|python_tag\|>`, `{"tool": …}` (dict ou str), `parameters`→`arguments`, arguments non double-encodés, prose conservée hors du span, `tool_choice: "none"` honoré.
- **8-C10 · (P1) STT** — `language` normalisé (`auto`/vide → détection ou pas de jeton de langue), `task` validé → 400, suppression des deux `except TypeError`, documentation « translation → anglais ».
- **8-C11 · (P2) Routes** — `_read_json` exige un `dict` ; `except Exception` sur VLM SSE et chat non-stream ; mappeur d'erreur unique (7-C09) ; `param` correct ; `413` uniforme et `close_connection` ; `Content-Length < 0` rejeté ; retirer le contournement `model: "default"`.
- **8-C12 · (P2) `_is_hailo_fatal`** — classification par nom de statut, codes zombie fatals côté worker, `args[0]` lu sur l'exception brute, table figée sur les 99 codes, `device.py` synchronisé.
- **8-C13 · (P2) Preuves** — rejouer et committer le JSON du validateur ; corriger `bench_p04` ; `check_readme_numbers.py` en UTF-8 et occurrences interdites élargies (`212`, `zlib`, `deskew`, `videos_b64`) ; bump `5.5.0+ugen300.1`.
- **8-C14 · (P3)** — `_public()` qui retire `_id`/`event` partout ; `X-Request-Id` sur `/metrics`, `/`, STT texte ; `_stt_stderr_tail` branché ; `_post_tile` 2ᵉ moitié ; `chat_stream` : `try` dès `_alloc_req` (fuite `_pending[rid]` si `_write_stdin` lève 🤖) ; `queue_depth` : `entered = True` sous `q_lock`.

### 5.2 Robustesse

- **8-N01 · (P2) Préfill non interruptible** — mesuré 7,21 s ; 🔬 tester `abort()` pendant `write()` sans le serveur (mur ou piste) ; en attendant, au moins ne pas décoder après le préfill (déjà le cas).
- **8-N02 · (P2) Benchs qui ne prouvent rien** — `bench_o08` : 5 échantillons alternés, `psutil` pour la RAM réelle, égalité des jetons générés après chargement mmap ; `bench_o05` : photo réelle + PSNR + dérive d'embedding (mesuré 0,974) et, si la recherche SigLIP est une fonctionnalité affichée, un mAP avant/après ; `audit7_metal_probe.py` : borner `elapsed_s` (2,36 s enregistré mais non asserté), ajouter les sondes H (non-stream), D (swap), K/M (contexte) — `all_ok` peut être vrai avec une régression.
- **8-N03 · (P2) STT hôte** — respawn pour `faster-whisper`/`fw`, disjoncteur (3 échecs → 503 explicite), `json.loads` protégé + nettoyage de l'enfant, délai global borné.
- **8-N04 · (P2) Packaging / CI** — extra `hailo-platform` (ou doc du wheel), `full` + `torch`/`transformers`, `soundfile` retiré ou utilisé, `export_whisper_small_chunks` introuvable (`transcribe.py:280`) ; CI : extras, `check_readme_numbers.py`, lint, cohérence patch/wheel, `branches` sans `ubuntu-support`.
- **8-N05 · (P2) Docs** — un seul `docs/STATUS.md` (architecture, HEAD, comptes et sha vérifiés par script, backlog actif) vers lequel pointent README, `CLAUDE.md`, `LINUX-SESSION-RUNBOOK.md`, `NEXT_WORKSTREAMS.md` ; README : lignes 66, 104, 350–355, tableau des routes et de la CLI, résultats de perf avec méthodologie.
- **8-N06 · (P2) Apps et scripts** (7-N11 reporté) — `--tag` ignoré, `voice_qa.py` (re-découpage, `join_windows_dedup`, fuite tmp), `npu_rag.py` `dev._vdevice`, chemins en dur, `recover_ugen300.sh` (`usbreset`, `pkexec` interactif) ; les trois apps ouvrent leur propre `VDevice` alors que le serveur le détient → `HAILO_LIBUSB_FAILURE` ; prévoir un mode `--server`.
- **8-N07 · (P3) Binding** — B6-06…B6-10, B6-18, 7-N10 reportés ; priorité à l'aggravation B6-07 (garde `m_vdevice` ou retrait du `call_guard` sur `create()`).

### 5.3 Optimisations

- **8-O01 · (P2) Compte de jetons à coût nul sans heuristique** — cache par message (hash SHA-1 du contenu + modèle) : le tour N ne tokenise que ses messages nouveaux ; gain = celui que 7-O03 visait (15 ms d'IPC), sans le risque.
- **8-O02 · (P2) Décodage VLM avec `max_dim`** — `_put_rgb(image_b64)` sans `max_dim` pour le VLM (`server.py:2733`) : une image 6000 px est décodée en plein (37 ms, 57,9 Mo) puis copiée dans l'arène avant réduction côté worker ; `/4` suffirait (16 ms, 3,6 Mo) pour une entrée ≤ 672 px.
- **8-O03 · (P2) Cache KV disque par défaut + préchauffage** — `--kv-dir` est opt-in alors que le hit disque mmap vaut 341–359 ms contre 1 709 ms (mesuré) ; répertoire utilisateur par défaut, préchauffage des préfixes système connus au démarrage, promotion RAM après 2 hits.
- **8-O04 · (P2) Préfixe KV avec `tools`** — `if prefix_messages and not tools` (`llm.py:812`) : les définitions d'outils sont un préfixe stable une fois rendues ; 🔬 mesurer le hit avec `tools` sur Llama et Qwen.
- **8-O05 · (P3) `/v1/tokenize`** — la tokenisation est CPU locale (`llm.cpp:252`) mais passe par le fil stdin : 1,9 MiB = 0,86 s pendant lequel `cancel`/`telemetry` attendent ; la faire tourner hors de la boucle stdin, plafond 256 Kio.
- **8-O06 · (P3) Multipart** — `img_bytes` est encodé en base64 pour être décodé aussitôt (`server.py:3703`) ; passer `image_raw` ; jusqu'à 32 Mo de transfert évité.
- **8-O07 · (P3) LoRA** — `lora_name` existe (`LLMParams`) : un changement d'adaptateur pourrait remplacer un respawn de 5–6 s ; aucun adaptateur LLM sur disque (🔬 compiler un LoRA).
- **8-O08 · (P3) Cascade de modèles** — loi mesurée `tok/s ≈ 15,4 GB/s ÷ taille HEF` : un 0,5 B compilé tournerait vers 25 tok/s pour le routage, l'extraction et la classification, le 1B gardant la conversation (DFC sur le poste Linux).
- **8-O09 · (P3) File** — événements `queued`/`started` (7-O01 2ᵉ moitié) et `queue_depth` sur VLM/completions/STT.

### 5.4 Fonctionnalités

- **8-F01 · (P2) Suite de conformité OpenAI** — faire tourner le SDK `openai` officiel contre le serveur mock (`chat.completions.create` avec `max_tokens=None`, `frequency_penalty=0`, `stream_options.include_usage`, `max_completion_tokens`, `tools`) ; chaque champ non supporté doit donner un 400 documenté, jamais un 500 ni un silence.
- **8-F02 · (P2) `usage` en streaming** — `prompt_tokens`/`completion_tokens` dans le dernier chunk quand `include_usage` ; aujourd'hui `usage` n'existe qu'en non-stream (`completion_tokens` seul).
- **8-F03 · (P2) `response_format: json_schema`** — mapper `required` du schéma sur `required_keys` et utiliser le retry de `generate_json` ; `prefill_json` existe déjà.
- **8-F04 · (P2) `tool_calls` en streaming** — accumuler puis émettre `delta.tool_calls` + `finish_reason: "tool_calls"` ; `tool_choice` nommé = préremplir `<\|python_tag\|>{` (🔬 selon le modèle).
- **8-F05 · (P2) Clés admin / inférence** — `/v1/swap`, `/v1/clock`, `/v1/abort` restreints à une clé admin ou à `--allow-admin` ; `/metrics` sous clé.
- **8-F06 · (P3) STT par requête** — `prompt`/hotwords, `temperature`, VAD, `timestamp_granularities`, `language: auto` réel (détection ct2).
- **8-F07 · (P3) TTS Kokoro** — l'encodeur est compilé (`docs/E2-KOKORO-ENCODER-DFC-5.5.0.md`, `models/community/kokoro_82m_enc/`) : il manque le décodeur/vocoder (hôte, ISTFTNet) et une route `/v1/audio/speech` en WAV.
- **8-F08 · (P3) Vision** — batch d'images, `videos_b64` annoncé dans le README mais jamais parsé, `--tag` de `multimodal_search.py`.

## 6. Qualité des tests

`tests/test_audit7_fixes.py` (10 tests) et les retouches de `test_audit6_fixes.py` : 20/20 verts. Test de mutation (🤖, en mémoire, aucun fichier modifié) :

| Test | Échoue si on annule la correction ? | Ce qu'il rate |
|---|---|---|
| `test_7r01_cancel_no_deadlock_inside_chat_stream` | oui si `with self._lock` revient ; **non** si `cancel()` ignore l'acquittement et renvoie `False` | vrai `Lock` ✅, mais `_write_stdin` stubbé ; pas de 2ᵉ `chat_stream` réel, pas de `vlm_stream().close()`, pas de repli `abort()` |
| `test_7c05_is_hailo_fatal_fail_closed` | oui ; **non** si 57 codes basculent | épingle 27 codes sur 99, pas l'exception brute |
| `test_7r05_context_guard_before_clear_and_tools` | oui sur `stream_raw` ; **non** si `stream()` efface avant la garde | ne teste que `stream_raw`, ne passe jamais `tools` malgré son nom |
| `test_7c08_validate_chat_body_strict` | oui sur 6 cas ; **non** si `max_tokens=12.7` redevient accepté | `null`, `10⁴⁰⁰`, flottants, `seed > 2³²`, `frequency_penalty: 0` |
| `test_7c06_swap_rejects_whisper_hef` | oui si `startswith("whisper")` disparaît ; **non** si tout le check de contenu est supprimé | aucun HEF réel, ne voit ni le contournement mock ni le faux positif |
| `test_7c07_decode_windows_propagates_task` | oui sur la chaîne mock ; **non** si `task=task` est retiré de `transcribe.py:500` ou des trois payloads serveur | `mock=True` rend la ligne 500 inatteignable ; ne passe pas par la route |
| `test_7o03_short_prompt_skips_tokenize_rpc` | oui si le seuil disparaît | ne teste qu'un caractère ; aucun cas dense |
| `test_6o08_kv_store_open_buffer_mmap` | oui si `open_buffer` renvoie des `bytes` | ni hit RAM, ni `OSError`, ni fichier vide |
| `test_6c04` / `test_6c01` | oui | `tokenize` stubbé à 2 100 ; verrou neuf |

**Sans aucun test** : respawn STT hôte, `telemetry` sur VLM, drain après `cancel`, `queue_depth`, branche VLM du SSE, rollback de swap. **Recommandation** : un test de mutation par correctif (appliquer, inverser, vérifier rouge) ; intégrer au script métal committé les sondes K (denses), M (multi-tour), X2, H (non-stream), D (swap) et un `telemetry` après `/v1/swap` vers un `-vl`.

## 7. Vérifié et écarté pendant cet audit — ne pas re-creuser

- **`cancel()`** : correct et robuste (5 déconnexions, `recover_count` stable) ; IPC mux thread-safe (`_mux_lock`, `_stdin_lock`, file par requête).
- **La bande latine est fermée** : 1 972 jetons acceptés avec clamp à 1, 1 973 rejetés ; 9 604 → 400 en 37 ms ; SSE correct.
- **Swap par contenu** : les 13 HEF LLM/VLM de `models/genai*` passent, les 4 Whisper et les 256 HEF `vision`/`zoo_bench` sont rejetés ; `HEF()` ne lit que l'en-tête (30–190 ms jusqu'à 6,2 Go) ; il s'exécute avant `_acquire_write()` et sans tenir `_lock`.
- **`/8`** : libjpeg-turbo 3.1.2 via OpenCV 5.1.0, letterbox identique au décodage plein, PSNR 46–48 dB contre `/4`, détection yolov8n équivalente ; s'applique rarement (≥ 5 120 px).
- **`open_buffer` côté mémoire** : `load_context(mm)` copie synchronement le tampon (session `write()` bloquant) ; fermer le mapping à la sortie est sûr ; `.kvz` passe par `get()` et est promu ; `bytes()` sur une vue numpy en lecture seule fonctionne.
- **KV sur le module** : hit RAM 340 ms, hit disque mmap après redémarrage 359 ms, réponses cohérentes avec le prompt système sur les quatre chemins.
- **STT `task`** : la plomberie atteint les 6 backends, `translate_id` résolu dynamiquement, `join_windows_dedup` tient sur de l'anglais.
- **Un `role` invalide ne tue pas le worker** sur Llama-1B ni Qwen2-1.5B (l'hypothèse « `HAILO_INTERNAL_FAILURE` (8) fatal sur erreur de template » n'est pas reproduite).
- **Chaîne binding** : patch régénéré identique (`080ded8b…`), `.pyd` identique dans wheel/testvenv/`.venv`, porte « venv propre » respectée pour la course enregistrée.
- **Wheel et JSON de benchs** concordent avec les messages de commit (nombres juste mal qualifiés, voir 8-R09 et 8-N02).

## 8. Murs déjà prouvés — rappel et ajout

Nouveau : **un seul moteur GenAI par VDevice** (KV-cache exclusif, `HAILO_INVALID_OPERATION` 6) → pas de LLM + VLM résidents, pas de changement de modèle sans respawn ; **le préfill n'est pas interrompu par `cancel`** (7,21 s mesurés ; à confirmer hors serveur). Inchangés : GIL pour abort/tok/s · `dma_map`/HRT-15167 · lot natif `run(list)` · `get_cache_buffers()` · `run_async_for_duration` · `set_model` (LLMParams) · `write()` staging · reranker batch · murs de compilation DFC 5.5.0 · TDT compute-bound · un seul `generate()` par LLM · 2 048 jetons de contexte · CTranslate2 + VDevice dans le même processus · `frequency_penalty = 0` refusé par HailoRT.

## 9. Ordre d'exécution suggéré (ROI décroissant)

**Lot 0 — aujourd'hui, sans matériel sauf la vérification finale**
1. 8-C01 : retirer l'heuristique `len//2` (toujours tokeniser) et compter le prompt rendu ; critère : sondes K, M, X2 vertes.
2. 8-C02 : `telemetry` sur VLM (`getattr`), sortie de la boucle stdin réservée aux erreurs HailoRT fatales.
3. 8-C03 : `null` = absent, entiers stricts et bornés, `frequency_penalty` nul non transmis ; 400 pour les champs non supportés.
4. 8-C04 : `open_buffer` (verrou, `OSError`, fichier vide, `.tmp`).
5. 8-C05 : retirer `smollm2_135m_4L` du catalogue + `__prefill`/`__tbt` + check sous mock + respawn après rollback.

**Lot 1 — une à deux journées, sans matériel**
6. 8-C06 : garde avant effet de bord (`stream`, `generate_json`, `summarize_long`, VLM).
7. 8-C08 : annulation non-stream / completions / VLM non-stream.
8. 8-C07 : `serve_supervised` (Job Object, `/health`, clé via env), `--config`, CLI, watchdog.
9. 8-C09 + 8-C10 : parseur `tool_calls`, STT `language: auto` et `task` validé.
10. 8-C11 + 8-C12 : racine JSON `dict`, `except Exception` VLM SSE, mappeur d'erreur, `_is_hailo_fatal` par nom.
11. 8-C13 + 8-N02 + 8-N05 : preuves rafraîchies, benchs corrigeables, `docs/STATUS.md`.

**Lot 2 — quelques jours**
12. 8-F01 à 8-F05 : conformité OpenAI, usage en stream, `json_schema`, `tool_calls` en stream, clés admin.
13. 8-O01 à 8-O04 : cache de compte, décodage VLM, KV disque par défaut, préfixe avec `tools`.
14. 8-N04 + 8-N06 : packaging/CI, apps en mode `--server`.
15. Reports : 6-C11/6-C12 (arène), 7-N10/B6 (binding), `_post_tile`.

**Lot 3 — à mesurer sur le module**
16. 8-N01 (abort pendant `write()`), 8-O07 (LoRA), 8-O08 (petit modèle), 8-F06/8-F07 (STT par requête, TTS).

## 10. Garde-fous pour l'exécution

- Un seul processus sur le module à la fois ; ne jamais toucher le serveur 8499 d'un autre agent ; arrêt par `taskkill /PID <pid> /T /F` de **son** arbre seulement.
- **Toute optimisation d'une garde de sûreté se valide avec les cas qui l'attaquent** : écritures denses (zh, ja, emoji, base64), conversation de 40 tours, requête rejetée au milieu d'une conversation, `tools` — sur le module, pas en mock.
- **Toute correction de concurrence se teste par fermeture de générateur mid-stream sous timeout de thread** (mock) **et** par la sonde D sur le module ; `/health` ne voit ni un verrou tenu ni un worker qui meurt sur `telemetry`.
- **Un JSON de preuve ne se committe pas sans avoir rejoué le script qui le produit** ; un bench sans contrôle de sortie (jetons générés, embedding, PSNR) ne prouve qu'une durée.
- **Un test par correctif doit rougir quand le correctif est retiré** (test de mutation) ; une correction « appliquée » sans test de mutation est « non vérifiée ».
- `acquire_lock()` est un no-op sous `MOCKUGEN=1` : tester un verrou sans MOCKUGEN et sans `open()`.
- Récupération d'un module coincé : `hailortcli fw-control reset --reset-type reboot` (sans élévation).

## Annexe — artefacts de cet audit (git-ignorés)

- `_tmp/audit8/probe_module8.py` (16 stages, serveur privé 8712), `probe_dual.py` (double résidence), `probe_vlm_diag.py`, `probe_vlm_tel.py`, `worker_vlm_manual.py` + `vlm_inproc.py` (worker VLM piloté à la main), `check`-logs : `probe_module8.log`, `probe_module8_results.json`, `probe_dual.log`, `vlm_telemetry_kill.log`, `vlm_diag_*.log`, `probe_server8*.out`.
- `_tmp/audit8_server/` (concurrence : `repro_cancel_and_ipc.py`, `repro_worker_active_rid_abort.py`, `repro_queue_depth_telemetry.py`, `repro_stt_respawn.py`, `repro_http_routes.py`), `_tmp/audit8_valid/` (`probe_t1_validate.py`, `probe_t2_status.py`, `probe_t3_hefs.py`, `probe_t4_routes.py`, `probe_t5_mutations.py`, `hef_scan_results.json`), `_tmp/audit8_engine/` (`repro_context_guard.py`, `repro_kv_cache.py`, `repro_jpeg_stt_tools_tile.py`, `measure_tokens_and_templates.py`, `tokens_report.txt`), `_tmp/audit8_bind/` (`regen.patch`), `_tmp/audit8_infra/`.
- `_tmp/audit8_server.diff`, `audit8_llm.diff`, `audit8_transcribe.diff`, `audit8_tests.diff`, `audit8_infra.diff`, `audit8_docs.diff`, `audit8_bench.diff`, `audit8_tests_baseline.log`.

## 11. Contre-audit & vérifications complémentaires

Relecture ciblée sur `main @ 1c38602` : **les constats P0/P1 vérifiés sont confirmés à la ligne près** :

- **`8-D01` (P1 — `/v1/telemetry` tue le worker VLM)** : confirmé — `ugen300/server.py:1415` lit `engine.last_stats` directement au lieu de `getattr(engine, "last_stats", {})`.
- **`8-R05` (P1 — `frequency_penalty: 0.0` → 500)** : confirmé — `ugen300/llm.py:1031-1032` teste `if frequency_penalty is not None:` au lieu de `if frequency_penalty:`.
- **`8-R03` (P1 — `KVCacheStore.open_buffer`)** : confirmé — sur hit RAM le `yield` s'exécute sous `with self._lock:`, et sur disque `except OSError:` englobe `yield mm`.
- **`8-R01` (P1 — `7-O03` heuristique `len//2`)** : confirmé — aveugle sur les écritures denses (CJK, emoji, base64) ; à remplacer par une tokenisation systématique avec cache par message (`8-O01`).
- **`8-R09` (précision mineure)** : sous console PowerShell UTF-8, `python bench/check_readme_numbers.py` sort en code `0` (`✅ README synchronisé`), mais `sys.stdout.reconfigure(encoding="utf-8")` reste pertinent pour les consoles `cp1252`.

**Verdict** : audit de très grande qualité, factuel et directement actionnable. Le **Lot 0** (§9 : `8-C01`, `8-C02`, `8-C03`, `8-C04`, `8-C05`) est prêt à être exécuté en priorité absolue.
