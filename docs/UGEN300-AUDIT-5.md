# UGen300 — Audit complémentaire n°5 : corrections, optimisations, fonctionnalités (2027-01-02)

> **Base** : `main` @ `ac36352`, après les quatre vagues déjà exécutées (pyhailort P/R/L → `PERF_PLAN` Z/R/G → C/O/F → H–K).
> **État de départ** : suite mock **175 OK, 2 skipped** (52,8 s). Un serveur **mock** (`mock-llm.hef`, port 8499) tournait déjà ; il n'a pas été touché. **Le module n'a pas été sollicité** pendant cet audit.
> **Méthode** : lecture intégrale de `ugen300/server.py` (3 528 l.), `llm.py` (1 435), `ipc.py`, `device.py` + quatre audits parallèles (vision, STT/embeddings, infra/CLI/supervision, binding C++) ; chaque piste P0/P1 re-vérifiée dans le code avant d'être retenue.
>
> **Marques de confiance** — ✅ reproduit sans matériel dans cette session (`_tmp/audit5/verify_claims.py`, journal `_tmp/audit5/results.log`) · 📖 confirmé par lecture croisée du code (lignes citées) · 🤖 rapporté par un agent avec preuve citée, non re-vérifié ligne à ligne · 🔬 nécessite une mesure sur le module avant de promettre un gain.

Les voies déjà fermées par la mesure (PERF_PLAN §4, DEEP-AUDIT §10, REMAINING_WORKSTREAMS §4.1/§6) ne sont pas reprises : voir §8.

---

## 1. Synthèse — les 20 pistes de plus haute valeur

| # | ID | Sév. | Piste | Conf. |
|---|---|---|---|---|
| 1 | S-01 | P0 | `POST /v1/clock` ouvre un 2ᵉ `VDevice` **dans le superviseur** → blocage jusqu'à 900 s sur le verrou tenu par le worker, puis 500. Bouton « Set » du dashboard mort sur matériel (le test X9 ne passe qu'en mock). | ✅ |
| 2 | S-08 | P0 | `ugen300 serve` ignore `UGEN_API_KEY` (seul `python -m ugen300.server` le lit) → API sans auth alors que l'aide le promet. | ✅ |
| 3 | S-02 | P0 | Chat VLM multi-tours : une question de suivi en chaîne pure est **ignorée**, la 1ʳᵉ question est reposée. | ✅ |
| 4 | S-07 | P0 | `face` et `hand` n'inversent pas le letterbox (échelle sans offset de padding) : +114 px d'erreur en 720p, ArcFace aligné sur des keypoints faux. | 📖 |
| 5 | S-06 | P0 | `task=segment` pointe par défaut sur `yolo26s_seg` (instance-seg) → argmax sémantique sur une tête de détection = masque aberrant ; `yolo26s_sem.hef` est sur disque. | 📖 |
| 6 | S-03 | P0 | `/v1/audio/translations` n'est honoré que par `npu-genai` : `host`/`npu-ct2` transcrivent (le `task` n'est jamais transmis au process STT). | 📖 |
| 7 | S-05 | P0 | Abort **global** : une requête en file qui expire ou dont le client part avorte la génération **d'un autre client**, puis le drain échoue → worker tué → tous les flux en cours tombent. | 📖 |
| 8 | S-04 | P0 | `tools` ajouté en cours de conversation → préfill incrémental + tools sur contexte non frais → exception fatale → worker tué. | 📖 🔬 |
| 9 | S-12 | P0 | Arène de sortie STT (32 MiB) jamais libérée pendant le flux : au-delà de **~130 s** d'audio turbo chaque fenêtre dort **5 s** avant repli base64 (≈ 85 s de sommeil mort sur 5 min). | 📖 |
| 10 | S-13 | P0 | `_spawn_stt_worker_unlocked()` fait `free_all()` sur l'arène **partagée** pendant que des requêtes vision/VLM y détiennent des descripteurs ; `get()` ne valide ni `gen` ni bornes. | 📖 |
| 11 | S-09 | P0 | `join_windows_dedup` : `_norm_word` ne garde que `[a-z0-9]` → tout mot non latin devient `""` et les n-grammes vides se « dédupliquent » → **73 % d'un texte russe effacé** (repro agent). | 📖 |
| 12 | S-10 | P0 | `load_audio` (PyAV) : les formats entrelacés (FLAC, PCM stéréo) sortent en `(1, samples×ch)` int16 → `mean(axis=0)` = 1 échantillon DC par trame, sans normalisation. | 📖 |
| 13 | S-14 | P0 | `scripts/windows/configure_usb_power.ps1` boucle sur `$pid` (variable automatique **en lecture seule**) → la partie registre du durcissement USB échoue toujours. | ✅ |
| 14 | S-15 | P0 | `is_transient_error()` cherche `"COMMUNICATION_CLOSED"` ; l'exception réelle est `HailoCommunicationClosedException("Communication closed failure…")` → jamais retentée. | ✅ |
| 15 | S-20 | P0 | `create_server()` spawn le supervisor **avant** de binder le port (orphelins si port pris) ; sur Windows deux serveurs peuvent lier le **même** port (reproduit). | ✅ |
| 16 | P-01 | P1 | `transcribe`/`stt_encode*` s'exécutent dans la boucle stdin du worker (+ `_lock` superviseur tenu en batch) → tout le multiplexage O1 est gelé pendant l'encodage. | 📖 |
| 17 | P-03 | P1 | `VLMEngine.stream()` n'utilise ni l'image chaude ni le KV (re-encodage à chaque tour : TTFT 1 468 vs 627 ms) ; `analyze()` paie un `save_context()` (~0,9 s) sur chaque nouvelle image. | 📖 🔬 |
| 18 | P-02 | P1 | Gros résultats worker→superviseur en JSON texte : **79 ms** mesurés (pire cas, 12,6 Mo) dont 12,6 ms de double `json.loads` dans le pump. | ✅ |
| 19 | B-01 | P0 | Binding : `run_async` sans callback capture des **pointeurs bruts** vers les tableaux NumPy dans la lambda de complétion ; si le job est lâché avant la fin du DMA → use-after-free. | 📖 |
| 20 | R-01 | P1 | HTTP/1.1 sans timeout idle : 20 connexions keep-alive oisives = 21 threads bloqués à vie (reproduit) ; aucune limite de concurrence. | ✅ |

---

## 2. Corrections fonctionnelles — le résultat servi est faux ou la route est cassée

### S-01 · `/v1/clock` ouvre le device dans le superviseur — P0 ✅
`server.py:3232-3243` appelle `get_device().set_nnc_clock_mhz()` dans le **processus superviseur** → `device.py:286-299` → `open()` → `acquire_lock()` (`device.py:114-138`, `UGEN_LOCK_TIMEOUT` = 900 s). Le worker détient déjà ce verrou depuis son `open()`.
- **Preuve** : lecture croisée + V7 (deux `UGenDevice` en mode réel : le 2ᵉ acquéreur bloque jusqu'à son timeout, `RuntimeError: UGen300 busy`). En mock, `acquire_lock()` et `set_nnc_clock_mhz()` court-circuitent — d'où un test X9 vert.
- **Effet** : thread HTTP bloqué 15 min puis 500 (Windows et Linux, `flock` exclusif aussi).
- **Correctif** : commande IPC `{"cmd":"set_clock","mhz":…}` exécutée par le worker (il possède `_ctrl`), route `sup.set_clock()` via `_worker_request_mux(timeout_s=15)`.

### S-02 · Chat VLM : la question de suivi est ignorée — P0 ✅
`_extract_vision_request` (`server.py:916-937`) ne collecte que les messages dont `content` est une **liste**. V6 : au tour 2 (`user` = « And what colour is the wall? ») la question envoyée est `'What is on the table?'`. Si les tours suivants sont aussi des listes, toutes les questions sont concaténées en une seule.
- **Correctif** : question = texte du **dernier** message `user` (str ou liste) ; historique en messages texte ; image seulement au premier tour utilisateur, puis chemin image chaude (cf. P-03).

### S-03 · `/v1/audio/translations` ne traduit pas — P0 📖 (= agent T-03)
Le serveur calcule `stt_task` (`server.py:2975-2976`) mais : process STT hôte → payload sans `task` (`2583`), `_stt_worker_main` → `tr.transcribe(pcm, language=…)` (`1717`) ; `transcribe.py:146/164/328` n'ont pas de paramètre `task` ; le décodeur CT2 code `self.transcribe_id` en dur (`stt.py:196`). Seul `NativeSpeech2TextTranscriber` (`transcribe.py:556-569`) mappe `Speech2TextTask.TRANSLATE`.
- **Correctif** : propager `task` dans les 3 payloads + `faster_whisper.transcribe(task=)`, jeton `<|translate|>` côté CT2 ; 400 explicite si le backend ne sait pas traduire.

### S-04 · `tools` en cours de conversation tue le worker — P0 📖 🔬
`llm.py:773-777` : `tail = self._try_incremental(msgs)` n'est **pas** gated sur `not tools` → `_raw_stream(tail, tools=tools)` sur un contexte **non frais** ; HailoRT y refuse tools (`HailoRTInvalidOperationException`) → `_is_hailo_fatal` (`server.py:379-387`) → `os._exit(1)` → respawn 5–7 s, moteurs vision et KV perdus, autres requêtes tuées.
- **Sonde** : tour 1 sans tools, tour 2 = historique + réponse rejouée + `tools`.
- **Correctif** : `if not tools` devant `_try_incremental` (idem pour `prefix_messages` + tools).

### S-05 · Abort global, pas par requête — P0 📖
`chat_stream` (`server.py:2691-2712`) : `finally` → si non terminé → `self.abort()` (pipe → `engine.abort()` du flux **en cours, quel que soit le propriétaire**) puis drain de **sa propre** file pendant 3 s. Requête B en file derrière A (genai_exec = 1 thread) qui time-oute en première ligne (300 s — atteint dès ~6 requêtes 4B empilées) ou dont le client part : A est avorté, puis B démarre et génère « dans le vide » → pas de `done` en 3 s → `_stop_worker_unlocked()` → **worker tué**, C/D en erreur.
- **Correctif** : côté worker `_active_rid` + commande `cancel` (`_id`) : en file → `future.cancel()` + réponse `done/cancelled` ; actif et même `_id` → `engine.abort()` ; actif et autre `_id` → rien. Côté superviseur : envoyer `cancel` au lieu de l'abort global ; événements `queued`/`started` pour que le chrono de première ligne reparte sur `started` ; heartbeat SSE (`: ping` tous les 10 s) tant que le premier token n'est pas là (les proxys coupent à 60 s).

### S-06 · `task=segment` utilise un HEF d'instance-seg — P0 📖 (= agent V-02)
`_TASK_DEFAULT_HEF["segment"] = "yolo26s_seg"` (`server.py:394`) ; la branche `segment` (`863-874`) fait `semantic_argmax(outs[output_names[0]])` sur une tête de détection. `yolo26s_sem.hef` existe sous `models/zoo_bench` et c'est lui que le bench a utilisé (`bench/results/vision_tasks.json` : `hef: yolo26s_sem`).
- **Correctif** : `"segment": "yolo26s_sem"` (`_find_vision_hef` cherche déjà `zoo_bench`) + test « tout défaut de tâche se résout et appartient à la bonne famille de décodeur ».

### S-07 · `face` et `hand` n'inversent pas le letterbox — P0 📖 (= agent V-01)
`decode_scrfd` (`postprocess.py:490-500`) et `decode_hand_landmark` (`697-698`) remappent par simple rapport `img_w / in_w` sans soustraire le padding (`pl`, `pt`) ; `detect` et `pose` utilisent `_remap_box` (`server.py:817-821, 910-912`), pas `face` (`826`) ni `hand` (`906`). Erreur nulle sur image carrée — exactement le seul cas testé (`test_p4_decode_scrfd_quant_parity` : 640×640).
- **Correctif** : passer `(pl, pt, nw, nh)` aux deux décodeurs, ou remapper dans le serveur comme pour `pose` ; test non carré (1280×720) avec vérité connue.

### S-08 · `ugen300 serve` ignore `UGEN_API_KEY` — P0 ✅
`cli.py:86` passe `api_key=args.api_key` ; `create_server()` ne lit jamais l'environnement ; seul `server.py:main()` (`3509`) le fait ; l'aide (`cli.py:287`) promet le fallback. Stack `serve_supervised.py`/unit systemd lancée avec `UGEN_API_KEY` → sans auth.
- **Correctif** : résoudre l'env **dans `create_server()`**, loguer « auth: on/off » au démarrage, test mock + env → 401.

### S-09 · Transcripts non latins effacés par la déduplication — P0 📖 (= agent T-02)
`stt.py:51-58` : `re.sub(r"[^a-z0-9]", "", s)` vide tout mot cyrillique/arabe/CJK/grec ; dans `_dedup_consecutive_ngrams`, des séquences de jetons vides « correspondent » et sont supprimées (repro agent : 8 mots sur 11 perdus en russe).
- **Correctif** : garder `ch.isalnum()` après NFKD, refuser les n-grammes contenant un jeton vide.

### S-10 · `load_audio` : formats entrelacés et PCM entier cassés — P0 📖 (= agent T-01)
`transcribe.py:86-92` : `to_ndarray()` d'un format *packed* donne `(1, samples×channels)` int16 → `mean(axis=0)` → une valeur DC par trame, sans division par 32768.
- **Correctif** : `av.AudioResampler(format="fltp", layout="mono", rate=target_sr)` dans la boucle, ou reshape `(-0, channels)` + moyenne + normalisation ; test FLAC stéréo 440 Hz.

### S-11 · SigLIP-2 image : résultat de `cv2.resize(dst=…)` jeté — P1 🤖 (= agent MM-01)
`multimodal.py:93-100` : si l'entrée n'est pas RGB uint8 (RGBA, gris, float32), OpenCV alloue un autre tableau au lieu d'écrire dans `dst` ; `_img_in_buf` garde les pixels de l'image précédente. Embedding faux avec HTTP 200.
- **Correctif** : normaliser l'entrée (canal alpha, gris → RGB, float → uint8), `np.copyto` si même forme, sinon copier le tableau retourné.

### S-12 · Arène de sortie STT : 5 s de sommeil mort par fenêtre — P0 📖 (= agent I-07)
`stt_out_arena = make_arena(32.0)` (`server.py:1003`) → `wait_s=5.0` (`ipc.py:61-62`). Fenêtre turbo `[1,500,1280]` float32 = **2,56 Mo** → **13** fenêtres de 10 s. `release()` n'est jamais appelé pendant `stt_encode_stream` (un seul `free_all()` avant la boucle, `1328-1329`) : la 14ᵉ attend 5 s puis repli base64. En batch : une attente de 5 s puis **toutes** les fenêtres en base64 JSON. `put()` (`ipc.py:116-126`) n'a pas de rejet immédiat quand `need > size`.
- **Correctif** : `wait_s=0.0` pour cette arène, fast-fail si `need > self.size`, anneau 3–4 slots avec acquittement par fenêtre décodée (ou `free_all` par requête + arène 128 MiB). Sonde : un clip turbo de 5 min, attendre 0 repli.

### S-13 · `free_all()` au respawn STT + `get()` sans validation — P0 📖 (= agents I-04 / T-04)
`_spawn_stt_worker_unlocked()` (`server.py:2202-2204`) efface l'arène partagée : un respawn STT à chaud (découvert en cours de requête pipelinée — le thread décodeur démarre avant l'envoi de l'encodage, `2536-2542`) invalide les descripteurs RGB/audio d'autres requêtes. `PayloadArena.get()` (`ipc.py:135-140`) ne vérifie ni `gen` ni bornes → lecture silencieuse d'un autre payload. En batch, `self._lock` est relâché entre `stt_encode` et le décodage CT2 (`2402-2439`), deux requêtes STT peuvent se réutiliser les offsets de `stt_out_arena`.
- **Correctif** : retirer le `free_all()` du spawn STT ; `get()` valide `off/n` et `(n, gen)` contre `_live` ; verrou dédié englobant encode **et** décodage d'une requête STT.

### S-14 · `$pid` PowerShell en lecture seule — P0 ✅ (= agent I-05)
`scripts/windows/configure_usb_power.ps1:15-16` : `foreach ($pid in …)` → `VariableNotWritable` dès la première itération ; `EnhancedPowerManagementEnabled`, `SelectiveSuspendEnabled`, `AllowIdleIrpInD3` ne sont **jamais** écrits.
- **Correctif** : `$devPid` ; `$ErrorActionPreference = 'Stop'` en tête du script.

### S-15 · `is_transient_error` aveugle à `Communication closed` — P0 ✅ (= agent I-09)
`device.py:41-58` : jeton `"COMMUNICATION_CLOSED"` ; l'exception réelle est `HailoCommunicationClosedException("Communication closed failure…")` (`pyhailort.py:148-149`). Ni le nom de classe ni le message ne contiennent le jeton → échec immédiat au lieu de réessayer à `open()`.
- **Correctif** : ajouter `HailoCommunicationClosedException`, `Communication closed`, `LIBUSB_ERROR_IO/NO_DEVICE/PIPE/BUSY/TIMEOUT`, `HAILO_DRIVER_OPERATION_FAILED` ; test unitaire.

### S-16 · Upscale/restore : petites images et dtype de sortie — P1 🤖 (= agents V-04 / V-05)
- Entrée plus petite que la tuile : `prepare_image` **agrandit** d'abord à la taille du canvas (`server.py:787-794`, letterbox sans cap) → x4 sur une image déjà interpolée, sortie à la taille du canvas et non `entrée × 4` ; `restore` renvoie une image canvas. Correctif : padding (scale ≤ 1) puis recadrage `[:nh×s, :nw×s]`.
- `_post_tile` (`769-774`) : `clip(0,255).astype(uint8)` tronque au lieu d'arrondir, et donne tout noir si un HEF sort de l'u16 déquantifié en `[0,1]`. Correctif : `rint`, détection d'échelle.

### S-17 · Instance-seg : NMS indépendant des classes ; pose : confiance en logits — P1 📖 (= agents V-06 / V-07)
`_nms_boxes(boxes, scores, nms_iou)` (`postprocess.py:275-292`, appel `659`) ne reçoit pas les classes → une personne et une chaise qui se chevauchent s'éliminent. Pose (`365-369`) : seul `k[:, :, :2]` passe par sigmoid, la visibilité reste en logits (bench : `4.617` sur une échelle `[0,1]`).
- **Correctif** : NMS par classe (offset `clss × max_hw`) ; sigmoid + clamp sur le canal 2.

### S-18 · `_is_hailo_fatal` trop large — P1 📖
`server.py:379-387` : toute exception de classe `Hailo*` tue le worker, y compris des erreurs **déclenchables par le client** sans effet sur le device : `HailoRTInvalidArgumentException`, `HailoRTNotFoundException`, `HailoRTInvalidHEFException`, `HailoRTHEFNotCompatibleWithDevice` (`pyhailort.py:116-154`).
- **Correctif** : fatal = `HailoCommunicationClosedException`, générique `HailoRTException` portant LIBUSB(98)/OUT_OF_PHYSICAL_DEVICES/RESOURCE_EXHAUSTED, `HailoRTInvalidOperationException` **uniquement** depuis `generate()` ; le reste → 400 propre. Une sonde par statut sur le module fixera la liste exacte.

### S-19 · Délai STT : réponse tardive servie au suivant — P1 📖 (= agent I-08)
Sur `WorkerTimeout` (`server.py:2433, 2524, 2598`) le superviseur lève sans tuer `_stt_proc`, ni fermer les pipes, ni réinitialiser `_stt_q` : la ligne tardive reste dans la file et est consommée par la **requête suivante**. `_stt_worker_main` attache chaque nouvelle arène de sortie (un respawn NPU = un nouveau segment de 32 MiB) sans jamais fermer les anciennes (`1689, 1736-1740`).
- **Correctif** : `_stop_stt_worker_unlocked()` (kill + wait + close + file neuve) appelé sur timeout/EOF/avant respawn ; écho d'un `_id` sur les messages STT ; ne garder que la dernière arène.

### S-20 · `create_server()` : ordre spawn/bind, double bind Windows — P0 ✅ (= agent I-03)
`WorkerSupervisor(...)` (`server.py:2768` : spawn worker+STT, chargement HEF, arène 96 Mo) précède `ThreadingHTTPServer((host, port))` (`3448`). Port pris → exception sans `sup.shutdown()` → workers orphelins + verrou USB + arène. V8 : deux `ThreadingHTTPServer` lient **le même port** sous Windows (`SO_REUSEADDR`) → trafic partagé, verrou disputé.
- **Correctif** : `allow_reuse_address = False` sous Windows (ou `SO_EXCLUSIVEADDRUSE`), bind d'abord, supervisor ensuite, `server.server_close()` si le supervisor échoue ; `serve_supervised.py` sonde le port avant de lancer (un port pris ne doit pas déclencher `usb_restart()`).

---

## 3. Robustesse et sécurité

### R-01 · HTTP/1.1 sans timeout idle, aucune limite de connexions — P1 ✅
V2 : 20 connexions keep-alive oisives → 21 threads bloqués à vie (`Handler.timeout` non posé, `server.py:2781-2783`). `request_queue_size` reste à 5 ; `log_message` est un `pass` (aucune trace).
- **Correctif** : `timeout = 60` sur le handler (prolongé pour SSE), sémaphore `--max-connections` (503 au-delà), backlog 64, `X-Request-Id`, logs d'accès optionnels.

### R-02 · API key, CORS et WebSocket — P1 📖
Le dashboard est servi ouvert (`/`) mais ses `fetch` (`server.py:218, 242, 256, 288`) partent sans `Authorization` → 401 → « offline ». Le WebSocket navigateur ne peut pas poser d'en-tête → `/v1/ws/live` impossible avec clé, et **sans** clé il est ouvert à tout site (pas de vérification d'`Origin`, `2830-2833`). CORS `*` par défaut + `do_OPTIONS` 204 → n'importe quelle page web pilote un serveur localhost sans clé. `hmac.compare_digest(str, str)` lève `TypeError` sur un en-tête non ASCII (`2798`).
- **Correctif** : clé demandée une fois, gardée en `localStorage`, en-tête sur chaque `fetch` ; allowlist d'`Origin` pour WS ; CORS opt-in ; avertissement si bind ≠ loopback sans clé ; comparer des `bytes`.

### R-03 · `/health` toujours ok, `/v1/models` figé — P1 📖
`server.py:2945-2946` renvoie `ok: true` worker mort ou STT down ; `/v1/models` est un instantané du démarrage (LLM+VLM seuls, `1835-1850`). Les sondes de `serve_supervised.py`/systemd ne voient rien.
- **Correctif** : `worker_alive`, `stt_ready`, `recover_count`, âge de la télémétrie → 503 si mort ; `/v1/models` rescanné (cache mtime), filtre `?kind=`.

### R-04 · `/v1/swap` et `model` acceptent tout chemin existant — P1 📖
`_known_model_path` (`server.py:1852-1859`) : `Path(p).exists()` suffit → sonde d'existence de fichiers et HEF arbitraire → mort du worker. Restreindre à `models/` + allowlist, ou flag `--allow-arbitrary-paths`.

### R-05 · Aucune garde de débordement de contexte (2 048) — P1 📖 🔬
`max_context` (`llm.py:504-506`) n'est jamais utilisé pour valider `prompt + max_tokens` ; comportement HailoRT sur un prompt > 2 048 tokens inconnu (exception ? troncature ?). Scénario banal en RAG.
- **Correctif** : `tokenize()` avant génération → clamp de `max_tokens` ou 400 `context_length_exceeded`.

### R-06 · Parties non textuelles transmises au LLM — P1 📖 🔬
`image_url` en `http(s)://` (pas une data URL) → `image_b64=None` → chemin texte → `req["messages"]` garde la partie `image_url` ; `_normalize_messages` ne la retire que pour Llama (`llm.py:521-530`) → `generate()` sur un LLM pur. Assainir (texte seul) ; **fonctionnalité** : accepter les URL http(s) avec garde SSRF (loopback/link-local refusés, ≤ 16 Mo, timeout 5 s).

### R-07 · Moteurs vision jamais évictés — P1 📖
`vision_engines` (`server.py:1035`, grandit à `560`, aucune sortie) : plafond USB ~46–64 contexts → `HAILO_RESOURCE_EXHAUSTED` (fatal) après N HEF différents. La destruction propre d'un `ConfiguredInferModel` reste interdite sur USB (règle 2) : pas de LRU réel.
- **Correctif** : compteur de contexts + refus propre 503 avant épuisement (« too many models resident, POST /v1/swap to reset ») ; documenter la limite.

### R-08 · `_parse_multipart` tronque le payload — P2 📖 (= agent T-05)
`server.py:361` : `part.strip(b"\r\n")` **avant** de séparer en-têtes et payload → un audio dont les derniers octets sont `0D 0A` perd son échantillon final ; `filename*=` non géré. Retirer exactement un CRLF de part et d'autre.

### R-09 · Cycle de vie : SIGTERM, stderr STT, superviseur — P1 📖
Pas de handler `SIGTERM` (`server.py:3518-3524`) : sous systemd le `finally` ne passe pas (KV non flushés, worker en génération orphelin jusqu'à la fin du flux). STT worker : `stderr=subprocess.DEVNULL` (`2208`) → aucune trace de crash CT2. `scripts/serve_supervised.py:76, 82` : les deux `subprocess.run(..., timeout=120)` du repli ne sont pas dans un `try` → un `TimeoutExpired` tue la boucle de supervision ; `start_new_session=True` → enfants orphelins au SIGTERM.

### R-10 · Watchdog et recovery Linux — P2 📖 / 🤖 (= agents I-06 / I-12b)
`scripts/linux/watchdog.sh:11-20` : `dirname` sur un lien sysfs est lexical → `cat idVendor` échoue toujours (et le driver noyau n'existe pas : device libusb). `recover_ugen300.sh` n'essaie pas `hailortcli fw-control reset` en premier, appelle `pkexec` interactif, sort 0 sur échec. `scripts/watchdog.py` : `restart()` sans re-vérifier le verrou après `probe()` (reboot USB sous serveur actif), HEF de sonde absent → boucle de reboot, `restart_device.ps1`/`preflight.py` ne matchent que `PID_1D6F` (pas `PID_17AB`), log sans rotation.

### R-11 · WebSocket : 7 violations RFC 6455 — P2 🤖 (= agent I-10, repros `socketpair`)
Trames client non masquées acceptées ; RSV1-3 et longueur 64 bits non rejetés ; ping > 125 o renvoyé en pong > 125 o ; fragments incohérents acceptés ; UTF-8 invalide remplacé au lieu de fermer 1007 ; close 1 octet ré-émis ; handshake sans validation. Pas de timeout de socket ; 3 copies du payload ; 2 `sendall` par trame.

### R-12 · Téléchargement de modèles — P2 📖 (= agent I-11)
`models.py:143-181` : `.part` déjà à la taille attendue → `Range: bytes=<taille>-` → HTTP 416 définitif ; réponse tronquée → `.part` conservé puis **ré-appendé** ; `pull()` joint `name` au chemin sans contrôle ; `build_manifest()` écrase URL/sha256 existants ; `ugen300 models pull` sans nom → exit 0 silencieux.

### R-13 · `UGenDevice` sans verrou interne ; télémétrie — P2 📖
Partagé entre 3 threads du worker : deux `open()` concurrents → le 2ᵉ attend le 1ᵉʳ sur `bench/.LOCK` (auto-blocage 900 s) ; TOCTOU `check_oom_guard` → `note_loaded_hef`. `telemetry()` = RPC 50 ms + 2 RPC à chaque sondage ; `/v1/kv/stats` (`server.py:2949-2950`) appelle `sup.telemetry()` pour relire un dict déjà en mémoire. En mock, `LLMEngine`/`VLMEngine` retournent avant `note_loaded_hef` → télémétrie mock à 0 Mo.

### R-14 · `PayloadArena.put()` : copie hors verrou — P2 📖 (= agent I-13b)
`ipc.py:127-132` : `_live[off]` engagé sous le verrou, copie `self._buf[off:off+n] = mv` **hors** verrou sans rollback (fuite d'offset si elle lève) ; `put_mb` arrondi à chaque `put`.

### R-15 · Upscale sans plafond de taille — P2 🤖 (= agent V-03)
Une image 8K passe le cap de 16 Mo ; `tile_blend` alloue ~6,4 Go d'accumulateurs float32 pour ×4 ; le job continue après le timeout client et bloque `infer_exec`. Refus 413 au-delà de `UGEN_UPSCALE_MAX_DIM`.

### R-16 · OCR : dictionnaire et largeur codés en dur — P2 🤖 (= agent V-10)
Le dictionnaire ne vit que dans `repos/ugen300-demos/Traffic/` (les deux premiers chemins cherchés sont vides) ; `reshape(-1, 18385)` codé en dur pour v5 **et** v6 (`server.py:677, 746`). Empaqueter le dictionnaire dans `ugen300/data/`, dériver la largeur de la forme de sortie.

### R-17 · `VisionEngine` non thread-safe par construction — P3 🤖 (= agent V-11)
`prepare_image` relâche `_lock` avant le `copyto` de `infer` ; `dequantize_outputs` rend des tampons partagés. Masqué aujourd'hui par `infer_exec` (1 thread).

### R-18 · Déquantification int8 absente — P3 🤖 (= agent V-18)
`dequantize_outputs`/`dma.dequantize` ne traitent que u8/u16 ; un HEF à sorties int8 rendrait des valeurs brutes en float32 sans erreur.

### R-19 · `vision_shard` : 400 avant lecture du corps — P2 🤖 (= agent V-09, Linux)
Rejet sans drainer le corps → désynchronisation HTTP/1.1 de la connexion persistante.

### R-20 · `NpuReranker` : mock silencieux sur hardware — P2 🤖 (= agent RR-01)
HEF absent en mode réel → `self.mock = True` et scores de recouvrement de mots servis avec HTTP 200 ; `device=None` ignore `MOCKUGEN` ; `top_n < 0` renvoie N−1 éléments ; import dans la boucle chaude.

### R-21 · Draining DMA sur exception — P2 🤖 (= agent EMB-01)
`embed_async`/`rank_async` ne drainent les jobs en vol que si `completion_info.exception` est posé, pas si `wait_for_async_ready`/`run_async`/`job.wait` lèvent ; `_ln_scratch` partagé sans verrou.

### R-22 · VAD et découpage — P2 🤖 (= agents T-07 / T-08)
`split_audio_smart` : clip < 0,15 s → `[]` (remplacé par 10 s de silence) ; `block*block` déborde en int16 (coupe dans la parole) ; `max_sec <= 0` boucle. `vad_energy_causal` : fin de segment `(e+1)*win` → +30 ms ; < 1 fenêtre → `[]` ; PCM entier non normalisé.

### R-23 · `_resample` en float32 — P2 🤖 (= agent T-09)
Au-delà de 2²³ échantillons (~175 s à 48 kHz) la partie fractionnaire s'effondre (décimation au plus proche) ; pas d'anti-aliasing pour 44,1/24 → 16 kHz.

### R-24 · Sous-titres et langue — P2 🤖 (= agents T-10 / T-11)
`format_subtitles` : NaN/Inf lèvent, cues inversées/chevauchantes, `segments` vides sur le backend hôte (faster-whisper les fournit). Langue : `"auto"`, `None`, `"FR"` → français forcé sur CT2 ; `--stt-model` ignoré par `npu-genai` (`server.py:1069-1070` passe `model=`, le transcriber attend `hef_path`, `transcribe.py:528-530` ✅).

### R-25 · Constructeurs STT — P2 🤖 (= agent T-12)
`HybridWhisperTranscriber(decoder="ct2")` par défaut ouvre le VDevice **avant** CTranslate2 (crash natif Windows connu) ; `create_transcriber(None)` ignore `MOCKUGEN` ; `decode_windows` accepte des tailles incohérentes ; détection turbo par nom de dossier.

### R-26 · PCM non assaini — P2 🤖 (= agent T-15)
Ni `load_audio` ni `NativeSpeech2TextTranscriber` ne remplacent NaN/Inf, n'écrêtent les crêtes > 1,0 (MP3/AAC), ne rejettent l'audio vide avant `Speech2Text` C++.

### R-27 · `SigLIP2Embedder` — initialisation — P2 🤖 (= agent EMB-02)
`img_hef` configuré avant de vérifier `txt_hef` → fuite de 103 Mo par requête en échec ; `NpuEmbedder.embed([])` lève ; heuristique XLM-RoBERTa sur `vocab > 100000` mal classe un BERT multilingue.

### R-28 · CI et tests — P2 🤖 (= agents I-15 / TEST-01)
`ci.yml` : ni `pip wheel`, ni `check_readme_numbers.py`, ni lint. `tests/test_next_wave_fixes.py:266` : `cli.main([...]) if False else 0` — le test ne teste rien. Zéro test sur `PayloadArena` plein, `ws.py` négatif, `serve_supervised`, `/v1/clock` hors mock, décideurs non carrés.

### R-29 · `.gitignore` — P3 ✅
`git check-ignore -v` : `.gitignore:34:*.log` ignore `notes/logs/recompile_level1.log` malgré le `!` des lignes 26-27 (ordre). 22 Mo de poids ONNX/HEF suivis sous `custom_models/_downloads/mobilenetv4_conv_small/` ; `*.part`, `*.whl`, `*.pyd` non ignorés.

### R-30 · Packaging et `hef.py` — P2 🤖 (= agents I-16 / I-17)
`ROOT = parent(parent(__file__))` partout → une installation wheel non éditable découvre 0 modèle et place `bench/.LOCK` sous `site-packages`. `hef.py` : varint sans borne (bigint quadratique sur blob corrompu), version inconnue non rejetée.

---

## 4. Performance — goulots mesurés ou déduits

### P-01 · STT synchrone sur la boucle stdin → multiplexage gelé — P1 📖
`transcribe` (`server.py:1229-1253`), `stt_encode` (`1254-1310`), `stt_encode_stream` (`1311-1372`) tournent **dans la boucle stdin du worker**, contrairement à chat/vision/embed/rerank (executeurs `genai_exec`/`infer_exec`). Pendant l'encodage d'un long clip (turbo ≈ 0,5 s/fenêtre → 30 s pour 10 min), chat/VLM/swap attendent la fin, vision/rerank/embed sont retardés ; télémétrie et abort ne passent plus. En batch, le superviseur tient `self._lock` pendant toute l'attente (`2402-2412`).
- **Correctif** : executeur dédié `stt_exec` (1 thread) — `send()` est déjà thread-safe ; propriété par requête des descripteurs (S-13) ; anneau avec acquittement (S-12).

### P-02 · IPC gros payloads + double parse — P1 ✅
V3, pire cas (PNG de bruit 12,6 Mo → 16,8 Mo de base64) : `json.dumps` 31,2 ms + décode/`loads` 12,5 ms + pipe 23,1 ms + 2ᵉ parse du pump 12,6 ms ≈ **79 ms**. Photos réelles (5 COCO ×4, PNG 2,9–5,4 Mo) : sérialisation seule 11,3–19,2 ms (médiane 13,0) + pipe ≈ 5–8 ms → **≈ 20–27 ms** par réponse upscale, sans compter le `json.dumps` du superviseur vers le client.
- **Correctif** : (a) `_pump_stdout` (`server.py:1896-1898`) extrait `_id` par préfixe `line[:24]` au lieu de re-parser la ligne (−12,6 ms pire cas, −3 à −5 ms réel) ; (b) arène worker→superviseur pour les payloads ≥ 256 Ko (le modèle existe pour STT, à corriger d'après S-12).

### P-03 · VLM : stream sans image chaude, `save_context` à chaque image — P1 📖 🔬
`VLMEngine.stream()` (`llm.py:1155-1222`) fait `clear_context()` à chaque appel et n'utilise ni `_hot_image` ni `kv_cache` → `/v1/chat/completions` avec image en `stream: true` (le dashboard, toujours) re-encode l'image à **chaque** tour (TTFT 1 468 vs 627 ms, `vlm_embeddings_cache.json`). `analyze()` (`1365-1369`) appelle `save_context()` après chaque nouvelle image (blob 140 Mo pour Qwen3-VL-2B → ~0,9 s) pour servir le cas rare A→B→A. Le stream ne passe aucun `StopTokenFilter` (fuite probable des marqueurs d'arrêt, 🔬).
- **Correctif** : réutiliser la logique hot-image dans `stream()` ; différer/opter le snapshot image (comme le build KV différé) ; scrubber.

### P-04 · Le build KV différé détruit la continuation incrémentale — P1 📖
`_build_snapshot_now` (`llm.py:371-385`) fait `clear_context()` + préfill du seul préfixe système → `_last_messages = None`. Après le 2ᵉ sighting d'un prompt système long (≥ 450–600 caractères), le tour N+1 de la **même** conversation perd le préfill incrémental : `load_context` (284 ms en 1B, 1 048 ms en 4B) + re-prefill de tout l'historique (275 tok/s) au lieu du seul queue ; et le prochain appel attend la fin du build (`_join_kv_build`, 1,6–4 s).
- **Correctif** : ne builder que si le contexte n'est pas « continuable » (`_last_messages is None`) ou après une fenêtre d'inactivité ; **persistance KV par conversation** (snapshot du contexte live après chaque tour, clé = hash(messages + réponse) → reprise après entrelacement d'une autre conversation ou respawn), même sémantique que le préfill incrémental (à A/B sur le jeu « aiguille »).

### P-05 · Cache KV disque compressé sur le chemin hit — P2 🔬
`KVCacheStore.get` (`llm.py:212-228`) décompresse zlib 48–180 Mo en synchronne avant `load_context` (≈ 150–500 ms) ; non compressé : lecture séquentielle + mmap passable à `load_context(py::buffer)`. À mesurer (`compress_disk=False`).

### P-06 · Décodage JPEG réduit choisi par la taille en octets — P1 ✅
`_put_rgb` (`server.py:2257-2258`) choisit `IMREAD_REDUCED_COLOR_2/4` sur `len(raw)`. V5 : un 1080p q95 de 2,43 Mo → `/4` → **480×270**, ré-échantillonné à la hausse dans le canvas 640 ; les photos haute qualité > 800 Ko tombent dans ce cas. `face`/`instance_seg` n'utilisent pas le chemin réduit (`2292`) ; depth/clip_embed/hand (canvas 224–256) reçoivent ≥ 640 px alors que /8 suffirait.
- **Correctif** : dimensions de l'en-tête JPEG (≈ 1 ms), plus grand `r ∈ {1,2,4,8}` avec `max(w,h)/r ≥ canvas`, taille de canvas par tâche.

### P-07 · EXIF : cv2 tourne l'image, PIL non — P1 ✅ (= agent V-08)
V4 : `cv2.imdecode` applique l'orientation EXIF (96×64, bande en haut), `Image.open().convert("RGB")` non (64×96). Les trois décodeurs PIL (`server.py:1618-1638, 2264-2267`) et `vision_shard` servent donc une image pivotée pour les photos de téléphone quand le chemin cv2 n'est pas pris.
- **Correctif** : `ImageOps.exif_transpose` dans les trois décodeurs PIL.

### P-08 · Uploads binaires : base64 aller-retour — P2 📖
`server.py:2845, 3057, 3084` encodent le JPEG/PNG brut en base64 puis `_put_rgb` (`2251`) le décode aussitôt : +33 % de mémoire transitoire et deux passages inutiles par image.

### P-09 · Post-processing — P2 🤖 (= agents V-12 / V-20)
`semantic_argmax` (`postprocess.py:703-712`) caste tout le tensor en float32 avant argmax (u8 : 2,37 → 1,42 ms mesuré par l'agent) ; `_post_tile` appelle `dequantize` sans `out=` (une allocation f32 par tuile, ~3,6 Go transitoires sur un 4K ×4).

### P-10 · VLM `_to_frame` écrase le ratio d'aspect — P2 🔬
`llm.py:1224-1247` : `cv2.resize(image, (512, 288), INTER_LINEAR)` déforme toute photo non 16:9 (portrait téléphone en particulier) et sous-échantillonne avec INTER_LINEAR. A/B lettre-box / INTER_AREA sur un jeu étiqueté (OCR par VLM, portrait).

### P-11 · STT turbo : NPU et CPU en séquence, sorties FLOAT32 — P2 🤖 🔬 (= agent T-13)
`HybridTurboEncoder.iter_encode_windows` (`transcribe.py:415-433`) : NPU (~102 ms/fenêtre) puis queues ORT (~41 ms) sans chevauchement ; sorties HEF en `FormatType.FLOAT32` (2,56 Mo/fenêtre contre 640 Ko en u8) ; copies `reshape(...).copy()` et `.astype(np.float32)` par fenêtre. Deux slots ping-pong + `run_async` pour la fenêtre k+1 pendant la queue ORT de k ; u8 à valider par A/B WER.

### P-12 · Boucles chaudes embeddings/reranker — P3 🤖 (= agent EMB-03, micro-benchs)
`_pool_output` caste deux fois en float32 (40,5 → 17,4 µs en uint32 tranché, bit-identique) ; masque d'attention entièrement réécrit par document (9,2 → 1,25 µs) ; `p_emb[pos]` et `t_emb[tids]` regroupés à chaque document ; `NpuEmbedder.embed()` synchrone au lieu de déléguer à `embed_async` (+36 % déjà mesurés).

### P-13 · SigLIP-2 : table float32 et chemin synchrone — P3 🤖 (= agents MM-02 / MM-03)
`multimodal.py:46-49` : table 256 000×768 float16 (393 Mo) castée en float32 (786 Mo, +393 Mo par worker) ; encode un texte à la fois, slot DMA unique, `np.arange(64)` et ligne pad recalculés par appel ; `/v1/multimodal/embed` n'accepte qu'une image.

### P-14 · Télémétrie : `busy` incomplet — P2 📖
`server.py:2642` : `busy = self._lock.locked()` est bien `True` pendant `chat_stream` et `vlm_stream` (vérifié sur métal : `"busy": true`), **mais** reste `False` pendant toutes les requêtes multiplexées qui n'acquièrent pas `_lock` (`vlm_analyze`, `vlm_followup`, `vision_infer`, `embed`, `rerank`, `multimodal_embed`, `transcribe` worker). Remplacer par un compteur `_inflight` (`req_id → cmd`) et exposer `inflight`, `queue`, `active_cmd`.

### P-15 · Binding : 2ᵉ `Device` au démarrage — P2 📖 🤖 (= agent PERF-01)
`pyhailort.py:3484-3491` : `get_physical_devices()` construit `Device(dev_id)` au lieu de `VDevice::get_physical_devices()` ; `device.py:172` l'appelle à chaque démarrage → une interface USB, un thread HRPC et un thread libusb de plus (selon l'agent, à confirmer par le nombre de `DEVICE__CREATE` dans `hailort.log`). Lier la méthode du SDK avec un wrapper non propriétaire.

### P-16 · Binding : GIL et AVX2 — P2 🤖 (= agents GIL-01 / GIL-02 / PERF-02)
`release()` et destructeurs LLM/VLM/Speech2Text/completion tiennent le GIL pendant le RPC USB (`llm_api.cpp:22-25` ✅ : `m_completion.reset()` sans libération) ; `hef_api.cpp` : 0 libération (parse de HEF multi-Go sous GIL) ; `InferVStreams.infer`, `Speech2Text.tokenize` idem. `cpu_has_avx2()` GCC/Clang recalcule `__builtin_cpu_supports` à chaque appel (non mis en cache contrairement à MSVC).

---

## 5. Binding `pyhailort` reconstruit — sûreté mémoire et surface API

> Sources : `_dl/hailort-550/hailort-5.5.0/hailort/libhailort/bindings/python/` (patch `docs/patches/pyhailort-5.5.0-ugen300.patch`). Rien de fermé par la mesure n'est rouvert.

### B-01 · Use-after-free dans `run_async` sans callback — P0 📖
`infer_model_api.cpp:516` : `user_output_buffers.push_back(buffer->data())` — pointeurs bruts vers les tableaux NumPy de l'appelant, capturés dans `cb_wrapper_with_output_copy` qui fait le `memcpy` à la complétion. La vie des tableaux est portée côté Python par `job._keep_buffers = keep` (`pyhailort.py:3169`). Job lâché avant la fin du DMA (timeout `run_batch`, exception avant `wait()`, `detach()` ligne 555) → `memcpy` dans de la mémoire libérée.
- **Correctif** : la lambda capture un `shared_ptr<vector<py::object>>` avec deleter acquérant le GIL (motif `op_holder` de `device_api.cpp:353-358`), ou `keep_alive` passé à `run_async`.

### B-02 · `LLMGeneratorCompletionWrapper` : verrou contourné — P1 🤖 (= agent MEM-04)
`release()` sans `m_read_mutex` ; `next_token()`/`generation_status()` lisent le statut sans le verrou ; `read_all()` (chemin `generate_all`) ni verrou ni `m_abort_requested` ; `slice` de 25 ms non borné par `timeout` (`read(timeout=0)` bloque 25 ms). Étendre `bench_read_abort_concurrency.py` : `generate_all` + abort ×50, `release` + `next_token` ×50.

### B-03 · `Speech2Text` : déréférencement nul après `release()` — P1 🤖 (= agent MEM-03)
`release()` ne met pas `_speech2text` à `None` ; `tokenize()` et `create_generator_params()` (`speech2text_api.cpp:82-94`) déréférencent sans `VALIDATE_NOT_NULL` → segfault sur les 4 méthodes. Ajouter les gardes + `gil_scoped_release` sur `tokenize` (RPC USB).

### B-04 · Gardes manquantes après `release()` — P2 🤖 (= agent MEM-06)
4 méthodes `VLMWrapper::input_frame_*` (`vlm_api.cpp:282-301`) sans garde ; `LLM/VLM/Speech2Text::create` sous `call_guard` lisent `vdevice->m_vdevice` **sans GIL** ni null-check (course avec `VDeviceWrapper::release()`).

### B-05 · dtypes et accès en écriture non vérifiés — P2 🤖 (= agent MEM-05)
`quantize/dequantize` : aucun contrôle que `src_buffer.dtype()` correspond à `src_dtype` (lecture/écriture 4× hors bornes), ni `dst_buffer.writeable()` ; `set_buffer` accepte un tableau en lecture seule comme sortie DMA ; `InferVStreamsWrapper` : ni `c_style`, ni garde nulle.

### B-06 · Débordements et pointeurs ballants — P2 🤖 (= agent MEM-07)
`create_dma_array` : multiplications non vérifiées (forme énorme → tampon de 4 Ko) ; `VStreamInfo.__setstate__` : `strcpy` sans borne dans `char[128]`/`char[257]` ; `VDeviceParamsWrapper` : copie de pointeurs vers les chaînes de l'original ; `read_memory`/`i2c_read` sans plafond.

### B-07 · `ConfiguredNetworkGroup` : `weak_ptr` verrouillé en local — P3 🤖 (= agent MEM-02)
`get()` rend `*cng` après destruction du `shared_ptr` local (API legacy VStreams, non utilisée sur H10 ; à corriger si elle est conservée).

### B-08 · Notification callback et deadlock `Device.release()` — P2 🤖 (= agent GIL-01)
`set_notification_callback` : `op_holder` protégé, `callback` (qui détient un `py::function`) ne l'est pas → `Py_DECREF` sans GIL depuis le thread HRPC ; `release()` détruit `m_device` sous GIL en joignant `m_message_loop` qui peut vouloir le GIL.

### B-09 · AVX2 : saturation et NaN — P2 🤖 (= agent BUG-01)
`_mm256_cvtps_epi32` rend `INT32_MIN` pour +inf/≥ 2³¹/NaN → saturé à **0** au lieu de 255/65535 ; la queue scalaire sature à 255 (divergence dans le même tensor) ; `static_cast` de NaN = UB. Clamp avant conversion ; test `[nan, inf, -inf, 3e9, …]`.

### B-10 · Exceptions : 16 statuts mappés sur 99 — P2 🤖 (= agent ROBUST-01)
`create_exception_from_status` (`pyhailort.py:116-155`) : LIBUSB_FAILURE(98), RPC_FAILED(77), RESOURCE_EXHAUSTED(81), DEVICE_IN_USE(73), OUT_OF_FW_MEMORY(71), OPERATION_ABORTED(95), HEF_FILE_CORRUPTED(91)… tombent en `HailoRTException` générique sans `.status_code` — c'est ce qui force `_is_hailo_fatal` à raisonner sur des noms de classe (S-18). `LLM.__init__`/`VLM.__init__`/`Speech2Text.__init__` sans `ExceptionWrapper`.
- **Correctif** : sous-classes typées + `.status_code` ; **S-18 devient alors trivial** (fatal = un ensemble de codes).

### B-11 · Diagnostics USB non liés — P1 🔬 (= agent BIND-01, en-têtes ✅)
`device.hpp:202` `fetch_logs(MemoryView, hailo_log_type_t, should_clear)`, `:211` `get_max_logs_size`, `:433` `query_health_stats()` (température on-die, **tension mV**, masque BIST), `:743` `echo_buffer_async` (sonde pure de latence USB), `get_type()`, `get_architecture()`, `get_capabilities()` — implémentés côté HRPC USB, absents de Python.
- **Apport** : journaux firmware du SoC récupérés sur USB sans reboot/UART (diagnostic des wedges), tension/BIST dans `/v1/telemetry`, oracle de latence USB.

### B-12 · Métadonnées HEF non liées — P2 🤖 (= agent BIND-02)
`Hef::hash()` (identité exacte utilisée par le serveur GenAI), `get_compatible_device_archs()` (rejeter un HEF Hailo-8 avant l'upload), `get_computational_ops()` (TOPS atteints avec L6).

### B-13 · `InferModel` : trous du wrapper Python — P2 ✅
`set_nms_max_proposals_total` est lié en C++ (3 occurrences dans `infer_model_api.cpp`) et **absent** de `pyhailort.py` (0) ; `get_frame_size()`/`get_nms_shape()` non liés ; `InferModel.hef` re-parse le HEF ; `create_bindings(map)` absent (boucle Python par tensor).

### B-14 · Enum et structures — P3 🤖 (= agent BIND-04)
`LatencyMeasurementFlags`/`VStreamStatsFlags` sans `py::arithmetic()` (`MEASURE | CLEAR_AFTER_GET` lève) ; `NmsShape.max_bboxes_total` absent ; `HAILO12L = 7` manquant dans `pyhailort.py` ; `bytearray`/`memoryview`/`PathLike` refusés.

### B-15 · Divers binding — P3 🤖 (= agents MEM-08 / MEM-09 / BUILD-01 / ROBUST-02)
Contiguïté : axes de taille 1 refusés à tort ; `dma_map_probe` sans `c_style`/plage de direction/épinglage du tableau ; `build_pyhailort_wheel.sh` ne vérifie pas le patch sur un dossier source ; `py::array out` au lieu de `py::object` sur les primitives SIMD (`out=None` lève).

### Leviers natifs déjà exposés et non utilisés — 🤖 (section E/F de l'agent binding)
- `InferModel.set_power_mode(ULTRA_PERFORMANCE)` ou `FORCE_POWER_MODE_ULTRA_PERFORMANCE=1` ; `set_batch_size(n)` (profondeur de file côté serveur) ; `VDeviceParams.scheduling_algorithm` `NONE` pour un modèle unique ; `ConfiguredInferModel.get_async_queue_size()` pour calibrer la fenêtre glissante par HEF au lieu de 8 en dur.
- `HAILO_DISABLE_PP=1` côté hôte : NMS renvoyé brut depuis la puce au lieu du CPU ARM de la carte (global jusqu'au prochain `VDEVICE__CREATE`) 🔬.
- Diagnostics : `HAILORT_LOGGER_FLUSH_EVERY_PRINT=1`, `HAILO_TRACE=scheduler`, `HAILO_PERFETTO_TRACE`.
- **Négatif utile** : aucune variable d'environnement USB dans HailoRT 5.5.0 ; 1 URB bulk actif par point de terminaison, morceaux de 1 MiB, `MAX_READ_TRANSFERS = 2` — constants à la compilation. Aucune liaison Python ne peut pipeline les URB : confirme le mur « sync USB = protocole » (L6).

---

## 6. Fonctionnalités à débloquer — le module sait faire, le serveur n'expose pas

| ID | Piste | Détail | Conf. |
|---|---|---|---|
| D-01 | **`/v1/audio/speech` (TTS)** | Aucune trace de Kokoro dans `ugen300/` (grep) alors que la chaîne est validée sur le module : encodeur NPU 27 ms + décodeur CPU 0,78 s pour 7 s d'audio (E1, x_rt 0,11). Route OpenAI (`input`, `voice`, `response_format`). | 📖 🔬 |
| D-02 | **`tool_calls` OpenAI** | Les appels d'outils natifs fonctionnent (Llama `<|python_tag|>`, Qwen `{"tool":…}`) mais arrivent en texte brut dans `delta.content` ; `parse_qwen_tool_call` existe (`llm.py:157`). Émettre `delta.tool_calls` (index, id, arguments) + `tool_choice`. | 📖 |
| D-03 | `/v1/completions`, `/v1/summarize`, `/v1/tokenize` | `complete_fim`/`stream_raw`/`summarize_long` (`llm.py:698-701, 1061-1094`) existent dans le SDK, pas sur HTTP ; `/v1/tokenize` aiderait les clients à gérer le budget 2 048. | 📖 |
| D-04 | STT : `model`, `prompt`/`hotwords`, `temperature`, VAD, segments | Per-request backend host/NPU ; `initial_prompt`/`hotwords` CT2 ; `silero_vad.onnx` sur disque et `vad_energy_causal` jamais appelés ; horodatages CT2 ; `repetition_penalty` sur `npu-genai`. | 🤖 |
| D-05 | Embeddings : choix du modèle | `multilingual_e5_small` (100 langues), `bert_base_uncased`, `minilm_ruvector` sur disque ; `/v1/embeddings` ignore `model` (un embedder par serveur) ; `encoding_format: base64` (OpenAI) pour les gros lots. | 🤖 |
| D-06 | Multimodal : autres tours | 7 paires image+texte sous `zoo_bench` (`siglip_l_16_256`, `clip_vit_b_32`, `tinyclip_*`…) ; lot d'images ; `yamnet.hef` (521 classes d'événements audio) non exposé. | 🤖 |
| D-07 | Vision : modèles du zoo non branchés | 231 HEFs : tracking (`bytetrack_*`), détection open-vocabulaire (`yolo_world_v2s`), classification (`mobilenetv4`), sémantique (`bisenetv2`, `deeplab_v3`, `ddrnet`), `face_landmarks_lite`, `espcn_*` ; masques d'instance en RLE/PNG (calculés puis jetés, `postprocess.py:663-678`) ; `draw=true` (aucun rendu d'overlay) ; jobs asynchrones ; multi-tâches sur une image. | 📖 |
| D-08 | Dashboard v2 | Panneaux vision/OCR/upscale/STT/embeddings, paramètres (`max_tokens` figé à 256, `server.py:291`), clé API (R-02), affichage d'images. | 📖 |
| D-09 | Observabilité et déploiement | `/metrics` Prometheus, logs JSON, `X-Request-Id`, TLS (`--certfile`), socket Unix, `--config`, `--max-request-mb`, unit systemd `Type=notify`, service Windows. | 📖 |
| D-10 | CLI | Sous-commandes `chat`/`embed`/`rerank`/`swap`/`abort`/`status`, mode client `--server URL` ; `transcribe --backend` sans `npu-ct2`/`npu-turbo-ct2` ; `models --json`. | 🤖 |
| D-11 | Réponses OpenAI | Chunk de rôle initial, `stream_options.include_usage`, `usage` complet, erreurs 400/404/409/504 (S-21 ci-dessous). | 📖 |

### S-21 · Codes HTTP et réponses OpenAI — P1 📖
`/v1/vision/infer` (`3123-3138`), `/v1/rerank`, `/v1/embeddings`, `/v1/multimodal/embed`, `/v1/swap` renvoient **500 pour tout** (tâche inconnue → silencieusement `detect`, `528` ; HEF absent → `FileNotFoundError` ; `body["model"]` absent → `KeyError`). Les SDK OpenAI **réessaient** les 5xx → 2 appels NPU de plus par erreur client. `usage` : `prompt_tokens`/`total_tokens` absents quand `context_tokens` manque (`3412-3417`) ; `completion_tokens` compte le chunk stop (`llm.py:861`).

### S-22 · Divers serveur — P2 📖
- `swap_model` non idempotent (`2078-2088`) : deux requêtes concurrentes pour le même modèle = deux respawn (2 × 5–7 s). Re-vérifier sous le verrou d'écriture.
- Swap sans interruption de la génération en cours (attente du RW lock jusqu'à 300 s) → option `force: true` = abort puis swap.
- OCR : `ocr_deskew_crop` existe et est testé mais n'est appelé **nulle part** (grep) ; crops axis-aligned (`server.py:658, 727`), ordre de lecture `round(y/20)`.
- Flux SSE : `Connection: close` forcé après chaque stream.

---

## 7. Vérifié et écarté pendant cet audit — ne pas re-creuser

- **`Popen.kill()` sur le lanceur venv laisse l'interpréteur orphelin** : **réfuté** (V1) — l'interpréteur réel meurt avec le lanceur (job object).
- **Le verrou `bench/.LOCK` ne serait pas exclusif** : réfuté en mode réel (V7) ; il ne l'est qu'en mock (`acquire_lock` court-circuite), ce qui a invalidé un premier test.
- `daemon_threads` déjà `True` sous Python 3.12 ; `VDeviceParams` sans champ USB caché ; réutilisation du canvas letterbox identique bit à bit ; `AsyncJob.wait` lève bien sur timeout ; réutilisation des slots `infer_batch_async` sûre ; remap `detect`/`pose` correct ; `tile_blend` sans inférence surnuméraire ; largeur du dictionnaire OCR v5 = 18385 correcte ; replis numpy des noyaux SIMD bit-identiques ; `zero_dce_pp.hef` présent ; ordre des verrous `_rw_cond`/`_lock` sans AB-BA ; hygiène des handles `abort-fd` ; copie de `Bindings` alloue de nouveaux streams ; tous les champs `LLMGeneratorParams`/`Speech2TextGeneratorParams` liés ; `create_generator_params()` sans RPC ; plus aucune conversion `list(blob)`/`bytes(...)` GenAI ; `py::call_guard` sûr en 2.13 si aucun `py::object` construit dedans ; zéro double libération de GIL restante ; quantize 2D → tampon 3D et dequantize u16 3D corrects ; slots FIFO `embed_async` sans collision ; `FeatureExtractor` ne padde pas à 30 s ; jetons spéciaux CT2 et padding SigLIP-2 corrects ; `release()` omis sur `Speech2Text` = politique `os._exit` voulue.
- Non lié et **pas rentable à lier** : `LLMGenerator`/`VLMGenerator` (`write()` = staging), les `*Params` (lus une fois dans `create()`), `HailoTokenizer` (statique, non exporté), `InputStream`/`OutputStream`, `set_dma_buffer`/`set_pix_buffer` (PCIe/YUV), API profiler Hailo-8/15, `BufferStorageParams::open_shared_memory` (P11), `hailo_activate_network_group_params_t` (vide en 5.5.0).

## 8. Murs déjà prouvés avant cet audit — rappel

GIL et abort/tok/s · `dma_map`/HRT-15167 · lot natif `run(list)` · `get_cache_buffers()` · `run_async_for_duration` · `set_model` = `LLMParams` (respawn seul) · `write()` = staging · blob KV taille fixe · un `generate()` par LLM · CT2 + VDevice · vstreams NOT_IMPLEMENTED · Windows mono-processus · contexte 2 048 · sync vision borné protocole USB · profondeurs plates · TDT borné calcul · reranker batch = mur DFC · Z2 neutre · power_measurement indisponible · horloge déjà 600 MHz · Parakeet 2,5 % · ORT/CT2 threads réglés · Gemma4-E2B PCIe-only · E2/E3/E7/L2-L4 (DFC 5.5.0). Détails : `PERF_PLAN.md` §4, `docs/PYHAILORT-5.5.0-DEEP-AUDIT.md` §10, `REMAINING_WORKSTREAMS.md` §4.1/§6.

## 9. Ordre d'exécution suggéré (ROI décroissant)

1. **Correctifs « une ligne, grosse valeur »** (sans matériel) : S-08 env dans `create_server` · S-01 clock via IPC · S-03 `task` STT · S-02 dernière question · S-06 défaut `segment` · S-14 `$devPid` · S-15 jetons transitoires · S-13 retirer `free_all()` du spawn STT · S-12 `wait_s=0` + fast-fail · P-02a préfixe `_id` · R-13 `/v1/kv/stats` sans RPC · R-01 `Handler.timeout` · S-22 swap idempotent. + tests mock de chaque (dont un test non mock pour `/v1/clock`).
2. **Décodeurs vision** : S-07 letterbox face/hand · S-17 NMS par classe + confiance · S-16 `rint`/échelle/petites images · P-09 `out=` et argmax sans cast. Tests non carrés obligatoires.
3. **Concurrence** : S-05 cancel par requête + `queued/started` · S-04 porte `tools` · S-18 `_is_hailo_fatal` (avec B-10) · P-01 STT sur executeur · S-19 arrêt du process STT sur timeout.
4. **À mesurer sur le module** (une sonde avant d'implémenter, un JSON dans `bench/results/`) : P-03 stream hot-image et snapshot VLM · P-04 politique de build KV / persistance par conversation · P-05 KV disque · P-06 décodage par canvas · P-10 letterbox VLM · P-11 chevauchement NPU/CPU et sorties u8 STT · S-04/S-05/S-06(llm)/R-05 sondes de comportement HailoRT · P-15/P-16 binding.
5. **Binding** (une seule recompilation) : B-01 UAF · B-03/B-04 gardes · B-02 verrous completion · B-05/B-06/B-09 mémoire et AVX2 · B-10 exceptions typées · B-11 diagnostics USB · B-13 wrapper.
6. **Fonctionnalités** : D-02 `tool_calls` · D-01 TTS · D-07 tracking/open-vocab/masques/overlay · D-03 · D-08/D-09/D-10.

### Garde-fous pour l'exécution
- Un seul process sur le module à la fois ; vérifier `hailortcli scan` et la liste des process avant toute sonde ; tuer un arbre avec `taskkill //PID x //T //F`.
- Suite sans matériel : `MOCKUGEN=1 PYTHONUTF8=1 .venv/Scripts/python.exe -m unittest discover -s tests`.
- Chaque sonde écrit son JSON dans `bench/results/` ; `bench/check_readme_numbers.py` attend les compteurs littéraux (à mettre à jour si un JSON est ajouté), à lire par **code de sortie + lignes FAIL**.
- Scratch de cet audit : `_tmp/audit5/` (un dossier `_tmp/audit/` partagé a été nettoyé par un agent en cours de route).

---

## 10. Complément d'analyse (revue croisée sur `c7942fa`)

Revue ligne à ligne de l'audit n°5 sur `main @ c7942fa` : l'ensemble des pistes P0/P1 listées (§1–§6) est confirmé (y compris `S-01` `/v1/clock`, `S-06` `yolo26s_sem.hef` présent dans `models/zoo_bench/`, `S-07` letterbox `face`/`hand`, `S-14` `$pid` dans `configure_usb_power.ps1`). Une nuance factuelle a été corrigée ci-dessus (`P-14`), et **5 pistes complémentaires** non couvertes par les §§1–6 sont ajoutées ci-dessous :

### S-23 · `WorkerSupervisor.vlm_stream()` sans `abort()` ni drain sur déconnexion client — P0 📖
`server.py:2342-2382` : contrairement à `chat_stream()` (qui appelle `self.abort()` + drain 3 s dans son `finally`), `vlm_stream()` se contente de `_free_req(rid)` si le client SSE coupe en cours de génération. Le VLM continue à générer dans le vide sur `genai_exec`, occupant le NPU et risquant de laisser le contexte VLM dans un état sale pour le tour suivant.
- **Correctif** : appliquer le même mécanisme d'annulation par requête (`S-05`) et de drain borné à `vlm_stream()`.

### S-24 · `VLMEngine.analyze()` sauvegarde Q1+R1 dans le cache KV d'image (`A → B → A`) — P0 📖
Complément critique à `P-03` (`llm.py:1365-1369`) : `self.kv_cache.put(kv_key, self.save_context())` est appelé **après** la génération complète du tour 1. La clé `vlm:<model>:<img_hash>` stocke donc **Image A + Question 1 + Réponse 1** au lieu de l'image seule. Lors d'un retour ultérieur sur l'Image A (`A → B → A`) avec une nouvelle question indépendante, Question 1 et Réponse 1 fuitent silencieusement dans le contexte et consomment du budget sur la fenêtre de 2 048 tokens.
- **Correctif** : ne mettre en cache qu'un contexte « image seule » (ou borner explicitement le cache à la session / au suivi conversationnel avec une clé `(session_id, img_hash)`), et rendre la sauvegarde opt-in (`cache_image_kv=False` par défaut tant que le coût `save_context()` de ~0,9 s n'est pas amorti).

### S-25 · Garde-fou `P-01` : concurrence `npu-genai` (`Speech2Text`) ∥ `LLMEngine` à sonder sur métal — P1 📖 🔬
Dans `P-01`, déplacer `stt_encode` / `stt_encode_stream` (`InferModel` non-GenAI) sur un executeur `stt_exec` séparé est sûr. En revanche, `NativeSpeech2TextTranscriber` (`npu-genai`) utilise `hailo_platform.genai.Speech2Text` (pile GenAI HRPC). Avant d'autoriser `npu-genai` en parallèle de `genai_exec`, exécuter une **sonde métal** `LLM.generate()` ∥ `Speech2Text.generate_all_segments()` : si HailoRT sérialise mal ou lève `HAILO_INVALID_OPERATION`, router `npu-genai` sur `genai_exec` tout en gardant `stt_encode*` sur `stt_exec`.

### S-26 · `/v1/vision/infer` et `/v1/vlm/analyze` : support `multipart/form-data` manquant — P1 📖
`server.py:3040-3100` accepte désormais `Content-Type: image/*` (paramètres en query string) et JSON (`image_b64`), mais pas encore `multipart/form-data` (`file` + champs `task`, `question`, `hef`, `preset`, `score_thresh`), qui est le standard des formulaires navigateur (`FormData`) et de `curl -F`.
- **Correctif** : après correction de `_parse_multipart` (`R-08`), accepter `multipart/form-data` sur `/v1/vision/infer`, `/v1/vlm/analyze` et `/v1/multimodal/embed` (en passant les octets bruts sans aller-retour base64, cf. `P-08`).

### P-17 · Unifier le décodage d'images via `cv2.imdecode` (worker, `vision_shard`, CLI) — P2 📖
`server.py:1618-1638` (`_decode_image_raw` / `_decode_image_b64`), utilisés par `vision_shard.py`, `ugen300 vision`, `ugen300 vlm` et le repli `UGEN_Z2=0`, passent encore exclusivement par PIL (`Image.open().convert("RGB")`), sans `exif_transpose` (`P-07`) et 3–4× plus lents que `cv2.imdecode` sur JPEG.
- **Correctif** : factoriser un helper unique `_decode_rgb_bytes(raw: bytes, max_dim: Optional[int] = None)` utilisant `cv2.imdecode` en priorité (qui gère nativement l'orientation EXIF et le décodage DCT par dimensions réelles `P-06`) avec repli PIL + `ImageOps.exif_transpose` (`P-07`).

### Priorisation consolidée (intégration dans le §9)
- **Étape 1 (correctifs immédiats sans matériel)** : ajouter **`S-23`** (abort/drain `vlm_stream`) et **`S-24`** (éviter la fuite Q1+R1 dans `VLMEngine.kv_cache`).
- **Étape 3 (concurrence)** : intégrer **`S-25`** lors de l'extraction de `stt_exec` (`P-01`).
- **Étape 2 / 6 (vision & ergonomie HTTP)** : regrouper **`P-06` + `P-07` + `P-08` + `P-17` + `S-26`** autour d'un seul helper de décodage/transport binaire propre.
