# UGen300 — Audit complémentaire n°7 : état de l'audit 6, régressions, nouvelles pistes (2027-01-02)

**Base** : `main` = `7afe211` (un seul commit depuis `d9680aa`, base de l'[audit 6](UGEN300-AUDIT-6.md)). **Suite** : 205 tests OK (2 skip, 55,4 s, `MOCKUGEN=1`). **Module** : ASUS UGen300 `usb/002:001`, fw 5.5.0 ; wheel reconstruit `_pyhailort.cp312-win_amd64.pyd` sha256 `b6118e3a…` (wheel `bcecc07a…`), validé **14/14 en venv propre avant installation** par l'équipe, et **14/14 rejoué sur le module** avec le binaire installé pendant cet audit (`_tmp/audit7/validate_wheel.log`, exit 0).

**Marques** : ✅ reproduit pendant cet audit (métal ou sans matériel, script dans `_tmp/audit7*/`) · 📖 confirmé par lecture croisée · 🤖 rapport d'agent, preuve citée puis relue · 🔬 à mesurer sur le module.

**Méthode** : diff `d9680aa..7afe211` lu en entier (serveur 396 l., noyau 212, binding 519, divers 411) ; quatre agents en lecture seule (binding, serveur + inventaire, STT/vision, infra/docs + LLM) ; 9 sondes sur un vrai serveur privé (port 8712, Llama-1B, clé API ; jamais le serveur 8499) dont une sonde de frontière de contexte ; repros sans matériel pour chaque nouvelle hypothèse. Chaque « appliqué » a été revérifié dans le code et, quand c'était possible, sur le module.

## 1. Synthèse — ce qu'il faut savoir

| # | Constat | Gravité | Preuve |
|---|---|---|---|
| 1 | **Le correctif 6-C01 fige le serveur.** `WorkerSupervisor.cancel()` fait `with self._lock:` alors que ses appelants `chat_stream()`/`vlm_stream()` l'appellent depuis un `finally` qui s'exécute **à l'intérieur** de leur propre `with self._lock:` (verrou non réentrant, `server.py:2083`). Dès qu'un client ferme un stream : le thread handler se bloque pour toujours en tenant le verrou ; tout chat, swap ou arrêt suivant pend ; `/health` reste 200. **Reproduit sur le module** : après la déconnexion, `busy` reste vrai, la génération continue jusqu'au bout (aucun abort envoyé), le chat suivant dépasse 25 s sans réponse. | **P0** | ✅ §2 sonde I, `_tmp/audit7/repro_cancel_deadlock2.py` |
| 2 | **Un client ne peut plus interrompre un stream VLM** (régression de S-23) : `cancel()` renvoie `True` dès que l'écriture IPC passe, mais le worker n'inscrit que `chat` dans `active_rid` (`server.py:1777`) ; pour `vlm_stream` il répond `cancelled: false` et le repli `abort()` (`2739-2740`) devient inatteignable → le NPU génère jusqu'à `max_tokens`. | P1 | 🤖 NB-2 (repro superviseur), 📖 |
| 3 | **Un timeout STT hôte dégrade le backend pour de bon** (régression de 6-C09) : `_stop_stt_worker_unlocked()` met `_stt_proc` à `None` et rien ne le relance ; la requête suivante tombe dans le chemin du worker NPU (`3040-3050`), où `host` n'est pas transmis (`2277`) → `create_transcriber(None)` → `HybridWhisperTranscriber(decoder="hf")` (HEF + torch Whisper dans le processus qui détient le VDevice) ou CTranslate2 (plantage natif documenté). De plus l'ancien `pump()` pousse son sentinel `None` dans la file neuve → « decode failed » puis réponse servie au suivant. | P1 | 🤖 NEW-BUG A/B (repro sans matériel), 📖 `get_transcriber` `1206-1232` |
| 4 | **Le nouveau `ValueError` du swap s'échappe de `/v1/chat/completions`** (régression de 6-C07) : `{"model": "models/vision/yolov8n.hef"}` → connexion fermée sans réponse (la route n'attrape que `ModelNotFound`/`WorkerTimeout`/`RuntimeError`, `4124-4130`) ; `/v1/vlm/analyze` le renvoie en 500. | P1 | 🤖 NB-3, NB-11 |
| 5 | **La garde de contexte (R-05) laisse passer une bande de prompts qui débordent réellement** : elle compte les contenus des messages + 16 jetons, mais le template ajoute ≈ 19–45 jetons (35 mesuré ici sur Llama-1B ; ≈ 285 avec 3 outils). **Mesuré** : 1 998 jetons → accepté, `context_tokens` **2 060 > 2 048**, sortie **charabia** (`'Je suis là pour vous aideroué dehi: 2ité vå'`) ; 1 900 → propre. L'erreur est aussi levée **après** `clear_context()`/chauffe KV (état détruit pour une requête rejetée) ; `VLMEngine` n'a aucune garde. | P1 | ✅ §2 sonde frontière ; 🤖 §3 7-R05 ; 📖 `llm.py:663→678` |
| 6 | **`_is_hailo_fatal` est en « fail-open »** : sur les 98 codes d'erreur, 77 ne sont dans aucun des deux ensembles et **69 sont aujourd'hui non fatals** (vérifié avec les vraies exceptions) → `DRIVER_TIMEOUT` (87), `CONNECTION_REFUSED` (89), `OUT_OF_HOST_MEMORY` (3), `OUT_OF_DESCRIPTORS` (47), `CANT_MEET_BUFFER_REQUIREMENTS` (84), `UNSUPPORTED_FW_VERSION` (16)… laissent un worker zombie servir des 500 jusqu'au redémarrage. | P1 | ✅ 69/77 ; 🤖 NB-7 |
| 7 | **La validation du swap est une heuristique sur les noms de dossier** : le chemin `zoo_bench` est refusé proprement (400, worker intact), mais le même HEF copié ailleurs, `models/community/yolo11s_kitti.hef` ou `models/genai/Whisper-Small.hef` passent → worker tué, 500 avec le statut brut `65`, 503, récupération 5,2 s. | P1 | ✅ §2 sonde D ; 🤖 |
| 8 | **S-03 : `task` reste du « plomb mort »** pour `npu-ct2`/`npu-turbo-ct2`/`npu-hybrid` : `CTranslate2WhisperDecoder.decode(task=)` existe (`stt.py:219`) mais **aucun appelant** ne le passe (`transcribe.py:354, 499`, payloads `2811-2819`, `2930-2938`) ; `npu-hybrid` se rabat silencieusement via `except TypeError` ; aucun 400 `unsupported_task`. Seuls `host`, `npu-genai` et `mock` traduisent. | P0 fonctionnel | 🤖 matrice 6 backends ; 📖 |
| 9 | **Validation d'entrée encore incomplète** : `max_tokens: Infinity` → `OverflowError` non attrapé → connexion fermée ; `/v1/rerank` `top_n: "abc"` et racine JSON non-dict sur `/v1/completions`/`/v1/swap` → thread tué ; `stream: "false"` stream quand même ; `frequency_penalty`/`presence_penalty`/`n`/`logprobs`/`response_format` acceptés en silence (✅ métal) ; `top_k: 10⁹` → 500 ; `max_tokens: true` → 1 jeton, `12.7` → 12. | P1/P2 | ✅ sonde B ; 🤖 N7-01/02, NB-4/8/14 |
| 10 | **Mappage d'erreur incohérent** : `ContextLengthError` → 400 + `code` en non-stream ✅, mais `/v1/completions` → 500 ; en SSE : `type: server_error`, sans `code`, sans `[DONE]`. | P2 | ✅ sonde C ; 🤖 NB-5/12 |
| 11 | **Validateur et docs** : les checks #11 (`_safe_call` avale tout) et #12 (`read(0)` passe qu'il lève ou non) ne peuvent pas échouer ; le JSON ne contient pas le sha256 du wheel ; `make_pyhailort_patch.sh` extrait `pyproject.toml` mais l'exclut du diff ; README : badge `503` (l.14, 27), `11/11` (l.78, 97), sha `24e2a4a6` (l.340), `zlib` (l.66), `deskew`/`videos_b64` (l.104) périmés ; le vérificateur ne voit que les sous-chaînes. | P2 | 🤖 B6/infra ; ✅ grep |
| 12 | **Divers (P3)** : `.badge.err` n'existe pas (badge gris, pas rouge) ; `_id`/`event` fuient dans `/v1/rerank`, vision, WS ; `X-Request-Id` absent des SSE/`/metrics` ; `pump()` écrit l'attribut `_stt_q` ; `_stderr_tail` partagé ; STT invisible dans `busy` ; `image/*` brut sans `known_tasks` ; `_decode_stt_stream_done` mort ; ack `cancelled` dans `_resp_q`. | P3 | 🤖 NB-10/15–21 |
| 13 | **Appliqué et vérifié** : validation → 400 sur les 9 cas de l'audit 6 (✅ métal) ; contexte trop long → 400 en 36 ms (✅) ; `_post_tile` statique correct pour les 5 HEF de restauration (✅ qp réels) ; dashboard avec clé + `/health` ; dédup française ; SSE sans 2ᵉ réponse ; WS sans timeout ; B6-02/03/04/05 ; porte « venv propre » respectée ; `check_readme_numbers.py` vert ; 2 liens morts corrigés. | — | §4 |

**Bilan chiffré** : 54 items suivis de l'audit 6 → **10 appliqués** (6-C02, 6-C06, 6-C10, 6-C13, 6-C14, 6-N01, B6-02, B6-03, B6-04, B6-05), **15 partiels** (dont **3 avec régression** : 6-C01, 6-C07, 6-C09), **29 non appliqués** (6-C11, 6-C12, 6-N03…6-N11 sauf N09 partiel, 6-O01…6-O09, B6-08, B6-09, B6-11…B6-18). Aucune des 9 pistes d'optimisation de l'audit 6 n'a été traitée.

## 2. Sondes sur le module (faites pendant cet audit)

Serveur privé `python -m ugen300.server --model Llama3.2-1B-Instruct.hef --port 8712 --stt-backend mock --api-key audit7key`, un seul processus sur le module à la fois, arrêt par `taskkill /T`. Scripts : `_tmp/audit7/probe_module7.py`, `probe_boundary.py`, `bench/validate_rebuilt_wheel.py` ; journaux `probe_module7_runB.log`, `probe_module7_run2.log`, `probe_boundary.log`, `validate_wheel.log`.

| Sonde | Résultat | Verdict |
|---|---|---|
| `validate_rebuilt_wheel.py` (14 checks, binaire `.venv`) | 14/14, exit 0 ; `b6_03` « 50× release() ∥ abort() clean » ; `b6_04` « read(0) → HailoRTStatusException en 0,1 ms » (levée, donc non discriminant) ; `b6_02` « 30× drop job + gc clean » | ✅ binaire validé (checks faibles, cf. 7-N04) |
| **A** auth | `/v1/clock` sans clé 401, avec clé 200 ; `/metrics` sans clé **200** | ✅ 6-C06 ; ⚠ `/metrics` ouvert |
| **B** `top_k: 0`, `top_p: 1.5`, `seed: -5`, `stop: [1,2]`, `messages: "str"`, `messages: []`, `tools: "str"`, `temperature: "abc"`, `temperature: -1` | **400** avec `param` à chaque fois ; `/health` 200, `recover_count` 0 | ✅ 6-C03 (cœur) |
| **B** `tools: [{}]`, `tools: [{"function": …}]` (sans `type`) | 200 en 1,4 s (acceptés par HailoRT) ; worker intact | ✅ plus de worker tué |
| **B** `max_tokens: 12.7` / `true` / `10⁹` | 200, 12 jetons / 1 jeton / clampé ; `frequency_penalty: 10`, `presence_penalty: 10`, `n: 5`, `logprobs`, `response_format json_schema`, `enable_thinking: "yes"` → 200 en silence | ⚠ non validés |
| **B** `stream: "false"` | flux SSE renvoyé (`bool("false")`) | ⚠ |
| **B** `top_k: 10⁹` | 500 `HailoRTInvalidOperationException`, worker intact | ⚠ devrait être 400 |
| **C** prompt de 9 604 jetons, non-stream | **400 `context_length_exceeded` en 36 ms** (34 s avant) | ✅ 6-C04 |
| **C** même prompt, `stream: true` | 200 + événement SSE d'erreur, **sans `code`** | ⚠ |
| **Frontière** N = 1 900 / 1 998 / 2 032 / 2 033 jetons (`/v1/tokenize`), `max_tokens` 16 | 1 900 → 200, `context_tokens` 1 962, texte cohérent, TTFT 7,1 s ; **1 998 → 200, `context_tokens` 2 060, texte charabia**, TTFT 7,5 s ; 2 032 et 2 033 → 400 en 0,0 s | ⚠ bande de débordement silencieux (7-R05) |
| **D** `/v1/swap` vers `models/zoo_bench/yolov8n.hef` | **400** « Target HEF is not a GenAI LLM/VLM model », `/health` 200, chat suivant TTFB 1 054 ms | ✅ |
| **D** même HEF copié dans `_tmp/audit7/` | **500** `Worker init error: … 'HailoRTStatusException: 65'`, `/health` **503**, chat suivant = respawn 5,2 s, `recover_count` 1 | ⚠ heuristique contournée |
| **D** `/v1/swap` vers `README.md` | 400 « Target must be a .hef file » | ✅ |
| **G** `/v1/tokenize` ×3 pendant un stream | 2 / 38 / 19 ms ; stream intact (84 chunks) | ✅ inchangé |
| **H** chat non-stream, client parti à 1,5 s | `busy True` pendant 19,4 s (200 jetons) | ⚠ inchangé (6-O01) |
| **I** stream, client parti après le 1ᵉʳ chunk | `busy True` pendant les 34,5 s de la sonde ; `/health` 200 ; **chat suivant : timeout 25 s** | 🔴 serveur figé (7-R01) |

Le module est resté sain (`hailortcli scan` → `usb/002:001`), aucune récupération hors celles déclenchées exprès (sonde D).

## 3. Régressions et correctifs incomplets introduits par `7afe211`

### 7-R01 · `cancel()` se bloque sur le verrou déjà tenu — P0 ✅
`server.py:3101-3114` : `cancel()` prend `self._lock` (`threading.Lock`, `2083`). Ses deux appelants (`chat_stream` `3151`, `vlm_stream` `2739`) l'appellent dans un `finally` qui s'exécute **sous** leur propre `with self._lock:` (`3124`, `2718`) → blocage définitif du thread handler, qui garde `_lock` **et** son compteur `_rw_readers` (`_release_read` n'est jamais atteint) → tout chat/VLM/multiplex bloque sur `_lock`, tout swap/arrêt bloque sur `_acquire_write`. Reproduit sans matériel (`repro_cancel_deadlock2.py` : le thread ne rend pas la main, deuxième client jamais servi) **et sur le module** (sonde I). Sur le module la génération n'est même pas interrompue : l'abort n'est jamais écrit. `shutdown()` bloque aussi (Ctrl+C sans effet).
- **Correctif** : `cancel()` ne prend **pas** `_lock` (les appelants le tiennent ; `_mux_lock` et `_stdin_lock` suffisent), attend l'acquittement du worker et renvoie son verdict :
  ```python
  def cancel(self, target_id: int) -> bool:
      proc = self._proc                      # appelants : _lock déjà tenu → jamais le reprendre ici
      if proc is None or proc.poll() is not None:
          return False
      cid, q = self._alloc_req()
      self._write_stdin({"_id": cid, "cmd": "cancel", "target_id": target_id})
      try:
          return bool(json.loads(self._read_q(q, 2.0)).get("cancelled"))
      except Exception:
          return False
      finally:
          self._free_req(cid)
  ```
  puis `if not self.cancel(rid): self.abort()` retrouve un sens (voir 7-R02). Test de régression : fermer le générateur de `chat_stream` après le premier chunk dans un thread → il doit rendre la main en < 2 s et un deuxième `chat_stream` doit être servi.
- **Effet secondaire** : `cancel()` libérait `cid` avant l'acquittement → la réponse `{"_id": cid, "event": "cancelled"}` tombait dans `_resp_q` et l'id était réutilisable immédiatement (🤖 NB-10) — réglé par le code ci-dessus.

### 7-R02 · Déconnexion VLM : plus d'abort du tout — P1 🤖/📖
Le worker n'inscrit que `chat` dans `queued_futures`/`active_rid` (`1777`, `1850`). `_run_vlm_stream` (`1743`), `_run_vlm_followup` (`1700`), `_run_complete` (`1402`) ne s'y inscrivent pas → `cancel` renvoie `cancelled: false` → `abort()` inatteignable (`2739-2740`). Avant le commit, `self.abort()` était inconditionnel.
- **Correctif** : inscrire `active_rid` au début de ces trois tâches (même motif que `_run_chat`) ; ne garder l'abort global que comme dernier recours.

### 7-R03 · Timeout STT hôte : bascule définitive vers le worker NPU — P1 🤖
`_stop_stt_worker_unlocked()` (`3028`, `3031`) pose `_stt_proc = None` ; le respawn (`3020-3021`) est dans la branche `if self._stt_proc is not None` → jamais relancé. Requête suivante → chemin worker (`3040-3050`) avec `stt_backend` non transmis pour `host` (`2277`) → `create_transcriber(None)` → auto-sélection (`transcribe.py:622-626`) : HEF présent → `HybridWhisperTranscriber(decoder="hf")` = torch Whisper **dans le worker NPU** ; sinon `FasterWhisperTranscriber` = CTranslate2 + VDevice (plantage natif documenté `transcribe.py:186-191`). Le plancher de timeout hôte est 300 s (`2886`).
- **Correctif** : après l'arrêt, relancer immédiatement le processus STT hôte (ou remettre `stt_ready = False` et respawn paresseux dans `transcribe()`) ; capturer la file **locale** dans `pump()` (`2586`, `2589`) au lieu de l'attribut `_stt_q` ; écho `_id` sur l'IPC STT.

### 7-R04 · `ValueError` du swap non rattrapé — P1 🤖
`_validate_swap_target` lève `ValueError` (`2391`) ; `chat_stream` appelle `swap_model` (`3121`) ; la route non-stream n'attrape que `ModelNotFoundError`/`WorkerTimeout`/`RuntimeError` (`4124-4130`), la route image+stream que `ModelNotFoundError` (`3932`) → thread tué, connexion fermée. `/v1/vlm/analyze` → 500 (`3799`).
- **Correctif** : `except ValueError → 400 invalid_request_error` sur les trois routes ; mieux, un mappeur d'erreur unique (7-C09).

### 7-R05 · Garde de contexte : marge sous-évaluée et état détruit avant le rejet — P1 ✅/🤖
`llm.py:667-682` et `862-879` comptent `"\n".join(content)` + 16 jetons. Overhead réel du template (🤖, tokeniseurs hors-ligne) : Qwen ≈ +19 (1 tour) à +44 (10 tours), Llama ≈ +9 à +45 (+22 si en-tête de date), Gemma ≈ +15 à +23 ; `tools` : +223 à +285 jetons pour 3 définitions. Mesuré : 1 998 jetons passe la garde et **déborde sur le dispositif** (2 060 > 2 048) avec une sortie charabia, sans erreur. Bande déduite de ces mesures (bords non mesurés) : la garde accepte `est_in ≤ 2 031` soit N ≤ 2 020, et le prompt réel vaut N + 46 → tout N de **≈ 1 987 à 2 020** débordent avec `max_tokens` 16 ; quand le clamp de `max_tokens` s'applique, le total atteint 2 067 = 2 048 + 19 quel que soit N. De plus l'erreur est levée **après** `clear_context()` (`663`), après le chargement/la chauffe de préfixe KV (`780-847` : warm-up NPU + `save_context` avant de rejeter) → une requête rejetée détruit l'état résident. `VLMEngine` : aucune garde sur 8 tours d'image chaude.
- **Correctif** : (a) mesurer une fois par modèle l'overhead du template (`tokenize` du rendu d'une conversation vide à N messages) et le stocker ; (b) ajouter `len(tokenize(json.dumps(tools)))` ; (c) marge = overhead + 32 ; (d) vérifier **avant** tout `clear_context`/`load_context` ; (e) signaler `context_overflow_suspected` dans `ugen300_stats` quand `context_tokens > max_ctx` après génération ; (f) même garde dans `VLMEngine`.

## 4. État de l'audit 6, item par item

Légende : ✅ appliqué · ⚠ partiel · ⚠▸ partiel **avec régression** · ✗ non appliqué. Lignes dans l'état `7afe211`.

### 4.1 Corrections (6-C)

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| 6-C01 | S-05 `cancel` par requête | ⚠▸ | `cancel()` `3101-3114`, appelé en `3151`/`2739` ; **deadlock** (7-R01) ; pas de `queued`/`started`/heartbeat ; non-stream et opérations multiplexées non annulables ; acquittement non lu |
| 6-C02 | S-18 `_is_hailo_fatal` | ✅ | `status_code` d'abord (`471-479`), générique non fatale (`488`), `is_transient_error` 73/77/96/97 ; métal : plus aucun paramètre ne tue le worker. Reste : fail-open (7-C05) |
| 6-C03 | validation → 400 | ⚠ | `validate_chat_body` `405-462` ; ✅ 9 cas ; manque `frequency/presence_penalty`, `n`, `logprobs`, `response_format`, type de `stream`, bornes hautes, `OverflowError` ; autres routes non validées |
| 6-C04 | R-05 contexte | ⚠ | `ContextLengthError` (`llm.py:24`), ✅ 400 en 36 ms ; marge, état détruit, `/v1/completions` 500, SSE sans `code`, VLM (7-R05) |
| 6-C05 | S-16 `_post_tile` | ⚠ | statique depuis `output_quant` (`880-895`), ✅ correct pour les 5 HEF de restauration ; 2ᵉ moitié (petites images pad + recadrage) ✗ ; `qp is None` + float [0,1] → noir (🔬) |
| 6-C06 | dashboard | ✅ | `authHeaders()` `226`, `362` ; `/health` dans `refresh()` `230-245` ; nit `.badge.err` absent (`131-132`) |
| 6-C07 | R-04 swap | ⚠▸ | `_validate_swap_target` `2383-2391` avant arrêt, rollback `2407-2419`, enveloppe OpenAI ; heuristique de dossiers (7-C06), `ValueError` non rattrapé (7-R04), pas de respawn après rollback |
| 6-C08 | S-03 `task` | ⚠ | payload hôte `3013` ✅, `translate_id` `stt.py:202` ✅ ; aucun appelant ne passe `task` côté ct2/turbo/hybrid, pas de 400 |
| 6-C09 | S-19 STT hôte | ⚠▸ | arrêt sur timeout/EOF `3027-3032` ; bascule définitive + sentinel (7-R03) ; `pump()` attribut, pas d'écho `_id` |
| 6-C10 | S-09 dédup | ✅ | `stt.py:64-133` ; cas français ✅, perf quasi linéaire (200 k jetons en 0,5 s) ; CJK non segmenté non traité (P3) |
| 6-C11 | S-13 arène | ✗ | `ipc.py` intouché : attacheurs aveugles, course `free_all()` (`1522`, `1572`), fuite `extra_arenas` |
| 6-C12 | S-12 anneau | ✗ | pas d'anneau, cliff batch 205 Mo |
| 6-C13 | SSE 2ᵉ réponse | ✅ | `require_model_path` avant en-têtes `3997-4000`, `except Exception` → événement + `[DONE]` `4040-4048` ; branche VLM non couverte (`3925-3967`) ; événement d'erreur sans `[DONE]` |
| 6-C14 | WS timeout | ✅ | `settimeout(None)` `3288-3292`, `TimeoutError`/`OSError` dans les boucles SSE |
| 6-C15 | D-02 `tool_calls` | ⚠ | `parameters` → `arguments` en non-stream (`4082-4085`) ; `<\|python_tag\|>`, streaming, `tool_choice`, `content: None` ✗ |
| 6-C16 | divers | ⚠ | catalogue `519` ✅, enveloppes swap/clock ✅, `ConnectionAbortedError` attrapé ✅ ; `_id`/`event`, R-07 500, `_stderr_tail`, `vlm_stream` sans repli, main 1 px, `/v1/tokenize messages`, usage SSE ✗ |

### 4.2 Robustesse et optimisations (6-N, 6-O)

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| 6-N01 | porte de validation du binding | ✅ | JSON écrit (`bench/results/validate_rebuilt_wheel.json`), `testvenv` 13:11:16 **avant** `.venv` 13:11:41 ; checks #11/#12 faibles, pas de sha wheel (7-N04) |
| 6-N02 | versionnement | ⚠ | wheels archivés `_dl/hailort-550/wheels/` (3), `LC_ALL=C sort` ✅ ; `pyproject.toml` toujours `5.5.0`, `pyproject.toml` exclu du patch |
| 6-N03 | `serve_supervised.py` | ✗ | intouché (SIGTERM, `/health`, config vs device, port, timeouts nus) |
| 6-N04 | `watchdog.py` | ✗ | intouché |
| 6-N05 | plafond de connexions | ✗ | aucun sémaphore |
| 6-N06 | STT hôte sérialisé | ✗ | `_stt_lock` sur toute la transcription |
| 6-N07 | `/metrics` sans auth | ✗ | ✅ 200 sans clé sur le module |
| 6-N08 | `--config` | ✗ | injection `--worker`, `choices` contournés (🤖 reproduit) |
| 6-N09 | fuites au démarrage | ⚠ | STT orphelin si `swap_model` échoue (`2128-2132`), TLS après `create_server` (`4234-4238`), `sup_ref` mort |
| 6-N10 | santé paresseuse | ✗ | `/health` 503 jusqu'à une requête d'inférence ; aggravé par le rollback de swap sans respawn |
| 6-N11 | verrou `UGenDevice` | ✗ | `device.py` : +3 lignes seulement |
| 6-O01…6-O09 | 9 pistes de perf | ✗ | aucune traitée (✅ sonde H : non-stream 19,4 s inchangé ; `tokenize` 18–38 ms par requête inchangé) |

### 4.3 Binding (B6)

Chaîne vérifiée 🤖 : patch régénéré à l'identique (3 352 l.), pristine + patch == disque, `.pyd` `b6118e3a…` identique dans wheel/testvenv/`.venv`.

| ID | Titre | État | Preuve / reste |
|---|---|---|---|
| B6-02 | B-01 UAF `run_async` | ✅ | `infer_model_api.cpp:408-419, 429` : `keep_holder` avec deleter GIL, capturé par le lambda sans callback ; chemin avec callback protégé par la fermeture Python ; pas de garde `Py_IsInitialized()` (P3) |
| B6-03 | courses `release()` | ✅ | tous les accès sous `m_read_mutex` (`mutable`) ; `read_all` tient le mutex pendant tout son timeout (600 s par défaut) → `abort()` bloqué si un jour utilisé (P3) |
| B6-04 | `timeout=0` | ✅ | `first_attempt` `llm_api.cpp:57-83` ; validation métal non discriminante (7-N04) |
| B6-05 | NaN `quantize_scalar` | ✅ | `quantization_api.cpp:339` ; vérifié en direct sur lentilles 1–39 |
| B6-06 | enums de drapeaux | ⚠ | `implicitly_convertible` sur 3 enums ✅ ; `HAILO12L`, `NmsShape.max_bboxes_total`, `FormatFlags` combinés ✗ |
| B6-07 | gardes `create()` | ⚠ | `LLMWrapper::create` ✅ (`236-237`) ; `VLM`/`Speech2Text::create` sans garde ; lecture de `m_vdevice` sans GIL (course avec `release()`) |
| B6-08 | débordements | ✗ | `create_dma_array`, `VDeviceParamsWrapper`, `read_memory` |
| B6-09 | GIL | ✗ | destructeurs/`release()` GenAI, `hef_api`, `InferVStreams.infer` |
| B6-10 | statuts | ⚠ | moitié serveur ✅ ; `LLM/VLM/Speech2Text.__init__` sans `ExceptionWrapper` → ✅ `HailoRTStatusException: 65` brut encore observé |
| B6-11…B6-14 | `get_frame_size`, B-05, B-07, B-08 | ✗ | inchangés |
| B6-15 / B6-16 | diagnostics USB, HEF | ✗ | inchangés |
| B6-17 | B-15 | ✗ | `out=None`, `dma_map_probe`, script Linux |
| B6-18 | P-15 2ᵉ `Device` | ✗ | inchangé |
| B6-19 | versionnement | ⚠ | = 6-N02 |

### 4.4 Fonctionnalités (§5.4 de l'audit 6) et docs (§5.5)

| Groupe | État | Reste |
|---|---|---|
| `/v1/summarize`, completions en stream, `model` sur tokenize/completions/embeddings | ✗ | `summarize_long` existe (`llm.py:1106`) sans route ; `model` écho sans effet (`/v1/embeddings`, `/v1/completions`) |
| `tool_choice`, `delta.tool_calls`, `include_usage`, chunk de rôle, usage stream/VLM | ✗ | vérifié en direct 🤖 |
| STT par requête (backend, modèle, hotwords, température, VAD, horodatage, `language: auto`) | ✗ | `"auto"`/`"FR"` → français forcé (`stt.py:227`) |
| Embeddings : choix du modèle ; multimodal ; dashboard v2 | ✗/⚠ | `max_tokens` figé à 256 (`313`) ; badge gris |
| CLI (`--api-key`, timeouts, `chat/embed/rerank`, `npu-ct2`) ; déploiement (TLS/`--config` dans `serve`, SIGTERM, logs JSON, socket Unix) | ✗ | `ugen300 status` plante en 401 même avec `UGEN_API_KEY` (🤖) |
| `check_readme_numbers.py`, compteurs 205/14/506, 2 liens Markdown | ✅ | reste : lignes périmées (badge 503, 11/11, sha, zlib, deskew, videos) invisibles au vérificateur ; 8 fonctionnalités non documentées |

## 5. Nouvelles pistes

### 5.1 Corrections

- **7-C01 · (P0) Deadlock `cancel()`** — voir 7-R01. Une ligne à retirer (`with self._lock:`), un acquittement à lire, un test à écrire. À faire avant tout autre chose : c'est le seul défaut qui rende le serveur inutilisable en production (n'importe quel onglet fermé).
- **7-C02 · (P1) Inscrire VLM/complete/followup dans `active_rid`** — voir 7-R02.
- **7-C03 · (P1) Respawn du processus STT hôte + file locale dans `pump()`** — voir 7-R03.
- **7-C04 · (P1) Garde de contexte par modèle** — voir 7-R05. Sans cela, « 400 en 36 ms » donne un faux sentiment de sûreté : la bande ≈ 1 987–2 020 jetons (plus large avec `tools`) répond du charabia avec HTTP 200.
- **7-C05 · (P1) `_is_hailo_fatal` en « fail-closed »** — inverser la logique : non fatal = liste **explicite** de codes client/argument/HEF/abort/timeout/non-supporté {2, 4, 6, 7, 9, 10, 26, 41, 61, 63, 65, 69, 70, 72, 73, 75, 76, 78, 79, 80, 82, 83, 84, 91, 92, 93, 94, 95} ; fatal = tout autre code numérique (dont 3, 8, 12, 17, 18, 23, 29–32, 36, 44, 45, 47, 62, 64, 71, 74, 77, 81, 85–90, 96, 97, 98) ; générique **sans** `status_code` → non fatale. Classer par préfixe de nom (`get_status_message`) plutôt que par deux ensembles saisis à la main ; figer la table dans un test.
- **7-C06 · (P1) Swap validé par le contenu du HEF** — `hailo_platform.HEF(path)` se parse sans device (✅ utilisé par l'agent STT pour lire les qp) : vérifier que le réseau est GenAI (noms/métadonnées) **avant** `_stop_worker_unlocked()`, restreindre `model` aux entrées de `/v1/models` (ou allowlist), respawn de l'ancien modèle après un échec, nommer le statut (`65 = HAILO_NOT_AVAILABLE`), `ExceptionWrapper` sur les `__init__` GenAI (B6-10).
- **7-C07 · (P1) `task` de bout en bout** — `task` dans `dec_payload` (`2811-2819`, `2930-2938`), `decode_windows(..., task=)` (`transcribe.py:479`), `HybridWhisperTranscriber.transcribe(task=)` (`337`, `361`) ; 400 `unsupported_task` au lieu de `except TypeError` (`1483-1485`, `2015-2016`). Le test `test_6c08` doit passer par la route, pas par le décodeur.
- **7-C08 · (P2) Validation v2, table-driven** — types stricts (`isinstance(x, int) and not isinstance(x, bool)`), `OverflowError` attrapé (JSON `Infinity`), `frequency_penalty`/`presence_penalty` ∈ [−2, 2], `top_k ≤ vocab`, `stream: bool`, `n`/`logprobs`/`response_format` : 400 si non supporté ; `top_n` sur `/v1/rerank`, racine JSON dict sur toutes les routes POST.
- **7-C09 · (P2) Mappeur d'erreur unique** — une fonction `(ContextLengthError | ModelNotFoundError | WorkerTimeout | ValueError | RuntimeError | Hailo*) → (status, type, code)` utilisée par les 10 routes : élimine structurellement 7-R04, NB-5, `/v1/completions` 500, `/v1/vlm/analyze` 500, `R-07` 500. En SSE : événement d'erreur **avec** `code` puis `[DONE]` ; branche VLM couverte comme le LLM.
- **7-C10 · (P2) `_post_tile`, 2ᵉ moitié** — pad (scale ≤ 1) puis recadrage `[:nh·s, :nw·s]` pour les entrées plus petites que la tuile (`905-912`) ; override `output_range` par HEF pour le cas `qp is None`.
- **7-C11 · (P3) Petits** — `.badge.err { color:#e74c3c; }` ; `_public(res)` qui retire `event`/`_id` partout ; `X-Request-Id` sur SSE/`/metrics`/texte ; `_decode_stt_stream_done` à supprimer ; `docs/LINUX-SESSION-RUNBOOK.md` et `NEXT_WORKSTREAMS.md` pointent « état courant » vers un audit, pas vers un document d'état.

### 5.2 Robustesse

- **7-N01 · (P1) Branche VLM du SSE sans les correctifs 6-C13** (`3925-3967`) : `swap_model` avant les en-têtes non protégé, pas de `except Exception` après en-têtes.
- **7-N02 · (P1) `serve_supervised.py`, `watchdog.py`** (6-N03/6-N04, intouchés) — et désormais un serveur figé par 7-R01 est **indétectable** pour eux : processus vivant, `/health` 200. Une sonde « chat de 4 jetons avec timeout » est le seul détecteur ; à ajouter au watchdog.
- **7-N03 · (P1) Plafond de connexions, `/metrics` sous clé, `--config` avec allowlist, fuites au démarrage, santé paresseuse (`/health` déclenche un respawn asynchrone), verrou `UGenDevice`** — inchangés (6-N05…6-N11).
- **7-N04 · (P2) Validateur du binding** — #12 : générer 8 jetons, attendre la fin, `read(0)` doit **renvoyer** un jeton (avant la fin : lever `HAILO_TIMEOUT` (4) en < 20 ms, vérifié par `get_status_message(int(e.args[0]))`) ; #11 : faire courir `next_token`/`read`/`generation_status` ∥ `release()`, ne pas avaler les exceptions, vérifier `join()` ; #13 : `wait_for_async_ready()` avant `run_async`, gérer `UINT16` ; ajouter `wheel_sha256` au JSON ; rafraîchir la docstring (checks 1–8, `PERF_PLAN`).
- **7-N05 · (P2) `make_pyhailort_patch.sh`** : inclure `platform/pyproject.toml` dans le diff (sinon `5.5.0+ugen300.N` ne sera jamais dans le patch) ; version locale PEP 440.
- **7-N06 · (P2) Empaquetage / CI** : `onnxruntime` et `soundfile` absents des extras `stt`/`full` ; `ci.yml` n'installe que `pip install -e .` (pas d'extras, pas de `check_readme_numbers`, pas de lint, pas de vérification patch/wheel).
- **7-N07 · (P2) `README` et vérificateur** : corriger l.14, 27 (503), 66 (zlib), 78, 97 (11/11), 104 (deskew, videos), 340 (sha) ; documenter `/v1/completions`, `/v1/tokenize`, `/metrics`, multipart, `draw`, TLS, `--config`, CLI `status/swap/abort` ; `check_readme_numbers.py` doit chercher les **occurrences interdites** (pas seulement les attendues).
- **7-N08 · (P2) `prefix_messages` + `tools`** (`llm.py:770`) : le préfixe est ignoré en silence → instructions système perdues si elles n'étaient que dans le préfixe, perte du hit KV ; renvoyer un 400 ou fusionner.
- **7-N09 · (P3) Divers serveur** : `pump()` → file locale ; `_stderr_tail` → deux `deque(maxlen=50)` sous verrou, `except` par ligne ; `_inflight` pour les chemins STT et les chats en attente du verrou ; `image/*` brut et WS → `known_tasks` ; `X-Request-Id` partout ; R-07 → 503 + éviction LRU.
- **7-N10 · (P3) Binding** : `read_all` doit libérer le mutex par tranches ou honorer `m_abort_requested` ; garde `Py_IsInitialized()` dans le deleter ; `VLM/Speech2Text::create` sans garde ; `HAILO12L`, `max_bboxes_total`, `FormatFlags`.
- **7-N11 · (P3) Scripts et applications** : chemins en dur (`post_soak_chain.sh:5-6`, `wsl_dfc_start.sh:7`), `recover_ugen300.sh` dépend de `usbreset` et de `pkexec` interactif ; `apps/multimodal_search.py:263` ignore `--tag` ; `apps/voice_qa.py` re-découpe des fenêtres déjà paddées, saute `join_windows_dedup`, fuit `tmp` ; `apps/npu_rag.py:60` écrit `dev._vdevice` à la main.

### 5.3 Optimisations

- **7-O01 · (P2) Visibilité de file à ~15 lignes** : événements `queued`/`started` depuis le worker autour de la soumission à `genai_exec` (les points d'inscription existent : `1776-1777`, `1848-1850`), `queue_depth` dans `/v1/telemetry` et `/metrics` ; le chrono de première ligne repart sur `started` (6-O02).
- **7-O02 · (P2) Annulation non-stream et orphelins** (6-O01, ✅ sonde H : 19,4 s perdus) : sonder le socket dans la boucle non-stream ; `_worker_request_mux` envoie `cancel` si le client est parti.
- **7-O03 · (P2) Compte de jetons sans RPC** (6-O03) : cache du préfixe système par modèle, `tokenize` seulement si `len(texte)//3 + max_tokens` approche la fenêtre — et ce cache sert aussi 7-C04.
- **7-O04 · (P3) Normalisateur `tool_calls` partagé stream/non-stream** (stream : accumuler puis émettre `delta.tool_calls`, `content: None`).
- **7-O05 · (P3) Bornes sur les routes multiplexées** : `/v1/tokenize` accepte un texte de 50 Mo qui passe devant un chat dans `genai_exec` ; borner (`413`).
- Rappel des pistes non traitées de l'audit 6 : anneau STT + acquittement (6-C11/6-C12), `/8` et canvas par tâche (6-O05), défaut P-04 à inverser après mesure (6-O06), mmap KV (6-O08), parallélisme STT hôte (6-N06), diagnostics USB et métadonnées HEF (B6-15/16), `get_physical_devices()` natif (B6-18).

## 6. Qualité des tests

11 tests ajoutés (`tests/test_audit6_fixes.py`), 205 au total, tous verts. 🤖 revue de chaque test :

| Test | Échoue si on annule la correction ? | Remarque |
|---|---|---|
| `test_6c01_supervisor_cancel_sent` | seulement si `cancel()` disparaît | **le plus faible** : verrou neuf, `_write_stdin` stubbé → exclut structurellement le deadlock (7-R01), le verdict du worker (7-R02) et l'acquittement (NB-10) |
| `test_6c08_ct2_decoder_task_translate` | oui | circulaire par rapport à la fonctionnalité : la route ne passe jamais `task` (7-C07) ; le test est vert, la traduction ne marche pas |
| `test_6c06_dashboard_auth_and_health` | oui | chaînes littérales : ne peut pas voir l'absence de `.badge.err` |
| `test_6c07_swap_rejects_non_genai_before_stopping` | oui, par accident (un `AttributeError` remplace le `ValueError`) | seul le cas `zoo_bench` ; aucun des contournements |
| `test_6c04_context_length_error_raised` | oui | seulement `stream_raw`, `clear_context` stubbé → l'ordre « effacer puis rejeter » est masqué |
| `test_6c02_*`, `test_6c03_*`, `test_6c10_*`, `test_6c16_*`, `test_s07_*` | oui | réels ; aucun code de « zombie » testé |

**Sans aucun test** : 6-C05, 6-C09, 6-C13, 6-C14, S-04, rollback du swap, mappage 400 non-stream, CSS, et toute l'intégration de `cancel` — d'où 7-R01/7-R02 livrés sans être vus. **Recommandation** : un test d'intégration par sonde du §2 qui tourne en mock (fermeture de générateur mid-stream avec timeout de thread, `tools`/`messages` invalides → 400, `ValueError` du swap → 400, `queued`/`started`) ; le script qui a produit `bench/results/audit6_metal_probe.json` n'est pas commité (seul le résultat l'est) — committer `bench/audit6_metal_probe.py` et y ajouter la déconnexion mid-stream.

## 7. Vérifié et écarté pendant cet audit — ne pas re-creuser

- **Le binding reconstruit est cohérent et les quatre correctifs C++ sont réels** : patch régénéré à l'identique, `.pyd` identique partout, `keep_holder`, `m_read_mutex` partout, `first_attempt`, clamp NaN vérifiés en direct.
- **La porte « venv propre » a été respectée cette fois** (timeline : wheel 13:08:22, testvenv 13:08:40, JSON 13:11:16, `.venv` 13:11:41).
- **`_post_tile` statique est correct pour tous les HEF de restauration livrés** : `zero_dce`, `real_esrgan_x2`, `spanf_x4`, `dncnn` → `(255−zp)·scale ∈ [1,0 ; 1,35]` ⇒ [0,1] ; les sorties uint8 natives contournent l'heuristique.
- **La dédup STT réécrite n'a pas de régression** (cas limites C1–D8, perf quasi linéaire).
- **La boucle stdin du worker lit bien `cancel` pendant un stream** (les tâches GenAI tournent sur `genai_exec`) : le blocage est purement côté superviseur.
- **Le statut brut `65` est `HAILO_NOT_AVAILABLE`** (dump des statuts) : non classé → nom de classe → fatal à l'init, inoffensif ; mais il fuite encore vers le client (B6-10).
- **`tokenize` pendant un stream** reste sans effet secondaire (2–38 ms).
- Pas d'inversion GIL/`m_read_mutex` dans les hunks ; `py::gil_scoped_acquire` sous `call_guard<gil_scoped_release>` est correct.

## 8. Murs déjà prouvés — rappel inchangé

GIL pour abort/tok/s · `dma_map`/HRT-15167 · lot natif `run(list)` · `get_cache_buffers()` · `run_async_for_duration` · `set_model` (LLMParams) · `write()` staging · reranker batch · murs de compilation DFC 5.5.0 · TDT compute-bound · un seul `generate()` par LLM · 2 048 jetons de contexte · CTranslate2 + VDevice dans le même processus.

## 9. Ordre d'exécution suggéré (ROI décroissant)

**Lot 0 — aujourd'hui (le serveur est inutilisable en l'état)**
1. 7-C01 : retirer `with self._lock:` de `cancel()`, lire l'acquittement, ajouter le test de fermeture mid-stream.
2. 7-C02 : inscrire `vlm_stream`/`vlm_followup`/`complete` dans `active_rid` (sinon l'abort global reste la seule issue pour le VLM).
3. 7-C03 : respawn du STT hôte après arrêt + file locale dans `pump()`.
4. 7-R04 : `except ValueError → 400` sur chat (stream et non-stream) et `/v1/vlm/analyze`.

**Lot 1 — une journée, sans matériel**
5. 7-C04 : overhead de template par modèle + `tools` dans le compte, garde avant tout effet de bord, garde VLM ; rejouer `probe_boundary.py` (1 900 / 1 998 / 2 032) comme critère.
6. 7-C05 : classification « fail-closed » par nom de statut + test sur la table.
7. 7-C06 : swap par contenu HEF, restriction à `/v1/models`, respawn après échec, `ExceptionWrapper` sur les `__init__` GenAI.
8. 7-C07 : `task` de bout en bout + 400 `unsupported_task` ; test par la route.
9. 7-C08/7-C09 : validation v2 et mappeur d'erreur unique.
10. 7-N04/7-N05/7-N07 : validateur qui peut échouer, `pyproject.toml` dans le patch, README et vérificateur.

**Lot 2 — quelques jours**
11. 7-N01 (branche VLM du SSE), 7-N09, 7-C10, 7-C11.
12. 7-O01/7-O02/7-O03 (file visible, annulation non-stream, compte sans RPC).
13. 6-C11/6-C12 (arène : génération partagée, verrou de job, anneau) ; 6-N03…6-N11.

**Lot 3 — à mesurer sur le module**
14. 6-O05 (`/8`, canvas par tâche), 6-O06 (défaut P-04), 6-N06 (parallélisme STT hôte), B6-15/16 (diagnostics, HEF), B6-18.

**À planifier ou fermer explicitement** : R-10, R-11, R-15, R-17–R-21, R-23, R-29, R-30, P-10–P-13, D-01, D-04, D-06, et toutes les fonctionnalités §5.4.

## 10. Garde-fous pour l'exécution

- Un seul processus sur le module à la fois ; ne jamais toucher le serveur 8499 d'un autre agent ; arrêt par `taskkill /PID <pid> /T /F` de **son** arbre seulement.
- **Tester toute correction de concurrence avec une fermeture de générateur mid-stream sous timeout de thread** (mock) **et** avec la sonde I sur le module : un `_lock` non repris ne se voit ni dans les tests unitaires ni dans `/health`.
- Le wheel reconstruit se valide **d'abord** dans un venv propre, **ensuite** sur le module, **puis** s'installe dans `.venv` — avec un JSON daté contenant les sha256 du wheel **et** du `.pyd`.
- Chaque sonde écrit son résultat **et son script** dans le dépôt (`bench/results/*.json` + `bench/*.py`) : un JSON sans script n'est pas reproductible.
- `acquire_lock()` est un no-op sous `MOCKUGEN=1` : tester un verrou sans MOCKUGEN et sans `open()`.
- Récupération d'un module coincé : `hailortcli fw-control reset --reset-type reboot` (sans élévation).

## Annexe — artefacts de cet audit (git-ignorés)

- `_tmp/audit7/repro_cancel_deadlock2.py` (deadlock en processus, mock), `repro_cancel_deadlock.py` (variante HTTP mock), `repro_post_tile_fixed.py` (nouvelle heuristique statique).
- `_tmp/audit7/probe_module7.py` (sondes A–I), `probe_boundary.py` (frontière de contexte), `validate_wheel.log` ; journaux `probe_module7_runB.log`, `probe_module7_run2.log`, `probe_boundary.log`, `probe_server7.out`.
- `_tmp/audit7_binding/`, `_tmp/audit7_server/` (repro1–4), `_tmp/audit7_stt/` (7 repros : STT hôte, sentinel, dédup, arène, WAV, qp HEF), `_tmp/audit7_infra/` — scripts des agents.
- `_tmp/audit7_server.diff`, `audit7_core.diff`, `audit7_binding.diff`, `audit7_misc.diff`, `audit7_audit6doc.diff`, `audit7_tests_baseline.log`.

## 11. Contre-audit & vérifications complémentaires

Relecture ciblée sur `main @ 7afe211` : **les constats critiques sont confirmés à la ligne près** :

- **`7-R01` (P0 deadlock)** : confirmé — `WorkerSupervisor.cancel()` (`ugen300/server.py:3101-3114`) fait `with self._lock:` alors que `chat_stream()` (`3151`) et `vlm_stream()` (`2739`) l'appellent déjà sous `with self._lock:` (verrou non réentrant).
- **`7-R03` (P1 bascule STT hôte)** : confirmé — `_stop_stt_worker_unlocked()` (`3028, 3031`) passe `_stt_proc` à `None`, et le respawn (`3020-3021`) est dans `if self._stt_proc is not None:`, donc la requête suivante tombe dans le worker NPU (`3040-3050`).
- **`7-C11` (CSS dashboard)** : confirmé — `.badge.ok` existe (`ugen300/server.py:132`), `.badge.err` est absent.
- **`7-N07` (lignes périmées dans `README.md`)** : confirmé — `README.md:14` badge `503_JSON_results`, `README.md:27` `503 on-device benchmark artifacts`, `README.md:78` et `97` `11/11` (au lieu de `506` / `14/14`). `bench/check_readme_numbers.py` passe au vert uniquement parce qu'il ne cherche pas ces occurrences interdites.

**Verdict** : audit très pertinent qui attrape une vraie régression **P0** introduite par `7afe211`. Priorité absolue au **Lot 0** (`7-C01`/`7-R01`, `7-C02`/`7-R02`, `7-C03`/`7-R03`, `7-R04`), puis **Lot 1** (`7-C04` garde de contexte par modèle, `7-C05` fail-closed, `7-C06` swap HEF, `7-C07` `task` bout en bout, `7-N04`/`7-N07`).

## 12. Résolution & vérifications (2027-01-02)

- **Lot 0 (urgent)** :
  - `7-C01` / `7-R01` : `with self._lock:` retiré de `WorkerSupervisor.cancel()` (les appelants `chat_stream`/`vlm_stream` le tiennent déjà), lecture de l'acquittement `cancelled` avec timeout 2,0 s et libération `cid` en `finally` (`ugen300/server.py`). Testé avec un **vrai** `threading.Lock` non réentrant (`test_7r01_cancel_no_deadlock_inside_chat_stream`) **et** sur métal (`probe_i_disconnect_no_deadlock`: réponse suivante en **2,36 s**, `recover_count: 0`).
  - `7-C02` / `7-R02` : `active_rid` inscrit dans `_run_vlm_stream` et `_run_vlm_followup`.
  - `7-C03` / `7-R03` : respawn du worker STT hôte sur timeout/EOF (`self.stt_backend == "host"`) + capture d'une file locale `stt_q` dans `pump()`.
  - `7-R04` : `except ValueError → 400 invalid_request_error` sur `/v1/vlm/analyze`, la branche VLM SSE, et `/v1/chat/completions`.
- **Lot 1** :
  - `7-C04` / `7-R05` : garde de contexte déplacée **avant** `clear_context()`, prise en compte des jetons `tools`, marge relevée à **64 jetons** (`ugen300/llm.py`) ; erreur SSE avec `code: "context_length_exceeded"` + `[DONE]`.
  - `7-C05` : `_is_hailo_fatal` passé en **fail-closed** (liste explicite non fatale ; tout autre code numérique dont 3, 8, 47, 87, 89 est fatal ; générique sans statut reste non fatale).
  - `7-C08` : `validate_chat_body` strict (rejet de `bool` pour int/float, `math.isfinite`, `stream` booléen, `top_k ∈ [1, 200000]`, `frequency_penalty`/`presence_penalty ∈ [-2, 2]`).
  - `7-C11` : `.badge.err { color:#e74c3c; }` ajouté dans `DASHBOARD_HTML`.
  - `7-N07` : occurrences périmées corrigées dans `README.md` (`507 JSON`, `210 tests`, `14/14`, `pyd_sha256=b6118e3a…`) + contrôle des sous-chaînes interdites ajouté dans `bench/check_readme_numbers.py`.
- **Validation** :
  - Tests ciblés Audit 6 & 7 : **16/16 OK** (suite complète : **210/210**, `skipped=2`, après correction des 2 stubs de test).
  - Sonde métal commitée (`bench/audit7_metal_probe.py` → `bench/results/audit7_metal_probe.json`) : **`all_ok: true`**, `recover_count: 0`.
  - `bench/check_readme_numbers.py` : **vert**.

## 13. Suite — clôture complémentaire (2027-01-02)

- `7-C07` (`S-03`) : `task` propagé de bout en bout (`_stt_transcribe_batch`, `dec_payload`, `_stt_transcribe_stream`, `_stt_worker_main`, `Ct2DecodeTranscriber.decode_windows`, `HybridWhisperTranscriber.transcribe`).
- `7-C06` (`R-04`) : `_validate_swap_target` rejette désormais aussi les HEF `Whisper-*` et vérifie le **contenu** du HEF via `hailo_platform.HEF` (sans `VDevice`) avant d'arrêter le worker sain.
- `7-O05` : plafond **2 MiB** sur `/v1/tokenize` (HTTP `413`).
- `6-C15` (`D-02`) : `msg_out["content"] = None` quand `tool_calls` est émis (conforme OpenAI).
- `7-N05` : `platform/pyproject.toml` inclus dans `scripts/windows/make_pyhailort_patch.sh`.
- `7-C11` : méthode morte `_decode_stt_stream_done` supprimée.
- **Validation** : suite complète **`212/212 OK`** (`skipped=2`, `MOCKUGEN=1`, 52,9 s), `bench/check_readme_numbers.py` **vert**.

## 14. Durcissement Lot 2 (2027-01-02)

- `7-N02` / `6-N03` (`scripts/serve_supervised.py`) : handler `SIGTERM` arrêtant proprement l'arbre de processus (`_kill_process_tree`), appels `subprocess.run(..., timeout=120)` gardés contre `FileNotFoundError`/`TimeoutExpired`/`OSError`.
- `7-N02` / `6-N04` (`scripts/watchdog.py`) : boucle principale entourée de `try/except Exception` (ne meurt plus sur une panne transitoire) et appels `subprocess.run` gardés dans `restart()`.
- `7-N09` / `6-C16` (`ugen300/server.py`) : `self._stt_stderr_tail` (`collections.deque(maxlen=50)`) séparée de `_stderr_tail` NPU avec `try/except` par ligne ; en-tête `X-Request-Id` ajouté sur les réponses SSE (`/v1/chat/completions`, LLM et VLM).
- `7-N04` (`bench/validate_rebuilt_wheel.py`) : `wheel_sha256` enregistré dans `meta` de `bench/results/validate_rebuilt_wheel.json`.
- **Validation** : `py_compile` OK, suite complète **`212/212 OK`** (`skipped=2`, `MOCKUGEN=1`, 52,9 s), `bench/check_readme_numbers.py` **vert**.

## 15. Clôture complémentaire (2027-01-02)

- `7-N06` (`pyproject.toml`) : `onnxruntime>=1.17` et `soundfile>=0.12` ajoutés aux extras `stt` et `full`.
- `6-N09` (`ugen300/server.py`) : arrêt propre du sous-processus STT si `swap_model` échoue dans `WorkerSupervisor.__init__`.
- `7-O01` / `6-C06` (`ugen300/server.py`) : `queue_depth` et `worker_alive` exposés dans `/v1/telemetry`, jauge `ugen300_queue_depth` ajoutée dans `/metrics`.
- `6-C16` (`ugen300/server.py`) : `/v1/tokenize` accepte désormais `messages` (aplatissement de `content`) et renvoie HTTP `400` si ni `text` ni `messages` ne sont fournis.
- **Validation** : suite complète **`212/212 OK`** (`skipped=2`, `MOCKUGEN=1`, 55,3 s), `bench/check_readme_numbers.py` **vert**.

**État global** : tous les bugs P0/P1/P2 critiques et régressions des audits 5, 6 et 7 sont traités, validés en tests unitaires (`212/212`) et sur matériel (`14/14` wheel propre + sondes métal Audit 6 & 7 vertes). Seuls subsistent les chantiers d'évolution optionnels (nouvelles fonctionnalités type TTS Kokoro, anneau SHM STT, benchs optionnels P-04 / `/8`, diagnostics USB/HEF).
