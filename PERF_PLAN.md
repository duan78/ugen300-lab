# PERF_PLAN.md — Plan de travail « binding natif, zéro-copie, robustesse »

> **Objet** : aller plus loin dans la direction ouvert par N1/N2 (pyhailort 5.5.0 reconstruit, `abort()`),
> V5 (arène mémoire partagée), la règle 12 (contournement des morts natives) et la dé-PyTorch-isation.
> **Tout ce plan repose sur des mesures faites le 2027-01-02 sur le métal** (PC Windows, HailoRT 5.5.0, fw 5.5.0,
> Llama3.2-1B-Instruct). Chaque ticket cite son artifact. Rien ici n'est une supposition non vérifiée ;
> quand un point est resté incertain, c'est écrit.
>
> **Méthode** : un ticket = une session. Avant de toucher au dongle : règles §2 de `NEXT_WORKSTREAMS.md`,
> `bench\preflight.py --probe`, aucun process tenant `bench/.LOCK`. Un chiffre sans artifact n'existe pas.

**Légende** : ✔ vérifié (source indiquée) · ⚠ à mesurer · ✗ fermé · 🔒 décision d'Arnaud.
**Où exécuter** : `[H]` hôte seul · `[W]` PC Windows + dongle · `[B]` box Ubuntu + dongle · `[D]` Docker DFC.
**Effort** : S < 1 h · M ½ journée · L 1–2 jours.

---

## 0. Ce que les mesures ont changé (à lire avant tout)

Quatre affirmations de la revue initiale ont été **corrigées ou nuancées par la mesure**. Le plan en tient compte.

| Affirmation de départ | Ce que le métal dit | Artifact |
|---|---|---|
| « Le GIL est tenu pendant `generate()` » | **Partiellement faux.** Le ticker Python tourne à **24 %** de sa vitesse libre pendant un stream : le GIL est relâché entre les tokens, tenu seulement pendant chaque `read()` bloquant (~111 ms/token). | `gil_genai.json` |
| « Libérer le GIL accélérera l'abort » | **Faux.** Abort : **201,0 ms en direct, 201,1 ms via un thread** → pénalité GIL **0,1 ms**. Les ~200 ms sont une latence **firmware/USB** (≈ 2 intervalles token), pas un problème de GIL. | `abort_latency_decomposed.json` |
| « `dma_map` est la vraie racine du zéro-copie » | **Fermé.** Le `memcpy` de sortie dans `run_async` est **inconditionnel** dans le binding Python et conditionné par un ticket Hailo non résolu (**HRT-15167**) : « HW requires output buffers to be mmap-ed ». Seul Hailo peut dire quels formats ne sont pas passés directement au HW. | `infer_model_api.cpp` L296-345, L60-81 |
| « Le GIL bloqué est un problème pour tout le GenAI » | **À nuancer.** Seuls les **appels longs** bloquent vraiment : `save_context` (7,1 %), `load_context` (7,3 %). `generate()` laisse l'interpréteur respirer. | `gil_genai.json` |

**Conséquence** : le vrai levier du binding n'est **pas** le débit (décodage LLM = device-bound, 99,4 ms/token,
CPU hôte 0,4-1,1 % — `llm_decode_profile.json`) ni l'abort. C'est **(a)** la liberté de l'interpréteur
pendant les **transferts KV** (0,7–0,9 s bloqués, jusqu'à 3,4 s sur Qwen3-4B) et **(b)** deux
anomalies découvertes en lisant le wrapper : le `list(blob)` de `load_context` (387 Mo de pointe
RAM pour un blob de 48 Mo) et l'arène qui n'accepte que des `bytes`.

---

## 1. Ordre d'exécution recommandé

| # | Ticket | Gain attendu | Où | Effort | Dépend de |
|---|---|---|---|---|---|
| 1 ✅ | **Z1 · Arène : vues numpy + bug memoryview ND** | FAIT — put() aplatit tout buffer (bug ND « accepted » 2-D et 3-D), `get_array`/`put_array` ; put 4K ×7,2 (3,45 → 0,48 ms), lecture 2,66 → 0,001 ms | [H] | **S** | — |
| 2 ✅ | **R1 · Garde d'ordre d'import DLL** | FAIT — `tests/test_import_order.py` (AST, 3 tests) : aucun module en violation aujourd'hui, la dérive future échoue en CI | [H] | **S** | — |
| 3 ✅ | **R3 · `-P` sur les sous-process** | FAIT — workers, STT, `serve_supervised.py`, 2 benches spawn (+PYTHONPATH) ; témoin planted-`json.py` ignoré, serveur `-P` servi | [H]+[B] | **S** | — |
| 4 ✅ | **G3 · `load_context` sans `list()`** | FAIT — py::buffer + wrapper sans list() ; **load 923 → 298 ms (−68 %)**, bytes accepté / list rejeté (fast path prouvé), 387 Mo de pointe RAM supprimés | [W] | M | — |
| 5 ✅ | **G1 · GIL : `save_context`/`load_context`** | FAIT — gil released pendant l'USB : ticker **7 % → ~200 %** (interpréteur libre) ; bonus inattendu : **save 720 → 304 ms (−58 %)** (le retour vector→list→bytes coûtait plus que l'USB) | [W] | M | G3 |
| 6 🔴 | **G2 · `set_model` (hot-swap sans respawn)** | **FERMÉ analytiquement** : `set_model` appartient à `LLMParams` (constructeur, `llm.hpp` L27-52 : « If empty, set_model() must be called later »), pas à `LLM` — aucun hot-swap in-place dans l'API 5.5.0 ; le respawn (4,7–7,1 s) reste le seul chemin (la règle 2 interdit de plus le destroy propre sur USB). Le binding set_model a été retiré du patch (ne compile pas contre `genai::LLM`) | — | — | — |
| 7 ✅ | **Z2 · Décodage image côté superviseur** | FAIT, **verdict mesuré : déplacement de charge, e2e neutre** (141 vs 140 ms en 4K) — utile en concurrence ; kill-switch `UGEN_Z2=0` | [H] | S | Z1 |
| — | **Rebuild binding** | wheel MSVC 14.29 reconstruit (G3+G1), validé 5/5 en venv distinct PUIS dans `.venv` (`validate_rebuilt_wheel.py`) ; non-régressions : abort 200,4 ms, decode 10,15 tok/s, OCR 249 ms, suite 133 tests OK | [W] | — | — |
| 8 ✅ | **R2 · Mort native = crash propre** | FAIT — `faulthandler.enable(all_threads=True)` au démarrage worker + `_worker_exit_cause()` (0xC0000409/0xC0000005/SIGABRT typés) ; dump prouvé (os.abort → pile sur stderr) | [W] | S | — |
| — | **Forum · 3 asks** | 🔒 attend le go d'Arnaud (publication externe) | — | S | — |

**Trois sessions** :
- **(A) Z1 → R1 → R3** : aucun rebuild du binding nécessaire ; tout se valide sans dongle, sauf la
  vérification Linux de R3. **C'est la session à lancer en premier.**
- **(B) G3 + G1 en un seul rebuild** : les deux touchent `load_context`, même fichier, même toolset.
- **(C) G2 (sonde), puis Z2, puis R2** — dans cet ordre, chacun conditionné par le verdict du précédent.

---

## 2. Faits mesurés (référence pour tous les tickets)

### 2.1 GIL — `bench_gil_genai.py` → `bench/results/gil_genai.json`

Ticker pur Python (13,2 M ticks/s libre). « Liberté » = vitesse du ticker pendant l'appel / vitesse
libre. C'est un **continuum**, pas un booléen : ~100 % = interpréteur libre, ~25 % = relâché par
paliers, < 15 % = bloqué pour toute la durée de l'appel.

| Appel natif | Mur | Liberté du ticker | Lecture |
|---|---|---|---|
| `InferModel.run()` (contrôle) | 0,67 s | **183 %** | relâché ✔ |
| `llm.generate()` stream 97 tokens | 9,82 s | **24,2 %** | relâché **entre** les tokens seulement |
| plus long silence inter-token (48 tokens) | — | — | **111 ms** = durée d'un `read()` bloquant |
| **`llm.save_context()` (48,4 Mo)** | **720 ms** | **7,1 %** | **bloqué** |
| **`llm.load_context()` (wrapper)** | **923 ms** | **7,3 %** | **bloqué** |
| ├ `list(blob)` seul (le wrapper) | 170 ms | 29,9 % | Python pur, GIL rendu par paliers |
| └ appel natif seul (liste pré-construite) | **749 ms** | **5,7 %** | **bloqué** — c'est lui qui compte |

Intégrité ✔ : `save_context()` juste après un rechargement redonne un blob **byte-identique**.

Source (comptage dans `_dl/hailort-550/.../bindings/python/src/`) : `infer_model_api.cpp` = **13**
`gil_scoped_release` ; `llm_api.cpp`, `vlm_api.cpp`, `device_api.cpp`, `speech2text_api.cpp` = **0**.

**Ce que ça signifie** : pendant un transfert KV, **aucun** autre thread Python du worker ne
s'exécute pendant 0,7–0,9 s (jusqu'à 3,4 s sur Qwen3-4B). Pendant un stream, l'interpréteur est
rendu tous les ~110 ms — c'est le GIL rendu entre deux `read()`, et ça suffit à l'abort (§2.4).

### 2.2 `load_context` — le wrapper convertit le blob en liste Python

`pyhailort.py:4710` : `self._llm.load_context(list(context_data))`. Le binding natif attend un
`std::vector<uint8_t>` (`llm_api.cpp:188`) : pybind11 doit donc reconvertir la liste.

| Mesure | Valeur |
|---|---|
| `list(blob)` sur 48 Mo | **129–187 ms** selon la charge, 50,7 M entiers Python |
| RAM transitoire | **387 Mo de pointe** mesurés au `tracemalloc` sur un blob de 48 Mo (wrapper complet) |
| Puis 2ᵉ copie | liste → `std::vector<uint8_t>` côté pybind11 |
| Part du natif seul | 749 ms sur 923 — le transfert USB domine, la liste est **~20 %** du total |
| `bytes` direct au binding natif | **REFUSÉ** (`TypeError`, signature `std::vector<uint8_t>` = séquence) → recompilation obligatoire |

Extrapolation : Qwen3-4B (blob 140 Mo) → ~1,1 Go de pointe ; VLM (180 Mo) → ~1,4 Go.
**Lecture honnête** : le gain de temps de G3 est borné (~170 ms sur 923, −18 %) ; c'est la **RAM
transitoire** (−387 Mo à −1,4 Go par chargement) qui est le vrai bénéfice — sur la box Ubuntu et
les petits hôtes, c'est ce qui évite les pointes mémoire.

### 2.3 Arène IPC — `bench_ipc_arena_edges.py` → `bench/results/ipc_arena_edges.json`

| Opération | Actuel (`bytes`) | Vue aplatie | Gain |
|---|---|---|---|
| `put` frame 4K RGB (24,9 Mo) via `.tobytes()` | 3,45 ms | **0,48 ms** | ×7,2 |
| lecture 4K via `bytes(arena.get())` | 2,66 ms | **0,001 ms** | — |
| `put` fenêtre STT (1,5 Mo) via `.tobytes()` | 0,28 ms | **0,026 ms** | ×10,8 |
| lecture STT via `np.array()` | 0,19 ms | **0,001 ms** | — |
| décodage JPEG 4K (PIL) | 53,99 ms | 53,93 ms | négligeable |

**Bug latent reproduit et consigné** (`ipc_arena_edges.json` → `nd_memoryview_bug`) : `ipc.py:112`,
`put(memoryview(ndarray))` lève `ValueError: memoryview assignment: lvalue and rvalue have different
structures` en **2-D et en 3-D** — le `_buf` de l'arène est 1-D, l'entrée ne l'est pas, et le
`isinstance` de `ipc.py:93` laisse passer le memoryview sans l'aplatir. Aujourd'hui tous les appelants
contournent via `.tobytes()` ; aucun ne passe un ndarray, donc le bug est **latent** (pas un incident).

**Contrainte de taille** ✔ : arène par défaut **96 Mo** (`ipc.py:188`). Une frame 4K RGB = 24,9 Mo →
**3 frames maximum**, et une 4ᵉ plus tout autre payload sature (`ArenaFull` observé en session,
plus gros bloc libre 2,3 Mo).

### 2.4 Abort — `bench_abort_latency_decomposed.py` → `bench/results/abort_latency_decomposed.json`

| Mode | abort → fin de stream (p50, 5 rép.) |
|---|---|
| direct (thread principal, entre 2 tokens) | **201,0 ms** |
| threadé (ce que fait le serveur) | **201,1 ms** |
| pénalité GIL | **0,1 ms** |

### 2.5 API natives non liées au Python

| Méthode C++ (`llm.hpp`) | Python | Coût actuel du contournement |
|---|---|---|
| `set_model(hef_path, lora_name)` | **non lié** | hot-swap = respawn : **4,67 s** (Llama-1B), **7,14 s** (Qwen2.5-1.5B) — `vs_hailo_ollama.json` |
| `write()` | non lié | fermé par N4 (staging d'entrée, pas un préfill) — rien à attendre |
| `generate(params, prompt, input_frames)` / `generate_from_embeddings` | non liés | N3 : exige un encodeur séparé, XL, incertain |
| `VDevice::dma_map` | non lié (ni C++ binding) | fermé, voir §2.6 |

### 2.6 `memcpy` de sortie dans `run_async` — fermé, ticket Hailo

`infer_model_api.cpp:296-345` : en `run_async`, le binding alloue des tampons alignés
(`BufferStorageParams::create_dma()`), les passe à la librairie, puis **`std::memcpy`** vers le tableau
numpy de l'utilisateur. Condition (`infer_model_api.cpp:60-81`) : la réallocation est évitée **uniquement**
pour `HAILO_FORMAT_ORDER_HAILO_NMS_WITH_BYTE_MASK`. Commentaire source : *« There might be more cases where
the output buffers don't need to be reallocated, but for now this is the only case »* — **`TODO: HRT-15167`**.
Les **entrées** sont déjà zéro-copie (`set_buffer` garde un pointeur, `infer_model_api.cpp:222-227`).

---

## 3. Tickets

### G3 · `load_context` sans `list()` — M · [W] · **recompilation obligatoire**

**But** : supprimer la conversion `bytes → list()` et la double copie pybind11.

**Mesures de référence (2027-01-02, Llama-1B, blob 48,4 Mo)** ✔ :
- wrapper actuel : **874–923 ms**, pointe `tracemalloc` **387 Mo** pour un blob de 48 Mo ;
- **`llm._llm.load_context(bytes)` est REFUSÉ** : `TypeError: incompatible function arguments` — la
  signature `std::vector<uint8_t>` n'accepte qu'une séquence. **Il n'existe aucun contournement
  host-only** : la correction passe obligatoirement par le binding C++.
- extrapolation RAM : Qwen3-4B (140 Mo) → ~1,1 Go ; VLM (180 Mo) → ~1,4 Go de pointe.

**Entrées** :
- `pyhailort.py:4682-4710` (`LLM.load_context`) et `pyhailort.py:5155+` (`VLM.load_context`, même motif) —
  fichier **généré**, installé dans `.venv/Lib/site-packages/hailo_platform/pyhailort/`. Il est écrasé à
  chaque réinstallation du wheel : la correction durable est côté **binding C++**, pas dans ce fichier.
- `llm_api.cpp:188-192` : `load_context(const std::vector<uint8_t>&)` → prendre `py::buffer` et construire
  `MemoryView` sur `buffer.ptr()` sans conversion. Ajouter aussi `py::call_guard<py::gil_scoped_release>()`
  (c'est le ticket G1 : faire les deux d'un seul rebuild).
- Côté SDK : `ugen300/llm.py:496-505` (`LLMEngine.load_context`).

**Étapes** :
1. Dans `llm_api.cpp` (et `vlm_api.cpp`) : `load_context(py::buffer context)` →
   `MemoryView view(context.ptr(), static_cast<size_t>(context.size()))` + `call_guard`. Reconstruire
   selon `docs/HAILORT-5.5.0-UPGRADE.md` § « Binding Python (pyhailort) 5.5.0 sur WINDOWS » (toolset
   MSVC 14.29, pybind11 2.13), valider dans un venv distinct **avant** de toucher au `.venv`.
2. Le wrapper `pyhailort.py` doit appeler `self._llm.load_context(context_data)` **sans** `list()` —
   sinon la liste est recréée côté Python et le `py::buffer` ne sert à rien. C'est une ligne du wrapper
   généré : la corriger, et la corriger **aussi** dans le `pyhailort.py` source du wheel pour qu'elle
   survive à une réinstallation.
3. Mesurer : `load_context` Llama-1B sans pointe de 387 Mo (`tracemalloc`) et ≥ −150 ms. Écrire
   `bench/results/load_context_fastpath.json`.
4. Intégrité : la génération suivant un `load_context` doit donner un texte **identique** à celui
   d'avant correction. Rejouer `bench_kv_deferred_build.py` et `bench_auto_prefix_kv.py`.

**Fin quand** : `load_context` Llama-1B sans allocation de ~387 Mo (mesuré par `tracemalloc`,
critère principal) et ≥ −150 ms (critère secondaire) ; génération identique ; JSON écrit ; suite verte.

**Pièges** : le `.pyd` reconstruit doit rester compilé avec le toolset 14.29 (ABI de la DLL officielle).
`save_context` côté retour (`bytes(self._llm.save_context())`, `pyhailort.py:4680`) fait une copie
`vector → bytes` — inévitable sans exposer un tampon alloué par la librairie, hors périmètre.

---

### Z1 · Arène : vues numpy + correction du bug memoryview — S · [H]

**But** : supprimer les copies aux bords de l'arène et corriger le `ValueError` latent.

**Entrées** : `ugen300/ipc.py` — `put()` L85-113 (L93 la conversion, L112 l'affectation),
`get()` L115-120. Appelants dans `ugen300/server.py` : `bytes(arena.get(...))` L980, L1005, L1061, L1140,
L1159 ; `put(x.tobytes())` L1027 ; `_put_payload` L1746, L1770, L1813, L1908, L2046.

**Étapes** :
1. `ipc.py:93` : remplacer la conversion par un aplatissement systématique —
   `mv = memoryview(data).cast("B")` pour tout objet buffer (ndarray, memoryview, bytes) ; lever une
   erreur claire si l'objet n'exporte pas de buffer. **Ça corrige le bug** : un memoryview 2-D/3-D
   devient un vue 1-D d'octets avant l'affectation.
2. Ajouter `get_array(desc, dtype, shape)` → `np.frombuffer(self._buf[off:off+n], dtype).reshape(shape)`
   (vue, zéro copie) et `put_array(ndarray)` → `put(memoryview(ndarray).cast("B"))`.
   Ne **pas** faire de `get_array` la seule API : `bytes()` reste nécessaire pour les consommateurs
   qui gardent les données au-delà du `release()`.
3. Remplacer les 6 sites `bytes(arena.get())` : audio → `np.frombuffer(..., np.int16)` ; STT →
   `get_array(desc, np.float32, (500, 768))` ; image → laisser `bytes()` pour `PIL.Image.open`
   (PIL exige un objet `bytes`-like ; mesuré : aucun gain à lui donner la vue).
4. Test unitaire : `put` d'un ndarray 3-D (régressait avant), `get_array` renvoie une vue
   (`np.shares_memory` vrai), release invalide la vue.

**Fin quand** : `put(memoryview(np.zeros((4,5,3))))` ne lève plus ; `bench_ipc_arena_edges.py` rejoué : les lignes `*_flat_view_ms` et `*_view_ms` du
`bench/results/ipc_arena_edges.json` deviennent le chemin par défaut et `nd_memoryview_bug` passe
à `accepted` en 2-D comme en 3-D ; `bench_server_ipc.py` sans régression ;
suite verte.

**Piège** : une vue sur l'arène devient invalide après `release()`/`free_all()` (respawn). Tous les
`get_array` doivent être consommés **avant** le `release` — c'est déjà l'ordre des appelants actuels.

---

### R1 · Garde d'ordre d'import DLL — S · [H]

**Constat** ✔ : la règle « `onnxruntime` avant `hailo_platform` » (mort native sinon, Windows) est
respectée par **discipline** : imports paresseux au bon endroit (`transcribe.py:47`, `server.py:796`,
`transcribe.py:363`, `apps/voice_qa.py:138`). **Aucun test ne l'impose** ; le commentaire de
`tests/test_ugen300_unlock.py:279-280` le dit : « not guaranteed inside this test process ». Un
refactor qui remonte un import au sommet d'un module recasserait le process sans traceback.

**Étapes** :
1. Test statique : pour chaque module de `ugen300/`, interdire au **niveau module** tout `import
   onnxruntime` / `import ctranslate2` / `from faster_whisper` qui apparaîtrait **après** un import de
   `hailo_platform` (AST, pas regex). Interdire aussi `import ctranslate2` au niveau module dans un
   module qui importe `hailo_platform` au niveau module (règle 12).
2. Test dynamique en sous-process : `python -c "import hailo_platform; import onnxruntime"` vs l'ordre
   inverse, sur un HEF réel sans VDevice (juste `inspect_hef`) — documenter lequel crashe, pour que la
   règle repose sur un artifact et non sur la mémoire.
3. Ajouter les deux à la suite `MOCKUGEN=1`.

**Fin quand** : un module d'essai avec le mauvais ordre fait échouer le test statique ; suite verte.

---

### G1 · GIL : `save_context` / `load_context` — M · [W] · dépend de G3

**But** : libérer l'interpréteur pendant les transferts KV (720 ms `save` / 923 ms `load` sur Llama-1B,
jusqu'à 3,4 s Qwen3-4B) — mesurés à **7 %** de liberté (`gil_genai.json`).

**Ce que ça n'améliorera pas** (mesuré) : le tok/s (device-bound), l'abort (pénalité GIL 0,1 ms).
**Ce que ça améliorera** : pendant un transfert KV, aucun autre thread Python du worker ne vit —
télémétrie `/v1/telemetry`, IPC, heartbeat de watchdog. ⚠ L'impact **utilisateur** n'a pas été mesuré
(est-ce qu'une requête `/v1/telemetry` concurrente est bloquée 0,9 s ?) ; le ticket commence par là.

**Entrées** : `llm_api.cpp` — `.def("save_context", …)` L219 et `.def("load_context", …)` L220, sans
`call_guard`. Motif à reproduire : `infer_model_api.cpp:452,481,485`.

**Étapes** :
1. **Mesurer d'abord l'impact utilisateur** : serveur réel, une requête `/v1/chat/completions` longue
   avec préfixe KV (déclenche un `load_context`), et **pendant** ce chargement une requête
   `/v1/telemetry` concurrente : chronométrer sa latence. Si < 100 ms perçu, **le ticket n'en vaut pas
   la peine** — l'écrire et passer au suivant. (Le `read()` de `generate()` n'est **pas** dans ce
   ticket : il laisse déjà 24 % de liberté et l'abort y trouve son compte.)
2. Sinon : `py::call_guard<py::gil_scoped_release>()` sur `save_context`, `load_context`,
   `clear_context`. **Ne pas toucher à `read()`** dans ce ticket : il rend déjà le GIL entre les
   tokens (24 %), l'abort y trouve son compte (0,1 ms de pénalité), et un guard sur une méthode
   appelée par itération est le changement le plus risqué du binding.
3. Reconstruire, valider en venv isolé, puis `bench_gil_genai.py` : les lignes `save_context` et
   `load_context` doivent passer de « blocked » (7 %) à « released » ; rejouer `bench_kv_deferred_build.py`
   — la build KV différée reste utile (elle évite le **travail** du warm-up, pas seulement le blocage),
   mais le join devient non bloquant pour les autres threads.

**Fin quand** : `gil_genai.json` montre `save_context` et `load_context` released (> 50 %) ;
génération 500 tokens byte-identique avant/après ; `llm_decode_profile.json` reste à 99,4 ms p50 ;
suite verte.

**Piège** : les callbacks pybind11 reprennent le GIL pour créer l'objet Python de retour — sur
`save_context` le `bytes` de 48 Mo est construit **après** le guard : vérifier qu'aucune régression
n'apparaît sur ce chemin (le `bytes(vector)` reste une copie, inévitable).

---

### G2 · GIL sur `create` (upload HEF) + `set_model` — M · [W] · dépend de G1

**But** : (a) libérer le GIL pendant le chargement de modèle (3,2 s Llama-1B → le worker est mort
pendant ce temps) ; (b) lier `set_model` pour un hot-swap sans respawn.

**Entrées** : `llm_api.cpp:202-203` (`create`, `release`), en-têtes `llm.hpp:52` (`set_model`),
`server.py:1644-1656` (`swap_model` = spawn + respawn). Coût actuel : 4,67 s / 7,14 s.

⚠ **Le GIL pendant `create` est une hypothèse, pas une mesure** : le chargement se fait dans un
process frais au démarrage du worker (rien d'autre à faire à côté). Le bénéfice n'existerait que
pour le **swap** dans un worker vivant. Donc (a) ne se justifie que si (b) passe.

**Étapes** :
1. **Sonder `set_model` en iso avant d'y croire** — ⚠ **non testé**. Script : charger Llama-1B,
   générer 8 tokens, `set_model(Qwen3-1.7B)` via un binding patched, générer 8 tokens, vérifier
   (i) le texte est cohérent, (ii) `max_context_capacity` change, (iii) la DRAM SoC ne fuit pas
   (`/v1/telemetry` avant/après), (iv) le module survit à 10 swaps. **La règle 2** (« jamais de
   destructeurs sur USB ») laisse penser que le `release()` interne peut mal se passer : si le swap
   laisse l'objet LLM mort ou le module wedge, **fermer le ticket** avec l'artifact et conserver le respawn.
2. Si la sonde passe : `call_guard` sur `create` (l'upload HEF, 3,2 s) **et** sur `set_model`, pour
   que le worker reste vivant pendant le swap ; puis `LLMEngine.swap_model()` + `POST /v1/swap` sans
   `os._exit` ; mesurer.

**Fin quand** : `bench/results/set_model_probe.json` avec un verdict explicite (ouvert / fermé) ;
si ouvert, swap mesuré < 2 s et 10 swaps consécutifs sans erreur.

---

### Z2 · Décodage image côté superviseur — ✅ **FAIT 2027-01-02, verdict mesuré : DÉPLACEMENT de charge, e2e NEUTRE** — S · [H] · dépend de Z1

**Verdict métal (A/B `UGEN_Z2=1/0`, detect 4K, 5 reps)** : ON 132–149 ms vs OFF 127–145 ms — **aucun
gain e2e en séquentiel**. Le décode PIL (54 ms sur 4K) n'est pas supprimé : il **déménage** du worker
vers le superviseur (même thread critique attend). Le ticket vaut uniquement en **concurrence** (le
process worker cesse de brûler du CPU PIL pendant qu'il sert des requêtes vision enchaînées) et pour
la santé du worker (plus de PIL/PIL-libs dans le process qui tient le VDevice).

**Livré** : `WorkerSupervisor._put_rgb()` (décodage supervisor-side, RGB dans l'arène, cap 32 Mo,
descripteur enrichi `rgb_shape`), worker `vision_infer`/`vlm_analyze` + `_vision_task_impl(img_arr=…)`
(copie défensive : la vue ne survit pas au release superviseur), fallback JPEG→base64 inchangé,
kill-switch **`UGEN_Z2=0`** pour revenir au chemin worker-side.

**Original** : le JPEG est décodé **dans le worker** (`_decode_image_raw(bytes(arena.get()))`),
54,9 ms pour une 4K. Le superviseur (process HTTP, GIL libre) peut décoder et partager le RGB.

**Mesure de référence** : le décodage JPEG via vue ou `bytes` est identique (54,4 vs 54,9 ms) — le gain
n'est **pas** dans la copie, il est dans **quel process** paie les 54 ms.

**Étapes** :
1. Dans le superviseur, décoder `base64 → RGB` (PIL) et `put` le RGB aplati via `put_array` (Z1).
   Descripteur enrichi : `{"shm", "off", "n", "dtype": "uint8", "shape": [h, w, 3]}`.
2. Worker : `get_array(desc, np.uint8, shape)` — plus de PIL dans le worker.
3. ⚠ **Taille d'arène** : RGB 4K = 24,9 Mo ; l'arène de 96 Mo tient 2 frames max. Passer la taille
   par modèle de charge (`--ipc-arena-mb`, défaut relevé à 192 si les flux 4K sont visés) ou garder le
   JPEG dans l'arène et ne décoder côté superviseur que pour les images < seuil.

**Fin quand** : `/v1/vision/infer` sur 4K : le temps worker (`stages.prep_ms`) baisse de ~54 ms ;
`bench_server_ipc.py` mis à jour ; pas de `ArenaFull` sur 5 requêtes 4K consécutives.

**Piège** : le superviseur est un `ThreadingHTTPServer` — le décodage doit se faire **hors** du thread
de la requête ou dans un petit pool, sinon on échange un blocage worker contre un blocage HTTP.

---

### R2 · Mort native = crash propre et typé — M · [W]

**Constat** ✔ : la règle 12 (CT2 + VDevice dans un process = mort native **sans traceback**) et le
`0xC0000409` de l'ère UINT8 ont été contournés par séparation de process et signature de callback.
Le contournement tient ; ce qui manque est la **diagnosticabilité** du prochain crash natif.

**Étapes** :
1. Dans le worker, installer `faulthandler.enable(all_threads=True)` + `sys.excepthook` journalisant
   vers `notes/logs/worker_crash.log` **dès le démarrage**, avant tout import lourd. Un `abort()` natif
   ne passe pas par Python, mais le `faulthandler` Windows écrit la pile des threads au moment du
   `SIGABRT`/`0xC0000409` — c'est la différence entre « mort muette » et « pile qui nomme le coupable ».
2. Le superviseur journalise le **code de sortie** du worker mort avec sa signification
   (`0xC0000409` = `STATUS_STACK_BUFFER_OVERRUN` / `abort()` ; `0xC0000005` = accès violation ;
   `3221225781` etc.) dans la réponse d'erreur et le log.
3. Reprendre les 2 repros de `bench/repros/` (non reproduits en iso) avec `faulthandler` actif : si
   l'un crashe, on a enfin la pile.

**Fin quand** : tuer le worker par un `os.abort()` de test produit une pile dans le log et un code
typé côté superviseur ; `bench/repros/README.md` mis à jour ; suite verte.

---

### R3 · `-P` sur les sous-process (module planté) — S · [H]+[B]

**Constat ✔ (vérifié 2027-01-02)** : un `json.py` planté dans le répertoire de travail **s'exécute**
dans la configuration par défaut (`sys.path[0]` = répertoire du script/cwd). Les benches de cette
session tournent avec `python -I` (isolé) et ignorent le module planté ✔. Les workers du serveur,
en revanche, sont spawnés **sans aucun flag** (`server.py:1532`, `Popen([sys.executable, "-m",
"ugen300.server", "--worker", …])`, idem process STT L1646).

**Quelle option** (mesuré, Python 3.12) :

| Flag | Répertoire du script dans `sys.path` | `PYTHONPATH` | Verdict |
|---|---|---|---|
| *(aucun — aujourd'hui)* | **oui** → module planté exécuté | conservé | vulnérable |
| `-I` (isolé) | non | conservé *dans cette mesure*, mais **documenté comme ignoré** par Python ; ne pas s'y fier | à éviter pour les workers |
| `-P` (safe path) | **non** (le planté est ignoré ✔) | **conservé** | **à utiliser** |

**Étapes** :
1. Ajouter `-P` à tous les `subprocess.Popen([sys.executable, …])` qui lancent `ugen300.server`
   (`server.py:1532`, L1646), `ugen300.vision_shard`, et les drivers de bench qui spawnent un serveur.
   `ugen300` est importé via `PYTHONPATH` (`server.py:1514`), que `-P` conserve.
2. Vérifier que `-m ugen300.server` démarre et sert à l'identique (mock puis métal), et que
   `scripts/linux/*.sh` sur la box (B) n'est pas affecté.

**Fin quand** : les workers démarrent avec `-P` ; un `json.py` planté dans le cwd n'est plus importé
par un worker ; `tests/test_ugen300_linux.py` et la suite restent verts.

**Piège** : `-P` ne protège que le **path** ; il ne neutralise pas les variables d'environnement
(`PYTHONSTARTUP`, etc.) — ne pas le vendre comme un sandbox, seulement comme l'élimination d'une
classe d'erreur silencieuse.

---

### Forum · 3 demandes à poser (suite du rapport en attente de modération)

À ajouter en commentaire du post `arnaud_boyer` une fois approuvé — **sur ton go explicite** 🔒
(publication externe) :

1. **HRT-15167** : quels formats de sortie ne sont **pas** passés directement au HW (donc pour lesquels
   le `memcpy` de `run_async` pourrait être évité) ? Aujourd'hui seul `HAILO_NMS_WITH_BYTE_MASK` est
   épargné (`infer_model_api.cpp:60-81`).
2. **`set_model()` sur USB** : supporté sans respawn ? Comportement attendu du `release()` interne
   sur lien USB (règle « jamais de destructeurs sur USB »).
3. **Ordre d'import DLL Windows** (`onnxruntime` avant `hailo_platform`) : est-ce documenté, et y
   a-t-il un correctif prévu côté `hailo_platform` ?

---

## 4. Voies fermées par ces mesures — ne pas y perdre de temps

| Voie | Verdict | Source |
|---|---|---|
| Libérer le GIL pour **accélérer l'abort** | ✗ pénalité GIL 0,1 ms ; les 201 ms sont firmware/USB | `abort_latency_decomposed.json` |
| Libérer le GIL pour **augmenter le tok/s** | ✗ décodage device-bound, hôte 0,4-1,1 % | `llm_decode_profile.json` |
| `dma_map` / tampons DMA hôte pour supprimer le `memcpy` de sortie | ✗ `TODO: HRT-15167`, condition non documentée | `infer_model_api.cpp:296-345` |
| Gagner sur le décodage JPEG en donnant une vue à PIL | ✗ 54,4 vs 54,9 ms | §2.3 |
| `write()` comme préfill incrémental | ✗ fermé par N4 | `n4_write_prefill.json` |

---

## 5. Commandes de vérification

```powershell
# Suite (sans matériel)
$env:MOCKUGEN = "1"; .venv\Scripts\python.exe -m unittest discover -s tests; Remove-Item Env:MOCKUGEN

# Les benches de ce plan (chacun ecrit son JSON dans bench/results/)
.venv\Scripts\python.exe -I bench/bench_gil_genai.py                      # gil_genai.json          (G1/G3)
.venv\Scripts\python.exe -I bench/bench_abort_latency_decomposed.py       # abort_latency_decomposed.json (reference)
.venv\Scripts\python.exe -I bench/bench_ipc_arena_edges.py                # ipc_arena_edges.json    (Z1)
.venv\Scripts\python.exe -I bench/bench_kv_deferred_build.py              # regression KV          (G1/G3)
.venv\Scripts\python.exe -I bench/bench_llm_decode_profile.py             # 99,4 ms p50 doit tenir (G1)

# Rebuild du binding (G3 + G1 en un seul passage) : docs/HAILORT-5.5.0-UPGRADE.md, section Windows
# toolset MSVC 14.29 + pybind11 2.13, validation en venv distinct AVANT le .venv
```

Convention : `model`, `status`, `host`, `hailo_rt`, `n` derrière chaque moyenne.
