# Audit approfondi du binding `pyhailort` 5.5.0 (C++ & Python)

> **Périmètre** : sources C++ `hailort/libhailort/bindings/python/src/*.{cpp,hpp}`, wrapper Python `platform/hailo_platform/pyhailort/pyhailort.py`, en-têtes SDK `C:\Program Files\HailoRT\include\hailo\*.hpp` (HailoRT 5.5.0, Windows MSVC 14.29 / Linux) et frontière d'appel `ugen300/*.py` ↔ `pyhailort`.
> **Structure du document** :
> - **Phase 1 (sections 0 à 4)** : audit initial et résultats mesurés des **Lots A + B + C** (déjà implémentés, compilés et validés sur métal dans `2d10a68`).
> - **Phase 2 (sections 5 à 9)** : **audit complémentaire approfondi** recensant toutes les pistes restantes de performance (vrai zéro-copie DMA `HRT-15167`, pipeline C++ `run_pipeline`, SIMD AVX2 / LUT-256, `save_context` zéro-copie, streaming `nogil`), de sécurité mémoire/bornes et d'APIs C++ 5.5.0 non exposées (**Lots D, E, F, G**).
> - **Phase 3 (section 10)** : **exécution des Lots D, E, F, G sur métal** (2027-01-01 nuit) — ce qui a été implémenté, ce qui a été mesuré, et les verdicts (plusieurs hypothèses de la Phase 2 sont **infirmées par la mesure**).

---

> **Statut 2027-01-01 soir : LOTS A + B + C IMPLÉMENTÉS, COMPILÉS (MSVC 14.29, `450 482` o, `sha256=cce54c44409ecf15af562de6f58cd9d2dbafe70673a6ea4bac48401a74f5a6ac`) ET VALIDÉS SUR MÉTAL (`_dl/wheeltest` 5/5 + `.venv`).**
>
> **Statut 2027-01-02 : LOTS D + E + F + G EXÉCUTÉS SUR MÉTAL — wheel final `476 181` o, `sha256=6c7e694d870f6577d1f97d4c899462b741805f8a7f28a753910de78a80aa38d0`, validé 10/10 (`_dl/wheeltest` + `.venv`), 149 tests OK, verdicts en section 10 (P6 / P12 / L4 non implémentés, raison mesurée ; L5 lié et mesuré ; L7 lié mais rejeté par le firmware).**
>
> | Vérification | Avant | Après | Verdict |
> |---|---|---|---|
> | `query_performance_stats(50)` liberté GIL | `20,7 %` (68,5 ms) | **`103,0 %`** (62,8 ms) | **P4 OK** (plus de gel `/v1/telemetry`) |
> | `scrfd_10g` (9 sorties) `async8` | `195,3 fps` (5,12 ms) | **`214,0 fps`** (4,67 ms) | **+9,6 %** (pool DMA **P1**) |
> | `scrfd_10g` `sync` | `54,1 fps` (18,47 ms) | **`55,0 fps`** (18,17 ms) | **+1,6 %** (`run_sync` **P2**) |
> | `yolov8s_pose` `sync` | `48,7 fps` (20,54 ms) | **`48,9 fps`** (20,46 ms) | neutre (device-bound) |
> | Callback Python levant `TypeError` | abort natif `0xC0000409` | traceback Python, `job.wait()` OK | **R1 OK** (`R1_bad_callback_survived: true`) |
> | `set_buffer` tableau non contigu | UB en C++ | exception propre | **R3 OK** |
> | `raw_llm.clear_context()` après `.release()` | segfault `0xC0000005` | `HailoRTStatusException: 6` | **R4 OK** |
> | `VLM.generate_from_embeddings` & `read_all(timeout_ms=600000)` | absent / arg requis | liés et exposés | **L1 / L3 OK** |

---

## 0. État actuel (acquis dans le wheel reconstruit)

Le wheel `hailort-5.5.0-cp312-cp312-win_amd64.whl` (`a069268`, validé 5/5 dans `_dl/wheeltest` et `.venv`) inclut déjà :

- **N2** : `LLMGeneratorCompletion::abort()` exposé (~200 ms, sans respawn).
- **G3** : `LLMWrapper::load_context(py::buffer)` et `VLMWrapper::load_context(py::buffer)` sans `list(blob)` (`load` LLM `923 → 298–312 ms`, `load` VLM `236 ms` avec `0,0 Mo` de pic `tracemalloc`).
- **G1** : GIL libéré sur `create`, `clear_context`, `save_context`, `load_context`, `generate()` (LLM + VLM) et `Speech2Text::generate_all_{text,segments}`.
- **Zéro double-copie `save_context`** : `py::bytes` construit directement depuis `BufferPtr` hors `nogil` (`save` LLM `720 → 304–332 ms`, `save` VLM `262 ms`, pic RAM `1×` blob).

**Tout ce qui suit concerne les chantiers encore ouverts dans `pyhailort`.**

---

## 1. Performance & vitesse — goulots majeurs restants

### P1 · Allocation/libération OS de buffers DMA à CHAQUE frame dans `run_async()` — **Impact ÉLEVÉ**
- **Fichier** : `src/infer_model_api.cpp:304-337`
- **Constat** : même lorsque le code Python (`VisionEngine`, `NpuEmbedder`, `NpuReranker`) pré-alloue un anneau de `Bindings` et de tableaux NumPy pour éviter toute allocation par frame, `ConfiguredInferModelWrapper::run_async()` exécute **à chaque appel et pour chaque tenseur de sortie** :
  ```cpp
  auto aligned_buffer = Buffer::create_shared(buffer->size(), BufferStorageParams::create_dma());
  ...
  stream->set_buffer(MemoryView(buf->data(), buf->size()));
  ```
  Puis à la fin du callback : `std::memcpy(...)` et destruction du `BufferPtr` (`VirtualFree` / `munmap`).
- **Coût** :
  - Sur `yolov8s_pose` / `scrfd_10g` (9 sorties/frame à 100–600 fps) : **900 à 5 400 paires de syscalls OS `VirtualAlloc`/`VirtualFree` (ou `mmap`/`munmap`) + défauts de page par seconde**.
  - Sur `spanf_x4` (2048×2048×3 = 12 Mo) ou `paddle_ocr` : allocation/libération + zero-fill OS de plusieurs Mo à chaque frame.
  - En plus, `std::vector<void*>` et `std::vector<BufferPtr>` sont alloués sur le tas et copiés dans la closure `std::function` à chaque frame.
- **Solution (100 % compatible avec `HRT-15167`, transparente pour Python)** :
  - Ajouter un **pool de buffers DMA** dans `ConfiguredInferModelWrapper` (ex. `std::unordered_map<size_t, std::vector<BufferPtr>>` protégé par un petit mutex, ou un pool indexé par slot de sortie).
  - `run_async()` dépile un `BufferPtr` déjà mappé (O(1), 0 syscall, pages chaudes en cache L2/L3) ; le callback le rend au pool juste après le `std::memcpy` (ou en cas d'erreur).
  - Libération du pool dans le destructeur de `ConfiguredInferModelWrapper` (après `shutdown()`).

### P2 · `ConfiguredInferModel.run()` détourne le chemin synchrone par `run_async()` — **Impact ÉLEVÉ**
- **Fichiers** : `pyhailort.py:3087-3156`, `src/infer_model_api.cpp:238-243`
- **Constat** : la méthode C++ `ConfiguredInferModelWrapper::run()` existe et est liée, **mais `pyhailort.py:3087` ne l'appelle jamais** :
  ```python
  def run(self, bindings, timeout):
      with ExceptionWrapper():
          job = self.run_async(bindings)
          job.wait(timeout)
  ```
  Chaque appel synchrone (`VisionEngine.infer`, `NpuEmbedder.embed_one`, `NpuReranker.score`, `HybridWhisperTranscriber`, `HybridTurboEncoder`, `MultimodalSearch`) paie ainsi :
  1. Allocation Python d'une liste `buffers` + appels `b.input(name).get_buffer()` / `b.output(name).get_buffer(None)` × N.
  2. Création d'une closure Python `callback_wrapper(error_code)` même quand `callback is None`.
  3. Syscall OS `Event::create_shared()` (`CreateEvent` / `eventfd`).
  4. Allocation/libération DMA par sortie (P1).
  5. Réveil de `m_callbacks_thread` + mutex + `condition_variable` + **reprise du GIL** dans le thread callback uniquement pour exécuter `buffers.clear()` et signaler `is_callback_done`.
  6. Deux `wait()` OS séquentiels dans `AsyncInferJobWrapper::wait()`.
- **Solution** :
  - **Voie A (court terme, `run_async` sans callback)** : quand `callback is None` dans `pyhailort.py`, passer un callback C++ vide (`nullptr` / `std::optional<AsyncInferCallBack>`) → **aucun réveil de `m_callbacks_thread`, aucun rebond GIL, aucun `Event`**.
  - **Voie B (fast-path synchrone dédié)** : implémenter `ConfiguredInferModelWrapper::run_sync()` utilisant le pool DMA (P1) + `m_configured_infer_model.run(...)` + `std::memcpy` directement sur le thread appelant sous `gil_scoped_release`, sans `Event` ni thread callback.

### P3 · Syscall `Event::create_shared()` par job dans `run_async()` — **Impact MOYEN**
- **Fichier** : `src/infer_model_api.cpp:251-253`
- **Constat** : un handle OS (`Event::create_shared`) est créé puis détruit à chaque `run_async()`, même quand un simple `std::mutex` + `std::condition_variable` + `bool` (ou un pool de petits structs partagés) suffit, ou mieux : rien du tout quand `callback` est absent (P2).

### P4 · Appels bloquants qui tiennent encore le GIL — **Impact MOYEN à ÉLEVÉ selon usage**

| Fichier | Méthode(s) | Durée bloquée | Impact |
|---|---|---|---|
| `device_api.cpp:265` | `query_performance_stats(sampling_period_ms)` | **50–100 ms** par appel | Gèle tous les threads Python du worker à chaque `/v1/telemetry` ! |
| `device_api.cpp` (tout le fichier) | `get_chip_temperature`, `power_measurement`, `identify`, `reset`, `scan`, `create`, `test_chip_memories` | 1–500 ms | **0 `gil_scoped_release`** dans tout `device_api.cpp`. |
| `vdevice_api.hpp:138-151` | `VDevice::create`, `VDevice::configure` | 100 ms – plusieurs s | Gèle l'interpréteur à l'ouverture / chargement HEF vstreams. |
| `llm_api.cpp:32, 43` | `LLMGeneratorCompletion::read_all()`, `abort()` | `read_all`: **10–60 s**, `abort`: **~200 ms** | `generate_all()` gèle l'interpréteur pendant toute la réponse ; `abort()` gèle ~200 ms. *(Note : laisser `read()` inchangé sauf test de concurrence explicite avec `abort()`.)* |
| `speech2text_api.cpp:14` | `Speech2TextWrapper::create()` | plusieurs s (upload HEF) | Gèle l'interpréteur au chargement Whisper. |
| `vstream_api.cpp:24, 150` | `InputVStream::send/flush`, `OutputVStream::recv` | durée USB/NPU | Bloque les threads pendant l'inférence VStreams (`NmsVStreamEngine`). |
| `quantization_api.cpp` | `quantize_input_buffer`, `dequantize_output_buffer*` | 1–10 ms sur gros tenseurs | Bloque le GIL pendant le calcul CPU C++. |

---

## 2. Robustesse & sécurité mémoire — bugs réels dans `pyhailort`

### R1 · Exception Python dans `execute_callbacks()` → `std::terminate()` (`0xC0000409` / `SIGABRT`) — **CRITIQUE**
- **Fichier** : `src/infer_model_api.cpp:381-411`
- **Constat** : `execute_callbacks()` tourne dans un `std::thread` sans aucun bloc `try/catch` autour de `cb(status.status)`. Toute exception Python levée dans un callback utilisateur (ex. le `TypeError` sur `on_done(ci)` qui a causé les crashs `0xC0000409` / `rc -6` sur `minilm` et `ms_marco_reranker`) sort du `std::thread` → **`std::terminate()` → mort native sans traceback Python**, et empêche `is_callback_done->signal()` de s'exécuter.
- **Correctif** :
  ```cpp
  try {
      cb(status.status);
  } catch (py::error_already_set &e) {
      py::gil_scoped_acquire gil;
      e.restore();
      PyErr_WriteUnraisable(nullptr);
  } catch (const std::exception &e) {
      std::cerr << "[pyhailort] async callback exception: " << e.what() << std::endl;
  }
  ```
  Et signaler `is_callback_done->signal()` dans un garde RAII (`finally`) pour que `job.wait()` ne bloque jamais jusqu'au timeout.

### R2 · Data race sur `m_callbacks_thread` et use-after-move dans `ConfiguredInferModelWrapper` — **CRITIQUE**
- **Fichiers** : `src/infer_model_api.cpp:259-262`, `src/infer_model_api.hpp:83-94`
- **Constat** :
  1. `if (!m_callbacks_thread) { m_callbacks_thread = std::make_shared<std::thread>(...); }` est appelé sous `gil_scoped_release` **sans mutex** : deux threads appelant `run_async()` simultanément peuvent créer deux threads ou corrompre le `shared_ptr`.
  2. Le move-constructor `ConfiguredInferModelWrapper(ConfiguredInferModelWrapper &&other)` transfère `m_callbacks_thread`, mais le thread a capturé l'ancien pointeur `this` (qui accède à `m_is_alive` et `m_callbacks_queue`).
- **Correctif** : protéger la création du thread par `m_callbacks_queue->mutex` (ou `std::call_once`), et déplacer `m_is_alive` à l'intérieur de `CallbacksQueue` (`std::shared_ptr<CallbacksQueue>`) afin que le thread ne dépende plus jamais de `this`.

### R3 · Absence de vérification de contiguïté C (`c_style`) et de bornes → corruption silencieuse / UB — **ÉLEVÉ**
- **Endroits concernés** :
  1. `src/vlm_api.cpp:17-24` (`arrays_to_memory_views`) : `arr.mutable_data()` + `arr.nbytes()` sans vérifier `arr.flags() & py::array::c_style`. Une frame slicée/inversée (`img[:, :, ::-1]` ou crop) est lue linéairement en mémoire → image corrompue ou lecture hors-bornes.
  2. `src/speech2text_api.cpp:36-41` (`generate_all_text` / `generate_all_segments`) : le commentaire dit `// Ensure the data is contiguous`, mais le code teste uniquement `py::array_t<float32_t>::check_(audio_data)` **sans `py::array::c_style`**.
  3. `src/infer_model_api.cpp:225-230` (`set_buffer`) : pas de check `c_style` en C++ (uniquement en Python dans `pyhailort.py`) ni de check `writeable` sur les sorties.
  4. `src/llm_api.cpp` & `src/vlm_api.cpp` (`load_context`) : vérifier `info.ndim == 0 || (info.ndim == 1 && info.strides[0] == info.itemsize)` pour rejeter un `memoryview[::2]` non contigu.
  5. `src/quantization_api.cpp` : aucune vérification de contiguïté ni de `shape_size <= buffer.size()`.
  6. `src/device_api.cpp:113-128` (`write_memory` / `i2c_write`) : aucune vérification que `length <= data_str.size()` (lecture hors-bornes si `length` dépasse la taille du buffer).

### R4 · Déréférencement nul après `.release()` → `0xC0000005` ACCESS_VIOLATION — **ÉLEVÉ**
- **Fichiers** : `src/llm_api.cpp`, `src/vlm_api.cpp`, `src/speech2text_api.cpp`
- **Constat** : `release()` appelle `m_llm.reset()` / `m_vlm.reset()` / `m_speech2text.reset()` / `m_completion.reset()`, mais **aucune méthode** (`read`, `abort`, `generate`, `save_context`, `load_context`, `clear_context`, etc.) ne vérifie que le pointeur est non nul avant de le déréférencer. Tout appel après `release()` ou sortie de `with` provoque un segfault natif au lieu d'une exception Python propre.
- **Correctif** : macro `VALIDATE_NOT_NULL(m_llm, HAILO_INVALID_OPERATION)` en entrée de chaque méthode publique.

### R5 · `DeviceWrapper::set_notification_callback()` invoque Python sans le GIL — **ÉLEVÉ**
- **Fichier** : `src/device_api.cpp:323-333`
- **Constat** : le lambda C++ enregistré auprès de `libhailort` capture `callback` et `py::object op`, puis appelle `callback((uintptr_t)(&device), notification, op)` depuis un thread interne `libhailort` **sans `py::gil_scoped_acquire`** (et sans `try/catch`). De plus, la destruction du `py::object op` à la suppression du callback se fait potentiellement sans le GIL.
- **Correctif** : acquérir le GIL dans le callback (`py::gil_scoped_acquire`) + `try/catch (py::error_already_set)` + wrapper `py::object` libéré sous GIL.

### R6 · `OutputVStream::recv()` libère le tableau avec `delete` au lieu de `delete[]` — **MOYEN**
- **Fichier** : `src/vstream_api.cpp:162`
- **Constat** : `py::capsule(unmanaged_addr, [](void *p) { delete reinterpret_cast<uint8_t*>(p); })` — `Buffer::create` alloue un tampon tableau (`new uint8_t[]` ou allocateur `Buffer`), donc `delete` scalaire est un mismatch C++ (UB). Utiliser `delete[]` (ou mieux : capturer un `std::shared_ptr<Buffer>` dans la capsule pour déléguer la libération au destructeur officiel de `hailort::Buffer` !).

---

## 3. Logique & opportunités d'API SDK non exposées

### L1 · `VLM::generate_from_embeddings(...)` absent du binding Python — **Opportunité forte**
- **En-tête SDK** : `C:\Program Files\HailoRT\include\hailo\genai\vlm\vlm.hpp:136-163, 397-402`
- **Constat** : le SDK C++ 5.5.0 expose déjà `VLM::generate_from_embeddings(params, messages_json_strings, image_embeddings, video_embeddings)` et `VLMGenerator::generate_from_embeddings(...)` (embeddings `uint16` quantifiés dans le format d'entrée LLM). Cette API n'est pas liée dans `vlm_api.cpp`.
- **Intérêt** : permettrait à terme de cacher/réinjecter des embeddings image pré-calculés sur plusieurs requêtes ou pipelines hybrides sans ré-encoder l'image.

### L2 · Double timeout dans `AsyncInferJobWrapper::wait()` (`TODO` Hailo)
- **Fichier** : `src/infer_model_api.cpp:415-421`
- **Constat** :
  ```cpp
  // TODO: currently waiting for 2 TIMEOUT (worst case). Fix it
  auto status = m_job.wait(timeout);
  VALIDATE_STATUS(status);
  status = m_is_callback_done->wait(timeout);
  ```
  Calculer `deadline = steady_clock::now() + timeout` et passer `remaining` à `m_is_callback_done->wait(...)` garantit un budget temps exact.

### L3 · Incohérences mineures dans `pyhailort.py`
- `LLMGeneratorCompletion.read_all(self, timeout_ms)` (`pyhailort.py:4136`) : la docstring indique `(int, optional)`, le C++ a `DEFAULT_READ_ALL_TIMEOUT = 10 min`, mais la signature Python rend `timeout_ms` obligatoire (`timeout_ms=600000` par défaut corrigerait la signature).
- `ConfiguredInferModelWrapper::finalize_cache()` (`infer_model_api.cpp:376`) est un no-op vide.
- `pyhailort.py:3100` (`ConfiguredInferModel.run`) laisse `ConfiguredInferModelWrapper::run` C++ inutilisé (voir P2).

---

## 4. Feuille de route proposée (3 lots incrémentaux)

| Lot | Contenu | Risque ABI | Gain / bénéfice attendu | Validation |
|---|---|---|---|---|
| **Lot A — Robustesse & GIL** | **R1** (`try/catch` dans `execute_callbacks`), **R2** (mutex + `m_is_alive` dans `CallbacksQueue`), **R3** (checks `c_style` + `strides` + `length`), **R4** (`VALIDATE_NOT_NULL` post-`release`), **R5** (GIL notification), **R6** (capsule `BufferPtr`), **P4** (`gil_scoped_release` sur `device_api.cpp`, `read_all`, `abort`, `Speech2Text::create`, `VDevice::create/configure`), **L2** (budget `wait`) | **Très faible** (aucun changement de signature ABI) | Élimine définitivement la famille `0xC0000409` sur callbacks Python, supprime les gels GIL de `/v1/telemetry` (50–100 ms) et `generate_all()` | `validate_rebuilt_wheel.py` + `bench_gil_genai.py` + test unitaire callback levant `TypeError` (doit survivre sans abort !) + test `telemetry` concurrent |
| **Lot B — Fast-path `InferModel` (DMA pool + `run_sync`)** | **P1** (pool de buffers DMA dans `ConfiguredInferModelWrapper`), **P2** (`run_sync` sans `Event` ni `m_callbacks_thread` ni rebond GIL, + `run_async` sans callback), **P3** (suppression `Event` quand `callback=None`) | **Faible** (interne au wrapper) | Réduction directe de la latence et de la charge CPU/OS sur **toute** la vision (`detect`/`pose`/`face`/`ocr`/`upscale`), `NpuEmbedder`, `NpuReranker` et STT hybride | Bench avant/après : `bench_vision.py` (`yolov8s_pose`, `scrfd_10g`, `yolov8n`), `bench_rerank_async.py`, `bench_upscale_http.py`, `NpuEmbedder` |
| **Lot C — Extension API VLM** | **L1** (lier `VLM::generate_from_embeddings`), **L3** (`read_all(timeout_ms=600000)`) | **Faible** (ajout pur) | Ouvre l'injection directe d'embeddings image/vidéo sur les VLMs compatibles | Sonde dédiée sur `Qwen2-VL-2B-Instruct.hef` / `Qwen3-VL` |

> **Règle de build Windows** : toujours compiler avec **MSVC 14.29.30133** + `pybind11==2.13.6` (`build_wheel.bat`), valider dans `_dl/wheeltest` avec `bench/validate_rebuilt_wheel.py` **avant** d'installer dans `.venv`.

---

# Phase 2 — Audit complémentaire post-Lots A/B/C

> **Contexte** : après livraison des Lots A, B et C (`2d10a68`), une seconde passe ligne par ligne sur l'intégralité des sources C++ (`src/*.{hpp,cpp}`), du wrapper `pyhailort.py`, des en-têtes publics `C:\Program Files\HailoRT\include\hailo\{infer_model,buffer,dma_mapped_buffer,vdevice,quantization,transform}.hpp`, `genai/{llm,vlm,speech2text}/*.hpp` et des boucles chaudes `ugen300/{vision,embeddings,rerank,llm}.py` met en évidence **19 leviers supplémentaires** (`P5–P12`, `R7–R11`, `L4–L7`).

## 5. Anatomie des coûts encore présents sur le chemin chaud

Malgré `DmaBufferPool` (**P1**) et le fast-path synchrone (**P2/P3**), une inférence `VisionEngine` / `NpuEmbedder` / `NpuReranker` paie encore aujourd'hui :

1. **Copies mémoire hôte évitables (jusqu'à 3 copies par frame)** :
   - Entrée : `np.copyto(in_buf, frame)` vers un tampon `np.zeros` alloué par `malloc` (non aligné `4096` octets → rebond interne H2D dans `libhailort`).
   - Sortie dans `pyhailort` : `m_should_reallocate_output_buffers == true` force l'acquisition d'un tampon `DmaBufferPool`, `N_out` appels `stream->set_buffer(...)` par frame, puis un **`std::memcpy(user_buf, dma_buf, size)` complet** (ex. **12,6 Mo/frame** sur `spanf_x4`, 9 tenseurs sur `scrfd_10g` / `yolov8s_pose`, `265 000` logits × `N` boîtes sur `paddle_ocr`).
   - Sortie dans `ugen300/vision.py:286, 337` : `{nm: buf.copy() ...}` ajoute encore une copie NumPy complète.
2. **Traversées Python ↔ C++ par item dans les batchs asynchrones** :
   - Dans `VisionEngine.infer_batch_async` (`ugen300/vision.py:310-340`), `NpuEmbedder.embed_async` et `NpuReranker.rank_async`, un lot de `N` items exécute en Python `N × (wait_for_async_ready + itération buffers + run_async + Event::create_shared + AsyncInferJob.wait)`, soit **4 à 6 traversées `pybind11` + 1 handle d'événement OS + plusieurs rebonds GIL par item**.
3. **Quantification / déquantification multi-passes sur CPU** :
   - En Python (`ugen300/rerank.py:194-201`, `ugen300/embeddings.py`), quantifier un tenseur `(1, 512, 384)` (`786 Ko`) effectue **6 à 7 passes mémoire** et **~980 Ko d'allocations temporaires par document**.
   - En C++ (`hailo/quantization.hpp:35-44, 156-271`), les templates `hailort::Quantization` compilés dans `_pyhailort` sont **purement scalaires** (division flottante `/ qp_scale` par élément, `_mm_round_ss` scalaire, `fesetround`, absence de `__restrict`).

---

## 6. Performance, zéro-copie & vectorisation C++ (`P5` à `P12`)

### P5 · Vrai zéro-copie DMA d'entrée/sortie (`create_dma_array`) — Résolution à la racine de `HRT-15167` — **Impact TRÈS ÉLEVÉ**
- **Références** :
  - `C:\Program Files\HailoRT\include\hailo\infer_model.hpp:89-100` (contrat `InferStream::set_buffer(MemoryView)`),
  - `C:\Program Files\HailoRT\include\hailo\buffer.hpp:39` (`BufferStorageParams::create_dma()`),
  - `src/infer_model_api.cpp:39-44, 152, 234, 267-363` (`m_should_reallocate_output_buffers`, `m_dma_pool`, `std::memcpy`),
  - `ugen300/vision.py:249-255`, `ugen300/embeddings.py:224-247`, `ugen300/rerank.py:165-190`.
- **Cause racine révélée par l'en-tête SDK (`infer_model.hpp:94-100`)** :
  > *"For best performance and to avoid memory copies, buffers should be aligned to the system PAGE_SIZE. On output streams, the actual buffer allocated size must be aligned to PAGE_SIZE as well - otherwise some memory corruption might occur at the end of the last page (for example, if output's frame_size is 4000 bytes, the buffer allocated size must be at least 4096 bytes, which can be achieved by allocating 4096 bytes using `mmap` on Linux or `VirtualAlloc` on Windows)."*
  Un `np.empty()` standard utilise `malloc` (ni aligné sur `4096`, ni paddé à un multiple de `4096` en fin de buffer) : c'est la **seule** raison d'être du workaround `HRT-15167` dans `pyhailort` !
- **Solution** :
  1. Exposer `_pyhailort.create_dma_array(shape, dtype)` (ainsi qu'un helper `ConfiguredInferModel.create_dma_bindings()`) allouant `aligned_bytes = std::max<size_t>(4096, (nbytes + 4095) & ~size_t(4095))` via `Buffer::create_shared(aligned_bytes, BufferStorageParams::create_dma())` (`VirtualAlloc` sous Windows, `mmap`/page-aligned sous Linux) et retournant un `py::array` zéro-copie adossé à une `py::capsule` nommée `"hailort_dma_page_aligned"` retenant le `BufferPtr`.
  2. Dans `ConfiguredInferModelBindingsInferStreamWrapper::set_buffer(py::array)`, détecter cette capsule (adresse `% 4096 == 0` et capacité physique paddée `4096`) et positionner `m_is_user_dma_aligned = true`.
  3. Dans `run()`, `run_batch()` et `run_async()`, lorsque toutes les sorties du `Bindings` ont `m_is_user_dma_aligned == true` : **0 `m_dma_pool->acquire()`, 0 re-binding `stream->set_buffer`, 0 `std::memcpy`**.
  4. Rétrocompatibilité totale : tout tableau NumPy ordinaire (`np.empty`) continue de passer automatiquement par `DmaBufferPool` (**P1**).
- **Cibles prioritaires** : `spanf_x4` (économise `12,6 Mo` de `memcpy` par tuile), `depth_anything_v2`, `paddle_ocr`, `scrfd_10g` (9 sorties), `yolov8s_pose` (9 sorties), `NpuEmbedder._pool`, `NpuReranker._pool`.

### P6 · Pipeline asynchrone à fenêtre glissante 100 % C++ (`run_pipeline`) — **Impact ÉLEVÉ**
- **Références** : `ugen300/vision.py:310-340`, `ugen300/embeddings.py`, `ugen300/rerank.py`, `pyhailort.py:3065-3156`, `src/infer_model_api.cpp:218-374`.
- **Constat** : pour `N` items (ex. 25 boîtes `PaddleOCR`, 64 chunks `MiniLM`, 32 documents `MS-MARCO`), la boucle de fenêtre glissante tourne en Python et paie `N` fois l'ordonnancement `pybind11`, `ExceptionWrapper`, `timedelta`, `Event::create_shared()` et `AsyncInferJob`.
- **Solution** :
  - Ajouter `ConfiguredInferModelWrapper::run_pipeline(bindings_ring, batch_inputs, batch_outputs, depth, timeout_ms)` en C++.
  - **Un seul `py::gil_scoped_release`** pour tout le batch de `N` items.
  - Fenêtre glissante C++ (`wait_for_async_ready` + `m_configured_infer_model.run_async`) synchronisée par **un unique `std::mutex` + `std::condition_variable` + compteur en vol** pour l'ensemble du lot (**0 syscall `CreateEvent`/`eventfd`, 0 objet `AsyncInferJob`, 0 closure Python, 0 reprise du GIL entre deux frames**).
  - En cas d'erreur sur un item, arrêt propre après drain des jobs déjà soumis en vol (évitant toute corruption DMA des slots).

### P7 · Primitives C++ SIMD AVX2 & LUT-256 pour `quantize` / `dequantize` (`nogil`, zéro allocation) — **Impact ÉLEVÉ sur CPU hôte**
- **Références** : `C:\Program Files\HailoRT\include\hailo\quantization.hpp:35-44, 97-170, 267-271`, `src/quantization_api.cpp`, `ugen300/rerank.py:194-201`, `ugen300/embeddings.py`, `ugen300/vision.py`.
- **Constat** :
  1. `ugen300` effectue 6–7 passes NumPy + 2 allocations temporaires par appel sur `rerank` / `embeddings` (`786 Ko` float32 → `196 Ko` uint8) et 2 allocations sur `vision.dequantize`.
  2. `hailort::Quantization` dans `quantization.hpp` est scalaire et divise par `qp_scale` à chaque élément au lieu de multiplier par `inv_scale = 1.0f / qp_scale` en FMA vectorisé.
- **Solution** : exposer dans `_pyhailort` (avec fallback scalaire portable hors `x86_64` AVX2) :
  - `quantize_f32_to_u8(src_f32, dst_u8, inv_scale, zp)` (et variante `u16`) : boucle AVX2 `_mm256_fmadd_ps(x, inv_s, zp)` → `_mm256_round_ps(..., _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)` → `_mm256_cvtps_epi32` → `_mm256_packus_epi32` → `_mm256_packus_epi16` (saturation matérielle `[0, 255]` gratuite, **32 éléments par itération, 1 seule passe mémoire L1/L2, 0 allocation, `nogil`**).
  - `dequantize_u8_to_f32(src_u8, dst_f32, scale, zp)` : soit **AVX2** (`_mm256_cvtepu8_epi32` + `_mm256_cvtepi32_ps` + `_mm256_fmadd_ps(v, scale, -zp * scale)`), soit **table `float lut[256]` (1 Kio résident en cache L1d)** calculée en 256 opérations quel que soit le volume (idéal pour les `265 000` logits/crop de `PaddleOCR` ou les 9 sorties de `yolov8s_pose` / `scrfd_10g`).

### P8 · Zéro-copie complet sur `LLM/VLM::save_context_buffer()` (suppression de la copie `BufferPtr -> py::bytes`) — **Impact MOYEN à ÉLEVÉ (RAM & latence snapshot)**
- **Références** : `src/llm_api.cpp:200-215`, `src/vlm_api.cpp:187-200`, `ugen300/llm.py:240-310`.
- **Constat** : notre patch Lot 3 a supprimé la copie intermédiaire `std::vector<uint8_t>`, mais `py::bytes(reinterpret_cast<const char*>(buffer->data()), buffer->size())` alloue encore un objet `bytes` Python de **50 à 180 Mo** et exécute un `memcpy` complet tant que `BufferPtr` est vivant (**pic RAM = `2×` la taille du snapshot**, soit ~360 Mo sur `Qwen2-VL-2B` / ~260 Mo sur `Qwen3-4B`).
- **Solution** :
  - Exposer `save_context_buffer()` retournant un `py::array_t<uint8_t>` 1-D en **lecture seule** (`PyARRAY_ARRAY_WRITEABLE` désactivé) pointant directement sur `buffer->data()` et maintenant `BufferPtr` en vie via une `py::capsule` (**0 octet copié, pic RAM divisé par 2 : `2× → 1×`**).
  - Comme `load_context(py::buffer)` (**G3**) accepte déjà tout objet implémentant le buffer protocol 1-D contigu (`bytes`, `memoryview`, `ndarray`), `KVCacheStore` (en RAM comme lors de la compression disque `.kvz`) peut consommer ce buffer directement sans jamais matérialiser de `py::bytes`.

### P9 · Micro-surcoûts par frame dans `ConfiguredInferModel` (copie C++ de `Bindings` par valeur & boucles Python `run_async`) — **Impact MOYEN**
- **Références** :
  1. `src/infer_model_api.cpp:255` : `void ConfiguredInferModelWrapper::run(ConfiguredInferModelBindingsWrapper bindings, ...)` reçoit `bindings` **par valeur**, copiant à chaque frame synchrone `m_bindings`, deux `std::unordered_map<std::string, StreamWrapperPtr>` et `std::vector<std::string> m_output_names` ! Or l'API SDK `m_configured_infer_model.run(const Bindings &, timeout)` (`infer_model.hpp:291`) prend `const Bindings &` (lorsque **P5** est actif et qu'aucun `set_buffer` de rebond n'est requis) ou `Bindings &`. Passer `ConfiguredInferModelBindingsWrapper &bindings` par référence supprime toutes ces allocations/copies de conteneurs C++.
  2. `pyhailort.py:3134-3149` : à chaque appel à `run_async()`, Python exécute `for b in bindings: for name in self._input_names: b.input(name).get_buffer(); for name in self._output_names: b.output(name).get_buffer(None)` (**10 à 20 lookups dict + appels Python par frame** sur un modèle à 9 sorties) + `[b.get() for b in bindings]`. Or `Bindings` retient déjà en vie tous ses `InferStream` et leurs `_buffer` (`self._inputs`, `self._outputs`) : attacher simplement `job._keep_bindings = bindings` (`O(1)`) remplace `O(N_in + N_out)` opérations par une unique référence !
  3. `pyhailort.py:3050` : mettre en cache `self._nms_infos = self._get_nms_infos()` une seule fois dans `ConfiguredInferModel.__init__` au lieu de le recalculer à chaque `create_bindings()`.
  4. `src/infer_model_api.cpp:269-278` : même sur le chemin fallback `np.empty` (non-**P5**), attacher un buffer DMA de rebond **persistant par instance de `Bindings`** lors de `set_buffer` évite de prendre le mutex de `DmaBufferPool` et d'appeler `stream->set_buffer(...)` 9 fois à chaque frame.

### P10 · Streaming GenAI token-par-token : `next_token()` C++ fusionné & libération sûre du GIL sur `read()` — **Impact MOYEN à ÉLEVÉ sur concurrence serveur**
- **Références** : `src/llm_api.cpp:25-31`, `pyhailort.py:4170-4176`, `bench/results/gil_genai.json`.
- **Constat** :
  - Chaque token généré (~8–12 tok/s, soit 80–120 ms d'attente USB par token) exécute **2 appels pybind11 + 2 `ExceptionWrapper`** (`generation_status` puis `read`).
  - `LLMGeneratorCompletionWrapper::read(timeout)` garde le GIL pendant toute l'attente USB (`25 %` de liberté GIL mesurée en streaming dans `gil_genai.json`), freinant les autres requêtes HTTP/WebSocket/keepalive du même worker.
- **Solution & protocole de sûreté** :
  - Ajouter `LLMGeneratorCompletionWrapper::next_token(uint32_t timeout_ms) -> std::optional<std::string>` combinant le test `generation_status() != GENERATING` et `read()` en une seule traversée pybind11.
  - **Sonde métal obligatoire vis-à-vis de `abort()`** : tester dans `_dl/wheeltest` 100 cycles de concurrence réelle `[thread A bloqué dans read() sous nogil || thread B appelant abort() à t+100 ms]`.
    - Si `libhailort` synchronise nativement `Impl::read` et `Impl::abort` : activer `py::gil_scoped_release` direct sur `read` / `next_token` (**liberté GIL streaming `25 % → ~100 %`**).
    - Si `libhailort` n'est pas thread-safe entre `read` et `abort` simultanés : découper `next_token` en C++ en tranches `m_completion->read(25ms)` sous `nogil` protégées par un mutex léger + `std::atomic<bool> m_abort_requested` exécutant `m_completion->abort()` entre deux tranches — ce qui offre **à la fois ~100 % de liberté GIL, 25 ms max de latence d'annulation, et zéro concurrence interne dans `libhailort`** !

### P11 · Pré-mapping `VDevice::dma_map` / `DmaMappedBuffer` & mémoire partagée `BufferStorageParams::open_shared_memory` — **Hypothèse à sonder sur USB vs PCIe**
- **Références** :
  - `C:\Program Files\HailoRT\include\hailo\vdevice.hpp:208-236` (`VDevice::dma_map`, `dma_unmap`, `dma_map_dmabuf`),
  - `C:\Program Files\HailoRT\include\hailo\dma_mapped_buffer.hpp:1-95`,
  - `C:\Program Files\HailoRT\include\hailo\buffer.hpp:40-41` (`create_shared_memory`, `open_shared_memory`),
  - `src/vdevice_api.hpp` (non liés).
- **Intérêt** :
  1. `vdevice.hpp:209` recommande explicitement de pré-mapper les buffers `InferStream::set_buffer` via `DmaMappedBuffer::create(vdevice, addr, size, direction)` pour accélérer `run_async`. **À sonder honnêtement sur l'UGen300** : sur PCIe VDMA, le gain de page-pinning SG-list est certain ; sur le pont USB 3.2 Gen 2 (WinUSB / libusb bulk URBs), il faut vérifier sur métal si `dma_map` pré-verrouille utilement les buffers USB dans `libhailort` ou s'il s'agit d'un no-op/`HAILO_NOT_IMPLEMENTED`.
  2. `BufferStorageParams::open_shared_memory` permettrait d'adosser directement un `py::array` DMA (**P5**) à une arène SHM (`ugen300/ipc.py`), supprimant la sérialisation socket entre le superviseur HTTP et un worker isolé sur les grosses tuiles image (`spanf_x4` 12,6 Mo).

### P12 · Décodage NMS C++ direct vers tenseur NumPy `(N, 6)` `float32` — **Impact MOYEN**
- **Référence** : `src/pyhailort.cpp:94-125` (`convert_nms_by_score_buffer_to_detections`, `convert_nms_with_byte_mask_buffer_to_detections`).
- **Constat** : ces fonctions retournent un `std::vector<hailo_detection_t>`, obligeant `pybind11` à allouer et boxer un objet Python C++ par détection, aussitôt re-parcouru en Python. Exposer `decode_nms_by_score_to_array(src_buffer) -> py::array_t<float32_t>` `(N, 6)` `[ymin, xmin, ymax, xmax, score, class_id]` élimine toute allocation d'objets Python par boîte.

---

## 7. Robustesse, sécurité mémoire & GIL résiduels (`R7` à `R11`)

### R7 · Lecture / écriture hors-bornes (OOB Read/Write) sur les buffers NMS — **CRITIQUE**
- **Références** :
  - `src/pyhailort.cpp:94-125` (`convert_nms_by_score_buffer_to_detections`, `convert_nms_with_byte_mask_buffer_to_detections`),
  - `C:\Program Files\HailoRT\include\hailo\quantization.hpp:180-196` (`Quantization::dequantize_output_buffer_nms`),
  - `src/quantization_api.cpp:89-128`.
- **Constat** :
  1. Dans `pyhailort.cpp:94-125`, `src_buffer.data()` est lu sans vérifier `py::array::c_style` ni `src_buffer.nbytes() >= sizeof(uint16_t)`. Ensuite `detections_count = *(uint16_t*)src_ptr` itère en avançant `buffer_offset += sizeof(hailo_detection_with_byte_mask_t) + box.mask_size` **sans aucune vérification `buffer_offset <= src_buffer.nbytes()`** ! Sur un buffer non initialisé (`np.empty`) ou tronqué, cela provoque une lecture hors-bornes immédiate (`0xC0000005` / allocation géante `py::bytes(mask_size)`).
  2. Dans `quantization.hpp:182, 190`, `assert(class_end_offset <= buffer_elements_count)` disparaît en build Release (`NDEBUG`) : un `bbox_count` corrompu dans `src_ptr` déclenche une **écriture hors-bornes (OOB Write)** dans `dst_ptr` !
- **Correctif** : ajouter la validation `c_style` + vérification arithmétique stricte des offsets (`offset <= max_bytes` avant chaque lecture/copie) dans `pyhailort.cpp` et en pré-validation dans `quantization_api.cpp` avant d'appeler `Quantization::dequantize_output_buffer_nms`.

### R8 · Couverture complète `VALIDATE_NOT_NULL` post-`.release()` & `nogil` RPC dans `llm_api.cpp` et `vlm_api.cpp` — **ÉLEVÉ**
- **Références** : `src/llm_api.cpp:80-197`, `src/vlm_api.cpp:44-237`.
- **Constat** : le Lot A (**R4**) a protégé `LLMGeneratorCompletionWrapper`, `clear_context`, `save_context`, `load_context` et `generate_from_embeddings`, **mais plusieurs méthodes déréférencent encore `m_llm->` ou `m_vlm->` sans `VALIDATE_NOT_NULL`** si elles sont appelées après `.release()` ou sortie d'un bloc `with` :
  - `LLMWrapper` : `create_generator_params`, les 3 surcharges `generate`, `tokenize`, `get_context_usage_size`, `max_context_capacity`, `get/set_generation_recovery_sequence`, `prompt_template`, `get/set_stop_tokens`, `get/set_chat_template_kwargs`.
  - `VLMWrapper` : `create_generator_params`, les 2 surcharges `generate`, `tokenize`, `get_context_usage_size`, `max_context_capacity`, `get/set_generation_recovery_sequence`, `prompt_template`, `get/set_stop_tokens`, `get/set_chat_template_kwargs`, `input_frame_{size,shape,format_type,format_order}`.
  - En outre, lorsque `optimize_memory_on_device=false`, `tokenize()`, `get_context_usage_size()` et `set_stop_tokens()` effectuent un RPC USB vers le firmware du Hailo-10H **sans `py::gil_scoped_release`**.
- **Correctif** : `VALIDATE_NOT_NULL(m_llm / m_vlm, HAILO_INVALID_OPERATION)` systématique en tête de **100 %** des méthodes de `LLMWrapper` et `VLMWrapper` + `gil_scoped_release` sur les appels RPC synchrones.

### R9 · Déréférencement de pointeur nul (UB) dans `ActivatedAppContextManagerWrapper::enter()` — **ÉLEVÉ**
- **Référence** : `src/network_group_api.cpp:54-63`.
- **Constat** :
  ```cpp
  auto activated = m_net_group.activate(m_network_group_params);
  if (HAILO_NOT_IMPLEMENTED != activated.status()) {
      VALIDATE_EXPECTED(activated);
      m_activated_net_group = activated.release();
  }
  return std::ref(*m_activated_net_group); // UB : nullptr si HAILO_NOT_IMPLEMENTED !
  ```
  Sur un `VDevice` utilisant le scheduler HailoRT, `activate()` renvoie `HAILO_NOT_IMPLEMENTED`, laissant `m_activated_net_group == nullptr`, aussitôt déréférencé à la ligne 63.
- **Correctif** : retourner `py::object` (`py::none()` lorsque `m_activated_net_group == nullptr`, sinon `py::cast(m_activated_net_group.get(), py::return_value_policy::reference)`).

### R10 · Derniers îlots sans `gil_scoped_release` & taille réseau non bornée dans `network_group_api` et `session_api` — **MOYEN**
- **Références** : `src/network_group_api.cpp:54, 70, 80, 99, 129, 141`, `src/network_group_api.hpp:133-160`, `src/session_api.cpp:17-95`.
- **Constat** :
  - **0 `gil_scoped_release`** dans `network_group_api` (`activate`, `wait_for_activation`, `InputVStreams::create`, `OutputVStreams::create`, `init_cache`, `read_cache_buffer`, `write_cache_buffer` — ce dernier copiant en plus `py::bytes` dans un `std::string` au lieu d'utiliser `py::buffer` zéro-copie).
  - **0 `gil_scoped_release`** dans `session_api.cpp` (`SessionListener::accept`, `Session::connect`, `Session::read`, `Session::write`, `Session::close`, `PcieScan::scan_devices`), et `SessionWrapper::read` (`session_api.cpp:42-50`) alloue directement un buffer DMA de la taille `uint64_t size_to_read` lue sur la session sans garde-fou de taille maximale.

### R11 · Ancrage de durée de vie `ConfiguredInferModel` sur les `AsyncInferJob` en vol — **MOYEN**
- **Référence** : `pyhailort.py:3124-3149`.
- **Constat** : la docstring avertit que *"In-flight jobs do not keep the `ConfiguredInferModel` alive"*. Si l'utilisateur perd sa référence locale au modèle avant `job.wait()`, `~ConfiguredInferModelWrapper` détruit la file de callbacks et le pool DMA pendant le vol. Ajouter `job._keep_model = self` (et `job._keep_bindings = bindings`, cf. **P9**) garantit gratuitement un ordre de destruction sûr.

---

## 8. Capacités SDK C++ 5.5.0 non exposées (`L4` à `L7`)

### L4 · Exposition de `LLMGeneratorWrapper` (`write` incrémental + `generate`) pour le *streaming prefill* — **Opportunité forte**
- **En-tête SDK** : `C:\Program Files\HailoRT\include\hailo\genai\llm\llm.hpp:293-348` (`LLMGenerator::write(const std::string&)`, *"Multiple consecutive writes will concatenate prompts without adding separators"*).
- **Constat** : `LLMGenerator` n'est pas exposé dans `llm_api.cpp` (`LLMWrapper::generate` crée un générateur éphémère, fait un seul `write` et lance `generate()`).
- **Intérêt** : exposer `LLM.create_generator(params)` avec `generator.write(chunk)` (`nogil`) et `generator.generate()` (`nogil`) permet de **pré-remplir le contexte sur le NPU au fil de l'eau** pendant que le CPU finit encore le reranking RAG ou l'assemblage des chunks suivants, masquant une partie majeure du TTFT derrière le travail CPU/IO et évitant la concaténation de grosses chaînes en Python.

### L5 · APIs KV-Cache matérielles sur `ConfiguredInferModel` (`init_cache`, `update_cache_offset`, `get_cache_buffers`, `update_cache_buffer`) — **Opportunité forte pour LLMs custom**
- **En-tête SDK** : `C:\Program Files\HailoRT\include\hailo\infer_model.hpp:397-400, 558-563` ; `src/infer_model_api.cpp:432` (seul le stub vide `finalize_cache()` est présent).
- **Intérêt** : débloque la lecture/écriture zéro-copie (`py::buffer`, `nogil`) des buffers de cache KV matériels directement sur l'API moderne `ConfiguredInferModel` pour nos architectures LLM/transformer compilées maison (`custom_models/llm_compiler/multi_group_kv.py`), sans repasser par l'API dépréciée `ConfiguredNetworkGroup`.

### L6 · Télémesure de latence silicium NPU pure (`set_hw_latency_measurement_flags` + `get_hw_latency_measurement`) — **Déjà déclarée dans `.hpp`, jamais implémentée !**
- **Références** : `src/infer_model_api.hpp:51` (déclaration orpheline `void set_hw_latency_measurement_flags(...)`), `C:\Program Files\HailoRT\include\hailo\infer_model.hpp:330, 560` (`ConfiguredInferModel::get_hw_latency_measurement() -> Expected<LatencyMeasurementResult>`).
- **Intérêt** : sur le dongle USB UGen300, implémenter ces ~15 lignes C++ donne accès à `avg_hw_latency` mesuré par le firmware/matériel, permettant dans `/v1/telemetry` et nos benchmarks de **séparer exactement `t_silicon_npu` vs `t_usb_bulk + t_host`** et de savoir mathématiquement sur chaque HEF combien de millisecondes restent gagnables côté hôte/USB.

### L7 · Surcharge prompt brut `VLM::generate_from_embeddings(prompt, ...)` & `run_async_for_duration`
- **En-têtes SDK** :
  - `C:\Program Files\HailoRT\include\hailo\genai\vlm\vlm.hpp:136-140` : `VLMGenerator::generate_from_embeddings(const std::string &prompt, ...)` complète **L1** (qui lie la surcharge `messages_json_strings`) en autorisant l'injection de préfixes bruts (`<think>`, préfixe JSON, FIM) combinée à des embeddings image/vidéo `uint16` pré-calculés.
  - `C:\Program Files\HailoRT\include\hailo\infer_model.hpp:401-403` : `ConfiguredInferModel::run_async_for_duration` permet d'étalonner le plafond de débit matériel pur en C++ sans aucune boucle Python, servant d'oracle pour valider que **P5 + P6** atteignent 100 % du débit natif C++.

---

## 9. Feuille de route Phase 2 (4 lots incrémentaux `D` → `G`)

| Lot | Éléments inclus | Risque ABI | Gain / bénéfice attendu | Protocole de validation sur métal (`_dl/wheeltest` → `.venv`) |
|---|---|---|---|---|
| **Lot D — Vrai Zéro-Copie DMA & Fast-Bindings** | **P5** (`create_dma_array` aligné/paddé `4096` + bypass `DmaBufferPool`/`memcpy`), **P9** (`Bindings &` par réf dans `run`, `job._keep_bindings` O(1), cache `_nms_infos`), **R11** (`job._keep_model`) | **Faible** (opt-in rétrocompatible) | Supprime 100 % du `memcpy` de sortie dans `pyhailort` (12,6 Mo/tuile sur `spanf_x4`, 9 tenseurs sur `pose`/`scrfd`) et réduit l'overhead par frame à O(1) | `bench_vision.py` (`spanf_x4`, `scrfd_10g`, `yolov8s_pose`), `bench_upscale_http.py`, vérification d'intégrité mémoire de fin de page (`4000` o vs `4096` o) |
| **Lot E — Pipeline C++ `run_pipeline` & SIMD AVX2 / LUT-256** | **P6** (`ConfiguredInferModelWrapper::run_pipeline` sous un seul `nogil` + 1 `cv`), **P7** (`quantize_f32_to_u8/u16` AVX2 + `dequantize_u8_to_f32` AVX2/LUT-256), **P12** (NMS → `ndarray (N,6)`) | **Faible** (nouvelles primitives C++) | Élimine les `4–6 × N` traversées Python/Event sur batchs OCR, RAG embeddings et rerank ; remplace les 6–7 passes NumPy (~980 Ko alloc/doc) par 1 passe AVX2 zéro-alloc | `bench_rerank_async.py` (cible `< 22 ms/doc`), `NpuEmbedder.encode_batch`, `PaddleOCR` 25 boîtes, `cos == 1.0` / erreur max `≤ 1 ULP` vs quantification de référence |
| **Lot F — GenAI Streaming `nogil`, Zéro-Copie KV & Télémétrie Silicium** | **P8** (`save_context_buffer` zéro-copie capsule `BufferPtr`), **P10** (`next_token` C++ + sonde/tranches `nogil` 25 ms sûres face à `abort()`), **L4** (`LLMGeneratorWrapper` streaming prefill), **L5** (KV-cache `ConfiguredInferModel`), **L6** (`get_hw_latency_measurement`), **L7** (`generate_from_embeddings(prompt)` + `run_async_for_duration`), **P11** (sonde `VDevice::dma_map` sur USB) | **Faible à modéré** (sonde `read`/`abort` obligatoire) | Pic RAM `save_context` divisé par 2 (`360 → 180 Mo` VLM), liberté GIL en streaming SSE `25 % → ~100 %`, streaming prefill pendant retrieval RAG, décomposition exacte `t_silicon_npu` vs `t_usb` | Stress test `100 × (read nogil + abort concurrent)`, `bench_gil_genai.py`, `tracemalloc` sur `save_context_buffer`, comparaison `run_pipeline` vs oracle `run_async_for_duration` |
| **Lot G — Durcissement sécurité mémoire & GIL résiduel** | **R7** (checks `c_style` + bornes OOB sur NMS `pyhailort.cpp` & `quantization_api.cpp`), **R8** (`VALIDATE_NOT_NULL` exhaustif + `nogil` RPC sur `LLMWrapper`/`VLMWrapper`), **R9** (fix null-deref `ActivatedAppContextManagerWrapper::enter`), **R10** (`nogil` + `py::buffer` + plafond taille sur `network_group_api` & `session_api`) | **Très faible** (gardes défensives) | Ferme les dernières lectures/écritures hors-bornes C++ sur buffers NMS corrompus, les segfaults post-`release()` restants et l'UB sous scheduler | Tests unitaires dédiés : buffer NMS rempli de `0xFF` (doit lever `ValueError` sans crash), appel de chaque méthode `LLM`/`VLM` après `.release()`, `git status` & `138+` tests verts |



---

# Phase 3 — Exécution des Lots D / E / F / G et verdicts mesurés (2027-01-01, nuit)

> **Wheel final** : `wheelout/hailort-5.5.0-cp312-cp312-win_amd64.whl` (`476 181` o, `sha256=6c7e694d870f6577d1f97d4c899462b741805f8a7f28a753910de78a80aa38d0`, MSVC 14.29 + pybind11 2.13.6), validé **10/10** dans `_dl/wheeltest` puis installé dans `.venv`. Les sources patchées (gitignored, `_dl/hailort-550/`) sont consolidées en patch [`docs/patches/pyhailort-5.5.0-ugen300.patch`](patches/pyhailort-5.5.0-ugen300.patch) (19 fichiers, régénéré par `scripts/windows/make_pyhailort_patch.sh`) — **vérifié** : tarball 5.5.0 vierge + `patch -p1` = sources identiques à celles du wheel (27 fichiers, 0 différence) ; build par `scripts/windows/build_pyhailort_wheel.bat` (chaîne exacte dans `HAILORT-5.5.0-UPGRADE.md`). Artifacts : `bench/results/pyhailort_phase2.json` (synthèse), `dma_zero_copy_<model>.json` (A/B + L6 + P6 + P11), `read_abort_concurrency.json` (P10), `kv_cache_buffers_probe.json` (L5).

## 10. Verdict par item de la Phase 2

| Item | État | **Verdict mesuré sur métal** |
|---|---|---|
| **P5** `create_dma_array` zéro-copie | ✅ implémenté | **NEUTRE** (hypothèse « TRÈS ÉLEVÉ » **infirmée**) : sync `−0,8…+0,4 %`, async dans le bruit (`−5…+3 %`), sorties **bit-identiques**, RAM `2× → 1×`. Explication par **L6** : le sync est à 59–84 % du temps **hors NPU** (protocole USB), le `memcpy` de sortie (≤ 12,6 Mo / trame de 110 ms) pèse ~1 %. Conservé pour la propreté/RAM ; `ugen300` l'utilise via `ugen300/dma.py` (`UGEN_DMA_ARRAYS=0` = kill switch). |
| **P9 / R11** `Bindings &`, `_keep_bindings`, cache `_nms_infos`, `_keep_model` | ✅ | Structurel : plus de copie du wrapper par frame, O(1) au lieu de O(N_in+N_out) appels Python par `run_async`, modèle pinné sur le job. Coût hôte devenu invisible sur des trames de plusieurs ms. |
| **P6** `run_pipeline` C++ | ❌ volontairement non fait | Le débit async est **borné côté device/USB**, pas côté hôte : sweep de profondeur embeddings plat de 4 à 64 (246–248 ch/s), et l'oracle « batch8 en UN appel » (`run(liste de 8 bindings)`, zéro Python par trame) est **plus lent** que la fenêtre glissante Python (**−12…−28 %** sur les modèles bornés USB : barrière de lot) voire **ne se termine jamais** sur `spanf_x4` (§10.3). Le coût Python par frame est de l'ordre de la microseconde. |
| **P7** AVX2 quantize / dequantize | ✅ | **Bit-identique** à numpy (2 arrondis float32, pas de FMA), mesuré par les chemins de production (`ugen300.dma`, `UGEN_SIMD=0` vs `1`) : quantize 512×384 **297 → 9,4 µs (×32)**, 128×384 **35 → 3,4 µs (×10)** ; dequantize **noyau seul** (`out=`) **×7,8** (u8 : 77 → 9,9 µs) **/ ×5,6** (u16 : 202 → 36 µs), mais l'**API publique** (qui alloue sa sortie) **×2,0 (u8) / ×1,4 (u16)** : sur une sortie de 5,5 Mo, ~340 des 378 µs sont l'allocation + first-touch, pas le calcul → `out=` ajouté à `dma.dequantize` / `vision.dequantize` (levier pour réutiliser un tampon f32 côté serveur). L'alternative **LUT-256** proposée en Phase 2 est écartée par la mesure : `np.take(lut, arr)` = **836 µs** pour 246 Ko contre **10,3 µs** pour le noyau AVX2 (×81, bits identiques). Branché dans `VisionEngine.dequantize`, `NpuEmbedder._fill_inputs`, `NpuReranker._fill_pair` (`UGEN_SIMD=0` = fallback numpy). |
| **P12** NMS → `ndarray (N,6)` | ❌ volontairement non fait | Aucun consommateur dans le chemin chaud d'`ugen300` (`postprocess.py` décode les tableaux bruts). |
| **P8** `save_context_buffer` zéro-copie | ✅ | Vue numpy uint8 **en lecture seule** sur le `BufferPtr` (capsule) : `tracemalloc` **0,00 Mo** de pic contre une copie `py::bytes` de 48,4 Mo ; `load_context()` l'accepte directement (G3). LLM **et** VLM (`_save_context_buffer()`). |
| **P10** `next_token` + `read()` sans GIL | ✅ (design « tranches + mutex ») | **La libération naïve du GIL dans `read()` est DANGEREUSE** : la sonde `bench_read_abort_concurrency.py` a pris une **race non déterministe dans libhailort** quand `abort()` tombe pendant un `read()` natif (1 cycle / 8 : `generation_status` bloqué à `GENERATING`, `read()` renvoyant des tokens vides en boucle — ~150 000 itérations en 30 s — et le LLM inutilisable jusqu'au respawn). Le binding stock n'y était jamais exposé : le GIL sérialisait `abort` et `read`. Design final (sonde 100 cycles verte, LLM sain après) : lectures natives de **≤ 25 ms** sous un seul `gil_scoped_release`, `abort()` prend **le même mutex** (s'exécute entre deux tranches, jamais dedans), drain borné (≤ 2 s) après un abort jusqu'à confirmation device, tokens vides cadencés. Résultat : liberté GIL en streaming **25 % → ~197 %** (sonde finale 100 cycles, wheel final : médiane 197 %, p95 210 % ; `validate_rebuilt_wheel.py` : 185 %), `ABORTED` observé après drain (reader terminé ~0,3 s après la demande : médiane 315 ms), LLM sain après 100 cycles. |
| **L4** `LLMGenerator` streaming prefill | ❌ | La prémisse est fausse : `LLMGenerator::write()` n'est que de la **mise en scène d'entrée** (le préfill ne démarre qu'à `generate()` ; « inputs discarded if destructed before generate() », `llm.hpp`) — vérifié sur module le 2026-01-01. Exposer `create_generator` ne masquerait donc aucun prefill ; aucun consommateur. |
| **L5** APIs KV-cache sur `ConfiguredInferModel` | ✅ lié — **mesuré sur USB** (§10.5) | Le consommateur existe : `custom_models/llm_compiler/multi_group_kv.py` pilote déjà `update_cache_offset` (lié en stock) sur l'API moderne. `init_cache` / `get_cache_buffers` / `update_cache_buffer` désormais liés. **Sur l'UGen300** : `update_cache_offset` et `init_cache` fonctionnent ; `get_cache_buffers()` est **refusé par le firmware** (`HAILO_COMMUNICATION_CLOSED`, 62) et **rend le modèle inutilisable** (tout appel suivant → 62). Le cache KV est résident côté device sur USB : pas de tampons hôtes à mapper zéro-copie, donc pas de snapshot/préfixe par cette API. Avertissement dans le wrapper, validateur (check 10) et test unitaire. |
| **L6** `get_hw_latency_measurement` | ✅ | **La trouvaille clé de la nuit** (§10.1) : la décomposition exacte silicium vs USB/hôte de chaque HEF. `_set_hw_latency_measurement_flags(MEASURE)` avant `configure()`, puis `_get_hw_latency_measurement_ms()` — compteur **cumulatif depuis `configure()`**, à isoler par phase. |
| **L7** `run_async_for_duration` + surcharge `VLMGenerator::generate_from_embeddings(prompt, …)` | ✅ lié — **inutilisable** / ❌ non lié | `run_async_for_duration` : le **firmware 5.5.0 rejette l'opcode** (« Failed to de-serialize 'RunAsyncForDuration' » → `HAILO_RPC_FAILED`, flux avorté). À ne pas utiliser comme oracle de débit. La surcharge *prompt brut* n'existe que sur `VLMGenerator` (non exposé) et **aucun code d'`ugen300` n'appelle `generate_from_embeddings`**, même la surcharge L1 ; le bénéfice visé (ne pas ré-encoder l'image) est déjà obtenu par la persistance du contexte (suivi texte seul sur un contexte image persistant). |
| **P11** `VDevice::dma_map` + `open_shared_memory` | ✅ sonde / ❌ | `VDevice.dma_map_probe(arr, direction)` : accepté partout, sans effet (§10.3). Les tampons DMA en mémoire partagée (`BufferStorageParams::open_shared_memory`, pour que le device écrive directement dans l'arène `ugen300/ipc.py`) ne sont pas implémentés : la copie hôte qu'ils supprimeraient coûte **223 µs pour 12,6 Mo = 0,20 %** de la trame `spanf_x4` (20,5 µs = 0,10 % pour pose, 1,9 µs = 0,01 % pour scrfd). |
| **R7** bornes NMS | ✅ | `convert_nms_*_to_detections` : check `c_style` + bornes à chaque lecture ; un buffer `0xFF` (65535 « détections ») lève `ValueError` au lieu de lire hors bornes (test unitaire). L'**écriture** hors-bornes redoutée via `Quantization::dequantize_output_buffer_nms` (assert `NDEBUG`) est **inatteignable** : le binding n'appelle jamais ce template (vérifié par grep des sources) ; les fonctions élémentaires `dequantize_output_buffer{,_in_place}` validaient déjà `shape_size` contre les deux tableaux (R3). |
| **R8** `VALIDATE_NOT_NULL` + `nogil` RPC | ✅ | Les 9 méthodes `LLMWrapper` après `release()` lèvent le statut **6** (`HAILO_INVALID_OPERATION`) au lieu d'un deref nul (mesuré, check 7 du validateur) ; `tokenize` / `get_context_usage_size` / `set_stop_tokens` / … sans GIL. Idem `VLMWrapper` : **18 méthodes** gardées par `VALIDATE_NOT_NULL(m_vlm, …)` (vérification statique du patch ; non mesuré à chaud — pas de VLM dans le validateur). |
| **R9** `ActivatedApp.__enter__` | ✅ | Renvoie `None` sous le scheduler (activate = `HAILO_NOT_IMPLEMENTED`) au lieu d'un deref nul. |
| **R10** `nogil` + plafond session | ✅ | 11 méthodes `network_group_api` + `Session::{connect,read,write,close}` / `accept` sans GIL ; `Session.read` refuse un préfixe de taille > 1 Gio avant d'allouer. |

## 10.1 Où part le temps d'une inférence sync (L6, latence silicium mesurée par le firmware)

Latence médiane d'un `run()` sync (200 trames) vs latence silicium relevée par le firmware. **Piège** : le compteur L6 est une **moyenne cumulée depuis `configure()`** sur toutes les trames (sync, lot, async) d'un même `ConfiguredInferModel` — lu brut après une phase async8 il renvoie 47–52 ms pour `depth_anything` (trames à 8 en vol ≈ 8 × 14 ms dans le device) ; `bench_dma_zero_copy.py` isole donc chaque phase par différence sur des comptes de trames exacts (`HwLatency`), vérifiée contre une lecture directe dédiée (scrfd 7,50 ms en direct vs 7,46 ms par différence). `yolov8n` = `models/zoo_bench/yolov8n.hef` (le build custom `custom_models/_downloads/yolov8n_640/build/` est plus lent en silicium : 3,81 ms, sync 16,70 ms) :

| Modèle | sync hôte (p50) | **dont silicium (NPU)** | **dont USB + hôte** | part hors NPU | en vol async8 : temps dans le device | lecture |
|---|---|---|---|---|---|---|
| `yolov8n` (640×640, sortie NMS 160 Ko) | 15,28 ms | **2,43 ms** | 12,86 ms | **84 %** | 2,62 ms (async8 220,4 fps) | le NPU est 6× plus rapide que le trajet USB |
| `scrfd_10g` (9 sorties u8, 246 Ko) | 18,12 ms | **7,44 ms** | 10,68 ms | **59 %** | 8,42 ms (async8 226,4 fps) |  |
| `yolov8s_pose` (9 sorties, 1,37 Mo) | 20,22 ms | **6,41 ms** | 13,81 ms | **68 %** | 8,01 ms (async8 137,6 fps) |  |
| `depth_anything_v2_vits` (sortie u16 100 Ko, 224×224) | 15,77 ms | **14,35 ms** | 1,42 ms | **9 %** | 112,36 ms (async8 69,0 fps) | borné NPU : async8 ≈ sync (le device interpole 8 trames → ~8 × 14 ms par trame) |
| `spanf_x4` (sortie 12,6 Mo) | 109,63 ms | **17,62 ms** | 92,01 ms | **84 %** | 18,14 ms (async8 15,2 fps) | D2H ≈ 137 Mo/s effectifs |

Conséquences : (1) le chemin vision **sync** est borné par la **latence du protocole USB** (aller-retours par chunk), pas par l'hôte — aucun levier `pyhailort` ne peut le réduire ; (2) le débit async est borné par le device (NPU multi-contexte / bande passance USB), le coût hôte est déjà négligeable après les Lots A/B ; (3) les gains restants côté binding sont sur les **noyaux hôte** (P7) et la **concurrence du serveur** (P10, GIL). Le compteur L6 est disponible dans `bench_dma_zero_copy.py` pour trancher « silicium vs USB » sur n'importe quel HEF.

## 10.2 P5 — A/B zéro-copie (même process, même trame)

<!--P5_TABLE-->
| Modèle | sorties | `pool` sync p50 / async8 | `dma_out` sync Δ / async Δ / identique | `dma_all` sync Δ / async Δ / identique | alignement entrée (page) |
|---|---|---|---|---|---|
| `yolov8n` | 1 · 160 Ko | 15,28 ms / 220,4 fps | −0,2 % (p50 15,31 ms) / −5,3 % / oui | +0,1 % (p50 15,27 ms) / −2,8 % / oui | pool 64 · dma_all 0 |
| `scrfd_10g` | 9 · 252 Ko | 18,12 ms / 226,4 fps | −0,2 % (p50 18,16 ms) / +2,9 % / oui | −0,8 % (p50 18,26 ms) / −1,9 % / oui | pool 64 · dma_all 0 |
| `yolov8s_pose` | 9 · 1403 Ko | 20,22 ms / 137,6 fps | −0,1 % (p50 20,26 ms) / +0,5 % / oui | +0,2 % (p50 20,19 ms) / +0,1 % / oui | pool 64 · dma_all 0 |
| `depth_anything_v2_vits` | 1 · 100 Ko | 15,77 ms / 69,0 fps | +0,4 % (p50 15,72 ms) / ±0,0 % / oui | +0,3 % (p50 15,73 ms) / ±0,0 % / oui | pool 3872 · dma_all 0 |
| `spanf_x4` | 1 · 12583 Ko | 109,63 ms / 15,2 fps | +0,4 % (p50 109,24 ms) / +1,2 % / oui | +0,4 % (p50 109,23 ms) / +0,6 % / oui | pool 3072 · dma_all 0 |

Lecture : `dma_out` = sorties en tableaux DMA zéro-copie (entrées = numpy « pool »), `dma_all` = entrées + sorties. Δ = écart de latence p50 sync (négatif = plus rapide) et de débit async8 par rapport à `pool` ; `identique` = sorties **bit-identiques** au mode `pool`. Le gain mesurable est la RAM (plus de tampon de rebond) et la propreté, pas le débit : la copie de sortie (≤ 12,6 Mo pour 110 ms de trame) pesait ~1 %.
<!--/P5_TABLE-->

## 10.3 P6 / P11 — oracle débit natif et pré-mapping DMA

<!--P6_P11-->
**P6 — oracle « 8 bindings en UN appel »** (`configured.run(batch_de_8)` = un seul job async SDK, zéro Python par trame) contre la fenêtre glissante Python (`run_async` × 8 slots, refill continu) :

| Modèle | batch8 en un appel | fenêtre Python async8 | batch8 vs fenêtre |
|---|---|---|---|
| `yolov8n` | 166,6 fps | 214,2 fps | **−22 %** |
| `scrfd_10g` | 160,3 fps | 222,0 fps | **−28 %** |
| `yolov8s_pose` | 121,0 fps | 137,7 fps | **−12 %** |
| `depth_anything_v2_vits` | 68,1 fps | 69,0 fps | **−1 %** |
| `spanf_x4` | **jamais terminé** (`HAILO_TIMEOUT`, job pendant dans le device) | 15,3 fps | **inutilisable** |

Verdict : la fenêtre Python est **déjà au plafond device/USB** — l'appel groupé natif est *plus lent* (barrière de lot : le device attend la fin des 8 + le resoumission hôte entre deux lots) sur les modèles bornés USB, égal sur le modèle borné NPU, et **ne se termine jamais** (`HAILO_TIMEOUT`, job pendant dans le device) quand 8 × 12,6 Mo de sorties sont en vol. Le coût Python par trame est de l'ordre de la microseconde ; un `run_pipeline` C++ n'a donc rien à gagner. Règle pratique : **ne pas utiliser `run(liste_de_bindings)` en production** sur ce firmware, garder la fenêtre glissante.

**P11 — `VDevice::dma_map`** (le SDK recommande de pré-mapper les tampons réutilisés) — sonde `VDevice.dma_map_probe(arr, direction)` :

`yolov8n` : 2 tampons (1 entrée H2D + 1 sortie D2H) → statuts [0] ; sync après mapping 65,09 fps (−0,04 %)

`scrfd_10g` : 10 tampons (1 entrée H2D + 9 sorties D2H) → statuts [0] ; sync après mapping 54,56 fps (−0,03 %)

`yolov8s_pose` : 10 tampons (1 entrée H2D + 9 sorties D2H) → statuts [0] ; sync après mapping 49,14 fps (−0,09 %)

`depth_anything_v2_vits` : 2 tampons (1 entrée H2D + 1 sortie D2H) → statuts [0] ; sync après mapping 63,22 fps (−0,02 %)

`spanf_x4` : 2 tampons (1 entrée H2D + 1 sortie D2H) → statuts [0] ; sync après mapping 9,13 fps (−0,10 %)

Verdict : le pré-mapping est **accepté partout** (statut `0` = `HAILO_SUCCESS`, sens H2D comme D2H) mais **sans effet** sur la latence sync : le chemin USB mappe déjà à la volée et le mapping n'est pas le goulot (cohérent avec L6 : le temps hors NPU est du protocole, pas de la préparation de tampons). Verdict **NEUTRAL** — l'API reste exposée pour les sondes.

**L7 — `run_async_for_duration`** : lié, mais le firmware 5.5.0 rejette l'opcode (`Failed to de-serialize 'RunAsyncForDuration'` → `HAILO_RPC_FAILED`, flux avorté). Lancé en **dernier** dans le bench pour cette raison.
<!--/P6_P11-->

## 10.4 P10 — course `read()` × `abort()` : chronologie de l'investigation

1. Design A (GIL libéré autour d'un `read()` entier) : `bench_read_abort_concurrency.py` → cycles 0–7 verts, **cycle 8 : `generation_status` resté `GENERATING`, `read()` renvoyant `""` en boucle**, ~150 k itérations avant le `join(30 s)`, LLM mort pour les cycles suivants. La version stock ne peut pas rencontrer cette race (le GIL interdit l'entrelacement).
2. Design B (tranches 25 ms + mutex, `next_token` → `None` dès `abort()` demandé) : plus de boucle folle, LLM sain après 100 cycles, mais `ABORTED` n'est pas observé (le statut ne bascule que lorsque les tokens flushés sont drainés).
3. Design final (drain borné ≤ 2 s) : 100/100 cycles verts, reader terminé ~0,3 s après la demande (le device confirme l'abort après ~300 ms), 1 token flushé délivré, `ABORTED` observé, génération post-tempête normale.
4. Deux pièges pybind11 rencontrés en route (et qui ont **corrompu le firmware** jusqu'au `hailortcli fw-control reset --reset-type reboot`, recovery sans élévation) : `call_guard<gil_scoped_release>` **+** `gil_scoped_release` interne = erreur fatale `PyEval_SaveThread` ; construire un `py::object` **dans** une fonction sous `call_guard<gil_scoped_release>` = segfault (la garde couvre l'appel, la construction de l'objet Python doit se faire sous GIL).

## 10.5 L5 — l'API KV-cache de `ConfiguredInferModel` sur USB (`bench_kv_cache_buffers.py`)

`custom_models/llm_compiler/multi_group_kv.py` (port wishlist369, chunks Gemma4-E2B) pilote le cache KV de LLM custom via l'API **moderne** `ConfiguredInferModel` : `_set_enable_kv_cache(True)`, `configure()`, puis `cim._configured_infer_model.update_cache_offset(n)` (lié en stock, aucun passage par l'API dépréciée). Le runtime configure 2 chunks sur l'UGen300 avec le wheel final (1,2 s). Les trois autres points d'entrée SDK sont désormais liés (`init_cache`, `get_cache_buffers` → vues zéro-copie, `update_cache_buffer` ← `py::buffer`). Sur un chunk `g00_tbt.hef`, dans l'ordre sûr (l'appel destructeur en dernier) :

| Appel | Résultat | Temps |
|---|---|---|
| `_set_enable_kv_cache(True)` + `configure()` | OK | 223 ms |
| `run` (entrées nulles, 1 pas tbt) ×3, entrelacé avec `update_cache_offset(1)` | OK, sorties non nulles (1456 valeurs) | 13–16 ms / pas |
| `update_cache_offset(1)` | **OK sur USB** | 7,1 ms (RPC device) |
| `init_cache(0)` | **OK sur USB** | 0,9 ms |
| `get_cache_buffers()` | **`HAILO_COMMUNICATION_CLOSED` (62)** — et tout appel suivant sur ce modèle échoue (62) : `update_cache_offset`, `run`, … | 177 ms |
| `update_cache_buffer` | non exercé : sa taille de tampon ne peut venir que de `get_cache_buffers` | — |

Verdicts : (1) le cache KV d'un `ConfiguredInferModel` est **résident côté device sur USB** — il n'y a pas de tampons hôtes à mapper zéro-copie, donc ni snapshot ni réutilisation de préfixe par cette API (contrairement au PCIe) ; (2) `get_cache_buffers()` est un **piège** sur ce firmware : il ne wedge pas le module (un processus neuf génère normalement) mais rend le modèle configuré inutilisable — le wrapper porte l'avertissement, le validateur (check 10) et le test unitaire ne font que vérifier la liaison ; (3) `update_cache_offset` coûte ~7 ms par appel (RPC), à compter dans le budget d'un pas tbt du runtime multi-group.
