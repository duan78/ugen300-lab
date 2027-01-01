# Audit approfondi du binding `pyhailort` 5.5.0 (C++ & Python)

> **Périmètre** : sources C++ `hailort/libhailort/bindings/python/src/*.{cpp,hpp}`, wrapper Python `platform/hailo_platform/pyhailort/pyhailort.py`, et en-têtes SDK `C:\Program Files\HailoRT\include\hailo\*.hpp` (HailoRT 5.5.0, Windows MSVC 14.29 / Linux).
> **Objectif** : recenser **tous les goulots de performance, failles de robustesse, bugs de concurrence/mémoire et écarts logiques** restant dans `pyhailort` après le rebuild Lot 3 (`a069268`), afin de guider les prochains patchs du wheel.

---

> **Statut 2027-01-01 soir : LOTS A + B + C IMPLÉMENTÉS, COMPILÉS (MSVC 14.29, `450 482` o, `sha256=cce54c44409ecf15af562de6f58cd9d2dbafe70673a6ea4bac48401a74f5a6ac`) ET VALIDÉS SUR MÉTAL (`_dl/wheeltest` 5/5 + `.venv`).**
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
