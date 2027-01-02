# HailoRT 5.5.0 sur Ubuntu — procédure validée (UGen300 / Hailo-10H USB)

Date : 2026-12-19. Machine : Ubuntu 24.04.5 LTS x86_64, dongle ASUS UGen300 (Hailo-10H USB).

## Pourquoi 5.5.0

Le dernier package Linux public ASUS (`hailort-usb-driver_5.3.0_amd64.deb`) ne permet pas de
charger les gros HEF GenAI : `Qwen3-4B-Instruct-2507.hef` (5,66 Go) échouait avec
`HAILO_HEF_FILE_CORRUPTED(91)`, `Gemma4-E2B-Instruct.hef` (3,34 Go) et
`Qwen3-VL-4B-Instruct.hef` (6,52 Go) avec `HAILO_TIMEOUT(4)` à la création LLM/VLM.
Les fichiers sont intègres (md5 identiques aux copies Windows qui chargent sous 5.5.0) :
c'est le runtime 5.3.0 qui est en cause, pas les HEF.

Sous HailoRT 5.5.0 (lib + loader + firmware officiels), les trois modèles chargent et
génèrent, avec des métriques quasi identiques à Windows (decode à <1 % d'écart).

Bonus constaté : le « wedge » du module après chaque process GenAI (qui imposait un
`fw-update` de ~3 min entre modèles sous 5.3.0) a **disparu** sous 5.5.0 — deux benchs
LLM consécutifs sans reset passent.

## Installation (debs officiels 5.5.0)

```bash
sudo dpkg -i hailort_5.5.0_amd64.deb hailort-usb-driver_5.5.0_amd64.deb
hailortcli --version   # HailoRT-CLI version 5.5.0
```

Le deb `hailort-usb-driver` installe :
- `/usr/bin/hailo_usb_loader` (loader 5.5.0)
- `/lib/firmware/hailo/hailo10h_usb/` (images firmware 5.5.0 : ext4, swu.ext4, swu)
- `/lib/udev/rules.d/51-hailo-usb-udev.rules` (chargement auto du firmware au branchement)

## Flash du firmware 5.5.0

```bash
pkexec hailo_usb_loader fw-update    # ~3 min, « Update has completed successfully »
```

Règle polkit sans mot de passe pour l'utilisateur courant :
`/etc/polkit-1/rules.d/50-ugen300.rules` (voir `scripts/linux/50-ugen300.rules`).

Vérification : `hailortcli scan` doit lister le device ; le fichier
`/lib/firmware/hailo/hailo10h_usb/version` est indicatif (peut rester sur l'ancienne
valeur — se fier au comportement réel des modèles).

## bindings Python (pyhailort) 5.5.0

Les debs ne contiennent pas les bindings Python. Procédure validée :

```bash
# 1. sources hailort v5.5.0 (tag public GitHub)
curl -sL -o hailort-550.tar.gz https://github.com/hailo-ai/hailort/archive/refs/tags/v5.5.0.tar.gz
tar -xzf hailort-550.tar.gz && mv hailo-5.5.0 hailort-550 2>/dev/null || mv hailort-5.5.0 hailort-550

# 2. build de la lib (pour référence) — NON nécessaire si on लिंकpe contre la lib du deb :
#    le wheel se build directement contre /usr/lib/libhailort.so (voir 3).

# 3. wheel pyhailort contre la lib officielle du deb
cd hailort-550/hailort/libhailort/bindings/python/platform
CMAKE_ARGS="-DLIBHAILORT_PATH=/usr/lib/libhailort.so -DHAILORT_INCLUDE_DIR=/usr/include" \
  python -m pip wheel . -w /home/mini/wheel550b --no-deps

# 4. installation dans le venv du projet
python -m pip install --force-reinstall --no-deps /home/mini/wheel550b/hailort-5.5.0-*.whl
```

Note : un build complet de la lib depuis le tag public (`cmake -DHAILO_BUILD_USB=ON`)
échoue car le fichier interne `cmake/usb_fw_version.cmake` est absent du tag public ;
il faut le stubber (génère `usb_loader_protocol.h`). Cette voie n'est **plus nécessaire**
depuis que les debs officiels 5.5.0 existent — le wheel se linkpe contre la lib du deb.

## Pièges PyAV / faster-whisper sous Ubuntu

- `av` 19.x a supprimé le kwarg `metadata_errors` de `av.open()` : patcher
  `custom_models/whisper_turbo/whisper_turbo_hybrid.py` **et**
  `.venv/lib/python3.12/site-packages/faster_whisper/audio.py`
  (`sed -i 's/, metadata_errors="ignore"//'`).
- `faster-whisper` 1.2.1 rejette les chemins absolus de modèles CT2 locaux s'ils
  n'existent pas : s'assurer que `custom_models/_downloads/fw_{small,medium,turbo}_ct2/`
  sont bien présents (transférés depuis Windows le cas échéant).
- `openai-whisper` doit être installé pour `bench_host_only.py` / `apps/voice_qa.py`.

## Résultats de parité (2026-12-19, 342 fichiers dans `bench/results/`)

| Modèle | decode Ubuntu 5.5.0 | decode Windows 5.5.0 | score FR Ubuntu | score FR Windows |
|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | 2,12 tok/s | 2,13 tok/s | 0,8824 | 0,8824 |
| Gemma4-E2B-Instruct | 5,81 tok/s | 5,81 tok/s | 0,5882 | 0,5882 |
| Llama3.2-1B-Instruct | 10,27 tok/s | 10,26 tok/s | 0,41 | 0,44 |
| Llama3.2-3B-Instruct-v5.1.1 | 2,69 tok/s | 2,67 tok/s | 0,59 | 0,53 |
| Qwen2.5-Coder-1.5B | 8,46 tok/s | 8,49 tok/s | 0,29 | 0,29 |

Charges LLM : 8–23 s selon la taille (Windows : 5–24 s, variance USB).
json_retry : Qwen3-4B schéma JSON 100 % du premier coup ; Llama3.2-3B 67 % → 100 % après retry.

## Binding Python (pyhailort) 5.5.0 sur WINDOWS — procédure validée 2026-12-31

Reconstruire le wheel depuis les sources publiques, lié au SDK installé — requis pour
exposer `abort()` (N2). La procédure Linux ci-dessus se traduit ainsi :

1. **Toolset MSVC obligatoire : 14.29 (VS 2019, `_MSC_VER` 1929)** — le wheel officiel
   `_pyhailort.cp312-win_amd64.pyd` est lié à une `libhailort.dll` construite avec ce
   toolset. Construit avec 14.4x (VS 2022), le .pyd compile et s'importe, mais les
   écritures d'entêtes inline (ex. `set_format_type`) tombent sur des offsets décalés :
   `configure()` voit le format natif, `run()` segfaulte. Installation du composant
   (une élévation UAC) :
   `setup.exe modify --installPath "<BuildTools>" --add Microsoft.VisualStudio.Component.VC.14.29.16.11.x86.x64 --passive`
   → `VC\Tools\MSVC\14.29.30133`.
2. **pybind11 2.13.x** — pybind11 3.x fait échouer `pyhailort.cpp` sous MSVC
   (C3487, déduction des retours `typing::Tuple`). Dans le venv de build :
   `pip install "pybind11==2.13.6"`.
3. **LTO `/GL` à désactiver** (`set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)` dans
   `bindings/python/src/CMakeLists.txt`) — pas prouvé nécessaire après le retour au
   14.29, mais conservé par prudence.
4. Build (`cmd.exe` avec MSYS_NO_PATHCONV=1 depuis Git Bash) :
   ```bat
   call "...\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.29.30133
   set LIBHAILORT_PATH=C:\Program Files\HailoRT\lib\libhailort.lib
   set HAILORT_INCLUDE_DIR=C:\Program Files\HailoRT\include
   set PYTHON_EXECUTABLE=<venv de build>\Scripts\python.exe
   cd hailort-5.5.0\hailort\libhailort\bindings\python\platform
   python -m pip wheel . -w wheelout --no-deps
   ```
   (le `setup.py` vit dans `platform/`, pas à la racine du binding).
5. **Valider sur un venv distinct** avant de toucher au `.venv` du projet :
   telemetry + `squeezenet_v1.1` + Llama 10,24 tok/s (= référence 10,2).
6. Sources patchées (N2) : `src/llm_api.{cpp,hpp}` — `LLMGeneratorCompletion::abort()`
   exposé ; `platform/.../pyhailort.py` — wrapper `abort()` (thread-safe, appelable
   pendant l'itération). `top_p/top_k/frequency_penalty/do_sample/seed` étaient DÉJÀ
   exposés dans le wheel officiel (`pyhailort.cpp` §LLMGeneratorParams) — le plan
   N2-initial se trompait, seul `abort()` manquait.

## Patches du wheel reconstruit (état 2027-01-01 nuit, Deep Audit Lots A+B+C puis D+E+F+G — MSVC 14.29)

Le wheel `wheelout/hailort-5.5.0-cp312-cp312-win_amd64.whl` (`476 181` o,
`sha256=6c7e694d870f6577d1f97d4c899462b741805f8a7f28a753910de78a80aa38d0`) inclut l'ensemble
des lots documentés dans [`docs/PYHAILORT-5.5.0-DEEP-AUDIT.md`](PYHAILORT-5.5.0-DEEP-AUDIT.md)
(Phase 1 = Lots A/B/C, Phase 3 §10 = Lots D/E/F/G et verdicts mesurés). Les sources patchées
(gitignored, `_dl/hailort-550/`) sont consolidées en patch :
[`docs/patches/pyhailort-5.5.0-ugen300.patch`](patches/pyhailort-5.5.0-ugen300.patch)
(régénéré par `scripts/windows/make_pyhailort_patch.sh`). Chaîne de build vérifiée le 2027-01-02 :

1. `tar xzf hailort-5.5.0.tar.gz` puis `patch -d hailort-5.5.0 -p1 < docs/patches/pyhailort-5.5.0-ugen300.patch` — appliqué proprement (19 fichiers, aucun rejet/offset), résultat **identique** aux sources du wheel livré ;
2. `MSYS_NO_PATHCONV=1 cmd.exe /c scripts\windows\build_pyhailort_wheel.bat [racine sources] [python du venv de build]` — `vcvars64.bat -vcvars_ver=14.29.30133` + `pip wheel` (pybind11 `>=2.13.6,<3` épinglé dans `pyproject.toml`) ; c'est ce script qui a construit le wheel livré ;
3. `pip install --force-reinstall --no-deps <wheel>` dans un venv **propre**, puis `bench/validate_rebuilt_wheel.py` (**10 checks**) avant de toucher `.venv`.

Le wheel Lots A+B+C précédent est conservé en `_dl/hailort-550/wheels/…LOT_ABC.whl` (`cce54c44…`), celui des Lots D–G avant la liaison L5 en `…LOT_DEFG_f9fe240c.whl`.

- **N2 / G3 / G1** : `abort()`, `load_context(py::buffer)` + `save_context() -> py::bytes` (LLM & VLM, zéro double-copie, `list` rejetée), GIL libéré sur `create`/`clear_context`/`save_context`/`load_context`/`generate()` (LLM + VLM) et `Speech2Text::generate_all_{text,segments}`/`create`.
- **Lot A (Robustesse & GIL)** : `try/catch` + `SignalGuard` dans `execute_callbacks()` (**R1** — un `TypeError` callback ne déclenche plus `0xC0000409`), mutex + `is_alive` dans `CallbacksQueue` (**R2**), checks `c_style` / `strides` / `length` (**R3**), `VALIDATE_NOT_NULL` post-`release()` (**R4**), GIL + `try/catch` sur `Device::set_notification_callback` (**R5**), capsule `BufferPtr` dans `OutputVStream::recv` (**R6**), `gil_scoped_release` sur tout `device_api.cpp` / `read_all` / `abort` / `vdevice_api` / `vstream_api` / `quantization_api` (**P4**), deadline unique dans `AsyncInferJob::wait` (**L2**).
- **Lot B (Fast-path `InferModel`)** : `DmaBufferPool` réutilisable (**P1**), `ConfiguredInferModelWrapper::run()` direct sans `Event` ni thread callback (**P2**), chemin `callback=None` direct (**P3**).
- **Lot C (API)** : `VLM.generate_from_embeddings(...)` (**L1**), `LLMGeneratorCompletion.read_all(timeout_ms=600000)` (**L3**).
- **Lot D (zéro-copie & SIMD, Phase 3)** : `create_dma_array(shape, dtype)` — numpy page-aligné + page-padé, `Buffer::create_shared(DMA)` encapsulé par capsule `hailort_dma_page_aligned`, accepté tel quel par `set_buffer` des `InferStream` (**P5**, NEUTRE en débit, RAM 2× → 1×) ; noyaux AVX2 `quantize_f32_to_u8/u16` + `dequantize_u8/u16_to_f32` (`out=` optionnel, fallback scalaire, bit-identiques, ×32 / ×5,5 en noyau) (**P7**) ; `save_context_buffer()` LLM + VLM — vue uint8 lecture seule zéro-copie (**P8**) ; `_set_hw_latency_measurement_flags()` / `_get_hw_latency_measurement_ms()` (**L6**) ; `run_async_for_duration()` lié mais rejeté par le firmware (**L7**) ; `VDevice.dma_map_probe()` (**P11**) ; `ConfiguredInferModel.init_cache` / `get_cache_buffers` / `update_cache_buffer` (**L5** — **sur USB** : `init_cache` et `update_cache_offset` fonctionnent, `get_cache_buffers()` est refusé par le firmware (`HAILO_COMMUNICATION_CLOSED`) et rend le modèle inutilisable, avertissement dans le wrapper).
- **Lot E (streaming GenAI)** : `LLMGeneratorCompletion.next_token(timeout)` — status + read fusionnés, GIL libéré par tranches natives ≤ 25 ms, `abort()` sérialisé par le même mutex, drain borné ≤ 2 s (**P10** ; ne JAMAIS libérer le GIL autour d'un `read()` entier : race libhailort, §10.4).
- **Lot F ( dureté)** : bornes NMS (**R7**), `VALIDATE_NOT_NULL` + `nogil` sur toutes les méthodes `LLMWrapper`/`VLMWrapper` (**R8**), `ActivatedApp.__enter__` → `None` sous le scheduler (**R9**), `nogil` + plafond 1 Gio sur `network_group`/`session` (**R10**), `Bindings` par réf const + `job._keep_bindings`/`_keep_model` + cache `_nms_infos` (**P9/R11**).

Mesures clés (Lots A/B/C) : `query_performance_stats(50)` liberté GIL **20,7 % → 103,0 %** ; `scrfd_10g` (9 sorties) `async8` **195,3 → 214,0 fps (+9,6 %)** ; `R1`/`R3`/`R4`/`L1`/`L3` tous vérifiés sur métal. Mesures Lots D–G : voir DEEP-AUDIT §10 (synthèse `bench/results/pyhailort_phase2.json`). Validation `bench/validate_rebuilt_wheel.py` : **10/10 OK** (`_dl/wheeltest` + `.venv`), `tests/test_pyhailort_rebuild.py` 11/11.
