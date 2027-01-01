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

## Patches du wheel reconstruit (état 2027-01-01 soir, Lot 3 — rebuild MSVC 14.29)

Au-delà de `abort()` (N2) et de G3+G1 sur `LLM`, le wheel
`wheelout/hailort-5.5.0-cp312-cp312-win_amd64.whl` (`438 110` o,
`sha256=461a1cd70cd55cde89ae8c64b0d23f6b3f694918bb6892f13f96691c8a1325b8`) contient :

- **G3** `LLMWrapper::load_context(py::buffer)` — MemoryView direct sur le buffer Python,
  validation `ndim <= 1` et taille `info.size * info.itemsize`, zéro conversion ; une liste
  est REJETÉE (`TypeError`).
- **G1** GIL libéré pendant `save_context` / `load_context` / `clear_context` / `create` /
  **`generate()`** (prefill long) — `py::call_guard` + scopes manuels ; PAS sur `read()`,
  qui rend déjà le GIL entre tokens.
- **`save_context` retourne `py::bytes` directement depuis `BufferPtr`** — suppression de la
  copie intermédiaire `std::vector<uint8_t>` (pic RAM 1× le blob).
- **Portage complet G3+G1 sur `VLMWrapper`** (`vlm_api.{hpp,cpp}` + `pyhailort.py` sans
  `list(context_data)`) : `Qwen2-VL-2B-Instruct` mesuré à `save` **262,2 ms** (`save_peak`
  42,28 Mo = 1× blob), `load` **235,9 ms** (`load_peak` **0,0 Mo**), `list` rejetée.
- **`Speech2TextWrapper::generate_all_{text,segments}`** : GIL libéré pendant l'inférence USB.

Mesures après rebuild (`bench/results/gil_genai.json`) : `save` **332 ms** @ ticker **195,3 %**,
`load` **312 ms** @ **191,2 %**, `native load(bytes)` **314 ms** @ **196,4 %**, `generate()`
48 tokens @ **24,4 %** (pire écart 110,1 ms). `VERDICT: no call blocks the interpreter`.
Validation : `bench/validate_rebuilt_wheel.py` (`_dl/wheeltest` puis `.venv`) — **5/5 OK**.
`LLM::set_model` n'existe PAS sur un LLM vivant (c'est un setter de `LLMParams`) : hot-swap
= respawn, voir PERF_PLAN §G2.
