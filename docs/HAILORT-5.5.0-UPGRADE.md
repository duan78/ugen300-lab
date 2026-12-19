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
