# Ubuntu 24.04 — ASUS UGen300 (Hailo-10H USB NPU) : procédure validée

Testé le 18/12/2026 sur mini-NucBox-M7-Ultra (Ubuntu 24.04, GNOME, AZERTY) avec le repo
`ugen300-lab` (branche `ubuntu-support`). Le dongle est piloté en **HailoRT 5.3.0** (dernier
paquet Linux officiel ASUS ; la 5.5.0 n'existe qu'en MSI Windows / SDK dev-zone).

## 1. Ce qui est vu côté USB

| Mode | VID:PID | `lsusb` |
|---|---|---|
| Loader / runtime USB | `0b05:1d6f` | `ASUSTek Computer, Inc. UGen300 USB Loader` puis `UGen300 USB AI Accelerator (Hailo-10H)` |

Sous Linux, HailoRT parle au dongle en **libusb** (pas de noeud `/dev/hailo*` en USB) :
la détection se fait avec `hailortcli scan` → `Device: usb/007:010`.

## 2. Installation (validée)

Les `.deb` Linux officiels sont fournis par ASUS dans `UGen300_USB_FW_Upgrade` :

```bash
# paquets : hailort_5.3.0_amd64.deb + hailort-usb-driver_5.3.0_amd64.deb
pkexec apt install -y ./hailort-usb-driver_5.3.0_amd64.deb ./hailort_5.3.0_amd64.deb
# -> /usr/bin/hailortcli, /usr/bin/hailo_usb_loader, /lib/firmware/hailo/hailo10h_usb/*.swu, règles udev
```

Firmware du dongle (obligatoire, le loader refusera sinon) :

```bash
pkexec hailo_usb_loader fw-update     # puis DÉBRANCHER/REBRANCHER le dongle si demandé
hailortcli fw-control identify       # -> Firmware Version: 5.3.0, Device Architecture: HAILO10H
hailortcli scan                       # -> Device: usb/XXX:YYY
```

Règles udev + autosuspend :

```bash
sudo cp scripts/linux/99-hailo-ugen300.rules /etc/udev/rules.d/
sudo scripts/linux/usb_autosuspend_off.sh
sudo udevadm control --reload-rules
```

## 3. Bindings Python (pyhailort 5.3.0)

La roue n'est pas sur PyPI : on la compile depuis les sources (le tag v5.3.0 se build
proprement, contrairement au tag v5.5.0 dont il manque des fichiers internes) :

```bash
sudo apt install -y build-essential cmake ninja-build libusb-1.0-0-dev python3-dev
git clone --depth 1 --branch v5.3.0 https://github.com/hailo-ai/hailort.git /opt/hailort-530
cd /opt/hailort-530/hailort/libhailort/bindings/python/src
cmake -B build-py -G Ninja -DCMAKE_BUILD_TYPE=Release -DPYBIND11_PYTHON_VERSION=3.12
cmake --build build-py -j"$(nproc)"     # -> _pyhailort.cpython-312-x86_64-linux-gnu.so

# venv du projet
cd ~/ugen300-lab && python3 -m venv .venv
SP=.venv/lib/python3.12/site-packages
cp -r /opt/hailort-530/hailort/libhailort/bindings/python/platform/hailo_platform $SP/
cp /opt/hailort-530/hailort/libhailort/bindings/python/src/build-py/_pyhailort*.so $SP/hailo_platform/pyhailort/
.venv/bin/pip install numpy opencv-python-headless pillow tokenizers soundfile
.venv/bin/python -c "from hailo_platform import VDevice; v=VDevice(); print('VDEV OK')"
```

## 4. Modèles et benchmarks

Les modèles (~49 Go) sont copiés depuis le poste Windows via le LAN, ou
retéléchargés avec les scripts existants :

```bash
bash scripts/download_models.sh models          # zoo vision v5.3.0/v5.4.0
bash scripts/download_models_vision_extra.sh models/vision
bash scripts/download_models_extra.sh models/genai
python3 scripts/download_zoo_suite.py        # zoo complet
.venv/bin/python bench/preflight.py --probe    # sonde : squeezenet_v1.1 ~2 ms -> OK
.venv/bin/python bench/run_all.py --quick      # suite complète (results/ en JSON)
```

## 5. Piège connu : le module se « wedge » (HAILO_OUT_OF_PHYSICAL_DEVICES)

Symptôme : les benches échouent avec l'erreur 74 (`HAILO_OUT_OF_PHYSICAL_DEVICES`).
Constat validé (déc. 2025) : **le wedge n'est pas lié à la version de compilation des HEF**
(des HEF vision/zoo compilés en 5.5.0 tournent parfaitement sous HailoRT 5.3.0), ni à la
taille des modèles (Whisper-Tiny, 75 Mo, passe très bien). Le module conserve un état
interne wedgé **après chaque process** qui a chargé un modèle GenAI, et ni un reset USB
logiciel ni `usbreset` ne le nettoient.

**La récupération qui marche à tous les coups : le flash firmware, qui reboote le module
même depuis un état wedgé** (même mécanisme que sous Windows) :

```bash
pkexec hailo_usb_loader fw-update    # ~3 min, reboot du module, aucun rebranchement requis
```

D'où la règle d'or pour bencher du GenAI sous Linux : **un modèle par process, suivi
d'un `fw-update`** — c'est exactement ce que fait
`scripts/linux/genai_bench_loop.sh`. Avec cette méthode, tous les modèles GenAI testés
passent sous HailoRT 5.3.0 (Whisper Tiny/Base/Small/Medium, Llama3.2-1B, Qwen2.5-Coder…).

### Authentification polkit sans mot de passe (pour les boucles autonomes)

`pkexec` demande le mot de passe à chaque `fw-update`. Pour laisser une boucle de bench
tourner en totale autonomie, installer la règle fournie (portée limitée au binaire
`hailo_usb_loader`, utilisateur `mini` uniquement) :

```bash
pkexec cp scripts/linux/50-ugen300.rules /etc/polkit-1/rules.d/50-ugen300.rules
# polkitd recharge les règles automatiquement ; à retirer si on veut rétablir le mot de passe
```

### Diagnostic au premier crash (lecture seule, avant toute récupération)

Avant de flasher, capturer l'état pour savoir *pourquoi* la carte est tombée
(règle de la roadmap P0 : pas de spéculation sur la cause). Préparé le
30/12, **non encore validé sur le métal** (carte absente) :

```bash
mkdir -p notes/logs
hailortcli scan                          > notes/logs/$(date +%F_%H%M)_scan.txt 2>&1
hailortcli fw-control identify           > notes/logs/$(date +%F_%H%M)_identify.txt 2>&1
timeout 15 hailortcli monitor            > notes/logs/$(date +%F_%H%M)_monitor.txt 2>&1
for lt in runtime system_control nnc; do
  timeout 15 hailortcli logs $lt          > notes/logs/$(date +%F_%H%M)_device_logs_${lt}.txt 2>&1
done
lsusb -t                                 > notes/logs/$(date +%F_%H%M)_lsusb.txt 2>&1
```

`hailortcli monitor` donne les stats de santé/performance H10
(température, lien USB, réseaux actifs) ; `hailortcli logs` les logs
firmware. Premier diagnostic d'un coup : `hailo_doctor` (package du repo
`a96020183/ugen300-watchdog`, checks **lecture seule** — device, driver,
bibliothèque, firmware, logs — sans rien installer) :

```bash
git clone --depth 1 https://github.com/a96020183/ugen300-watchdog
python3 -m hailo_doctor                       # rapport d'état en un coup
python3 -m hailo_doctor --text error.txt      # expliquer une erreur sauvegardée
```

Pour un suivi continu, `ugentop` (stdlib uniquement,
`realzombiegeek/ugentop` : un seul script de 34 Ko) affiche température,
erreurs et lien USB en temps réel — à lancer dès le retour de la carte
et à corréler avec les crashs. Règle : **archiver la sortie, puis
récupérer** (`scripts/linux/recover_ugen300.sh`, sinon `fw-update`).

## 6. Rejouer tous les benchmarks (parité Windows)

```bash
bash scripts/linux/genai_bench_loop.sh   # les 14 modèles GenAI, un par un + reset
bash scripts/linux/extra_bench.sh        # tout le reste : scaling Whisper, sonde FR,
                                         # parakeet, RAG, voice, host-only, 8 Go, soak…
```

`extra_bench.sh` attend la fin de `genai_bench_loop.sh` (marqueur `LOOP_DONE` dans
`/tmp/genai_loop.log`), installe les dépendances pip manquantes (torch CPU, transformers,
faster-whisper, sentence-transformers) et enchaîne tous les scripts de `bench/` et `apps/`
avec reset firmware entre les étapes NPU. Résultats dans `bench/results/`.

Echo à la parité Windows : quelques JSON (`custom_*`, `community_hefs`,
`io_and_kv_efficiency`, `voice_agent_on_npu`) provenaient de scripts ad-hoc non commités ;
ils ne sont pas rejoués tels quels.

## 7. Tests

```bash
python3 -m unittest discover -s tests -v
```
