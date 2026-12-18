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

Symptôme : `hailortcli scan` ne trouve plus rien, les benches enchaînées échouent avec
l'erreur 74. C'est le pendant Linux du `pnputil` restart de `watchdog.py` (Windows).

Récupération :

```bash
sudo scripts/linux/recover_ugen300.sh    # reset USB logiciel (usbreset)
# si le dongle a disparu du bus : rebranchement physique + pkexec hailo_usb_loader fw-update
```

## 6. Tests

```bash
python3 -m unittest discover -s tests -v
```
