# Ubuntu 24.04 — ASUS UGen300 (Hailo-10H USB NPU) : guide d'installation et de pilotage

Ce document complète le README (orienté Windows 11 / HailoRT 5.5.0) avec la procédure
**Ubuntu 24.04 / Linux**. Testé sur mini-NucBox-M7-Ultra (Ubuntu 24.04, GNOME).

## 1. Matériel reconnu

L'UGen300 USB apparaît en deux modes selon l'étape de boot :

| Mode | VID:PID | Nom `lsusb` | Rôle |
|---|---|---|---|
| Loader | `0b05:1d6f` | `ASUSTek Computer, Inc. UGen300 USB Loader` | boot / flash du firmware |
| Runtime | `0b05:17ab` | Hailo-10H USB | NPU utilisable (`/dev/hailo0`) |

Vérification :

```bash
lsusb | grep -i 0b05
ls /dev/hailo* 2>/dev/null
```

## 2. Installation du pilote HailoRT (Linux)

```bash
# Dépôt Hailo (à adapter à la version 5.5.0 visée)
sudo apt update
sudo apt install -y hailo-all        # ou le .deb HailoRT Linux correspondant

# Règles udev pour accès utilisateur (voir scripts/linux/99-hailo-ugen300.rules)
sudo cp scripts/linux/99-hailo-ugen300.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger

# Outils CLI
which hailortcli && hailortcli scan
```

Le paquet fournit le driver `hailo10h` (module noyau), les noeuds `/dev/hailo*`,
`hailortcli` et la roue Python `hailort` :

```bash
python3 -c "import hailort; print(hailort.__version__)"   # ou pip install hailort
```

## 3. Fix connu : autosuspend USB

Le dongle peut se figer après une mise en veille USB (équivalent Linux du fix
« USB selective suspend » côté Windows). Voir `scripts/linux/usb_autosuspend_off.sh` :

```bash
sudo scripts/linux/usb_autosuspend_off.sh
```

## 4. Santé du module (équivalent Linux de preflight.py / watchdog.py)

```bash
scripts/linux/preflight.sh     # check 5 s : device, /dev/hailo0, hailortcli, python
scripts/linux/watchdog.sh      # boucle : si le module se fige, rebind du driver
```

## 5. Bench

Les scripts `scripts/download_models*.sh` sont déjà POSIX. Pour l'inférence,
les benches Python (`bench/`) utilisent le wheel `hailort` ; sous Linux :

```bash
pip install -r requirements.txt   # profil inference suffisant pour le NPU
python3 bench/bench_single_session.py  # etc.
```

## 6. Tests

```bash
python3 -m unittest discover -s tests -v
```

Tests sans dépendance externe (stdlib uniquement) : valident les règles udev, les
scripts Linux et la présence éventuelle du dongle (ignorés proprement s'il est absent).
