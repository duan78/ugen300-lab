# FIRMWARE_AND_UNLOCK_ANALYSIS.md — Analyse firmware, rootfs & limites de débridage (ASUS UGen300 / Hailo-10H)

> **Date** : 1ᵉʳ janvier 2027 · **Base repo** : `duan78/ugen300-lab` (`main`)  
> **Portée** : analyse **strictement lecture-seule** des artefacts officiels HailoRT `5.5.0` livrés publiquement (`C:\Program Files\HailoRT\driver\hailo10h_usb\`) et des mesures réalisées sur le dongle physique `USB\VID_0B05&PID_1D6F\HRT-USB-001`.  
> **Sécurité / périmètre** : aucune tentative de contournement du Secure Boot (`lcs=5`), de falsification de signature ou de flash d'image non signée. Ce document distingue clairement ce qui est **matériellement/cryptographiquement figé** de ce qui est **réellement débridable** par le SDK, le runtime, le compilateur DFC et l'architecture hybride hôte/NPU.

---

## 1. Identité matérielle & chaîne de démarrage vérifiées

### 1.1 Identité du module en direct (HailoRT `5.5.0`)
| Champ | Valeur mesurée |
|---|---|
| Produit USB | `ASUS UGen300 USB-8G` (`VID_0B05&PID_1D6F`, `HRT-USB-001`) |
| Architecture | `HAILO10H` (40 TOPS INT4, 8 Go LPDDR4X) |
| Firmware | `5.5.0 (release,app)` (`is_release=True`, `protocol_version=2`) |
| Source de boot | `BootSource.FLASH` (NOR SPI interne `/dev/mtdblock0`) |
| État de cycle de vie (`lcs`) | **`5` (Production Secure Boot)** — seules les images signées peuvent démarrer |
| DRAM utilisable par les modèles | **`7 408,2 Mo`** (`ram_total_mb`), idle résiduel mesuré **`351–511 Mo`** |
| Bande passante DRAM effective | **`~15,1–15,4 Go/s`** (loi mesurée `tok/s ≈ 15,1 Go/s ÷ taille_HEF`) |
| Horloge NNC (`ClockDomain.NNC`) | Nominal & plafond firmware : **`600 MHz`** (paliers `{300, 450, 600} MHz`) |
| Télémétrie Windows USB | Températures `ts0`/`ts1` et `query_performance_stats()` OK ; `power_measurement` (erreur 13) et `set_throttling_state` (erreur 16) indisponibles |

### 1.2 Pilote hôte Windows (`hailokm_usb.inf`)
- **Pur WinUSB** (`Include = winusb.inf`, `Needs = WINUSB.NT`, aucun driver kernel `.sys` propriétaire — contrairement au PCIe `hailokm.sys`).
- `DriverVer = 10/25/2026,5.5.0.0`, `PnpLockdown = 1`.
- `DeviceInterfaceGUIDs = {5b77c5bd-eccd-565f-b5e8-a710ce9ad166}`.
- Identifiants couverts : `REV_0515` (*USB Loader*), `REV_0100` (*USB AI Accelerator*), générique, `MI_00`, `MI_01`.
- Au branchement, `hailo_usb_service.exe` charge le bootloader/app ; `usb_drv_post_install.ps1` documente explicitement qu'un simple Disable/Enable trop rapide ne réinitialise pas les endpoints bulk — le module doit parfois **quitter le bus USB** (jusqu'à 8 essais dans l'installateur officiel) pour accepter à nouveau les transferts bulk.

### 1.3 Archive de mise à jour firmware (`hailo-update-image-hailo10-usb-dongle.swu`)
- Taille : **`6 927 872` octets**, format `cpio` CRC (`070702`), version `vpu-stability-v1.8.0`.
- **Signature cryptographique** : `sw-description.sig` (`384` octets, RSA-3072/PSS) — vérifiée par `swupdate`.
- **Carte flash NOR A/B (`/dev/mtdblock0`)** :
  - `init-scu-bl` : `hailo15_scu_bl.bin` (`9 160 o` @ `0x0`), `scu_bl_cfg_a.bin` (`44 o` @ `0x5000` et `0x6000`).
  - `copy-a` : `hailo15_scu_fw.bin` (`203 344 o` @ `0x8000`), `u-boot.dtb.signed` (`28 380 o` @ `0x40000`), `customer_certificate.bin` (`2 580 o` @ `0x4F000`), `u-boot-initial-env.bin` (`16 384 o` @ `0x50000`), `u-boot-spl.bin` (`110 012 o` @ `0x54000`), `fitImage` (`6 544 960 o` @ `0x80000`).
  - `copy-b` : `hailo15_scu_fw.bin` @ `0x804000`, `u-boot.dtb.signed` @ `0x83C000`, `customer_certificate.bin` @ `0x84B000`, `u-boot-initial-env.bin` @ `0x84C000`, `u-boot-spl.bin` @ `0x850000`, `fitImage` @ `0x87C000`.
  - Post-install : `update_fw_env.sh` écrit `spl_boot_source=nor` dans l'environnement U-Boot.
- **Environnement U-Boot (`u-boot-initial-env.bin`)** : `board=hailo10-usb-dongle`, `cpu=armv8`, `console=ttyS1,115200n8 earlycon loglevel=8 rootwait debug`, `fitimage_ram_addr=0x88000000`, `fs_ram_addr=0x90000000`, `boot_ram` démarre le rootfs `ext4` en RAM.

---

## 2. Architecture interne du SoC Linux (`core-image-hailo-hailo10-usb-dongle.ext4`)

Image rootfs Yocto **`103 949 312` octets** (blocs `1 024 o`, `101 512` blocs, `25 376` inodes), noyau **`5.15.32-yocto-standard-g4bc1b2b0f8`**, init SysVinit (`/etc/inittab` runlevel `5`).
*(Une seconde image `core-image-hailo-hailo10-usb-dongle-swu.ext4` de `58 406 912` octets est dédiée au mode récupération/mise à jour `swupdate` + `usb-gadget-swu-setup.sh`.)*

### 2.1 Séquence de boot (`/etc/rcS.d` → `/etc/rc5.d`)
1. `S90hailo-usb-current-supply.sh` → **détection du courant USB-C hôte** (voir §2.2).
2. `S50hailo_linux_init.sh` → écrit `1` dans `/sys/devices/soc0/boot_info/boot_success_ap_software` (watchdog de rollback A/B).
3. `S60hailort_server.sh` → source `/etc/default/hailort_server` (`HAILO_SERVER_ADDRESS=usb`), configure le gadget USB FunctionFS et lance en boucle :
   ```bash
   HAILO_PRINT_TO_SYSLOG=1 HAILO_DDR_ACTION_LIST=1 /usr/bin/hailort_server usb
   ```
   et en arrière-plan `/usr/bin/hailort_usb_flicker.sh` (LED GPIO21 via `/sys/class/hailo1x_integrated/h1x/vdma_monitor`).
4. `S99hailo-thermal-service.sh` → lance `/usr/bin/hailo-thermal-engine --loglevel INFO --syslog`.

### 2.2 Découverte majeure : bridage silencieux par le courant USB-C (`/usr/bin/hailo-usb-current-supply.sh`)
Au démarrage, le SoC interroge le contrôleur USB-C **TI HD3SS3220** (bus I2C `0`, adresse `0x47`, registre `0x08` bits `5:4`) et écrit directement dans `/sys/devices/soc0/perf/NN-CORE/nominal_mhz` :

| Mode HD3SS3220 | Limite courant USB-C | Fréquence NN-CORE nominale imposée | Impact LLM mesuré (`Llama3.2-1B`) |
|---|---|---|---|
| `3` | **`3 000 mA`** | **`600 MHz`** | **`10,2–10,5 tok/s`** |
| `1` | **`1 500 mA`** | **`450 MHz`** | **`~8,3 tok/s` (−20 %)** |
| `0` | **`900 mA`** | **`300 MHz`** | **`~5,6–5,8 tok/s` (−45 %)** |

La valeur détectée est également consignée dans `/run/hailo/usb_current_limit_ma`.  
> **Conséquence pratique** : sur un port USB-C limité à 1,5 A ou 0,9 A (ou un hub passif), le firmware bride automatiquement l'horloge NN-CORE **sans message explicite côté hôte Windows**, ce qui explique directement les pertes de performances et drops rapportés par la communauté.

### 2.3 Stack USB Gadget (`hailort_usb_setup.sh`)
- Configure **ConfigFS + FunctionFS** : `/sys/kernel/config/usb_gadget/hailort_usb`, fonction `ffs.hailo` montée sur `/dev/ffs-hailo`.
- Descripteurs officiels : `idVendor=0x0B05`, `idProduct=0x1D6F`, `bcdDevice=0x0100`, **`bcdUSB=0x0320` (USB 3.2 Gen 2)**, classe composite `0xEF/0x02/0x01`, `MaxPower=500`.
- Chaîne USB : `Hailo Technologies Ltd.` / `UGen300 USB AI Accelerator (Hailo-10H)` / `HRT-USB-001`.
- Débit observé :
  - **Upload HEF** (`Llama3.2-1B`, `1 402 Mo` en `3,20 s`) : **`≥ 438 Mo/s`** (prouve a minima un lien **≥ 5 Gbps**, le `10 Gbps` restant à confirmer sous Linux via `/sys/bus/usb/devices/*/speed` dans `run_m1_m3.sh`).
  - **Transferts KV (`save_context/load_context`)** : plafonnés à **`64–75 Mo/s` (save)** et **`42–61 Mo/s` (load)** sur un **blob de taille fixe** (`50,73 Mo` pour Llama3.2-1B même à 81 tokens, `180,47 Mo` pour Qwen3-4B). Sept combinaisons de knobs `HAILO_*` (`kv_knobs.json`) n'ont rien changé : le goulot se situe dans le chemin de sérialisation/copie côté `hailort_server` / SoC, **pas** sur le lien USB.

### 2.4 Mémoire CMA / DMA-BUF (`hailo-cma-usage.sh`, `hailo-dma-usage.sh`)
- Deux heaps CMA déclarés dans le Device Tree : **`cma-hailo_media`** (exposé via `/dev/dma_heap/hailo_media_buf,cma`) et **`cma-linux,cma`**.
- `hailort_server` est lancé avec **`HAILO_DDR_ACTION_LIST=1`** (action lists en DDR).
- **`7 408,2 Mo`** de DRAM utilisables (sur 8 Go LPDDR4X physiques ; le delta ≈ 600 Mo héberge le noyau Linux `5.15.32`, le rootfs en RAM ~100 Mo, `hailort_server` et les pools système).
- Sous soak continu **90 min @ 600 MHz** (`bench/results/soak_power.json`), la DDR reste plate à `~510 Mo`, la température plafonne à `57,4 °C` (seuil throttling ~75 °C jamais atteint), dérive fps = **`0,00 %`**.

---

## 3. Diagnostic des limitations firmware / runtime observées

| Limitation constatée | Origine exacte | Preuve / contournement retenu |
|---|---|---|
| **Impossible de dépasser 600 MHz NNC** | Table d'OPPs SCU signée (`{300, 450, 600}`) + Secure Boot `lcs=5` | `610..3000 MHz` → `HAILO_INVALID_ARGUMENT`. Utiliser le knob pour l'économie d'énergie uniquement. |
| **Firmware custom / rootfs modifié impossible** | `lcs=5`, `sw-description.sig`, `u-boot.dtb.signed`, `customer_certificate.bin` | **Bloqué matériellement** sur un module de production. |
| **`llm.release()` ne libère que ~75 Mo / 1,9 Go** | Bug interne `hailort_server` / gestionnaire de contexte 5.5.0 | Ne jamais appeler `.release()`. Toujours **hot-swapper par respawn worker `os._exit(0)`** (`ugen300/server.py`). |
| **`save_context/load_context` plafonne à 42–75 Mo/s** | Sérialisation/copie interne `hailort_server` + blob fixe | Garder les contextes chauds résidents (`_active_kv_key`, incrémental, VLM hot-image `N3` −57 % TTFT), compresser sur disque (`zlib-1` −57 % à −96 %). |
| **GenAI écrase la Vision en parallèle (`0,6 fps`)** | Arbitrage silicium NN-CORE monopolisé par l'inférence GenAI | **Alterner les phases** (jamais en parallèle), sérialisé nativement par `/v1/ws/live`. |
| **1 seul `LLM`/`VLM` par `VDevice`** | Exclusivité runtime GenAI 5.5.0 (le 2ᵉ → status 6) | `1 LLM + 1 STT + N InferModel` coexistent (`Qwen3-4B + Whisper-Medium` = `7 045 / 7 408 Mo`). |
| **Crash natif `ctranslate2` + `VDevice`** | Conflit runtime natif sous Windows 5.5.0 | Architecture **2 processus** : Worker NPU encode (`npu-ct2`) ↔ Process STT dédié décode en CT2. |
| **2ᵉ `generate()` concurrent tue l'objet LLM** | `HAILO_INVALID_OPERATION(6)` non récupérable côté serveur | Détecté comme erreur fatale dans `_worker_main` → respawn auto (`V3`). |
| **`abort()` absent du `pyhailort` officiel** | Oubli du binding Python (présent en C++ `llm.hpp:281`) | **Résolu (`N1/N2`)** : wheel `pyhailort 5.5.0` recompilé MSVC 14.29 exposant `abort()` (−92,8 % temps SSE). |
| **Mur `2 048 tokens` sur les LLM officiels** | `cache_size` figé dans les `.hef` officiels Hailo | Contournable **uniquement via compilation `.hef` custom** (DFC sain 5.3/5.4 ou attente fix DFC 5.5+). |
| **Dégradation `Kokoro`/`Moonshine`/`LLM >1L` sous DFC 5.5.0** | 3 bugs du compilateur `hailo_ai_sw_suite_2026-10:1` | Voir [docs/DRAFT-forum-report-dfc550.md](docs/DRAFT-forum-report-dfc550.md) et [docs/E2-KOKORO-ENCODER-DFC-5.5.0.md](docs/E2-KOKORO-ENCODER-DFC-5.5.0.md). |

---

## 4. Matrice de débridage : réaliste vs bloqué

| Niveau | Levier | Faisabilité | Gain mesuré ou attendu |
|---|---|---|---|
| **Tier A · Runtime / SDK / C++** | `optimize_memory_on_device=True`, KV snapshots + hot-image VLM, `pyhailort` recompilé (`abort()`), IPC `shared_memory`, `ULTRA_PERFORMANCE` + bindings réutilisés | ✅ **LIVRÉ** | −605 Mo DRAM (4B), TTFT ×2,33–3,70, barge-in −92,8 %, IPC −98 %, `yolov8s` ×3,1 |
| **Tier B · Hybride NPU + ORT INT8 + CT2** | `Whisper-Small/Turbo` : NPU (`b00_05`/`b00_15`) + **ORT Dynamic INT8** (immunisé au sink `b20`) + **CT2 INT8** + dédup floue NFKD ; `Parakeet` natif + pipeline | ✅ **LIVRÉ & MESURÉ** | `Small` **`25–30× RT`** (encoder 88,8 ms/10 s, 3,7× tail), `Parakeet` **`12,7–13,1× RT`** & WER FR ÷2 |
| **Tier C · Compilateur `.hef` custom (DFC 5.3/5.4 ou fix 5.5+)** | `cache_size=4096/8192`, multi-chunk KV (`multi_group_kv.py`, Gemma4-E2B 12 HEFs), `7B INT4/W4A8` (~5,8 Go < 7,4 Go), Kokoro/Moonshine | 🟡 **Bloqué par bugs DFC 5.5.0** | Dépasser `2 048 tokens`, viser `7B` sur 8 Go, TTS/STT custom |
| **Tier D · Firmware / BootROM / Overclock** | Flash firmware non signé, overclock NNC > `600 MHz`, modification `scu_fw` / `hailort_server` sur flash | ❌ **BLOQUÉ (`lcs=5`)** | Impossible sur dongle production sans clé de signature constructeur |

---

## 5. Commandes de diagnostic sûres (lecture seule)

```powershell
# État live du dongle (Windows) — un seul process à la fois
.venv\Scripts\python.exe bench\preflight.py --probe
.venv\Scripts\ugen300.exe doctor

# Inspection d'un HEF sans ouvrir l'USB
.venv\Scripts\ugen300.exe inspect models\genai\Llama3.2-1B-Instruct.hef

# Vérification du binding natif abort()
.venv\Scripts\python.exe -c "import hailo_platform.pyhailort.pyhailort as p; print(hasattr(p.LLMGeneratorCompletion, 'abort'))"
```

Sur Ubuntu (box avec UGen300 branché) :
```bash
bash scripts/linux/run_m1_m3.sh   # M1 img/s·W & tok/s·W + M2 vitesse USB réelle (sysfs) + M3 multi-process SHARED
```

Pour la feuille de route opérationnelle par tickets, voir [NEXT_WORKSTREAMS.md](NEXT_WORKSTREAMS.md).
