# Runbook session Linux — UGen300 sur la box Ubuntu 24.04

> **Contexte** : le module UGen300 bascule du PC Windows vers la box Ubuntu 24.04
> (NucBox M7 Ultra, user `mini`). Le repo est synchronisé par
> `https://github.com/duan78/ugen300-lab` (branche `main`, même historique des deux côtés).
>
> **Objectifs de la session Linux** (dans l'ordre) :
> 1. **Santé** : vérifier la stack 5.5.0 et le module après le branchement.
> 2. **Campagne M1–M3** (chantier 4.1 de `REMAINING_WORKSTREAMS.md`) : watts, vitesse réelle
>    du lien USB, multi-process SHARED — ce que Windows ne peut pas mesurer
>    (`power_measurement` non supporté sur le firmware USB).
> 3. **Validation Linux des unlocks 2027-01-01** : routage STT adaptatif, auto-prefix KV
>    calibré, upscale `out_format`, SigLIP-2 multimodal, voice_qa zéro-torch, endurance —
>    chaque bench sauvegardé en `*_linux.json` pour ne pas écraser les résultats Windows.
> 4. **Comparaison Windows vs Linux** : séparer ce qui vient de la pile HailoRT Windows
>    de ce qui vient du silicium / du lien USB (même HEF, mêmes scripts, deux OS).
>
> Références d'installation (déjà faites lors de la campagne du 19/12/2026, à revérifier) :
> [UBUNTU.md](UBUNTU.md) · [HAILORT-5.5.0-UPGRADE.md](HAILORT-5.5.0-UPGRADE.md).
> État courant du projet (source de vérité unique) : **[`docs/STATUS.md`](STATUS.md)** (archives d'audits : [`UGEN300-AUDIT-5.md`](UGEN300-AUDIT-5.md), [`UGEN300-AUDIT-6.md`](UGEN300-AUDIT-6.md), [`UGEN300-AUDIT-7.md`](UGEN300-AUDIT-7.md), [`UGEN300-AUDIT-8.md`](UGEN300-AUDIT-8.md)).

---

## 0. Avant de débrancher du PC Windows (déjà fait le 2027-01-01, à revérifier)

```bat
cd C:\Users\Arnaud\Desktop\ugen300
git status --short        REM doit être vide (tout poussé)
git log --oneline -1      REM dernier commit connu : 8be078a (README) puis vous
bench\.venv\Scripts\python bench\preflight.py   REM tout OK avant de tirer le câble
```

Fermer tout bench/serveur (le `.LOCK` doit être libre), puis débrancher. Au rebranchement
sur Windows plus tard : `hailo_usb_service` recharge le firmware tout seul (service Automatic),
et `git pull` côté Windows pour récupérer les résultats Linux.

## 1. Sur la box — synchroniser le repo et l'environnement (une fois par session)

```bash
cd ~/ugen300-lab                       # ou export UGEN300_LAB=... si ailleurs (run_m1_m3.sh lit $UGEN300_LAB)
git pull --no-rebase
# tip : les diffs CRLF Windows↔Linux se lisent avec
#   git diff --ignore-cr-at-eol
git log --oneline -1                   # doit montrer le même HEAD que Windows

# venv + bindings 5.5.0 (normalement déjà en place depuis la campagne du 19/12)
[ -x .venv/bin/python ] || echo "créer le venv: voir docs/HAILORT-5.5.0-UPGRADE.md (wheel pyhailort 5.5.0)"
.venv/bin/python -c "from hailo_platform import VDevice; import onnxruntime, ctranslate2, tokenizers; print('env OK')"
# paquets manquants éventuels (profils INFERENCE + STT host) :
.venv/bin/pip install -r requirements.txt        # piné ; numpy/opencv/tokenizers/ctranslate2/faster-whisper/av…
```

## 2. Brancher le module + santé (5 s)

```bash
bash scripts/linux/preflight.sh        # USB 0b05:1d6f/17ab, hailortcli scan, firmware, binding, nb HEF
hailortcli fw-control identify         # Firmware Version 5.5.0 + identité HRT-USB-001 = firmware chargé
bash scripts/linux/usb_autosuspend_off.sh   # l'équivalent Linux du fix LPM Windows : PAS d'autosuspend USB
```

Règles udev (une fois) : `sudo cp scripts/linux/99-hailo-ugen300.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules`
puis débrancher/rebrancher — l'utilisateur `mini` doit pouvoir ouvrir le VDevice sans sudo.

> ⚠️ Les outils 5.3.0 (paquets ASUS publics) **refusent** le firmware 5.5.0 — tout doit être
> en 5.5.0 (voir HAILORT-5.5.0-UPGRADE.md). Si `identify` répond `incompatible` :
> `pkexec hailo_usb_loader fw-update` puis rebrancher.

## 3. Tests unitaires (sans réserver le module)

```bash
.venv/bin/python -m unittest discover -s tests -q     # attendu : 117 tests OK (skipped=2)
```

## 4. Modèles & assets — CE QUE GIT NE PORTE PAS

`models/` et `custom_models/_downloads/` sont **git-ignorés** : `git pull` n'apporte AUCUN HEF.
La box a peut-être encore les siens de la campagne du 19/12 — vérifier d'abord :

```bash
find models -name '*.hef' 2>/dev/null | wc -l
ls custom_models/_downloads/ 2>/dev/null | head -20
ls custom_models/embed_tables/ 2>/dev/null
```

### Ce dont chaque bench Linux a besoin

| Bench | Assets requis (git-ignorés) | Comment les obtenir |
|---|---|---|
| M1–M3 (`run_m1_m3.sh`) | `models/genai/Llama3.2-1B-Instruct.hef` ; `models/zoo_bench/squeezenet_v1.1.hef` | `bash scripts/download_models.sh models` ; squeezenet est **auto-téléchargé** par le script (S3 zoo v5.5.0) |
| STT adaptatif (small/turbo) | `custom_models/_downloads/fw_small_ct2`, `fw_turbo_ct2`, `whisper_small_enc_chunks/b00_05/build/wtsm_enc_b00_05.hef`, `whisper_small_ort/`, `whisper_turbo_enc_chunks/{b00_07,b08_15}/build/*.hef`, `whisper_turbo_tail_onnx/` | **copie depuis Windows** (créés fin 2026, pas sur la box) — voir rsync ci-dessous. **Ou régénérer sur la box** (fait avec succès le 2027-01-01) : `export_small_onnx.py` + `export_turbo_tail_onnx.py` + `export_turbo_stem_ln_onnx.py`, cf. §8 |
| Auto-prefix KV (headline + calibration) | `models/genai/{Llama3.2-1B-Instruct,Qwen2.5-1.5B-Instruct,Qwen3-4B-Instruct-2507}.hef` | `download_models.sh` ou copie |
| Upscale HTTP | `models/vision/spanf_x4.hef` | zoo S3 v5.5.0 hailo10h ou copie |
| SigLIP-2 search | `models/vision/siglip2_b_32_256_image_encoder.hef`, `models/zoo_bench/siglip2_b_32_256_text_encoder.hef` ; tables npz + tokenizer (374 MB) | HEFs : zoo S3 ou copie ; **tables : régénérer sur la box** (réseau, pas de torch requis) : `.venv/bin/python custom_models/export_siglip2_tables.py` |
| voice_qa | assets STT small (ci-dessus) + un LLM genai | idem |
| Endurance | LLM + assets STT turbo | idem |

### Copie depuis le PC Windows (le plus sûr pour les assets custom)

Depuis Windows (PowerShell, `user@box` = `mini@<ip-box>`), pousser uniquement les dossiers requis :

```powershell
cd C:\Users\Arnaud\Desktop\ugen300
scp -r custom_models\_downloads\fw_small_ct2 custom_models\_downloads\fw_turbo_ct2 `
       custom_models\_downloads\whisper_small_ort custom_models\_downloads\whisper_turbo_tail_onnx `
       mini@<ip-box>:~/ugen300-lab/custom_models/_downloads/
scp -r custom_models\_downloads\whisper_small_enc_chunks custom_models\_downloads\whisper_turbo_enc_chunks `
       mini@<ip-box>:~/ugen300-lab/custom_models/_downloads/
scp models\vision\spanf_x4.hef models\vision\siglip2_b_32_256_image_encoder.hef `
       mini@<ip-box>:~/ugen300-lab/models/vision/
scp models\zoo_bench\siglip2_b_32_256_text_encoder.hef mini@<ip-box>:~/ugen300-lab/models/zoo_bench/
scp models\genai\Llama3.2-1B-Instruct.hef models\genai\Qwen2.5-1.5B-Instruct.hef `
       models\genai\Qwen3-4B-Instruct-2507.hef mini@<ip-box>:~/ugen300-lab/models/genai/
```

(À défaut de scp : clé USB — copier la même liste de dossiers. Les 3 LLM HEF peuvent aussi
venir de `scripts/download_models.sh models`.)

## 5. Campagne M1–M3 (chantier 4.1)

```bash
bash scripts/linux/run_m1_m3.sh --minutes 10      # --skip-m1 si pas le temps
```

Produit dans `bench/results/` :
- `usb_link.json` — **M2** : vitesse négociée lue dans `/sys/bus/usb/devices/*/speed`
  (settled enfin le « 10 Gbps » annoncé vs ≥ 5 Gbps prouvé par l'upload HEF côté Windows) ;
- `multiprocess_group_id_linux.json` — **M3** : multi-process `group_id="SHARED"` 1/2/4 process
  (Windows refuse : 2e process → `HAILO_LIBUSB_FAILURE(98)`) ;
- `soak_power.json` — **M1** : `img/s·W` + `tok/s·W` via `power_measurement` (**Linux only**),
  10 min à 600 MHz clock pinée + restore.

Interprétation : comparer `soak_power.json` aux figures Windows (Llama-1B ≈ 10.3 tok/s,
squeezenet ≈ 589 img/s sync) — l'écart dit si le débit est limité par la pile Windows HailoRT
ou par le silicium/lien.

**Résultats session 2027-01-01 (box Ubuntu)** : M2 → lien USB **10 Gbps confirmé**
(sysfs `7-1/speed=10000`, lsusb Bus 007 Dev 003 à 10000M). M3 → multi-process SHARED
fonctionne sous Linux : 1 proc 605 fps, 2×544 fps, 4×420 fps (Windows refusait le 2e
process) — mais le test peut laisser le module figé ensuite (§8, reset par toggle
`authorized`). M1 → `power_measurement` indisponible sur ce firmware USB (erreur 13, §8) :
soak telemetry-only. NB : `run_m1_m3.sh` passait le chemin complet à `--llm` alors que
`bench_soak_power.py` préfixe déjà `models/genai/` — corrigé (passer le seul nom de fichier).

## 6. Validation des unlocks 2027-01-01 sous Linux (suffixe `_linux`)

Tous les benchs acceptent un nom de sortie distinct — **ne jamais écraser les JSON Windows** :

```bash
# 1) STT adaptatif (2.2) — serveur réel, 6 clips, WER + xRT
.venv/bin/python bench/bench_server_stt_npu_ct2.py --stt-backend npu-ct2 \
    --save bench/results/stt_server_auto_small_linux.json
.venv/bin/python bench/bench_server_stt_npu_ct2.py --stt-backend npu-turbo-ct2 \
    --save bench/results/stt_server_auto_turbo_linux.json
# attendu : Small ~24× RT (WER ~9.7 %), Turbo ~15.5× (WER ~7.1 %) — comparer à Windows
# piège connu : ne PAS passer --stt-model au backend turbo (le serveur choisit fw_turbo_ct2 seul)

# 2) Auto-prefix KV (2.1) — headline + calibration 3 modèles
.venv/bin/python bench/bench_auto_prefix_kv.py --save-prefix auto_prefix_kv_linux
.venv/bin/python bench/bench_auto_prefix_kv.py --calibrate --save-prefix auto_prefix_kv_linux
# attendu : headline TTFT ×2.04 forcé ; break-even ~1350 (1B) / ~1120 (1.5B) / ~975 (4B) chars
# la comparaison kv_load Linux vs Windows (≈0.9 s / ≈3.4 s) mesure le plafond KV USB réel (42–75 MB/s)

# 3) Upscale HTTP (3.4)
.venv/bin/python bench/bench_upscale_http.py --save bench/results/upscale_http_linux.json
# attendu : JPEG q95 ~153 ms e2e (Windows) — l'écart dit si la sérialisation/le lien diffèrent

# 4) SigLIP-2 recherche multimodale (3.1) — tables à régénérer si absentes (§4)
.venv/bin/python custom_models/export_siglip2_tables.py     # si npz absent (réseau)
.venv/bin/python apps/multimodal_search.py --index --tag linux
.venv/bin/python apps/multimodal_search.py --validate --tag linux
# attendu : top-1/top-5 100 % sur les 3 requêtes bench

# 5) voice_qa zéro-torch (2.4)
.venv/bin/python apps/voice_qa.py bench/audio/en_30s.wav "Summarize in 3 bullets."
mv bench/results/voice_qa.json bench/results/voice_qa_linux.json
# attendu : torch absent du chemin NPU (assert), WER ~8-9 % sur en_30s

# 6) Endurance 600 MHz (4.2) — 12 min, charge mixte HTTP
.venv/bin/python bench/bench_thermal_endurance.py --minutes 12 \
    --save bench/results/thermal_endurance_600mhz_linux.json
# attendu : 0 erreur/déconnexion, 600 MHz constant (à comparer : la box n'a pas le throttle USB-C Windows)

# 7) Embeddings natifs A/B FLOAT32 vs UINT8 (2.3) — tables à exporter une fois si absentes
#    (les tables .npz sont gitignorées ; ~22 MB minilm + ~178 MB e5, depuis le cache HF)
.venv/bin/python -c "from ugen300.cli import main; import sys; sys.argv=['x','export-embed','sentence-transformers/all-MiniLM-L6-v2','custom_models/embed_tables/minilm_l6_v2_tables.npz','custom_models/embed_tables/minilm_l6_v2_tokenizer.json']; main()"
.venv/bin/python -c "from ugen300.cli import main; import sys; sys.argv=['x','export-embed','intfloat/multilingual-e5-small','custom_models/embed_tables/multilingual_e5_small_tables.npz','custom_models/embed_tables/multilingual_e5_small_tokenizer.json']; main()"
.venv/bin/python bench/bench_embed_native.py    # écrit TOUJOURS bench/results/embed_native_uint8_ab.json
# → sur la box : cp vers embed_native_uint8_ab_linux.json puis git checkout de l'original Windows
# NB : le runbook citait benchmark_embedding_batch.py --save — script mort (il charge l'e5 via
# hailo_platform.genai.LLM → HAILO_NOT_FOUND(61), cassé déjà côté Windows). Le vrai bench est
# bench_embed_native.py. Phases UINT8 = un subprocess par phase (2.3 : F32+UINT8 dans le même
# process crashait 0xC0000409 sous Windows).
```

> Astuce monitoring : Arnaud demande un point d'état **toutes les 5 min** pendant les runs
> longs (calibration ≈ 15-30 min, endurance ≈ 16 min) — `tail -f` du log ou aller-retour sur
> `bench/results/*.json`.

## 7. Synchroniser les résultats vers GitHub

```bash
git add bench/results/*_linux.json bench/results/usb_link.json bench/results/usb_tree.txt \
        bench/results/multiprocess_group_id_linux.json bench/results/soak_power.json
git commit -m "feat(linux): M1-M3 campaign + 2027-01-01 unlocks validation on Ubuntu 24.04"
git push origin main
```

Pousser **après chaque étape** (habitude de travail). Ne jamais `git add -f` (modèles = dizaines
de GB, `.gitignore` denylist). Les `*_linux.json` ne touchent aucun fichier Windows.

## 8. Pièges connus (résumé)

| Piège | Contour |
|---|---|
| Outils 5.3.0 + firmware 5.5.0 | tout en 5.5.0 (debs officiels Hailo, pas les paquets ASUS 5.3.0) |
| `efficientformer_l1.hef` | défectueux partout (crash module + déconnexion USB) — ne pas le lancer |
| 3 HEF HPP `yolov5n/s/m_seg_hpp` | rejetés à configure sous Linux (`HAILO_INVALID_ARGUMENT`, HRPC) — connus |
| autosuspend USB | `scripts/linux/usb_autosuspend_off.sh` à chaque session (l'analogue LPM Windows) |
| un seul process sur le module | sauf M3 qui teste explicitement `group_id="SHARED"` ; sinon `bench/.LOCK` |
| CRLF | lire les diffs avec `git diff --ignore-cr-at-eol` |
| éditer un script bash en cours d'exécution | interdit (offsets corrompus) — écrire un nouveau script |
| mock | la variable est `MOCKUGEN=1` (PAS `UGEN_MOCK`) — sinon un bench ouvre un vrai VDevice |
| ort avant hailo | importer `onnxruntime` avant `hailo_platform` (les scripts du repo le font déjà) |
| resource_tracker POSIX : un process qui ATTACHE un segment shared_memory l'enregistre dans SON tracker ; à sa mort, le tracker `shm_unlink()` le segment du créateur (vitima : `/dev/shm/psm_*` disparaît au restart d'un worker → attach `FileNotFoundError` → requêtes image en fallback base64 vide → `UnidentifiedImageError` 400). | corrigé dans `ugen300/ipc.py` : l'attacher appelle `resource_tracker.unregister()` immédiatement après l'attach (2027-01-01) |
| test WS `test_ws_live_phases_mock` : le loopback Linux coalesce la réponse handshake + la frame `ready` dans un même segment TCP ; l'ancien test avalait les deux et jettait le surplus → hang 120 s sur `ready` | corrigé dans `tests/test_ugen300_audit.py` : le surplus est conservé (`_ws_surplus`) et drainé par `_recv` (2027-01-01) |
| après le test multi-process SHARED de M3, le module peut rester **figé** : toute création de VDevice échoue en `HAILO_OUT_OF_PHYSICAL_DEVICES(74)` alors que `hailortcli scan` liste encore le module et que `fw-control identify` répond | reset logiciel du port : `echo 0 \| sudo tee /sys/bus/usb/devices/7-1/authorized && sleep 3 && echo 1 \| sudo tee /sys/bus/usb/devices/7-1/authorized` — attention `usbreset` (`recover_ugen300.sh`) peut échouer en « No such device found » dans cet état (observé 2027-01-01) |
| `power_measurement` (watts on-chip) **indisponible sur le module USB UGen300** : `HAILO_OPEN_FILE_FAILURE(13)` via `hailortcli measure-power` comme via `ctrl.power_measurement()` — Windows ET Linux | M1 = soak **telemetry-only** (fps/temp/DDR/NNC util + tok/s LLM), pas d'img/s·W ; le « Linux only » de la section 5 était optimiste pour ce firmware USB (constaté 2027-01-01) |
| assets ORT STT (`whisper_small_ort`, `whisper_turbo_tail_onnx`) **régénérables sur la box**, pas besoin de scp depuis Windows | `custom_models/whisper_fr_finetune/export_small_onnx.py` (poids `openai/whisper-small` en cache HF) puis `custom_models/whisper_turbo/export_turbo_tail_onnx.py` + `export_turbo_stem_ln_onnx.py` (téléchargent `large-v3-turbo.pt` ~1,5 Go ; forcer CPU avec `CUDA_VISIBLE_DEVICES=""`) — cosinus INT8 ≥ 0,99 confirmés 2027-01-01 |
| `export_siglip2_tables.py` ne crée pas `custom_models/embed_tables/` (FileNotFoundError à l'écriture du tokenizer) | `mkdir -p custom_models/embed_tables` avant de lancer le script |
| un bench qui démarre son propre serveur (`bench_server_stt_npu_ct2.py`…) se **branche sur le serveur déjà en écoute** du port : un serveur résiduel d'un run crashé fait mesurer silencieusement le MAUVAIS backend (observé 2027-01-01 : un serveur npu-ct2 résiduel a fait tourner le run npu-turbo-ct2 sur le backend small, WER et xRT identiques au run small) | le bench échoue maintenant bruyamment si le port est déjà pris (guard `connect_ex`) ; avant un run : `ps aux \| grep ugen300.server` |

## 9. Si le module se fige

```bash
bash scripts/linux/recover_ugen300.sh      # reset USB logiciel (usbreset), équivalent pnputil /restart-device
hailortcli scan                            # doit revivre ; sinon débrancher/rebrancher (le firmware se recharge via udev+loader)
bash scripts/linux/watchdog.sh             # surveillance continue optionnelle
```

**Échelle de récupération observée le 2027-01-01** (du plus léger au plus lourd) :

1. **Toggle `authorized`** (reset logiciel du port) — dépanne le wedge post-M3 classique
   (`HAILO_OUT_OF_PHYSICAL_DEVICES(74)`, `found: 0`) :
   `echo 0 | sudo tee /sys/bus/usb/devices/7-1/authorized && sleep 3 && echo 1 | sudo tee /sys/bus/usb/devices/7-1/authorized`.
   NB : `usbreset` (`recover_ugen300.sh`) échoue en « No such device found » dans cet état.
2. **Reset du contrôleur xHCI** — si le toggle timeout (« can't set config #1, error -110 »)
   et que les control transfers HailoRT partent en `LIBUSB_ERROR_TIMEOUT(-7)` :
   vérifier d'abord quels bus partagent le contrôleur (`readlink -f /sys/bus/usb/devices/usbN`
   → adresse PCI), puis `echo 0000:e8:00.3 | sudo tee /sys/bus/pci/drivers/xhci_hcd/unbind`,
   `sleep 3`, idem `bind`. **Ne l'unbind que si aucun autre device critique** (disque externe…)
   n'est sur le même contrôleur.
3. **Débrancher/rebrancher physiquement** — après une pluie de SIGKILL sur les workers, le MCU
   Hailo peut rester hung même après un reset xHCI (le device se ré-énumère proprement en
   10 Gbps mais tous les control transfers timeout). Seul un cycle d'alimentation physique le
   relance. Vérification : `hailortcli fw-control identify` doit répondre en < 5 s.

**Prévention** : ne pas SIGKILL en rafale les serveurs bench ; le nettoyage `finally` des benches
tue maintenant l'arborescence proprement sur Linux (`pkill -9 -P` + `kill -9`, portage de
`taskkill /T /F`, 2027-01-01).

**Drop matériel observé le 2027-01-01 15:27** : pendant la phase FLOAT32 de `bench_embed_native.py`
(minilm), le module a quitté le bus USB seul (`usb 7-1: USB disconnect, device number 4`), plus
d'over-current dans le journal. Ni le toggle `authorized` (le nœud 7-1 n'existe plus), ni le reset
xHCI ne le font réapparaître → **replug physique requis**. Symptôme devant le wedge logiciel : ici
le device disparaît de `lsusb`, alors qu'il reste listé (mais hung) dans le cas MCU figé. À
reconnecter et relancer le bench.

## 10. Fin de session — retour sur Windows

1. Pousser les derniers résultats (§7).
2. Débrancher de la box, rebrancher sur le PC Windows : `hailo_usb_service` (Automatic) recharge
   le firmware ; vérifier `hailortcli scan` puis `bench/preflight.py`.
3. Côté Windows : `git pull --no-rebase` pour récupérer les `*_linux.json`, puis comparer
   Windows vs Linux dans `REMAINING_WORKSTREAMS.md` §4.1 (conclusion attendue : Windows vs
   silicium/lien USB).

---

## Checklist express

- [x] Windows : tree propre, tout poussé, module débranché proprement *(fait 2027-01-01)*
- [x] Box : `git pull`, venv OK (`hailo_platform` + ort + ct2 importables), requirements à jour
- [x] `preflight.sh` OK + `usb_autosuspend_off.sh` *(revérifié 2027-01-01 : PREFLIGHT OK, autosuspend -1)*
- [x] `unittest` → 117 OK *(117/117 en 45 s, après tous les correctifs de la session)*
- [x] Assets présents (§4) — régénérés sur la box (exports ORT small+turbo, tables SigLIP + embed minilm/e5) plutôt que scp
- [x] `run_m1_m3.sh --minutes 10` → 3 JSON (usb_link, multiprocess, soak_power) *(commit 2dfcdf5)*
- [x] Unlocks `_linux` : STT ×2, auto-prefix ×2, upscale, SigLIP ×2, voice_qa, endurance *(+ embeddings A/B en bonus, 2a539b4)*
- [x] `git add` + commit + push *(à chaque étape, synthèse §4.1 REMAINING_WORKSTREAMS — 063d779)*
- [ ] Retour Windows : replug, preflight, `git pull`, synthèse comparative *(physique — Arnaud ; la synthèse comparative est déjà écrite dans REMAINING_WORKSTREAMS §4.1)*
