# Ressources externes — UGen300 / Hailo-10H

Recherche GitHub + forum Hailo Community du **29/12/2026**. Pour chaque
ressource : ce qu'elle est, ce qui est **prouvé** (mesuré par un tiers sur
vrai matériel), ce qui ne l'est **pas**, et l'intérêt pour ce repo.

> Contrainte permanente : l'UGen300 décroche de l'USB sous charge (2 crashs
> observés ici). Tout ce qui exige une inférence soutenue attend le retour de
> la carte — **rebranchement = Arnaud uniquement**. Aucun résultat ci-dessous
> n'est présenté comme testé chez nous tant qu'il n'a pas été mesuré ici.

---

## 1. Stabilité de la carte (prioritaire)

### `a96020183/ugen300-watchdog` ⭐ à adopter en premier
Lib Python + outil de diagnostic. Deux pièces :

- **`ugen300_watchdog`** : tout le code qui touche à la puce vit dans un
  **sous-processus** isolé. Si un appel dépasse son budget → on tue le child,
  on bascule sur un **modèle CPU**, on redémarre la puce en arrière-plan.
  API : `ChipProcess`, `Supervisor` (hedge / offload / health), `Watch`.
  `pip install git+https://github.com/a96020183/ugen300-watchdog`.
- **`hailo_doctor`** : diagnostic **lecture seule** (`python3 -m hailo_doctor`,
  `--run <cmd>`, `--text error.txt`, pipe `dmesg`) — device, driver, versions,
  firmware, logs. À lancer au premier crash, sans toucher à la carte.

**Prouvé** (mesures de l'auteur, 1 seul vrai UGen300, Windows 10, HailoRT
5.3.2, port USB-C 1,5 A) :
- 2 runs d'1 h → **29 kills/heure** (pas 58 : le README additionne les deux
  heures ; `docs/watchdog.md` détaille 29/h chaque heure) ;
- **1 drop USB imprévu** à 28 min dans l'heure 2 : `HAILO_COMMUNICATION_CLOSED
  (62)` puis `LIBUSB_ERROR_IO` — **exactement nos codes d'erreur** ;
- **687 622 appels, 0 perdu** ; retour de la puce 1,2–2,0 s (LLM Qwen2-1,5B :
  reload 9,8–10,8 s) ; température max 44,5 °C (pas thermique) ;
- YOLOX-Tiny : 10,4 ms/appel. **« Some USB-C ports only give 1.5 A »** → mode
  dégradé connu.

**Non prouvé ici** : rien n'a été testé sur Linux/UGen300 par nous. Le code
est **alpha**. À intégrer à `bench/` et à `apps/`, pas à prendre pour acquis.
Leur doc cite d'ailleurs notre `docs/HAILORT-5.5.0-UPGRADE.md` comme preuve
d'upgrade 5.3.0 → 5.5.0 réussie.

### `realzombiegeek/ugentop`
Moniteur terminal style btop pour l'UGen300 sur **Linux**, stdlib Python
uniquement, sans root. Affiche charge NPU, température, RAM module, CPU,
lien PCIe, erreurs, versions, programmes utilisant la carte. Testé sur un
UGen300 M2 avec HailoRT 5.5.0. Installation = clone + lancer, aucune
compilation. **À utiliser dès le retour de la carte** pour corréler les
crashs (température / erreurs / programme fautif).

### `jgarverick/ugen300-tui`
Client TUI pour l'UGen300. Moins prioritaire que `ugentop` (duplication
fonctionnelle), à jeter un œil si besoin d'une interface de contrôle.

---

## 2. LLM — compiler ses propres modèles

### `l-nmch/hailo-10h-llm-compiler` (mis à jour le 29/12)
Pipeline **ouvert et reverse-engineeré** pour compiler un LLM Hugging Face
vers un HEF Hailo-10H et le servir via `hailo-ollama`. Validé sur
**TinyStories-LLaMA2-25M** (DFC **5.3.0**) : génération cohérente mesurée
sur vrai Hailo-10H. Modèles plus gros : compilent, mais **fidelity gap**
documenté. **Hors support, expérimental** — l'auteur le dit lui-même.

**Notre position** : `custom_models/llm_compiler/` est **plus avancé** —
dissection du backend GenAI interne de DFC **5.5.0** (QuaROT, GPTQ, Saitama,
`mirror(...)`, `spatial_reshape(collapse=True)`, `duplicate_llm_to_network_groups.py`),
et **SmolLM2-135M compilé et mesuré** (`bench/results/custom_hf_smollm2_4L.json` :
HEF 17,42 Mo, 13,53 ms, cos 0,9305 vs HF FP32). Ce repo public sert de
référence externe / relecture croisée, pas de remplacement.

### `XtendedGreg/raspberrypi-hailo-10`
Script d'installation de LLMs pour Hailo-10H sur RPi AI HAT+ 2. Cible PCIe,
pas USB — peu utile ici, sauf comme liste de modèles officiels testés.

---

## 3. Frigate + Hailo-10H — ça marche, mais PCIe uniquement

### `mikehailodev/frigate-hass-addons-h10` + `msorenss/hailo-frigate-standalone`
Add-on HA Frigate + Hailo-10H : image Frigate officielle avec HailoRT 5.2.0
(→ 5.5.0 dans le scaffold standalone), driver `hailo1x_pci`, nœud
`/dev/hailo0`, type de détecteur `hailo8l` (auto-détection 10H) ou
`hailo10h` (scaffold). **Vérifié 2026-12-06** : Frigate 0.18.3 + HailoRT
5.5.0, inférence live sur 3 caméras, **~37 ms**.

**Limite décisive** : prérequis = **HAOS avec driver `hailo10h-pci` et
firmware**, **Raspberry Pi 5 + AI HAT+ 2 (PCIe)**. L'UGen300 est **USB** —
le plugin ne vise pas `/dev/hailo0` USB. **Question ouverte, non prouvée** :
un plugin détecteur Frigate peut-il tourner contre un UGen300 USB (passer la
puce dans le conteneur, HailoRT 5.5.0 USB) ? À investiguer, **pas à
présenter comme fonctionnel**.

Le forum source : `community.hailo.ai/t/hailo-10h-on-home-assistant-edge-ai-home-automation/19082`
(6 posts, 3 571 vues).

---

## 4. Détection / vision custom

### `eulercodes/yolo2hef-detect` et `eulercodes/yolo2hef-segment`
Pipeline complet YOLOv8/YOLO11 → HEF Hailo (train → prune → ONNX → calib →
parse → INT8 → éval émulateur → compile → bundle), cible 10H incluse.
**Alpha, jamais validé sur vrai DFC ni vrai matériel** (CI sur données
synthétiques + export Ultralytics). Utile pour un modèle **spécifique
animaux** (chat/chien/oiseau) plutôt que COCO générique — mais à valider
de bout en bout avant tout usage.

### `hailocs/hailo-whisper`
Conversion/déploiement de Whisper (tiny, base…) pour Hailo-8 et Hailo-10H.
À comparer avec notre pipeline Whisper (hybrid NPU+CPU documenté dans le
README) — pas de gain prouvé a priori.

---

## 5. Use cases réels (à miner, pas à copier)

- **`livejiaquan/tracebrief`** — finaliste ASUS UGen AI League 2026 (19/12) :
  scan nocturne de vidéos CCTV d'entrepôt sur **un seul UGen300** pour
  repérer les approches dangereuses chariot/piéton, rapport le matin.
  Apache-2.0. `docs/HARDWARE_PLAN.md` = mesures sur le matériel — à lire
  pour croiser nos chiffres.
- **`Rober1208/sayguard`** — sécurité au travail temps réel sur UGen300.
- **`geoffreysugs/recallplug`** — mémoire de workspace déchargée sur UGen300.
- **`erp0917-stack/ugen300-claw-models`** — fichiers de modèles pour
  « ASUS UGen300 Claw ».
- **`martincerven/hailo_learn`** (★29) — exploration Hailo 10H, bonne source
  d'idées de tests.
- **`mayukh4/jansky`** — agent vocal always-on sur RPi 5 + AI HAT.
- **`papple23g/ugen300-translation-report`** — rapport de recherche
  traduction UGen300 (README introuvable via l'API, à ouvrir dans le
  navigateur).

---

## 6. Ce qui n'a PAS bougé (vérifié le 29/12/2026)

- **HailoRT v5.5.0 (28/10/2026)** = dernière release. On est à jour.
- **Hailo model zoo v5.5.0** = dernier travail significatif (scripts de
  performance). Pas de nouveaux modèles de détection au-delà de ce qu'on a
  déjà téléchargé (`models/zoo_bench/`, 231 HEF).
- **Frigate upstream** : la PR Hailo-10H (#22916, HAT+ 2) est **fermée sans
  fusion** — pas de support natif. Le support existe uniquement via les
  plugins communautaires ci-dessus (PCIe).
- Couverture locale : seuls **`yolo11s_kitti`** et **`big_512p`** sont
  téléchargés mais jamais testés (0 fichier résultat). Tout le reste a au
  moins un résultat.

---

## Règle d'usage de ce document

Rien de ce qui est « non prouvé ici » ne doit être annoncé comme fonctionnel
dans le README ou les rapports tant qu'il n'a pas été mesuré sur notre
machine. Citer les repos externes par lien, jamais copier leur code sans
vérifier la licence.
