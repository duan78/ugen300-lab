# Roadmap — tirer le maximum de l'UGen300

Priorités pour compléter ce repo. Chaque item est marqué :

- **🖥️ sans carte** : faisable maintenant (device USB absent, rebranchement
  = Arnaud uniquement) ;
- **🔌 carte requise** : attend le retour de l'UGen300, inférence mesurée
  seulement.

Source des avenues externes : [`docs/EXTERNAL_RESOURCES.md`](EXTERNAL_RESOURCES.md).

---

## P0 — Fiabilité (le problème n°1)

### 1. Intégrer le pattern watchdog — ✅ validé (30/12)
Pattern `a96020183/ugen300-watchdog` intégré : isolation child-process +
budget par appel + retry, fallback CPU côté pipeline. **Validé sur le
métal** : `nest-detection` — 3600 appels / 1 h, 100 % puce, 0 erreur, 0
restart (rapport `results/watchdog_validation_20261231_114143.json`) ;
`bench/bench_vision.py --isolated` — yolov8s 18,80 ms / 53,2 img/s /
129,9 batch 8 (identique à la mesure directe). Reste : appliquer le même
flag `--isolated` aux autres scripts de bench au fil des campagnes.

### 2. Monitoring `ugentop` (🖥️ box Ubuntu uniquement — cloné dans `_dl/ugentop`)
`ugentop` est une TUI **Linux-only** (`termios`) : ne tourne PAS sous Windows.
Cloné le 2027-01-01 ; à lancer **sur la box** (module branché, stdlib seule :
`python3 _dl/ugentop/ugentop`) lors de la prochaine session Ubuntu, pour
corréler crashs/température/lien USB. Ajouter les lectures typiques à
`docs/UBUNTU.md` (section « si la carte décroche »).

### 3. `hailo_doctor` au premier crash — ✅ outil validé sous Windows (01/01)
Source : `a96020183/ugen300-watchdog` (cloné `_dl/ugen300-watchdog`), lançable
depuis notre venv : `PYTHONPATH=_dl/ugen300-watchdog .venv/Scripts/python.exe -m hailo_doctor`
(read-only, `--run <cmd>`, `--text error.txt`). Sortie archivée :
`notes/logs/hailo_doctor_2027-01-01.txt` — verdict « No problem found »
(hailo10h / HailoRT 5.5.0 / fw 5.5.0 cohérents). À relancer et archiver au
premier crash avant toute spéculation.

### 4. Alimentation USB (physique — Arnaud)
Vérifier que le port utilisé délivre **3 A** et non 1,5 A (cas documenté
par `ugen300-watchdog` : mode dégradé / déconnexions). Hub alimenté en
repli. À tester avant de conclure sur la fiabilité de la carte.

---

## P1 — Compléter la couverture mesurée

### 5. Tester les 2 modèles téléchargés mais jamais mesurés (🔌 carte requise) — ✅ fait 29/12
- `models/community/yolo11s_kitti.hef` — **INCOMPATIBLE** : `parse-hef` = HAILO8L/HAILO8 uniquement, jamais chargeable sur HAILO10H. Ce n'est pas un oubli, c'est un mismatch d'architecture. Fermé.
- `models/community/big_512p.hef` — **mesuré** (`bench/results/probe_big_512p.json`) : 512×512×4 → 512×512×1, 9,5 ms, transforme grayscale/amélioration (corr 0,977 avec la luminance). Finalité exacte non documentée.
- Bonus : format de sortie NMS de `yolov8n` déterminé et validé sur la carte (`bench/results/probe_yolov8n_nms.json`) — count-préfixé par classe, champs bruts [y_min, x_min, y_max, x_max, conf].

### 6. Frameworks « advanced » — ✅ marqués expérimentaux (29/12)
`bench/advanced_cache.py`, `bench/advanced_optimizer.py`,
`bench/batch_processor.py`, `bench/performance_monitor.py`,
`bench/hardware_optimizer.py` : tests unitaires présents mais **aucun
résultat mesuré** dans `bench/results/`. Décision : marqués
*expérimental* dans le README (pas de code « aspirational » présenté
comme fonctionnel) ; validation sur carte = chantier ultérieur.

### 7. LLM compiler : pousser la comparaison (🖥️ doc + 🔌 compile)
- ✅ Relire `l-nmch/hailo-10h-llm-compiler` (DFC 5.3.0, TinyStories) contre
  notre dissection DFC 5.5.0 — fait 30/12 : écarts documentés dans
  `custom_models/llm_compiler/COMPARISON_l-nmch.md` (bug softmax SDK,
  recette Finding 7, layout KV-cache, seuil hidden≥576, …) ;
- 🔌 Compiler un modèle plus gros que SmolLM2-135M (ex. SmolLM2-360M /
  Qwen2-0.5B) et mesurer cos/MAE vs HF FP32. La limite de 2 048 tokens est
  logicielle (`cache_size` dans `duplicate_llm_to_network_groups.py`) :
  tester un `cache_size` supérieur si le DRAM le permet.

---

## P2 — Avenues externes à éprouver

### 8. Frigate + UGen300 USB (🔌 + conteneur — question ouverte)
Les add-ons Frigate + Hailo-10H existants visent **PCIe/AI HAT+**
(`/dev/hailo0`, `hailo1x_pci`). Investiguer si un plugin détecteur Frigate
peut tourner contre un UGen300 USB (HailoRT 5.5.0 USB dans le conteneur).
**Hypothèse, pas un résultat** : à tester en laboratoire, jamais à annoncer
comme fonctionnel avant mesure. Si échec, documenter pourquoi.

### 9. Détecteur animaux custom via `yolo2hef` (🔌 + DFC)
Pipeline `eulercodes/yolo2hef-detect` (alpha, non validé sur matériel) :
entraîner un YOLOv8/YOLO11 finement ciblé animaux (chat/chien/oiseau) plutôt
que COCO. Valider de bout en bout avant usage ; comparer mAP et latence à
`yolov8n`/`yolo26n`.

### 10. Croiser `tracebrief` — ✅ fait 30/12
`notes/reports/CROSSCHECK_tracebrief.md` : convergence sur nos règles
(mono-process, 1 GenAI, pas de parallélisme), preuve directe pour
l'alim 3 A (0,9 A = mode dégradé), et technique
`compiler_optimization_level=max` (5 → 3 contextes, +31/39 %).

### 11. `hailocs/hailo-whisper` (🔌 carte requise)
Comparer les HEF Whisper tiny/base de ce repo à notre pipeline hybride
NPU+CPU (WER FR 11–21 % à 3,4–4,9× RT). Ne garder que si supérieur.

---

## P3 — Hygiène du repo

- [x] Détacher les fichiers générés (`automation_log.txt`, `summary.html`,
  `AUTOMATION_REPORT.md`) et les ignorer — fait 29/12.
- [x] Archiver les rapports datés `UGEN300_*.md` dans `notes/reports/` —
  fait 29/12 (23 fichiers, chemins des tests corrigés).
- [x] Ranger les scripts de test racine dans `bench/` — fait 29/12.
- [x] Ajouter une section « Ressources externes » au README pointant vers
  `docs/EXTERNAL_RESOURCES.md` et cette roadmap — fait 30/12.
- [x] Revue des 88 scripts `bench/` : inventaire classé dans `bench/SCRIPTS.md` (aucun doublon supprimé : les scripts de campagne ont produit les 393 JSON),
  frameworks non mesurés marqués *expérimental* — fait 30/12.
- [x] Une seule source de vérité pour les chiffres : `bench/check_readme_numbers.py`
  recalcule les valeurs canoniques depuis `bench/results/` et vérifie le README
  (11/11 OK au 30/12) — audit initial fait 30/12.

---

## Ce qu'on ne fera pas

- **Aucune génération d'image** : structurellement impossible sur le
  Hailo-10H (vérifié, voir `notes/reports/` et le README).
- **Aucune promesse d'autonomie** : tant que le watchdog n'est pas validé,
  toute détection continue peut s'arrêter sur un drop USB.
- **Aucun fine-tune sur le CPU de la machine** : les compilations LLM se
  font sur le V100 / DFC, pas sur le NUC.
