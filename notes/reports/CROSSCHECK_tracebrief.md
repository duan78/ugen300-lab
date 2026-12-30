# Croisement — tracebrief vs ugen300-lab (lecture 30/12/2026)

Source : https://github.com/livejiaquan/tracebrief (★0, Python, maj
2026-12-19) — `docs/HARDWARE_PLAN.md`, `docs/FACTS.md`,
`data/evaluation/compact/v1/HAILO_COMPATIBILITY.md`. Projet : détection
personne/chariot élévateur (YOLOX-s) + Qwen2-VL-2B sur **un** UGen300
(Hailo-10H 8 Go), décodage et NMS côté hôte. Mesures sur USB, HailoRT
**5.3.2 / firmware 5.3.2**, Python 3.10, Windows 11 — contre nos
**5.5.0** / Linux 24.04.

## Convergence — leurs mesures confirment nos règles

| Règle (notre README, « Runtime rules ») | Preuve tracebrief |
|---|---|
| Un seul processus sur le module | « The second process cannot open the device; TraceBrief refuses it in 0.29 s » |
| Un seul LLM/VLM par VDevice | « Only one GenAI model can run on the device at a time » |
| Alterner, ne pas paralléliser GenAI + vision | Détecteur pendant la génération VLM : **0,37–0,43 FPS** (vs 72–74 solo) ; le VLM garde sa vitesse. Chez nous : vision 0,6 img/s pendant le LLM |
| Parser le buffer `HAILO_NMS_BY_CLASS` brut | « TraceBrief's NMS parser reads the device's raw `HAILO_NMS_BY_CLASS` buffer as HailoRT converts it » — même constat que notre format count-préfixé |
| Quantification INT8 coûte de la précision | Pair recall −1,7 point sur le métal vs ONNX (88,1 % vs 89,8 %) |

## Preuve directe pour l'item P0 n°4 (alimentation USB)

Ils ont mesuré les **deux** régimes sur le même matériel :

| Mesure | 0,9 A (mode dégradé, avertissement HailoRT) | 3 A (port Thunderbolt 4) |
|---|---|---|
| Détecteur batch 1 / batch 8 | 72–74 / 202–205 FPS | **99,7 / 321,5 FPS** |
| Qwen2-VL-2B TTFT / tok/s | 2,54–2,56 s / 4,0–4,1 tok/s | **1,38 s / 6,81 tok/s** |
| look-v2-fast par crop | 3,5 s | **1,92 s** |

À 3 A, leurs tok/s rejoignent la fiche Hailo (7,04 tok/s). **Conséquence
pour nous** : vérifier que notre port délivre 3 A avant de conclure sur la
fiabilité ou les performances — c'est exactement l'hypothèse de
`ugen300-watchdog` (mode dégradé 1,5 A), maintenant corroborée par des
mesures indépendantes. Si notre port est en 0,9/1,5 A, une partie de nos
chiffres est sous-estimée.

## Ce qu'ils ont et nous n'avons pas

1. **`compiler_optimization_level=max`** : plafond de ressources par
   contexte 60 % → 100 % ; leur détecteur passe de **5 → 3 contextes**,
   **+31 % batch 1 / +39 % batch 8** sur le métal, **0** détection
   différente sur 1 079 frames. Technique directement applicable à nos
   HEFs multi-contextes (table « USB context-switch ≈ 64 contexts »).
2. **HEF custom réellement compilé et évalué** (YOLOX-s, DFC 5.3.0,
   SNR par head ≥ 20,1 dB, porte 10 dB, AP50 sur site réel LOCO 0,353 vs
   0,362 ONNX). Notre travail custom se limite à MobileNetV4-Conv-Small ;
   leur protocole (critères pré-enregistrés, `FACTS.md` généré par script
   + `test_facts.py` qui vérifie chaque chiffre) est plus rigoureux que
   notre table manuelle — notre `bench/check_readme_numbers.py` va dans
   leur sens.
3. **Verdict d'abord, description ensuite** (`look-v2-fast`) : réponse en
   deux mots pour le verdict (3,5 s/crop), description détaillée seulement
   pour les candidats retenus. Patron applicable à notre `voice_qa.py` /
   pipeline de détection.
4. **Swap GenAI fragile** : après un swap VLM → Qwen2.5-1.5B HEF, le VLM
   « failed to load again after the LLM in 7 of 7 recorded swaps » ; et
   le LLM 1,5 B officiel passe **0/20** des contrôles sources (52,7 s /
   draft à 4,11 tok/s). Renforce notre prudence sur les HEF GenAI
   officiels petits modèles.

## Divergences à noter (pas des erreurs, des contextes différents)

- **Qwen2-VL-2B 4,0–6,8 tok/s** (eux, selon le régime d'alim) vs notre
  **Qwen3-VL-2B/4B : TTFT 1,5 s, 5 tok/s** — modèles différents
  (Qwen2 vs Qwen3) et conditions d'alimentation non documentées côté
  notre table. Ne pas comparer sans préciser les deux.
- **HailoRT 5.3.2** chez eux (version « ASUS-supported » pour l'UGen300
  sur Python 3.10) vs **5.5.0** chez nous. Ils ont vérifié les appels
  contre les sources Python 5.3/5.4/5.5. Notre upgrade 5.5.0 est donc
  documenté comme un dépassement de la version supportée officiellement.
- **NMS côté hôte** chez eux (host NMS dans le chemin mesuré) vs **NMS
  intégrée au HEF** chez nous (yolov8n). Leurs FPS batch incluent le
  NMS Python ; nos 130 img/s batch 8 sont « NMS on-chip » — avantage
  structurel pour nous sur ce point.
- **Modèles non comparables** : leur détecteur est fine-tuné
  personne/chariot (2 classes, confiance 0,40) ; nos chiffres sont COCO
  80 classes.

## À retenir pour ugen300-lab

1. Vérifier l'alim du port (3 A) — priorité P0 n°4, preuve indépendante
   acquise.
2. Tester `compiler_optimization_level=max` sur un HEF multi-contextes
   existant (ex. yolov8s : 3 contextes) et mesurer le gain.
3. Adopter le pattern « verdict d'abord » dans `apps/voice_qa.py`.
4. Ne pas comparer les tok/s VLM sans préciser le régime d'alimentation.
