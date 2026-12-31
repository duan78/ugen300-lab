# SOAK_ANALYSIS.md — résultat du soak 600 MHz du 31/12/2026 (Windows, NUCBOX EVO-X2)

Run : `bench_soak_power.py --minutes 30 --sample-s 10 --clock 600 --restore-clock`
(modèle yolov8n, async-16 continu). Données brutes : `soak_power.json` (72 échantillons).

## Ce qui devait être testé

1. La dégradation « irréversible » rapportée sur le forum (thread 19218, HailoRT 5.3.0,
   `cma_alloc -EBUSY` : fps chute de façon monotone à température plate, seul un reboot
   hôte restaure) se reproduit-elle sous 5.5.0 en charge continue ?
2. La mesure de puissance on-chip (`ctrl.power_measurement()`) pour publier img/s·W.

## Résultats (72 échantillons, 0 à 724 s — la charge async n'a jamais ralenti)

| Métrique | Valeur |
|---|---|
| fps (moyenne 1ʳᵉ moitié / 2ᵉ moitié) | **222,8 / 221,7** — aucune dérive monotone |
| fps min / max | 212,9 / 226,8 |
| Température (plateau) | 39 → **50,2 °C** (plateau ~50 °C dès t≈700 s, cohérent avec le soak 19/12) |
| DDR SoC utilisée | stable ~580–596 Mo |
| Horloge NNC | 600 MHz pendant toute la charge |
| `power_measurement` | **indisponible sous Windows** (HAILO_OPEN_FILE_FAILURE 13) — voie Linux uniquement |

## Événement capturé (le résultat le plus utile du run)

**`HailoCommunicationClosedException` au `run_async` à t_s = 724 s (~12 min)** — drop USB
**sec** : aucun signe précurseur dans les échantillons (fps/temp/DDR plats jusqu'au
dernier), le module reste mort ensuite (open renvoie COMMUNICATION_CLOSED en boucle).

- **Ce n'est PAS la signature CMA du forum 19218** (pas de chute progressive) : c'est le
  drop "Communication closed (62)" déjà rencontré sur ce PC en 12/2026 (mémoire : cause
  LPM corrigée — LPM était pourtant à 0 pendant ce run).
- Différence notable avec les campagnes du 16–19/12 (des heures de bench sans drop) :
  celles-ci tournaient **un process par modèle** (sessions de 1–3 min) ; ce soak est le
  premier run Windows avec **~12 min de charge async continue dans un seul process**.
  Piste d'investigation : watchdog `scripts/watchdog.py` en parallèle des futurs soaks
  (il automatise le `pnputil /restart-device`), puis re-run pour mesurer le délai de
  réapparition du drop.

## Recovery après le drop (état au 31/12, 15:20)

- `pnputil /restart-device` en session non élevée : **Accès refusé** (la Scheduled Task
  d'élévation `UGen300Runner` avait été supprimée après la campagne de décembre).
- Windows `sudo` (System32) : **désactivé** dans les paramètres développeur.
- → récupération = replug physique, ou pnputil élevé (UAC), puis `preflight.py --probe`.

## Reste à faire

- Re-run du soak après recovery (idéal : sur la box Ubuntu où `power_measurement` marche,
  ce qui donnera en plus img/s·W et tok/s·W).
- Faire tourner `scripts/watchdog.py` pendant les prochains soaks Windows pour mesurer
  le MTBF de ce drop et automatiser la reprise.


## Run 2 (même jour, 15:14-15:44, après recovery par pnputil élevé) — 30 min COMPLÈTES, zéro drop

`soak_power.json` (179 échantillons @ 10 s, yolov8n async-16, 600 MHz) :

| Métrique | Run 1 (mort à 724 s) | Run 2 (30 min complètes) |
|---|---|---|
| fps 1ᵉʳ/3ᵉ tiers | 222,8 → 221,7 (inachevé) | **221,1 → 221,9 (drift +0,36 %)** |
| fps min/max | 212,9 / 226,8 | 213,1 / 226,2 |
| Temp max | 50,2 °C | **55,5 °C** (montée lente continue, fps intacts — pas de throttling) |
| Drops USB | 1 (Communication closed à 724 s) | **0** |

**Conclusions (2 runs, ~42 min cumulées de charge async continue) :**
1. La signature CMA du forum 19218 (chute monotone) n'apparaît pas sous HailoRT 5.5.0 :
   drift mesuré +0,36 % sur 30 min.
2. Le drop du run 1 est **ponctuel, pas systématique** : le run 2 dépasse largement le
   point de mort (724 s) sans incident. MTBF observé ≥ 42 min de charge continue sur ce
   port ; les prochains soaks (avec watchdog élévé pour la reprise automatique) affineront.
3. La température glisse lentement vers le haut (50 → 55,5 °C sur 30 min) sans effet sur
   les fps — surveiller sur des runs > 1 h si elle continue de monter (seuil throttle ~75 °C).
4. `power_measurement` reste indisponible sous Windows (erreur 13) : img/s·W à mesurer sur
   la box Ubuntu où la sonde du script s'activera automatiquement.
