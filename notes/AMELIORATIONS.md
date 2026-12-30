# AMELIORATIONS.md — propositions d'amélioration et d'optimisation par sujet

> **Principe directeur (16/12/2026)** : le projet est **agnostique du CPU/GPU de la machine
> hôte**. La cible est une **configuration minimale** (hôte 4 Go RAM / USB 3.0, ex. Raspberry
> Pi 4 — le module UGen300 est *bus-powered*, 2,5 W < 4,5 W d'un port USB 3.0, et embarque
> ses propres 8 Go de LPDDR4X). **Tout le calcul IA doit tourner sur le module UGen300** ;
> l'hôte ne fait que de l'I/O et du pré-traitement léger (resize, VAD par énergie, découpage).
> Les pistes « host puissant » (faster-whisper sur iGPU ROCm, CPU 16 threads…) sont des
> **fallbacks hors périmètre**, notées [H] et jamais prioritaires.

Document de travail : pour **chaque test, chaque sujet et chaque composant de ce dépôt**,
ce qui existe aujourd'hui et ce qui pourrait être fait de mieux ou en plus — tests plus
profonds, meilleure qualité/pertinence des mesures, performances des modèles, compilation,
exploitation du module. Rien ici n'est encore fait : ce sont des pistes, classées par sujet.

Conventions : les chemins sont relatifs à la racine du projet. « Module » = ASUS UGen300 USB
(Hailo-10H, 8 Go). Les mesures de référence sont dans `bench/results/REPORT.md`,
`MASTER_UGEN300_REPORT.md` et `FRONTIER_REPORT.md`.

> **Voir aussi `AUDIT_APPROFONDI.md`** (même dossier) : audit externe par recherches web
> croisées avec l'état du dépôt — challenges sourcés, revus sous l'angle module-first.

---

## 0. Transverse — outillage du dépôt, reproductibilité, host minimal

**Ce qui existe** : `README.md`, `JOURNAL.md`, `bench/run_all.py` + `bench_common.py`, 204 JSON
de résultats, `.gitignore` en liste noire, dépôt distant `duan78/ugen300`.

**Propositions** :

- **Preflight automatique avant tout bench** : `bench/preflight.py` vérifie en 5 s
  (a) `powercfg` USB 3 Link Power Management = 0 (AC + batterie), (b) `hailo_usb_service`
  automatique + tournant, (c) aucun autre processus ne tient le module (lock file
  `bench/.LOCK`), (d) `C:\Program Files\HailoRT\bin` dans le PATH, (e) **hôte minimal OK** :
  RAM hôte ≥ 2 Go libres, port USB 3.0 accepté (5 Gbps) avec batch augmenté.
- **`requirements.txt` figé** pour `.venv` (hailort, opencv, numpy… versions exactes).
- **Script d'installation from-scratch** `scripts/setup_from_scratch.ps1` : pilote →
  provision → venv → modèles → smoke test.
- **Smoke test 2 min** (`bench/smoke.py`) : 1 modèle vision + 1 prompt LLM court.
- **Cible « host minimal » documentée** : un profil `bench --host minimal` qui suppose
  USB 3.0 5 Gbps (~600 Mo/s) au lieu de 10 Gbps (~1,2 Go/s) et 4 Go de RAM hôte —
  tous les benchs doivent produire leurs résultats dans ce profil aussi.
- **Commits en attente** : `git status` montre des fichiers modifiés/non suivis à pousser.
- **Centraliser les logs** de la racine vers `notes/logs/`.
- **Schéma JSON des résultats** + validateur pour les 204 JSON.
- **Prédicteur de perf embarqué** : `bench/predict.py` applique les lois mesurées
  (tok/s ≈ 14 Go/s ÷ taille .hef — cohérent avec les 17 Go/s peak de la LPDDR4X-4267 ;
  +12–25 ms/appel USB synchrone ; plafond DRAM ≈ 6,8 Go ; plafond ~3 B params en INT4/8 Go).

---

## 1. Installation et stabilité du module (`scripts/`, `_dl/`)

**Ce qui existe** : HailoRT 5.5.0 + firmware 5.5.0, cause racine des crashs (USB 3 Link Power
Management), `pnputil /restart-device`, watchers de rebranchement.

**Propositions** :

- **Watchdog de santé** : toutes les 60 s un appel léger ; en cas de `Communication closed`
  → `pnputil /restart-device "USB\VID_0B05&PID_1D6F\HRT-USB-001"` automatique.
- **Preflight powercfg** + **Device Manager** : décocher « allow the computer to turn off
  this device » sur **chaque hub USB** ; sur lien PCIe (futur), ASPM off.
- **Test de vieillissement** : 60 min idle puis inférence — vérifier l'absence de
  `Communication closed` (issue D3 wake documentée côté Linux via `no_power_mode=Y`).
- **Matrice de compatibilité** firmware × HailoRT dans `notes/memoire/`.
- **Alimentation** : le module est bus-powered (2,5 W typ, < 4,5 W USB 3.0) — aucune alim
  externe ; documenter qu'un hub USB non alimenté suffit, utile en config minimale.

---

## 2. Bench vision — latence USB cachée par async et batch

**Ce qui existe** : 24 modèles `models/vision/` + 109 du zoo, latence/throughput synchrone
et lot de 8, entrées = bruit aléatoire (accélérateur seul).

**Propositions** :

- **Async + pipelining (prioritaire)** : utiliser `run_async(bindings)` + `job.wait()` avec
  **plusieurs bindings** et soumettre les jobs avant la fin du précédent — jusqu'à
  **64 frame sets in-flight** en mode scheduled. C'est le levier standard pour cacher les
  12–25 ms USB. Mesurer img/s en pipeline profond vs synchrone vs lot de 8, sur USB 3.0
  5 Gbps (profil minimal) et 10 Gbps.
- **Batch > 8** : 16/32 pour trouver le plateau (table de context-switch ~64 contextes).
- **Vraies images + pré/post-traitement host** : COCO val2017 (`custom_models/_downloads/`),
  mesurer séparément resize/NMS/décodage (le vrai goulot en production sur host minimal).
- **Un seul HEF multi-network-groups** : compiler plusieurs petits modèles dans un seul
  `.hef` (network groups) pour switcher sans recharger — réduit le context-switch.
- **Précision fonctionnelle** : mAP COCO val, WER OCR sur jeu réel (aujourd'hui seul le
  custom a un contrôle via `check_hef.py`).
- **Thermique** : `hailortcli ... --measure-temp` pendant un bench long — throttling
  ~75 °C (plateau 73–74 °C observé) ; un thread forum rapporte une dégradation
  irréversible (125 → 41 fps) en usage continu USB → à monitorer.
- **Conso** : 2,5 W typ (16 TOPS/W INT4, 8 INT8) — wattmètre USB pour publier img/s/W.

---

## 3. Bench LLM — tout sur le module, contexte et mémoire

**Ce qui existe** : 8 LLM mesurés (prefill/TTFT/decode/global), sonde FR 34 questions,
context-scaling + needle jusqu'à ~2 777 tokens, JSON strict.

**Propositions** :

- **Contexte > 2 048** : la limite est dans `hailo-config.json` embarqué dans le `.hef`
  (`max_context_capacity`) **et** dans `cache_size` du `.alls`. Le patch hex est déconseillé
  → recompiler via le proto-compilateur (presets 4k/8k déjà générés) + YaRN RoPE scaling.
  Refaires le needle test à 4k/6k.
- **Modèles 1–3 B uniquement** : plafond ~3 B params INT4 en 8 Go (loi 14 Go/s cohérente
  avec les 17 Go/s LPDDR4X). Mistral-7B (14 Go) ne tiendra pas — à confirmer.
- **Sliding window** (`sliding_cache_size` Mistral/Gemma) pour un contexte long effectif
  avec KV-cache borné (Qwen3-4B tient déjà 5/5 à 2 777 tokens en KV glissant).
- **Speculative decoding on-device** : draft = SmolLM2-135M custom (déjà compilé,
  4 729 tok/s prefill) + target 1.5B sur le même VDevice — mesurer le taux d'acceptation.
- **Sonde FR externe** (sous-ensemble FLORES/XNLI) en plus des 34 questions maison ;
  perplexité on-device si logits exposés (gap confirmé côté Hailo : pas de logits).
- **JSON sans contrainte** : mesurer le taux de retries (parse → re-génère) dans
  `bench_genai_limits.py --json-tools` ; function-calling model comme voie structurée.

---

## 4. Bench VLM — 100 % module

**Ce qui existe** : Qwen2-VL-2B, Qwen3-VL-2B/4B mesurés ; vlm-deep sur 3 images synthétiques.

**Propositions** :

- **`optimize_memory_on_device=True` systématique** (Qwen3-VL-4B coupe le module sinon).
- **Images réelles variées** (factures, photos, écrans) + résolutions d'entrée testées.
- **Pré-traitement image minimal côté hôte** : un simple resize OpenCV suffit ; le VLM
  gère le reste on-device.

---

## 5. Bench STT / Whisper — module d'abord, host en fallback [H]

**Ce qui existe** : 4 Whisper officiels sur le module (RTF, WER, 6 clips FR/EN), scaling,
penalty, turbo chunké hybride/100 % HEF.

**Règle module-first** : par défaut **tout sur le module** (Whisper-Medium = seul correct
en FR à 1× RT). Le host (faster-whisper CPU/iGPU) n'est un fallback [H] que si le module
est indisponible — hors périmètre prioritaire.

**Propositions (sur le module)** :

- **QuaRot/SpinQuant sur les blocs 16–31** du turbo chunké (sink ±278 au bloc 20) :
  **verdict 17/12 = bloqué en l'état** (voir §9). Cause racine : cosinus raw aplati
  dominé par les ~5 canaux du sink (cos 0,99 trompeur) ; en per-tensor INT8 le bulk
  (~1) est noyé (cos standardisé par token 0,2 dès b20) → post-ln cos 0,05, WER 100 %.
  FP16 (a16_w16/a16_w8) impossible sur cible « mercury » (precision_change sur Add non
  supporté, LN decomp crash en 16 bits, per-channel activations inexistant).
- **Whisper-Small fine-tuné français** : LoRA r=16 sur FLEURS FR (3 193 clips, ~9 h,
  `custom_models/whisper_fr_finetune/finetune_whisper_small_fr.py`) — **en cours 17/12**
  (smoke : WER 24,8 % après 16 échantillons). Puis chunks HEF encodeur/décodeur.
  Cible : WER FR < 19 % (Medium) à > 1× RT.
- **VAD 100 % module** : `yamnet.hef` (zoo_bench) classe 521 événements audio incl. parole
  → VAD on-NPU ; sinon VAD par énergie pure (numpy, quasi gratuit même sur host minimal).
  Le VAD reste le seul levier proportionnel identifié côté module.
- **Chunks 10 s + head_groups=4** (déjà en place) ; tester des chunks plus fins (4 blocs)
  et un décodeur 2 couches (157 ms/tok → plus rapide).
- **Whisper-Small fine-tuné français** : LoRA sur MLS/CommonVoice FR (WER ~9,65 publié),
  puis compilation via `hailocs/hailo-whisper` (DFC 5.x, chunks encodeur/décodeur) —
  piège connu : erreur de kernel shape MatMul à l'export. Cible : WER FR < 19 % (Medium)
  à > 1× RT.
- **Pénalités** : `repetition_penalty` 1,1–1,3 + `condition_on_previous_text=False` +
  seuils `no_speech` / `compression_ratio` 2,4 dans `bench_whisper_penalty.py`.
- **Plus de langues** : ES/DE/IT sur les mêmes textes.

---

## 6. Concurrence, DRAM, contextes — un VDevice, plusieurs modèles

**Ce qui existe** : 17 modèles vision simultanés sur un VDevice, plafond ~64 contextes USB,
vision+LLM+STT coexistants, matrice 8 Go (Qwen3-VL-4B seul au-dessus de ~6,8 Go).

**Propositions** :

- **Group_id multi-processus** : `VDeviceParams.group_id` identique + ROUND_ROBIN +
  `multi_process_service="true"` (chaîne !) — échec connu sur Windows HailoRT 4.23
  (`HAILO_INTERNAL_FAILURE(8)`) → **retester sur 5.5.0** ; si OK, assouplit la règle
  « un processus à la fois ».
- **HEF multi-network-groups** pour les petits modèles : switch sans recharger.
- **Planificateur** : selon DRAM restante (~6,8 Go) et contextes (~64), décider quels
  modèles charger ensemble.
- **Bench de concurrence réelle** : 4 modèles vision en round-robin vs séquentiel.

---

## 7. RAG 100 % NPU — hôte = simple serveur de fichiers

**Ce qui existe** : MiniLM/e5 custom + reranker MS-MARCO + Qwen3-4B sur un seul VDevice,
cos ≈ 0,99, indexation de 4 fichiers.

**Propositions** :

- **Pattern production 2026** : BM25 (hôte, quasi gratuit même minimal) + dense NPU →
  **RRF k=60** → reranker NPU sur top 50–100 avec timeout 100 ms → LLM. Métriques
  NDCG@5/Recall@5 sur 20 questions à vérité connue.
- **Indexer tout le dépôt** (README, JOURNAL, notes, rapports) avec overlap ajustable.
- **Choisir l'embedder par mesure** : e5-small custom (cos 0,9886) vs MiniLM-L6-v2 sur le
  même jeu FR (NDCG).

---

## 8. Compilation DFC — vision custom (compile-time peut être déporté)

**Ce qui existe** : chaîne vérifiée (export ONNX → calibration → compile → check),
MobileNetV4-Conv-Small (354 img/s), niveau 1 retenu (72 %), niveau 2 cassé sur CPU.

**Note config minimale** : la compilation DFC (24 Go RAM conseillés, GPU pour niveaux 2+)
se fait **hors du poste minimal** (cloud) ; le poste minimal ne fait qu'inférer.

**Propositions** :

- **GPU cloud 2 h** (RunPod/Vast.ai) pour niveaux 2/3 (AdaRound) → viser ≥ 95 % d'accord.
- **Build guard** dans `scripts/dfc/compile.sh` : échouer si le log contient
  « Reducing optimization level ».
- **Calibration ImageNet** (vraie tâche) plutôt que COCO ; ≥ 1024 images (seuil dur).
- **Export Ultralytics natif** `model.export(format="hailo", name="hailo10h")` pour un
  YOLO26 custom fine-tuné — chaîne plus simple que le pipeline manuel.
- **INT4** réservé aux LLM/VLM (W4A8) ; la vision reste en INT8.

---

## 9. Whisper large-v3-turbo chunké (100 % module)

**Ce qui existe** : encodeur 32 L en 4×8 blocs, décodeur 4 blocs, 505 ms/fenêtre 10 s,
19,8× RT encodeur seul ; hybride 3,1–4,2× RT (WER EN 2,3–3,5 %, FR 14,3 %).

**Propositions** :

- **QuaRot/Hadamard (ou SpinQuant) sur b16–31** : testé à fond 17/12 → **mur
  matériel** : INT8 per-tensor + sink ±280 (dynamique 280:1) détruit le bulk
  (cos_std 0,06–0,21 sur b20–b31, WER 100 %) ; a16_w16/a16_w8 non supporté sur les
  couches résiduelles de la cible Hailo-10H (« mercury »). Métrique de fidélité à
  utiliser : cos **après standardisation par token** (`debug_chunk_std.py`), pas le
  cos raw aplati. Chunks FP16 2 blocs prêts (`export_fp16_chunks.py`) si DFC débloque.
- **Économie des chunks** : 1 HEF ≈ 23 ms d'overhead → 16 chunks 1 bloc = 375 ms/win,
  aussi lent que le CPU FP32 (376 ms/win). Préférer **2–4 blocs par HEF** (8 HEF =
  ~190 ms/win) dès que la qualité le permet.
- **Décodeur monolithique** `wturbo_dec10s.hef` (4 blocs en 1 HEF, 1 inférence/tok vs
  158 ms/tok en 4 HEF chaînés) : compile en cours (`compile_dec10s_hef.py`).
- **Moins de contextes par HEF** (leçon Kokoro : 6 contextes = 6× latence) : viser des
  chunks en 1–2 contextes pour rester sous la table ~64.
- **Décodeur 2 couches** pour le temps réel.

---

## 10. Proto-compilateur LLM custom — lever la limite 2 048

**Ce qui existe** : dissection du pipeline interne (Saitama, `mirror`, QuaROT, GPTQ,
tutoriel LoRA), `proto_tiny_4k.hef` (5,78 ms/64 tok, cos 0,924), SmolLM2-135M (cos 0,93),
presets 4k Qwen2-1.5B /ministral-3B.

**Propositions** :

- **Monter en taille** : SmolLM2-360M puis 1B, poids HF réels, Saitama (fallback CPU).
- **Presets 8k/16k + YaRN** ; `sliding_cache_size=4096` pour Mistral/Gemma.
- **LoRA r=32 FFN-only** (contrainte officielle) — piège forum : LoRA Qwen2-1.5B score
  39 % on-device vs 100 % GPU → mesurer le score FR de la sonde avant/après sur le module.
- **GPTQ/INT4 W4A4KV4** pour viser un 7B en ~4 Go (plafond 8 Go).
- **Comparer avec `l-nmch/hailo-10h-llm-compiler`** (pipeline HF→HEF fonctionnel, MIT) :
  porter leurs correctifs (>12 incompatibilités HF) dans notre proto.

---

## 11. Balayage du zoo — tout télécharger, tout mesurer sur le module

**Ce qui existe** : 109 .hef zoo téléchargés, 84 mesurés (33/33 catégories), rapports
MASTER + FRONTIER.

**Propositions** :

- **Finir les ~165 .hef restants** des 249 hailo10h.
- **Recommandateur automatique** par usage (détection rapide, OCR, profondeur…) à partir
  des JSON.
- **Comparer zoo vs custom** par catégorie (précision + vitesse sur le module).

---

## 12. Modèles communautaires — 100 % module

**Ce qui existe** : act_so101, fluid_speech_pro, kokoro_82m_enc, minilm_ruvector.

**Propositions** :

- **Kokoro TTS** : seul l'encodeur ALBERT est publié en HEF (6 contextes → 6× latence) ;
  compiler le **décodeur/StyleBERT/PL-BERT/vocoder** en 1–2 contextes. Pipeline voix
  complet 100 % module : Whisper (module) → LLM (module) → Kokoro (module).
- **fluid_speech_pro / Parakeet** : comparer WER/RTF avec Whisper sur les mêmes clips.
- **minilm_ruvector** : comparer les embeddings FR avec MiniLM-L6-v2 (similarité sémantique).

---

## 13. Démos ASUS — hôte minimal

**Ce qui existe** : dépôt cloné, modèles en liens durs, non testés sous Python 3.12.

**Propositions** :

- **Smoke test headless** de chaque démo (V1, Y1, WQ1…) sous `.venv`, source = fichier.
- **Adapter les appels obsolètes** (temperature=0, multi-sorties) comme dans le bench.

---

## 14. Publication et partage

**Propositions** :

- Pousser l'état courant + tag release sur `duan78/ugen300`.
- **Post forum Hailo** : demande `.hef` Whisper large-v3-turbo +ministral-3 3B +
  exposition des logits/constrained output + partage du contournement par chunks.
- **README EN** + profil « host minimal » documenté (Pi 4 / 4 Go RAM / USB 3.0).

---

## 15. Pistes transverses « aller plus loin » (module-first)

- **Matrice de décision modèle × usage** régénérée automatiquement depuis les JSON.
- **Pipeline multimodal 100 % module** mesuré de bout en bout : Whisper → LLM → (TTS),
  latence totale + qualité, sur hôte minimal.
- **Veille automatisée** (cron) : `MODELS.rst` GenAI, `hailo.ai/releases`, page ASUS
  UGen300 (dernier firmware officiel ASUS = 5.3.0 ; on tourne en 5.5.0 via provision).
- **Multi-stream vidéo** : `bench_multistream.py` + async 64 in-flight pour saturer le NPU
  malgré l'USB.

---

## Priorisation proposée (module-first)

| Priorité | Piste | Où | Pourquoi |
|---|---|---|---|
| P0 | Preflight + lock + watchdog + profil host minimal | §0, §1 | protège chaque run, cible config minimale |
| P0 | Async `run_async` + bindings multiples (64 in-flight) en bench vision | §2 | cache les 12–25 ms USB, gain direct sur module |
| P0 | QuaRot/SpinQuant sur blocs 16–31 de Whisper turbo | §5, §9 | WER FR 54 % → < 20 % en 100 % HEF |
| P1 | VAD on-NPU (yamnet.hef) ou énergie pure ; chunks 10 s | §5 | seul levier proportionnel STT sur module |
| P1 | HEF multi-network-groups + group_id retesté sur 5.5.0 | §2, §6 | moins de context-switch, multi-processus |
| P1 | Whisper-Small fine-tuné FR → compile HEF | §5 | WER FR < 19 % à > 1× RT |
| P1 | LLM custom 360M–1B, presets 8k + YaRN, speculative decoding on-device | §3, §10 | lève la limite 2 048, accélère le décodage |
| P1 | Finir le balayage zoo + recommandateur auto | §11 | couvre les 249 modèles hailo10h |
| P2 | RAG BM25+RRF+rerank top-50 timeout, NDCG | §7 | pertinence mesurable, hôte minimal |
| P2 | GPU cloud niveaux DFC 2/3 (hors poste minimal) | §8 | précision custom ≥ 95 % |
| P2 | YOLO26 custom via export Ultralytics natif | §8 | détection custom sans pipeline manuel |
| P2 | Thermique (hailortcli --measure-temp) + conso wattmètre | §2 | throttling ~75 °C, img/s/W publiés |
| P3 | Kokoro decoder NPU, pipeline voix 100 % module | §12 | TTS on-device |
| P3 | Démos ASUS sous 3.12, LoRA FR (avec mesure du piège 39 %) | §13, §10 | compléments |
| [H] | **Host-only sans NPU (machine faible)** : voir `HOST_ONLY.md` — fw-small 2,3–4,7× RT (FR 18–19 %), SmolLM2-135M 15–24 tok/s, `voice_qa.py --host-only` 2,7× RT E2E | §5 | fallback mesurée si module HS |
