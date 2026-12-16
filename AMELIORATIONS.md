# AMELIORATIONS.md — propositions d'amélioration et d'optimisation par sujet

Document de travail : pour **chaque test, chaque sujet et chaque composant de ce dépôt**,
ce qui existe aujourd'hui et ce qui pourrait être fait de mieux ou en plus — tests plus
profonds, meilleure qualité/pertinence des mesures, performances des modèles, compilation,
exploitation du module. Rien ici n'est encore fait : ce sont des pistes, classées par sujet.

Conventions : les chemins sont relatifs à la racine du projet. « Module » = ASUS UGen300 USB
(Hailo-10H, 8 Go). Les mesures de référence sont dans `bench/results/REPORT.md`,
`MASTER_UGEN300_REPORT.md` et `FRONTIER_REPORT.md`.

---

## 0. Transverse — outillage du dépôt et reproductibilité

**Ce qui existe** : `README.md`, `JOURNAL.md`, `bench/run_all.py` + `bench_common.py`, 204 JSON
de résultats, `.gitignore` en liste noire, 9 commits, dépôt distant `duan78/ugen300`.

**Propositions** :

- **Preflight automatique avant tout bench** : un `bench/preflight.py` qui vérifie en 5 s
  que (a) le réglage Windows « USB 3 Link Power Management » est à 0 (AC + batterie),
  (b) `hailo_usb_service` tourne et est en automatique, (c) aucun autre processus ne tient
  le module (lock file `bench/.LOCK` + test `HAILO_LIBUSB_FAILURE`), (d) `C:\Program Files\HailoRT\bin`
  est dans le PATH. Évite de perdre des heures sur une cause connue (JOURNAL §2).
- **`requirements.txt` figé** pour `.venv` (versions exactes de hailort, opencv, torch, timm,
  onnx, faster-whisper, av…) : aujourd'hui la reproductibilité dépend de mémoire.
- **Script d'installation from-scratch** `scripts/setup_from_scratch.ps1` qui enchaîne
  pilote → provision → venv → `scripts/download_models.sh` → smoke test, au lieu d'une
  procédure éparpillée entre README et JOURNAL.
- **Smoke test 2 min** (`bench/smoke.py`) : 1 modèle vision + 1 prompt LLM court, à lancer
  avant toute nuit de bench pour valider la chaîne.
- **Commits en attente** : `git status` montre 4 fichiers modifiés et ~15 non suivis
  (benchs 8 Go, multistream, fluid-parakeet…) — à valider et pousser pour que le dépôt
  distant reflète l'état réel.
- **Centraliser les logs** : `hailort.log` (777 Ko), `probe_out.log` (4 Mo), `diag.out`…
  à la racine → les déplacer dans `notes/logs/` ou `bench/logs/`.
- **Schéma JSON des résultats** : un `bench/results/schema.json` + validateur, pour que les
  204 JSON aient des champs homogènes et que `build_master_report.py` soit robuste aux
  variantes.
- **Prédicteur de perf** : un `bench/predict.py` qui applique les lois mesurées
  (tok/s ≈ 14 Go/s ÷ taille .hef ; +12–25 ms/appel USB ; plafond DRAM ≈ 6,8 Go) pour
  estimer la perf d'un .hef **avant** de le télécharger/mesurer.

---

## 1. Installation et stabilité du module (`scripts/`, `_dl/`)

**Ce qui existe** : HailoRT 5.5.0 + firmware 5.5.0 provisionné, cause racine des crashs
trouvée (USB 3 Link Power Management), `pnputil /restart-device` comme recovery,
`scripts/watch_replug.ps1`, `diag_on_replug.ps1`, `on_replug.ps1`.

**Propositions** :

- **Watchdog de santé** : un script qui toutes les 60 s fait un `hailortcli identify`
  (ou un appel léger) et, en cas de `Communication closed` / status 62, lance
  automatiquement `pnputil /restart-device "USB\VID_0B05&PID_1D6F\HRT-USB-001"` puis
  re-vérifie — au lieu d'attendre un rebranchement manuel.
- **Vérification automatique du powercfg au démarrage de chaque bench** (voir §0 preflight)
  avec message explicite si le réglage a été réactivé.
- **Documenter la matrice de compatibilité** firmware × HailoRT (5.2.2/5.3.0 refusent le
  build v1.13.0 ; 5.5.0 OK bien que ASUS documente 5.3.2) dans un tableau dans `notes/memoire/`.
- **Backup systématique** : le `.swu` de provision est backé (`_dl/...ORIG_5.5.0.swu`) ;
  ajouter une copie dans `C:\Windows\System32\drivers\hailo\hailo10h_usb\` documentée
  comme obligatoire, avec un check dans le preflight.

---

## 2. Bench vision (`bench/bench_vision.py`, `run_all.py --only vision`)

**Ce qui existe** : 24 modèles `models/vision/` + 109 du zoo mesurés en latence/throughput,
images = bruit aléatoire redimensionné (mesure l'accélérateur seul), synchrone + lot de 8.

**Propositions** :

- **Vraies images** : le README admet que les entrées sont du bruit. Ajouter un mode
  `--images bench/assets/` (COCO val2017 déjà dans `custom_models/_downloads/coco_val2017`)
  pour mesurer latence **avec pré/post-traitement réel** (resize, NMS, decoding) — souvent
  le vrai goulot en production, pas l'accélérateur.
- **Tailles de lot plus grandes** : tester des lots de 16/32 (pas seulement 8) pour trouver
  le point optimal USB (la loi des +12–25 ms/appel synchrone suggère un gain jusqu'à un
  plateau lié à la table de context-switch ~64 contextes).
- **Coût du post-traitement host** : mesurer séparément NMS, sigmoid, decode YOLO côté
  CPU pour savoir si un modèle "lent" ne l'est pas à cause du host.
- **Précision fonctionnelle** : pour la détection/pose/OCR, ajouter un score de qualité
  (mAP sur COCO val, WER OCR sur un jeu réel) — aujourd'hui seul le custom MobileNetV4 a
  un contrôle de précision (`check_hef.py`).
- **Conso électrique** : la carte est vendue sur la basse conso ; aucune mesure de watts
  n'existe. Un wattmètre USB ou HWiNFO pendant le bench donnerait les img/s/W.

---

## 3. Bench LLM (`bench/bench_llm.py`, `bench_llm_fr.py`, `bench_genai_limits.py`)

**Ce qui existe** : 8 LLM mesurés (prefill, TTFT, decode, global sur 3 longueurs de prompt),
sonde FR 34 questions maison, context-scaling + needle-in-a-haystack jusqu'à ~2 777 tokens,
JSON strict / function-calling.

**Propositions** :

- **Contexte au-delà de 2 048** : la dissection (`custom_models/llm_compiler/DISSECTION_REPORT.md`)
  montre que la limite 2 048 est un simple paramètre `cache_size` du `.alls`. Les presets 4k
  existent (`generated_presets/qwen2_1.5b_4k_*`) → recompiler un LLM officiel en 4k/8k et
  re-faire le needle test au-delà de 2 777 tokens.
- **Qualité de génération** : au-delà de la sonde FR maison, ajouter un mini-benchmark
  externe (sous-ensemble FLORES-200 FR ou XNLI) pour un score comparable entre cartes et
  dans le temps. Élargir la sonde maison (mathématiques, code, raisonnement multi-étapes).
- **Perplexité on-device** : mesurer la perplexité du modèle sur un corpus FR via les
  logits exposés, métrique plus fine que le QCM.
- **Prefill chunking / TTFT perçu** : découper les longs prompts en chunks côté client
  pour réduire le temps d'attente perçu (le prefill de Qwen3-4B monte à 33,7 s à 2 777
  tokens — un streaming partiel serait utile).
- **KV-cache & sliding window** : `bench_genai_limits.py` montre que Qwen3-4B tient 5/5 à
  2 777 tokens via KV glissant ; mesurer le débit en sliding window vs context plein, et
  l'empreinte mémoire réelle (`get_context_usage_size`).
- **Speculative decoding** : tester si le module accepte un draft model (ex. SmolLM2 135M
  custom compilé) pour accélérer le décodage d'un grand modèle — le proto-compilateur
  rend ça possible côté custom.

---

## 4. Bench VLM (`bench/bench_vlm.py`, `bench_genai_limits.py --vlm-deep`)

**Ce qui existe** : Qwen2-VL-2B et Qwen3-VL-2B/4B mesurés (TTFT, decode, caption/count sur
zidane.jpg ; vlm-deep sur 3 images synthétiques OCR/graphique/comptage).

**Propositions** :

- **Images réelles variées** : au-delà de zidane.jpg, un petit jeu de documents réels
  (factures, photos de rue, écrans) pour un OCR/lecture de documents crédible.
- **`optimize_memory_on_device` systématique** : Qwen3-VL-4B (6,5 Go) coupe le module sans
  ce flag — le tester sur tous les VLM et documenter le seuil exact.
- **Résolution d'entrée** : mesurer l'impact de la résolution image sur TTFT et qualité
  (le bench fixe la frame shape du modèle ; tester des images plus petites redimensionnées).
- **VLM + outils** : combiner VLM (détection d'écran) + LLM function-calling pour un
  pipeline agent simple, mesuré de bout en bout.

---

## 5. Bench STT / Whisper (`bench/bench_whisper*.py`, `bench/audio/`)

**Ce qui existe** : 4 Whisper officiels mesurés (RTF, WER sur 6 clips FR/EN 5–68 s),
scaling encodeur/décodeur, penalty de répétition, turbo CPU (faster-whisper) et turbo
chunké sur module (hybride + 100 % HEF).

**Propositions** :

- **Routeur NPU ↔ CPU** : les mesures montrent que faster-whisper INT8 sur le host bat le
  module en WER (Medium CPU 13,4 % vs 19,2 % module) à 3,7–4,3× RT. Formaliser une règle
  « STT → host CPU » et ne garder le module que pour libérer le CPU.
- **QuaRot sur le bloc 20** : la découverte clé (activation sink ±278 au bloc 20) détruit
  l'INT8 du 100 % HEF (WER FR 54 %). Le DFC embarque QuaRot/SpinQuant
  (`hailo_model_optimization/algorithms/quarot/`) qui réduit le pic de 5,9× — recompiler
  les chunks `b16_23`/`b24_31` avec QuaRot viserait < 20 % WER en 100 % HEF.
- **VAD côté host** : seul levier proportionnel identifié sur le module (couper les
  silences avant l'envoi) — mesurer le gain RTF/WER avec un VAD (ex. Silero) en amont.
- **Plus de langues** : les clips sont FR/EN ; ajouter ES/DE/IT (mêmes textes traduits)
  pour valider le multilingue de Whisper-Medium et du turbo hybride.
- **Beam search / température** sur le module : la pénalité de répétition a été testée,
  pas le beam size ni la température — à balayer sur `en_60s`/`fr_60s`.
- **Autres modèles STT** : `models/community/fluid_speech_pro/` et `bench_fluid_parakeet.py`
  existent (Parakeet TDT) — comparer WER/RTF avec Whisper sur les mêmes clips.

---

## 6. Concurrence, DRAM et limites (`bench_multimodel_limits.py`, `bench_8gb_matrix.py`, `bench_multistream.py`)

**Ce qui existe** : 17 modèles vision simultanés sur un VDevice, plafond ~64 contextes USB,
vision+LLM+STT coexistants, matrice 8 Go (Qwen3-VL-4B seul au-dessus de ~6,8 Go).

**Propositions** :

- **Bench de batch multi-modèles en parallèle réel** : mesurer le débit agrégé quand 4
  modèles vision tournent en concurrence (round-robin) vs séquentiel — quantifier le coût
  du context-switch USB.
- **Table de contextes** : documenter quels modèles consomment combien de contextes
  (les chunks whisper = 21–23 chacun) pour un planificateur de chargement automatique.
- **Planificateur** : un `bench/scheduler.py` qui, selon la DRAM restante (~6,8 Go utiles)
  et les contextes, décide quels modèles charger ensemble.

---

## 7. RAG 100 % NPU (`apps/npu_rag.py`, `bench/results/npu_rag_*.json`)

**Ce qui existe** : MiniLM/e5-small custom + reranker MS-MARCO + Qwen3-4B sur un seul
VDevice, indexation de 4 fichiers du workspace, cos NPU vs PyTorch ≈ 0,99.

**Propositions** :

- **Indexer tout le dépôt** (README, JOURNAL, notes/memoire, custom_models/README,
  DISSECTION_REPORT, REPORTs) au lieu de 4 fichiers, avec overlap ajustable.
- **Retrieval hybride** : BM25 (host, gratuit) + dense NPU, fusion RRF — compare le
  top-3 retrieval vs dense seul.
- **Reranker dans la boucle** : `rag_3stage_all_npu.json` existe ; mesurer le gain de
  pertinence (rerank top-10 → top-3) sur un jeu de 20 questions avec vérité connue.
- **Latence de bout en bout** : mesurer retrieval + génération séparément et ensemble,
  et le débit de génération avec/sans contexte RAG.
- **Multilingue** : `npu_rag_multilingual_e5.json` existe (e5 multilingue, cos 0,9886) —
  faire un QA FR + EN sur le même index.

---

## 8. Compilation DFC — modèles vision custom (`custom_models/`, `scripts/dfc/`)

**Ce qui existe** : chaîne vérifiée (export ONNX → calibration → compile → check),
MobileNetV4-Conv-Small compilé (354 img/s), piège du niveau 0 documenté, niveau 1 retenu
(72 % d'accord vs 88 % pour un modèle zoo au même outil).

**Propositions** :

- **GPU pour niveaux 2+** : louer un GPU cloud (RunPod/Vast.ai, quelques €) pour compiler
  en niveau 2 (fine-tune) ou 3/4 (AdaRound) et viser ≥ 95 % d'accord — le niveau 2 sur CPU
  détruit le modèle.
- **Calibration sur ImageNet** (vraies images de la tâche) plutôt que COCO pour la
  classification — le README note que la marge top-2 sur COCO n'est que de 1,46.
- **Quantification mixte** : tester A8W4 / INT4 group-wise sur les gros modèles vision
  (segmentation, super-résolution) pour diviser la taille .hef et augmenter le batch.
- **Compiler des modèles utiles absents du zoo** : un détecteur de plaques FR, un OCR
  de documents manuscrits, un modèle de segmentation sémantique de rue.
- **Automatiser le choix du niveau** : wrapper qui lit la précision émulateur à chaque
  niveau et garde le meilleur .hef (au lieu du choix manuel).

---

## 9. Whisper large-v3-turbo chunké (`custom_models/whisper_turbo/`)

**Ce qui existe** : encodeur 32 L en 4 chunks de 8 blocs (head_groups=4), décodeur 4 blocs,
505 ms/fenêtre de 10 s sur NPU, hybride 3,1–4,2× RT (WER EN 2,3–3,5 %, FR 14,3 %),
100 % HEF dégradé par le bloc 20.

**Propositions** :

- **QuaRot/Hadamard dans les chunks b16–31** (voir §5) : premier levier pour un turbo
  100 % HEF de qualité.
- **Résiduel 16 bits** sur les blocs à outliers (A16W8) au lieu de INT8 pur.
- **Chunks plus fins** (4 blocs au lieu de 8) pour réduire la latence par fenêtre et
  passer sous la limite des 1,5 Mo du transpose — au prix de plus de contextes (table ~64).
- **Décodeur plus gros** : le décodeur 4 L coûte 157 ms/token ; tester un décodeur 2 L
  (plus rapide, un peu moins précis) pour du temps réel.

---

## 10. Proto-compilateur LLM custom (`custom_models/llm_compiler/`)

**Ce qui existe** : dissection complète du pipeline GenAI interne (Saitama, `mirror`,
QuaROT, GPTQ, LoRA tutorial caché), `proto_tiny_4k.hef` validé (5,78 ms/64 tok, cos 0,924),
SmolLM2-135M compilé (cos 0,93), presets 4k pour Qwen2-1.5B et Ministral-3B.

**Propositions** :

- **Monter en taille** : compiler SmolLM2-360M puis un 1B avec les poids HF réels via le
  proto-compilateur + Saitama (fallback CPU natif) — viser un LLM custom fonctionnel
  en français.
- **Contexte 8k/16k** : `cache_size` est un paramètre `.alls` — générer les presets 8k/16k
  et mesurer le débit (la loi 14 Go/s ÷ taille prédit la chute).
- **LoRA** : le tutoriel `DFC_7_LoRA_Tutorial.ipynb` est dans l'image — compiler un
  adaptateur LoRA (r=32) sur un modèle de base pour spécialiser (ex. français juridique,
  code) sans re-entraîner.
- **GPTQ 4-bit** : `hailo_model_optimization/algorithms/gptq/` existe — quantifier un 7–8 B
  en A8W4 pour le faire tenir en 8 Go (Mistral-7B = 14 Go en INT8, ~4 Go en INT4).
- **Sliding window attention** : `duplicate_llm_to_network_groups.py` supporte
  `sliding_cache_size` (Mistral/Gemma) — utile pour un contexte effectively long.

---

## 11. Balayage du zoo (`bench/run_zoo_bench.py`, `zoo_catalog_hailo10h.json`, `models/zoo_bench/`)

**Ce qui existe** : 109 .hef du zoo téléchargés, 84 mesurés (33/33 catégories), rapports
MASTER + FRONTIER.

**Propositions** :

- **Finir le balayage** : ~165 .hef restent non mesurés sur les 249 du zoo hailo10h —
  compléter et classer par cas d'usage.
- **Recommandation automatique** : un `bench/recommend.py` qui, given un besoin
  (détection rapide, OCR, profondeur…), sort le meilleur .hef du zoo selon les mesures.
- **Comparer zoo vs custom** : pour chaque catégorie, mettre côte à côte le meilleur zoo
  et le meilleur custom compilé (précision + vitesse).

---

## 12. Modèles communautaires (`models/community/`, `bench/results/community_hefs.json`)

**Ce qui existe** : act_so101, fluid_speech_pro, kokoro_82m_enc, minilm_ruvector téléchargés
et partiellement mesurés.

**Propositions** :

- **TTS kokoro** : tester la latence de synthèse vocale (carte NPU + voix = pipeline
  voice complet avec Whisper CPU) et la qualité (MOS informel).
- **act_so101** (robotique) : si pertinent, mesurer la latence de politique de contrôle.
- **minilm_ruvector** : comparer les embeddings avec all-MiniLM-L6-v2 sur un jeu de
  similarité sémantique FR.

---

## 13. Démos ASUS (`repos/ugen300-demos/`)

**Ce qui existe** : dépôt cloné, modèles reliés par liens durs, launchers .bat, **non
testés sous Python 3.12** (annoncé 3.10).

**Propositions** :

- **Smoke test de chaque démo** sous `.venv` (3.12) : lancer V1, Y1, WQ1… en headless
  (source = image/vidéo fichier, pas webcam) et noter ceux qui cassent.
- **Adapter les démos cassées** : patcher les appels API obsolètes (ex. `temperature=0`,
  entrées multi-sorties) comme fait dans le bench.

---

## 14. Publication et partage (`git`, `duan78/ugen300`)

**Ce qui existe** : dépôt privé GitHub, .gitignore strict (pas de modèles/installers/PDF).

**Propositions** :

- **Pousser l'état courant** (4 modifiés + ~15 non suivis) puis taguer une release
  (ex. `v1.0-bench-2026-12-16`).
- **Forum Hailo** : poster la demande de `.hef` Whisper large-v3-turbo et
  Ministral-3 3B (thread 19368) + partager le contournement par chunks (intérêt
  communautaire fort).
- **README en anglais** (ou section EN) pour le dépôt public : les lois mesurées
  (14 Go/s, +12–25 ms USB) intéressent tous les possesseurs de Hailo-10H USB.

---

## 15. Pistes transverses « aller plus loin »

- **Matrice de décision modèle × usage** maintenue automatiquement à partir des JSON
  (aujourd'hui dans README en dur) : un `build_master_report.py` qui régénère le tableau
  « meilleur modèle par usage » à chaque nouveau résultat.
- **Comparaison inter-cartes** : appliquer le même protocole à une autre NPU (ex.
  Hailo-8L, Coral TPU, Orin) pour situer le Hailo-10H USB.
- **Pipeline multimodal complet** mesuré de bout en bout : Whisper (CPU) → LLM (NPU) →
  TTS kokoro (NPU) ou Whisper → VLM → LLM, avec latence totale et qualité.
- **Fine-tuning on-device** : explorer LoRA (§10) pour un assistant FR spécialisé.
- **Veille** : suivre les releases Hailo (5.6+) et le forum pour GenAI custom ; suivre
  les nouveaux `.hef` GenAI (Mistral, Whisper large) à chaque version.

---

## Priorisation proposée

| Priorité | Piste | Pourquoi |
|---|---|---|
| P0 | Preflight + lock + watchdog (§0, §1) | protège chaque run futur, coût faible |
| P0 | Routeur STT CPU vs NPU (§5) | gain qualité immédiat (WER 13 % vs 19 %) |
| P1 | QuaRot sur blocs 16–31 de Whisper turbo (§5, §9) | clé identifiée pour turbo 100 % HEF |
| P1 | Finir le balayage zoo + recommandation auto (§11) | couvre les 249 modèles hailo10h |
| P1 | LLM custom 1B+ / 4k-8k via proto-compilateur (§3, §10) | lève la limite 2 048 tokens |
| P2 | GPU cloud pour niveaux DFC 2+ (§8) | précision custom ≥ 95 % |
| P2 | Vraies images + conso électrique en bench vision (§2) | mesures proches de la production |
| P2 | RAG sur tout le dépôt + hybride BM25 (§7) | pertinence RAG mesurable |
| P3 | Démos ASUS sous 3.12, TTS kokoro, LoRA FR (§12, §13, §10) | compléments d'usage |
