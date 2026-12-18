# Journal du projet UGen300

Compte rendu chronologique, succès et échecs compris. Détails mesurés dans
`bench/results/REPORT.md`, mode d'emploi dans `README.md`.

## Matériel et départ (15 décembre 2026)

- Module ASUS UGen300 USB (Hailo-10H, variante 8 Go) sur un NUCBOX EVO-X2 (AMD), Windows 11.
- But : installation, bench complet (token/s, latence, img/s, Whisper), import de modèles propres.

## 1. Installation

| Étape | Résultat |
|---|---|
| Pilote USB + HailoRT 5.5.0 (paquet ASUS) | OK |
| Firmware | OK après flash de l'image de provisionnement ASUS (« firmware version is incompatible » sinon) |
| Service `hailo_usb_service` | Doit rester en automatique : le module n'a pas de firmware persistant, le service le charge à chaque branchement |
| Python 3.12, `hailort` 5.5.0, OpenCV… | OK dans `.venv` |

Échecs de cette phase :

- J'ai désactivé `hailo_usb_service` sur une fausse déduction : le module n'était plus
  provisionné après rebranchement. Corrigé le soir même.
- Essai d'une chaîne sous WSL (HailoRT 5.2.2 / 5.3.0, usbipd) : refus de mise à jour du
  firmware (« FWU failed », « Unsupported build info v1.13.0 »). Abandonné.
- L'outil graphique « Hailo USB FW Update » est élevé : impossible à piloter.

## 2. Le blocage du module (résolu)

Pendant des heures le module se coupait (« Communication closed », status 62), se réamorisait
seul, ou ne revenait qu'après débranchement. Diagnostics erronés en cascade : le service, les
images firmware, un modèle précis, la version de HailoRT, `hailortcli identify`, des processus
zombies. Rebranchages manuels répétés, très coûteux pour l'utilisateur.

**Cause réelle (trouvée à 23 h 29) :** réglage Windows « Gestion de l'alimentation du lien
USB 3 » (« USB 3 Link Power Management ») sur économie maximale. Désactivé (AC et batterie),
le module est devenu stable pour des heures. La suspension sélective USB a aussi été coupée.

Nettoyage fait ensuite : partage usbipd supprimé, tâches planifiées temporaires supprimées.

## 3. Bench complet (nuit du 15 au 16)

26 modèles (13 vision, 8 LLM, 2 VLM, 3 Whisper), un processus par modèle : **26/26 réussis**.
Nos débits LLM correspondent aux chiffres publiés par Hailo à 5 % près.

Corrections faites en route :

- Llama 3.2 refuse le prompt en liste typée (`HAILO_INTERNAL_FAILURE`) : il faut une chaîne.
- `temperature=0` refusé par l'API GenAI : `do_sample=False` seul.
- Modèles à plusieurs sorties ou entrées : liaison par nom.
- Deux processus en même temps sur le module : le second reçoit `HAILO_LIBUSB_FAILURE`.
- Taux d'erreur Whisper : textes de référence sans accents (accents ignorés désormais) et
  taux calculé à tort sur les traductions (comparaison d'un texte anglais à un texte français).

## 4. Modèles hors du zoo (16 décembre)

Constat vérifié : les LLM, VLM et Whisper ne peuvent pas être compilés soi-même (Hailo ne
fournit pas l'outil ; projet communautaire expérimental qui échoue sur les vraies tailles).
Whisper large-v3-turbo et Mistral n'existent pas au format HEF.

Mesures ajoutées :

| Modèle | Résultat |
|---|---|
| Whisper-Medium | 1,0 à 1,3× temps réel ; le seul correct en français (19 % de mots faux) |
| Qwen3-VL-4B | coupe le module au chargement, sauf tokenisation côté client : 2,4 tok/s, premier token à 3,5 s |
| Llama 3.2 3B (retiré de la liste Hailo, encore sur le serveur 5.1.1) | se charge, mais 2,7 tok/s |
| 11 modèles vision du zoo Hailo-10H | mesurés ; YOLO26 n'apporte rien sur USB |
| Sonde française (34 questions) | Qwen3-4B 88 %, Gemma4-E2B 59 %, Qwen2 50 %, Llama 1B 44 % |
| Coûts Whisper | Medium : 1,04 s par fenêtre de 10 s, 133 ms par token → turbo projeté à 2,6–2,9× temps réel |

Échecs : première ouverture de Qwen3-VL-4B (module coupé), sonde à 0 % pour DeepSeek-R1
(modèle de raisonnement, non mesurable ainsi), deux modèles à plusieurs entrées rejetés par
le bench avant correction.

## 5. Compilateur Hailo (16 décembre)

- Docker Desktop démarré, intégré à WSL Ubuntu (réglage `IntegratedWslDistros`).
- Compte Hailo connecté par l'utilisateur dans le navigateur intégré ; suite
  `hailo_ai_sw_suite_2026-10_docker.zip` (8,08 Go) téléchargée, image (29,3 Go) chargée.
- Deux erreurs à ma charge : montage de l'espace de travail sur `/local`, ce qui masquait la
  suite entière ; `pip install torchmetrics` sans précaution, qui a remplacé le PyTorch de la
  suite. Conteneur recréé, paquet ajouté sans dépendances.
- L'image officielle manque du paquet `torchmetrics`, sans lequel le SDK ne s'importe pas.

**Première compilation d'un modèle hors zoo (MobileNetV4-Conv-Small, absent du zoo Hailo) :**

| Étape | Temps |
|---|---|
| Analyse de l'ONNX | 1 s |
| Optimisation / quantification (112 images) | 43 s |
| Compilation | 15 s |

Résultat `.hef` 3,5 Mo, tourne sur le module : 2,8 ms, 354 img/s, 1 068 img/s en lot de 8.

**Échec en cours :** précision. Même classe que le modèle d'origine sur 51 images sur 128.
Diagnostic étape par étape dans l'émulateur du compilateur : analyse 128/128, couche de
normalisation 128/128, **quantification 52/128**.

Recherche de la cause, dans l'ordre :

| Essai | Même classe (128 images, sur le module) |
|---|---|
| niveau 0, 112 images de calibration | 51 |
| niveau 0, 1 024 images (COCO val2017 téléchargé) | 56 |
| niveau 1 demandé dans le script de modèle | **89** |
| niveau 2 (réglage fin) sur CPU | 1 : modèle détruit |

Le compilateur annonce « Reducing optimization level to 0 (the accuracy won't be optimized) »
dès qu'il n'y a pas de GPU. Le nombre d'images n'y change rien ; un niveau demandé explicitement
est en revanche respecté (lu dans le code du compilateur, `mo_config.py`). Reste à 72 % (93/128
dans l'émulateur), contre 88 % pour un modèle du zoo mesuré avec le même outil : insuffisant
pour un usage réel. Le niveau 2, prévu pour GPU, casse le modèle sur CPU. Suite : compiler avec
un GPU NVIDIA, ou essayer AdaRound (niveaux 3 et 4, très longs). Le `.hef` de niveau 1 est
conservé comme référence (`models/vision/mobilenetv4_conv_small_l1.hef`, 342 img/s).

Erreurs de ma part dans cette phase : `git add -f` qui a indexé les modèles pendant 20 min
(dépôt refait), deux lancements de compilation partis avant ma correction et lus à tort comme
un échec du niveau 1, conteneur recréé sans son correctif `torchmetrics` (le script de démarrage
l'applique désormais), arguments non transmis à travers WSL.

## Règles mesurées sur cette carte

- Décodage LLM : tok/s ≈ 14 Go/s ÷ taille du `.hef` en Go.
- L'USB ajoute 12 à 25 ms par appel synchrone : les modèles légers sont limités par le câble.
- Contexte limité à 2 048 tokens pour tous les LLM et VLM fournis.

## Whisper large-v3-turbo : l'essai complet (16 décembre)

Demande d'Arnaud : tester openai/whisper-large-v3-turbo et créer le `.hef`.

Ce qui est impossible et prouvé :

- Le `.hef` complet : Whisper est GenAI, l'outil de Hailo est interne, le Dataflow Compiler
  ne couvre que les modèles non-GenAI (constat du 16/12 déjà vérifié).
- Le `.hef` de l'encodeur seul, pourtant le bon moitié (32 blocs transformeur sans cache) :
  l'export ONNX a été résolu (implémentation OpenAI, attention réécrite dans la grammaire
  exacte du ViT `deit_tiny` du zoo Hailo — graphe bit-exact, écart 0.00e+00), le parsing passe,
  mais la quantification échoue. Sonde dans le compilateur : il écrase la structure des têtes
  (k transposé vu comme `[1, 1500, 30000]`, tailles incohérentes). Cause : les tenseurs
  d'attention de Whisper dépassent les limites documentées de l'outil — transposition
  Height/Feature supportée seulement sous 1.5 Mo, alors que k fait 1.92 Mo et la matrice de
  scores 45 Mo par couche (20 têtes × 1500 tokens). deit (3 têtes, 197 tokens, 0.24 Mo) passe ;
  all_minilm passe ; l'encodeur Whisper-Large ne peut pas.

Leçons de la session : transformers 5.x s'exporte mal (masques SDPA) — passer par l'implé
mentation officielle openai-whisper ; exporter en opset 9 avec l'exporteur legacy (dynamo=False)
dans la grammaire du zoo ; `torch.backends.mha.set_fastpath_enabled(False)` indispensable ;
Docker Desktop ne voit pas les fichiers déplacés pendant qu'un conteneur tourne (recréer le
conteneur) ; `openai-whisper` 128 mels (comme large-v3), pas 80.

Ce qui marche, mesuré : whisper-large-v3-turbo sur le **CPU** de ce PC (faster-whisper INT8,
16 threads) — 4.3-4.7× temps réel, 15.2% de mots faux en français contre 19% pour
Whisper-Medium sur le module à 1× temps réel. Voir `bench/results/turbo_cpu.json`.

## Travail parallèle d'un second agent (16 décembre, vérifié)

Un autre agent a travaillé dans le dépôt en parallèle ; ses résultats ont été vérifiés
(artefacts présents sur disque, une mesure refaite indépendamment, JSON détaillés) :

- **whisper-large-v3-turbo sur le module après tout — par découpage.** Encod 32 couches en
  4 chunks de 8 blocs (fenêtres de 10 s, `head_groups=4` pour passer sous la limite de 1,5 Mo
  du compilateur), décodeur 4 couches en 4 HEF (157 ms/token). 505 ms par fenêtre de 10 s
  côté NPU (19,8× temps réel pour l'encodeur seul). Chaîne hybride (blocs 0-15 sur NPU,
  16-31 sur CPU, décodeur CPU) : **4,2× temps réel en anglais** (WER 2,3-3,5 %), 3,1× en
  français (WER 14,3 %). En 100 % HEF, la qualité s'effondre (18-54 % WER) : découverte clé,
  un *massive-activation sink* au bloc 20 (29 valeurs à ±278) détruit l'INT8 sans rotation
  Hadamard. Mon verdict « non compilable en 30 s » reste vrai ; leur contournement par chunks
  de 10 s + groupes de têtes est le premier turbo fonctionnel sur le module. Re-mesure
  indépendante du chunk `b08_15` : 106 ms (revendiqué 126 ms, même ordre de grandeur).
- **Proto-compilateur LLM custom** : dissection des `.alls` officiels de Qwen2 (Saitama),
  prototype `custom_llm_compiler.py` validé sur le module (`proto_tiny_4k.hef`, 1,36 Mo,
  5,78 ms pour 64 tokens, cos 0,924 vs PyTorch).
- **Concurrence multi-modèles : plus large que prévu.** Dans un seul processus, un seul
  `VDevice` : 17 modèles vision simultanés (plafond : table de context-switch USB ~64
  contextes) ; **vision + LLM + STT coexistent** (YOLO26s + MiniLM + Qwen2.5-1.5B +
  Whisper-Tiny). La limite « un processus à la fois » est par processus, pas par modèle.
  Plafond DRAM : Qwen3-VL-4B (6,5 Go) seul au-dessus de ~6,8 Go utilisables.
- **RAG 100 % NPU** : e5-small (custom) + reranker MS-MARCO (custom) + Qwen3-4B sur un seul
  VDevice, pipeline complet mesuré.
- **Balayage du zoo** : 84 HEF vision/audio/NLP supplémentaires mesurés (33/33 catégories),
  rapports `MASTER_UGEN300_REPORT.md` et `FRONTIER_REPORT.md`.

## 6. Soirée du 16 décembre : async, Parakeet, infra (résultats vérifiés)

- **Async pipeline = levier USB validé** : `bench/results/async_pipeline.json` — 2,4–4,5× vs
  synchrone (squeezenet 515→1687 fps en async16, fast_depth 235→1048 fps), plateau à
  profondeur 4–16. Recette runtime notée : `wait_for_async_ready` avant chaque `run_async`,
  callback `completion_info=` (sinon abort silencieux). `multistream_scaling.json` :
  queue q1→q16 = 532→1330 fps.
- **Multi-processus : impossible sur USB** (`multiprocess_group_id.json`) — 2e processus =
  `HAILO_LIBUSB_FAILURE(98)` même avec `group_id` ; `multi_process_service` rejeté sur
  Hailo-10H. Règle retenue : 1 processus (lock `bench/.LOCK`) ou broker.
- **HEF joint vs séparé** (`multinet_joined_vs_separate.json`) : en async8, 2 HEF séparés
  (539,8 paires/s) battent le HEF joint (490,5) → ne pas joindre pour l'async.
- **Parakeet TDT 0.6B v3 en 6 HEF communautaires** (`ademasi/fluid-speech-pro-hailo10h`,
  734 Mo) : **9–11× temps réel, WER 0–2,6 % anglais** (`stt_fluid_parakeet_tdt.json`) —
  meilleur STT anglais sur le module, loin devant Whisper-Small et le turbo hybride.
- **VAD** (`vad_stt.json`) : VAD par énergie quasi gratuit (0,012 s, WER 27,1 %, 3,37× RT)
  meilleur que sans VAD (31,1 %) ; YAMNet on-NPU possible mais coûteux (1,16 s, 349 appels).
- **Thermique** (`thermal_soak.json`) : 15 min yolov8n, 46→50 °C, ~220 fps stable —
  pas de throttling observé (seuil ~75 °C).
- **RAG hybride** (`rag_hybrid_ndcg.json`, 317 chunks / 20 questions) : **BM25 seul meilleur
  NDCG@5 = 0,474** ; e5-NPU 0,375, MiniLM 0,204 ; le reranker top-20 dégrade (0,313) et coûte
  804 ms → sur ce corpus FR technique, BM25 gagne ; dense NPU et reranker à retravailler.
- **JSON sans logits** (`genai_json_retry.json`) : Qwen3-1.7B 83 % au 1er essai, 1,33
  tentative en moyenne — le retry est peu coûteux.
- **DRAM** (`dram_8gb_matrix.json`) : Qwen3-4B + Whisper-Small + minilm + yolox_tiny =
  6,08 Go OK ; **un seul LLM/VLM par VDevice** (2e GenAI → erreur 6).
- **Zoo** : 226 .hef téléchargés, 331 JSON de résultats, `RECOMMENDATIONS.md` (fronts de
  Pareto, 134 modèles) via `bench/recommend.py` ; `bench/predict.py` : 15,4 Go/s effectifs
  (MAPE 18,7 %).
- **Infra livrée** : `bench/preflight.py`, `bench/smoke.py`, `scripts/watchdog.py` (restart
  auto `pnputil`), `requirements.txt` à 2 profils (INFERENCE hôte minimal / TOOLING),
  mémoire `ugen300-runtime-pitfalls-2026-12-16.md`.
- **QuaRot chunks Whisper** : leçons de compilation (17/12) —
  - chunk de 8 blocs QuaRot : allocateur backend > 59 min → watchdog 1 h 05, échec ;
  - chunk de 2 blocs QuaRot avec `context_switch_param(mode=disabled)` : échec immédiat
    (« model could not fit in single context ») puis avec marges allégées : échec kernel
    `conv6_dc` (MDC dimensions, la rotation densifie les poids du MLP) ; avec la recette
    d'origine : mapping > 57 min, watchdog probable ;
  - **plan retenu** : b16_19 en raw (blocs propres, peak 1,3–1,9) + b20..b31 en QuaRot
    **1 bloc par chunk** (b20 seul prouvé en A/B) — `scripts/dfc/compile_quarot_1blk.sh`,
    éval `whisper_turbo_quarot_eval2.py` (raw b16_19 → rotation Q → 12 encq → un-rotation).
  - **coût** : même un chunk de 2 blocs raw prend ~40 min de mapping (9 contextes) →
    prévoir une nuit de compile pour les 13 chunks, le watchdog DFC est à 1 h/chunk.
  - **diagnostic 17/12 (A/B sur le module)** : chunk QuaRot **1 bloc** b20_20 = cos 0,996 ✅ ;
    chunk **raw 2 blocs** b16_19 = cos 0,12 ❌ (fautif). Règle : **1 bloc par chunk HEF**,
    raw pour b16–19 (pas d'outliers) + QuaRot pour b20–31. Chaîne 12 encq fausse à cause
    du seul b16_19 (cos chaîne 0,05, WER 100 %). Re-centrage entre chunks testé : sans effet.
    → b16–19 découpés en 4 chunks raw 1 bloc (compile `compile_raw_1blk.sh`).

- **diagnostic 17/12 (métrique cos_std, cause racine trouvée)** : le cos raw aplati est
  **dominé par les ~5 canaux du sink ±280** du bloc 20 (cos canal 594 = 1.000) et ne voit
  PAS le bulk. Vraie métrique = cos après standardisation par token (ce que voit la
  prochaine LN) : b16–b19 = **0,99** ✅, b20 = **0,21** ❌, b21–b31 = 0,06–0,18 ❌ même
  avec entrée FP32 parfaite. Cause : le flux résiduel a une dynamique ~280:1 ; en INT8
  per-tensor (résolution 2,2 raw, 0,45 après QuaRot) le bulk (~1) est noyé → post-ln
  cos 0,05, WER 100 %. LN ne change pas le cos (vérifié numériquement) : la métrique
  post-ln n'est que le reflet du bulk. `debug_chunk_std.py` mesure cos_raw/cos_std/cos_bulk
  par chunk ; `debug_b20_deep.py` détaille b20.
- **FP16 (a16_w16/a16_w8) sur Hailo-10H = mur « mercury »** : `quantization_param({*},
  precision_mode=a16_w16)` → crash LN decomp (tenseur 3D) puis `precision_change` sur
  Add/ew non supporté par la cible. Le per-channel activations n'existe pas (per-tensor
  obligatoire, per-channel poids seulement). Donc **pas de 100 % HEF fidèle pour b20–b31**
  en l'état : les chunks 1 bloc QuaRot INT8 ont cos_std 0,2 (qualité) ET coûtent 23 ms/HEF
  (16 HEF = 375 ms/win = aussi lent que le CPU FP32 376 ms/win) → **aucun gain**. Le
  chemin 100 % HEF viable reste l'hybride : b00_15 NPU INT8 (253 ms/win, cos 0,999) +
  b16_31 CPU FP32 (376 ms/win) + décodeur. Chunks FP16 exportés (`export_fp16_chunks.py`,
  8×2 blocs) et script `compile_encf_chunk.py` au cas où DFC 5.6+ débloquerait a16.
- **Décodeur monolithique** : `whisper_turbo_dec_10s_seq64.onnx` (4 blocs, seq64) **ne
  compile pas** sur Hailo-10H (3 tentatives : 1 contexte insuffisant, puis
  `BackendAllocatorException: Agent infeasible` sur conv_feature_splitter10_1 même à
  resources 0.95 + context switch). Conclusion : garder le décodeur **4 HEF 1-bloc
  chaînés (158 ms/tok)** ou le **décodeur CPU FP32 (49 ms/tok)**, ce dernier étant le
  plus rapide des deux — l'hybride NPU+CPU reste la config optimale (3,1–4,2× RT).

- **18/12 : Whisper-Small hybride NPU+CPU = meilleur STT FR rapide** — b00_05 en HEF INT8
  raw (39 Mo, cos_std 0,97) + b6–b11 en FP32 CPU (sink ±790 bloc 6) + décodeur CPU :
  encodeur **59 ms/fenêtre 10 s**, WER EN 0–3,5 %, **FR 11–21 % à 3,4–4,9× RT**
  (`bench/results/stt_whisper_small_fr_npu.json`, `custom_models/whisper_fr_finetune/`).
  Le small a aussi un sink (bloc 6, ±790) → chunks QuaRot INT8 cos_std 0,22 (même mur
  que turbo). 7 chunks small compilés (raw b00_05 + 6 QuaRot 1-bloc, ~400 s/chunk).
- **Fine-tune FR (FLEURS, LoRA r=16)** : 3 epochs overfit (WER test 22,9→44,2 %), 1 epoch
  22,8 % mais pas mieux que le base sur clips bench spontanés (FT 19–22 % vs base 11–22 %).
  Common Voice FR (gated HF) serait le bon dataset. Leçon : FLEURS = parole lue.
- **Calib DFC 4D obligatoire** : `(N,1,500,C)` — un calib aplati provoque
  `BadInputsShape`/`IndexError` en cascade. Worker `run_hef_pair_worker.py` a un `--dim`.

- **18/12 : coexistence GenAI + vision mesurée** (`bench/bench_coexist_genai.py`,
  `coexist_genai_stt_vision.json`) : LLM Llama3.2-1B + yolov8s en parallèle →
  **LLM 9,9 tok/s (inchangé), vision 0,6 img/s (vs 51 seul)** : le LLM genai sature
  le NPU et affame la vision. Règle opérationnelle : **ne pas faire tourner vision et
  LLM simultanément** si on veut du débit vision ; alterner les phases. La coexistence
  LLM+STT(genai)+vision avait déjà été validée (6,08 Go, `multimodel_genai_coexistence.json`).
- **18/12 : pipeline voix `apps/voice_qa.py`** (VAD énergie 3 ms → Whisper-Small hybride
  b00_05 NPU + b6–11 CPU → LLM genai) : fr_30s (48 s) → transcript en 23–25 s (~2× RT,
  goulot = décode CPU 10 s, enc NPU 2,1 s) puis réponse LLM. Llama3.2-1B : 7,6 tok/s
  mais refuse en FR ; **Qwen3-4B répond correctement en FR** (1,9 tok/s, 50 s/96 tok).
  Total 95 s avec Qwen3-4B, 36 s avec Llama-1B.

- **18/12 (soir) : veille + réglages** —
  - Zoo GenAI officiel v5.5.0 (`MODELS.rst`) : **rien de nouveau** vs nos 16 HEF + 3B extra ;
    le front est chez les modèles custom compilés (notre voie).
  - Sweep décodage Whisper-Small FR (host CPU, fr_60s) : défaut **20,2 %** WER,
    `repetition_penalty=1.2` **28,1 %** (pire) → garder le décodage par défaut.
  - Piège démo ASUS : **ne jamais créer 2 VDevice dans un même process** (bench_common +
    hailo_vdevice) → LIBUSB_FAILURE/wedge ; lancer chaque démo dans son propre process.
    `VDeviceParams.default().scheduling_algorithm` vaut déjà 1 (ROUND_ROBIN) — ne pas
    réassigner l'attribut (le setter attend l'enum, pas un int).

## Reste à faire

- Compiler les chunks QuaRot b16–b31 en chunks de 2 blocs (watchdog OK attendu), évaluer
  WER FR en 100 % HEF (objectif < 20 % vs 54 % actuel).
- Tester Parakeet TDT en français (WER + ×RT sur les clips `fr_*`).
- Retrouver une précision suffisante (≥ 95 % d'accord) sur le modèle compilé (GPU cloud,
  niveaux DFC 2/3), puis compiler un modèle utile (détection, OCR).
- Demander Whisper large-v3-turbo,ministral-3 3B et l'exposition des logits à Hailo sur
  leur forum.
- RAG : BM25 seul gagne (NDCG@5 0,474) — améliorer le dense NPU (meilleur embedder ou
  calibration) et alléger le reranker (804 ms actuellement).
- Démos ASUS non essayées sous Python 3.12.
