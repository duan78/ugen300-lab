# UGen300 USB (Hailo-10H) — bench, modèles et imports

## État de l'installation

| Élément | État |
|---|---|
| Pilote + runtime HailoRT 5.5.0 (Windows x64) | installé dans `C:\Program Files\HailoRT` |
| Firmware du module | 5.5.0, après provisionnement avec l'image ASUS (obligatoire sur module neuf) |
| Python | `.venv` (Python 3.12) avec `hailort` 5.5.0, OpenCV, numpy, scipy, sounddevice, PyTorch CPU, timm, ONNX |
| Modèles | 40 fichiers `.hef` (41 Go) : 23 dans `models/vision`, 16 dans `models/genai`, 1 dans `models/genai_extra` |
| Démos ASUS | clonées dans `repos/ugen300-demos`, modèles reliés par liens durs |
| Docker | Docker Desktop installé ; intégré à WSL Ubuntu depuis le 16/12 (réglage `IntegratedWslDistros`, sauvegarde dans `_dl/docker_settings-store.backup.json`) |
| Modèles hors zoo | vision : compilateur Hailo installé (conteneur Docker `ugen300_dfc`), chaîne vérifiée, un modèle compilé et mesuré ; LLM/VLM/Whisper : compilation impossible |

## Lancer le bench

```bat
cd C:\Users\Arnaud\Desktop\ugen300\bench
set PATH=C:\Program Files\HailoRT\bin;%PATH%
..\.venv\Scripts\python run_all.py
```

Résultats dans `bench/results/REPORT.md` (et un fichier JSON par modèle).

| Option | Effet |
|---|---|
| `--only vision` | un seul type : `vision`, `llm`, `vlm`, `stt` |
| `--model yolov8m` | filtre sur le nom du fichier |
| `--quick` | test rapide (moins d'images et de répétitions) |

Un seul processus à la fois sur le module : deux benchs en parallèle se perturbent (le second
reçoit `HAILO_LIBUSB_FAILURE`).

Mesures :

- **Vision** : latence par image (moyenne, médiane, p95), images/s en appel synchrone et par lot de 8.
- **LLM** : vitesse de préfill (tokens d'entrée/s), délai du premier token, vitesse de décodage, vitesse globale, pour trois longueurs de prompt.
- **VLM** : mêmes mesures avec une image, sur une description et sur un comptage.
- **Whisper** : temps de traitement, multiple du temps réel, taux d'erreur sur les mots (accents ignorés), sur 6 clips français et anglais de 6 à 68 s.
- **Français (LLM)** : `bench_llm_fr.py`, 34 questions à choix multiple, score indicatif.
- **Coûts Whisper** : `bench_whisper_scaling.py`, coût d'une fenêtre de 10 s et d'un token.

Le jeu audio se régénère avec `powershell -File bench\make_audio.ps1`.

## Le modèle à choisir par usage (mesures du 16/12/2026)

| Usage | Modèle | Pourquoi |
|---|---|---|
| Détection, vitesse | YOLOv8s | 44 mAP, 19 ms, 53 img/s (133 en lot de 8) |
| Détection, précision | YOLOv8m ou YOLOv11m | 49–50 mAP, 26–27 ms, 37–39 img/s |
| Pose | YOLOv8s pose | 56 AP, 31 ms, 33 img/s |
| OCR texte | PaddleOCR v6 small reconnaissance | 44 img/s, précision publiée 77 (60 pour v5 mobile) |
| Profondeur | Depth Anything v2 small | 58 img/s en 224×224 |
| Image ↔ texte, classification sans entraînement | SigLIP2 base image encoder | 60 img/s |
| Embeddings de texte (recherche, RAG) | all-MiniLM-L6-v2 | 164 img/s |
| LLM, vitesse | Llama 3.2 1B | 10,2 tok/s, premier token à 0,35 s ; français 44 % |
| LLM, compromis en français | Gemma4-E2B | 5,8 tok/s, premier token à 0,45 s ; français 59 % |
| LLM, qualité | Qwen3 4B | français 88 % ; 2,1 tok/s, trop lent pour le dialogue |
| LLM, prompts longs, code | Qwen2.5-Coder 1.5B ou Qwen2 1.5B | préfill 300 tok/s, 8,5 tok/s ; français 29–50 % |
| Vision + texte | Qwen2-VL 2B | 7,1 tok/s, premier token à 1,0 s |
| Voix, anglais | Whisper Small | 5 % de mots faux, 2,9× temps réel |
| Voix, français | Whisper Medium | 19 % de mots faux, 1× temps réel ; le seul acceptable |

À garder en tête :

- Les images de vision sont du bruit aléatoire redimensionné : la mesure couvre l'accélérateur seul.
- Les LLM écrivent de 41 à 257 tokens selon le modèle : comparer les tok/s de décodage, pas les temps totaux.
- Les clips français de Whisper sont synthétisés par une voix de synthèse, avec des textes de référence sans accents ; les chiffres écrits en lettres gonflent le taux d'erreur.
- Le score de français est un indicatif : 34 questions faites maison, un item vaut près de 3 points.
- Tous les LLM et VLM sont limités à un contexte de 2 048 tokens dans ces fichiers.

## Ce que cette carte peut faire (règles mesurées)

- **Décodage LLM limité par la mémoire : tok/s ≈ 14 Go/s ÷ taille du `.hef` en Go** (12 à 19 sur
  huit modèles récents ; l'ancien Llama 3.2 3B de 2026, plus lourdement quantifié, tombe à 9).
  Nos débits correspondent à ceux publiés par Hailo à 5 % près.
  Conséquence : un modèle de 3 B tient en mémoire mais tourne vers 3–5 tok/s, un 7–8 B vers 2–3 tok/s.
- **L'USB ajoute 12 à 25 ms par appel synchrone** par rapport aux chiffres de Hailo (mesurés sur
  PCIe), davantage pour les grosses sorties en float32. Les modèles légers sont donc limités par
  le câble : YOLOv8s donne 53 img/s seul et 133 en lot de 8 ; YOLO26, plus rapide sur PCIe,
  n'apporte rien ici.
- **Whisper** : sur Medium, une fenêtre de 10 s coûte 1,04 s et un token 133 ms. En appliquant
  l'équilibre de large-v3-turbo (32 couches encodeur, 4 décodeur), il tournerait vers 2,6–2,9×
  temps réel, entre Small et Medium, avec une bien meilleure précision. Ce modèle n'existe pas
  au format HEF.
- **Limite mémoire** : Qwen3-VL-4B (6,5 Go) coupe le service du module au chargement, sauf si
  la tokenisation se fait côté client (`optimize_memory_on_device=True`).

## Modèles hors du zoo Hailo

- **Vision** : compilables avec le Dataflow Compiler (compte Hailo Developer Zone requis),
  installé ici dans le conteneur Docker `ugen300_dfc`. Chaîne vérifiée de bout en bout :
  MobileNetV4-Conv-Small (absent du zoo) compilé en 4 min sur CPU, 3,6 Mo, 354 img/s sur le
  module. Piège : sans GPU le compilateur quantifie au niveau 0 et la précision s'effondre
  (44 % d'accord avec le modèle d'origine) ; demander `--level 1` la remonte à 72 % (88 % pour
  un modèle du zoo au même outil). Le niveau 2, prévu pour GPU, détruit le modèle sur CPU :
  aller au-delà demande une machine à GPU NVIDIA. Détails et
  mode d'emploi : `custom_models/README.md`.
- **LLM, VLM, Whisper** : Hailo ne fournit pas l'outil, et seuls leurs 15 `.hef` existent.
  Ni Mistral ni Whisper turbo ne peuvent être produits ici : à demander sur le forum Hailo.
- Avant de compiler, vérifier les 249 `.hef` vision déjà compilés par Hailo pour Hailo-10H.

## Si le module ne répond plus

Les commandes renvoient `Communication closed`, `LIBUSB_FAILURE` ou « not enough free devices ».
La cause des blocages rencontrés le 15/12 était le réglage d'alimentation Windows
**« Gestion de l'alimentation du lien USB 3 »** (économie d'énergie maximale). Il est maintenant
désactivé (AC et batterie) : ne pas le réactiver tant que le module est utilisé. Vérification :

```bat
powercfg /q SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 d4e98f31-5ffe-4ce1-be31-1b38b384c009
```

Si le module ne répond plus malgré cela : `pnputil /restart-device "USB\VID_0B05&PID_1D6F\HRT-USB-001"`
en administrateur recharge le firmware sans débrancher ; sinon débrancher et rebrancher.
Le service `hailo_usb_service` doit rester en démarrage automatique : c'est lui qui charge le
firmware à chaque branchement (le module n'en garde pas en mémoire).

## Lancer une démo ASUS

```bat
cd C:\Users\Arnaud\Desktop\ugen300\repos\ugen300-demos
..\..\.venv\Scripts\python Y1\main.py --hef yolov8m.hef --source 0
```

Les démos sont annoncées pour Python 3.10 ; elles n'ont pas encore été essayées avec cet environnement (3.12).
