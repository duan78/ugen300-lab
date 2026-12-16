# Utiliser d'autres modèles que ceux du zoo Hailo

L'UGen300 n'exécute qu'un seul format : le **`.hef`**, compilé pour l'architecture `hailo10h`.
Un ONNX, un PyTorch ou un safetensors ne se charge pas directement.

## État au 16/12/2026

| Type de modèle | Peut-on le compiler soi-même ? | Où on en est |
|---|---|---|
| Vision (classification, détection, segmentation, profondeur…) | Oui, avec le Dataflow Compiler de Hailo | chaîne préparée, compilateur pas encore téléchargé |
| LLM, VLM, Whisper | **Non** : Hailo ne met pas cet outil à disposition | rien à faire soi-même (voir plus bas) |

Ce qui a été vérifié sur cette machine :

- Docker Desktop est démarré et accessible depuis WSL Ubuntu (un conteneur de test tour).
- Un modèle absent du zoo (MobileNetV4-Conv-Small, classification ImageNet) est exporté en
  ONNX, vérifié contre PyTorch (écart maximal 2 × 10⁻⁵), avec son jeu de calibration.
- Le contrôle de précision d'un `.hef` face au modèle flottant est validé sur un modèle du
  zoo (regnetx_800mf) : même classe sur 28 images sur 32.
- La compilation elle-même n'a **pas** été exécutée : le compilateur se télécharge depuis la
  Hailo Developer Zone, derrière un compte. `compile_sdk.py` suit le flux du guide Hailo mais
  ses appels restent à confirmer au premier passage dans le conteneur.

## 1. Obtenir le compilateur (une fois, avec votre compte)

1. Créez un compte sur la [Hailo Developer Zone](https://hailo.ai/developer-zone/) et acceptez
   la licence.
2. Dans *Software Downloads*, téléchargez le **Dataflow Compiler** (Hailo AI Software Suite,
   version 5.x, pour Linux x86-64).
3. Chargez l'image Docker qu'il contient (voir `docker_setup.sh` ou le guide fourni dans
   l'archive) puis vérifiez : `docker images | grep -i hailo` dans Ubuntu.
4. Environ 30 Go d'espace disque et 24 Go de RAM réservables sont conseillés par Hailo.

## 2. Compiler un modèle vision

```bash
cd /mnt/c/Users/Arnaud/Desktop/ugen300/custom_models

# a. exporter le modèle en ONNX (fait ici pour MobileNetV4 ; Python Windows : .venv)
../.venv/Scripts/python export_onnx.py timm <nom timm> _downloads/<nom> --check ../bench/assets/zidane.jpg

# b. jeu de calibration + sorties de référence (112 images de COCO128)
../.venv/Scripts/python make_calib.py _downloads/calib/coco128/images/train2017 _downloads/<nom>/<nom>.json _downloads/<nom> --n 112 --test 16

# c. dans Ubuntu : compiler dans le conteneur
bash compile_in_docker.sh _downloads/<nom>
```

Le `.hef` arrive dans `_downloads/<nom>/build/`. Copiez-le dans `models/vision/`, mesurez-le
avec `bench/run_all.py --only vision --model <nom>`, puis contrôlez la précision :

```bash
../.venv/Scripts/python check_hef.py --hef <nom>.hef --onnx _downloads/<nom>/<nom>.onnx --images _downloads/calib/coco128/images/train2017
```

Limites habituelles : entrée de forme fixe, opérations à remplacer si le compilateur les
refuse, précision INT8 à vérifier après compilation (c'est le rôle de `check_hef.py`).

## 3. LLM, VLM, Whisper : pas de compilation possible

Vérifié le 16/12/2026 :

- Hailo n'ouvre pas le flux de compilation des modèles GenAI. Sur le forum, l'équipe écrit
  (mai et juin 2026) : « For the time being, our Dataflow Compiler supports only non-GenAI
  models », sans date annoncée
  ([fil 19368](https://community.hailo.ai/t/hailo-10-ai-hat-2-converting-onnx-llms-to-hef-ollama-embedding-support/19368)).
- Les `.hef` GenAI viennent donc uniquement de Hailo : 15 modèles en v5.5.0, listés dans
  [MODELS.rst](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst).
  Ni Mistral ni Whisper large-v3-turbo n'existent au format HEF (adresses testées : 404).
- Le seul outil communautaire,
  [hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler), se présente comme
  « highly experimental » : texte cohérent validé sur un modèle de 25 M de paramètres, tous
  les modèles de taille réelle restent dégradés.
- [`hailo-whisper`](https://github.com/hailocs/hailo-whisper) ne convertit que tiny et base.

Pour un modèle GenAI absent de la liste, la seule voie est de le demander à Hailo (forum,
section Hailo-10H) et de suivre leurs versions.

## 4. Fichiers de ce dossier

| Fichier | Rôle |
|---|---|
| `export_onnx.py` | modèle timm → ONNX (float32, forme fixe, opset 13) + fiche `.json` |
| `make_calib.py` | jeu de calibration (`.npy`) et sorties de référence (`.npz`) |
| `compile_sdk.py` | ONNX → HEF par le SDK du compilateur, **à lancer dans le conteneur** |
| `compile_in_docker.sh` | lance `compile_sdk.py` dans l'image Docker du compilateur |
| `check_hef.py` | même classe que le modèle flottant sur combien d'images ? |
| `reference/` | fichiers de configuration du zoo Hailo, servant de modèles de rédaction |
| `_downloads/` | modèles exportés, jeux de calibration, modèle du zoo de contrôle |

## 5. Modèles déjà compilés par Hailo mais absents du paquet ASUS

Avant de compiler quoi que ce soit, vérifiez si Hailo ne l'a pas déjà compilé : 249 modèles
vision `.hef` pour Hailo-10H sont listés dans
[hailo_model_zoo/cfg/networks](https://github.com/hailo-ai/hailo_model_zoo/tree/master/hailo_model_zoo/cfg/networks)
(adresses `https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/<nom>.hef`).
Onze d'entre eux ont été mesurés sur ce module : voir `bench/results/REPORT.md`.

## 5 bis. Prochaine étape concrète

Dans le volet navigateur à droite, connectez-vous sur la page « Log In • Hailo » ; je
télécharge alors le compilateur, je confirme les appels de `compile_sdk.py` et je lance la
première compilation (MobileNetV4-Conv-Small, déjà prêt).
