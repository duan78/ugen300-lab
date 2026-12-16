# Utiliser d'autres modèles que ceux du zoo Hailo

L'UGen300 n'exécute qu'un seul format : le **`.hef`**, compilé pour l'architecture `hailo10h`.
Un ONNX, un PyTorch ou un safetensors ne se charge pas directement.

## État au 16/12/2026

| Type de modèle | Peut-on le compiler soi-même ? | Où on en est |
|---|---|---|
| Vision (classification, détection, segmentation, profondeur…) | Oui, avec le Dataflow Compiler de Hailo | **chaîne vérifiée de bout en bout** ; précision à améliorer (voir §6) |
| LLM, VLM, Whisper | **Non** : Hailo ne met pas cet outil à disposition | rien à faire soi-même (voir §3) |

Ce qui a été fait sur cette machine :

- Un modèle absent du zoo (MobileNetV4-Conv-Small, classification ImageNet 1 000 classes,
  entrée 256 × 256) est exporté en ONNX, compilé, et tourne sur le module :
  `.hef` de 3,6 Mo, 2,8 ms par image, 354 img/s, 1 068 img/s en lot de 8.
- Temps de compilation : analyse 1 s, quantification 40 à 210 s (selon le niveau),
  compilation 15 s, sur CPU.

## 1. Obtenir le compilateur (une fois, avec votre compte)

1. Créez un compte sur la [Hailo Developer Zone](https://hailo.ai/developer-zone/) et acceptez
   la licence.
2. Dans *Software Downloads*, téléchargez la **Hailo AI Software Suite** pour Docker
   (`hailo_ai_sw_suite_<version>_docker.zip`, 8 Go ; elle contient le Dataflow Compiler 5.5.0).
3. Chargez l'image : `docker load -i <fichier .tar>` dans Ubuntu (image de 29 Go une fois
   chargée, 24 Go de RAM conseillés).
4. Démarrez le conteneur : `scripts/wsl_dfc_start.sh` (Docker Desktop doit tourner). Il monte
   l'espace de travail sur `/ugen300` et installe le paquet `torchmetrics` qui manque à l'image
   officielle (sans lui, le SDK du compilateur ne s'importe pas).

## 2. Compiler un modèle vision

Depuis Git Bash, à la racine de l'espace de travail :

```bash
# a. exporter le modèle en ONNX + fiche .json (Windows, Python du .venv)
.venv/Scripts/python custom_models/export_onnx.py timm <nom timm> custom_models/_downloads/<nom> --check bench/assets/zidane.jpg

# b. jeu de calibration (1 024 images) + 128 images de test avec les sorties de référence
.venv/Scripts/python -I custom_models/make_calib.py <dossier d'images> custom_models/_downloads/<nom>/<nom>.json custom_models/_downloads/<nom> --n 1024 --test 128

# c. compiler (conteneur), puis vérifier chaque étape dans l'émulateur du compilateur
bash custom_models/compile_in_docker.sh _downloads/<nom> --level 1
```

Sans `--level`, le compilateur prend le niveau 0 dès qu'il n'y a pas de GPU : la précision
n'est pas optimisée (voir §6). Les fichiers arrivent dans `custom_models/_downloads/<nom>/build/` :

| Fichier | Rôle |
|---|---|
| `<nom>.alls` | script de modèle : couche de normalisation, niveau d'optimisation |
| `<nom>_hailo_model.har` | modèle analysé, poids d'origine |
| `<nom>_quantized.har` | modèle quantifié (à rouvrir pour recompiler sans tout refaire) |
| `<nom>.hef` | **le fichier à copier dans `models/vision/`** |

## 3. Contrôler la précision

À chaque étape, dans l'émulateur (conteneur, lent sur CPU : compte 10 min pour 128 images) :

```bash
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu -u arnaud -- bash /mnt/c/Users/Arnaud/Desktop/ugen300/scripts/wsl_dfc_exec.sh \
  scripts/dfc/compile.sh _downloads/<nom> --level 1
```

Sur le module (rapide) : copiez le `.hef`, puis

```bash
.venv/Scripts/python custom_models/check_hef.py --hef <fichier.hef> --onnx <fichier.onnx> --images <dossier> --n 128
```

`check_hef.py` compte sur combien d'images le `.hef` donne la même classe que le modèle
flottant. Puis la vitesse : `bench/run_all.py --only vision --model <nom>`.

## 4. LLM, VLM, Whisper : pas de compilation possible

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

## 5. Avant de compiler : Hailo l'a peut-être déjà fait

249 modèles vision `.hef` pour Hailo-10H sont listés dans
[hailo_model_zoo/cfg/networks](https://github.com/hailo-ai/hailo_model_zoo/tree/master/hailo_model_zoo/cfg/networks)
(adresses `https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v5.5.0/hailo10h/<nom>.hef`).
Onze d'entre eux ont été mesurés sur ce module : voir `bench/results/REPORT.md`.

## 6. Précision : le piège du niveau d'optimisation

Le compilateur quantifie en INT8 à partir d'un jeu de calibration. Sans GPU, il se limite au
**niveau 0** (égalisation seulement) et affiche : « Reducing optimization level to 0 (the accuracy
won't be optimized…) ». Mesuré sur MobileNetV4-Conv-Small, même classe que le modèle flottant :

| Compilation | Sur le module (128 images) | Émulateur (128 autres images) |
|---|---|---|
| niveau 0, 112 images de calibration | 51/128 | 6/16 |
| niveau 0, 1 024 images | 56/128 | 52/128 |
| **niveau 1 (égalisation + correction de biais), 1 024 images** | **89/128** | **93/128** |
| niveau 2 (+ réglage fin), 1 024 images, sur CPU | 1/128 : modèle détruit | non vérifié |

Le nombre d'images n'est donc pas la cause : c'est le niveau. Un niveau demandé explicitement
dans le script de modèle est conservé même sans GPU :

```
normalization1 = normalization([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])
model_optimization_flavor(optimization_level=1)
```

Niveaux (documentation du compilateur, `mo_config.py`) : 0 égalisation ; 1 + correction de
biais ; 2 + réglage fin (4 époques, 1 024 images) ; 3 et 4 AdaRound (320 époques). Les niveaux 2
et plus sont prévus pour GPU : sur CPU, le niveau 1 prend 211 s et fonctionne ; le niveau 2
(363 s) rend le modèle inutilisable. Le `.hef` retenu est donc celui du niveau 1
(`build_l1/`, copié dans `models/vision/mobilenetv4_conv_small_l1.hef` : 2,9 ms, 342 img/s,
1 054 img/s en lot de 8).

**Limite actuelle : 72 % d'accord, contre 88 % pour un modèle du zoo mesuré avec le même
outil (regnetx_800mf).** Pour faire mieux : compiler avec un GPU (niveau 2 par défaut), ou
niveaux 3 et 4 (AdaRound, très long, GPU quasi obligatoire). Une machine avec GPU NVIDIA n'a
pas été essayée ici.

À noter : ces images sont des photos COCO, éloignées d'ImageNet ; la marge moyenne entre les
deux premières classes du modèle flottant n'y est que de 1,46, donc une partie des écarts vient
d'images incertaines. Une mesure sur des images ImageNet de validation reste à faire.

## 7. Pièges rencontrés

- **Montage** : monter l'espace de travail sur `/local` masque toute la suite (elle vit dans
  `/local/workspace`). Notre conteneur monte donc l'espace sur `/ugen300`.
- **`torchmetrics` manquant** dans l'image officielle. `pip install torchmetrics` sans
  précaution remplace le PyTorch de la suite : installer avec `--no-deps`. Se refaire après
  chaque recréation du conteneur (`wsl_dfc_start.sh` s'en charge).
- **Appels WSL** : un argument placé après le script ne passe pas (`--level ''`) ; écrire la
  valeur dans le script.
- Le `.hef` de niveau 1 est dans `_downloads/mobilenetv4_conv_small/build_l1/` ; les `.har`
  intermédiaires ne sont pas dans le dépôt.

## 8. Fichiers de ce dossier

| Fichier | Rôle |
|---|---|
| `export_onnx.py` | modèle timm → ONNX (float32, forme fixe, opset 13) + fiche `.json` |
| `make_calib.py` | jeu de calibration (`.npy`) et images de test + sorties de référence (`.npz`) |
| `compile_sdk.py` | ONNX → HEF par le SDK du compilateur, **à lancer dans le conteneur** |
| `compile_in_docker.sh` | lance la compilation dans le conteneur depuis Windows |
| `check_hef.py` | même classe que le modèle flottant sur combien d'images ? (sur le module) |
| `tools/verify_har.py` | même contrôle, étape par étape, dans l'émulateur |
| `reference/` | fichiers de configuration du zoo Hailo, servant de modèles de rédaction |
| `_downloads/` | modèles exportés, jeux de calibration, modèle du zoo de contrôle |
