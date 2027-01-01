# E7 — DFC 5.5.0 niveaux 2+ sur un GPU Google Colab (CLI `colab`)

Environnement **validé le 2027-01-01** : session Colab `ugen300-dfc-e7` (GPU **T4**),
Python **3.10.22** (`/content/dfc310`), TensorFlow 2.19.1 + CUDA (le GPU est vu par TF),
`hailo_sdk_client 5.5.0` + `hailo_model_optimization` + `hailo_model_zoo` importables,
`ClientRunner` OK — le **compilateur DFC 5.5.0 tourne sans Docker sur la VM Colab**.

## Crédit et coût

- `colab usage` — solde mesuré au 2027-01-01 : **200 compute units**.
- Session T4 active : **1,32 CU/h** → ≈ **150 h** de GPU disponibles.
- `colab stop -s ugen300-dfc-e7` libère la VM (les VMs inactives brûlent le crédit).

## Pourquoi T4

Le DFC n'utilise le GPU que pour le fine-tuning de quantization (niveau 2 : 4 époques sur
1 024 images) et AdaRound (niveaux 3/4, 320 époques). Un T4 suffit largement pour les
modèles vision de la classe MobileNetV4/YOLO-n ; monter en L4 seulement si un niveau 3
s'avère trop lent (4,8 CU/h).

## Installation (déjà faite sur la session ; procédure reproductible)

Les paquets Hailo n'existent pas sur PyPI et **Colab n'a pas de Docker** : on extrait les
paquets du venv DFC de notre container local `hailo_ai_sw_suite_2026-10` (py3.10) et on les
dépose dans un venv py3.10 de la VM.

```bash
# 1. Extraire les paquets du container local (~10 MB compressés)
docker exec ugen300_dfc bash -c "cd /local/workspace/hailo_virtualenv/lib/python3.10/site-packages && \
  tar czf /tmp/e7_hailo_pkgs.tar.gz hailo_sdk_client hailo_model_optimization hailo_platform \
    hailo.cpython-310-x86_64-linux-gnu.so hailo_sdk_common hailo_sdk_server \
    hailo_dataflow_compiler-5.5.0.dist-info hailo_model_zoo-5.5.0.dist-info \
    hailort-5.5.0.dist-info hailo_tappas_core_python_binding-5.5.0.dist-info && \
  tar czf /tmp/e7_model_zoo.tar.gz -C /local/workspace hailo_model_zoo"
docker cp ugen300_dfc:/tmp/e7_hailo_pkgs.tar.gz _dl/e7_hailo_pkgs.tar.gz
docker cp ugen300_dfc:/tmp/e7_model_zoo.tar.gz  _dl/e7_model_zoo.tar.gz

# 2. Envoyer sur la VM (⚠ Git Bash : MSYS_NO_PATHCONV=1 sinon /content/... devient C:/Program Files/Git/content/...)
MSYS_NO_PATHCONV=1 colab upload _dl/e7_hailo_pkgs.tar.gz /content/e7_hailo_pkgs.tar.gz
MSYS_NO_PATHCONV=1 colab upload _dl/e7_model_zoo.tar.gz  /content/e7_model_zoo.tar.gz

# 3. Environnement + validation (exécuter dans l'ordre ; chaque script est autonome)
colab exec -s ugen300-dfc-e7 -f scripts/e7_colab/e7_setup_a_uv_venv.py       --timeout 900
colab exec -s ugen300-dfc-e7 -f scripts/e7_colab/e7_setup_b_tf_deps.py       --timeout 1800
colab exec -s ugen300-dfc-e7 -f scripts/e7_colab/e7_setup_c_deploy_pkgs.py   --timeout 900
colab exec -s ugen300-dfc-e7 -f scripts/e7_colab/e7_setup_d_freeze_sync.py   --timeout 1800
colab exec -s ugen300-dfc-e7 -f scripts/e7_colab/e7_setup_e_sitecustomize.py --timeout 900
colab exec -s ugen300-dfc-e7 -f scripts/e7_colab/e7_validate.py              --timeout 900
# attendu en fin : TF 2.19.1 | GPUs 1 · sdk_client 5.5.0 · ClientRunner OK
```

## Pièges rencontrés (résolus dans les scripts)

| Piège | Fix |
|---|---|
| `uv venv` n'installe pas pip | utiliser `uv pip install --python /content/dfc310/bin/python ...` |
| `colab exec` timeout à 30 s de silence | passer `--timeout` (l'install TF est silencieuse plusieurs minutes) |
| protobuf 3.x vs 4.x (les `.pb2` hailo sont vieux) | `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` posé par un `sitecustomize.py` dans le venv (écrit par `e7_setup_e`) |
| `verboselogs`, `torchmetrics`, `torchvision` manquants | l'install batch `-r freeze` échoue en bloc au premier conflit → `e7_setup_d` installe **paquet par paquet** et continue ; torch/torchvision en wheels CPU |
| `hailo_tutorials`/`hailo_tools` (670 MB) | ne PAS les packer — seuls 5 paquets + dist-infos sont nécessaires |

## Lancer un compile niveau 2 (prochaine étape)

1. Uploader l'ONNX + le set de calibration (npz généré par `custom_models/make_calib.py`).
2. `custom_models/compile_sdk.py` s'exécute tel quel sur la VM (il n'importe que
   `hailo_sdk_client`/`hailo_model_optimization`) : `optimization_level=2` dans l'alls
   → le fine-tuning part sur le GPU TF.
3. Rapatrier le HEF (`colab download`) et l'évaluer avec `custom_models/check_hef.py`
   **sur le module** (Windows/Ubuntu) — la précision se mesure toujours on-device.
