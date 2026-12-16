# Dissection Technique : Compilateur GenAI interne Hailo DFC 5.5.0 (`qwen2_1.5b_instruct_compilation.alls` & `Saitama`)

Ce document synthétise l'analyse directe du code interne livré dans l'image Docker **Hailo AI Software Suite `2026-10` (DFC 5.5.0)** et des scripts officiels de compilation LLM téléchargés depuis `https://dev-public.hailo.ai/v5.5.0/blob/`.

---

## 1. Architecture du pipeline GenAI caché dans DFC 5.5.0

Contrairement au discours public de Hailo (« DFC ne supporte pas les modèles GenAI »), **l'intégralité du backend de compilation LLM est présent en clair en Python** dans `/local/workspace/hailo_virtualenv/lib/python3.10/site-packages/` :

| Module dans DFC 5.5.0 | Rôle exact |
|---|---|
| `hailo_model_optimization/algorithms/quarot/quarot.py` | Rotations de Hadamard **QuaROT / SpinQuant** (élimine les outliers d'activations avant quantification INT4) |
| `hailo_model_optimization/algorithms/gptq/` | Quantification **GPTQ** 4-bit par groupes (`A8W4` / `A16W4` group-wise) |
| `hailo_model_optimization/algorithms/decompose_conv_a16_w4/` | Décomposition matérielle des projections en activations 16-bit × poids 4-bit |
| `hailo_model_optimization/saitama/` | **Saitama** : moteur PyTorch/Triton bit-exact remplaçant Keras/Acceleras pour les LLM (`use_saitama=True`), **avec fallback CPU natif** (`torch.device("cuda" if torch.cuda.is_available() else "cpu")` dans `algorithms/utils/utils.py`) |
| `hailo_model_optimization/aang/casual_llm/` | Adaptateur d'émulation auto-régressive `PREFILL` + `TBT` avec KV-cache |
| `hailo_sdk_client/post_fuser/algorithms/llm_modifications.py` | Transformations post-fuser spécifiques aux graphes LLM |
| `hailo_sdk_client/post_quantization/algorithms/duplicate_llm_to_network_groups.py` | **Duplique automatiquement** un graphe LLM mono-passe en deux *network groups* : `<scope>__prefill` (`prefill_size` tokens) et `<scope>__tbt` (1 token), et injecte les couches `cache_input`, `cache_output`, `cache_concat`, `cache_pad`, `cache_slice` pour chaque paire K/V ! Supporte aussi **Sliding Window Attention** (`sliding_cache_size`, `sliding_prefill_size` — Mistral / Gemma !) |
| `hailo_sdk_client/tools/layers/external_resources_utils.py` | Injecte `tokenizer.json`, `hailo-config.json`, tables `embed`, RoPE (`cos`/`sin` : `tile`, `factor`, `theta`) et matrice `rotation` QuaROT dans `ProtoGenAI` du `.hef` |
| `hailo_tutorials/notebooks/DFC_7_LoRA_Tutorial.ipynb` | Tutoriel officiel caché pour compiler des adaptateurs LoRA (`r=32, alpha=64` sur `gate_proj`/`up_proj`/`down_proj` en `a16_w16`) via `runner.load_lora_weights()` |

---

## 2. Dissection de `qwen2_1.5b_instruct_compilation.alls` (4 447 lignes, 1,41 Mo)

Téléchargé depuis `https://dev-public.hailo.ai/v5.5.0/blob/qwen2_1.5b_instruct_compilation.alls` (disponible en `HTTP 200 OK` avec `qwen2_1.5b_instruct.alls` et `qwen2_1.5b_instruct.q.har` de 40,5 Go).

### Répartition des commandes
* `buffers` : 2 231 | `compilation_param` : 1 282 | `defuse` : 315 | `shortcut` : 191 | `join` : 136 | `place` : 123 | `concat` : 77 | `format_conversion` : 30 | `context` : 29 | **`mirror` : 2**

### Découverte clé #1 : La directive `mirror(...)`
Sur les 28 blocs Transformer (`block0` à `block27`), Hailo **ne résout le placement/routage QUE d'un seul bloc (`block0`)** :
* `block0` : **1 614 lignes** (854 en `__prefill`, 760 en `__tbt`).
* `block1`..`block27` : **12 lignes chacun** (6 en `__prefill`, 6 en `__tbt` — 100 % identiques entre `block1` et `block27` !).
* 1 seule ligne clone toute la topologie, les `defuse`, les `context` et le `place` de `block0` sur les 27 autres blocs :
  ```text
  mirror(<scope>__prefill/block0__, [<scope>__prefill/block1__, ..., <scope>__prefill/block27__])
  mirror(<scope>__tbt/block0__, [<scope>__tbt/block1__, ..., <scope>__tbt/block27__])
  ```

### Découverte clé #2 : Le motif `tf_rgb_to_hailo_rgb` + `spatial_reshape(..., collapse=True)`
Le Hailo-10H ne peut pas traiter efficacement des tenseurs 1D larges (`1 × 96 × 1536` ou `1 × 500 × 1280`) en tampon de ligne SRAM. Hailo convertit **à coût matériel nul (`collapse=True`)** :
* Entrée prefill (`1 × 96`) → grille 2D `12 × 8` (`spatial_reshape, 12, 8, collapse=True`) précédée de `tf_rgb_to_hailo_rgb`.
* Entrée KV-cache (`1 × 1952`) → grille 2D `244 × 8` (`spatial_reshape, 244, 8, collapse=True`).
* Sortie KV-cache (`12 × 8`) → `1 × 96` via `hailo_rgb_to_tf_rgb` + `spatial_reshape, 1, 96, collapse=True`.

### Découverte clé #3 : Découpage exact d'un bloc Transformer (`block0`)
* **`__prefill` (7 contextes pour `block0` + 1 global + 8 pour la tête LM `conv225`)** :
  * `context_0` : `RMSNorm1` (`online_token_equalization_layer_normalization1`) + `Q/K/V` (`conv1/2/3`, chacun `defuse(..., 2)` + `CONV_WEIGHT_GROUPS`) + RoPE + `cache_concat_matmul1` + `QK^T` (`matmul1` avec `defuse(..., 2, defuse_type=INPUT_FEATURES, splitter=True)`).
  * `context_1` : `cache_concat_matmul2` + `Softmax` (`defuse_block(..., defuse_count=2)`) + `Attn@V` (`matmul2`).
  * `context_2` : `O_proj` (`conv5`) + résiduel `ew_add4` + `RMSNorm2` + `up_proj` (`conv7`, split 2×7 + `CONV_WEIGHT_GROUPS`).
  * `context_3` : `gate_proj` (`conv6`, split 2×7 + `CONV_WEIGHT_GROUPS`) + `SiLU * up` (`ew_mult5` en `EW_MULT_ON_MAC` × 4).
  * `context_4..5` : `down_proj` (`conv8` en `CONV_MIXED_PRECISION`, réparti sur 2 contextes).
  * `context_6` : résiduel `ew_add5`.
* **`__tbt` (4 contextes pour `block0` + 1 global + 8 pour la tête LM)** :
  * Plus compact car `seq_len = 1` (toute l'attention tient dans `context_0` !).

### Découverte clé #4 : Pourquoi la limite de 2 048 tokens est purement logicielle
Dans `duplicate_llm_to_network_groups.py`, `cache_size` est un simple paramètre de la commande `.alls` :
```text
set_kv_cache_global_params(prefill_size=96, cache_size=4096)
```
Hailo a figé `cache_size=2048` pour la compatibilité avec les modules M.2 **4 Go**. Sur l'UGen300 **8 Go**, les modèles 1B–2B disposent de > 5 Go libres permettant `cache_size=4096` ou `8192`, et les architectures à *Sliding Window* (Mistral / Gemma) peuvent même utiliser `sliding_cache_size` pour réduire encore la RAM KV-cache.
