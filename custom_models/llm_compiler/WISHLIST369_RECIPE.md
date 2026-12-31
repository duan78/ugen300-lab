# WISHLIST369_RECIPE.md — LLM custom multi-chunk à KV-cache résident sur Hailo-10H

> Portage dans ce dossier des deux pièces génériques de la recette
> **wishlist369/gemma4-hailo10h** (MIT, © 2026 madmanjoe) — Gemma4-E2B (35 couches)
> compilé maison, 12 network groups résidents sur un seul VDevice Hailo-10H,
> ~2,3 tok/s (435 ms/token), top-1 86,2 % / top-5 97,7 % vs HF bf16.
> Référence clonée localement : `repos/gemma4-hailo10h/`.

## Ce qui a été porté ici

| Fichier | Rôle | Origine |
|---|---|---|
| `har_cache_rewrite.py` | Surgery du HAR multi-scopes : extraction de scope, duplication des `base_layer`, **offset des `cache_id`**, renommage du net, rescoping des artifacts fp | `compile/har_split_cid.py` (généralisé hors préfixe gemma4) |
| `multi_group_kv.py` | Runtime N chunks × (prefill + tbt) résidents : bindings, masques d'attention, chaînage KV, discipline `update_cache_offset` globale, génération tbtonly | `runtime/g4tbt.py` (généralisé) + `--selftest` sans matériel |

## Les trois pièges qui bloquent le multi-HEF KV (tous contournés côté wishlist369)

1. **`cache_id` numérotés depuis 0 dans CHAQUE HEF** → collision du CacheManager quand
   plusieurs chunks sont co-configurés ("Cache size mismatch" / NOT_FOUND).
   → `har_cache_rewrite.py --cache-off N` : espace d'ids distinct par chunk
   (chunk i → offset i × max_ids).
2. **Le CacheManager enregistre par nom de core-op** → chaque chunk doit avoir un nom de
   réseau distinct (`--net-name`, répercuté dans `metadata.json`).
3. **`update_cache_offset()` est GLOBAL au VDevice** : il avance *tous* les caches
   enregistrés d'un coup. L'appeler par chunk corrompt le flux KV silencieusement
   (mesuré chez eux : cos 0,986 → 0,774).
   → `multi_group_kv.py` : un seul appel par token, sur le PREMIER chunk de la chaîne,
   avec un gap ~3 ms (`--upd before|after`, `--gap`).

## Le pipeline complet (référence, côté DFC 5.4/5.5)

Scripts spécifiques Gemma chez wishlist369 (à adapter par modèle) :

```
convert/g4export.py   # découpe HF -> chunks (3 blocs/groupes chez eux)
convert/g4conv.py     # export ONNX par chunk (grammaire de couches DFC)
quant/p1_quant.py     # calibration + quantization (DFC)
compile/p1_compile.py # HAR multi-scopes KV (prefill 96 tok + tbt 1 tok)
compile/har_split_cid.py                    # -> notre har_cache_rewrite.py
runtime/g4tbt.py + g4rt_host.py             # -> notre multi_group_kv.py (+ host-side modèle-spécifique)
```

## Pièges restants (état upstream, à ne pas redécouvrir)

- **Handoff préfill→tbt du KV** : non résolu chez eux — contournement `mode="tbtonly"`
  (le prompt passe 1 token à la fois dans les groupes tbt : correct mais plus lent).
- **Allocateur DFC** : crash déterministe sur des groupes de 6 blocs → rester à
  **3 blocs par chunk** (12 groupes pour 35 couches chez eux).
- **Côté hôte modèle-spécifique** : embeddings, PLE (per-layer inputs), RoPE cos/sin,
  logits/final-norm restent côté hôte (`g4rt_host.py` chez eux) — à porter par modèle cible.

## Vers un LLM custom > 1,5 B (notre cible)

1. Choisir un modèle 2–4 B (ex. Qwen3-4B déjà présent en HEF officiel pour la comparaison,
   ou SmolLM2-360M/1.7B pour un premier bout-en-bout), le découper en chunks 3 blocs
   avec `cache_size` ~512+ et `use_saitama`/`mirror()` selon notre proto existant
   (`custom_llm_compiler.py`, `DISSECTION_REPORT.md`).
2. Compiler via le conteneur DFC (`hailo_ai_sw_suite_2026-10:1`) en un HAR multi-scopes KV
   par chunk ; passer chaque HAR dans `har_cache_rewrite.py` avec `--cache-off` croissant.
3. Brancher le côté hôte du modèle dans `multi_group_kv.MultiGroupKVRuntime`
   (emb/ple/rope/logits), valider la fidélité contre HF (cos après préfill, puis WER/score)
   — leur métrique : cos du hidden final vs `ref.npz` (voir `--ref` chez eux).
4. Règle d'or mémoire : `update_cache_offset` une seule fois par token ; aucune écriture
   de cache hors du premier chunk de la chaîne.

Statut ici : outillage porté + selftests hors matériel (`--selftest`, tests unitaires du
surgery sur HAR synthétique). La première compile réelle d'un chunk KV validé sur module
reste à faire dans une session DFC dédiée.
