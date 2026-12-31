# Comparaison — notre dissection DFC 5.5.0 vs `l-nmch/hailo-10h-llm-compiler`

Source externe : https://github.com/l-nmch/hailo-10h-llm-compiler
(★29, MIT, DFC **5.3.0**, dernière mise à jour 2026-10-02 ; lu 30/12/2026,
`docs/status.md`, `docs/findings/index.md`, `docs/findings/quantization-recipe.md`).
Notre dissection : [`DISSECTION_REPORT.md`](DISSECTION_REPORT.md) (DFC **5.5.0**).

## Ce qui est confirmé par les deux approches

- Duplication du graphe en deux *network groups* `__prefill` / `__tbt`
  (1 token) avec `cache_input` / `cache_output` / `cache_concat` /
  `cache_pad` / `cache_slice` sur chaque paire K/V.
- `quantization_param` : entrée `a16_w16`, projections `a8_w4`.
- `use_saitama=True` (moteur bit-exact PyTorch/Triton, fallback CPU).
- Sliding-window attention : supportée nativement (`sliding_cache_size` /
  `sliding_prefill_size` chez nous ; chez eux, le masque est calculé côté
  hôte, donc **aucun changement d'exporteur** nécessaire — validé sur
  `Locutusque/TinyMistral-248M`).

## Où nous sommes plus avancés

| Sujet | Nous (DFC 5.5.0) | l-nmch (DFC 5.3.0) |
|---|---|---|
| Version du compilateur | Dissection 5.5.0 (image `2026-10`) | 5.3.0 (fixé dans `DFC_VERSION`) |
| Rotations QuaROT / SpinQuant | Documentées (`quarot.py`) + injectées dans le `.hef` (`rotation`) | Non mentionnées |
| GPTQ | `A8W4` / `A16W4` group-wise documenté | Recette empirique (voir ci-dessous) |
| Directive `mirror()` | Découverte clé : 1 bloc résolu, 27 clonés | Non documentée |
| LoRA | Tutoriel officiel caché (`r=32, alpha=64`, `a16_w16`) | Non couvert |
| Mesure sur matériel | SmolLM2-135M : prefill **4729,3 tok/s**, cos **0,93051** | Génération cohérente validée seulement sur TinyStories-25M (128 tokens) |

## Où ils sont plus avancés — à importer

1. **Finding 11 (top-priorité) — bug softmax de l'émulateur SDK.**
   `SoftmaxOp.call_hw_sim()` ignore le metadata `groups=NHEAD` de la HN et
   calcule une **une seule softmax sur tous les heads au lieu d'une par
   head**. Confirmé bit-exact, présent sur **tous** les checkpoints testés.
   **Le silicium réel n'a pas ce bug** (TinyStories génère de façon
   cohérente malgré le défaut d'émulation). Conséquence directe pour nous :
   **ne jamais utiliser le cos `SDK_NATIVE` / `SDK_BIT_EXACT` comme signal
   de fidélité d'attention** — notre cos 0,93051 doit être confirmé par
   mesure `InferModel` sur le métal, pas par émulation.
2. **Finding 7 — recette de quantification validée sur matériel.**
   `ew_add_fusing` **désactivé** (le laisser actif maligne les entrées des
   scopes dupliqués et corrompt l'argmax) ; `bias_correction` **activé**
   **avec `use_saitama=True, device=cuda` sur la directive elle-même**
   (sinon retour silencieux au CPU) ; `adaround` / `finetune`
   **désactivés** ; `compression_level=4`, `optimization_level=0`.
   Résultat : cos **0,960** et argmax exact sur silicium — au-dessus de
   notre 0,93051 sur SmolLM2-135M. **À tester dans notre proto-compilateur
   avant de chercher ailleurs l'écart de cos.**
3. **Finding 9 — layout mémoire du KV-cache.**
   `__prefill` et `__tbt` disposaient le cache partagé différemment alors
   que HailoRT le fait tourner comme un anneau d'entrées 1-token ; corrigé
   par conversions explicites `tf_rgb` ↔ `hailo_rgb` sur chaque arête de
   cache des deux groupes. Notre dissection documente la duplication mais
   **pas ce fix de format** — c'est probablement la cause de tout échec de
   génération multi-token si on compile sans lui.
4. **Finding 3 — largeurs asymétriques des entrées RoPE** : buffers
   cos/sin **K=128 / Q=256**, pas HD uniformes. Non documenté chez nous.
5. **Finding 5 — clé `hailo-config.json`** : le serveur lit
   `prefill_input_tokens_count` ; une variante `_size` est **silencieusement
   ignorée** (retour au défaut 96). À vérifier dans notre proto-compilateur
   pour lever le plafond de 2 048 tokens.
6. **Finding 12 — `lm_head` grand vocabulaire** : échec de placement en
   matmul monolithique (bug post-fuser DFC à shard fan-out ≥ 3) ; corrigé
   en dupliquant la chaîne ancêtre norm/slice par shard avant
   quantification. Validé sur Qwen2.5-0.5B (152K tokens).
7. **Finding 17 — temps de compilation** : `allocator_param(enable_auto_spatial_reshapes=False)`
   fait passer le placement `__tbt` de **1 h 22 → 15 min** sur
   SmolLM2-135M, décisions de placement identiques.
8. **Finding 16 — seuil `hidden` confirmé** : la génération base-scope
   dégénère en répétition constante pour `hidden ≥ 576` (8 checkpoints) ;
   cohérente seulement `hidden ≤ 288`. SmolLM2-135M a `hidden=576` — à
   reconfirmer avec le Finding 11 (l'émulateur masque le problème) avant
   de conclure sur notre cos.
9. **Finding 14 (ouvert)** : dérive numérique du prefill sur silicium
   (cos 0,858, mauvais argmax) sur le premier checkpoint grand vocabulaire
   — cause racine non trouvée.

## Statut honnête des deux côtés

- **Eux** : pipeline complet ONNX → HAR → chirurgie → quantification → HEF,
  génération multi-token cohérente via hailo-ollama — **validée de bout en
  bout sur TinyStories-25M uniquement** ; les checkpoints plus gros ont
  encore l'écart de fidélité `hidden` (Finding 16).
- **Nous** : dissection complète de DFC 5.5.0 + proto-compilateur ;
  prefill mesuré sur SmolLM2-135M (4729,3 tok/s, cos 0,93051) mais
  **génération multi-token non validée**.

## Prochaines étapes (proto-compilateur)

1. Appliquer la recette Finding 7 (ew_add_fusing off, bias_correction on
   avec Saitama/cuda, adaround/finetune off) et re-mesurer le cos
   SmolLM2-135M sur silicium.
2. Ajouter les conversions `tf_rgb` ↔ `hailo_rgb` sur les arêtes de cache
   (Finding 9) avant tout test de génération multi-token.
3. Vérifier la clé `prefill_input_tokens_count` (Finding 5) et les
   largeurs RoPE K=128/Q=256 (Finding 3).
4. Désactiver `enable_auto_spatial_reshapes` (Finding 17).
5. Ne plus jamais valider par cos `SDK_NATIVE` seul (Finding 11) :
   mesure `InferModel` sur le métal obligatoire.
