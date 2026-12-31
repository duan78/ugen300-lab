# Comparaison — 3 approches de compilation LLM Hailo-10H (30/12/2026)

Trois pipelines indépendants compilent des LLM hors model zoo, avec des
stratégies radicalement différentes. Nos mesures et leurs mesures ne sont
**pas directement comparables** (préfill vs décodage, cos vs top-1, 8-bit
vs INT4) — le tableau le précise.

## Les trois approches

| | **Nous** — dissection des `.alls` officiels | **l-nmch/hailo-10h-llm-compiler** | **HenryYoon/hailo10h-offzoo** |
|---|---|---|---|
| DFC | **5.5.0** | 5.3.0 | **5.5.0** |
| Point de départ | `.alls` officiels téléchargés (`dev-public.hailo.ai`) | Checkpoint HF → ONNX → HAR → chirurgie → quantification → HEF | Graphe hand-written **depuis les poids HF**, bloc par bloc — **ni ONNX, ni runtime GenAI** |
| Mécanisme clé | `mirror()` : 1 bloc résolu, 27 clonés | Duplication `__prefill` / `__tbt`, conversions `tf_rgb` ↔ `hailo_rgb` sur les arêtes de cache | « Block dictionary » : RoPE, attention (softmax décomposé), GQA, MLP gated, norm à gain séparé |
| Quantification | GPTQ A8W4/A16W4, QuaROT/SpinQuant documentés | Recette Finding 7 validée (ew_add_fusing off, bias_correction on, adaround/finetune off) | **Poids 8-bit** (SmolLM2, Qwen2.5) |
| Statut | Préfill mesuré : SmolLM2-135M **4729,3 tok/s**, cos **0,93051** ; génération multi-token non validée | Génération cohérente validée sur **TinyStories-25M uniquement** (128 tokens) | **5 modèles fonctionnels** de bout en bout (mesures ci-dessous) |
| Failles connues | cos SDK_NATIVE non fiable (Finding 11 l-nmch) | `hidden ≥ 576` → génération dégénère (Finding 16) | Coût de chaînage des chunks super-linéaire (voir ci-dessous) |

## Résultats mesurés d'offzoo (Pi 5 + Hailo-10H, DFC/HailoRT/firmware 5.5.0)

« top-1 » = accord next-token avec le modèle d'origine (teacher forcing).
Temps de puce hors lookup d'embedding et `lm_head` (côté hôte).

| Modèle | Chunks | Top-1 | Temps puce / token |
|---|---|---|---|
| microGPT | 1 | 75,1 % | 4,4 ms (228 tok/s) |
| TinyStories-LLaMA2-25M | 2 × 2 blocs | 80,9 % | 22,4 ms (44,7 tok/s) |
| **SmolLM2-135M** | **10 × 3 blocs** | **70,1 %** | **178,9 ms (5,6 tok/s)** |
| **Qwen2.5-0.5B-Instruct** | **12 × 2 blocs** | **78,0 %** | **211,4 ms (4,7 tok/s)** |
| Gemma 4 E2B | 12 (1 construit ici, 11 = HEF 5.4 du projet d'origine) | 86,7 % | 421 ms |
| LFM2-350M | non terminé : 1ᵉʳ chunk compile, précision trop faible | — | — |

Génération libre (avec `lm_head` sur le CPU du Pi) : TinyStories 16,8 tok/s,
SmolLM2 3,2 tok/s, Qwen2.5-0.5B 1,2 tok/s, Gemma 4 ≈ 1,25 tok/s.
Chaque chunk correspond au modèle d'origine en émulation flottante
(**cos 1,000000**) : l'écart top-1 vient uniquement de la quantification.
Un chunk Qwen2.5-0.5B prend **26–62 min** à compiler sur desktop.

## Ce qu'on en apprend (et ce qu'on n'y apprend pas)

1. **Le chaînage de chunks coûte cher et non-linéairement** : la mise à
   jour de l'offset du KV-cache par token passe de 0,6 ms (1 chunk
   SmolLM2) à **53 ms (10 chunks)**. Notre architecture `__prefill` /
   `__tbt` à 2 groupes (officielle) évite ce coût — c'est un argument
   fort pour rester sur le modèle officiel plutôt que le découpage en
   chunks, sauf si le modèle ne tient pas en 2 groupes.
2. **8-bit vs INT4** : offzoo obtient top-1 70–86 % en 8-bit ; notre
   proto-compilateur vise INT4 (GPTQ A8W4). Le compromis vitesse/précision
   n'est pas mesuré sur le même modèle — à tester avec `compression_level=4`
   (désormais paramétrable dans `generate_alls_scripts`).
3. **LFM2 échoue dans le MLP du 2ᵉ bloc conv** (cos 0,955–0,974 en
   émulateur bit-exact) : les conv causales gated sont le point faible
   des graphes hand-written, pas l'attention.
4. **Prefill reste le talon d'Achille de l'approche chunks** : offzoo
   traite les prompts **un token à la fois** ; notre préfill mesuré à
   4729 tok/s (SmolLM2-135M) est le point fort de l'approche officielle
   `__prefill` à `prefill_size` tokens.
5. **Préfill non comparé** : leurs tok/s sont du *décodage* ; nos
   4729 tok/s sont du *préfill*. Le décodage officiel mesuré chez nous
   (Llama 3,2 1B : ~10,6 tok/s) reste supérieur aux 5,6 tok/s puce
   d'offzoo pour SmolLM2-135M, mais les modèles diffèrent.

## À importer dans notre proto-compilateur

- ✅ Fait 30/12 : recette Finding 7 (`bias_correction` activé, adaround /
  finetune désactivés, calibset 32) dans `generate_alls_scripts`.
- ✅ Fait 30/12 : `compression_level` et `compiler_optimization_level`
  paramétrables (défauts inchangés) pour tester INT4 (`=4`) et `max`.
- À faire (carte requise) : mesurer le décodage d'un HEF `__tbt`
  compilé avec la recette Finding 7 et comparer le cos/top-1 à
  l'émulation (Finding 11 : mesure `InferModel` sur le métal uniquement).
- À surveiller : `wishlist369/gemma4-hailo10h` (graph hand-written Gemma 4,
  DFC 5.4) — source des 11 HEF réutilisés par offzoo.
