# AUDIT_APPROFONDI.md — audit externe (recherches web) et challenges à tester

> **Principe directeur (16/12/2026)** : audit et challenges revus sous l'angle
> **« 100 % sur le module UGen300, hôte minimal et agnostique »**. Le module est
> *bus-powered* (2,5 W < 4,5 W d'un port USB 3.0) et embarque 8 Go de LPDDR4X : un hôte
> à 4 Go de RAM avec un simple port USB 3.0 (5 Gbps, ex. Raspberry Pi 4) suffit. Toute
> piste qui suppose un CPU/GPU hôte puissant est notée **[H] hors périmètre** (fallback
> uniquement si le module est indisponible).

Audit réalisé le 16/12/2026 à partir de recherches web croisées avec l'état du dépôt.
**Méthode** : chaque affirmation du dépôt confrontée aux sources publiques récentes
(forum Hailo, arXiv, docs officielles, dépôts GitHub, benchmarks communautaires). Les
sources web sont des données à vérifier, pas des vérités : les contradictions avec nos
mesures sont notées « À VÉRIFIER ».

Légende : **[T]** à tester · **[C]** à corriger/approfondir · **[A]** à appliquer ·
**[V]** à vérifier (contradiction) · **[H]** hors périmètre (nécessite un hôte puissant).

> **MAJ 17/12** (résultats mesurés, voir `bench/results/`) : async pipeline validé
> (**2,4–4,5×** vs synchrone) · multi-processus **impossible sur USB** (lock retenu) ·
> **Parakeet TDT 6-HEF = 9–11× RT, WER 0–2,6 % EN** (meilleur STT module) · VAD par
> énergie retenu (yamnet NPU trop cher) · thermique stable à 50 °C · RAG : **BM25 seul
> meilleur** (rerank NPU à retravailler) · QuaRot : chunks de 2 blocs (pic 280→57),
> compilation en cours avec `context_switch` désactivé.

Sources complètes en fin de document.

---

## 1. Compilation GenAI custom — le constat « impossible » est à nuancer

- Thread 19368 [S2] **confirme** : DFC officiel = non-GenAI seulement « for the time being ».
- **Mais** thread 19685 [S1] : `l-nmch/hailo-10h-llm-compiler` (MIT) compile un LLM HF →
  HEF self-contained pour Hailo-10H, servi via hailo-ollama, « prefill numerically exact »,
  DFC 5.3.0, >12 incompatibilités HF corrigées. **[V]** à comparer à notre proto
  (cos 0,924 sur `proto_tiny_4k.hef`) sur un vrai 1.5B.
- Toujours **aucun HEF officiel** Whisper large/turbo niministral [S1, S5].

**Challenges** : [T] porter les correctifs de l-nmch dans `custom_models/llm_compiler/` ;
[T] compiler SmolLM2-360M/Qwen2-1.5B des deux côtés, comparer cos + tok/s sur le module ;
[A] post forum (19368 + 19685) pour turbo/ministral.

---

## 2. QuaRot / SpinQuant — la clé du bloc 20

- QuaRot (arXiv:2404.00456) [S6] : Hadamard en ligne → INT4 de bout en bout.
- **SpinQuant** (arXiv:2405.16406, ICLR 2025) [S7] : rotations apprises (Cayley), 2
  Hadamards/bloc, ~8 % d'overhead, **+2,0 à +28,6 pts** vs QuaRot+RTN (Llama-2 7B /
  Llama-3 70B W4A4KV4). Le DFC embarque `algorithms/quarot/` ; nos mesures : le pic du
  bloc 20 passe de 279 à 47 (−5,9×).

**Challenges** : [T] recompiler les chunks Whisper `b16_23`/`b24_31` avec QuaRot (et
SpinQuant si exposé) → WER FR < 20 % en 100 % HEF (vs 54 %) ; [T] QuaRot dans le proto
LLM pour un futur 7B en INT4 (~4 Go, tient en 8 Go) ; [C] documenter le mapping
outlier → rotation → couche.

---

## 3. Contexte LLM > 2 048 — YaRN + recompilation

- La limite 2 048 vient de `hailo-config.json` embarqué dans le `.hef`
  (`max_context_capacity`) **et** de `cache_size` dans le `.alls`. Le patch hex est
  déconseillé (risque de corruption) → **recompiler** [S38].
- YaRN (arXiv:2309.00071) [S8] : extension 2048→8192 avec ~10× moins de fine-tuning que
  l'interpolation de positions.
- SWA Mistral/Gemma : `sliding_cache_size` supporté par le moteur Hailo.

**Challenges** : [T] presets 8k/16k + YaRN (factor, theta) sur Qwen2.5-1.5B, needle test
à 4k/6k (`bench_genai_limits.py --context-scaling` étendu) ; [T] `sliding_cache_size=4096`
sur preset Mistral-3B ; [V] la loi 14 Go/s tient-elle quand le KV-cache triple ?

---

## 4. Concurrence — contextes, network groups, multi-processus

- Table de context-switch : **~64 frame sets in-flight max** en scheduled mode [S12] —
  cohérent avec nos 88 contextes → `HAILO_RESOURCE_EXHAUSTED(81)`.
- **Plusieurs network groups dans un seul HEF** : switch de réseau sans recharger le HEF,
  overhead de context-switch fortement réduit [S39, S40]. Thread 6000 [S11] : joindre des
  petits modèles en un seul contexte.
- `group_id` + ROUND_ROBIN + `multi_process_service="true"` (chaîne) pour le partage
  multi-processus [S9, S10] — **échec connu sur Windows** (thread 19253,
  `HAILO_INTERNAL_FAILURE(8)`, HailoRT 4.23) → [V] retester sur 5.5.0.

**Challenges** : [T] bench A/B group_id sur 5.5.0 Windows ; [T] HEF multi-network-groups
(yolo26n + scrfd + minilm) vs 3 HEF séparés ; [T] 4 modèles vision en round-robin vs
séquentiel.

---

## 5. Latence USB — async, pipelining, bande passante (LEVIER PRINCIPAL sur module)

- `run_async(bindings)` + `job.wait(timeout_ms)` + **plusieurs bindings**, jobs soumis
  avant la fin du précédent → jusqu'à **64 frame sets in-flight** ; c'est le moyen
  standard de cacher la latence USB (400+ fps YOLOv8n en pipeline) [S33, S34].
- USB 3.1 Gen 2 (UGen300) : 10 Gbps théoriques, **~1,2 Go/s réels** [S32]. En host minimal
  (USB 3.0 5 Gbps) : ~600 Mo/s → le câble est encore plus limitant → **batch et pipeline
  encore plus importants**.
- PCIe > USB en débit brut (thread 19320 : yolov8m USB < Model Zoo) — on reste en USB,
  donc on compense par le batch/async.

**Challenges** : [T] bench vision en async profond (N bindings, 64 in-flight) vs synchrone
vs lot de 8, profils USB 5 Gbps et 10 Gbps ; [T] `bench_multistream.py` + pipeline async
pour saturer le NPU malgré l'USB ; [C] mesurer la bande passante USB réelle du host
(`hailortcli` / test de transfert).

---

## 6. Stabilité USB / alimentation / thermique — recette complétée

- powercfg confirmé [S13] : USB 3 Link Power Management → 0 (GUID `d4e98f31-...`,
  subgroup `2a737441-...`) + selective suspend `48e6b7a6-...` → 0 + **Device Manager :
  décocher la gestion d'alimentation de chaque hub USB** + PCIe ASPM off + redémarrage.
- Issue D3 wake (inférence qui échoue après idle) : contournement Linux `no_power_mode=Y`
  + ASPM L1 off (thread 20105) [S14] → sur Windows USB, vérifier la désactivation de la
  gestion d'alimentation du périphérique Hailo.
- **Thermique** [S41] : throttling ~75 °C, plateau 73–74 °C en continu ; thread 19218 :
  dégradation **irréversible** (125 → 41 fps) en minutes sur USB, seul un reboot hôte
  restaure → `hailortcli run --measure-temp` en bench long, et watchdog thermique.
- **Alimentation** [S29] : UGen300 bus-powered, 2,5 W typ < 4,5 W (900 mA) d'un port
  USB 3.0 standard → aucun hub alimenté requis, plug-and-play y compris sur Pi 4.

**Challenges** : [C] preflight = powercfg + hubs USB + périphérique Hailo ; [T] test
60 min idle puis inférence (reproduire/infirmer le D3 USB) ; [T] bench long avec
`--measure-temp`, tracer fps vs température.

---

## 7. Host minimal — le module porte tout

- UGen300 fonctionne sur **Raspberry Pi 4** (USB 3.0 5 Gbps, rétrocompatible) avec 2–4 Go
  de RAM hôte : le module a ses 8 Go LPDDR4X, l'inférence ne dépend pas du host [S30].
- hailo_usb_service + HailoRT sont légers : **4 Go de RAM hôte suffisants** pour l'inférence
  de base [S31].
- LPDDR4X-4267 du module : **17 Go/s peak** [S35] — cohérent avec notre loi mesurée
  tok/s ≈ 14 Go/s ÷ taille .hef. Plafond pratique : ~**3 B params INT4** en 8 Go.

**Challenges** : [C] profil `bench --host minimal` (USB 5 Gbps, 4 Go RAM) dans tous les
benchs ; [T] reproduire le bench clé sur un Pi 4 si disponible ; [A] documenter la config
minimale dans le README (USB 3.0 OK, 2,5 W bus-powered).

---

## 8. Niveaux DFC — confirmation + compilation déportée

- Niveaux confirmés [S15] : 0 = égalisation (fallback si pas de GPU **ou** < 1024 images) ;
  1 = + biais (pas de GPU — cohérent avec nos 89/128) ; 2 = fine-tune 4 époques/1024 images
  (GPU) ; 3/4 = AdaRound (GPU + 1024 images). Le warning « Reducing optimization level
  to 0 » vient de `mo_config.py`.
- **Compilation déportée** : la compile DFC (24 Go RAM, GPU pour 2+) se fait hors du poste
  minimal (cloud) ; le poste minimal n'inférera que.

**Challenges** : [T] GPU cloud 2 h → niveaux 2/3, viser ≥ 95 % d'accord (vs 72 %) ;
[C] build guard « Reducing optimization level » = échec dans `scripts/dfc/compile.sh` ;
[T] calibration ImageNet ≥ 1024 images.

---

## 9. Quantification INT4 — surtout LLM/VLM, vision en INT8

- Hailo-10H : 40 TOPS INT4 / 20 TOPS INT8 [S36]. INT4 = W4A8 pour les LLM (perte 1–2 %
  MMLU/ARC/HellaSwag pour les 1.5–8B) ; la vision reste en INT8 (meilleure précision).

**Challenges** : [T] INT4 weight-only sur un custom LLM (via proto + GPTQ du DFC) ;
[V] comparer précision INT8 vs INT4 sur MobileNetV4 custom.

---

## 10. Constrained decoding / logits — gap confirmé, contournements on-device

- Thread 20105 [S14] : Hailo-10H (5.5.0) **sans logits ni constrained output**. Standard
  serveur 2026 : XGrammar (< 40 µs/token, ~1 % TPOT, default vLLM/SGLang/TRT-LLM) [S18].

**Challenges** : [C] taux de retries JSON dans `bench_genai_limits.py --json-tools` ;
[T] function-calling model comme voie structurée ; [A] demander logits + guided decoding
au forum Hailo.

---

## 11. LoRA sur Hailo-10H — piège de précision

- Contraintes officielles : **FFN only, r=32, alpha=64** [S19]. Thread 19798 : LoRA
  Qwen2-1.5B tourne mais **39 % on-device vs 100 % GPU**.

**Challenges** : [T] LoRA r=32 FFN-only FR (juridique/code) + score sonde FR avant/après
**sur le module** ; [V] comparer avec notre proto `use_saitama=True`.

---

## 12. STT module-first — VAD on-NPU, Whisper-Small FR fine-tuné, Kokoro

- **VAD on-NPU** : `yamnet.hef` (zoo_bench, 521 classes incl. parole) utilisable comme VAD
  on-NPU [S37] ; alternative quasi gratuite : VAD par énergie (numpy) côté hôte minimal.
- **Whisper-Small fine-tuné FR** : LoRA sur MLS/CommonVoice (WER ~9,65 publié,
  `whisper-small-cv11-french`) puis compile via `hailocs/hailo-whisper` (DFC 5.x, chunks
  encodeur/décodeur) ; piège : erreur kernel shape MatMul à l'export (thread 20009) [S42].
  hailo-whisper ne couvre officiellement que tiny/base, mais le HEF stock de
  Whisper-Small existe dans le zoo GenAI.
- **Kokoro** : seul l'encodeur ALBERT est publié en HEF (6 contextes = **6× la latence**
  d'un HEF 1 contexte) [S43] → leçon : minimiser les contextes ; decoder/StyleBERT/PL-BERT/
  vocoder à compiler.
- Anti-hallucination [S23] : VAD + chunks 30 s **avec overlap**, `condition_on_previous_text=False`, `repetition_penalty` 1,1–1,3, `temperature=0` + fallback, seuils
  `compression_ratio` 2,4.

**Challenges** : [T] VAD yamnet.hef sur le module vs énergie numpy, mesurer le gain RTF/WER
sur `fr_60s` ; [T] fine-tune whisper-small FR (LoRA, MLS) → export → compile → WER FR
vs Medium (19 %) à > 1× RT ; [C] ajouter `condition_on_previous_text=False` et seuils
à `bench_whisper_penalty.py` ; [T] compiler le decoder Kokoro en 1–2 contextes ;
**[H]** faster-whisper ROCm iGPU Strix Halo (11,5× RT, jusqu'à 30×) et CPU 16 threads
(4,3–4,7× RT, WER 13–15 %) : **fallback hors périmètre** — le module reste la cible.

---

## 13. Vision — export natif Ultralytics

- `model.export(format="hailo", name="hailo10h")` compile directement en HEF INT8 via DFC
  [S24] — chaîne plus simple que notre pipeline manuel. YOLO26 (janv 2026) supporté.

**Challenges** : [T] fine-tuner YOLO26n/s sur dataset custom (plaques FR, EPI), export
natif, mesurer mAP + img/s vs zoo ; [A] notre constat « YOLO26 inutile sur USB » reste
vrai en vitesse brute — le gain est sur dataset custom.

---

## 14. RAG edge — tout sur le module, BM25 hôte gratuit

- Pattern 2026 [S25] : BM25 + dense (E5/MiniLM NPU) → **RRF k=60** → reranker
  cross-encoder (MiniLM/BGE) sur top 50–100, timeout 100 ms → fallback RRF top-5,
  NDCG@k / Recall@k. BM25 tourne sur n'importe quel hôte minimal (texte uniquement).

**Challenges** : [C] `apps/npu_rag.py` : BM25 + RRF avant le reranker NPU, top-50 + timeout,
NDCG@5 sur 20 questions ; [T] e5-small custom vs MiniLM-L6-v2 sur jeu FR (NDCG).

---

## 15. Veille versions — état au 16/12/2026

- **HailoRT 5.5.0 = dernier release confirmé** (pas de 5.6/5.7) [S26].
- **ASUS UGen300 : dernier firmware officiel ASUS = 5.3.0** (mai 2026) [S27] ; on tourne
  en 5.5.0 via le provision ASUS (fonctionne).
- **Zoo GenAI v5.5.0** [S5] : Mistral-7B-Instruct (~14 Go) **existe en HEF** — [V] ne
  tiendra pas en 8 Go (plafond ~6,8 Go mesuré) mais à documenter ; Whisper = tiny/base/
  small/medium seulement ; nouveautés v5.5.0 : Gemma4-E2B, Qwen3-VL-4B, Whisper-Medium.

**Challenges** : [T] tenter le chargement de Mistral-7B.hef (14 Go) pour confirmer le
plafond DRAM ; [A] cron de veille : diff `MODELS.rst` + `hailo.ai/releases` + page ASUS.

---

## 16. Speculative decoding on-device — piste ouverte

- Peu de données publiées sur Hailo-10H [S28], mais faisable avec notre proto :
  draft = SmolLM2-135M custom (4 729 tok/s prefill) + target = Qwen2.5-1.5B, même VDevice.

**Challenges** : [T] mesurer taux d'acceptation + tok/s effectif vs décodage seul.

---

## 17. Conso et perf/watt — chiffres de référence

- Hailo-10H : 2,5 W typ, 16 TOPS/W INT4 / 8 TOPS/W INT8, idle ~3,2 W [S44] ; Hailo-8 :
  26 TOPS INT8 à 2,5 W (10,4 TOPS/W). Bus-powered confirmé [S29].

**Challenges** : [T] wattmètre USB en bench vision + LLM → publier img/s/W et tok/s/W.

---

## Tableau récapitulatif des challenges (module-first)

| # | Challenge | Statut 17/12 | Réf. | Sur module ? | Résultat / gain |
|---|---|---|---|---|---|
| 1 | Async `run_async` + bindings multiples (profils USB) | ✅ **validé** | §5 [S33,S34] | ✅ oui | **2,4–4,5×** vs sync (squeezenet 515→1687 fps) |
| 2 | QuaRot/SpinQuant sur chunks Whisper b16–31 | 🔄 **en cours** | §2 [S6,S7] | ✅ oui | export OK (pic 280→57) ; compile 8 chunks de 2 blocs lancée (`--plain`) ; objectif WER FR < 20 % |
| 3 | VAD (yamnet NPU vs énergie) | ✅ **résolu** | §12 [S37] | ✅ oui | **énergie gagne** (0,012 s, WER 27,1 % vs 31,1 % sans) ; yamnet NPU trop cher (1,16 s) |
| 4 | Whisper-Small fine-tuné FR → compile HEF | [T] | §12 [S42] | ✅ oui | WER FR < 19 % à > 1× RT |
| 5 | group_id multi-processus sur 5.5.0 Windows | ✅ **testé négatif** | §4 [S9,S10] | ✅ oui | impossible sur USB (LIBUSB 98) → lock `bench/.LOCK` retenu |
| 6 | HEF multi-network-groups vs séparés | ✅ **testé** | §4 [S39,S40] | ✅ oui | en async8, **2 HEF séparés gagnent** (539,8 > 490,5 paires/s) → ne pas joindre |
| 7 | YaRN 8k/16k sur Qwen2.5-1.5B + needle 4k/6k | [T] | §3 [S8,S38] | ✅ oui | contexte > 2 048 |
| 8 | LLM custom 360M–1B + speculative decoding on-device | [T] | §16 [S28] | ✅ oui | tok/s × 1,5–2 ? |
| 9 | Pipeline l-nmch vs notre proto sur 1.5B | [V/T] | §1 [S1] | ✅ oui | LLM custom fiable |
| 10 | Balayage zoo + recommandateur | ✅ **fait** | repo | ✅ oui | 226 .hef, 331 JSON, `RECOMMENDATIONS.md` (Pareto, 134 modèles) |
| 11 | RAG BM25+RRF+rerank, NDCG | ✅ **mesuré** | §14 [S25] | ✅ oui | **BM25 seul meilleur (NDCG@5 0,474)** ; rerank top-20 dégrade (0,313, 804 ms) → à alléger |
| 12 | GPU cloud niveaux DFC 2/3 (compile déportée) | [T] | §8 [S15] | ⚙️ compile hors poste | précision custom ≥ 95 % |
| 13 | YOLO26 custom via export Ultralytics natif | [T] | §13 [S24] | ✅ oui | détection custom |
| 14 | Thermique + conso wattmètre | ✅ **partiel** | §6, §17 [S41,S44] | ✅ oui | soak 15 min : stable ~220 fps, 46→50 °C (pas de throttling) ; wattmètre restant |
| 15 | Mistral-7B HEF (14 Go) → plafond DRAM | [T] | §15 [S5] | ✅ oui | combo 6,08 Go OK mesuré ; ~6,8 Go utiles |
| 16 | Parakeet TDT (6 HEF comm.) STT module | ✅ **validé EN+FR** | §12 | ✅ oui | **EN : 9–11× RT, WER 0–2,6 %** ; **FR : 9,6–10,4× RT mais WER 27,6–30,2 %** → Whisper-Medium (19 % à 1× RT) reste meilleur en FR |
| 17 | Kokoro decoder NPU, pipeline voix 100 % module | [T] | §12 [S43] | ✅ oui | encoder mesuré (26 ms, 38 fps) ; decoder à compiler |
| 18 | Preflight + lock + watchdog + profil host minimal | ✅ **livré** | §6, §7 [S13,S29-31] | ✅ oui | `preflight.py`, `bench/.LOCK`, `scripts/watchdog.py`, `requirements.txt` 2 profils |
| 19 | LoRA r=32 FFN-only + score FR on-device | [T] | §11 [S19] | ✅ oui | piège 39 % à mesurer |
| 20 | Post forum Hailo (turbo, ministral, logits) + veille cron | [A] | §1,§10,§15 | — | upstream |
| H1 | faster-whisper ROCm iGPU Strix Halo (11,5–30× RT) | [H] | §12 [S45] | ❌ host GPU | **fallback si module HS** |
| H2 | faster-whisper CPU 16 threads (4,3–4,7× RT) | [H] | §12 | ❌ host CPU | **fallback si module HS** |

---

## Sources

- [S1] Forum 19685 « I compiled an LLM for the hailo-10h » + `l-nmch/hailo-10h-llm-compiler` : https://community.hailo.ai/t/i-compiled-an-llm-for-the-hailo-10h/19685 · https://github.com/l-nmch/hailo-10h-llm-compiler
- [S2] Forum 19368 « DFC supports only non-GenAI » : https://community.hailo.ai/t/hailo-10-ai-hat-2-converting-onnx-llms-to-hef-ollama-embedding-support/19368
- [S5] Zoo GenAI `MODELS.rst` v5.5.0 : https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst
- [S6] QuaRot arXiv:2404.00456 : https://arxiv.org/abs/2404.00456
- [S7] SpinQuant arXiv:2405.16406 (ICLR 2025) : https://arxiv.org/abs/2405.16406 · https://github.com/facebookresearch/SpinQuant
- [S8] YaRN arXiv:2309.00071 : https://arxiv.org/abs/2309.00071
- [S9] DeepWiki HailoRT VDevice management (group_id) : https://deepwiki.com/hailo-ai/hailort/6.2-device-and-vdevice-management
- [S10] hailo-apps `running_parallel.md` + forum 19253 (multi_process_service échoue sur Windows) : https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/running_parallel.md · https://community.hailo.ai/t/hailonet-multi-process-service-true-fails-immediately-with-hailo-internal-failure-8-on-windows-hailort-4-23-0/19253
- [S11] Forum 6000 « Joining multiple models into a single context » : https://community.hailo.ai/t/joining-multiple-models-into-a-single-context/6000
- [S12] Forum 18730 (6 services) + issue turboembed #3165 (64 frame sets) : https://community.hailo.ai/t/hailo-10h-successfully-loading-6-services-as-hot-available-apis-via-vdevice-inference-context-management/18730
- [S13] powercfg USB suspend / hubs Device Manager : https://learn.microsoft.com/en-us/answers/questions/5547158/ · https://www.flamingo.run/blog/usb-selective-suspend
- [S14] Forum 20105 (pas de logits/constrained output, D3 wake, `no_power_mode=Y`) : https://community.hailo.ai/t/hailo-10h-ai-hat-2-llm-feedback-classification-accuracy-gap-vs-cpu-no-logits-constrained-output-d3-wake-issue/20105
- [S15] Niveaux DFC 0–4, GPU, 1024 images : https://community.hailo.ai/t/problem-wigh-gpu-on-hailo-warning-reducing-optimization-level-to-0/18264 · https://community.hailo.ai/t/optimiziation-warnings-meaning/9429
- [S18] XGrammar constrained decoding : https://xgrammar.mlc.ai/docs/latest/start/constrained_decoding.html
- [S19] LoRA Hailo (r=32 FFN-only) + forum 19798 (39 % on-device) + 20085 (VLM) : https://community.hailo.ai/t/lora-hef-qwen2-1-5b-runs-on-hailo-10h-but-scores-below-the-base-model-100-on-gpu-39-on-device/19798
- [S23] Anti-hallucination Whisper 2026 : https://localaimaster.com/blog/whisper-hallucination-fix · https://github.com/openai/whisper/discussions/1606
- [S24] Ultralytics export Hailo natif + forum 19678 : https://docs.ultralytics.com/integrations/hailo
- [S25] RAG hybride 2026 (BM25+dense→RRF k=60→rerank top 50–100) : https://sidhya.studio/posts/hybrid-search-bm25-vector-rerank-production-2026
- [S26] Hailo releases (5.5.0 dernier) : https://hailo.ai/releases/ · https://community.hailo.ai/t/july-2026-software-update/19661
- [S27] ASUS UGen300 downloads (firmware 5.3.0) : https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/helpdesk_download?model2Name=UGen300-USB-8G
- [S28] Speculative decoding edge NPU (peu de chiffres Hailo-10H) : https://arxiv.org/html/2603.23640v1
- [S29] UGen300 bus-powered 2,5 W < 4,5 W USB 3.0 : https://www.asus.com/motherboards-components/ai-accelerator/ugen/ugen300-usb-8g/ · https://linuxgizmos.com/asus-ugen300-usb-ai-accelerator-targets-edge-inference-with-hailo-10h/
- [S30] UGen300 sur Raspberry Pi 4 (USB 3.0 5 Gbps), hôte 2–4 Go RAM suffisant : https://www.cnx-software.com/2026/08/03/299-99-asus-ugen300-usb-ai-accelerator-hailo-10h-8gb-lpddr4/
- [S31] HailoRT léger, 4 Go RAM hôte suffisants : https://github.com/hailo-ai/hailort
- [S32] USB 3.1 Gen 2 réel ~1,2 Go/s : https://asmr.education/faq/usb-c/usb-3-1-gen-2-maximum-bandwidth-explained
- [S33] run_async + bindings multiples pour cacher la latence USB (400+ fps) : https://community.hailo.ai/t/run-async-call-blocking/17169 · https://github.com/hailo-ai/hailort/blob/master/hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py
- [S34] 64 frame sets in-flight scheduled mode ; PCIe > USB (thread 19320) : https://github.com/ai-pipestream/turboembed/issues/3165 · https://community.hailo.ai/t/yolov8m-fps-lower-than-model-zoo-on-ugen300-hailo-10h/19320
- [S35] LPDDR4X-4267 17 Go/s peak, decode ~7–10 tok/s 1.5–3B, plafond ~3B INT4/8 Go : https://dl.acm.org/doi/pdf/10.1145/3812836.3814998 · https://community.hailo.ai/t/what-is-the-bandwidth-between-hailo-10h-and-ddr4/18104
- [S36] INT4 = LLM/VLM (W4A8, perte 1–2 %), vision en INT8 : https://www.geniatech.com/hailo-8-vs-hailo-10h/ · https://github.com/hailo-ai/hailo_model_zoo
- [S37] yamnet.hef = VAD on-NPU via classes parole : https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/README.md
- [S38] hailo-config.json `max_context_capacity` dans le .hef ; patch hex déconseillé, recompiler : https://deepwiki.com/hailo-ai/hailo_model_zoo_genai
- [S39] Plusieurs network groups dans un seul HEF, switch sans recharger : https://community.hailo.ai/t/inquiry-on-multiple-network-groups-and-multiple-networks-in-one-network-group/133 · https://github.com/hailo-ai/hailort/tree/master/hailort/libhailort/examples
- [S40] Forum 19342 « Context switching latency on Hailo-10H » : https://community.hailo.ai/t/context-switching-latency-on-hailo-10h/19342
- [S41] Thermique : throttle ~75 °C, plateau 73–74 °C ; thread 19218 dégradation irréversible USB 125→41 fps : https://coreconduit.com/techlounge/guides/raspberry-pi/hailo-10h-setup.html · https://community.hailo.ai/t/hailo-10h-throughput-degrades-irreversibly-within-minutes-of-continuous-use-125-41-fps-only-host-reboot-recovers/19218
- [S42] hailocs/hailo-whisper (DFC 5.x, chunks encodeur/décodeur) + forum 20009 (whisper-small fine-tuné, piège MatMul) + 19528 (KV-cache) + whisper-small-cv11-french WER 9,65 : https://github.com/hailocs/hailo-whisper · https://community.hailo.ai/t/compiling-a-fine-tuned-whisper-small-for-hailo-10h/20009 · https://huggingface.co/bofenghuang/whisper-small-cv11-french
- [S43] Kokoro-82M encodeur HEF hailo10h (6 contextes = 6× latence) : https://huggingface.co/cstr/Kokoro-82M-encoder-hailo10h/blob/main/README.md
- [S44] Hailo-10H 2,5 W typ, 16/8 TOPS/W, idle 3,2 W ; Hailo-8 10,4 TOPS/W INT8 : https://specpicks.com/reviews/hailo-10h-raspberry-pi-5-on-device-llm-tokens-2026 · https://www.geniatech.com/hailo-8-vs-hailo-10h/
- [S45] faster-whisper ROCm Strix Halo (gfx1151, 11,5× RT f16, ~30× int8 streaming) — **[H] host GPU** : https://github.com/nabe2030/faster-whisper-rocm-strix-halo
- [S46] Forum 19530 « a16_w16 on a transformer encoder is not a blanket allocator wall — 3-stage cascade » (DFC 5.3, Hailo-10H) : https://community.hailo.ai/t/hailo-10h-dfc-v5-3-0-a16-w16-on-a-transformer-encoder-is-not-a-blanket-allocator-wall-its-a-3-stage-cascade-attention-crash-a16-conv-nan-exponent-needs-super-defuse-what-is-the-intended-16-bit-path/19530
- [S47] FLEURS (fr_fr) parquet via API HF + pyarrow (contourne torchcodec) : https://huggingface.co/datasets/google/fleurs

## 18. Quantification transformers sur Hailo-10H — murs mesurés le 17/12/2026

- **Per-tensor INT8 obligatoire pour les activations** (per-channel = poids seulement).
  Conséquence mesurée sur Whisper : un sink d'activations (±278 sur ~5/1280 canaux, bloc 20
  du turbo ; ±790 sur small bloc 6) + un bulk ~1 → résolution INT8 ~2,2 → bulk noyé.
  Métrique piège : le cosinus raw aplati est dominé par le sink (0,99) ; utiliser le cos
  **standardisé par token** (0,2 réel) ou post-LN (0,05).
- **a16_w16 / a16_w8 = mur « mercury »** (DFC 5.5.0, cible hailo10h) : crash LN decomp en
  16 bits sur tenseurs 3D, `precision_change` non supporté sur Add/ew résiduels,
  `Agent infeasible` même à resources 0.95. Forum 19530 rapporte la même cascade
  (attention crash → a16-conv nan → super-defuse) en DFC 5.3.
- **Décodeur monolithique 4 blocs seq64** : non compilable (`Agent infeasible` sur
  conv_feature_splitter10_1). Rester en 4 HEF 1-bloc chaînés (158 ms/tok) ou CPU (49 ms/tok).
- **Overhead par HEF ≈ 23 ms** : 16 chunks 1-bloc = 375 ms/win = aussi lent que le CPU
  FP32 (376 ms/win) → découper en 1 bloc n'apporte rien ; viser 2–4 blocs/HEF.
- `hailocs/hailo-whisper` (cloné dans `repos/`) ne supporte officiellement que
  tiny/base (Hailo-8 era) ; pour small/turbo sur 10H, notre pipeline chunké custom reste
  la voie. Forum 19528 (KV-cache Whisper fine-tuné custom sur 10H) à suivre.
- **Fine-tune FR en cours** : LoRA r=16 de whisper-small sur FLEURS FR (3 193 clips ~9 h,
  parquet lus directement via pyarrow + soundfile, torchcodec inopérant sur ce venv CPU),
  `custom_models/whisper_fr_finetune/`. Smoke : WER 24,8 % (FLEURS test) après 16 éch.

## 19. Couverture réelle & familles non testées (18/12/2026)

**Vision zoo** : quasi totale — 33/33 catégories, **228/231 HEF téléchargés benchmarkés**
(`models/zoo_bench`, `bench/results/vision_*.json`) ; les 18 du catalogue non téléchargés
sont des doublons de modèles déjà testés sous `models/vision/` (yolov8m, scrfd_10g, minilm_v2a…).
Les 23 "gaps" pressentis (fast_sam_s, bert_base_uncased, CLIP text encoders, paddle v5/v6
variants, depth_anything_v2_vits, bytetrack, stark, mivolo, attributs, deeplab/segformer,
espcn/real_esrgan, deit/swin…) étaient **déjà benchmarkés** — `RECOMMENDATIONS.md` ne montre
que les fronts de Pareto, pas toute la couverture.

**GenAI zoo officiel v5.5.0** (`MODELS.rst`) : rien de neuf vs nos 16 HEF + Llama3.2-3B.

**Trous réels pertinents** :
1. **LLM 7B/8B INT4 sur 10H** (Qwen2.5-7B, Llama-3-8B ≈ 5,2 Go — tient dans les 8 Go) :
   pas au zoo officiel (plafond 4B). Voies : compilateur communautaire
   `l-nmch/hailo-10h-llm-compiler` (cloné dans `repos/`, expérimental, gap de fidélité
   sur les gros modèles, épinglé DFC 5.3.0) ou notre proto-compilateur (`custom_models/
   llm_compiler/`, presets 4k 1.5B/3B à étendre). **Plus gros gain de qualité potentiel.**
2. **TTS complet** : seul l'encodeur Kokoro-82M est testé (`models/community`) ; pas de
   décodeur HEF public → TTS de bout en bout impossible 100 % NPU aujourd'hui.
3. **Diarization / speaker verification** : aucun HEF Hailo → host-only uniquement.
4. **Whisper multilingue custom HEF** : `mpeex/whisper-it-multi-hailo` trouvé sur HF mais
   ses .hef sont **hailo-8** → inutilisables sur 10H. Aucun whisper-large/turbo officiel.
5. **VLM 7B** : `Qwen2-VL-7B-vision-*.hef` existe en 10h (encodeur vision) mais le modèle
   complet 7B + KV ne tient pas en 8 Go.
6. **STT langues autres que FR/EN** (ES/DE/IT…) : faisable (Whisper multilingue), mais
   aucun clip de test dans le repo — à créer.
7. **Modèles communautaires HF** : balayage complet 18/12 (tags `hailo-10h`, search
   `hailo`/`ugen300`, 287 repos) → seul le tag officiel existe (4 modèles, déjà testés).
   Candidats trouvés hors tag et testés : `chibifire/hailo-ugen300-artifacts`
   (efficientnet_lite0 **OK 10H, 4,03 ms** ; big_*/lad_*.hef = stubs 0,1 Mo) ;
   `yazan-j` yolo11s-KITTI, `Hanyu462` YOLOE, `MohamedAbdallah` weed-zoo, `mpeex`
   whisper-it-multi = **tous hailo-8/8L, incompatibles 10H** ; `danbev` GGUF = pas des .hef.
   Aucun LLM 7B/8B .hef publié. Inventaire complet : `MODEL_INVENTORY.md`.

*Sources web consultées le 16/12/2026 — à recouper avant toute décision (données non contractuelles).*
