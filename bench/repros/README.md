# Repros HailoRT 5.5.0 Windows (3.3) — LOCAL UNIQUEMENT

> **Ne pas publier** sur community.hailo.ai (ou ailleurs) sans l'accord explicite d'Arnaud.
> Ces scripts ciblent la machine de bench : Windows 11, HailoRT 5.5.0, ASUS UGen300
> (Hailo-10H, USB-C, `lcs=5`, service `hailo_usb_service` chargant le firmware à chaque branchement).

| Script | Crash visé | Résultat de la session 2027-01-01 |
|---|---|---|
| `repro_reranker_run_async_crash.py` | `ms_marco_reranker.hef` : `run_async()` → abort natif `0xC0000409` | **NE se reproduit PAS en iso** : sync OK (36,6 ms), 1 job async OK, 8 jobs async OK (buffers à zéro). Le crash initial (2027-01-01, contexte complet `NpuReranker.rank_async` avec embeddings réels) n'est pas déclenché par le repro minimal — cause résiduelle non isolée (données ? état du pool après plusieurs batches ?). `rank_async` reste routé sur le chemin sync par précaution. |
| `repro_double_infer_model_crash.py` | `minilm_l6_v2_fixed.hef` : f32 / u8sync / u8async / both | **Aucun mode iso ne plante** : f32 async OK, u8 sync OK, u8 async OK, double InferModel OK. **CAUSE RACINE TROUVÉE (session Linux 2027-01-01)** : la signature du callback async — pyhailort 5.5.0 appelle `callback(completion_info=...)` par MOT CLÉ ; l'ancienne `on_done(ci)` positionnelle levait un TypeError dans le wrapper C++ → abort natif (0xC0000409 Windows / rc -6 Linux). Avec `on_done(completion_info=None, **_kw)` + le dossier `_tmp/` créé, les phases u8 **passent des deux côtés** (`bench/results/embed_native_uint8_ab_linux.json` : minilm u8 async 247,7 ch/s vs f32 169,9, cos 1,0). La thèse « course au handoff USB » est REFUTÉE ; re-test Windows du bench corrigé en attente du retour du module. |

## Usage

```bash
python bench/repros/repro_reranker_run_async_crash.py [--jobs 8]
python bench/repros/repro_double_infer_model_crash.py --mode u8sync   # un mode à la fois
```

Chaque script ouvre son propre VDevice et sort proprement (`exit_now`) — ne pas lancer deux
repros en parallèle (un seul VDevice USB).

## Prochaines pistes pour reproduire

1. Reranker : rejouer le contexte exact d'origine (embeddings réels via tables npz +
   `rank_async` depth 8 en continu) plutôt que des buffers à zéro.
2. ~~UINT8/handoff~~ OBSOLETE : la cause était la signature du callback async (voir ci-dessus).
   Reste : re-tester le bench corrigé sous Windows quand le module revient, puis activer
   `NpuEmbedder(native_u8=...)` côté Windows si confirmé (auto = Linux déjà actif).
