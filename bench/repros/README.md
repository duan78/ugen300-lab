# Repros HailoRT 5.5.0 Windows (3.3) — LOCAL UNIQUEMENT

> **Ne pas publier** sur community.hailo.ai (ou ailleurs) sans l'accord explicite d'Arnaud.
> Ces scripts ciblent la machine de bench : Windows 11, HailoRT 5.5.0, ASUS UGen300
> (Hailo-10H, USB-C, `lcs=5`, service `hailo_usb_service` chargant le firmware à chaque branchement).

| Script | Crash visé | Résultat de la session 2027-01-01 |
|---|---|---|
| `repro_reranker_run_async_crash.py` | `ms_marco_reranker.hef` : `run_async()` → abort natif `0xC0000409` | **NE se reproduit PAS en iso** : sync OK (36,6 ms), 1 job async OK, 8 jobs async OK (buffers à zéro). Le crash initial (2027-01-01, contexte complet `NpuReranker.rank_async` avec embeddings réels) n'est pas déclenché par le repro minimal — cause résiduelle non isolée (données ? état du pool après plusieurs batches ?). `rank_async` reste routé sur le chemin sync par précaution. |
| `repro_double_infer_model_crash.py` | `minilm_l6_v2_fixed.hef` : f32 / u8sync / u8async / both | **Aucun mode iso ne plante** : f32 async OK, u8 sync OK, u8 async OK, double InferModel OK. En revanche le child UINT8 de `bench_embed_native.py` (données réelles tokenisées, lancé ~0,1 s après le exit_now du child F32) a planté `0xC0000409` en ~1,3 s sans aucun output — suspicion de **course au handoff USB** entre deux process qui se succèdent sur le VDevice, pas d'un usage UINT8 intrinsèque ni du double InferModel. |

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
2. UINT8/handoff : enchaîner deux sous-processus (< 200 ms d'écart) qui ouvrent/ferment le
   VDevice avec un modèle UINT8, et comparer avec un délai de 5 s — si le crash ne survient
   qu'à l'enchaînement rapide, la course au handoff est confirmée.
