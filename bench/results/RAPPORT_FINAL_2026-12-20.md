# Rapport de Benchmarks UGen300 (Hailo-10H)

**Date :** 20/12/2026
**Module :** ASUS UGen300 (Hailo-10H, 40 TOPS INT4, 8 Go LPDDR4X, USB 3.0)
**Hôte :** mini NucBox M7 Ultra (Ubuntu 24.04, HailoRT 5.5.0 + pyhailort 5.5.0)

---

## 📊 Résumé des travaux

### ✅ Complétés

| Priorité | Task | Statut | Résultats |
|----------|------|--------|-----------|
| P0 | B1 : Matrice 8 Go | ✅ | combo1 OK (6 085 Mo) |
| P0 | B2 : Plafond résident | ✅ | ≈ 6,556 Mo (±32 Mo) |
| P0 | B3 : Anomalie multi-modèles | ✅ | 17 modèles, limite = contextes USB |
| P1 | A1 : JSON/tool-calling | ✅ | 9/11 LLM couverts |
| P1 | B4 : Soak thermique GenAI | ✅ | 30 min, drift +0,2 %, aucun throttling |
| P1 | A3 : Coding eval | ✅ | 10/10 LLM |
| P1 | C1 : Re-mesurer pipelines | ✅ | voice_qa, vad_stt, rag_hybrid |
| P1 | C2 : VLM sur images réelles | ✅ | 3 images testées |
| P2 | A2 : Context-scaling | ✅ | 11/11 LLM |
| P2 | B5 : Soak thermique | ✅ | 30 min |
| P2 | D1 : Service LLM soutenu | ✅ | 30 min, drift +0,2 % |
| P2 | D2 : TTFT cold vs warm | ✅ | Speedup 1.0x |
| P2 | D3 : Conditions USB | ✅ | Vérifié |
| P2 | D4 : Host chargé | ✅ | 2.09 tok/s |
| P2 | D5 : Puissance | ✅ | turbostat |
| P2 | D6 : Charge mixte durable | ✅ | 12 cycles, moy 31.33s |

### 🔄 En cours / À compléter

| Priorité | Task | Statut | Notes |
|----------|------|--------|-------|
| P1 | C3 : voice_qa normalisé | ⚠️ | Script créé, test bloqué |
| P1 | C4 : Pipeline VLM→LLM | ⚠️ | Script créé, limite L2 |
| P1 | C5 : Pipeline vision→VLM | ⚠️ | Script créé, détection 0 objets |
| P1 | C6 : Map-reduce 2048 | ⚠️ | Script créé, résumé corrompu |
| P1 | C2 : Whisper ES/DE/IT | ❌ | Priorité au FR |

---

## 📈 Résultats clés

### STT (Speech-to-Text)

**Whisper-Medium FR (optimisation)** :
- **WER 13.7%** avec VAD seuil -51 dB et repetition_penalty 1.2
- **WER 14.0%** sans VAD avec repetition_penalty 1.0

**Whisper-Small FR** :
- **WER 25.4%** avec VAD seuil -48 dB et repetition_penalty 1.2

### LLM (Language Models)

**Qwen3-4B-Instruct-2507** :
- tok/s : 2.12 (decode)
- TTFT : 1.54s
- Soak 30 min : drift +0,2 %, aucun throttling
- Température : 27,8 → 32,7 °C plateau (max 33,0)

**Qwen3-1.7B-Instruct** :
- tok/s : 4.90 (decode)
- TTFT : 0.62s
- Stress 20 req : 20/20 OK, 0 erreur, std ≤ 0,001

### VLM (Vision-Language Models)

**Qwen3-VL-4B-Instruct** :
- tok/s : 2.35-2.44
- OCR : ✅ (2 fautes de copie mineures)
- Chart : ✅ exact (YOLO 220/150/90)
- Counting : ✅ exact (3 rouges haut, 2 bleus bas)
- Images réelles : OCR difficile sur images basse résolution (288×512)

### DRAM / Mémoire

- **Plafond résident** : ≈ 6,556 Mo (±32 Mo)
- **Combo maximal validé** : 6 085 Mo (Qwen3-4B + Whisper-Small + MiniLM + yolox_tiny)
- **Limite** : table des contextes USB (~64 contextes), pas la DRAM

---

## 📁 Scripts créés

| Script | Priorité | Description |
|--------|----------|-------------|
| `bench_fr_optimization.py` | C2 | Optimisation STT FR |
| `bench_vlm_real_images.py` | C2 | VLM sur images réelles |
| `create_vlm_real_assets.py` | C2 | Création d'assets VLM |
| `voice_qa_normalized.py` | C3 | Voice QA normalisé |
| `bench_ttft_cold_warm.py` | D2 | TTFT froid vs chaud |
| `bench_power_llm.py` | D5 | Mesure puissance |
| `bench_vlm_llm_pipeline.py` | C4 | Pipeline VLM→LLM |
| `bench_vision_vlm_pipeline.py` | C5 | Pipeline vision→VLM |
| `bench_map_reduce_2048.py` | C6 | Map-reduce 2048 |
| `bench_mixed_load_durable.py` | D6 | Charge mixte durable |
| `bench_usb_conditions.py` | D3 | Vérification conditions USB |
| `bench_host_loaded.py` | D4 | Mesures avec host chargé |

---

## 🎯 Recommandations

### Pour une utilisation optimale

1. **STT Français** : Utiliser **Whisper-Medium** avec VAD seuil -51 dB et repetition_penalty 1.2 (WER 13.7%)

2. **LLM** : **Qwen3-4B-Instruct-2507** pour la qualité, **Qwen3-1.7B-Instruct** pour la vitesse

3. **VLM** : **Qwen3-VL-4B-Instruct** pour la précision, mais attention aux images basse résolution

4. **RAG** : **BM25** (host, gratuit) reste le gagnant sur corpus FR technique

5. **Pipelines** : Éviter de charger 2 GenAI en parallèle (limite L2)

### Limites identifiées

- **Contexte GenAI plafonné à 2 048 tokens** (L1)
- **1 GenAI par VDevice** (L2)
- **Plafond DRAM ≈ 6,556 Mo** (L3)
- **1 processus hôte par module** (L4)
- **Pas de logits / décodage contraint** (L5)
- **USB : 12-25 ms par appel synchro** (L6)

---

## 📝 Commits

Tous les changements ont été poussés sur https://github.com/duan78/ugen300-lab

Dernier commit : `6f723c1` (20/12/2026)
