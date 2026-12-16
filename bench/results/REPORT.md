# Benchmark ASUS UGen300 USB (Hailo-10H)

- Machine : NucBox_EVO-X2 - AMD RYZEN AI MAX+ 395 w/ Radeon 8060S - 127 Go RAM
- Système : Windows 11 10.0.26300, Python 3.12.10, HailoRT 5.5.0
- HailoRT Python : 5.5.0

## Vision (détection, pose, OCR, restauration)

| Modèle | Taille Mo | Entrée | Latence moy. ms | p95 ms | img/s | img/s (lot de 8) | Chargement s |
|---|---|---|---|---|---|---|---|
| all_minilm_l6_v2_v2a | 12.3 | 1x128x128 | 6.11 | 6.72 | 163.5 | 234.5 | 0.21 |
| arcface_mobilefacenet | 2.7 | 112x112x3 | 2.22 | 2.59 | 450.3 | 1573.5 | 0.30 |
| depth_anything_v2_vits | 24.3 | 224x224x3 | 17.06 | 17.63 | 58.6 | 67.7 | 0.27 |
| dncnn_color_blind | 1.5 | 321x481x3 | 38.85 | 39.36 | 25.7 | 44.2 | 0.18 |
| hand_landmark_lite | 1.3 | 224x224x3 | 4.85 | 5.40 | 206.1 | 778.3 | 0.28 |
| mobilenetv4_conv_small | 3.5 | 256x256x3 | 2.82 | 3.23 | 353.9 | 1068.2 | 0.15 |
| paddle_ocr_v5_mobile_detection | 5.2 | 544x960x3 | 65.31 | 65.90 | 15.3 | 21.2 | 0.19 |
| paddle_ocr_v5_mobile_recognition | 5.1 | 48x320x3 | 24.97 | 25.66 | 40.0 | 83.7 | 0.30 |
| paddle_ocr_v6_small_recognition | 6.8 | 48x320x3 | 22.56 | 23.26 | 44.3 | 85.0 | 0.20 |
| real_esrgan_x2 | 36.0 | 512x512x3 | 381.84 | 382.96 | 2.6 | 3.2 | 0.48 |
| scrfd_10g | 4.6 | 640x640x3 | 21.92 | 22.60 | 45.6 | 140.8 | 0.42 |
| siglip2_b_32_256_image_encoder | 102.7 | 256x256x3 | 16.67 | 17.33 | 60.0 | 64.2 | 0.82 |
| spanf_x4 | 0.6 | 512x512x3 | 342.05 | 345.13 | 2.9 | 0.8 | 0.56 |
| yolo26m | 22.7 | 640x640x3 | 36.19 | 37.01 | 27.6 | 51.1 | 0.66 |
| yolo26n | 5.1 | 640x640x3 | 28.86 | 29.80 | 34.6 | 71.2 | 8.58 |
| yolo26s | 13.8 | 640x640x3 | 27.84 | 28.82 | 35.9 | 74.4 | 0.49 |
| yolo26s_seg | 18.3 | 640x640x3 | 52.78 | 53.93 | 18.9 | 40.5 | 0.29 |
| yolo_world_v2s | 27.0 | 640x640x3 | 34.61 | 34.64 | 28.9 | 40.6 | 0.61 |
| yolov11m | 27.0 | 640x640x3 | 27.16 | 27.61 | 36.8 | 63.5 | 0.41 |
| yolov8m | 26.7 | 640x640x3 | 25.71 | 26.26 | 38.9 | 69.9 | 0.39 |
| yolov8m_pose | 29.3 | 640x640x3 | 35.37 | 36.40 | 28.3 | 63.5 | 0.40 |
| yolov8s | 13.8 | 640x640x3 | 19.23 | 19.55 | 52.0 | 132.7 | 0.21 |
| yolov8s_pose | 13.8 | 640x640x3 | 30.71 | 31.86 | 32.6 | 67.9 | 0.33 |
| zero_dce | 0.9 | 400x600x3 | 29.54 | 30.07 | 33.8 | 64.0 | 0.45 |

## LLM (texte)

| Modèle | Taille Mo | Contexte max | Charge s | Prompt | Tokens entrée | Préfill tok/s | 1er token ms | Décodage tok/s | Global tok/s | Tokens sortie |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 2255.6 | 2048 | 7.3 | short | 12 | 8 | 1453 | 7.8 | 7.5 | 257 |
|  |  |  | 7.3 | medium | 288 | 80 | 3613 | 7.8 | 7.0 | 257 |
|  |  |  | 7.3 | long | 1392 | 121 | 11545 | 7.8 | 5.8 | 257 |
| Gemma4-E2B-Instruct | 3340.6 | 2048 | 18.4 | short | 12 | 27 | 450 | 5.8 | 5.8 | 257 |
|  |  |  | 18.4 | medium | 288 | 163 | 1768 | 5.8 | 5.4 | 124 |
|  |  |  | 18.4 | long | 1392 | 210 | 6630 | 5.8 | 4.4 | 119 |
| Llama3.2-1B-Instruct | 1402.4 | 2048 | 5.2 | short | 12 | 35 | 345 | 10.3 | 10.2 | 257 |
|  |  |  | 5.2 | medium | 288 | 215 | 1342 | 10.2 | 9.2 | 110 |
|  |  |  | 5.2 | long | 1392 | 277 | 5019 | 10.2 | 6.5 | 88 |
| Llama3.2-3B-Instruct-v5.1.1 | 3370.4 | 2048 | 14.2 | short | 12 | 12 | 1022 | 2.7 | 2.6 | 197 |
|  |  |  | 14.2 | medium | 288 | 71 | 4049 | 2.7 | 2.5 | 163 |
|  |  |  | 14.2 | long | 1392 | 92 | 15185 | 2.7 | 2.3 | 257 |
| Qwen2-1.5B-Instruct-Function-Calling-v1 | 3365.6 | 2048 | 13.2 | short | 12 | 30 | 402 | 7.0 | 6.9 | 148 |
|  |  |  | 13.2 | medium | 288 | 182 | 1584 | 7.0 | 5.9 | 54 |
|  |  |  | 13.2 | long | 1392 | 235 | 5927 | 7.0 | 3.5 | 40 |
| Qwen2-1.5B-Instruct | 1657.6 | 2048 | 6.8 | short | 12 | 38 | 319 | 8.5 | 8.4 | 257 |
|  |  |  | 6.8 | medium | 288 | 231 | 1246 | 8.4 | 7.8 | 114 |
|  |  |  | 6.8 | long | 1392 | 299 | 4660 | 8.4 | 4.4 | 41 |
| Qwen2.5-1.5B-Instruct | 2366.0 | 2048 | 10.4 | short | 12 | 32 | 371 | 7.1 | 7.0 | 179 |
|  |  |  | 10.4 | medium | 288 | 198 | 1458 | 7.0 | 5.9 | 49 |
|  |  |  | 10.4 | long | 1392 | 255 | 5454 | 7.0 | 4.0 | 49 |
| Qwen2.5-Coder-1.5B-Instruct | 1678.0 | 2048 | 8.1 | short | 12 | 38 | 316 | 8.5 | 8.4 | 257 |
|  |  |  | 8.1 | medium | 288 | 233 | 1238 | 8.5 | 7.9 | 143 |
|  |  |  | 8.1 | long | 1392 | 300 | 4633 | 8.4 | 7.3 | 252 |
| Qwen3-1.7B-Instruct | 2880.7 | 2048 | 10.4 | short | 12 | 19 | 622 | 4.9 | 4.8 | 257 |
|  |  |  | 10.4 | medium | 288 | 117 | 2470 | 4.9 | 4.3 | 84 |
|  |  |  | 10.4 | long | 1392 | 150 | 9254 | 4.9 | 3.2 | 89 |
| Qwen3-4B-Instruct-2507 | 5656.4 | 2048 | 23.8 | short | 12 | 8 | 1538 | 2.1 | 2.1 | 257 |
|  |  |  | 23.8 | medium | 288 | 47 | 6131 | 2.1 | 1.9 | 105 |
|  |  |  | 23.8 | long | 1392 | 61 | 22977 | 2.1 | 1.4 | 102 |

## VLM (image + texte)

| Modèle | Taille Mo | Charge s | Question | 1er token ms | Décodage tok/s | Temps total s | Réponse |
|---|---|---|---|---|---|---|---|
| Qwen2-VL-2B-Instruct | 3132.8 | 11.9 | caption | 1026 | 7.1 | 19.08 | The image depicts two individuals standing in what appears to be a stadium or a large indoor arena. Both individuals are dressed in formal attire, suggesting th |
| Qwen2-VL-2B-Instruct | 3132.8 | 11.9 | count | 1024 | 7.0 | 2.16 | There are two people in the image. |
| Qwen3-VL-2B-Instruct | 3193.6 | 19.6 | caption | 1468 | 5.0 | 27.19 | This is a stylized, digitally manipulated image featuring two men in a confrontational pose, set against a blurred, abstract background. The image is characteri |
| Qwen3-VL-2B-Instruct | 3193.6 | 19.6 | count | 1465 | 4.9 | 3.09 | There are two people in the image. |
| Qwen3-VL-4B-Instruct | 6523.9 | 28.1 | caption | 3508 | 2.4 | 57.77 | This is a digitally manipulated image, likely a meme, featuring two prominent football (soccer) managers in a dramatic, confrontational pose.  The image is comp |
| Qwen3-VL-4B-Instruct | 6523.9 | 28.1 | count | 3501 | 2.3 | 6.93 | There are two people in the image. |

## Reconnaissance vocale (Whisper)

| Modèle | Taille Mo | Charge s | Audio | Tâche | Durée s | Traitement s | x temps réel | Taux d'erreur mots | Transcription |
|---|---|---|---|---|---|---|---|---|---|
| Whisper-Base | 130.3 | 5.0 | en_30s | transcribe | 41.9 | 3.74 | 11.2 | 15.7% | Good morning everyone and thank you for joining the project review. Over the past three weeks the engineering team has b |
| Whisper-Base | 130.3 | 5.0 | en_5s | transcribe | 5.8 | 0.66 | 8.8 | 0.0% | The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village. |
| Whisper-Base | 130.3 | 5.0 | en_60s | transcribe | 62.1 | 6.98 | 8.9 | 11.6% | Ladies and gentlemen, welcome to the lecture this evening on the history of the railway. In 1804 the first steam locomot |
| Whisper-Base | 130.3 | 5.0 | fr_30s | transcribe | 47.9 | 3.57 | 13.4 | 67.4% | Bonjour à tous et merci d'être présentes pour la review de projet de ce jour. Pendant les trois dernières semaines, elle |
| Whisper-Base | 130.3 | 5.0 | fr_30s | translate | 47.9 | 4.53 | 10.6 | — | Hello to all and thank you for your present for the review of this day. During the last three weeks, he equipped with a  |
| Whisper-Base | 130.3 | 5.0 | fr_5s | transcribe | 6.6 | 0.89 | 7.4 | 27.8% | Le Renar brin rapide saute par dessus le chien paresseu pendant que la pluie tombe doucement sur le village. |
| Whisper-Base | 130.3 | 5.0 | fr_5s | translate | 6.6 | 0.89 | 7.4 | — | The Renaar Brun rapide saut par dessus le chiim paresse pendant que la pluie tombe doucement sur le village. |
| Whisper-Base | 130.3 | 5.0 | fr_60s | transcribe | 68.5 | 5.37 | 12.8 | 70.0% | Médames et Messieurs, bienvenue à la conférence de ce soir sur elle histoire du chemin de faire. Il est très très très t |
| Whisper-Base | 130.3 | 5.0 | fr_60s | translate | 68.5 | 6.65 | 10.3 | — | Medames and Messieurs, welcome to the conference tonight on the history of the chemin of faith. In In In In In In In In  |
| Whisper-Medium | 1425.7 | 10.4 | en_30s | transcribe | 41.9 | 33.95 | 1.2 | 4.3% | Good morning everyone, and thank you for joining the project review. Over the past three weeks the engineering team has  |
| Whisper-Medium | 1425.7 | 10.4 | en_5s | transcribe | 5.8 | 3.73 | 1.5 | 0.0% | The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village. |
| Whisper-Medium | 1425.7 | 10.4 | en_60s | transcribe | 62.1 | 46.29 | 1.3 | 4.1% | Ladies and gentlemen, welcome to the lecture this evening on the history of the railway. In 1804 the first steam locomot |
| Whisper-Medium | 1425.7 | 10.4 | fr_30s | transcribe | 47.9 | 47.22 | 1.0 | 19.4% | Bonjour à tous et merci d'être présente pour la revue de projet de ce jour. Pendant les trois dernières semaines, l'équi |
| Whisper-Medium | 1425.7 | 10.4 | fr_30s | translate | 47.9 | 33.25 | 1.4 | — | Hello everyone and thank you for being present for today's project review. During the last three weeks, the engineering  |
| Whisper-Medium | 1425.7 | 10.4 | fr_5s | transcribe | 6.6 | 7.08 | 0.9 | 0.0% | Le renard brun rapide saute par-dessus le chien paresseux pendant que la pluie tombe doucement sur le village. |
| Whisper-Medium | 1425.7 | 10.4 | fr_5s | translate | 6.6 | 3.88 | 1.7 | — | The quick-brained fox jumps over the lazy dog while the rain gently falls on the village. |
| Whisper-Medium | 1425.7 | 10.4 | fr_60s | transcribe | 68.5 | 71.80 | 1.0 | 19.2% | Mesdames et messieurs, bienvenue à la conférence de ce soir sur «Elle histoire du chemin de fer. En 1804, la première lo |
| Whisper-Medium | 1425.7 | 10.4 | fr_60s | translate | 68.5 | 57.98 | 1.2 | — | Ladies and gentlemen, welcome to this evening's conference on the history of the railway to do. In 1804, the first steam |
| Whisper-Small | 408.2 | 3.7 | en_30s | transcribe | 41.9 | 12.23 | 3.4 | 3.5% | Good morning everyone, and thank you for joining the project review. Over the past three weeks the engineering team has  |
| Whisper-Small | 408.2 | 3.7 | en_5s | transcribe | 5.8 | 1.60 | 3.6 | 0.0% | The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village. |
| Whisper-Small | 408.2 | 3.7 | en_60s | transcribe | 62.1 | 21.62 | 2.9 | 4.7% | Ladies and gentlemen, welcome to the lecture this evening on the history of the railway. In 1804 the first steam locomot |
| Whisper-Small | 408.2 | 3.7 | fr_30s | transcribe | 47.9 | 14.02 | 3.4 | 42.6% | Bonjour à tout, et merci d'être présentes pour la revue de projet de ce jour. Pend les trois dernières semaines et les r |
| Whisper-Small | 408.2 | 3.7 | fr_30s | translate | 47.9 | 13.14 | 3.6 | — | Hello everyone, and thank you for being present for the project review of this day. For the last three weeks, the engine |
| Whisper-Small | 408.2 | 3.7 | fr_5s | transcribe | 6.6 | 3.43 | 1.9 | 38.9% | Le renaar brin rapide sautre par dessus, le chien paraît se, pendant que la pluie tombe doucement sur le village. |
| Whisper-Small | 408.2 | 3.7 | fr_5s | translate | 6.6 | 2.04 | 3.2 | — | The tree jumps over the tree, the dog seems to be growing, while the rain is slowly falling on the village |
| Whisper-Small | 408.2 | 3.7 | fr_60s | transcribe | 68.5 | 23.91 | 2.9 | 33.0% | M'édames et messieurs, bienvenue à la conférence de ce soir sur est l'histoire du chemin de fer. En 1804, la première lo |
| Whisper-Small | 408.2 | 3.7 | fr_60s | translate | 68.5 | 19.65 | 3.5 | — | Ladies and gentlemen, welcome to the conference tonight on the history of the railway. In 1804, the first locomotive was |
| Whisper-Tiny | 75.4 | 1.8 | en_30s | transcribe | 41.9 | 3.91 | 10.7 | 3.5% | Good morning everyone, and thank you for joining the project review. Over the past three weeks the engineering team has  |
| Whisper-Tiny | 75.4 | 1.8 | en_5s | transcribe | 5.8 | 0.49 | 11.8 | 0.0% | The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village. |
| Whisper-Tiny | 75.4 | 1.8 | en_60s | transcribe | 62.1 | 4.76 | 13.0 | 12.8% | Ladies and gentlemen, welcome to the lecture this evening on the history of the Railway. In a 1004 the first steam locom |
| Whisper-Tiny | 75.4 | 1.8 | fr_30s | transcribe | 47.9 | 3.49 | 13.7 | 45.7% | Bonjour à tous et merci d'être présent pour la revue de projet de ce jour. Pendant les trois derniers semaines, elle équ |
| Whisper-Tiny | 75.4 | 1.8 | fr_30s | translate | 47.9 | 3.96 | 12.1 | — | Good day to all and thanks to you for the review of this day, In the three last weeks, he chose to have a new letter to  |
| Whisper-Tiny | 75.4 | 1.8 | fr_5s | transcribe | 6.6 | 0.64 | 10.3 | 27.8% | Le renard brun rapide saute par dessus le chien par et se pendant que la pluie tombe doucement sur le village. |
| Whisper-Tiny | 75.4 | 1.8 | fr_5s | translate | 6.6 | 0.61 | 10.8 | — | The quick-sought-part-dessus le chien parece pendant que la pluie tombe doucement sur le village. |
| Whisper-Tiny | 75.4 | 1.8 | fr_60s | transcribe | 68.5 | 4.53 | 15.1 | 56.2% | Mais d'un mes yeux, bienvenu à la conférence de ce soir, sur elle histoire du chemin de faire. En 1844, la première loco |
| Whisper-Tiny | 75.4 | 1.8 | fr_60s | translate | 68.5 | 5.39 | 12.7 | — | But let's go, welcome to the conference of this evening on the story of the week of doing. In 1844, the first locomotive |

## Qualité en français (LLM)

34 questions à choix multiple posées en français (10 culture, 10 langue, 8 logique, 6 lecture), réponse attendue sous forme de lettre. Indicatif seulement : un item vaut près de 3 points.

| Modèle | Score | Culture | Langue | Logique | Lecture | Décodage tok/s |
|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 0% | 0% | 0% | 0% | 0% | 7.8 |
| Gemma4-E2B-Instruct | 59% | 80% | 70% | 38% | 33% | 5.8 |
| Llama3.2-1B-Instruct | 44% | 40% | 60% | 38% | 33% | 10.3 |
| Llama3.2-3B-Instruct-v5.1.1 | 53% | 60% | 40% | 50% | 67% | 2.7 |
| Qwen2-1.5B-Instruct-Function-Calling-v1 | 59% | 70% | 50% | 50% | 67% | 7.0 |
| Qwen2-1.5B-Instruct | 50% | 60% | 30% | 62% | 50% | 8.5 |
| Qwen2.5-1.5B-Instruct | 32% | 50% | 20% | 0% | 67% | 7.1 |
| Qwen2.5-Coder-1.5B-Instruct | 29% | 50% | 30% | 12% | 17% | 8.5 |
| Qwen3-1.7B-Instruct | 56% | 80% | 30% | 50% | 67% | 4.9 |
| Qwen3-4B-Instruct-2507 | 88% | 100% | 80% | 88% | 83% | 2.1 |

DeepSeek-R1 est un modèle de raisonnement : il réfléchit à voix haute avant de répondre, donc sa lettre arrive après la limite de tokens. Son 0 % n'est pas une mesure.


## Whisper : coût de l'encodeur et du décodeur

Mesuré par `bench_whisper_scaling.py` : clips silencieux de 5 à 60 s, puis huit clips de 4 à 30 mots tenant dans une seule fenêtre ; la droite qui les traverse donne le coût d'une fenêtre (ordonnée) et celui d'un token (pente).

| Modèle | Couches enc. / déc. | Encodeur s par fenêtre de 10 s | Décodeur ms par token |
|---|---|---|---|
| Whisper-Base | 6 / 6 | 0.21 | 22.2 |
| Whisper-Medium | 24 / 24 | 1.04 | 132.9 |
| Whisper-Small | 12 / 12 | 0.45 | 57.2 |
| Whisper-Tiny | 4 / 4 | 0.02 | 29.5 |

Projection pour **whisper-large-v3-turbo** (32 couches encodeur, 4 décodeur, même largeur que large-v3) à partir de Whisper-Medium, en supposant le temps proportionnel à couches × largeur² : encodeur × 2.08, décodeur × 0.26. Pour 60 s de parole (~230 tokens) : Medium 37 s, turbo estimé 21 s (2.9× temps réel). Hypothèse non vérifiée : ce modèle n'existe pas au format HEF.


## whisper-large-v3-turbo : mesuré sur le CPU (pas sur le module)

Ce modèle ne peut pas tourner sur le module : Hailo ne fournit pas de `.hef` turbo (l'outil
GenAI est interne) et le Dataflow Compiler public refuse un encodeur de cette taille (voir
`JOURNAL.md`). Mesuré ici avec faster-whisper, INT8, 16 threads CPU, beam 1 :

| Audio | Durée s | Traitement s | × temps réel | Mots faux | 
|---|---|---|---|---|
| en_30s | 41.9 | 9.8 | 4.3 | 2.6% |
| fr_30s | 47.9 | 10.2 | 4.7 | 15.2% |
| en_60s | 62.1 | 13.9 | 4.5 | 1.2% |
| fr_60s | 68.5 | 14.7 | 4.7 | 8.8% |
| fr_5s | 6.6 | 6.4 | 1.0 (chargement inclus) | 0% |

À comparer au module : Whisper-Medium fait 1.0× temps réel avec 19.4% de mots faux (fr_30s).
Le turbo sur CPU est 4-5× plus rapide ET deux fois plus précis en français. Le module ne se
justifie pour la voix que pour libérer le CPU, avec Whisper-Medium.

## Accélérer Whisper : mesures complémentaires (16/12)

Question : 1x temps réel (Whisper-Medium module) est trop lent. Lever les options :

**Sur le module** — `repetition_penalty` (exposé par l'API Hailo) ne change presque rien au
temps (0.89x-1.03x selon le clip et la valeur) : le décodage reste limité par les 133 ms/token.
Seul effet utile : en anglais, penalty 1.2 fait tomber le WER de 4.1% à 1.7% (en_60s), sans
coût de temps (`results/whisper_penalty.json`). Un découpage du silence en amont (VAD) reste
la seule accélération proportionnelle possible sur le module.

**Sur le CPU de ce PC** (faster-whisper INT8, 16 threads, beam 1) — plus rapide ET plus précis :

| Modèle | fr_60s | fr_30s | en_60s | WER fr_60s | WER fr_30s |
|---|---|---|---|---|---|
| Whisper-Medium **module** | 1.0x | 1.0x | 1.3x | 19.2% | 19.4% |
| Whisper-Medium CPU | 3.7x | 4.1x | 4.3x | 13.4% | 16.9% |
| Whisper-Small CPU | **10.1x** | **10.7x** | **10.7x** | 16.3% | 20.0% |
| large-v3-turbo CPU | 4.7x | 4.7x | 4.5x | **8.8%** | 15.2% |

Lecture : Whisper-Small sur CPU atteint 10x temps réel avec une précision française égale ou
meilleure que Medium sur le module. large-v3-turbo sur CPU reste le meilleur compromis
précision/vitesse pour la transcription de qualité ; Small CPU pour le temps réel de masse.
Le module ne se justifie pour la voix que pour libérer le CPU.
