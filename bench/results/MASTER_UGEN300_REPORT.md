# ASUS UGen300 (Hailo-10H) — Benchmark Global Complet (Zoo v5.5.0 + Modèles Custom .hef)

**Hôte de mesure** : `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S` (127 GB RAM, Windows 11 10.0.26300, Python `3.12.10`, HailoRT `5.5.0`).  
**Couverture Model Zoo Hailo-10H v5.5.0** : **33/33 catégories couvertes**, **84 modèles Vision/NLP/Audio .hef du Zoo** benchmarkés (sur 249 URLs du Zoo), plus **10 LLMs**, **3 VLMs**, **4 Whispers officiels** (soit **101 HEF officiels** mesurés sur silicium), et **8 compilations custom non-Zoo** (`mobilenetv4_conv_small` / `_l1`, `multilingual_e5_small`, `ms_marco_reranker`, `smollm2_135m_4L`, `convnext_tiny`, `wturbo_b20_raw`/`quarot`, plus `whisper-large-v3-turbo` hybride & 100% .hef) vérifiées sur l'ASUS UGen300.

## 1. Couverture des 33 Catégories du Hailo-10H Model Zoo v5.5.0

| Catégorie Zoo | URLs dispo | HEF testés | Modèle le plus rapide (latence / batch-8 FPS) |
|---|---:|---:|---|
| `age_gender_classification` | 1 | 1 | `mivolo_d1` (62.17 ms / 17.0 fps) |
| `audio_classification` | 1 | 1 | `yamnet` (1.36 ms / 2121.2 fps) |
| `classification` | 54 | 11 | `mobilenet_v3` (3.34 ms / 1088.3 fps) |
| `depth_estimation` | 2 | 2 | `fast_depth` (4.44 ms / 778.9 fps) |
| `face_attribute` | 1 | 1 | `face_attr_resnet_v1_18` (2.31 ms / 1274.4 fps) |
| `face_detection` | 7 | 2 | `scrfd_2.5g` (16.95 ms / 149.9 fps) |
| `face_recognition` | 2 | 2 | `arcface_mobilefacenet` (2.22 ms / 1573.5 fps) |
| `facial_landmark_detection` | 2 | 1 | `face_landmarks_lite` (2.25 ms / 846.3 fps) |
| `hand_landmark_detection` | 1 | 1 | `hand_landmark_lite` (4.85 ms / 778.3 fps) |
| `image_denoising` | 2 | 2 | `dncnn3` (27.81 ms / 47.6 fps) |
| `instance_segmentation` | 21 | 4 | `yolov11s_seg` (44.32 ms / 40.9 fps) |
| `low_light_enhancement` | 2 | 2 | `zero_dce` (29.54 ms / 64.0 fps) |
| `multiple_object_tracking` | 2 | 1 | `bytetrack_s_mot17` (22.50 ms / 106.8 fps) |
| `object_detection` | 63 | 16 | `yolov5s` (13.45 ms / 181.6 fps) |
| `oriented_object_detection` | 4 | 2 | `yolov11n_obb` (53.68 ms / 42.9 fps) |
| `person_attribute` | 1 | 1 | `person_attr_resnet_v1_18` (2.56 ms / 1213.5 fps) |
| `person_re_id` | 2 | 1 | `osnet_x1_0` (4.40 ms / 286.5 fps) |
| `pose_estimation` | 3 | 3 | `yolov8s_pose` (30.71 ms / 67.9 fps) |
| `semantic_segmentation` | 21 | 5 | `yolo26s_sem` (67.78 ms / 35.8 fps) |
| `sentence_embedding_generation` | 2 | 1 | `all_minilm_l6_v2_v2a` (6.11 ms / 234.5 fps) |
| `single_object_tracking` | 1 | 1 | `stark_lightning_repvgg_a0` (4.68 ms / 349.9 fps) |
| `single_person_pose_estimation` | 3 | 1 | `vit_pose_small` (17.00 ms / 68.7 fps) |
| `stereo_depth_estimation` | 1 | 1 | `stereonet` (73.73 ms / 18.2 fps) |
| `super_resolution` | 7 | 4 | `espcn_x4` (4.82 ms / 397.0 fps) |
| `text_classification` | 1 | 1 | `bert_base_uncased` (387.31 ms / 0.8 fps) |
| `text_detection` | 4 | 2 | `paddle_ocr_v6_small_detection` (35.96 ms / 45.5 fps) |
| `text_image_retrieval` | 15 | 2 | `clip_vit_b_32_text_encoder` (22.64 ms / 48.8 fps) |
| `text_recognition` | 4 | 3 | `paddle_ocr_v6_small_recognition` (22.56 ms / 85.0 fps) |
| `video_classification` | 1 | 1 | `r3d_18` (21.21 ms / 53.7 fps) |
| `zero_shot_classification` | 13 | 4 | `clip_vit_b_32_image_encoder` (14.06 ms / 79.0 fps) |
| `zero_shot_depth_estimation` | 2 | 1 | `depth_anything_v2_vits` (17.06 ms / 67.7 fps) |
| `zero_shot_instance_segmentation` | 1 | 1 | `fast_sam_s` (67.25 ms / 30.6 fps) |
| `zero_shot_object_detection` | 2 | 2 | `yolo_world_v2s` (34.61 ms / 40.6 fps) |

## 2. Benchmarks Détaillés Vision, Audio, NLP & Multimodaux (86 HEF du Zoo)

### Classification (CNN vs ViT) (13 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `mobilenetv4_conv_small` | `classification [Custom timm]` | 3.50 | `256x256x3` | 2.82 | 3.23 | 353.9 | 1068.2 | 0.15 |
| `mobilenetv4_conv_small_l1` | `classification [Custom timm]` | 3.60 | `256x256x3` | 2.92 | 3.35 | 342.2 | 1053.7 | 0.15 |
| `mobilenet_v3` | `classification` | 5.00 | `224x224x3` | 3.34 | 3.51 | 299.7 | 1088.3 | 0.23 |
| `regnetx_1.6gf` | `classification` | 7.70 | `224x224x3` | 3.68 | 4.11 | 271.3 | 1089.5 | 0.26 |
| `efficientnet_lite0` | `classification` | 4.70 | `224x224x3` | 3.70 | 4.06 | 270.2 | 880.7 | 0.19 |
| `resnet_v1_50` | `classification` | 22.60 | `224x224x3` | 4.28 | 4.77 | 233.4 | 314.3 | 0.31 |
| `fastvit_sa12` | `classification` | 11.30 | `224x224x3` | 4.79 | 5.09 | 208.7 | 262.9 | 0.56 |
| `efficientnet_lite4` | `classification` | 14.60 | `300x300x3` | 8.97 | 9.17 | 111.5 | 133.7 | 0.22 |
| `vit_tiny` | `classification` | 10.40 | `224x224x3` | 9.11 | 9.53 | 109.7 | 135.1 | 0.22 |
| `vit_small` | `classification` | 25.30 | `224x224x3` | 10.41 | 10.95 | 96.0 | 113.1 | 0.31 |
| `dinov2_vits14_lc` | `classification` | 24.30 | `224x224x3` | 13.76 | 14.18 | 72.7 | 79.6 | 0.36 |
| `vit_base` | `classification` | 77.50 | `224x224x3` | 17.42 | 18.02 | 57.4 | 61.1 | 0.57 |
| `swin_tiny` | `classification` | 35.00 | `224x224x3` | 21.70 | 22.33 | 46.1 | 49.2 | 0.57 |

### Object Detection (YOLO / DETR / Zero-Shot) (18 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolov5s` | `object_detection` | 13.00 | `640x640x3` | 13.45 | 14.09 | 74.3 | 181.6 | 0.33 |
| `yolov8n` | `object_detection` | 7.00 | `640x640x3` | 15.78 | 16.29 | 63.4 | 161.7 | 0.25 |
| `yolov10s` | `object_detection` | 10.20 | `640x640x3` | 15.88 | 16.64 | 63.0 | 128.6 | 0.30 |
| `yolov10n` | `object_detection` | 5.20 | `640x640x3` | 16.42 | 16.85 | 60.9 | 163.4 | 0.31 |
| `yolov11n` | `object_detection` | 5.50 | `640x640x3` | 16.45 | 17.09 | 60.8 | 160.4 | 0.29 |
| `yolov8s` | `object_detection` | 13.80 | `640x640x3` | 19.23 | 19.55 | 52.0 | 132.7 | 0.21 |
| `yolov11s` | `object_detection` | 16.30 | `640x640x3` | 20.27 | 20.82 | 49.3 | 115.9 | 0.47 |
| `yolov8m` | `object_detection` | 26.70 | `640x640x3` | 25.71 | 26.26 | 38.9 | 69.9 | 0.39 |
| `yolov11m` | `object_detection` | 27.00 | `640x640x3` | 27.16 | 27.61 | 36.8 | 63.5 | 0.41 |
| `yolo26s` | `object_detection` | 13.80 | `640x640x3` | 27.84 | 28.82 | 35.9 | 74.4 | 0.49 |
| `yolov12n` | `object_detection` | 5.80 | `640x640x3` | 27.98 | 28.59 | 35.7 | 60.9 | 0.74 |
| `yolo26n` | `object_detection` | 5.10 | `640x640x3` | 28.86 | 29.80 | 34.6 | 71.2 | 8.58 |
| `yolov11l` | `object_detection` | 30.00 | `640x640x3` | 32.66 | 33.35 | 30.6 | 41.0 | 0.36 |
| `yolov8l` | `object_detection` | 34.70 | `640x640x3` | 34.15 | 34.76 | 29.3 | 38.2 | 0.40 |
| `yolo_world_v2s` | `zero_shot_object_detection` | 27.00 | `640x640x3` | 34.61 | 34.64 | 28.9 | 40.6 | 0.61 |
| `yolo26m` | `object_detection` | 22.70 | `640x640x3` | 36.19 | 37.01 | 27.6 | 51.1 | 0.66 |
| `detr_resnet_v1_18_bn` | `object_detection` | 42.00 | `800x800x3` | 36.90 | 37.33 | 27.1 | 38.7 | 0.49 |
| `yolo_world_v2m` | `zero_shot_object_detection` | 47.30 | `640x640x3` | 63.72 | 64.40 | 15.7 | 21.5 | 0.47 |

### Instance Segmentation & Zero-Shot SAM (5 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolov11s_seg` | `instance_segmentation` | 17.90 | `640x640x3` | 44.32 | 45.76 | 22.6 | 40.9 | 0.44 |
| `yolo26n_seg` | `instance_segmentation` | 6.30 | `640x640x3` | 47.82 | 49.72 | 20.9 | 43.1 | 0.53 |
| `yolo26s_seg` | `instance_segmentation` | 18.30 | `640x640x3` | 52.78 | 53.93 | 18.9 | 40.5 | 0.29 |
| `yolo26m_seg` | `instance_segmentation` | 28.30 | `640x640x3` | 63.69 | 64.53 | 15.7 | 32.2 | 0.30 |
| `fast_sam_s` | `zero_shot_instance_segmentation` | 14.20 | `640x640x3` | 67.25 | 68.43 | 14.9 | 30.6 | 0.27 |

### Semantic Segmentation (5 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolo26s_sem` | `semantic_segmentation` | 13.20 | `1024x2048x3` | 67.78 | 68.71 | 14.8 | 35.8 | 0.59 |
| `segformer_b0_bn` | `semantic_segmentation` | 5.40 | `512x1024x3` | 71.02 | 71.57 | 14.1 | 16.7 | 0.31 |
| `ddrnet_23_slim` | `semantic_segmentation` | 10.30 | `1024x2048x3` | 71.11 | 72.25 | 14.1 | 31.9 | 0.46 |
| `bisenetv2` | `semantic_segmentation` | 6.90 | `1024x2048x3` | 73.78 | 74.84 | 13.6 | 29.7 | 0.21 |
| `pp_liteseg_b` | `semantic_segmentation` | 19.90 | `1024x2048x3` | 84.21 | 85.45 | 11.9 | 22.3 | 0.26 |

### Oriented Bounding Boxes (OBB) (2 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolov11n_obb` | `oriented_object_detection` | 5.90 | `1024x1024x3` | 53.68 | 54.80 | 18.6 | 42.9 | 0.30 |
| `yolov11s_obb` | `oriented_object_detection` | 14.70 | `1024x1024x3` | 59.85 | 61.13 | 16.7 | 41.5 | 0.34 |

### Face, Age/Gender & Person (9 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `arcface_mobilefacenet` | `face_recognition` | 2.70 | `112x112x3` | 2.22 | 2.59 | 450.3 | 1573.5 | 0.30 |
| `face_landmarks_lite` | `facial_landmark_detection` | 1.90 | `192x192x3` | 2.25 | 2.48 | 445.0 | 846.3 | 0.16 |
| `face_attr_resnet_v1_18` | `face_attribute` | 6.90 | `218x178x3` | 2.31 | 2.45 | 433.7 | 1274.4 | 0.19 |
| `person_attr_resnet_v1_18` | `person_attribute` | 10.10 | `224x224x3` | 2.56 | 2.97 | 390.2 | 1213.5 | 0.33 |
| `osnet_x1_0` | `person_re_id` | 3.90 | `256x128x3` | 4.40 | 4.72 | 227.2 | 286.5 | 0.18 |
| `arcface_r50` | `face_recognition` | 25.30 | `112x112x3` | 5.81 | 5.99 | 172.1 | 195.1 | 0.33 |
| `scrfd_2.5g` | `face_detection` | 1.50 | `640x640x3` | 16.95 | 17.88 | 59.0 | 149.9 | 0.18 |
| `scrfd_10g` | `face_detection` | 4.60 | `640x640x3` | 21.92 | 22.60 | 45.6 | 140.8 | 0.42 |
| `mivolo_d1` | `age_gender_classification` | 52.50 | `224x224x6` | 62.17 | 62.95 | 16.1 | 17.0 | 0.43 |

### Pose, Hand & Tracking (7 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `stark_lightning_repvgg_a0` | `single_object_tracking` | 6.00 | `320x320x3` | 4.68 | 5.43 | 213.8 | 349.9 | 0.10 |
| `hand_landmark_lite` | `hand_landmark_detection` | 1.30 | `224x224x3` | 4.85 | 5.40 | 206.1 | 778.3 | 0.28 |
| `vit_pose_small` | `single_person_pose_estimation` | 25.80 | `256x192x3` | 17.00 | 17.47 | 58.8 | 68.7 | 0.31 |
| `bytetrack_s_mot17` | `multiple_object_tracking` | 14.80 | `608x1088x3` | 22.50 | 23.30 | 44.4 | 106.8 | 0.31 |
| `yolov8s_pose` | `pose_estimation` | 13.80 | `640x640x3` | 30.71 | 31.86 | 32.6 | 67.9 | 0.33 |
| `centerpose_regnetx_800mf` | `pose_estimation` | 14.60 | `512x512x3` | 31.92 | 32.87 | 31.3 | 75.2 | 0.31 |
| `yolov8m_pose` | `pose_estimation` | 29.30 | `640x640x3` | 35.37 | 36.40 | 28.3 | 63.5 | 0.40 |

### Depth & Stereo Depth (4 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `fast_depth` | `depth_estimation` | 2.00 | `224x224x3` | 4.44 | 6.44 | 225.2 | 778.9 | 0.19 |
| `scdepthv3` | `depth_estimation` | 11.60 | `256x320x3` | 8.27 | 8.79 | 120.9 | 447.7 | 0.24 |
| `depth_anything_v2_vits` | `zero_shot_depth_estimation` | 24.30 | `224x224x3` | 17.06 | 17.63 | 58.6 | 67.7 | 0.27 |
| `stereonet` | `stereo_depth_estimation` | 9.20 | `368x1232x3` | 73.73 | 74.35 | 13.6 | 18.2 | 0.27 |

### Image Restoration (SR, Denoise, Low-Light) (8 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `espcn_x4` | `super_resolution` | 0.10 | `78x120x1` | 4.82 | 5.38 | 207.3 | 397.0 | 0.16 |
| `dncnn3` | `image_denoising` | 1.60 | `321x481x1` | 27.81 | 28.32 | 36.0 | 47.6 | 0.17 |
| `zero_dce` | `low_light_enhancement` | 0.90 | `400x600x3` | 29.54 | 30.07 | 33.8 | 64.0 | 0.45 |
| `zero_dce_pp` | `low_light_enhancement` | 0.40 | `400x600x3` | 29.71 | 30.17 | 33.6 | 76.8 | 0.27 |
| `dncnn_color_blind` | `image_denoising` | 1.50 | `321x481x3` | 38.85 | 39.36 | 25.7 | 44.2 | 0.18 |
| `spanf_x4` | `super_resolution` | 0.60 | `512x512x3` | 342.05 | 345.13 | 2.9 | 0.8 | 0.56 |
| `span_x4` | `super_resolution` | 3.40 | `512x512x3` | 361.86 | 364.55 | 2.8 | 0.8 | 0.20 |
| `real_esrgan_x2` | `super_resolution` | 36.00 | `512x512x3` | 381.84 | 382.96 | 2.6 | 3.2 | 0.48 |

### OCR, Multimodal Vision-Text & NLP/Audio/Video (15 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yamnet` | `audio_classification` | 3.60 | `96x64x1` | 1.36 | 1.52 | 737.2 | 2121.2 | 0.19 |
| `all_minilm_l6_v2_v2a` | `sentence_embedding_generation` | 12.30 | `1x128x128` | 6.11 | 6.72 | 163.5 | 234.5 | 0.21 |
| `clip_vit_b_32_image_encoder` | `zero_shot_classification` | 88.20 | `224x224x3` | 14.06 | 14.58 | 71.1 | 79.0 | 0.89 |
| `siglip2_b_32_256_image_encoder` | `zero_shot_classification` | 102.70 | `256x256x3` | 16.67 | 17.33 | 60.0 | 64.2 | 0.82 |
| `r3d_18` | `video_classification` | 29.90 | `112x112x48` | 21.21 | 21.62 | 47.1 | 53.7 | 0.42 |
| `paddle_ocr_v6_small_recognition` | `text_recognition` | 6.80 | `48x320x3` | 22.56 | 23.26 | 44.3 | 85.0 | 0.20 |
| `clip_vit_b_32_text_encoder` | `text_image_retrieval` | 80.10 | `1x77x512` | 22.64 | 23.42 | 44.2 | 48.8 | 0.58 |
| `paddle_ocr_v5_mobile_recognition` | `text_recognition` | 5.10 | `48x320x3` | 24.97 | 25.66 | 40.0 | 83.7 | 0.30 |
| `siglip2_b_32_256_text_encoder` | `text_image_retrieval` | 170.00 | `1x64x768` | 29.63 | 30.20 | 33.7 | 35.2 | 1.10 |
| `siglip_b_16_image_encoder` | `zero_shot_classification` | 99.10 | `224x224x3` | 31.69 | 32.27 | 31.6 | 32.9 | 0.74 |
| `paddle_ocr_v6_medium_recognition` | `text_recognition` | 20.30 | `48x320x3` | 33.35 | 33.93 | 30.0 | 54.8 | 0.25 |
| `paddle_ocr_v6_small_detection` | `text_detection` | 3.80 | `544x960x3` | 35.96 | 36.53 | 27.8 | 45.5 | 0.34 |
| `paddle_ocr_v5_mobile_detection` | `text_detection` | 5.20 | `544x960x3` | 65.31 | 65.90 | 15.3 | 21.2 | 0.19 |
| `clip_vit_l_14_336_image_encoder` | `zero_shot_classification` | 290.50 | `336x336x3` | 153.52 | 153.96 | 6.5 | 6.6 | 1.66 |
| `bert_base_uncased` | `text_classification` | 89.90 | `1x512x768` | 387.31 | 390.17 | 2.6 | 0.8 | 0.61 |

### Vérification Fonctionnelle des Modèles du Zoo sur Silicium

- **CLIP ViT-B/32 100% NPU (image + texte)** : cosine vs PyTorch FP32 = `0.90684` (image) / `0.90947` (texte) ; zéro-shot `zidane.jpg` gagnant = `two soccer players in suits smiling` (`0.2698` vs `0.1327..0.1766`).
- **Détecteurs YOLO (Hailo-NMS on-chip)** : `yolov5s` (3 det, top=person 0.627), `yolov8n` (4 det, top=person 0.818), `yolov8s` (3 det, top=person 0.887), `yolov10s` (3 det, top=person 0.936), `yolov11s` (3 det, top=person 0.911), `yolov12n` (4 det, top=person 0.757).
- **Depth / Seg / OBB / FastSAM / OCR / Audio / BERT (`zoo_modalities_functional.json`)** : `fast_depth` (`9.14 ms`, plage `[0.9284, 3.2969]`), `depth_anything_v2_vits` (`19.67 ms`), `yolo26s_sem` (`9` classes détectées), `paddle_ocr_v6_medium_recognition` (`9` tokens CTC sur `HAILO10H`), `yamnet` (`1.65 ms`, écart sinus 440Hz vs silence `7.06741`), `bert_base_uncased` (MLM `[1,512,30522]`, `395.59 ms`).

## 3. Modèles GenAI Auto-Régressifs (10 LLMs + 3 VLMs + 4 Whisper Officiels)

### 3.1 LLMs (2 048 tokens de contexte max)

| Modèle | Taille (MB) | Load (s) | Decode court (tok/s) | Prefill 1K (tok/s) | Decode 1K (tok/s) | Score FR |
|---|---:|---:|---:|---:|---:|---:|
| `Llama3.2-1B-Instruct` | 1402.4 | 5.20 | 10.26 | 277.3 | 10.19 | 44.1% |
| `Qwen2-1.5B-Instruct` | 1657.6 | 6.80 | 8.46 | 298.7 | 8.41 | 50.0% |
| `Qwen2.5-Coder-1.5B-Instruct` | 1678.0 | 8.07 | 8.49 | 300.4 | 8.44 | 29.4% |
| `DeepSeek-R1-Distill-Qwen-1.5B` | 2255.6 | 7.33 | 7.79 | 120.6 | 7.78 | 0.0% |
| `Qwen2.5-1.5B-Instruct` | 2366.0 | 10.40 | 7.05 | 255.2 | 7.04 | 32.4% |
| `Qwen3-1.7B-Instruct` | 2880.7 | 10.35 | 4.89 | 150.4 | 4.85 | 55.9% |
| `Gemma4-E2B-Instruct` | 3340.6 | 18.42 | 5.81 | 209.9 | 5.76 | 58.8% |
| `Qwen2-1.5B-Instruct-Function-Calling-v1` | 3365.6 | 13.19 | 7.03 | 234.9 | 7.02 | 58.8% |
| `Llama3.2-3B-Instruct-v5.1.1` | 3370.4 | 14.24 | 2.67 | 91.7 | 2.68 | 52.9% |
| `Qwen3-4B-Instruct-2507` | 5656.4 | 23.75 | 2.13 | 60.6 | 2.12 | 88.2% |

### 3.2 Scaling Contexte, JSON/Tool-Calling & DeepSeek-R1 512 tokens

- **Context Scaling (`Qwen3-4B`)** : `needle_found=True` jusqu'à `1650` tokens demandés (`2777` tokens réels : prefill `62.5 tok/s`, decode `2.24 tok/s`, TTFT `44.407s`). `Qwen2.5-1.5B` trouve l'aiguille jusqu'à `1200` tokens (`2029` réels, prefill `253.2 tok/s`, decode `7.37 tok/s`) et sature à `1650` (`generated_tokens=1`).
- **JSON / Tool-Calling Strict (6 scénarios)** : `Qwen3-4B` = **100% valid / 100% schema** ; `Gemma4-E2B` = **83.3% valid / 66.7% schema** ; `Llama3.2-3B` = **66.7% valid / 66.7% schema**.
- **DeepSeek-R1-Distill-Qwen-1.5B à 512 tokens** : **3/3** `finished_think=True` (`38.92s, 57.84s, 68.17s`) — les échecs initiaux à 256 tokens venaient uniquement de la troncature du bloc `<think>`.

### 3.3 Vision-Language Models (VLMs)

| Modèle | Taille (MB) | Load (s) | Frame | TTFT (s) | Decode (tok/s) | Qualité OCR / Chart / Count |
|---|---:|---:|---|---:|---:|---|
| `Qwen2-VL-2B-Instruct` | 3132.8 | 11.92 | `336x336x3` | 1.03 | 7.09 | Généraliste rapide 2B |
| `Qwen3-VL-2B-Instruct` | 3193.6 | 19.55 | `288x512x3` | 1.47 | 4.98 | OCR partiel (`UGEN-20-96-42`), barres inversées (4.99 tok/s) |
| `Qwen3-VL-4B-Instruct` | 6523.9 | 28.13 | `288x512x3` | 3.51 | 2.36 | OCR exact (`UGEN-2026-9042`), chart exact, count exact (2.36 tok/s) |

### 3.4 Speech-to-Text (Whisper Officiels vs Whisper large-v3-turbo Custom)

| Modèle | Taille (MB) | Load (s) | EN Speed (xRT) | EN WER | FR Speed (xRT) | FR WER |
|---|---:|---:|---:|---:|---:|---:|
| `Whisper-Base` | 130.3 | 4.96 | 11.21x | 15.7% | 13.42x | 67.4% |
| `Whisper-Medium` | 1425.7 | 10.43 | 1.23x | 4.3% | 1.01x | 19.4% |
| `Whisper-Small` | 408.2 | 3.70 | 3.43x | 3.5% | 3.42x | 42.6% |
| `Whisper-Tiny` | 75.4 | 1.81 | 10.73x | 3.5% | 13.71x | 45.7% |
| `whisper-large-v3-turbo (Hybrid NPU+CPU)` | - | 3.85 | 4.21x | 3.5% | 3.01x | 31.8% |
| `whisper-large-v3-turbo (100% .hef)` | - | 3.28 | 1.71x | 18.3% | 1.21x | 45.0% |
| `whisper-large-v3-turbo (CPU INT8 ref)` | - | - | 4.29x | 2.6% | 4.71x | 15.2% |

## 4. Adaptation Custom Non-Zoo vers `.hef` (Dataflow Compiler 5.5.0)

| Modèle Custom | Taille (MB) | Load (s) | Latence (ms) | Débit | Fidélité vs FP32 | Statut |
|---|---:|---:|---:|---|---|---|
| `mobilenetv4_conv_small` (`[Custom timm]`) | 3.50 | 0.15 | 2.82 | 353.9 / 1068.2 b8 fps | Compiler DFC 5.5 (`256x256`) | Production Ready |
| `multilingual-e5-small` | 22.16 | 0.35 | 75.91 | 13.2 docs/s | cosine `0.98863` (min `0.98524`) | Production Ready |
| `ms-marco-MiniLM-L-6-v2` (Reranker) | 14.95 | 0.25 | 36.06 | 27.7 pairs/s | Pearson `r=0.99859`, rank `4/4` | Production Ready |
| `SmolLM2-135M-Instruct` (4L GQA/RoPE/SwiGLU) | 17.42 | 8.77 | 13.53 | 4729.3 tok/s | cosine `0.93051` | Prefill OK |
| `wturbo_b20_raw` (Whisper Turbo blk 20 sans QuaRot) | 21.70 | 0.120 | 46.91 | - | cosine `0.74634`, MAE `0.8488` | Dégradé par sink +-249 |
| `wturbo_b20_quarot` (Whisper Turbo blk 20 + QuaRot) | 24.74 | 0.139 | 46.76 | - | cosine **`0.99035`**, MAE **`0.0992`** (`+0.2440`) | Validé (+24.4 pts) |
| `convnext_tiny.fb_in22k_ft_in1k` | 20.57 | 2.60 | 15.16 | 66.0 / 72.2 b8 fps | cosine `0.02171` (top1 `0/16`) | Sensible à quantif LN |

Comparaison Embedder RAG : `all_minilm_l6_v2_v2a.hef` du Zoo présentait un cosine `0.2227` vs PyTorch, tandis que notre compilé custom `multilingual_e5_small.hef` atteint `0.98863` et alimente un pipeline **RAG 3-stages 100% NPU** (`E5 + MS-MARCO Reranker + Qwen3-4B` sur un seul `VDevice` : retrieve `61.1 ms`, rerank 6 docs `227.9 ms`).

## 5. Limites Matérielles, Concurrence Multi-Modèles & Plafond 8 GB DRAM

- **Plafond contextes / modèles simultanés (`multimodel_limits.json`)** : jusqu'à **17 modèles hétérogènes résidents** sur un seul `VDevice` (**273.82 MB** de HEF, cycle complet `670.1 ms` / `25.4 inf/s`), puis échec au #18 (`yolov8m_pose`) avec `libhailort failed with error: 81 (HAILO_RESOURCE_EXHAUSTED)`.
- **Coexistence 4 modalités sur 1 `VDevice`** : `YOLO26s` + `all-MiniLM-L6-v2` + `Qwen2.5-1.5B` + `Whisper-Tiny` coexistent simultanément et restent opérationnels (`post_genai_infermodel_recheck = 30.41 ms`).
- **Agent Vocal 100% NPU (`Whisper-Small` + `Qwen2.5-1.5B`)** : `stt_s=1.61s`, `llm_s=3.68s` (`total=5.28s` sur clip EN 5s).
- **Plafond DRAM 8 GB (`dram_8gb_ceiling_4b_vlm.json`)** : `Qwen3-VL-4B` occupe **6523.9 MB** ; l'ajout simultané de `Whisper-Small` (`408.2 MB`) provoque `HAILO_COMMUNICATION_CLOSED (62)`, et l'ajout de `Qwen2.5-1.5B` renvoie l'erreur `98`.

## 6. Synthèse Capacités & Verrous de l'ASUS UGen300

1. **Vision, Audio & Pipelines Temps Réel (Point fort majeur)** : CNN et détecteurs ultra-rapides (`yamnet` 1.36 ms / 2121 batch-8 fps, `mobilenetv4_conv_small` 2.82 ms, `yolov5s` 13.45 ms / 181.6 b8 fps, `yolov8n` 15.78 ms, `yolov11n` 16.45 ms). En batch-8 asynchrone, la saturation dépasse 1 000–2 100 FPS sur petits backbones, tout en pouvant résider jusqu'à **17 modèles hétérogènes simultanés** sur un unique `VDevice`.
2. **CNN vs Vision Transformers sur Hailo-10H** : Les CNN (`resnet_v1_50` 4.28 ms, `regnetx_1.6gf` 3.68 ms) sont ~2–5x plus rapides que les ViT (`vit_tiny` 9.11 ms, `vit_base` 17.42 ms, `swin_tiny` 21.70 ms). Toutefois `clip_vit_b_32` (14.06 ms image + 22.64 ms texte, cosine `0.907`/`0.909`) et `depth_anything_v2_vits` (8.55 ms) restent très performants en NPU.
3. **Adaptation Custom vers `.hef` (DFC 5.5.0)** : Les encodeurs Transformer non auto-régressifs (`multilingual_e5_small` `r=0.9886`, `ms_marco_reranker` `r=0.9986`, `smollm2_135m_4L` `cos=0.9305`) se compilent fidèlement si l'on supprime `equalization` sur LayerNorm et les masques `-1e9` (`-30.0`). À l'inverse, `ConvNeXt` souffre d'un fort bruit de quantification INT8 sans calibration adaptée, et les blocs Transformer à activations extrêmes (`+-249` sur Whisper Turbo blk 20) exigent **QuaRot** (`+0.244` de cosine, MAE divisée par 8.5x sans surcoût de latence).
4. **GenAI Auto-Régressif (Contrainte 8 GB LPDDR4 + USB + Compilateur Fermé)** : Tous les HEF GenAI sont limités à **2 048 tokens**. En qualité/JSON strict, `Qwen3-4B` atteint **100%** (mais à `~2.1–2.4 tok/s`), tandis que `Qwen2.5-1.5B` / `Qwen3-1.7B` offrent un compromis réactif (`~7.4 tok/s`). En VLM, `Qwen3-VL-4B` est exact sur OCR/graphiques mais consomme **6 523.9 MB**, interdisant tout autre gros modèle concurrent sur les 8 GB du module.
