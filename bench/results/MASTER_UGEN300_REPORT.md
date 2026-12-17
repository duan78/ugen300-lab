# ASUS UGen300 (Hailo-10H) — Benchmark Global Complet (Zoo v5.5.0 + Modèles Custom .hef)

**Hôte de mesure** : `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S` (127 GB RAM, Windows 11 10.0.26300, Python `3.12.10`, HailoRT `5.5.0`).  
**Couverture Model Zoo Hailo-10H v5.5.0** : **33/33 catégories couvertes**, **131 modèles Vision/NLP/Audio .hef du Zoo** benchmarkés (sur 249 URLs du Zoo ; `efficientformer_l1` lève `HAILO_COMMUNICATION_CLOSED(62)`), plus **10 LLMs**, **3 VLMs**, **4 Whispers officiels** (soit **148 HEF officiels** mesurés sur silicium), et **9 compilations custom non-Zoo** (`mobilenetv4_conv_small`/`_l1`, `minilm_l6_v2_fixed`, `multilingual_e5_small`, `ms_marco_reranker`, `smollm2_135m_4L`, `convnext_tiny v2`, `wturbo_b20_raw`/`quarot`, `wturbo_enc_b08_15`, plus `whisper-large-v3-turbo`) vérifiées sur l'ASUS UGen300.

## 1. Couverture des 33 Catégories du Hailo-10H Model Zoo v5.5.0

| Catégorie Zoo | URLs dispo | HEF testés | Modèle le plus rapide (latence / batch-8 FPS) |
|---|---:|---:|---|
| `age_gender_classification` | 1 | 1 | `mivolo_d1` (62.17 ms / 17.0 fps) |
| `audio_classification` | 1 | 1 | `yamnet` (1.36 ms / 2121.2 fps) |
| `classification` | 54 | 22 | `squeezenet_v1.1` (1.83 ms / 1365.6 fps) |
| `depth_estimation` | 2 | 2 | `fast_depth` (4.44 ms / 778.9 fps) |
| `face_attribute` | 1 | 1 | `face_attr_resnet_v1_18` (2.31 ms / 1274.4 fps) |
| `face_detection` | 7 | 5 | `lightface_slim` (5.05 ms / 456.4 fps) |
| `face_recognition` | 2 | 2 | `arcface_mobilefacenet` (2.22 ms / 1573.5 fps) |
| `facial_landmark_detection` | 2 | 1 | `face_landmarks_lite` (2.25 ms / 846.3 fps) |
| `hand_landmark_detection` | 1 | 1 | `hand_landmark_lite` (4.85 ms / 778.3 fps) |
| `image_denoising` | 2 | 2 | `dncnn3` (27.81 ms / 47.6 fps) |
| `instance_segmentation` | 21 | 7 | `yolov5n_seg_hpp` (27.93 ms / 35.8 fps) |
| `low_light_enhancement` | 2 | 2 | `zero_dce` (29.54 ms / 64.0 fps) |
| `multiple_object_tracking` | 2 | 2 | `bytetrack_tiny_mot17` (20.11 ms / 116.0 fps) |
| `object_detection` | 63 | 26 | `yolox_tiny` (7.65 ms / 322.1 fps) |
| `oriented_object_detection` | 4 | 2 | `yolov11n_obb` (53.68 ms / 42.9 fps) |
| `person_attribute` | 1 | 1 | `person_attr_resnet_v1_18` (2.56 ms / 1213.5 fps) |
| `person_re_id` | 2 | 2 | `repvgg_a0_person_reid_512` (1.85 ms / 1523.9 fps) |
| `pose_estimation` | 3 | 3 | `yolov8s_pose` (30.71 ms / 67.9 fps) |
| `semantic_segmentation` | 21 | 9 | `yolo26n_sem` (60.15 ms / 38.8 fps) |
| `sentence_embedding_generation` | 2 | 1 | `all_minilm_l6_v2_v2a` (6.11 ms / 234.5 fps) |
| `single_object_tracking` | 1 | 1 | `stark_lightning_repvgg_a0` (4.68 ms / 349.9 fps) |
| `single_person_pose_estimation` | 3 | 1 | `vit_pose_small` (17.00 ms / 68.7 fps) |
| `stereo_depth_estimation` | 1 | 1 | `stereonet` (73.73 ms / 18.2 fps) |
| `super_resolution` | 7 | 6 | `espcn_x4` (4.82 ms / 397.0 fps) |
| `text_classification` | 1 | 1 | `bert_base_uncased` (387.31 ms / 0.8 fps) |
| `text_detection` | 4 | 4 | `paddle_ocr_v6_tiny_detection` (27.84 ms / 71.3 fps) |
| `text_image_retrieval` | 15 | 7 | `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` (3.82 ms / 377.4 fps) |
| `text_recognition` | 4 | 4 | `paddle_ocr_v6_tiny_recognition` (9.27 ms / 217.0 fps) |
| `video_classification` | 1 | 1 | `r3d_18` (21.21 ms / 53.7 fps) |
| `zero_shot_classification` | 13 | 8 | `tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder` (7.20 ms / 161.4 fps) |
| `zero_shot_depth_estimation` | 2 | 1 | `depth_anything_v2_vits` (17.06 ms / 67.7 fps) |
| `zero_shot_instance_segmentation` | 1 | 1 | `fast_sam_s` (67.25 ms / 30.6 fps) |
| `zero_shot_object_detection` | 2 | 2 | `yolo_world_v2s` (34.61 ms / 40.6 fps) |

## 2. Benchmarks Détaillés Vision, Audio, NLP & Multimodaux (131 HEF du Zoo + 2 Custom timm)

### Classification (CNN vs ViT) (24 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `squeezenet_v1.1` | `classification` | 1.60 | `224x224x3` | 1.83 | 1.97 | 546.8 | 1365.6 | 0.35 |
| `mobilenet_v2_1.0` | `classification` | 4.00 | `224x224x3` | 2.74 | 2.93 | 364.8 | 1190.0 | 0.18 |
| `mobilenetv4_conv_small` | `classification [Custom timm]` | 3.50 | `256x256x3` | 2.82 | 3.23 | 353.9 | 1068.2 | 0.15 |
| `hardnet39ds` | `classification` | 3.90 | `224x224x3` | 2.88 | 3.03 | 347.4 | 525.6 | 0.20 |
| `mobilenetv4_conv_small_l1` | `classification [Custom timm]` | 3.60 | `256x256x3` | 2.92 | 3.35 | 342.2 | 1053.7 | 0.15 |
| `repvgg_a1` | `classification` | 8.50 | `224x224x3` | 3.13 | 3.36 | 319.5 | 1042.3 | 0.18 |
| `regnetx_800mf` | `classification` | 6.10 | `224x224x3` | 3.18 | 3.58 | 314.1 | 1022.0 | 0.28 |
| `mobilenet_v3` | `classification` | 5.00 | `224x224x3` | 3.34 | 3.51 | 299.7 | 1088.3 | 0.23 |
| `regnetx_1.6gf` | `classification` | 7.70 | `224x224x3` | 3.68 | 4.11 | 271.3 | 1089.5 | 0.26 |
| `efficientnet_lite0` | `classification` | 4.70 | `224x224x3` | 3.70 | 4.06 | 270.2 | 880.7 | 0.19 |
| `repghost_1_0x` | `classification` | 5.40 | `224x224x3` | 4.10 | 4.65 | 243.9 | 332.3 | 0.19 |
| `resnet_v1_50` | `classification` | 22.60 | `224x224x3` | 4.28 | 4.77 | 233.4 | 314.3 | 0.31 |
| `fastvit_sa12` | `classification` | 11.30 | `224x224x3` | 4.79 | 5.09 | 208.7 | 262.9 | 0.56 |
| `repghost_2_0x` | `classification` | 10.60 | `224x224x3` | 6.07 | 6.59 | 164.7 | 203.6 | 0.19 |
| `levit128` | `classification` | 13.70 | `224x224x3` | 6.44 | 6.74 | 155.2 | 206.5 | 0.23 |
| `deit_tiny` | `classification` | 10.60 | `224x224x3` | 8.95 | 9.54 | 111.7 | 135.2 | 0.56 |
| `efficientnet_lite4` | `classification` | 14.60 | `300x300x3` | 8.97 | 9.17 | 111.5 | 133.7 | 0.22 |
| `vit_tiny` | `classification` | 10.40 | `224x224x3` | 9.11 | 9.53 | 109.7 | 135.1 | 0.22 |
| `vit_small` | `classification` | 25.30 | `224x224x3` | 10.41 | 10.95 | 96.0 | 113.1 | 0.31 |
| `dinov2_vits14_lc` | `classification` | 24.30 | `224x224x3` | 13.76 | 14.18 | 72.7 | 79.6 | 0.36 |
| `poolformer_s12` | `classification` | 12.60 | `224x224x3` | 14.72 | 15.17 | 67.9 | 73.7 | 0.29 |
| `vit_base` | `classification` | 77.50 | `224x224x3` | 17.42 | 18.02 | 57.4 | 61.1 | 0.57 |
| `cas_vit_t` | `classification` | 25.60 | `384x384x3` | 17.85 | 18.26 | 56.0 | 62.1 | 0.37 |
| `swin_tiny` | `classification` | 35.00 | `224x224x3` | 21.70 | 22.33 | 46.1 | 49.2 | 0.57 |

### Object Detection (YOLO / DETR / Zero-Shot) (28 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolox_tiny` | `object_detection` | 8.90 | `416x416x3` | 7.65 | 8.06 | 130.7 | 322.1 | 0.29 |
| `nanodet_repvgg_a12` | `object_detection` | 4.60 | `640x640x3` | 10.81 | 11.52 | 92.5 | 257.7 | 0.21 |
| `yolov7_tiny` | `object_detection` | 8.90 | `640x640x3` | 12.57 | 13.09 | 79.6 | 189.5 | 0.43 |
| `yolov5s` | `object_detection` | 13.00 | `640x640x3` | 13.45 | 14.09 | 74.3 | 181.6 | 0.33 |
| `yolox_s_leaky` | `object_detection` | 14.50 | `640x640x3` | 14.25 | 14.65 | 70.2 | 163.5 | 0.30 |
| `nanodet_repvgg_a1_640` | `object_detection` | 7.90 | `640x640x3` | 15.68 | 16.24 | 63.8 | 167.3 | 0.23 |
| `yolov8n` | `object_detection` | 7.00 | `640x640x3` | 15.78 | 16.29 | 63.4 | 161.7 | 0.25 |
| `yolov10s` | `object_detection` | 10.20 | `640x640x3` | 15.88 | 16.64 | 63.0 | 128.6 | 0.30 |
| `yolov10n` | `object_detection` | 5.20 | `640x640x3` | 16.42 | 16.85 | 60.9 | 163.4 | 0.31 |
| `yolov11n` | `object_detection` | 5.50 | `640x640x3` | 16.45 | 17.09 | 60.8 | 160.4 | 0.29 |
| `yolov8s` | `object_detection` | 13.80 | `640x640x3` | 19.23 | 19.55 | 52.0 | 132.7 | 0.21 |
| `yolov11s` | `object_detection` | 16.30 | `640x640x3` | 20.27 | 20.82 | 49.3 | 115.9 | 0.47 |
| `yolo26s_768_448` | `object_detection` | 12.80 | `448x768x3` | 22.46 | 23.10 | 44.5 | 100.2 | 0.29 |
| `yolov6n_0.2.1` | `object_detection` | 4.30 | `640x640x3` | 24.33 | 25.32 | 41.1 | 99.7 | 0.16 |
| `yolov8m` | `object_detection` | 26.70 | `640x640x3` | 25.71 | 26.26 | 38.9 | 69.9 | 0.39 |
| `yolov11m` | `object_detection` | 27.00 | `640x640x3` | 27.16 | 27.61 | 36.8 | 63.5 | 0.41 |
| `yolo26s` | `object_detection` | 13.80 | `640x640x3` | 27.84 | 28.82 | 35.9 | 74.4 | 0.49 |
| `yolov12n` | `object_detection` | 5.80 | `640x640x3` | 27.98 | 28.59 | 35.7 | 60.9 | 0.74 |
| `yolov9c` | `object_detection` | 29.00 | `640x640x3` | 28.16 | 28.78 | 35.5 | 49.7 | 0.87 |
| `damoyolo_tinynasL20_T` | `object_detection` | 11.90 | `640x640x3` | 28.44 | 29.48 | 35.2 | 68.3 | 0.25 |
| `yolo26n` | `object_detection` | 5.10 | `640x640x3` | 28.86 | 29.80 | 34.6 | 71.2 | 8.58 |
| `yolov11l` | `object_detection` | 30.00 | `640x640x3` | 32.66 | 33.35 | 30.6 | 41.0 | 0.36 |
| `yolov8l` | `object_detection` | 34.70 | `640x640x3` | 34.15 | 34.76 | 29.3 | 38.2 | 0.40 |
| `damoyolo_tinynasL25_S` | `object_detection` | 19.90 | `640x640x3` | 34.59 | 35.44 | 28.9 | 61.7 | 0.56 |
| `yolo_world_v2s` | `zero_shot_object_detection` | 27.00 | `640x640x3` | 34.61 | 34.64 | 28.9 | 40.6 | 0.61 |
| `yolo26m` | `object_detection` | 22.70 | `640x640x3` | 36.19 | 37.01 | 27.6 | 51.1 | 0.66 |
| `detr_resnet_v1_18_bn` | `object_detection` | 42.00 | `800x800x3` | 36.90 | 37.33 | 27.1 | 38.7 | 0.49 |
| `yolo_world_v2m` | `zero_shot_object_detection` | 47.30 | `640x640x3` | 63.72 | 64.40 | 15.7 | 21.5 | 0.47 |

### Instance Segmentation & Zero-Shot SAM (8 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolov5n_seg_hpp` | `instance_segmentation` | 3.36 | `640x640x3` | 27.93 | 28.66 | 35.8 | - | 0.02 |
| `yolov11s_seg` | `instance_segmentation` | 17.90 | `640x640x3` | 44.32 | 45.76 | 22.6 | 40.9 | 0.44 |
| `yolo26n_seg` | `instance_segmentation` | 6.30 | `640x640x3` | 47.82 | 49.72 | 20.9 | 43.1 | 0.53 |
| `yolov11n_seg` | `instance_segmentation` | 6.50 | `640x640x3` | 48.22 | 50.87 | 20.7 | 35.9 | 0.38 |
| `yolov8n_seg` | `instance_segmentation` | 5.40 | `640x640x3` | 49.00 | 51.01 | 20.4 | 38.1 | 0.25 |
| `yolo26s_seg` | `instance_segmentation` | 18.30 | `640x640x3` | 52.78 | 53.93 | 18.9 | 40.5 | 0.29 |
| `yolo26m_seg` | `instance_segmentation` | 28.30 | `640x640x3` | 63.69 | 64.53 | 15.7 | 32.2 | 0.30 |
| `fast_sam_s` | `zero_shot_instance_segmentation` | 14.20 | `640x640x3` | 67.25 | 68.43 | 14.9 | 30.6 | 0.27 |

### Semantic Segmentation (9 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolo26n_sem` | `semantic_segmentation` | 3.80 | `1024x2048x3` | 60.15 | 61.09 | 16.6 | 38.8 | 0.18 |
| `yolo26s_sem` | `semantic_segmentation` | 13.20 | `1024x2048x3` | 67.78 | 68.71 | 14.8 | 35.8 | 0.59 |
| `pidnet_s` | `semantic_segmentation` | 13.50 | `1024x2048x3` | 69.93 | 70.88 | 14.3 | 34.2 | 0.25 |
| `segformer_b0_bn` | `semantic_segmentation` | 5.40 | `512x1024x3` | 71.02 | 71.57 | 14.1 | 16.7 | 0.31 |
| `ddrnet_23_slim` | `semantic_segmentation` | 10.30 | `1024x2048x3` | 71.11 | 72.25 | 14.1 | 31.9 | 0.46 |
| `bisenetv2` | `semantic_segmentation` | 6.90 | `1024x2048x3` | 73.78 | 74.84 | 13.6 | 29.7 | 0.21 |
| `pp_liteseg_t` | `semantic_segmentation` | 10.90 | `1024x2048x3` | 76.93 | 77.71 | 13.0 | 27.0 | 0.20 |
| `pp_liteseg_b` | `semantic_segmentation` | 19.90 | `1024x2048x3` | 84.21 | 85.45 | 11.9 | 22.3 | 0.26 |
| `stdc1` | `semantic_segmentation` | 17.50 | `1024x1920x3` | 93.03 | 94.17 | 10.7 | 25.4 | 0.26 |

### Oriented Bounding Boxes (OBB) (2 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolov11n_obb` | `oriented_object_detection` | 5.90 | `1024x1024x3` | 53.68 | 54.80 | 18.6 | 42.9 | 0.30 |
| `yolov11s_obb` | `oriented_object_detection` | 14.70 | `1024x1024x3` | 59.85 | 61.13 | 16.7 | 41.5 | 0.34 |

### Face, Age/Gender & Person (13 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `repvgg_a0_person_reid_512` | `person_re_id` | 4.70 | `256x128x3` | 1.85 | 2.20 | 540.3 | 1523.9 | 0.20 |
| `arcface_mobilefacenet` | `face_recognition` | 2.70 | `112x112x3` | 2.22 | 2.59 | 450.3 | 1573.5 | 0.30 |
| `face_landmarks_lite` | `facial_landmark_detection` | 1.90 | `192x192x3` | 2.25 | 2.48 | 445.0 | 846.3 | 0.16 |
| `face_attr_resnet_v1_18` | `face_attribute` | 6.90 | `218x178x3` | 2.31 | 2.45 | 433.7 | 1274.4 | 0.19 |
| `person_attr_resnet_v1_18` | `person_attribute` | 10.10 | `224x224x3` | 2.56 | 2.97 | 390.2 | 1213.5 | 0.33 |
| `osnet_x1_0` | `person_re_id` | 3.90 | `256x128x3` | 4.40 | 4.72 | 227.2 | 286.5 | 0.18 |
| `lightface_slim` | `face_detection` | 0.80 | `240x320x3` | 5.05 | 5.43 | 198.0 | 456.4 | 0.16 |
| `arcface_r50` | `face_recognition` | 25.30 | `112x112x3` | 5.81 | 5.99 | 172.1 | 195.1 | 0.33 |
| `scrfd_500m` | `face_detection` | 1.20 | `640x640x3` | 16.58 | 17.23 | 60.3 | 157.1 | 0.25 |
| `scrfd_2.5g` | `face_detection` | 1.50 | `640x640x3` | 16.95 | 17.88 | 59.0 | 149.9 | 0.18 |
| `scrfd_10g` | `face_detection` | 4.60 | `640x640x3` | 21.92 | 22.60 | 45.6 | 140.8 | 0.42 |
| `retinaface_mobilenet_v1` | `face_detection` | 5.10 | `736x1280x3` | 38.27 | 39.16 | 26.1 | 68.6 | 0.16 |
| `mivolo_d1` | `age_gender_classification` | 52.50 | `224x224x6` | 62.17 | 62.95 | 16.1 | 17.0 | 0.43 |

### Pose, Hand & Tracking (8 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `stark_lightning_repvgg_a0` | `single_object_tracking` | 6.00 | `320x320x3` | 4.68 | 5.43 | 213.8 | 349.9 | 0.10 |
| `hand_landmark_lite` | `hand_landmark_detection` | 1.30 | `224x224x3` | 4.85 | 5.40 | 206.1 | 778.3 | 0.28 |
| `vit_pose_small` | `single_person_pose_estimation` | 25.80 | `256x192x3` | 17.00 | 17.47 | 58.8 | 68.7 | 0.31 |
| `bytetrack_tiny_mot17` | `multiple_object_tracking` | 9.90 | `608x1088x3` | 20.11 | 20.90 | 49.7 | 116.0 | 0.20 |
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

### Image Restoration (SR, Denoise, Low-Light) (10 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `espcn_x4` | `super_resolution` | 0.10 | `78x120x1` | 4.82 | 5.38 | 207.3 | 397.0 | 0.16 |
| `espcn_x2` | `super_resolution` | 0.40 | `156x240x1` | 4.98 | 5.40 | 200.9 | 410.4 | 0.06 |
| `dncnn3` | `image_denoising` | 1.60 | `321x481x1` | 27.81 | 28.32 | 36.0 | 47.6 | 0.17 |
| `zero_dce` | `low_light_enhancement` | 0.90 | `400x600x3` | 29.54 | 30.07 | 33.8 | 64.0 | 0.45 |
| `zero_dce_pp` | `low_light_enhancement` | 0.40 | `400x600x3` | 29.71 | 30.17 | 33.6 | 76.8 | 0.27 |
| `dncnn_color_blind` | `image_denoising` | 1.50 | `321x481x3` | 38.85 | 39.36 | 25.7 | 44.2 | 0.18 |
| `spanf_x4` | `super_resolution` | 0.60 | `512x512x3` | 342.05 | 345.13 | 2.9 | 0.8 | 0.56 |
| `span_x4` | `super_resolution` | 3.40 | `512x512x3` | 361.86 | 364.55 | 2.8 | 0.8 | 0.20 |
| `real_esrgan_x2` | `super_resolution` | 36.00 | `512x512x3` | 381.84 | 382.96 | 2.6 | 3.2 | 0.48 |
| `span_x2` | `super_resolution` | 4.60 | `1024x1024x3` | 596.57 | 598.40 | 1.7 | 0.8 | 0.25 |

### OCR, Multimodal Vision-Text & NLP/Audio/Video (27 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yamnet` | `audio_classification` | 3.60 | `96x64x1` | 1.36 | 1.52 | 737.2 | 2121.2 | 0.19 |
| `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` | `text_image_retrieval` | 7.80 | `1x77x256` | 3.82 | 4.39 | 261.5 | 377.4 | 0.19 |
| `all_minilm_l6_v2_v2a` | `sentence_embedding_generation` | 12.30 | `1x128x128` | 6.11 | 6.72 | 163.5 | 234.5 | 0.21 |
| `tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder` | `zero_shot_classification` | 11.30 | `224x224x3` | 7.20 | 7.62 | 138.8 | 161.4 | 0.21 |
| `clip_resnet_50_image_encoder` | `zero_shot_classification` | 42.20 | `224x224x3` | 7.50 | 7.75 | 133.2 | 145.3 | 0.36 |
| `paddle_ocr_v6_tiny_recognition` | `text_recognition` | 1.40 | `48x320x3` | 9.27 | 9.90 | 107.9 | 217.0 | 0.25 |
| `tinyclip_vit_39m_16_text_19m_yfcc15m_image_encoder` | `zero_shot_classification` | 39.90 | `224x224x3` | 12.29 | 12.76 | 81.4 | 89.1 | 0.47 |
| `tinyclip_vit_39m_16_text_19m_yfcc15m_text_encoder` | `text_image_retrieval` | 41.10 | `1x77x512` | 12.81 | 13.43 | 78.0 | 90.4 | 0.35 |
| `clip_vit_b_32_image_encoder` | `zero_shot_classification` | 88.20 | `224x224x3` | 14.06 | 14.58 | 71.1 | 79.0 | 0.89 |
| `siglip2_b_32_256_image_encoder` | `zero_shot_classification` | 102.70 | `256x256x3` | 16.67 | 17.33 | 60.0 | 64.2 | 0.82 |
| `clip_vit_b_16_image_encoder` | `zero_shot_classification` | 79.80 | `224x224x3` | 18.18 | 18.73 | 55.0 | 58.4 | 0.60 |
| `r3d_18` | `video_classification` | 29.90 | `112x112x48` | 21.21 | 21.62 | 47.1 | 53.7 | 0.42 |
| `paddle_ocr_v6_small_recognition` | `text_recognition` | 6.80 | `48x320x3` | 22.56 | 23.26 | 44.3 | 85.0 | 0.20 |
| `clip_vit_b_32_text_encoder` | `text_image_retrieval` | 80.10 | `1x77x512` | 22.64 | 23.42 | 44.2 | 48.8 | 0.58 |
| `clip_vit_b_16_text_encoder` | `text_image_retrieval` | 80.70 | `1x77x512` | 22.90 | 23.58 | 43.7 | 47.7 | 0.61 |
| `clip_resnet_50_text_encoder` | `text_image_retrieval` | 79.90 | `1x77x512` | 23.16 | 23.88 | 43.2 | 47.1 | 0.56 |
| `paddle_ocr_v5_mobile_recognition` | `text_recognition` | 5.10 | `48x320x3` | 24.97 | 25.66 | 40.0 | 83.7 | 0.30 |
| `paddle_ocr_v6_tiny_detection` | `text_detection` | 2.00 | `544x960x3` | 27.84 | 28.33 | 35.9 | 71.3 | 0.27 |
| `siglip2_b_16_text_encoder` | `text_image_retrieval` | 170.40 | `1x64x768` | 29.43 | 30.05 | 34.0 | 35.4 | 1.12 |
| `siglip2_b_32_256_text_encoder` | `text_image_retrieval` | 170.00 | `1x64x768` | 29.63 | 30.20 | 33.7 | 35.2 | 1.10 |
| `siglip_b_16_image_encoder` | `zero_shot_classification` | 99.10 | `224x224x3` | 31.69 | 32.27 | 31.6 | 32.9 | 0.74 |
| `paddle_ocr_v6_medium_recognition` | `text_recognition` | 20.30 | `48x320x3` | 33.35 | 33.93 | 30.0 | 54.8 | 0.25 |
| `paddle_ocr_v6_small_detection` | `text_detection` | 3.80 | `544x960x3` | 35.96 | 36.53 | 27.8 | 45.5 | 0.34 |
| `paddle_ocr_v5_mobile_detection` | `text_detection` | 5.20 | `544x960x3` | 65.31 | 65.90 | 15.3 | 21.2 | 0.19 |
| `paddle_ocr_v6_medium_detection` | `text_detection` | 13.30 | `544x960x3` | 68.82 | 69.74 | 14.5 | 18.3 | 0.26 |
| `clip_vit_l_14_336_image_encoder` | `zero_shot_classification` | 290.50 | `336x336x3` | 153.52 | 153.96 | 6.5 | 6.6 | 1.66 |
| `bert_base_uncased` | `text_classification` | 89.90 | `1x512x768` | 387.31 | 390.17 | 2.6 | 0.8 | 0.61 |

### Vérification Fonctionnelle des Modèles du Zoo sur Silicium

- **CLIP ViT-B/32 100% NPU (image + texte)** : cosine vs PyTorch FP32 = `0.90684` (image) / `0.90947` (texte) ; zéro-shot `zidane.jpg` gagnant = `two soccer players in suits smiling` (`0.2698` vs `0.1327..0.1766`).
- **Détecteurs YOLO (Hailo-NMS on-chip)** : `yolov5s` (3 det, top=person 0.627), `yolov8n` (4 det, top=person 0.818), `yolov8s` (3 det, top=person 0.887), `yolov10s` (3 det, top=person 0.936), `yolov11s` (3 det, top=person 0.911), `yolov12n` (4 det, top=person 0.757).
- **Depth / Seg / OBB / FastSAM / OCR / Audio / BERT (`zoo_modalities_functional.json`)** : `fast_depth` (`9.14 ms`, plage `[0.9284, 3.2969]`), `depth_anything_v2_vits` (`19.67 ms`), `yolo26s_sem` (`9` classes détectées), `paddle_ocr_v6_medium_recognition` (`9` tokens CTC sur `HAILO10H`), `yamnet` (`1.65 ms`, écart sinus 440Hz vs silence `7.06741`), `bert_base_uncased` (MLM `[1,512,30522]`, `395.59 ms`).
- **Nouveaux Gagnants Rapides (`zoo_fast_winners_functional.json` & `zoo_clip_comparison.json`)** : `tinyclip_vit_8m` (`7.20 ms` img / `3.82 ms` txt, discrimination `cross_cos=0.2697` vs `0.2734` pour `clip_vit_b_32`), `nanodet_repvgg_a12` (`22` NMS actifs, `10.81 ms`), `yolox_tiny` (`20` NMS actifs, `7.65 ms`), `yolov7_tiny` (`21` NMS, `12.57 ms`), `yolov9c` (`28.16 ms`), `lightface_slim` (`5.05 ms`), `scrfd_500m` (`16.58 ms`), `paddle_ocr_v6_tiny_detection` (`27.84 ms`) + `tiny_recognition` (`9.27 ms`, vocab `6906`).

## 3. Modèles GenAI Auto-Régressifs (10 LLMs + 3 VLMs + 4 Whisper Officiels + Parakeet TDT)

### 3.1 LLMs (2 048 tokens de contexte max)

| Modèle | Taille (MB) | Load (s) | Decode court (tok/s) | Prefill 1K (tok/s) | Decode 1K (tok/s) | Score FR | Python Code |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Llama3.2-1B-Instruct` | 1402.4 | 5.20 | 10.26 | 277.3 | 10.19 | 44.1% | 1/5 |
| `Qwen2-1.5B-Instruct` | 1657.6 | 6.80 | 8.46 | 298.7 | 8.41 | 50.0% | 1/5 |
| `Qwen2.5-Coder-1.5B-Instruct` | 1678.0 | 8.07 | 8.49 | 300.4 | 8.44 | 29.4% | 4/5 |
| `DeepSeek-R1-Distill-Qwen-1.5B` | 2255.6 | 7.33 | 7.79 | 120.6 | 7.78 | 0.0% | 0/5 |
| `Qwen2.5-1.5B-Instruct` | 2366.0 | 10.40 | 7.05 | 255.2 | 7.04 | 32.4% | 0/5 |
| `Qwen3-1.7B-Instruct` | 2880.7 | 10.35 | 4.89 | 150.4 | 4.85 | 55.9% | 4/5 |
| `Gemma4-E2B-Instruct` | 3340.6 | 18.42 | 5.81 | 209.9 | 5.76 | 58.8% | 3/5 |
| `Qwen2-1.5B-Instruct-Function-Calling-v1` | 3365.6 | 13.19 | 7.03 | 234.9 | 7.02 | 58.8% | 2/5 |
| `Llama3.2-3B-Instruct-v5.1.1` | 3370.4 | 14.24 | 2.67 | 91.7 | 2.68 | 52.9% | 2/5 |
| `Qwen3-4B-Instruct-2507` | 5656.4 | 23.75 | 2.13 | 60.6 | 2.12 | 88.2% | 3/5 |

### 3.2 Scaling Contexte, JSON/Tool-Calling & DeepSeek-R1 512 tokens

- **Context Scaling (`Qwen3-4B`)** : `needle_found=True` jusqu'à `1650` tokens demandés (`2777` tokens réels : prefill `62.5 tok/s`, decode `2.24 tok/s`, TTFT `44.407s`). `Qwen2.5-1.5B` trouve l'aiguille jusqu'à `1200` tokens (`2029` réels, prefill `253.2 tok/s`, decode `7.37 tok/s`) et sature à `1650` (`generated_tokens=1`).
- **JSON / Tool-Calling Strict (6 scénarios)** : `Qwen3-4B` = **100% valid / 100% schema** ; `Gemma4-E2B` = **83.3% valid / 66.7% schema** ; `Llama3.2-3B` = **66.7% valid / 66.7% schema**.
- **DeepSeek-R1-Distill-Qwen-1.5B à 512 tokens** : **3/3** `finished_think=True` (`38.92s, 57.84s, 68.17s`) — les échecs initiaux à 256 tokens venaient uniquement de la troncature du bloc `<think>`.

### 3.3 Vision-Language Models (VLMs)

| Modèle | Taille (MB) | Load (s) | Frame | TTFT (s) | Decode (tok/s) | Qualité OCR / Chart / Count |
|---|---:|---:|---|---:|---:|---|
| `Qwen2-VL-2B-Instruct` | 3132.8 | 11.92 | `336x336x3` | 1.03 | 7.09 | Rapide 2B ; échoue photo `zidane` & ticket JSON (`$0.00`) |
| `Qwen3-VL-2B-Instruct` | 3193.6 | 19.55 | `288x512x3` | 1.47 | 4.98 | OCR partiel (`UGEN-20-96-42`), ticket `$13.75` erroné (4.99 tok/s) |
| `Qwen3-VL-4B-Instruct` | 6523.9 | 28.13 | `288x512x3` | 3.51 | 2.36 | OCR exact (`UGEN-2026-9042`), ticket `$27.50` -> rendu **`$22.50`** multi-tours (2.36 tok/s) |

### 3.4 Speech-to-Text (Whisper Officiels vs Whisper large-v3-turbo Custom)

| Modèle | Taille (MB) | Load (s) | EN Speed (xRT) | EN WER | FR Speed (xRT) | FR WER |
|---|---:|---:|---:|---:|---:|---:|
| `Whisper-Base` | 130.3 | 4.96 | 11.21x | 15.7% | 13.42x | 67.4% |
| `Whisper-Medium` | 1425.7 | 10.43 | 1.23x | 4.3% | 1.01x | 19.4% |
| `Whisper-Small` | 408.2 | 3.70 | 3.43x | 3.5% | 3.42x | 42.6% |
| `Whisper-Tiny` | 75.4 | 1.81 | 10.73x | 3.5% | 13.71x | 45.7% |
| `whisper-large-v3-turbo (Hybrid NPU+CPU)` | - | 3.85 | 4.21x | 3.5% | 3.01x | 31.8% |
| `whisper-large-v3-turbo (100% .hef)` | - | 3.28 | 1.71x | 18.3% | 1.21x | 45.0% |
| `fluid-speech-pro (Parakeet TDT 0.6B v3, 6 HEFs)` | 734.6 | 5.27 | **11.33x** | **2.6%** | **10.13x** | 30.2% |
| `whisper-large-v3-turbo (CPU INT8 ref)` | - | - | 4.29x | 2.6% | 4.71x | 15.2% |

## 4. Adaptation Custom Non-Zoo vers `.hef` (Dataflow Compiler 5.5.0)

| Modèle Custom | Taille (MB) | Load (s) | Latence (ms) | Débit | Fidélité vs FP32 | Statut |
|---|---:|---:|---:|---|---|---|
| `mobilenetv4_conv_small` (`[Custom timm]`) | 3.50 | 0.15 | 2.82 | 353.9 / 1068.2 b8 fps | Compiler DFC 5.5 (`256x256`) | Production Ready |
| `all-MiniLM-L6-v2` (**Custom Fixed 6L**) | 11.72 | 0.067 | 13.50 | 74.1 / 155.7 b8 docs/s | cosine **`0.9646`** (min `0.9516` vs Zoo `0.2227`) | Production Ready (5.6x plus rapide qu'E5) |
| `multilingual-e5-small` | 22.16 | 0.35 | 75.91 | 13.2 docs/s | cosine `0.98863` (min `0.98524`) | Production Ready |
| `ms-marco-MiniLM-L-6-v2` (Reranker) | 14.95 | 0.25 | 36.06 | 27.7 pairs/s | Pearson `r=0.99859`, rank `4/4` | Production Ready |
| `SmolLM2-135M-Instruct` (4L GQA/RoPE/SwiGLU) | 17.42 | 8.77 | 13.53 | 4729.3 tok/s | cosine `0.93051` | Prefill OK |
| `wturbo_b20_raw` (Whisper Turbo blk 20 sans QuaRot) | 21.70 | 0.120 | 46.91 | - | cosine `0.74634`, MAE `0.8488` | Dégradé par sink +-249 |
| `wturbo_b20_quarot` (Whisper Turbo blk 20 + QuaRot) | 24.74 | 0.139 | 46.76 | - | cosine **`0.99035`**, MAE **`0.0992`** (`+0.2440`) | Validé (+24.4 pts) |
| `wturbo_enc_b08_15` (`[Custom 8L Whisper]`) | 132.60 | 3.40 | 106.08 | 9.4 / 10.9 b8 fps | 10s fenêtre (`[1,500,1280]`) | Production Ready |
| `convnext_tiny.fb_in22k_ft_in1k` (v2 LN fix) | 24.75 | 0.13 | 16.28 | 61.4 / 65.9 b8 fps | cosine **`0.78269`** (v1: `0.02171`), top1 `11/16`, top5 `16/16` | Validé v2 |
| `kokoro-albert-encoder` (`[HF Communauté TTS]`) | 69.03 | 0.365 | 26.24 | 38.1 / 41.5 b8 fps | Encodeur TTS Kokoro-82M (`1x128x512`) | Validé |
| `act_vision` (`[HF Communauté Robotique]`) | 9.23 | 0.054 | 15.25 | 65.6 / 191.0 b8 fps | Backbone ACT SO-101 (`480x640x3`) | Validé |
| `minilm-l6-ruvector` (`[HF Communauté]`) | 11.76 | 0.071 | 8.11 | 123.3 / 196.1 b8 fps | cosine `0.2604` (sans masque) | Moins fidèle que notre fixed |

Comparaison Embedder RAG : `all_minilm_l6_v2_v2a.hef` du Zoo (`cos = 0.2227`) et `minilm-l6-ruvector.hef` communautaire (`cos = 0.2604`) s'effondrent sur phrases paddées, tandis que notre recompilation custom `minilm_l6_v2_fixed.hef` restaure **`cos = 0.9646`** à **`13.50 ms`** (`155.7 docs/s` batch-8) et notre `multilingual_e5_small.hef` multilingue atteint `0.98863` pour alimenter le pipeline **RAG 3-stages 100% NPU** (`E5 + MS-MARCO Reranker + Qwen3-4B` sur un seul `VDevice` : retrieve `61.1 ms`, rerank 6 docs `227.9 ms`).

**Limites DFC observées sur architectures custom non-Zoo** : `silero_vad.onnx` contient du contrôle conditionnel (`If`) non supporté nativement par DFC 5.5.0 ; `MODNet` (`512x512` `cos=0.73036` et `256x256` `cos=0.09171` en émulateur INT8 avec `InstanceNormalization`) sature les 80 LCUs single-context (`lcus=360/80`) et échoue/expire dans l'allocateur (`Latency simulation reached timeout`) ; et l'extension de `SmolLM2-135M` de 4 couches (`cos=0.93051`) à **10 couches (`smollm2_b00_09`)** sans `QuaRot`/`GPTQ` chute à **`cos = 0.43534`** en émulateur INT8.

## 5. Limites Matérielles, Concurrence Multi-Modèles & Plafond 8 GB DRAM

- **Plafond contextes / modèles simultanés (`multimodel_limits.json`)** : jusqu'à **17 modèles hétérogènes résidents** sur un seul `VDevice` (**273.82 MB** de HEF, cycle complet `670.1 ms` / `25.4 inf/s`), puis échec au #18 (`yolov8m_pose`) avec `libhailort failed with error: 81 (HAILO_RESOURCE_EXHAUSTED)`.
- **Coexistence 4 modalités sur 1 `VDevice`** : `YOLO26s` + `all-MiniLM-L6-v2` + `Qwen2.5-1.5B` + `Whisper-Tiny` coexistent simultanément et restent opérationnels (`post_genai_infermodel_recheck = 30.41 ms`).
- **Agent Vocal 100% NPU (`Whisper-Small` + `Qwen2.5-1.5B`)** : `stt_s=1.61s`, `llm_s=3.68s` (`total=5.28s` sur clip EN 5s).
- **Plafond DRAM 8 GB (`dram_8gb_ceiling_4b_vlm.json` & `dram_8gb_matrix.json`)** :
  - `Qwen3-4B + Whisper-Small + minilm_fixed + yolox_tiny` (**6085.13 MB**) -> **OK** (assistant complet 4B + STT + RAG + Vision simultané).
  - `Gemma4-E2B + Whisper-Medium + tinyclip_img` (**4777.6 MB**) -> **OK**.
  - `Qwen3-VL-4B` (**6523.9 MB**) + `yolox_tiny + minilm_fixed` (**6544.54 MB**) -> **OK**, mais ajouter `Whisper-Small` (`408.2 MB`) déclenche `HAILO_COMMUNICATION_CLOSED (62)`.
  - **Verrou exclusif GenAI** : `Qwen3-VL-2B` (`3193.6 MB`) + `Qwen2.5-1.5B` (`2366.0 MB`) échoue à `HailoRTStatusException: 6` bien que sous 6 GB — HailoRT n'autorise qu'**un seul contexte LLM ou VLM** actif par `VDevice` (mais autorise 1 LLM/VLM + 1 Speech2Text + N InferModels).
- **Scaling Multi-Requêtes (`q=1..16`, `multistream_scaling.json`)** : `repvgg_a0_person_reid_512` monte à **1437.3 fps** (`q=8`), `squeezenet_v1.1` à **1329.9 fps** (`q=16`), `mobilenet_v2_1.0` à **1216.2 fps**, `yolox_tiny` à **349.8 fps** (`2.86 ms`/frame), `nanodet_repvgg_a12` à **284.5 fps**, `lightface_slim` à **437.9 fps**, `paddle_ocr_v6_tiny_recognition` à **233.9 fps**.
- **Stabilité Soutenue 5 Flux Simultanés (25 s)** : `6735` inférences en `25.02 s` soit **269.2 inf/s** agrégées avec dérive thermique nulle (`-0.76%` à `-0.5%`). Ordonnancement round-robin matériel observé à ~`18.56 ms` par quantum (`53.8 fps` x 5 flux).
- **Impact USB 3.2 `UINT8` vs `FLOAT32` (`io_and_kv_efficiency.json`)** : transférer en `FLOAT32` dégrade `mobilenet_v2_1.0` de `2.75` -> `5.43 ms` (`+2.68 ms`), `yolov11n` de `15.98` -> `35.1 ms` (`+19.12 ms`), et `yolo26n_sem` (1024x2048) de `59.51` -> `157.36 ms` (**`+97.85 ms`**).
- **KV-Cache Persistant GenAI (`Qwen2.5-1.5B`)** : TTFT froid (835 tok) = `3.27 s` -> TTFT chaud aux tours 2 & 3 = **`0.368 s` / `0.368 s`** (**8.9x plus rapide**).

## 6. Champions Pareto & Synthèse Architecturale ASUS UGen300

| Cas d'usage | Champion Vitesse (UGen300) | Champion Précision / Richesse |
|---|---|---|
| **Classification ImageNet** | `squeezenet_v1.1` (1.83 ms / 1366 b8) · `mobilenet_v2_1.0` (2.74 ms / 1190 b8) | `fastvit_sa12` (4.79 ms) · `levit128` (6.44 ms) · `vit_base` (17.42 ms) |
| **Détection d'Objets** | `yolox_tiny` 416² (7.65 ms / 350 q16) · `nanodet_repvgg_a12` 640² (10.81 ms / 285 q16) | `yolov10s` (15.88 ms) · `yolov11s` (20.27 ms) · `yolo_world_v2s` zero-shot (34.61 ms) |
| **Visage & Person Re-ID** | `lightface_slim` (5.05 ms / 456 b8) · `repvgg_a0_person_reid_512` (1.85 ms / 1524 b8) | `scrfd_10g` (21.92 ms) + `arcface_r50` (5.81 ms) · `mivolo_d1` âge/genre (62.17 ms) |
| **Segmentation & OBB** | `yolov5n_seg_hpp` (27.93 ms) · `yolo26n_sem` 1024x2048 (60.15 ms) | `yolo26m_seg` (63.69 ms) · `fast_sam_s` (67.25 ms) · `yolov11s_obb` (59.85 ms) |
| **Profondeur (Depth)** | `fast_depth` (4.44 ms / 779 b8) | `depth_anything_v2_vits` (17.06 ms) · `stereonet` stéréo (73.73 ms) |
| **OCR (Text Det + Rec)** | `paddle_ocr_v6_tiny_detection` (27.84 ms) + `tiny_recognition` (9.27 ms / 234 q16) | `paddle_ocr_v6_small_detection` (35.96 ms) + `medium_recognition` (33.35 ms, vocab 18K) |
| **Vision-Texte (CLIP/SigLIP)** | `tinyclip_vit_8m` (7.20 ms img + 3.82 ms txt) · `clip_resnet_50` (7.50 ms img) | `clip_vit_b_32` (`cos=0.907/0.909`) · `siglip2_b_32_256` (16.67 ms + 29.63 ms) |
| **Embeddings & Rerank RAG** | `minilm_l6_v2_fixed` (**Custom**, 13.50 ms / 156 b8, `cos=0.9646`) | `multilingual_e5_small` (**Custom**, `cos=0.9886`) + `ms_marco_reranker` (`r=0.9986`) |
| **LLM & VLM & STT** | `Llama3.2-1B` (10.3 tok/s) · `Qwen2-VL-2B` (7.1 tok/s) · **`Parakeet TDT 0.6B` (11.3x RT, 2.6% EN)** | `Qwen3-4B` (88.2% FR, 100% JSON) · `Qwen2.5-Coder` / `Qwen3-1.7B` (4/5 code) · `Qwen3-VL-4B` (OCR/multi-tours exact) |

### Enseignements Clés

1. **Vision, Audio & Pipelines Temps Réel (Point fort majeur)** : CNN et détecteurs ultra-rapides (`yamnet` 1.36 ms / 2121 batch-8 fps, `mobilenetv4_conv_small` 2.82 ms, `yolov5s` 13.45 ms / 181.6 b8 fps, `yolov8n` 15.78 ms, `yolov11n` 16.45 ms). En batch-8 asynchrone, la saturation dépasse 1 000–2 100 FPS sur petits backbones, tout en pouvant résider jusqu'à **17 modèles hétérogènes simultanés** sur un unique `VDevice`.
2. **CNN vs Vision Transformers sur Hailo-10H** : Les CNN (`resnet_v1_50` 4.28 ms, `regnetx_1.6gf` 3.68 ms) sont ~2–5x plus rapides que les ViT (`vit_tiny` 9.11 ms, `vit_base` 17.42 ms, `swin_tiny` 21.70 ms). Toutefois `clip_vit_b_32` (14.06 ms image + 22.64 ms texte, cosine `0.907`/`0.909`) et `depth_anything_v2_vits` (17.06 ms) restent très performants en NPU.
3. **Adaptation Custom vers `.hef` (DFC 5.5.0)** : Les encodeurs Transformer non auto-régressifs (`multilingual_e5_small` `r=0.9886`, `ms_marco_reranker` `r=0.9986`, `smollm2_135m_4L` `cos=0.9305`) se compilent fidèlement si l'on supprime `equalization` sur LayerNorm et les masques `-1e9` (`-30.0`). Même `ConvNeXt-Tiny` (qui chutait à `cos=0.0217` en v1) passe à **`cos=0.7827` / Top-1 `11/16` / Top-5 `16/16`** sur silicium grâce à `layer_norm_decomposition(..., uniform_precision)` + `ew_add_fusing=disabled` + `negative_exponent(rank=0)` + `optimization_level=1`. Quant aux blocs Transformer à activations extrêmes (`+-249` sur Whisper Turbo blk 20), **QuaRot** restaure le cosine de `0.7463` à **`0.9903`** (`+0.244`, MAE divisée par 8.5x) sans aucun surcoût de latence (`46.76 ms`).
4. **GenAI Auto-Régressif (Contrainte 8 GB LPDDR4 + USB + Compilateur Fermé)** : Tous les HEF GenAI sont limités à **2 048 tokens**. En qualité/JSON strict, `Qwen3-4B` atteint **100%** (mais à `~2.1–2.4 tok/s`), tandis que `Qwen2.5-1.5B` / `Qwen3-1.7B` offrent un compromis réactif (`~7.4 tok/s`). En VLM, `Qwen3-VL-4B` est exact sur OCR/graphiques mais consomme **6 523.9 MB**, interdisant tout autre gros modèle concurrent sur les 8 GB du module.
