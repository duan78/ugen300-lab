# ASUS UGen300 (Hailo-10H) — Benchmark Global Complet (Zoo v5.5.0 + Modèles Custom .hef)

**Couverture Model Zoo Hailo-10H v5.5.0** : **33/33 catégories couvertes**, **247 modèles Vision/NLP/Audio .hef du Zoo** benchmarkés (sur 249 URLs du Zoo ; `efficientformer_l1` lève `HAILO_COMMUNICATION_CLOSED(62)`), plus **12 LLMs**, **3 VLMs**, **4 Whispers officiels** (soit **266 HEF officiels** mesurés sur silicium), et **9 compilations custom non-Zoo** (`mobilenetv4_conv_small`/`_l1`, `minilm_l6_v2_fixed`, `multilingual_e5_small`, `ms_marco_reranker`, `smollm2_135m_4L`, `convnext_tiny v2`, `wturbo_b20_raw`/`quarot`, `wturbo_enc_b08_15`, plus `whisper-large-v3-turbo`) vérifiées sur l'ASUS UGen300.

## 1. Couverture des 33 Catégories du Hailo-10H Model Zoo v5.5.0

| Catégorie Zoo | URLs dispo | HEF testés | Modèle le plus rapide (latence / batch-8 FPS) |
|---|---:|---:|---|
| `age_gender_classification` | 1 | 1 | `mivolo_d1` (61.78 ms / 16.9 fps) |
| `audio_classification` | 1 | 1 | `yamnet` (1.33 ms / 2143.8 fps) |
| `classification` | 54 | 53 | `squeezenet_v1.1` (1.87 ms / 1339.0 fps) |
| `depth_estimation` | 2 | 2 | `fast_depth` (4.18 ms / 701.6 fps) |
| `face_attribute` | 1 | 1 | `face_attr_resnet_v1_18` (2.30 ms / 1287.0 fps) |
| `face_detection` | 7 | 7 | `lightface_slim` (4.87 ms / 472.5 fps) |
| `face_recognition` | 2 | 2 | `arcface_mobilefacenet` (2.14 ms / 1665.0 fps) |
| `facial_landmark_detection` | 2 | 2 | `tddfa_mobilenet_v1` (1.69 ms / 1676.6 fps) |
| `hand_landmark_detection` | 1 | 1 | `hand_landmark_lite` (4.63 ms / 766.0 fps) |
| `image_denoising` | 2 | 2 | `dncnn3` (28.22 ms / 47.0 fps) |
| `instance_segmentation` | 21 | 18 | `yolov11s_seg` (46.81 ms / 32.7 fps) |
| `low_light_enhancement` | 2 | 2 | `zero_dce` (29.98 ms / 61.0 fps) |
| `multiple_object_tracking` | 2 | 2 | `bytetrack_tiny_mot17` (19.80 ms / 109.5 fps) |
| `object_detection` | 63 | 63 | `yolox_tiny` (7.65 ms / 309.5 fps) |
| `oriented_object_detection` | 4 | 4 | `yolov11n_obb` (55.05 ms / 36.9 fps) |
| `person_attribute` | 1 | 1 | `person_attr_resnet_v1_18` (2.51 ms / 1174.6 fps) |
| `person_re_id` | 2 | 2 | `repvgg_a0_person_reid_512` (1.93 ms / 1445.7 fps) |
| `pose_estimation` | 3 | 3 | `centerpose_regnetx_800mf` (32.64 ms / 67.9 fps) |
| `semantic_segmentation` | 21 | 21 | `unet_mobilenet_v2` (11.90 ms / 206.0 fps) |
| `sentence_embedding_generation` | 2 | 2 | `all_minilm_l6_v2` (6.21 ms / 232.4 fps) |
| `single_object_tracking` | 1 | 1 | `stark_lightning_repvgg_a0` (4.38 ms / 356.2 fps) |
| `single_person_pose_estimation` | 3 | 3 | `mspn_regnetx_800mf` (5.55 ms / 617.5 fps) |
| `stereo_depth_estimation` | 1 | 1 | `stereonet` (74.40 ms / 17.9 fps) |
| `super_resolution` | 7 | 7 | `espcn_x4` (5.35 ms / 375.5 fps) |
| `text_classification` | 1 | 1 | `bert_base_uncased` (402.26 ms / 0.8 fps) |
| `text_detection` | 4 | 4 | `paddle_ocr_v6_tiny_detection` (28.51 ms / 67.9 fps) |
| `text_image_retrieval` | 15 | 15 | `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` (3.86 ms / 378.0 fps) |
| `text_recognition` | 4 | 4 | `paddle_ocr_v6_tiny_recognition` (9.85 ms / 185.7 fps) |
| `video_classification` | 1 | 1 | `r3d_18` (20.67 ms / 53.7 fps) |
| `zero_shot_classification` | 13 | 13 | `tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder` (7.11 ms / 161.6 fps) |
| `zero_shot_depth_estimation` | 2 | 2 | `depth_anything_v2_vits` (16.98 ms / 67.3 fps) |
| `zero_shot_instance_segmentation` | 1 | 1 | `fast_sam_s` (68.68 ms / 29.2 fps) |
| `zero_shot_object_detection` | 2 | 2 | `yolo_world_v2s` (34.30 ms / 40.2 fps) |

## 2. Benchmarks Détaillés Vision, Audio, NLP & Multimodaux (247 HEF du Zoo + 2 Custom timm)

### Classification (CNN vs ViT) (55 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `squeezenet_v1.1` | `classification` | 1.60 | `224x224x3` | 1.87 | 2.24 | 534.0 | 1339.0 | 3.08 |
| `mobilenet_v1` | `classification` | 3.80 | `224x224x3` | 2.29 | 2.38 | 436.1 | 1263.8 | 0.17 |
| `resnet_v1_18` | `classification` | 8.40 | `224x224x3` | 2.56 | 3.03 | 391.3 | 1066.6 | 0.15 |
| `mobilenet_v2_1.0` | `classification` | 4.00 | `224x224x3` | 2.65 | 2.77 | 376.6 | 1183.1 | 0.13 |
| `mobilenetv4_conv_small_l1` | `classification [Custom timm]` | 3.60 | `256x256x3` | 2.69 | 2.81 | 371.5 | 1115.9 | 0.14 |
| `mobilenetv4_conv_small.e2400_r224_in1k` | `classification [Custom timm]` | 3.50 | `256x256x3` | 2.74 | 3.13 | 364.2 | 1068.6 | 0.14 |
| `hardnet39ds` | `classification` | 3.90 | `224x224x3` | 2.90 | 3.38 | 344.2 | 528.7 | 0.19 |
| `repvgg_a1` | `classification` | 8.50 | `224x224x3` | 3.00 | 3.04 | 333.4 | 1133.0 | 0.16 |
| `regnetx_800mf` | `classification` | 6.10 | `224x224x3` | 3.09 | 3.57 | 323.5 | 1053.2 | 0.15 |
| `regnetx_1.6gf` | `classification` | 7.70 | `224x224x3` | 3.25 | 3.35 | 308.0 | 1115.4 | 0.17 |
| `mobilenet_v3` | `classification` | 5.00 | `224x224x3` | 3.30 | 3.80 | 303.1 | 1089.3 | 0.14 |
| `efficientnet_lite0` | `classification` | 4.70 | `224x224x3` | 3.47 | 3.55 | 287.9 | 1077.2 | 0.15 |
| `mobilenet_v2_1.4` | `classification` | 6.20 | `224x224x3` | 3.57 | 4.04 | 279.9 | 1048.0 | 0.14 |
| `inception_v1` | `classification` | 7.00 | `224x224x3` | 3.68 | 4.19 | 271.8 | 882.2 | 0.15 |
| `resnet_v1_34` | `classification` | 18.80 | `224x224x3` | 3.82 | 4.41 | 261.7 | 354.8 | 0.21 |
| `repvgg_a2` | `classification` | 19.70 | `224x224x3` | 3.86 | 3.96 | 258.8 | 322.8 | 0.22 |
| `repghost_1_0x` | `classification` | 5.40 | `224x224x3` | 3.93 | 4.42 | 254.6 | 333.2 | 0.15 |
| `resnet_v1_50` | `classification` | 22.60 | `224x224x3` | 4.04 | 4.63 | 247.6 | 326.5 | 0.24 |
| `resnext26_32x4d` | `classification` | 10.20 | `224x224x3` | 4.20 | 4.72 | 238.1 | 648.7 | 0.18 |
| `fastvit_sa12` | `classification` | 11.30 | `224x224x3` | 4.60 | 4.70 | 217.5 | 265.5 | 0.51 |
| `vit_tiny_bn` | `classification` | 7.10 | `224x224x3` | 4.62 | 5.20 | 216.3 | 312.0 | 0.18 |
| `resnext50_32x4d` | `classification` | 20.30 | `224x224x3` | 5.05 | 5.63 | 197.9 | 243.6 | 0.23 |
| `hardnet68` | `classification` | 17.40 | `224x224x3` | 5.59 | 6.14 | 178.9 | 212.3 | 0.22 |
| `efficientnet_lite1` | `classification` | 5.50 | `240x240x3` | 5.61 | 5.70 | 178.3 | 617.5 | 0.12 |
| `efficientnet_s` | `classification` | 5.40 | `224x224x3` | 5.78 | 6.27 | 172.8 | 595.1 | 0.12 |
| `repghost_2_0x` | `classification` | 10.60 | `224x224x3` | 5.97 | 6.51 | 167.4 | 203.4 | 0.17 |
| `efficientnet_lite2` | `classification` | 7.40 | `260x260x3` | 6.02 | 6.12 | 166.0 | 197.5 | 0.18 |
| `levit192` | `classification` | 14.60 | `224x224x3` | 6.12 | 6.65 | 163.4 | 216.5 | 0.19 |
| `levit128` | `classification` | 13.70 | `224x224x3` | 6.27 | 6.83 | 159.6 | 205.6 | 0.18 |
| `levit256` | `classification` | 22.10 | `224x224x3` | 6.57 | 7.04 | 152.1 | 177.1 | 0.25 |
| `vit_small_bn` | `classification` | 22.90 | `224x224x3` | 6.74 | 7.12 | 148.4 | 170.1 | 0.26 |
| `efficientnet_lite3` | `classification` | 10.10 | `280x280x3` | 7.47 | 8.01 | 133.8 | 158.1 | 0.21 |
| `efficientnet_lite4` | `classification` | 14.60 | `300x300x3` | 8.74 | 9.06 | 114.4 | 133.7 | 0.21 |
| `deit_tiny` | `classification` | 10.60 | `224x224x3` | 8.75 | 9.05 | 114.3 | 134.9 | 0.18 |
| `vit_tiny` | `classification` | 10.40 | `224x224x3` | 8.77 | 8.95 | 114.0 | 135.4 | 0.20 |
| `deit_small` | `classification` | 25.70 | `224x224x3` | 8.92 | 9.43 | 112.2 | 123.5 | 0.29 |
| `efficientnet_m` | `classification` | 7.40 | `240x240x3` | 9.19 | 9.63 | 108.8 | 363.6 | 0.16 |
| `resmlp12_relu` | `classification` | 16.00 | `224x224x3` | 9.27 | 9.76 | 107.9 | 128.8 | 0.22 |
| `efficientnet_l` | `classification` | 15.20 | `300x300x3` | 9.32 | 9.52 | 107.3 | 122.7 | 0.12 |
| `levit384` | `classification` | 37.20 | `224x224x3` | 10.08 | 10.68 | 99.2 | 109.8 | 0.33 |
| `vit_small` | `classification` | 25.30 | `224x224x3` | 10.18 | 10.72 | 98.3 | 113.5 | 0.29 |
| `nextvit_small` | `classification` | 32.80 | `224x224x3` | 11.07 | 11.61 | 90.3 | 99.2 | 0.30 |
| `cas_vit_s` | `classification` | 11.10 | `384x384x3` | 12.95 | 13.32 | 77.2 | 101.3 | 0.21 |
| `dinov2_vits14_lc` | `classification` | 24.30 | `224x224x3` | 13.54 | 14.07 | 73.8 | 79.9 | 0.33 |
| `vit_base_bn` | `classification` | 65.10 | `224x224x3` | 14.14 | 14.65 | 70.7 | 72.4 | 0.50 |
| `poolformer_s12` | `classification` | 12.60 | `224x224x3` | 14.50 | 15.08 | 69.0 | 73.6 | 0.29 |
| `cas_vit_m` | `classification` | 16.70 | `384x384x3` | 15.92 | 16.36 | 62.8 | 77.7 | 0.27 |
| `vit_base` | `classification` | 77.50 | `224x224x3` | 17.11 | 17.60 | 58.4 | 61.2 | 0.60 |
| `nextvit_base` | `classification` | 48.70 | `224x224x3` | 17.13 | 17.62 | 58.4 | 62.0 | 0.44 |
| `cas_vit_t` | `classification` | 25.60 | `384x384x3` | 17.65 | 18.01 | 56.7 | 62.5 | 0.27 |
| `deit_base` | `classification` | 83.00 | `224x224x3` | 20.50 | 20.90 | 48.8 | 50.6 | 0.69 |
| `swin_tiny` | `classification` | 35.00 | `224x224x3` | 21.24 | 21.57 | 47.1 | 49.5 | 0.34 |
| `swin_small` | `classification` | 60.60 | `224x224x3` | 38.16 | 38.65 | 26.2 | 27.0 | 0.72 |
| `davit_tiny` | `classification` | 61.60 | `224x224x3` | 49.69 | 50.10 | 20.1 | 20.8 | 0.82 |
| `vit_large` | `classification` | 278.60 | `224x224x3` | 53.06 | 53.49 | 18.8 | 19.1 | 1.70 |

### Object Detection (YOLO / DETR / Zero-Shot) (65 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolox_tiny` | `object_detection` | 8.90 | `416x416x3` | 7.65 | 7.78 | 130.7 | 309.5 | 0.27 |
| `nanodet_repvgg` | `object_detection` | 5.20 | `416x416x3` | 7.96 | 8.58 | 125.6 | 348.7 | 0.21 |
| `yolov5xs_wo_spp` | `object_detection` | 9.90 | `512x512x3` | 9.06 | 9.31 | 110.3 | 280.1 | 0.24 |
| `ssd_mobilenet_v1` | `object_detection` | 5.20 | `300x300x3` | 9.92 | 10.61 | 100.8 | 165.2 | 0.17 |
| `nanodet_repvgg_a12` | `object_detection` | 4.60 | `640x640x3` | 10.69 | 11.20 | 93.5 | 251.2 | 0.15 |
| `tiny_yolov4` | `object_detection` | 4.80 | `416x416x3` | 11.16 | 11.81 | 89.6 | 225.4 | 0.20 |
| `ssd_mobilenet_v2` | `object_detection` | 4.40 | `300x300x3` | 11.80 | 12.30 | 84.7 | 157.4 | 0.14 |
| `tiny_yolov3` | `object_detection` | 7.20 | `416x416x3` | 12.51 | 13.06 | 79.9 | 168.6 | 0.16 |
| `yolov7_tiny` | `object_detection` | 8.90 | `640x640x3` | 12.52 | 13.16 | 79.9 | 178.2 | 0.24 |
| `yolov6n` | `object_detection` | 3.90 | `640x640x3` | 12.53 | 13.16 | 79.8 | 196.8 | 0.16 |
| `yolov5s_wo_spp` | `object_detection` | 11.00 | `640x640x3` | 13.00 | 13.54 | 76.9 | 189.5 | 0.18 |
| `yolov5s` | `object_detection` | 13.00 | `640x640x3` | 13.26 | 13.86 | 75.4 | 171.0 | 0.27 |
| `yolov5m_wo_spp` | `object_detection` | 20.90 | `640x640x3` | 13.31 | 14.08 | 75.1 | 113.0 | 0.25 |
| `yolov5m_6.1` | `object_detection` | 20.30 | `640x640x3` | 13.40 | 13.90 | 74.6 | 110.5 | 0.47 |
| `yolov5s_c3tr` | `object_detection` | 9.40 | `640x640x3` | 13.93 | 14.60 | 71.8 | 168.9 | 0.52 |
| `yolov6n_0.2.1_nms_core` | `object_detection` | 3.80 | `640x640x3` | 14.05 | 14.53 | 71.2 | 181.6 | 0.35 |
| `yolov5m` | `object_detection` | 19.80 | `640x640x3` | 14.13 | 14.79 | 70.8 | 102.8 | 0.28 |
| `yolox_s_leaky` | `object_detection` | 14.50 | `640x640x3` | 14.23 | 14.84 | 70.3 | 163.2 | 0.28 |
| `nanodet_repvgg_a1_640` | `object_detection` | 7.90 | `640x640x3` | 15.68 | 16.40 | 63.8 | 167.5 | 0.20 |
| `yolov10s` | `object_detection` | 10.20 | `640x640x3` | 15.70 | 16.24 | 63.7 | 128.0 | 0.27 |
| `yolov8n` | `object_detection` | 7.00 | `640x640x3` | 15.70 | 16.19 | 63.7 | 173.6 | 0.72 |
| `yolov10n` | `object_detection` | 5.20 | `640x640x3` | 16.33 | 17.07 | 61.2 | 163.2 | 0.21 |
| `yolov11n` | `object_detection` | 5.50 | `640x640x3` | 16.34 | 16.83 | 61.2 | 169.0 | 0.70 |
| `yolox_s_wide_leaky` | `object_detection` | 23.50 | `640x640x3` | 18.05 | 18.81 | 55.4 | 101.2 | 0.36 |
| `yolov8s` | `object_detection` | 13.80 | `640x640x3` | 19.07 | 19.91 | 52.4 | 130.0 | 3.19 |
| `yolov11s` | `object_detection` | 16.30 | `640x640x3` | 19.96 | 20.45 | 50.1 | 115.9 | 0.77 |
| `yolov7` | `object_detection` | 30.00 | `640x640x3` | 20.83 | 21.26 | 48.0 | 60.9 | 0.38 |
| `yolo26s_768_448` | `object_detection` | 12.80 | `448x768x3` | 22.72 | 23.21 | 44.0 | 92.1 | 0.25 |
| `yolov6n_0.2.1` | `object_detection` | 4.30 | `640x640x3` | 25.55 | 26.30 | 39.1 | 84.5 | 0.21 |
| `yolov8m` | `object_detection` | 26.70 | `640x640x3` | 25.69 | 26.08 | 38.9 | 69.7 | 0.38 |
| `yolov11m` | `object_detection` | 27.00 | `640x640x3` | 27.02 | 27.44 | 37.0 | 63.2 | 0.65 |
| `yolox_l_leaky` | `object_detection` | 48.20 | `640x640x3` | 27.52 | 28.03 | 36.3 | 43.5 | 0.51 |
| `yolov12n` | `object_detection` | 5.80 | `640x640x3` | 27.83 | 28.44 | 35.9 | 60.4 | 0.71 |
| `yolo26s` | `object_detection` | 13.80 | `640x640x3` | 27.85 | 28.49 | 35.9 | 66.6 | 0.44 |
| `yolov9c` | `object_detection` | 29.00 | `640x640x3` | 28.12 | 28.85 | 35.6 | 49.5 | 0.37 |
| `yolo26n` | `object_detection` | 5.10 | `640x640x3` | 28.90 | 29.54 | 34.6 | 63.5 | 0.36 |
| `yolov10b` | `object_detection` | 19.60 | `640x640x3` | 28.92 | 29.58 | 34.6 | 47.5 | 0.30 |
| `yolo26s_768_576` | `object_detection` | 15.50 | `576x768x3` | 29.65 | 30.44 | 33.7 | 73.1 | 0.42 |
| `damoyolo_tinynasL20_T` | `object_detection` | 11.90 | `640x640x3` | 31.62 | 32.51 | 31.6 | 55.5 | 0.29 |
| `yolov11l` | `object_detection` | 30.00 | `640x640x3` | 32.28 | 32.86 | 31.0 | 41.0 | 0.37 |
| `yolov7x` | `object_detection` | 56.40 | `640x640x3` | 33.36 | 33.77 | 30.0 | 33.9 | 0.51 |
| `yolov8l` | `object_detection` | 34.70 | `640x640x3` | 33.99 | 34.57 | 29.4 | 38.4 | 0.40 |
| `yolo_world_v2s` | `zero_shot_object_detection` | 27.00 | `640x640x3` | 34.30 | 34.84 | 29.2 | 40.2 | 0.56 |
| `yolov3_gluon_416` | `object_detection` | 48.20 | `416x416x3` | 35.22 | 35.74 | 28.4 | 57.3 | 0.61 |
| `yolo26m` | `object_detection` | 22.70 | `640x640x3` | 36.32 | 36.98 | 27.5 | 48.6 | 0.26 |
| `detr_resnet_v1_18_bn` | `object_detection` | 42.00 | `800x800x3` | 36.60 | 37.06 | 27.3 | 38.7 | 0.35 |
| `damoyolo_tinynasL25_S` | `object_detection` | 19.90 | `640x640x3` | 37.36 | 38.54 | 26.8 | 58.4 | 0.52 |
| `yolov5m6_6.1` | `object_detection` | 27.90 | `1280x1280x3` | 39.07 | 39.73 | 25.6 | 37.4 | 0.33 |
| `damoyolo_tinynasL35_M` | `object_detection` | 25.90 | `640x640x3` | 42.40 | 43.27 | 23.6 | 53.1 | 0.62 |
| `centernet_resnet_v1_50_postprocess` | `object_detection` | 26.40 | `512x512x3` | 42.48 | 43.13 | 23.5 | 45.8 | 0.40 |
| `yolov3_416` | `object_detection` | 50.70 | `416x416x3` | 43.63 | 44.20 | 22.9 | 39.8 | 0.51 |
| `yolov11x` | `object_detection` | 54.30 | `640x640x3` | 44.17 | 44.71 | 22.6 | 27.3 | 0.96 |
| `yolov4_leaky` | `object_detection` | 49.50 | `512x512x3` | 45.01 | 45.99 | 22.2 | 45.1 | 0.60 |
| `yolov8x` | `object_detection` | 50.80 | `640x640x3` | 47.71 | 48.09 | 21.0 | 25.0 | 0.97 |
| `centernet_resnet_v1_18_postprocess` | `object_detection` | 10.10 | `512x512x3` | 48.29 | 49.16 | 20.7 | 36.3 | 0.19 |
| `yolov10x` | `object_detection` | 26.20 | `640x640x3` | 53.26 | 53.78 | 18.8 | 21.9 | 0.35 |
| `efficientdet_lite0` | `object_detection` | 6.50 | `320x320x3` | 55.62 | 56.06 | 18.0 | 20.8 | 0.17 |
| `yolov8s_bbox_decoding_only` | `object_detection` | 15.70 | `640x640x3` | 63.68 | 64.37 | 15.7 | 21.1 | 0.77 |
| `yolo_world_v2m` | `zero_shot_object_detection` | 47.30 | `640x640x3` | 64.05 | 64.65 | 15.6 | 21.4 | 0.46 |
| `yolov5s_bbox_decoding_only` | `object_detection` | 13.00 | `640x640x3` | 64.34 | 65.04 | 15.5 | 25.5 | 0.17 |
| `yolov3_gluon` | `object_detection` | 43.50 | `608x608x3` | 70.89 | 72.09 | 14.1 | 25.4 | 0.62 |
| `yolov7e6` | `object_detection` | 73.10 | `1280x1280x3` | 75.19 | 75.91 | 13.3 | 16.0 | 0.63 |
| `efficientdet_lite1` | `object_detection` | 7.60 | `384x384x3` | 78.12 | 78.61 | 12.8 | 14.6 | 0.20 |
| `yolov3` | `object_detection` | 53.10 | `608x608x3` | 87.16 | 88.19 | 11.5 | 19.0 | 0.61 |
| `efficientdet_lite2` | `object_detection` | 10.00 | `448x448x3` | 105.06 | 105.45 | 9.5 | 10.7 | 0.22 |

### Instance Segmentation & Zero-Shot SAM (19 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolov11s_seg` | `instance_segmentation` | 17.90 | `640x640x3` | 46.81 | 49.23 | 21.4 | 32.7 | 0.43 |
| `yolo26n_seg` | `instance_segmentation` | 6.30 | `640x640x3` | 49.21 | 50.26 | 20.3 | 35.7 | 0.19 |
| `yolov11n_seg` | `instance_segmentation` | 6.50 | `640x640x3` | 50.44 | 53.18 | 19.8 | 31.7 | 0.36 |
| `yolov8n_seg` | `instance_segmentation` | 5.40 | `640x640x3` | 51.63 | 53.80 | 19.4 | 32.7 | 0.25 |
| `yolov8m_seg` | `instance_segmentation` | 28.90 | `640x640x3` | 51.76 | 54.85 | 19.3 | 32.7 | 0.36 |
| `yolo26s_seg` | `instance_segmentation` | 18.30 | `640x640x3` | 53.32 | 54.31 | 18.8 | 36.7 | 0.43 |
| `yolov8s_seg` | `instance_segmentation` | 18.70 | `640x640x3` | 54.15 | 55.91 | 18.5 | 32.8 | 0.45 |
| `yolov11m_seg` | `instance_segmentation` | 33.40 | `640x640x3` | 56.38 | 59.70 | 17.7 | 31.8 | 0.46 |
| `yolo26l_seg` | `instance_segmentation` | 38.30 | `640x640x3` | 64.44 | 65.40 | 15.5 | 30.3 | 0.87 |
| `yolo26m_seg` | `instance_segmentation` | 28.30 | `640x640x3` | 64.75 | 65.31 | 15.4 | 30.1 | 0.33 |
| `yolov11l_seg` | `instance_segmentation` | 33.60 | `640x640x3` | 68.35 | 69.72 | 14.6 | 27.7 | 0.38 |
| `fast_sam_s` | `zero_shot_instance_segmentation` | 14.20 | `640x640x3` | 68.68 | 69.63 | 14.6 | 29.2 | 0.22 |
| `yolov11x_seg` | `instance_segmentation` | 53.60 | `640x640x3` | 90.28 | 93.01 | 11.1 | 15.3 | 0.63 |
| `yolov5s_seg` | `instance_segmentation` | 12.30 | `640x640x3` | 90.89 | 92.28 | 11.0 | 17.3 | 0.26 |
| `yolov5n_seg` | `instance_segmentation` | 3.30 | `640x640x3` | 93.39 | 94.97 | 10.7 | 17.1 | 0.19 |
| `yolov5m_seg` | `instance_segmentation` | 22.60 | `640x640x3` | 95.06 | 96.69 | 10.5 | 16.3 | 0.29 |
| `yolov5l_seg` | `instance_segmentation` | 39.10 | `640x640x3` | 102.89 | 104.59 | 9.7 | 16.8 | 0.76 |
| `yolact_regnetx_800mf` | `instance_segmentation` | 36.40 | `512x512x3` | 131.07 | 133.91 | 7.6 | 12.6 | 0.87 |
| `yolact_regnetx_1.6gf` | `instance_segmentation` | 32.50 | `512x512x3` | 133.24 | 135.39 | 7.5 | 12.4 | 0.30 |

### Semantic Segmentation (21 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `unet_mobilenet_v2` | `semantic_segmentation` | 8.90 | `256x256x3` | 11.90 | 12.26 | 84.0 | 206.0 | 0.22 |
| `yolo26n_sem_uavid` | `semantic_segmentation` | 3.90 | `576x1024x3` | 15.99 | 16.53 | 62.6 | 139.7 | 0.22 |
| `deeplab_v3_mobilenet_v2_wo_dilation` | `semantic_segmentation` | 2.70 | `513x513x3` | 16.49 | 16.82 | 60.6 | 192.1 | 0.32 |
| `yolo26n_sem_aeroscapes` | `semantic_segmentation` | 3.90 | `576x1024x3` | 17.43 | 17.92 | 57.4 | 134.6 | 0.50 |
| `yolo26s_sem_uavid` | `semantic_segmentation` | 11.30 | `576x1024x3` | 19.60 | 20.08 | 51.0 | 115.5 | 0.29 |
| `yolo26s_sem_aeroscapes` | `semantic_segmentation` | 11.30 | `576x1024x3` | 20.97 | 21.38 | 47.7 | 114.2 | 0.39 |
| `cabinet_mnv3l_uavid` | `semantic_segmentation` | 15.00 | `576x1024x3` | 37.82 | 38.49 | 26.4 | 31.6 | 0.27 |
| `yolo26n_sem` | `semantic_segmentation` | 3.80 | `1024x2048x3` | 60.95 | 61.96 | 16.4 | 35.7 | 0.21 |
| `yolo26s_sem` | `semantic_segmentation` | 13.20 | `1024x2048x3` | 68.37 | 69.39 | 14.6 | 34.7 | 0.25 |
| `pidnet_s` | `semantic_segmentation` | 13.50 | `1024x2048x3` | 70.73 | 71.65 | 14.1 | 33.2 | 0.25 |
| `segformer_b0_bn` | `semantic_segmentation` | 5.40 | `512x1024x3` | 71.66 | 72.32 | 14.0 | 16.5 | 0.27 |
| `ddrnet_23_slim` | `semantic_segmentation` | 10.30 | `1024x2048x3` | 72.29 | 73.32 | 13.8 | 29.4 | 0.22 |
| `bisenetv2` | `semantic_segmentation` | 6.90 | `1024x2048x3` | 75.21 | 76.55 | 13.3 | 28.3 | 0.25 |
| `fcn8_resnet_v1_18` | `semantic_segmentation` | 9.70 | `1024x1920x3` | 76.92 | 77.78 | 13.0 | 25.0 | 0.19 |
| `pp_liteseg_t` | `semantic_segmentation` | 10.90 | `1024x2048x3` | 78.68 | 79.71 | 12.7 | 25.0 | 0.29 |
| `yolo26m_sem` | `semantic_segmentation` | 20.90 | `1024x2048x3` | 79.83 | 81.09 | 12.5 | 18.8 | 0.58 |
| `pp_liteseg_b` | `semantic_segmentation` | 19.90 | `1024x2048x3` | 85.90 | 87.39 | 11.6 | 20.7 | 0.23 |
| `stdc1` | `semantic_segmentation` | 17.50 | `1024x1920x3` | 94.66 | 95.96 | 10.6 | 24.7 | 0.29 |
| `pidnet_l` | `semantic_segmentation` | 50.90 | `1024x2048x3` | 100.66 | 101.49 | 9.9 | 13.5 | 0.41 |
| `yolo26l_sem` | `semantic_segmentation` | 26.60 | `1024x2048x3` | 104.99 | 105.96 | 9.5 | 12.8 | 0.62 |
| `deeplab_v3_mobilenet_v2` | `semantic_segmentation` | 2.60 | `513x513x3` | 162.60 | 164.02 | 6.2 | 9.6 | 0.21 |

### Oriented Bounding Boxes (OBB) (4 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yolov11n_obb` | `oriented_object_detection` | 5.90 | `1024x1024x3` | 55.05 | 56.39 | 18.2 | 36.9 | 0.24 |
| `yolov11s_obb` | `oriented_object_detection` | 14.70 | `1024x1024x3` | 60.31 | 61.40 | 16.6 | 36.6 | 0.31 |
| `yolov11m_obb` | `oriented_object_detection` | 27.40 | `1024x1024x3` | 63.98 | 65.09 | 15.6 | 27.5 | 0.81 |
| `yolov11x_obb` | `oriented_object_detection` | 65.90 | `1024x1024x3` | 117.26 | 118.46 | 8.5 | 10.6 | 0.59 |

### Face, Age/Gender & Person (16 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `tddfa_mobilenet_v1` | `facial_landmark_detection` | 2.80 | `120x120x3` | 1.69 | 2.04 | 590.3 | 1676.6 | 0.13 |
| `repvgg_a0_person_reid_512` | `person_re_id` | 4.70 | `256x128x3` | 1.93 | 2.30 | 519.0 | 1445.7 | 0.13 |
| `face_landmarks_lite` | `facial_landmark_detection` | 1.90 | `192x192x3` | 2.12 | 2.23 | 471.6 | 843.8 | 0.13 |
| `arcface_mobilefacenet` | `face_recognition` | 2.70 | `112x112x3` | 2.14 | 2.22 | 467.0 | 1665.0 | 0.12 |
| `face_attr_resnet_v1_18` | `face_attribute` | 6.90 | `218x178x3` | 2.30 | 2.40 | 434.5 | 1287.0 | 0.16 |
| `person_attr_resnet_v1_18` | `person_attribute` | 10.10 | `224x224x3` | 2.51 | 3.02 | 397.8 | 1174.6 | 0.19 |
| `osnet_x1_0` | `person_re_id` | 3.90 | `256x128x3` | 4.28 | 4.81 | 233.8 | 291.0 | 0.16 |
| `lightface_slim` | `face_detection` | 0.80 | `240x320x3` | 4.87 | 5.44 | 205.1 | 472.5 | 0.13 |
| `arcface_r50` | `face_recognition` | 25.30 | `112x112x3` | 5.75 | 5.85 | 173.9 | 195.6 | 0.28 |
| `scrfd_2.5g_384_640` | `face_detection` | 1.50 | `384x640x3` | 9.48 | 9.84 | 105.5 | 229.5 | 0.20 |
| `scrfd_10g_384_640` | `face_detection` | 4.60 | `384x640x3` | 13.65 | 14.26 | 73.2 | 205.3 | 0.14 |
| `scrfd_500m` | `face_detection` | 1.20 | `640x640x3` | 16.56 | 17.04 | 60.4 | 138.1 | 0.24 |
| `scrfd_2.5g` | `face_detection` | 1.50 | `640x640x3` | 16.85 | 17.43 | 59.4 | 138.0 | 0.20 |
| `scrfd_10g` | `face_detection` | 4.60 | `640x640x3` | 21.82 | 22.61 | 45.8 | 138.3 | 0.39 |
| `retinaface_mobilenet_v1` | `face_detection` | 5.10 | `736x1280x3` | 38.71 | 39.52 | 25.8 | 64.6 | 0.15 |
| `mivolo_d1` | `age_gender_classification` | 52.50 | `224x224x6` | 61.78 | 62.48 | 16.2 | 16.9 | 0.44 |

### Pose, Hand & Tracking (10 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `stark_lightning_repvgg_a0` | `single_object_tracking` | 6.00 | `320x320x3` | 4.38 | 4.98 | 228.2 | 356.2 | 0.18 |
| `hand_landmark_lite` | `hand_landmark_detection` | 1.30 | `224x224x3` | 4.63 | 4.81 | 215.7 | 766.0 | 0.25 |
| `mspn_regnetx_800mf` | `single_person_pose_estimation` | 5.80 | `256x192x3` | 5.55 | 6.01 | 180.3 | 617.5 | 0.15 |
| `vit_pose_small_bn` | `single_person_pose_estimation` | 23.30 | `256x192x3` | 11.67 | 12.15 | 85.7 | 107.5 | 0.40 |
| `vit_pose_small` | `single_person_pose_estimation` | 25.80 | `256x192x3` | 17.00 | 17.72 | 58.8 | 68.1 | 0.27 |
| `bytetrack_tiny_mot17` | `multiple_object_tracking` | 9.90 | `608x1088x3` | 19.80 | 20.21 | 50.5 | 109.5 | 0.25 |
| `bytetrack_s_mot17` | `multiple_object_tracking` | 14.80 | `608x1088x3` | 22.22 | 22.74 | 45.0 | 106.5 | 0.31 |
| `centerpose_regnetx_800mf` | `pose_estimation` | 14.60 | `512x512x3` | 32.64 | 33.38 | 30.6 | 67.9 | 0.47 |
| `yolov8s_pose` | `pose_estimation` | 13.80 | `640x640x3` | 33.63 | 34.41 | 29.7 | 59.0 | 0.30 |
| `yolov8m_pose` | `pose_estimation` | 29.30 | `640x640x3` | 38.39 | 39.33 | 26.0 | 58.1 | 0.39 |

### Depth & Stereo Depth (5 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `fast_depth` | `depth_estimation` | 2.00 | `224x224x3` | 4.18 | 4.65 | 239.2 | 701.6 | 0.13 |
| `scdepthv3` | `depth_estimation` | 11.60 | `256x320x3` | 8.39 | 8.92 | 119.1 | 415.0 | 0.29 |
| `depth_anything_v2_vits` | `zero_shot_depth_estimation` | 24.30 | `224x224x3` | 16.98 | 17.53 | 58.9 | 67.3 | 0.28 |
| `depth_anything_vits` | `zero_shot_depth_estimation` | 24.30 | `224x224x3` | 18.01 | 18.51 | 55.5 | 63.2 | 0.28 |
| `stereonet` | `stereo_depth_estimation` | 9.20 | `368x1232x3` | 74.40 | 75.45 | 13.4 | 17.9 | 0.31 |

### Image Restoration (SR, Denoise, Low-Light) (11 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `espcn_x4` | `super_resolution` | 0.10 | `78x120x1` | 5.35 | 5.89 | 187.0 | 375.5 | 0.14 |
| `espcn_x3` | `super_resolution` | 0.20 | `104x160x1` | 5.38 | 5.79 | 186.0 | 346.4 | 0.12 |
| `espcn_x2` | `super_resolution` | 0.40 | `156x240x1` | 5.52 | 5.98 | 181.2 | 342.8 | 0.10 |
| `dncnn3` | `image_denoising` | 1.60 | `321x481x1` | 28.22 | 28.60 | 35.4 | 47.0 | 0.11 |
| `zero_dce` | `low_light_enhancement` | 0.90 | `400x600x3` | 29.98 | 30.46 | 33.4 | 61.0 | 0.25 |
| `zero_dce_pp` | `low_light_enhancement` | 0.40 | `400x600x3` | 30.32 | 31.02 | 33.0 | 71.1 | 0.16 |
| `dncnn_color_blind` | `image_denoising` | 1.50 | `321x481x3` | 39.50 | 39.93 | 25.3 | 43.2 | 0.14 |
| `spanf_x4` | `super_resolution` | 0.60 | `512x512x3` | 352.14 | 354.93 | 2.8 | 0.8 | 0.16 |
| `span_x4` | `super_resolution` | 3.40 | `512x512x3` | 374.29 | 377.33 | 2.7 | 0.8 | 0.43 |
| `real_esrgan_x2` | `super_resolution` | 36.00 | `512x512x3` | 383.67 | 385.11 | 2.6 | 3.2 | 0.50 |
| `span_x2` | `super_resolution` | 4.60 | `1024x1024x3` | 601.63 | 604.62 | 1.7 | 0.8 | 0.68 |

### OCR, Multimodal Vision-Text & NLP/Audio/Video (41 modèles)

| Modèle | Catégorie Zoo | Taille (MB) | Entrée | Latence (ms) | p95 (ms) | FPS sync | FPS batch-8 | Load (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `yamnet` | `audio_classification` | 3.60 | `96x64x1` | 1.33 | 1.42 | 752.5 | 2143.8 | 0.14 |
| `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` | `text_image_retrieval` | 7.80 | `1x77x256` | 3.86 | 4.46 | 259.2 | 378.0 | 0.19 |
| `all_minilm_l6_v2` | `sentence_embedding_generation` | 12.30 | `1x128x128` | 6.21 | 6.76 | 161.1 | 232.4 | 0.39 |
| `all_minilm_l6_v2_v2a` | `sentence_embedding_generation` | 12.30 | `1x128x128` | 6.30 | 6.92 | 158.8 | 233.7 | 3.49 |
| `tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder` | `zero_shot_classification` | 11.30 | `224x224x3` | 7.11 | 7.66 | 140.6 | 161.6 | 0.21 |
| `clip_resnet_50_image_encoder` | `zero_shot_classification` | 42.20 | `224x224x3` | 7.48 | 8.03 | 133.6 | 146.0 | 0.65 |
| `tinyclip_vit_40m_32_text_19m_laion400m_image_encoder` | `zero_shot_classification` | 43.60 | `224x224x3` | 8.75 | 9.32 | 114.2 | 127.8 | 0.38 |
| `paddle_ocr_v6_tiny_recognition` | `text_recognition` | 1.40 | `48x320x3` | 9.85 | 10.31 | 101.5 | 185.7 | 0.21 |
| `tinyclip_vit_61m_32_text_29m_laion400m_image_encoder` | `zero_shot_classification` | 61.30 | `224x224x3` | 10.36 | 10.73 | 96.5 | 105.0 | 0.50 |
| `tinyclip_vit_39m_16_text_19m_yfcc15m_image_encoder` | `zero_shot_classification` | 39.90 | `224x224x3` | 12.15 | 12.75 | 82.3 | 89.1 | 0.39 |
| `tinyclip_vit_40m_32_text_19m_laion400m_text_encoder` | `text_image_retrieval` | 41.20 | `1x77x512` | 12.21 | 12.77 | 81.9 | 95.6 | 0.37 |
| `tinyclip_vit_39m_16_text_19m_yfcc15m_text_encoder` | `text_image_retrieval` | 41.10 | `1x77x512` | 12.85 | 13.41 | 77.8 | 90.0 | 0.35 |
| `clip_vit_b_32_image_encoder` | `zero_shot_classification` | 88.20 | `224x224x3` | 13.44 | 13.98 | 74.4 | 78.9 | 0.64 |
| `siglip2_b_32_256_image_encoder` | `zero_shot_classification` | 102.70 | `256x256x3` | 16.28 | 16.83 | 61.4 | 64.2 | 0.81 |
| `clip_resnet_50x4_image_encoder` | `zero_shot_classification` | 64.10 | `288x288x3` | 16.64 | 17.08 | 60.1 | 62.5 | 0.52 |
| `tinyclip_vit_61m_32_text_29m_laion400m_text_encoder` | `text_image_retrieval` | 60.10 | `1x77x512` | 17.93 | 18.48 | 55.8 | 61.1 | 0.46 |
| `clip_vit_b_16_image_encoder` | `zero_shot_classification` | 79.80 | `224x224x3` | 18.07 | 18.47 | 55.3 | 58.2 | 0.62 |
| `r3d_18` | `video_classification` | 29.90 | `112x112x48` | 20.67 | 21.19 | 48.4 | 53.7 | 0.36 |
| `clip_vit_b_32_text_encoder` | `text_image_retrieval` | 80.10 | `1x77x512` | 22.37 | 22.93 | 44.7 | 48.5 | 0.62 |
| `clip_vit_b_16_text_encoder` | `text_image_retrieval` | 80.70 | `1x77x512` | 22.76 | 23.23 | 43.9 | 47.3 | 0.58 |
| `paddle_ocr_v6_small_recognition` | `text_recognition` | 6.80 | `48x320x3` | 22.77 | 23.15 | 43.9 | 78.0 | 0.31 |
| `clip_resnet_50_text_encoder` | `text_image_retrieval` | 79.90 | `1x77x512` | 23.06 | 23.65 | 43.4 | 46.9 | 0.57 |
| `paddle_ocr_v5_mobile_recognition` | `text_recognition` | 5.10 | `48x320x3` | 25.35 | 25.91 | 39.5 | 77.3 | 0.30 |
| `clip_resnet_50x4_text_encoder` | `text_image_retrieval` | 119.30 | `1x77x640` | 27.43 | 28.06 | 36.5 | 39.3 | 0.80 |
| `paddle_ocr_v6_tiny_detection` | `text_detection` | 2.00 | `544x960x3` | 28.51 | 29.30 | 35.1 | 67.9 | 0.21 |
| `siglip_b_16_text_encoder` | `text_image_retrieval` | 169.60 | `1x64x768` | 29.15 | 29.89 | 34.3 | 35.5 | 1.10 |
| `siglip2_b_16_text_encoder` | `text_image_retrieval` | 170.40 | `1x64x768` | 29.17 | 29.81 | 34.3 | 35.4 | 1.17 |
| `siglip2_b_32_256_text_encoder` | `text_image_retrieval` | 170.00 | `1x64x768` | 29.29 | 29.96 | 34.1 | 35.2 | 1.14 |
| `siglip_b_16_image_encoder` | `zero_shot_classification` | 99.10 | `224x224x3` | 31.32 | 31.91 | 31.9 | 32.8 | 1.24 |
| `paddle_ocr_v6_medium_recognition` | `text_recognition` | 20.30 | `48x320x3` | 33.62 | 34.13 | 29.7 | 51.7 | 0.32 |
| `clip_vit_l_14_laion2B_text_encoder` | `text_image_retrieval` | 155.40 | `1x77x768` | 34.50 | 35.19 | 29.0 | 30.9 | 1.12 |
| `clip_vit_l_14_text_encoder` | `text_image_retrieval` | 168.00 | `1x77x768` | 36.25 | 36.73 | 27.6 | 29.4 | 1.13 |
| `paddle_ocr_v6_small_detection` | `text_detection` | 3.80 | `544x960x3` | 36.52 | 37.15 | 27.4 | 43.7 | 0.30 |
| `clip_vit_l_14_laion2B_image_encoder` | `zero_shot_classification` | 268.30 | `224x224x3` | 62.26 | 63.29 | 16.1 | 16.3 | 1.88 |
| `siglip_l_16_256_image_encoder` | `zero_shot_classification` | 285.10 | `256x256x3` | 64.21 | 65.41 | 15.6 | 15.8 | 1.79 |
| `paddle_ocr_v5_mobile_detection` | `text_detection` | 5.20 | `544x960x3` | 66.16 | 66.57 | 15.1 | 20.9 | 0.16 |
| `paddle_ocr_v6_medium_detection` | `text_detection` | 13.30 | `544x960x3` | 69.44 | 70.21 | 14.4 | 18.0 | 0.18 |
| `siglip_l_16_256_text_encoder` | `text_image_retrieval` | 626.00 | `1x64x1024` | 122.88 | 123.42 | 8.1 | 8.2 | 3.76 |
| `siglip2_l_16_256_text_encoder` | `text_image_retrieval` | 625.70 | `1x64x1024` | 122.97 | 123.65 | 8.1 | 8.2 | 3.68 |
| `clip_vit_l_14_336_image_encoder` | `zero_shot_classification` | 290.50 | `336x336x3` | 153.23 | 153.63 | 6.5 | 6.6 | 1.78 |
| `bert_base_uncased` | `text_classification` | 89.90 | `1x512x768` | 402.26 | 405.55 | 2.5 | 0.8 | 0.64 |

### Vérification Fonctionnelle des Modèles du Zoo sur Silicium

- **CLIP ViT-B/32 100% NPU (image + texte)** : cosine vs PyTorch FP32 = `0.90684` (image) / `0.90947` (texte) ; zéro-shot `zidane.jpg` gagnant = `two soccer players in suits smiling` (`0.2698` vs `0.1327..0.1766`).
- **Détecteurs YOLO (Hailo-NMS on-chip)** : `yolov5s` (3 det, top=person 0.627), `yolov8n` (4 det, top=person 0.818), `yolov8s` (3 det, top=person 0.887), `yolov10s` (3 det, top=person 0.936), `yolov11s` (3 det, top=person 0.911), `yolov12n` (4 det, top=person 0.757).
- **Depth / Seg / OBB / FastSAM / OCR / Audio / BERT (`zoo_modalities_functional.json`)** : `fast_depth` (`9.14 ms`, plage `[0.9284, 3.2969]`), `depth_anything_v2_vits` (`19.67 ms`), `yolo26s_sem` (`9` classes détectées), `paddle_ocr_v6_medium_recognition` (`9` tokens CTC sur `HAILO10H`), `yamnet` (`1.65 ms`, écart sinus 440Hz vs silence `7.06741`), `bert_base_uncased` (MLM `[1,512,30522]`, `395.59 ms`).
- **Nouveaux Gagnants Rapides (`zoo_fast_winners_functional.json` & `zoo_clip_comparison.json`)** : `tinyclip_vit_8m` (`7.20 ms` img / `3.82 ms` txt, discrimination `cross_cos=0.2697` vs `0.2734` pour `clip_vit_b_32`), `nanodet_repvgg_a12` (`22` NMS actifs, `10.81 ms`), `yolox_tiny` (`20` NMS actifs, `7.65 ms`), `yolov7_tiny` (`21` NMS, `12.57 ms`), `yolov9c` (`28.16 ms`), `lightface_slim` (`5.05 ms`), `scrfd_500m` (`16.58 ms`), `paddle_ocr_v6_tiny_detection` (`27.84 ms`) + `tiny_recognition` (`9.27 ms`, vocab `6906`).

## 3. Modèles GenAI Auto-Régressifs (10 LLMs + 3 VLMs + 4 Whisper Officiels + Parakeet TDT)

### 3.1 LLMs (2 048 tokens de contexte max)

| Modèle | Taille (MB) | Load (s) | Decode court (tok/s) | Prefill 1K (tok/s) | Decode 1K (tok/s) | Score FR | Python Code |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Llama3.2-1B-Instruct` | 1402.4 | 5.14 | 10.44 | 214.2 | 10.45 | 41.2% | 0/5 |
| `Qwen2-1.5B-Instruct` | 1657.6 | 8.41 | 8.41 | 229.0 | 8.48 | 50.0% | 1/5 |
| `Qwen2.5-Coder-1.5B-Instruct` | 1678.0 | 8.57 | 8.25 | 228.9 | 8.25 | 29.4% | 4/5 |
| `DeepSeek-R1-Distill-Qwen-1.5B` | 2255.6 | 17.74 | 7.74 | 79.1 | 7.76 | 0.0% | 0/5 |
| `Qwen2.5-1.5B-Instruct` | 2366.0 | 11.70 | 7.05 | 193.4 | 7.03 | 32.4% | 0/5 |
| `Qwen3-1.7B-Instruct` | 2880.7 | 13.27 | 4.95 | 116.2 | 4.99 | 55.9% | 3/5 |
| `Qwen2-VL-2B-Instruct` | 3132.8 | 13.97 | 6.77 | 204.8 | 6.76 | - | - |
| `Qwen3-VL-2B-Instruct` | 3193.6 | 12.37 | 4.83 | 114.5 | 4.85 | - | - |
| `Gemma4-E2B-Instruct` | 3340.6 | 20.05 | 5.85 | 161.9 | 5.78 | 58.8% | 3/5 |
| `Qwen2-1.5B-Instruct-Function-Calling-v1` | 3365.6 | 13.06 | 7.04 | 179.7 | 7.00 | 58.8% | 2/5 |
| `Llama3.2-3B-Instruct-v5.1.1` | 3370.4 | 22.86 | 2.69 | 71.2 | 2.68 | 58.8% | 2/5 |
| `Qwen3-4B-Instruct-2507` | 5656.4 | 23.07 | 2.12 | 47.0 | 2.12 | 88.2% | 3/5 |

### 3.2 Scaling Contexte, JSON/Tool-Calling & DeepSeek-R1 512 tokens

- **Context Scaling (`Qwen3-4B`)** : `needle_found=True` jusqu'à `1650` tokens demandés (`2777` tokens réels : prefill `62.5 tok/s`, decode `2.24 tok/s`, TTFT `44.452s`). `Qwen2.5-1.5B` trouve l'aiguille jusqu'à `1200` tokens (`2029` réels, prefill `253.7 tok/s`, decode `7.41 tok/s`) et sature à `1650` (`generated_tokens=1`).
- **JSON / Tool-Calling Strict (6 scénarios)** : `Qwen3-4B` = **100% valid / 100% schema** ; `Gemma4-E2B` = **83.3% valid / 66.7% schema** ; `Llama3.2-3B` = **50.0% valid / 50.0% schema**.
- **DeepSeek-R1-Distill-Qwen-1.5B à 512 tokens** : **3/3** `finished_think=True` (`TTFT 2.181s, TTFT 5.788s, TTFT 10.844s, TTFT 16.624s, TTFT 21.707s`) — les échecs initiaux à 256 tokens venaient uniquement de la troncature du bloc `<think>`.

### 3.3 Vision-Language Models (VLMs)

| Modèle | Taille (MB) | Load (s) | Frame | TTFT (s) | Decode (tok/s) | Qualité OCR / Chart / Count |
|---|---:|---:|---|---:|---:|---|
| `Qwen2-VL-2B-Instruct` | 3132.8 | 10.25 | `336x336x3` | 1.03 | 7.05 | Rapide 2B ; échoue photo `zidane` & ticket JSON (`$0.00`) |
| `Qwen3-VL-2B-Instruct` | 3193.6 | 14.32 | `288x512x3` | 1.47 | 4.98 | OCR partiel (`UGEN-20-96-42`), ticket `$13.75` erroné (5.00 tok/s) |
| `Qwen3-VL-4B-Instruct` | 6523.9 | 30.09 | `288x512x3` | 3.51 | 2.35 | OCR exact (`UGEN-2026-9042`), ticket `$27.50` -> rendu **`$22.50`** multi-tours (2.37 tok/s) |

### 3.4 Speech-to-Text (Whisper Officiels vs Whisper large-v3-turbo Custom)

| Modèle | Taille (MB) | Load (s) | EN Speed (xRT) | EN WER | FR Speed (xRT) | FR WER |
|---|---:|---:|---:|---:|---:|---:|
| `Whisper-Base` | 130.3 | 1.69 | 11.18x | 15.7% | 13.41x | 67.4% |
| `Whisper-Medium` | 1425.7 | 9.39 | 1.23x | 4.3% | 1.01x | 19.4% |
| `Whisper-Small` | 408.2 | 3.28 | 3.42x | 3.5% | 3.42x | 42.6% |
| `Whisper-Tiny` | 75.4 | 2.51 | 10.75x | 3.5% | 13.79x | 45.7% |
| `whisper-large-v3-turbo (Hybrid NPU+CPU)` | - | 3.85 | 4.21x | 3.5% | 3.01x | 31.8% |
| `whisper-large-v3-turbo (100% .hef)` | - | 3.28 | 1.71x | 18.3% | 1.21x | 45.0% |
| `fluid-speech-pro (Parakeet TDT 0.6B v3, 6 HEFs)` | 734.6 | 5.68 | **11.03x** | **2.6%** | **9.96x** | 30.2% |
| `whisper-large-v3-turbo (CPU INT8 ref)` | - | - | 2.10x | 2.6% | 2.34x | 15.2% |

## 4. Adaptation Custom Non-Zoo vers `.hef` (Dataflow Compiler 5.5.0)

| Modèle Custom | Taille (MB) | Load (s) | Latence (ms) | Débit | Fidélité vs FP32 | Statut |
|---|---:|---:|---:|---|---|---|
| `mobilenetv4_conv_small` (`[Custom timm]`) | 3.50 | 0.14 | 2.74 | 364.2 / 1068.6 b8 fps | Compiler DFC 5.5 (`256x256`) | Production Ready |
| `all-MiniLM-L6-v2` (**Custom Fixed 6L**) | 11.72 | 0.067 | 13.50 | 74.1 / 155.7 b8 docs/s | cosine **`0.9646`** (min `0.9516` vs Zoo `0.2227`) | Production Ready (5.6x plus rapide qu'E5) |
| `multilingual-e5-small` | 22.16 | 0.35 | 75.91 | 13.2 docs/s | cosine `0.98863` (min `0.98524`) | Production Ready |
| `ms-marco-MiniLM-L-6-v2` (Reranker) | 14.95 | 0.25 | 36.06 | 27.7 pairs/s | Pearson `r=0.99859`, rank `4/4` | Production Ready |
| `SmolLM2-135M-Instruct` (4L GQA/RoPE/SwiGLU) | 17.42 | 8.77 | 13.53 | 4729.3 tok/s | cosine `0.93051` | Prefill OK |
| `wturbo_b20_raw` (Whisper Turbo blk 20 sans QuaRot) | 21.70 | 0.120 | 46.91 | - | cosine `0.74634`, MAE `0.8488` | Dégradé par sink +-249 |
| `wturbo_b20_quarot` (Whisper Turbo blk 20 + QuaRot) | 24.74 | 0.139 | 46.76 | - | cosine **`0.99035`**, MAE **`0.0992`** (`+0.2440`) | Validé (+24.4 pts) |
| `wturbo_enc_b08_15` (`[Custom 8L Whisper]`) | 132.60 | 0.88 | 106.78 | 9.4 / 10.8 b8 fps | 10s fenêtre (`[1,500,1280]`) | Production Ready |
| `convnext_tiny.fb_in22k_ft_in1k` (v2 LN fix) | 24.75 | 0.13 | 16.28 | 61.4 / 65.9 b8 fps | cosine **`0.78269`** (v1: `0.02171`), top1 `11/16`, top5 `16/16` | Validé v2 |
| `kokoro-albert-encoder` (`[HF Communauté TTS]`) | 69.03 | 0.365 | 26.24 | 38.1 / 41.5 b8 fps | Encodeur TTS Kokoro-82M (`1x128x512`) | Validé |
| `act_vision` (`[HF Communauté Robotique]`) | 9.23 | 0.054 | 15.25 | 65.6 / 191.0 b8 fps | Backbone ACT SO-101 (`480x640x3`) | Validé |
| `minilm-l6-ruvector` (`[HF Communauté]`) | 11.76 | 0.071 | 8.11 | 123.3 / 196.1 b8 fps | cosine `0.2604` (sans masque) | Moins fidèle que notre fixed |

Comparaison Embedder RAG : `all_minilm_l6_v2_v2a.hef` du Zoo (`cos = 0.1753`) et `minilm-l6-ruvector.hef` communautaire (`cos = 0.2604`) s'effondrent sur phrases paddées, tandis que notre recompilation custom `minilm_l6_v2_fixed.hef` restaure **`cos = 0.9646`** à **`13.50 ms`** (`155.7 docs/s` batch-8) et notre `multilingual_e5_small.hef` multilingue atteint `0.98863` pour alimenter le pipeline **RAG 3-stages 100% NPU** (`E5 + MS-MARCO Reranker + Qwen3-4B` sur un seul `VDevice` : retrieve `61.1 ms`, rerank 6 docs `227.9 ms`).

**Limites DFC observées sur architectures custom non-Zoo** : `silero_vad.onnx` contient du contrôle conditionnel (`If`) non supporté nativement par DFC 5.5.0 ; `MODNet` (`512x512` `cos=0.73036` et `256x256` `cos=0.09171` en émulateur INT8 avec `InstanceNormalization`) sature les 80 LCUs single-context (`lcus=360/80`) et échoue/expire dans l'allocateur (`Latency simulation reached timeout`) ; et l'extension de `SmolLM2-135M` de 4 couches (`cos=0.93051`) à **10 couches (`smollm2_b00_09`)** sans `QuaRot`/`GPTQ` chute à **`cos = 0.43534`** en émulateur INT8.

## 5. Limites Matérielles, Concurrence Multi-Modèles & Plafond 8 GB DRAM

- **Plafond contextes / modèles simultanés (`multimodel_limits.json`)** : jusqu'à **17 modèles hétérogènes résidents** sur un seul `VDevice` (**273.82 MB** de HEF, cycle complet `674.2 ms` / `25.2 inf/s`), puis échec au #18 (`yolov8m_pose`) avec `libhailort failed with error: 81 (HAILO_RESOURCE_EXHAUSTED)`.
- **Coexistence 4 modalités sur 1 `VDevice`** : `YOLO26s` + `all-MiniLM-L6-v2` + `Qwen2.5-1.5B` + `Whisper-Tiny` coexistent simultanément et restent opérationnels (`post_genai_infermodel_recheck = 30.41 ms`).
- **Agent Vocal 100% NPU (`Whisper-Small` + `Qwen2.5-1.5B`)** : `stt_s=1.61s`, `llm_s=3.68s` (`total=5.28s` sur clip EN 5s).
- **Plafond DRAM 8 GB (`dram_8gb_ceiling_4b_vlm.json` & `dram_8gb_matrix.json`)** :
  - `Qwen3-4B + Whisper-Small + minilm_fixed + yolox_tiny` (**6085.13 MB**) -> **OK** (assistant complet 4B + STT + RAG + Vision simultané).
  - `Gemma4-E2B + Whisper-Medium + tinyclip_img` (**4777.6 MB**) -> **OK**.
  - `Qwen3-VL-4B` (**6523.9 MB**) + `yolox_tiny + minilm_fixed` (**6532.82 MB**) -> **OK**, mais ajouter `Whisper-Small` (`408.2 MB`) déclenche `HAILO_COMMUNICATION_CLOSED (62)`.
  - **Verrou exclusif GenAI** : `Qwen3-VL-2B` (`3193.6 MB`) + `Qwen2.5-1.5B` (`2366.0 MB`) échoue à `HailoRTStatusException: 6` bien que sous 6 GB — HailoRT n'autorise qu'**un seul contexte LLM ou VLM** actif par `VDevice` (mais autorise 1 LLM/VLM + 1 Speech2Text + N InferModels).
- **Scaling Multi-Requêtes (`q=1..16`, `multistream_scaling.json`)** : `repvgg_a0_person_reid_512` monte à **1433.8 fps** (`q=8`), `squeezenet_v1.1` à **1409.9 fps** (`q=16`), `mobilenet_v2_1.0` à **1206.1 fps**, `yolox_tiny` à **349.6 fps** (`2.86 ms`/frame), `nanodet_repvgg_a12` à **288.4 fps**, `lightface_slim` à **490.4 fps**, `paddle_ocr_v6_tiny_recognition` à **224.0 fps**.
- **Stabilité Soutenue 5 Flux Simultanés (25 s)** : `6659` inférences en `25.02 s` soit **266.2 inf/s** agrégées avec dérive thermique nulle (`0.12%` à `0.48%`). Ordonnancement round-robin matériel observé à ~`18.56 ms` par quantum (`53.8 fps` x 5 flux).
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
2. **CNN vs Vision Transformers sur Hailo-10H** : Les CNN (`resnet_v1_50` 4.04 ms, `regnetx_1.6gf` 3.25 ms) sont ~2–5x plus rapides que les ViT (`vit_tiny` 8.77 ms, `vit_base` 17.11 ms, `swin_tiny` 21.24 ms). Toutefois `clip_vit_b_32` (13.44 ms image + 22.37 ms texte, cosine `0.907`/`0.909`) et `depth_anything_v2_vits` (16.98 ms) restent très performants en NPU.
3. **Adaptation Custom vers `.hef` (DFC 5.5.0)** : Les encodeurs Transformer non auto-régressifs (`multilingual_e5_small` `r=0.9886`, `ms_marco_reranker` `r=0.9986`, `smollm2_135m_4L` `cos=0.9305`) se compilent fidèlement si l'on supprime `equalization` sur LayerNorm et les masques `-1e9` (`-30.0`). Même `ConvNeXt-Tiny` (qui chutait à `cos=0.0217` en v1) passe à **`cos=0.7827` / Top-1 `11/16` / Top-5 `16/16`** sur silicium grâce à `layer_norm_decomposition(..., uniform_precision)` + `ew_add_fusing=disabled` + `negative_exponent(rank=0)` + `optimization_level=1`. Quant aux blocs Transformer à activations extrêmes (`+-249` sur Whisper Turbo blk 20), **QuaRot** restaure le cosine de `0.7463` à **`0.9903`** (`+0.244`, MAE divisée par 8.5x) sans aucun surcoût de latence (`46.76 ms`).
4. **GenAI Auto-Régressif (Contrainte 8 GB LPDDR4 + USB + Compilateur Fermé)** : Tous les HEF GenAI sont limités à **2 048 tokens**. En qualité/JSON strict, `Qwen3-4B` atteint **100%** (mais à `~2.1–2.4 tok/s`), tandis que `Qwen2.5-1.5B` / `Qwen3-1.7B` offrent un compromis réactif (`~4.9 tok/s` mesuré, `unlock_qwen3_think.json`). En VLM, `Qwen3-VL-4B` est exact sur OCR/graphiques mais consomme **6 523.9 MB**, interdisant tout autre gros modèle concurrent sur les 8 GB du module.
