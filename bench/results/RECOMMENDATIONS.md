# Recommandations automatiques par usage (générées depuis `bench/results/*.json`)

Modèles vision/NLP/audio mesurés sur l'UGen300 : **250**. Latence = synchrone (1 image, entrées UINT8 du bench), débit = lot de 8 ; `async` = meilleur débit en pipeline asynchrone profond quand mesuré (`async_pipeline.json`). **Précision HW** = précision publiée par Hailo pour le .hef quantifié (docs Zoo v5.5.0, `zoo_catalog_hailo10h_metrics.json`). Front de Pareto = aucun modèle à la fois plus rapide **et** plus précis (même métrique/jeu de données). **USB/PCIe** = notre FPS synchrone USB ÷ FPS batch 1 publié par Hailo (PCIe Gen3 x4). Régénérer : `python bench/recommend.py`.

## Classification (53 mesurés)

- **Le plus rapide** : `squeezenet_v1.1` — 1.83 ms (224x224x3, 1.6 Mo)
- **Meilleur débit** : `squeezenet_v1.1` — 1702.6 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `squeezenet_v1.1` | Accuracy (top1) (Imagenet) | 59.3 | 1.83 | 1365.6 | 1702.6 | 0.19 | `224x224x3` |
| `mobilenet_v1` | Accuracy (top1) (Imagenet) | 70.4 | 2.39 | 1241.1 | - | 0.16 | `224x224x3` |
| `resnet_v1_18` | Accuracy (top1) (Imagenet) | 70.8 | 2.57 | 1211.1 | - | 0.14 | `224x224x3` |
| `mobilenet_v2_1.0` | Accuracy (top1) (Imagenet) | 71.0 | 2.74 | 1190.0 | 1564.4 | 0.14 | `224x224x3` |
| `hardnet39ds` | Accuracy (top1) (Imagenet) | 73.0 | 2.88 | 525.6 | - | 0.62 | `224x224x3` |
| `regnetx_800mf` | Accuracy (top1) (Imagenet) | 74.9 | 3.18 | 1022.0 | - | 0.11 | `224x224x3` |
| `regnetx_1.6gf` | Accuracy (top1) (Imagenet) | 76.7 | 3.68 | 1089.5 | - | 0.10 | `224x224x3` |
| `resnext50_32x4d` | Accuracy (top1) (Imagenet) | 78.4 | 5.25 | 243.1 | - | 0.76 | `224x224x3` |
| `levit256` | Accuracy (top1) (Imagenet) | 79.2 | 6.87 | 174.8 | - | 0.80 | `224x224x3` |
| `efficientnet_lite4` | Accuracy (top1) (Imagenet) | 80.1 | 8.97 | 133.7 | - | 0.81 | `300x300x3` |
| `vit_small` | Accuracy (top1) (Imagenet) | 80.5 | 10.41 | 113.1 | - | 0.83 | `224x224x3` |
| `nextvit_small` | Accuracy (top1) (Imagenet) | 82.5 | 11.45 | 99.1 | - | 0.87 | `224x224x3` |
| `vit_base` | Accuracy (top1) (Imagenet) | 83.5 | 17.42 | 61.1 | - | 0.93 | `224x224x3` |

## Détection d'objets (63 mesurés)

- **Le plus rapide** : `yolox_tiny` — 7.65 ms (416x416x3, 8.9 Mo)
- **Meilleur débit** : `yolox_tiny` — 397.9 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolox_tiny` | mAP (Coco) | 31.4 | 7.65 | 322.1 | 397.9 | 0.33 | `416x416x3` |
| `yolov5xs_wo_spp` | mAP (Coco) | 32.1 | 9.1 | 283.3 | - | 0.30 | `512x512x3` |
| `nanodet_repvgg_a12` | mAP (Coco) | 32.6 | 10.81 | 257.7 | 331.5 | 0.27 | `640x640x3` |
| `yolov7_tiny` | mAP (Coco) | 36.3 | 12.57 | 189.5 | - | 0.28 | `640x640x3` |
| `yolov5m_wo_spp` | mAP (Coco) | 41.4 | 13.54 | 112.6 | - | 0.61 | `640x640x3` |
| `yolov5m_6.1` | mAP (Coco) | 43.4 | 14.52 | 111.5 | - | 0.58 | `640x640x3` |
| `yolov10s` | mAP (Coco) | 45.1 | 15.88 | 128.6 | - | 0.42 | `640x640x3` |
| `yolov11s` | mAP (Coco) | 45.4 | 20.27 | 115.9 | - | 0.35 | `640x640x3` |
| `yolov7` | mAP (Coco) | 48.8 | 20.92 | 61.1 | - | 0.75 | `640x640x3` |
| `yolov8m` | mAP (Coco) | 49.3 | 25.51 | 69.5 | - | 0.51 | `640x640x3` |
| `yolov11m` | mAP (Coco) | 50.0 | 26.95 | 63.3 | - | 0.53 | `640x640x3` |
| `yolov9c` | mAP (Coco) | 51.5 | 28.16 | 49.7 | - | 0.67 | `640x640x3` |
| `yolov11l` | mAP (Coco) | 52.2 | 32.66 | 41.0 | - | 0.71 | `640x640x3` |
| `yolov11x` | mAP (Coco) | 53.0 | 44.23 | 27.6 | - | 0.80 | `640x640x3` |
| `yolov7e6` | mAP (Coco) | 53.1 | 75.19 | 16.0 | - | 0.81 | `1280x1280x3` |

## Détection zero-shot (2 mesurés)

- **Le plus rapide** : `yolo_world_v2s` — 34.4 ms (640x640x3, 27.0 Mo)
- **Meilleur débit** : `yolo_world_v2s` — 39.9 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolo_world_v2s` | mAP (Coco) | 34.9 | 34.4 | 39.9 | - | 0.68 | `640x640x3` |
| `yolo_world_v2m` | mAP (Coco) | 38.4 | 63.72 | 21.5 | - | 0.69 | `640x640x3` |

## Segmentation d'instances (20 mesurés)

- **Le plus rapide** : `yolov5n_seg_hpp` — 27.93 ms (640x640x3, 3.36 Mo)
- **Meilleur débit** : `yolo26n_seg` — 43.1 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolov5n_seg_hpp` | mAP-segmentation (Coco) | 19.8 | 27.93 | 0 | - | 0.46 | `640x640x3` |
| `yolov11s_seg` | mAP-segmentation (Coco) | 37.2 | 44.32 | 40.9 | - | 0.19 | `640x640x3` |
| `yolov8m_seg` | mAP-segmentation (Coco) | 40.2 | 49.41 | 36.6 | - | 0.30 | `640x640x3` |
| `yolov11m_seg` | mAP-segmentation (Coco) | 41.0 | 54.28 | 37.9 | - | 0.36 | `640x640x3` |
| `yolo26m_seg` | mAP-segmentation (Coco) | 41.1 | 63.69 | 32.2 | - | 0.40 | `640x640x3` |
| `yolo26l_seg` | mAP-segmentation (Coco) | 43.1 | 63.73 | 32.5 | - | 0.40 | `640x640x3` |

## Segmentation sémantique (21 mesurés)

- **Le plus rapide** : `unet_mobilenet_v2` — 11.33 ms (256x256x3, 8.9 Mo)
- **Meilleur débit** : `deeplab_v3_mobilenet_v2_wo_dilation` — 226.4 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolo26n_sem` | mIoU (Cityscapes) | 76.0 | 60.15 | 38.8 | - | 0.16 | `1024x2048x3` |
| `yolo26s_sem` | mIoU (Cityscapes) | 79.6 | 67.78 | 35.8 | - | 0.26 | `1024x2048x3` |
| `yolo26m_sem` | mIoU (Cityscapes) | 81.0 | 78.96 | 19.0 | - | 0.61 | `1024x2048x3` |
| `yolo26l_sem` | mIoU (Cityscapes) | 81.7 | 104.39 | 13.0 | - | 0.70 | `1024x2048x3` |

## Boîtes orientées (OBB) (4 mesurés)

- **Le plus rapide** : `yolov11n_obb` — 53.68 ms (1024x1024x3, 5.9 Mo)
- **Meilleur débit** : `yolov11n_obb` — 42.9 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolov11n_obb` | mAP (Dotav1) | 48.2 | 53.68 | 42.9 | - | 0.11 | `1024x1024x3` |
| `yolov11s_obb` | mAP (Dotav1) | 52.2 | 59.85 | 41.5 | - | 0.21 | `1024x1024x3` |
| `yolov11m_obb` | mAP (Dotav1) | 54.1 | 63.81 | 29.4 | - | 0.46 | `1024x1024x3` |
| `yolov11x_obb` | mAP (Dotav1) | 55.7 | 116.63 | 10.9 | - | 0.76 | `1024x1024x3` |

## Visage (détection) (7 mesurés)

- **Le plus rapide** : `lightface_slim` — 5.05 ms (240x320x3, 0.8 Mo)
- **Meilleur débit** : `lightface_slim` — 528.4 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `lightface_slim` | mAP (Widerface) | 39.3 | 5.05 | 456.4 | 528.4 | 0.25 | `240x320x3` |
| `scrfd_2.5g_384_640` | mAP (Widerface) | 69.6 | 9.49 | 266.9 | - | 0.17 | `384x640x3` |
| `scrfd_10g_384_640` | mAP (Widerface) | 76.4 | 13.22 | 233.7 | - | 0.16 | `384x640x3` |
| `scrfd_2.5g` | mAP (Widerface) | 76.5 | 16.95 | 149.9 | - | 0.12 | `640x640x3` |
| `scrfd_10g` | mAP (Widerface) | 82.0 | 22.54 | 129.7 | - | 0.15 | `640x640x3` |

## Visage (reconnaissance/attributs/landmarks) (6 mesurés)

- **Le plus rapide** : `tddfa_mobilenet_v1` — 1.6 ms (120x120x3, 2.8 Mo)
- **Meilleur débit** : `tddfa_mobilenet_v1` — 1789.2 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `arcface_mobilefacenet` | lfw verification accuracy (Lfw) | 99.4 | 2.15 | 1540.7 | - | 0.14 | `112x112x3` |
| `arcface_r50` | lfw verification accuracy (Lfw) | 99.7 | 5.81 | 195.1 | - | 0.86 | `112x112x3` |

## Personne (Re-ID / attributs) (3 mesurés)

- **Le plus rapide** : `repvgg_a0_person_reid_512` — 1.85 ms (256x128x3, 4.7 Mo)
- **Meilleur débit** : `repvgg_a0_person_reid_512` — 1851.2 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `repvgg_a0_person_reid_512` | rank1 (Market1501) | 89.3 | 1.85 | 1523.9 | 1851.2 | 0.17 | `256x128x3` |
| `osnet_x1_0` | rank1 (Market1501) | 93.5 | 4.4 | 286.5 | - | 0.78 | `256x128x3` |

## Pose / main (7 mesurés)

- **Le plus rapide** : `hand_landmark_lite` — 4.85 ms (224x224x3, 1.3 Mo)
- **Meilleur débit** : `hand_landmark_lite` — 717.8 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `mspn_regnetx_800mf` | AP (Coco) | 69.8 | 5.43 | 650.2 | - | 0.09 | `256x192x3` |
| `vit_pose_small_bn` | AP (Coco) | 71.0 | 11.65 | 107.8 | - | 0.77 | `256x192x3` |
| `vit_pose_small` | AP (Coco) | 73.0 | 17.0 | 68.7 | - | 0.84 | `256x192x3` |

## Suivi (3 mesurés)

- **Le plus rapide** : `stark_lightning_repvgg_a0` — 4.68 ms (320x320x3, 6.0 Mo)
- **Meilleur débit** : `stark_lightning_repvgg_a0` — 349.9 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `bytetrack_tiny_mot17` | MOTA (Mot16) | 75.8 | 20.11 | 116.0 | - | 0.25 | `608x1088x3` |
| `bytetrack_s_mot17` | MOTA (Mot16) | 78.1 | 22.5 | 106.8 | - | 0.33 | `608x1088x3` |

## Profondeur (5 mesurés)

- **Le plus rapide** : `fast_depth` — 4.44 ms (224x224x3, 2.0 Mo)
- **Meilleur débit** : `fast_depth` — 778.9 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `depth_anything_v2_vits` | AbsRel (Zero Shot Depth Estimation) | 0.18 | 16.97 | 67.4 | - | 0.85 | `224x224x3` |
| `depth_anything_vits` | AbsRel (Zero Shot Depth Estimation) | 0.16 | 18.12 | 63.3 | - | 0.86 | `224x224x3` |

## Restauration d'image (11 mesurés)

- **Le plus rapide** : `espcn_x4` — 4.82 ms (78x120x1, 0.1 Mo)
- **Meilleur débit** : `espcn_x3` — 411.7 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `spanf_x4` | PSNR (Div2K) | 29.5 | 353.25 | 0.8 | - | 0.04 | `512x512x3` |
| `span_x4` | PSNR (Div2K) | 30.0 | 361.86 | 0.8 | - | 0.11 | `512x512x3` |
| `span_x2` | PSNR (Div2K) | 34.7 | 596.57 | 0.8 | - | 0.55 | `1024x1024x3` |

## OCR (8 mesurés)

- **Le plus rapide** : `paddle_ocr_v6_tiny_recognition` — 9.27 ms (48x320x3, 1.4 Mo)
- **Meilleur débit** : `paddle_ocr_v6_tiny_recognition` — 258.6 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `paddle_ocr_v6_tiny_recognition` | metric (Icdar15 Recognition) | 57.6 | 9.27 | 217.0 | 258.6 | 0.04 | `48x320x3` |
| `paddle_ocr_v6_small_recognition` | metric (Icdar15 Recognition) | 77.1 | 22.81 | 72.1 | - | 0.23 | `48x320x3` |
| `paddle_ocr_v6_medium_recognition` | metric (Icdar15 Recognition) | 81.5 | 33.35 | 54.8 | - | 0.48 | `48x320x3` |

## Vision-texte (CLIP/SigLIP) (28 mesurés)

- **Le plus rapide** : `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` — 3.82 ms (1x77x256, 7.8 Mo)
- **Meilleur débit** : `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` — 377.4 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` | Retrieval@10 (Text Image Retrieval) | 83.9 | 3.82 | 377.4 | - | 0.65 | `1x77x256` |
| `tinyclip_vit_40m_32_text_19m_laion400m_text_encoder` | Retrieval@10 (Text Image Retrieval) | 90.3 | 12.25 | 95.8 | - | 0.83 | `1x77x512` |
| `tinyclip_vit_39m_16_text_19m_yfcc15m_text_encoder` | Retrieval@10 (Text Image Retrieval) | 94.1 | 12.81 | 90.4 | - | 0.85 | `1x77x512` |
| `siglip2_b_16_text_encoder` | Retrieval@10 (Text Image Retrieval) | 97.1 | 29.43 | 35.4 | - | 0.95 | `1x64x768` |

## NLP / embeddings (3 mesurés)

- **Le plus rapide** : `all_minilm_l6_v2` — 6.18 ms (1x128x128, 12.3 Mo)
- **Meilleur débit** : `all_minilm_l6_v2_v2a` — 233.4 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `all_minilm_l6_v2` | Retrieval@10 (Mteb) | 61.9 | 6.18 | 230.7 | - | 0.65 | `1x128x128` |
| `all_minilm_l6_v2_v2a` | Retrieval@10 (Mteb) | 95.1 | 6.26 | 233.4 | - | 0.64 | `1x128x128` |

## Audio / vidéo (2 mesurés)

- **Le plus rapide** : `yamnet` — 1.36 ms (96x64x1, 3.6 Mo)
- **Meilleur débit** : `yamnet` — 2121.2 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `r3d_18` | Accuracy (top1) (Kinetics400) | 49.1 | 21.21 | 53.7 | - | 0.86 | `112x112x48` |

## Pénalité USB vs PCIe (référence Hailo)

Sur **246** modèles du Zoo : FPS synchrone USB / FPS PCIe batch 1 publié = médiane **0.42**, min 0.04 (`paddle_ocr_v6_tiny_recognition`), max 1.00 (`clip_vit_l_14_336_image_encoder`). Les modèles à petite entrée et calcul court sont les plus pénalisés (latence fixe USB par appel) ; l'async/batch récupère l'essentiel du débit.

Lot de 8 USB / lot de 8 PCIe : médiane **0.42** sur 240 modèles.
