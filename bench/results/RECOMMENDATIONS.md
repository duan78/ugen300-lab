# Recommandations automatiques par usage (générées depuis `bench/results/*.json`)

Modèles vision/NLP/audio mesurés sur l'UGen300 : **134**. Latence = synchrone (1 image, entrées UINT8 du bench), débit = lot de 8 ; `async` = meilleur débit en pipeline asynchrone profond quand mesuré (`async_pipeline.json`). **Précision HW** = précision publiée par Hailo pour le .hef quantifié (docs Zoo v5.5.0, `zoo_catalog_hailo10h_metrics.json`). Front de Pareto = aucun modèle à la fois plus rapide **et** plus précis (même métrique/jeu de données). **USB/PCIe** = notre FPS synchrone USB ÷ FPS batch 1 publié par Hailo (PCIe Gen3 x4). Régénérer : `python bench/recommend.py`.

## Classification (22 mesurés)

- **Le plus rapide** : `squeezenet_v1.1` — 1.83 ms (224x224x3, 1.6 Mo)
- **Meilleur débit** : `squeezenet_v1.1` — 1687.0 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `squeezenet_v1.1` | Accuracy (top1) (Imagenet) | 59.3 | 1.83 | 1365.6 | 1687.0 | 0.19 | `224x224x3` |
| `mobilenet_v2_1.0` | Accuracy (top1) (Imagenet) | 71.0 | 2.74 | 1190.0 | 1552.7 | 0.14 | `224x224x3` |
| `hardnet39ds` | Accuracy (top1) (Imagenet) | 73.0 | 2.88 | 525.6 | - | 0.62 | `224x224x3` |
| `regnetx_800mf` | Accuracy (top1) (Imagenet) | 74.9 | 3.18 | 1022.0 | - | 0.11 | `224x224x3` |
| `regnetx_1.6gf` | Accuracy (top1) (Imagenet) | 76.7 | 3.68 | 1089.5 | - | 0.10 | `224x224x3` |
| `repghost_2_0x` | Accuracy (top1) (Imagenet) | 76.9 | 6.07 | 203.6 | - | 0.79 | `224x224x3` |
| `efficientnet_lite4` | Accuracy (top1) (Imagenet) | 80.1 | 8.97 | 133.7 | - | 0.81 | `300x300x3` |
| `vit_small` | Accuracy (top1) (Imagenet) | 80.5 | 10.41 | 113.1 | - | 0.83 | `224x224x3` |
| `vit_base` | Accuracy (top1) (Imagenet) | 83.5 | 17.42 | 61.1 | - | 0.93 | `224x224x3` |

## Détection d'objets (26 mesurés)

- **Le plus rapide** : `yolox_tiny` — 7.65 ms (416x416x3, 8.9 Mo)
- **Meilleur débit** : `yolox_tiny` — 397.0 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolox_tiny` | mAP (Coco) | 31.4 | 7.65 | 322.1 | 397.0 | 0.33 | `416x416x3` |
| `nanodet_repvgg_a12` | mAP (Coco) | 32.6 | 10.81 | 257.7 | 334.2 | 0.27 | `640x640x3` |
| `yolov7_tiny` | mAP (Coco) | 36.3 | 12.57 | 189.5 | - | 0.28 | `640x640x3` |
| `yolox_s_leaky` | mAP (Coco) | 37.2 | 14.25 | 163.5 | - | 0.35 | `640x640x3` |
| `yolov10s` | mAP (Coco) | 45.1 | 15.88 | 128.6 | - | 0.42 | `640x640x3` |
| `yolov11s` | mAP (Coco) | 45.4 | 20.27 | 115.9 | - | 0.35 | `640x640x3` |
| `yolov8m` | mAP (Coco) | 49.3 | 25.71 | 69.9 | - | 0.51 | `640x640x3` |
| `yolov11m` | mAP (Coco) | 50.0 | 27.16 | 63.5 | - | 0.52 | `640x640x3` |
| `yolov9c` | mAP (Coco) | 51.5 | 28.16 | 49.7 | - | 0.67 | `640x640x3` |
| `yolov11l` | mAP (Coco) | 52.2 | 32.66 | 41.0 | - | 0.71 | `640x640x3` |

## Détection zero-shot (2 mesurés)

- **Le plus rapide** : `yolo_world_v2s` — 34.61 ms (640x640x3, 27.0 Mo)
- **Meilleur débit** : `yolo_world_v2s` — 40.6 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolo_world_v2s` | mAP (Coco) | 34.9 | 34.61 | 40.6 | - | 0.68 | `640x640x3` |
| `yolo_world_v2m` | mAP (Coco) | 38.4 | 63.72 | 21.5 | - | 0.69 | `640x640x3` |

## Segmentation d'instances (8 mesurés)

- **Le plus rapide** : `yolov5n_seg_hpp` — 27.93 ms (640x640x3, 3.36 Mo)
- **Meilleur débit** : `yolo26n_seg` — 43.1 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolov5n_seg_hpp` | mAP-segmentation (Coco) | 19.8 | 27.93 | 0 | - | 0.46 | `640x640x3` |
| `yolov11s_seg` | mAP-segmentation (Coco) | 37.2 | 44.32 | 40.9 | - | 0.19 | `640x640x3` |
| `yolo26s_seg` | mAP-segmentation (Coco) | 37.5 | 52.78 | 40.5 | - | 0.21 | `640x640x3` |
| `yolo26m_seg` | mAP-segmentation (Coco) | 41.1 | 63.69 | 32.2 | - | 0.40 | `640x640x3` |

## Segmentation sémantique (9 mesurés)

- **Le plus rapide** : `yolo26n_sem` — 60.15 ms (1024x2048x3, 3.8 Mo)
- **Meilleur débit** : `yolo26n_sem` — 48.5 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolo26n_sem` | mIoU (Cityscapes) | 76.0 | 60.15 | 38.8 | 48.5 | 0.16 | `1024x2048x3` |
| `yolo26s_sem` | mIoU (Cityscapes) | 79.6 | 67.78 | 35.8 | - | 0.26 | `1024x2048x3` |

## Boîtes orientées (OBB) (2 mesurés)

- **Le plus rapide** : `yolov11n_obb` — 53.68 ms (1024x1024x3, 5.9 Mo)
- **Meilleur débit** : `yolov11n_obb` — 42.9 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `yolov11n_obb` | mAP (Dotav1) | 48.2 | 53.68 | 42.9 | - | 0.11 | `1024x1024x3` |
| `yolov11s_obb` | mAP (Dotav1) | 52.2 | 59.85 | 41.5 | - | 0.21 | `1024x1024x3` |

## Visage (détection) (5 mesurés)

- **Le plus rapide** : `lightface_slim` — 5.05 ms (240x320x3, 0.8 Mo)
- **Meilleur débit** : `lightface_slim` — 544.4 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `lightface_slim` | mAP (Widerface) | 39.3 | 5.05 | 456.4 | 544.4 | 0.25 | `240x320x3` |
| `scrfd_500m` | mAP (Widerface) | 68.5 | 16.58 | 157.1 | - | 0.11 | `640x640x3` |
| `scrfd_2.5g` | mAP (Widerface) | 76.5 | 16.95 | 149.9 | - | 0.12 | `640x640x3` |
| `scrfd_10g` | mAP (Widerface) | 82.0 | 21.92 | 140.8 | - | 0.16 | `640x640x3` |

## Visage (reconnaissance/attributs/landmarks) (5 mesurés)

- **Le plus rapide** : `arcface_mobilefacenet` — 2.22 ms (112x112x3, 2.7 Mo)
- **Meilleur débit** : `arcface_mobilefacenet` — 1573.5 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `arcface_mobilefacenet` | lfw verification accuracy (Lfw) | 99.4 | 2.22 | 1573.5 | - | 0.13 | `112x112x3` |
| `arcface_r50` | lfw verification accuracy (Lfw) | 99.7 | 5.81 | 195.1 | - | 0.86 | `112x112x3` |

## Personne (Re-ID / attributs) (3 mesurés)

- **Le plus rapide** : `repvgg_a0_person_reid_512` — 1.85 ms (256x128x3, 4.7 Mo)
- **Meilleur débit** : `repvgg_a0_person_reid_512` — 1858.6 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `repvgg_a0_person_reid_512` | rank1 (Market1501) | 89.3 | 1.85 | 1523.9 | 1858.6 | 0.17 | `256x128x3` |
| `osnet_x1_0` | rank1 (Market1501) | 93.5 | 4.4 | 286.5 | - | 0.78 | `256x128x3` |

## Pose / main (5 mesurés)

- **Le plus rapide** : `hand_landmark_lite` — 4.85 ms (224x224x3, 1.3 Mo)
- **Meilleur débit** : `hand_landmark_lite` — 778.3 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `vit_pose_small` | AP (Coco) | 73.0 | 17.0 | 68.7 | - | 0.84 | `256x192x3` |

## Suivi (3 mesurés)

- **Le plus rapide** : `stark_lightning_repvgg_a0` — 4.68 ms (320x320x3, 6.0 Mo)
- **Meilleur débit** : `stark_lightning_repvgg_a0` — 349.9 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `bytetrack_tiny_mot17` | MOTA (Mot16) | 75.8 | 20.11 | 116.0 | - | 0.25 | `608x1088x3` |
| `bytetrack_s_mot17` | MOTA (Mot16) | 78.1 | 22.5 | 106.8 | - | 0.33 | `608x1088x3` |

## Profondeur (4 mesurés)

- **Le plus rapide** : `fast_depth` — 4.44 ms (224x224x3, 2.0 Mo)
- **Meilleur débit** : `fast_depth` — 1048.1 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `fast_depth` | RMSE (Nyu) | 0.61 | 4.44 | 778.9 | 1048.1 | 0.10 | `224x224x3` |
| `scdepthv3` | RMSE (Nyu) | 0.48 | 8.27 | 447.7 | - | 0.16 | `256x320x3` |

## Restauration d'image (10 mesurés)

- **Le plus rapide** : `espcn_x4` — 4.82 ms (78x120x1, 0.1 Mo)
- **Meilleur débit** : `espcn_x2` — 410.4 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `spanf_x4` | PSNR (Div2K) | 29.5 | 342.05 | 0.8 | - | 0.04 | `512x512x3` |
| `span_x4` | PSNR (Div2K) | 30.0 | 361.86 | 0.8 | - | 0.11 | `512x512x3` |
| `span_x2` | PSNR (Div2K) | 34.7 | 596.57 | 0.8 | - | 0.55 | `1024x1024x3` |

## OCR (8 mesurés)

- **Le plus rapide** : `paddle_ocr_v6_tiny_recognition` — 9.27 ms (48x320x3, 1.4 Mo)
- **Meilleur débit** : `paddle_ocr_v6_tiny_recognition` — 264.1 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `paddle_ocr_v6_tiny_detection` | metric (Icdar15 Detection) | 3.94 | 27.84 | 71.3 | - | 0.43 | `544x960x3` |
| `paddle_ocr_v6_small_detection` | metric (Icdar15 Detection) | 6.01 | 35.96 | 45.5 | - | 0.55 | `544x960x3` |
| `paddle_ocr_v6_medium_detection` | metric (Icdar15 Detection) | 7.4 | 68.82 | 18.3 | - | 0.76 | `544x960x3` |

## Vision-texte (CLIP/SigLIP) (15 mesurés)

- **Le plus rapide** : `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` — 3.82 ms (1x77x256, 7.8 Mo)
- **Meilleur débit** : `tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder` — 377.4 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder` | Accuracy (top1) (Cifar100) | 41.0 | 7.2 | 161.4 | - | 0.85 | `224x224x3` |
| `tinyclip_vit_39m_16_text_19m_yfcc15m_image_encoder` | Accuracy (top1) (Cifar100) | 65.4 | 12.29 | 89.1 | - | 0.90 | `224x224x3` |
| `siglip2_b_32_256_image_encoder` | Accuracy (top1) (Cifar100) | 70.4 | 16.67 | 64.2 | - | 0.93 | `256x256x3` |
| `siglip_b_16_image_encoder` | Accuracy (top1) (Cifar100) | 71.6 | 31.69 | 32.9 | - | 0.96 | `224x224x3` |

## NLP / embeddings (2 mesurés)

- **Le plus rapide** : `all_minilm_l6_v2_v2a` — 6.11 ms (1x128x128, 12.3 Mo)
- **Meilleur débit** : `all_minilm_l6_v2_v2a` — 234.5 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `all_minilm_l6_v2_v2a` | Retrieval@10 (Mteb) | 95.1 | 6.11 | 234.5 | - | 0.66 | `1x128x128` |

## Audio / vidéo (2 mesurés)

- **Le plus rapide** : `yamnet` — 1.36 ms (96x64x1, 3.6 Mo)
- **Meilleur débit** : `yamnet` — 2121.2 img/s

| Pareto (latence ↔ précision HW) | Métrique | Précision HW | Latence (ms) | Lot 8 (img/s) | Async (img/s) | USB/PCIe b1 | Entrée |
|---|---|---:|---:|---:|---:|---:|---|
| `r3d_18` | Accuracy (top1) (Kinetics400) | 49.1 | 21.21 | 53.7 | - | 0.86 | `112x112x48` |

## Pénalité USB vs PCIe (référence Hailo)

Sur **131** modèles du Zoo : FPS synchrone USB / FPS PCIe batch 1 publié = médiane **0.40**, min 0.04 (`paddle_ocr_v6_tiny_recognition`), max 1.00 (`clip_vit_l_14_336_image_encoder`). Les modèles à petite entrée et calcul court sont les plus pénalisés (latence fixe USB par appel) ; l'async/batch récupère l'essentiel du débit.

Lot de 8 USB / lot de 8 PCIe : médiane **0.41** sur 127 modèles.
