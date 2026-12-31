# Benchmark ASUS UGen300 USB (Hailo-10H)

- Machine : None - None - None Go RAM
- Système : Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2, Python 3.12.3, HailoRT 5.5.0
- HailoRT Python : 5.5.0

## Vision (détection, pose, OCR, restauration)

| Modèle | Taille Mo | Entrée | Latence moy. ms | p95 ms | img/s | img/s (lot de 8) | Chargement s |
|---|---|---|---|---|---|---|---|
| all_minilm_l6_v2 | 12.3 | 1x128x128 | 6.21 | 6.76 | 161.1 | 232.4 | 0.39 |
| all_minilm_l6_v2_v2a | 12.3 | 1x128x128 | 6.30 | 6.92 | 158.8 | 233.7 | 3.49 |
| arcface_mobilefacenet | 2.7 | 112x112x3 | 2.14 | 2.22 | 467.0 | 1665.0 | 0.12 |
| arcface_r50 | 25.3 | 112x112x3 | 5.75 | 5.85 | 173.9 | 195.6 | 0.28 |
| bert_base_uncased | 89.9 | 1x512x768 | 402.26 | 405.55 | 2.5 | 0.8 | 0.64 |
| bisenetv2 | 6.9 | 1024x2048x3 | 75.21 | 76.55 | 13.3 | 28.3 | 0.25 |
| bytetrack_s_mot17 | 14.8 | 608x1088x3 | 22.22 | 22.74 | 45.0 | 106.5 | 0.31 |
| bytetrack_tiny_mot17 | 9.9 | 608x1088x3 | 19.80 | 20.21 | 50.5 | 109.5 | 0.25 |
| cabinet_mnv3l_uavid | 15.0 | 576x1024x3 | 37.82 | 38.49 | 26.4 | 31.6 | 0.27 |
| cas_vit_m | 16.7 | 384x384x3 | 15.92 | 16.36 | 62.8 | 77.7 | 0.27 |
| cas_vit_s | 11.1 | 384x384x3 | 12.95 | 13.32 | 77.2 | 101.3 | 0.21 |
| cas_vit_t | 25.6 | 384x384x3 | 17.65 | 18.01 | 56.7 | 62.5 | 0.27 |
| centernet_resnet_v1_18_postprocess | 10.1 | 512x512x3 | 48.29 | 49.16 | 20.7 | 36.3 | 0.19 |
| centernet_resnet_v1_50_postprocess | 26.4 | 512x512x3 | 42.48 | 43.13 | 23.5 | 45.8 | 0.40 |
| centerpose_regnetx_800mf | 14.6 | 512x512x3 | 32.64 | 33.38 | 30.6 | 67.9 | 0.47 |
| chibifire_efficientnet_lite0 | 4.7 | 224x224x3 | 4.07 | 4.17 | 245.4 | 908.7 | 0.30 |
| clip_resnet_50_image_encoder | 42.2 | 224x224x3 | 7.48 | 8.03 | 133.6 | 146.0 | 0.65 |
| clip_resnet_50_text_encoder | 79.9 | 1x77x512 | 23.06 | 23.65 | 43.4 | 46.9 | 0.57 |
| clip_resnet_50x4_image_encoder | 64.1 | 288x288x3 | 16.64 | 17.08 | 60.1 | 62.5 | 0.52 |
| clip_resnet_50x4_text_encoder | 119.3 | 1x77x640 | 27.43 | 28.06 | 36.5 | 39.3 | 0.80 |
| clip_vit_b_16_image_encoder | 79.8 | 224x224x3 | 18.07 | 18.47 | 55.3 | 58.2 | 0.62 |
| clip_vit_b_16_text_encoder | 80.7 | 1x77x512 | 22.76 | 23.23 | 43.9 | 47.3 | 0.58 |
| clip_vit_b_32_image_encoder | 88.2 | 224x224x3 | 13.44 | 13.98 | 74.4 | 78.9 | 0.64 |
| clip_vit_b_32_text_encoder | 80.1 | 1x77x512 | 22.37 | 22.93 | 44.7 | 48.5 | 0.62 |
| clip_vit_l_14_336_image_encoder | 290.5 | 336x336x3 | 153.23 | 153.63 | 6.5 | 6.6 | 1.78 |
| clip_vit_l_14_laion2B_image_encoder | 268.3 | 224x224x3 | 62.26 | 63.29 | 16.1 | 16.3 | 1.88 |
| clip_vit_l_14_laion2B_text_encoder | 155.4 | 1x77x768 | 34.50 | 35.19 | 29.0 | 30.9 | 1.12 |
| clip_vit_l_14_text_encoder | 168.0 | 1x77x768 | 36.25 | 36.73 | 27.6 | 29.4 | 1.13 |
| damoyolo_tinynasL20_T | 11.9 | 640x640x3 | 31.62 | 32.51 | 31.6 | 55.5 | 0.29 |
| damoyolo_tinynasL25_S | 19.9 | 640x640x3 | 37.36 | 38.54 | 26.8 | 58.4 | 0.52 |
| damoyolo_tinynasL35_M | 25.9 | 640x640x3 | 42.40 | 43.27 | 23.6 | 53.1 | 0.62 |
| davit_tiny | 61.6 | 224x224x3 | 49.69 | 50.10 | 20.1 | 20.8 | 0.82 |
| ddrnet_23_slim | 10.3 | 1024x2048x3 | 72.29 | 73.32 | 13.8 | 29.4 | 0.22 |
| deeplab_v3_mobilenet_v2 | 2.6 | 513x513x3 | 162.60 | 164.02 | 6.2 | 9.6 | 0.21 |
| deeplab_v3_mobilenet_v2_wo_dilation | 2.7 | 513x513x3 | 16.49 | 16.82 | 60.6 | 192.1 | 0.32 |
| deit_base | 83.0 | 224x224x3 | 20.50 | 20.90 | 48.8 | 50.6 | 0.69 |
| deit_small | 25.7 | 224x224x3 | 8.92 | 9.43 | 112.2 | 123.5 | 0.29 |
| deit_tiny | 10.6 | 224x224x3 | 8.75 | 9.05 | 114.3 | 134.9 | 0.18 |
| depth_anything_v2_vits | 24.3 | 224x224x3 | 16.98 | 17.53 | 58.9 | 67.3 | 0.28 |
| depth_anything_vits | 24.3 | 224x224x3 | 18.01 | 18.51 | 55.5 | 63.2 | 0.28 |
| detr_resnet_v1_18_bn | 42.0 | 800x800x3 | 36.60 | 37.06 | 27.3 | 38.7 | 0.35 |
| dinov2_vits14_lc | 24.3 | 224x224x3 | 13.54 | 14.07 | 73.8 | 79.9 | 0.33 |
| dncnn3 | 1.6 | 321x481x1 | 28.22 | 28.60 | 35.4 | 47.0 | 0.11 |
| dncnn_color_blind | 1.5 | 321x481x3 | 39.50 | 39.93 | 25.3 | 43.2 | 0.14 |
| efficientdet_lite0 | 6.5 | 320x320x3 | 55.62 | 56.06 | 18.0 | 20.8 | 0.17 |
| efficientdet_lite1 | 7.6 | 384x384x3 | 78.12 | 78.61 | 12.8 | 14.6 | 0.20 |
| efficientdet_lite2 | 10.0 | 448x448x3 | 105.06 | 105.45 | 9.5 | 10.7 | 0.22 |
| efficientnet_l | 15.2 | 300x300x3 | 9.32 | 9.52 | 107.3 | 122.7 | 0.12 |
| efficientnet_lite0 | 4.7 | 224x224x3 | 3.47 | 3.55 | 287.9 | 1077.2 | 0.15 |
| efficientnet_lite1 | 5.5 | 240x240x3 | 5.61 | 5.70 | 178.3 | 617.5 | 0.12 |
| efficientnet_lite2 | 7.4 | 260x260x3 | 6.02 | 6.12 | 166.0 | 197.5 | 0.18 |
| efficientnet_lite3 | 10.1 | 280x280x3 | 7.47 | 8.01 | 133.8 | 158.1 | 0.21 |
| efficientnet_lite4 | 14.6 | 300x300x3 | 8.74 | 9.06 | 114.4 | 133.7 | 0.21 |
| efficientnet_m | 7.4 | 240x240x3 | 9.19 | 9.63 | 108.8 | 363.6 | 0.16 |
| efficientnet_s | 5.4 | 224x224x3 | 5.78 | 6.27 | 172.8 | 595.1 | 0.12 |
| espcn_x2 | 0.4 | 156x240x1 | 5.52 | 5.98 | 181.2 | 342.8 | 0.10 |
| espcn_x3 | 0.2 | 104x160x1 | 5.38 | 5.79 | 186.0 | 346.4 | 0.12 |
| espcn_x4 | 0.1 | 78x120x1 | 5.35 | 5.89 | 187.0 | 375.5 | 0.14 |
| face_attr_resnet_v1_18 | 6.9 | 218x178x3 | 2.30 | 2.40 | 434.5 | 1287.0 | 0.16 |
| face_landmarks_lite | 1.9 | 192x192x3 | 2.12 | 2.23 | 471.6 | 843.8 | 0.13 |
| fast_depth | 2.0 | 224x224x3 | 4.18 | 4.65 | 239.2 | 701.6 | 0.13 |
| fast_sam_s | 14.2 | 640x640x3 | 68.68 | 69.63 | 14.6 | 29.2 | 0.22 |
| fastvit_sa12 | 11.3 | 224x224x3 | 4.60 | 4.70 | 217.5 | 265.5 | 0.51 |
| fcn8_resnet_v1_18 | 9.7 | 1024x1920x3 | 76.92 | 77.78 | 13.0 | 25.0 | 0.19 |
| hand_landmark_lite | 1.3 | 224x224x3 | 4.63 | 4.81 | 215.7 | 766.0 | 0.25 |
| hardnet39ds | 3.9 | 224x224x3 | 2.90 | 3.38 | 344.2 | 528.7 | 0.19 |
| hardnet68 | 17.4 | 224x224x3 | 5.59 | 6.14 | 178.9 | 212.3 | 0.22 |
| inception_v1 | 7.0 | 224x224x3 | 3.68 | 4.19 | 271.8 | 882.2 | 0.15 |
| levit128 | 13.7 | 224x224x3 | 6.27 | 6.83 | 159.6 | 205.6 | 0.18 |
| levit192 | 14.6 | 224x224x3 | 6.12 | 6.65 | 163.4 | 216.5 | 0.19 |
| levit256 | 22.1 | 224x224x3 | 6.57 | 7.04 | 152.1 | 177.1 | 0.25 |
| levit384 | 37.2 | 224x224x3 | 10.08 | 10.68 | 99.2 | 109.8 | 0.33 |
| lightface_slim | 0.8 | 240x320x3 | 4.87 | 5.44 | 205.1 | 472.5 | 0.13 |
| mivolo_d1 | 52.5 | 224x224x6 | 61.78 | 62.48 | 16.2 | 16.9 | 0.44 |
| mobilenet_v1 | 3.8 | 224x224x3 | 2.29 | 2.38 | 436.1 | 1263.8 | 0.17 |
| mobilenet_v2_1.0 | 4.0 | 224x224x3 | 2.65 | 2.77 | 376.6 | 1183.1 | 0.13 |
| mobilenet_v2_1.4 | 6.2 | 224x224x3 | 3.57 | 4.04 | 279.9 | 1048.0 | 0.14 |
| mobilenet_v3 | 5.0 | 224x224x3 | 3.30 | 3.80 | 303.1 | 1089.3 | 0.14 |
| mobilenetv4_conv_small | 3.5 | 256x256x3 | 2.74 | 3.13 | 364.2 | 1068.6 | 0.14 |
| mobilenetv4_conv_small_l1 | 3.6 | 256x256x3 | 2.69 | 2.81 | 371.5 | 1115.9 | 0.14 |
| mspn_regnetx_800mf | 5.8 | 256x192x3 | 5.55 | 6.01 | 180.3 | 617.5 | 0.15 |
| nanodet_repvgg | 5.2 | 416x416x3 | 7.96 | 8.58 | 125.6 | 348.7 | 0.21 |
| nanodet_repvgg_a12 | 4.6 | 640x640x3 | 10.69 | 11.20 | 93.5 | 251.2 | 0.15 |
| nanodet_repvgg_a1_640 | 7.9 | 640x640x3 | 15.68 | 16.40 | 63.8 | 167.5 | 0.20 |
| nextvit_base | 48.7 | 224x224x3 | 17.13 | 17.62 | 58.4 | 62.0 | 0.44 |
| nextvit_small | 32.8 | 224x224x3 | 11.07 | 11.61 | 90.3 | 99.2 | 0.30 |
| osnet_x1_0 | 3.9 | 256x128x3 | 4.28 | 4.81 | 233.8 | 291.0 | 0.16 |
| paddle_ocr_v5_mobile_detection | 5.2 | 544x960x3 | 66.16 | 66.57 | 15.1 | 20.9 | 0.16 |
| paddle_ocr_v5_mobile_recognition | 5.1 | 48x320x3 | 25.35 | 25.91 | 39.5 | 77.3 | 0.30 |
| paddle_ocr_v6_medium_detection | 13.3 | 544x960x3 | 69.44 | 70.21 | 14.4 | 18.0 | 0.18 |
| paddle_ocr_v6_medium_recognition | 20.3 | 48x320x3 | 33.62 | 34.13 | 29.7 | 51.7 | 0.32 |
| paddle_ocr_v6_small_detection | 3.8 | 544x960x3 | 36.52 | 37.15 | 27.4 | 43.7 | 0.30 |
| paddle_ocr_v6_small_recognition | 6.8 | 48x320x3 | 22.77 | 23.15 | 43.9 | 78.0 | 0.31 |
| paddle_ocr_v6_tiny_detection | 2.0 | 544x960x3 | 28.51 | 29.30 | 35.1 | 67.9 | 0.21 |
| paddle_ocr_v6_tiny_recognition | 1.4 | 48x320x3 | 9.85 | 10.31 | 101.5 | 185.7 | 0.21 |
| person_attr_resnet_v1_18 | 10.1 | 224x224x3 | 2.51 | 3.02 | 397.8 | 1174.6 | 0.19 |
| pidnet_l | 50.9 | 1024x2048x3 | 100.66 | 101.49 | 9.9 | 13.5 | 0.41 |
| pidnet_s | 13.5 | 1024x2048x3 | 70.73 | 71.65 | 14.1 | 33.2 | 0.25 |
| poolformer_s12 | 12.6 | 224x224x3 | 14.50 | 15.08 | 69.0 | 73.6 | 0.29 |
| pp_liteseg_b | 19.9 | 1024x2048x3 | 85.90 | 87.39 | 11.6 | 20.7 | 0.23 |
| pp_liteseg_t | 10.9 | 1024x2048x3 | 78.68 | 79.71 | 12.7 | 25.0 | 0.29 |
| r3d_18 | 29.9 | 112x112x48 | 20.67 | 21.19 | 48.4 | 53.7 | 0.36 |
| real_esrgan_x2 | 36.0 | 512x512x3 | 383.67 | 385.11 | 2.6 | 3.2 | 0.50 |
| regnetx_1.6gf | 7.7 | 224x224x3 | 3.25 | 3.35 | 308.0 | 1115.4 | 0.17 |
| regnetx_800mf | 6.1 | 224x224x3 | 3.09 | 3.57 | 323.5 | 1053.2 | 0.15 |
| repghost_1_0x | 5.4 | 224x224x3 | 3.93 | 4.42 | 254.6 | 333.2 | 0.15 |
| repghost_2_0x | 10.6 | 224x224x3 | 5.97 | 6.51 | 167.4 | 203.4 | 0.17 |
| repvgg_a0_person_reid_512 | 4.7 | 256x128x3 | 1.93 | 2.30 | 519.0 | 1445.7 | 0.13 |
| repvgg_a1 | 8.5 | 224x224x3 | 3.00 | 3.04 | 333.4 | 1133.0 | 0.16 |
| repvgg_a2 | 19.7 | 224x224x3 | 3.86 | 3.96 | 258.8 | 322.8 | 0.22 |
| resmlp12_relu | 16.0 | 224x224x3 | 9.27 | 9.76 | 107.9 | 128.8 | 0.22 |
| resnet_v1_18 | 8.4 | 224x224x3 | 2.56 | 3.03 | 391.3 | 1066.6 | 0.15 |
| resnet_v1_34 | 18.8 | 224x224x3 | 3.82 | 4.41 | 261.7 | 354.8 | 0.21 |
| resnet_v1_50 | 22.6 | 224x224x3 | 4.04 | 4.63 | 247.6 | 326.5 | 0.24 |
| resnext26_32x4d | 10.2 | 224x224x3 | 4.20 | 4.72 | 238.1 | 648.7 | 0.18 |
| resnext50_32x4d | 20.3 | 224x224x3 | 5.05 | 5.63 | 197.9 | 243.6 | 0.23 |
| retinaface_mobilenet_v1 | 5.1 | 736x1280x3 | 38.71 | 39.52 | 25.8 | 64.6 | 0.15 |
| scdepthv3 | 11.6 | 256x320x3 | 8.39 | 8.92 | 119.1 | 415.0 | 0.29 |
| scrfd_10g | 4.6 | 640x640x3 | 21.82 | 22.61 | 45.8 | 138.3 | 0.39 |
| scrfd_10g_384_640 | 4.6 | 384x640x3 | 13.65 | 14.26 | 73.2 | 205.3 | 0.14 |
| scrfd_2.5g | 1.5 | 640x640x3 | 16.85 | 17.43 | 59.4 | 138.0 | 0.20 |
| scrfd_2.5g_384_640 | 1.5 | 384x640x3 | 9.48 | 9.84 | 105.5 | 229.5 | 0.20 |
| scrfd_500m | 1.2 | 640x640x3 | 16.56 | 17.04 | 60.4 | 138.1 | 0.24 |
| segformer_b0_bn | 5.4 | 512x1024x3 | 71.66 | 72.32 | 14.0 | 16.5 | 0.27 |
| siglip2_b_16_text_encoder | 170.4 | 1x64x768 | 29.17 | 29.81 | 34.3 | 35.4 | 1.17 |
| siglip2_b_32_256_image_encoder | 102.7 | 256x256x3 | 16.28 | 16.83 | 61.4 | 64.2 | 0.81 |
| siglip2_b_32_256_text_encoder | 170.0 | 1x64x768 | 29.29 | 29.96 | 34.1 | 35.2 | 1.14 |
| siglip2_l_16_256_text_encoder | 625.7 | 1x64x1024 | 122.97 | 123.65 | 8.1 | 8.2 | 3.68 |
| siglip_b_16_image_encoder | 99.1 | 224x224x3 | 31.32 | 31.91 | 31.9 | 32.8 | 1.24 |
| siglip_b_16_text_encoder | 169.6 | 1x64x768 | 29.15 | 29.89 | 34.3 | 35.5 | 1.10 |
| siglip_l_16_256_image_encoder | 285.1 | 256x256x3 | 64.21 | 65.41 | 15.6 | 15.8 | 1.79 |
| siglip_l_16_256_text_encoder | 626.0 | 1x64x1024 | 122.88 | 123.42 | 8.1 | 8.2 | 3.76 |
| span_x2 | 4.6 | 1024x1024x3 | 601.63 | 604.62 | 1.7 | 0.8 | 0.68 |
| span_x4 | 3.4 | 512x512x3 | 374.29 | 377.33 | 2.7 | 0.8 | 0.43 |
| spanf_x4 | 0.6 | 512x512x3 | 352.14 | 354.93 | 2.8 | 0.8 | 0.16 |
| squeezenet_v1.1 | 1.6 | 224x224x3 | 1.87 | 2.24 | 534.0 | 1339.0 | 3.08 |
| ssd_mobilenet_v1 | 5.2 | 300x300x3 | 9.92 | 10.61 | 100.8 | 165.2 | 0.17 |
| ssd_mobilenet_v2 | 4.4 | 300x300x3 | 11.80 | 12.30 | 84.7 | 157.4 | 0.14 |
| stark_lightning_repvgg_a0 | 6.0 | 320x320x3 | 4.38 | 4.98 | 228.2 | 356.2 | 0.18 |
| stdc1 | 17.5 | 1024x1920x3 | 94.66 | 95.96 | 10.6 | 24.7 | 0.29 |
| stereonet | 9.2 | 368x1232x3 | 74.40 | 75.45 | 13.4 | 17.9 | 0.31 |
| swin_small | 60.6 | 224x224x3 | 38.16 | 38.65 | 26.2 | 27.0 | 0.72 |
| swin_tiny | 35.0 | 224x224x3 | 21.24 | 21.57 | 47.1 | 49.5 | 0.34 |
| tddfa_mobilenet_v1 | 2.8 | 120x120x3 | 1.69 | 2.04 | 590.3 | 1676.6 | 0.13 |
| tiny_yolov3 | 7.2 | 416x416x3 | 12.51 | 13.06 | 79.9 | 168.6 | 0.16 |
| tiny_yolov4 | 4.8 | 416x416x3 | 11.16 | 11.81 | 89.6 | 225.4 | 0.20 |
| tinyclip_vit_39m_16_text_19m_yfcc15m_image_encoder | 39.9 | 224x224x3 | 12.15 | 12.75 | 82.3 | 89.1 | 0.39 |
| tinyclip_vit_39m_16_text_19m_yfcc15m_text_encoder | 41.1 | 1x77x512 | 12.85 | 13.41 | 77.8 | 90.0 | 0.35 |
| tinyclip_vit_40m_32_text_19m_laion400m_image_encoder | 43.6 | 224x224x3 | 8.75 | 9.32 | 114.2 | 127.8 | 0.38 |
| tinyclip_vit_40m_32_text_19m_laion400m_text_encoder | 41.2 | 1x77x512 | 12.21 | 12.77 | 81.9 | 95.6 | 0.37 |
| tinyclip_vit_61m_32_text_29m_laion400m_image_encoder | 61.3 | 224x224x3 | 10.36 | 10.73 | 96.5 | 105.0 | 0.50 |
| tinyclip_vit_61m_32_text_29m_laion400m_text_encoder | 60.1 | 1x77x512 | 17.93 | 18.48 | 55.8 | 61.1 | 0.46 |
| tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder | 11.3 | 224x224x3 | 7.11 | 7.66 | 140.6 | 161.6 | 0.21 |
| tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder | 7.8 | 1x77x256 | 3.86 | 4.46 | 259.2 | 378.0 | 0.19 |
| unet_mobilenet_v2 | 8.9 | 256x256x3 | 11.90 | 12.26 | 84.0 | 206.0 | 0.22 |
| vit_base | 77.5 | 224x224x3 | 17.11 | 17.60 | 58.4 | 61.2 | 0.60 |
| vit_base_bn | 65.1 | 224x224x3 | 14.14 | 14.65 | 70.7 | 72.4 | 0.50 |
| vit_large | 278.6 | 224x224x3 | 53.06 | 53.49 | 18.8 | 19.1 | 1.70 |
| vit_pose_small | 25.8 | 256x192x3 | 17.00 | 17.72 | 58.8 | 68.1 | 0.27 |
| vit_pose_small_bn | 23.3 | 256x192x3 | 11.67 | 12.15 | 85.7 | 107.5 | 0.40 |
| vit_small | 25.3 | 224x224x3 | 10.18 | 10.72 | 98.3 | 113.5 | 0.29 |
| vit_small_bn | 22.9 | 224x224x3 | 6.74 | 7.12 | 148.4 | 170.1 | 0.26 |
| vit_tiny | 10.4 | 224x224x3 | 8.77 | 8.95 | 114.0 | 135.4 | 0.20 |
| vit_tiny_bn | 7.1 | 224x224x3 | 4.62 | 5.20 | 216.3 | 312.0 | 0.18 |
| wturbo_enc_b08_15 | 132.6 | 1x500x1280 | 106.78 | 107.03 | 9.4 | 10.8 | 0.88 |
| yamnet | 3.6 | 96x64x1 | 1.33 | 1.42 | 752.5 | 2143.8 | 0.14 |
| yolact_regnetx_1.6gf | 32.5 | 512x512x3 | 133.24 | 135.39 | 7.5 | 12.4 | 0.30 |
| yolact_regnetx_800mf | 36.4 | 512x512x3 | 131.07 | 133.91 | 7.6 | 12.6 | 0.87 |
| yolo26l_seg | 38.3 | 640x640x3 | 64.44 | 65.40 | 15.5 | 30.3 | 0.87 |
| yolo26l_sem | 26.6 | 1024x2048x3 | 104.99 | 105.96 | 9.5 | 12.8 | 0.62 |
| yolo26m | 22.7 | 640x640x3 | 36.32 | 36.98 | 27.5 | 48.6 | 0.26 |
| yolo26m_seg | 28.3 | 640x640x3 | 64.75 | 65.31 | 15.4 | 30.1 | 0.33 |
| yolo26m_sem | 20.9 | 1024x2048x3 | 79.83 | 81.09 | 12.5 | 18.8 | 0.58 |
| yolo26n | 5.1 | 640x640x3 | 28.90 | 29.54 | 34.6 | 63.5 | 0.36 |
| yolo26n_seg | 6.3 | 640x640x3 | 49.21 | 50.26 | 20.3 | 35.7 | 0.19 |
| yolo26n_sem | 3.8 | 1024x2048x3 | 60.95 | 61.96 | 16.4 | 35.7 | 0.21 |
| yolo26n_sem_aeroscapes | 3.9 | 576x1024x3 | 17.43 | 17.92 | 57.4 | 134.6 | 0.50 |
| yolo26n_sem_uavid | 3.9 | 576x1024x3 | 15.99 | 16.53 | 62.6 | 139.7 | 0.22 |
| yolo26s | 13.8 | 640x640x3 | 27.85 | 28.49 | 35.9 | 66.6 | 0.44 |
| yolo26s_768_448 | 12.8 | 448x768x3 | 22.72 | 23.21 | 44.0 | 92.1 | 0.25 |
| yolo26s_768_576 | 15.5 | 576x768x3 | 29.65 | 30.44 | 33.7 | 73.1 | 0.42 |
| yolo26s_seg | 18.3 | 640x640x3 | 53.32 | 54.31 | 18.8 | 36.7 | 0.43 |
| yolo26s_sem | 13.2 | 1024x2048x3 | 68.37 | 69.39 | 14.6 | 34.7 | 0.25 |
| yolo26s_sem_aeroscapes | 11.3 | 576x1024x3 | 20.97 | 21.38 | 47.7 | 114.2 | 0.39 |
| yolo26s_sem_uavid | 11.3 | 576x1024x3 | 19.60 | 20.08 | 51.0 | 115.5 | 0.29 |
| yolo_world_v2m | 47.3 | 640x640x3 | 64.05 | 64.65 | 15.6 | 21.4 | 0.46 |
| yolo_world_v2s | 27.0 | 640x640x3 | 34.30 | 34.84 | 29.2 | 40.2 | 0.56 |
| yolov10b | 19.6 | 640x640x3 | 28.92 | 29.58 | 34.6 | 47.5 | 0.30 |
| yolov10n | 5.2 | 640x640x3 | 16.33 | 17.07 | 61.2 | 163.2 | 0.21 |
| yolov10s | 10.2 | 640x640x3 | 15.70 | 16.24 | 63.7 | 128.0 | 0.27 |
| yolov10x | 26.2 | 640x640x3 | 53.26 | 53.78 | 18.8 | 21.9 | 0.35 |
| yolov11l | 30.0 | 640x640x3 | 32.28 | 32.86 | 31.0 | 41.0 | 0.37 |
| yolov11l_seg | 33.6 | 640x640x3 | 68.35 | 69.72 | 14.6 | 27.7 | 0.38 |
| yolov11m | 27.0 | 640x640x3 | 27.02 | 27.44 | 37.0 | 63.2 | 0.65 |
| yolov11m_obb | 27.4 | 1024x1024x3 | 63.98 | 65.09 | 15.6 | 27.5 | 0.81 |
| yolov11m_seg | 33.4 | 640x640x3 | 56.38 | 59.70 | 17.7 | 31.8 | 0.46 |
| yolov11n | 5.5 | 640x640x3 | 16.34 | 16.83 | 61.2 | 169.0 | 0.70 |
| yolov11n_obb | 5.9 | 1024x1024x3 | 55.05 | 56.39 | 18.2 | 36.9 | 0.24 |
| yolov11n_seg | 6.5 | 640x640x3 | 50.44 | 53.18 | 19.8 | 31.7 | 0.36 |
| yolov11s | 16.3 | 640x640x3 | 19.96 | 20.45 | 50.1 | 115.9 | 0.77 |
| yolov11s_obb | 14.7 | 1024x1024x3 | 60.31 | 61.40 | 16.6 | 36.6 | 0.31 |
| yolov11s_seg | 17.9 | 640x640x3 | 46.81 | 49.23 | 21.4 | 32.7 | 0.43 |
| yolov11x | 54.3 | 640x640x3 | 44.17 | 44.71 | 22.6 | 27.3 | 0.96 |
| yolov11x_obb | 65.9 | 1024x1024x3 | 117.26 | 118.46 | 8.5 | 10.6 | 0.59 |
| yolov11x_seg | 53.6 | 640x640x3 | 90.28 | 93.01 | 11.1 | 15.3 | 0.63 |
| yolov12n | 5.8 | 640x640x3 | 27.83 | 28.44 | 35.9 | 60.4 | 0.71 |
| yolov3 | 53.1 | 608x608x3 | 87.16 | 88.19 | 11.5 | 19.0 | 0.61 |
| yolov3_416 | 50.7 | 416x416x3 | 43.63 | 44.20 | 22.9 | 39.8 | 0.51 |
| yolov3_gluon | 43.5 | 608x608x3 | 70.89 | 72.09 | 14.1 | 25.4 | 0.62 |
| yolov3_gluon_416 | 48.2 | 416x416x3 | 35.22 | 35.74 | 28.4 | 57.3 | 0.61 |
| yolov4_leaky | 49.5 | 512x512x3 | 45.01 | 45.99 | 22.2 | 45.1 | 0.60 |
| yolov5l_seg | 39.1 | 640x640x3 | 102.89 | 104.59 | 9.7 | 16.8 | 0.76 |
| yolov5m | 19.8 | 640x640x3 | 14.13 | 14.79 | 70.8 | 102.8 | 0.28 |
| yolov5m6_6.1 | 27.9 | 1280x1280x3 | 39.07 | 39.73 | 25.6 | 37.4 | 0.33 |
| yolov5m_6.1 | 20.3 | 640x640x3 | 13.40 | 13.90 | 74.6 | 110.5 | 0.47 |
| yolov5m_seg | 22.6 | 640x640x3 | 95.06 | 96.69 | 10.5 | 16.3 | 0.29 |
| yolov5m_wo_spp | 20.9 | 640x640x3 | 13.31 | 14.08 | 75.1 | 113.0 | 0.25 |
| yolov5n_seg | 3.3 | 640x640x3 | 93.39 | 94.97 | 10.7 | 17.1 | 0.19 |
| yolov5s | 13.0 | 640x640x3 | 13.26 | 13.86 | 75.4 | 171.0 | 0.27 |
| yolov5s_bbox_decoding_only | 13.0 | 640x640x3 | 64.34 | 65.04 | 15.5 | 25.5 | 0.17 |
| yolov5s_c3tr | 9.4 | 640x640x3 | 13.93 | 14.60 | 71.8 | 168.9 | 0.52 |
| yolov5s_seg | 12.3 | 640x640x3 | 90.89 | 92.28 | 11.0 | 17.3 | 0.26 |
| yolov5s_wo_spp | 11.0 | 640x640x3 | 13.00 | 13.54 | 76.9 | 189.5 | 0.18 |
| yolov5xs_wo_spp | 9.9 | 512x512x3 | 9.06 | 9.31 | 110.3 | 280.1 | 0.24 |
| yolov6n | 3.9 | 640x640x3 | 12.53 | 13.16 | 79.8 | 196.8 | 0.16 |
| yolov6n_0.2.1 | 4.3 | 640x640x3 | 25.55 | 26.30 | 39.1 | 84.5 | 0.21 |
| yolov6n_0.2.1_nms_core | 3.8 | 640x640x3 | 14.05 | 14.53 | 71.2 | 181.6 | 0.35 |
| yolov7 | 30.0 | 640x640x3 | 20.83 | 21.26 | 48.0 | 60.9 | 0.38 |
| yolov7_tiny | 8.9 | 640x640x3 | 12.52 | 13.16 | 79.9 | 178.2 | 0.24 |
| yolov7e6 | 73.1 | 1280x1280x3 | 75.19 | 75.91 | 13.3 | 16.0 | 0.63 |
| yolov7x | 56.4 | 640x640x3 | 33.36 | 33.77 | 30.0 | 33.9 | 0.51 |
| yolov8l | 34.7 | 640x640x3 | 33.99 | 34.57 | 29.4 | 38.4 | 0.40 |
| yolov8m | 26.7 | 640x640x3 | 25.69 | 26.08 | 38.9 | 69.7 | 0.38 |
| yolov8m_pose | 29.3 | 640x640x3 | 38.39 | 39.33 | 26.0 | 58.1 | 0.39 |
| yolov8m_seg | 28.9 | 640x640x3 | 51.76 | 54.85 | 19.3 | 32.7 | 0.36 |
| yolov8n | 7.0 | 640x640x3 | 15.70 | 16.19 | 63.7 | 173.6 | 0.72 |
| yolov8n_seg | 5.4 | 640x640x3 | 51.63 | 53.80 | 19.4 | 32.7 | 0.25 |
| yolov8s | 13.8 | 640x640x3 | 19.07 | 19.91 | 52.4 | 130.0 | 3.19 |
| yolov8s_bbox_decoding_only | 15.7 | 640x640x3 | 63.68 | 64.37 | 15.7 | 21.1 | 0.77 |
| yolov8s_pose | 13.8 | 640x640x3 | 33.63 | 34.41 | 29.7 | 59.0 | 0.30 |
| yolov8s_seg | 18.7 | 640x640x3 | 54.15 | 55.91 | 18.5 | 32.8 | 0.45 |
| yolov8x | 50.8 | 640x640x3 | 47.71 | 48.09 | 21.0 | 25.0 | 0.97 |
| yolov9c | 29.0 | 640x640x3 | 28.12 | 28.85 | 35.6 | 49.5 | 0.37 |
| yolox_l_leaky | 48.2 | 640x640x3 | 27.52 | 28.03 | 36.3 | 43.5 | 0.51 |
| yolox_s_leaky | 14.5 | 640x640x3 | 14.23 | 14.84 | 70.3 | 163.2 | 0.28 |
| yolox_s_wide_leaky | 23.5 | 640x640x3 | 18.05 | 18.81 | 55.4 | 101.2 | 0.36 |
| yolox_tiny | 8.9 | 416x416x3 | 7.65 | 7.78 | 130.7 | 309.5 | 0.27 |
| zero_dce | 0.9 | 400x600x3 | 29.98 | 30.46 | 33.4 | 61.0 | 0.25 |
| zero_dce_pp | 0.4 | 400x600x3 | 30.32 | 31.02 | 33.0 | 71.1 | 0.16 |

## LLM (texte)

| Modèle | Taille Mo | Contexte max | Charge s | Prompt | Tokens entrée | Préfill tok/s | 1er token ms | Décodage tok/s | Global tok/s | Tokens sortie |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 2255.6 | 2048 | 17.7 | short | 12 | 8 | 1472 | 7.7 | 5.9 | 33 |
|  |  |  | 17.7 | medium | 288 | 79 | 3641 | 7.8 | 4.3 | 33 |
|  |  |  | 17.7 | long | 1392 | 120 | 11577 | 7.8 | 2.1 | 33 |
| Gemma4-E2B-Instruct | 3340.6 | 2048 | 20.1 | short | 12 | 26 | 459 | 5.8 | 5.6 | 33 |
|  |  |  | 20.1 | medium | 288 | 162 | 1779 | 5.8 | 4.5 | 33 |
|  |  |  | 20.1 | long | 1392 | 209 | 6666 | 5.8 | 2.7 | 33 |
| Llama3.2-1B-Instruct | 1402.4 | 2048 | 5.1 | short | 12 | 34 | 354 | 10.4 | 9.7 | 33 |
|  |  |  | 5.1 | medium | 288 | 214 | 1344 | 10.4 | 7.5 | 33 |
|  |  |  | 5.1 | long | 1392 | 277 | 5025 | 10.4 | 4.1 | 33 |
| Llama3.2-3B-Instruct-v5.1.1 | 3370.4 | 2048 | 22.9 | short | 12 | 12 | 1041 | 2.7 | 2.7 | 257 |
|  |  |  | 22.9 | medium | 288 | 71 | 4044 | 2.7 | 2.5 | 149 |
|  |  |  | 22.9 | long | 1392 | 92 | 15118 | 2.7 | 2.3 | 257 |
| Qwen2-1.5B-Instruct-Function-Calling-v1 | 3365.6 | 2048 | 13.1 | short | 12 | 28 | 422 | 7.0 | 6.6 | 33 |
|  |  |  | 13.1 | medium | 288 | 180 | 1603 | 7.0 | 5.3 | 33 |
|  |  |  | 13.1 | long | 1392 | 233 | 5977 | 7.0 | 3.1 | 33 |
| Qwen2-1.5B-Instruct | 1657.6 | 2048 | 8.4 | short | 12 | 37 | 327 | 8.4 | 8.0 | 33 |
|  |  |  | 8.4 | medium | 288 | 229 | 1258 | 8.5 | 6.6 | 33 |
|  |  |  | 8.4 | long | 1392 | 297 | 4686 | 8.4 | 3.9 | 33 |
| Qwen2-VL-2B-Instruct | 3132.8 | 2048 | 14.0 | short | 12 | 32 | 380 | 6.8 | 6.5 | 33 |
|  |  |  | 14.0 | medium | 288 | 205 | 1406 | 6.8 | 5.4 | 33 |
|  |  |  | 14.0 | long | 1392 | 267 | 5205 | 6.8 | 3.3 | 33 |
| Qwen2.5-1.5B-Instruct | 2366.0 | 2048 | 11.7 | short | 12 | 31 | 391 | 7.1 | 6.7 | 33 |
|  |  |  | 11.7 | medium | 288 | 193 | 1489 | 7.0 | 5.5 | 33 |
|  |  |  | 11.7 | long | 1392 | 254 | 5483 | 7.0 | 3.3 | 33 |
| Qwen2.5-Coder-1.5B-Instruct | 1678.0 | 2048 | 8.6 | short | 12 | 37 | 325 | 8.2 | 8.1 | 129 |
|  |  |  | 8.6 | medium | 288 | 229 | 1258 | 8.3 | 7.7 | 129 |
|  |  |  | 8.6 | long | 1392 | 298 | 4668 | 8.3 | 6.4 | 129 |
| Qwen3-1.7B-Instruct | 2880.7 | 2048 | 13.3 | short | 12 | 19 | 638 | 5.0 | 4.6 | 33 |
|  |  |  | 13.3 | medium | 288 | 116 | 2479 | 5.0 | 3.7 | 33 |
|  |  |  | 13.3 | long | 1392 | 150 | 9278 | 4.9 | 2.1 | 33 |
| Qwen3-4B-Instruct-2507 | 5656.4 | 2048 | 23.1 | short | 12 | 8 | 1538 | 2.1 | 2.1 | 257 |
|  |  |  | 23.1 | medium | 288 | 47 | 6128 | 2.1 | 1.9 | 105 |
|  |  |  | 23.1 | long | 1392 | 61 | 22965 | 2.1 | 1.4 | 102 |
| Qwen3-VL-2B-Instruct | 3193.6 | 2048 | 12.4 | short | 12 | 19 | 647 | 4.8 | 4.5 | 33 |
|  |  |  | 12.4 | medium | 288 | 115 | 2515 | 4.8 | 3.6 | 33 |
|  |  |  | 12.4 | long | 1392 | 148 | 9396 | 4.8 | 2.1 | 33 |
| enhanced | ERREUR :  |

## VLM (image + texte)

| Modèle | Taille Mo | Charge s | Question | 1er token ms | Décodage tok/s | Temps total s | Réponse |
|---|---|---|---|---|---|---|---|
| Qwen2-VL-2B-Instruct | 3132.8 | 10.2 | caption | 1034 | 7.0 | 5.57 | The image depicts two individuals standing in what appears to be a stadium or a large indoor arena. Both individuals are dressed in formal attire, suggesting th |
| Qwen2-VL-2B-Instruct | 3132.8 | 10.2 | count | 1023 | 6.8 | 2.19 | There are two people in the image.</im_end/> |
| Qwen3-VL-2B-Instruct | 3193.6 | 14.3 | caption | 1471 | 5.0 | 27.16 | This is a stylized, digitally manipulated image featuring two men in a confrontational pose, set against a blurred, abstract background. The image is characteri |
| Qwen3-VL-2B-Instruct | 3193.6 | 14.3 | count | 1463 | 4.9 | 3.08 | There are two people in the image. |
| Qwen3-VL-4B-Instruct | 6523.9 | 30.1 | caption | 3512 | 2.4 | 57.90 | This is a digitally manipulated image, likely a meme, featuring two prominent football (soccer) managers in a dramatic, confrontational pose.  The image is comp |
| Qwen3-VL-4B-Instruct | 6523.9 | 30.1 | count | 3506 | 2.3 | 6.93 | There are two people in the image. |

## Reconnaissance vocale (Whisper)

| Modèle | Taille Mo | Charge s | Audio | Tâche | Durée s | Traitement s | x temps réel | Taux d'erreur mots | Transcription |
|---|---|---|---|---|---|---|---|---|---|
| Whisper-Base | 130.3 | 1.7 | en_30s | transcribe | 41.9 | 3.75 | 11.2 | 15.7% | Good morning everyone and thank you for joining the project review. Over the past three weeks the engineering team has b |
| Whisper-Base | 130.3 | 1.7 | en_5s | transcribe | 5.8 | 0.66 | 8.7 | 0.0% | The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village. |
| Whisper-Base | 130.3 | 1.7 | en_60s | transcribe | 62.1 | 6.98 | 8.9 | 11.6% | Ladies and gentlemen, welcome to the lecture this evening on the history of the railway. In 1804 the first steam locomot |
| Whisper-Base | 130.3 | 1.7 | fr_30s | transcribe | 47.9 | 3.57 | 13.4 | 67.4% | Bonjour à tous et merci d'être présentes pour la review de projet de ce jour. Pendant les trois dernières semaines, elle |
| Whisper-Base | 130.3 | 1.7 | fr_30s | translate | 47.9 | 4.53 | 10.6 | — | Hello to all and thank you for your present for the review of this day. During the last three weeks, he equipped with a  |
| Whisper-Base | 130.3 | 1.7 | fr_5s | transcribe | 6.6 | 0.90 | 7.4 | 27.8% | Le Renar brin rapide saute par dessus le chien paresseu pendant que la pluie tombe doucement sur le village. |
| Whisper-Base | 130.3 | 1.7 | fr_5s | translate | 6.6 | 0.89 | 7.4 | — | The Renaar Brun rapide saut par dessus le chiim paresse pendant que la pluie tombe doucement sur le village. |
| Whisper-Base | 130.3 | 1.7 | fr_60s | transcribe | 68.5 | 5.37 | 12.8 | 70.0% | Médames et Messieurs, bienvenue à la conférence de ce soir sur elle histoire du chemin de faire. Il est très très très t |
| Whisper-Base | 130.3 | 1.7 | fr_60s | translate | 68.5 | 6.64 | 10.3 | — | Medames and Messieurs, welcome to the conference tonight on the history of the chemin of faith. In In In In In In In In  |
| Whisper-Medium | 1425.7 | 9.4 | en_30s | transcribe | 41.9 | 33.97 | 1.2 | 4.3% | Good morning everyone, and thank you for joining the project review. Over the past three weeks the engineering team has  |
| Whisper-Medium | 1425.7 | 9.4 | en_5s | transcribe | 5.8 | 3.73 | 1.5 | 0.0% | The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village. |
| Whisper-Medium | 1425.7 | 9.4 | en_60s | transcribe | 62.1 | 46.34 | 1.3 | 4.1% | Ladies and gentlemen, welcome to the lecture this evening on the history of the railway. In 1804 the first steam locomot |
| Whisper-Medium | 1425.7 | 9.4 | fr_30s | transcribe | 47.9 | 47.25 | 1.0 | 19.4% | Bonjour à tous et merci d'être présente pour la revue de projet de ce jour. Pendant les trois dernières semaines, l'équi |
| Whisper-Medium | 1425.7 | 9.4 | fr_30s | translate | 47.9 | 33.28 | 1.4 | — | Hello everyone and thank you for being present for today's project review. During the last three weeks, the engineering  |
| Whisper-Medium | 1425.7 | 9.4 | fr_5s | transcribe | 6.6 | 7.09 | 0.9 | 0.0% | Le renard brun rapide saute par-dessus le chien paresseux pendant que la pluie tombe doucement sur le village. |
| Whisper-Medium | 1425.7 | 9.4 | fr_5s | translate | 6.6 | 3.88 | 1.7 | — | The quick-brained fox jumps over the lazy dog while the rain gently falls on the village. |
| Whisper-Medium | 1425.7 | 9.4 | fr_60s | transcribe | 68.5 | 71.86 | 1.0 | 19.2% | Mesdames et messieurs, bienvenue à la conférence de ce soir sur «Elle histoire du chemin de fer. En 1804, la première lo |
| Whisper-Medium | 1425.7 | 9.4 | fr_60s | translate | 68.5 | 58.03 | 1.2 | — | Ladies and gentlemen, welcome to this evening's conference on the history of the railway to do. In 1804, the first steam |
| Whisper-Small | 408.2 | 3.3 | en_30s | transcribe | 41.9 | 12.24 | 3.4 | 3.5% | Good morning everyone, and thank you for joining the project review. Over the past three weeks the engineering team has  |
| Whisper-Small | 408.2 | 3.3 | en_5s | transcribe | 5.8 | 1.60 | 3.6 | 0.0% | The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village. |
| Whisper-Small | 408.2 | 3.3 | en_60s | transcribe | 62.1 | 21.62 | 2.9 | 4.7% | Ladies and gentlemen, welcome to the lecture this evening on the history of the railway. In 1804 the first steam locomot |
| Whisper-Small | 408.2 | 3.3 | fr_30s | transcribe | 47.9 | 14.02 | 3.4 | 42.6% | Bonjour à tout, et merci d'être présentes pour la revue de projet de ce jour. Pend les trois dernières semaines et les r |
| Whisper-Small | 408.2 | 3.3 | fr_30s | translate | 47.9 | 13.15 | 3.6 | — | Hello everyone, and thank you for being present for the project review of this day. For the last three weeks, the engine |
| Whisper-Small | 408.2 | 3.3 | fr_5s | transcribe | 6.6 | 3.43 | 1.9 | 38.9% | Le renaar brin rapide sautre par dessus, le chien paraît se, pendant que la pluie tombe doucement sur le village. |
| Whisper-Small | 408.2 | 3.3 | fr_5s | translate | 6.6 | 2.04 | 3.2 | — | The tree jumps over the tree, the dog seems to be growing, while the rain is slowly falling on the village |
| Whisper-Small | 408.2 | 3.3 | fr_60s | transcribe | 68.5 | 23.90 | 2.9 | 33.0% | M'édames et messieurs, bienvenue à la conférence de ce soir sur est l'histoire du chemin de fer. En 1804, la première lo |
| Whisper-Small | 408.2 | 3.3 | fr_60s | translate | 68.5 | 19.64 | 3.5 | — | Ladies and gentlemen, welcome to the conference tonight on the history of the railway. In 1804, the first locomotive was |
| Whisper-Tiny | 75.4 | 2.5 | en_30s | transcribe | 41.9 | 3.90 | 10.7 | 3.5% | Good morning everyone, and thank you for joining the project review. Over the past three weeks the engineering team has  |
| Whisper-Tiny | 75.4 | 2.5 | en_5s | transcribe | 5.8 | 0.49 | 11.9 | 0.0% | The quick brown fox jumps over the lazy dog while the rain falls gently on the quiet village. |
| Whisper-Tiny | 75.4 | 2.5 | en_60s | transcribe | 62.1 | 4.74 | 13.1 | 12.8% | Ladies and gentlemen, welcome to the lecture this evening on the history of the Railway. In a 1004 the first steam locom |
| Whisper-Tiny | 75.4 | 2.5 | fr_30s | transcribe | 47.9 | 3.48 | 13.8 | 45.7% | Bonjour à tous et merci d'être présent pour la revue de projet de ce jour. Pendant les trois derniers semaines, elle équ |
| Whisper-Tiny | 75.4 | 2.5 | fr_30s | translate | 47.9 | 3.94 | 12.2 | — | Good day to all and thanks to you for the review of this day, In the three last weeks, he chose to have a new letter to  |
| Whisper-Tiny | 75.4 | 2.5 | fr_5s | transcribe | 6.6 | 0.64 | 10.3 | 27.8% | Le renard brun rapide saute par dessus le chien par et se pendant que la pluie tombe doucement sur le village. |
| Whisper-Tiny | 75.4 | 2.5 | fr_5s | translate | 6.6 | 0.61 | 10.9 | — | The quick-sought-part-dessus le chien parece pendant que la pluie tombe doucement sur le village. |
| Whisper-Tiny | 75.4 | 2.5 | fr_60s | transcribe | 68.5 | 4.51 | 15.2 | 56.2% | Mais d'un mes yeux, bienvenu à la conférence de ce soir, sur elle histoire du chemin de faire. En 1844, la première loco |
| Whisper-Tiny | 75.4 | 2.5 | fr_60s | translate | 68.5 | 5.36 | 12.8 | — | But let's go, welcome to the conference of this evening on the story of the week of doing. In 1844, the first locomotive |

## Qualité en français (LLM)

34 questions à choix multiple posées en français (10 culture, 10 langue, 8 logique, 6 lecture), réponse attendue sous forme de lettre. Indicatif seulement : un item vaut près de 3 points.

| Modèle | Score | Culture | Langue | Logique | Lecture | Décodage tok/s |
|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B | 0% | 0% | 0% | 0% | 0% | 7.7 |
| Gemma4-E2B-Instruct | 59% | 80% | 70% | 38% | 33% | 5.8 |
| Llama3.2-1B-Instruct | 41% | 50% | 50% | 25% | 33% | 10.4 |
| Llama3.2-3B-Instruct-v5.1.1 | 59% | 70% | 40% | 62% | 67% | 2.7 |
| Qwen2-1.5B-Instruct-Function-Calling-v1 | 59% | 70% | 50% | 50% | 67% | 7.0 |
| Qwen2-1.5B-Instruct | 50% | 60% | 30% | 62% | 50% | 8.4 |
| Qwen2.5-1.5B-Instruct | 32% | 50% | 20% | 0% | 67% | 7.1 |
| Qwen2.5-Coder-1.5B-Instruct | 29% | 50% | 30% | 12% | 17% | 8.2 |
| Qwen3-1.7B-Instruct | 56% | 80% | 30% | 50% | 67% | 5.0 |
| Qwen3-4B-Instruct-2507 | 88% | 100% | 80% | 88% | 83% | 2.1 |

DeepSeek-R1 est un modèle de raisonnement : il réfléchit à voix haute avant de répondre, donc sa lettre arrive après la limite de tokens. Son 0 % n'est pas une mesure.


## Whisper : coût de l'encodeur et du décodeur

Mesuré par `bench_whisper_scaling.py` : clips silencieux de 5 à 60 s, puis huit clips de 4 à 30 mots tenant dans une seule fenêtre ; la droite qui les traverse donne le coût d'une fenêtre (ordonnée) et celui d'un token (pente).

| Modèle | Couches enc. / déc. | Encodeur s par fenêtre de 10 s | Décodeur ms par token |
|---|---|---|---|
| Whisper-Base | 6 / 6 | 0.21 | 22.0 |
| Whisper-Medium | 24 / 24 | 1.06 | 133.2 |
| Whisper-Small | 12 / 12 | 0.18 | 82.3 |
| Whisper-Tiny | 4 / 4 | 0.03 | 27.5 |

Projection pour **whisper-large-v3-turbo** (32 couches encodeur, 4 décodeur, même largeur que large-v3) à partir de Whisper-Medium, en supposant le temps proportionnel à couches × largeur² : encodeur × 2.08, décodeur × 0.26. Pour 60 s de parole (~230 tokens) : Medium 37 s, turbo estimé 21 s (2.8× temps réel). Hypothèse non vérifiée : ce modèle n'existe pas au format HEF.

