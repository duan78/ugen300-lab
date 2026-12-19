# Vision/zoo re-run under HailoRT 5.5.0 — Linux vs Windows parity

Date: 2026-12-19. Machine: mini NucBox M7 Ultra (Ubuntu 24.04, HailoRT 5.5.0 + pyhailort 5.5.0),
ASUS UGen300 (Hailo-10H) over USB. Reference: Windows campaign results (same HEFs, same methodology).

## Method

- `bench/bench_vision.py <hef> --frames 60 --warmup 10` for every HEF in `models/vision` (24) and `models/zoo_bench` (231).
- 3 custom HEFs re-benched natively on Linux (previously only copied from Windows):
  - `models/community/chibifire_efficientnet_lite0.hef` (frames=60 warmup=10)
  - `custom_models/_downloads/mobilenetv4_conv_small/build/...hef` (frames=200 warmup=20)
  - `custom_models/_downloads/whisper_turbo_enc_chunks/b08_15/build/wturbo_enc_b08_15.hef` (frames=20 warmup=10)
- Metrics: `fps_sync` (single stream, synchronous infer) and `fps_batch8` (batch-8 throughput).
- Previous 5.3.0-era vision results were quarantined to `bench/results/_stale_530era/vision/`.

## Results summary

- Fresh result files: 254 `vision_*.json` / `zoo_*.json` (all status ok)
- Models with both Windows and Linux measurements: 249
- Within 5% of Windows: 223/249; within 10%: 247/249; mean |diff|: 2.2%

## Integration Tool 5.5.0 (hardware tests, USB device)

| Test | Result |
|---|---|
| DDR test | **PASSED** |
| Inference difference test | **PASSED** |
| Temperature Theta Estimation | Skipped (not supported on HAILO10) |
| Thermal Stress Test | Started, cut by the 60-min run cap before writing its final report (no verdict recorded) |
| PCIe configuration / throughput | Skipped (device is USB, not PCIe) |

Note: the tool writes its summary report only after all tests complete; the thermal stress
test being cut by the run cap, the committed `summary.json` is from the earlier short run.
Console output of the full run is preserved in the session logs (DDR passed, inference
difference passed).

## Known limitations (Linux)

| Model | Windows | Linux | Note |
|---|---|---|---|
| yolov5n_seg_hpp | 35.8 fps | FAIL | HPP post-process HEF rejected at configure (HAILO_INVALID_ARGUMENT, HRPC level) — Linux-specific |
| yolov5s_seg_hpp | n/a | FAIL | same HPP limitation (also missing on Windows) |
| yolov5m_seg_hpp | n/a | FAIL | same HPP limitation (also missing on Windows) |
| efficientformer_l1 | n/a | CRASH | defective HEF: crashes the module (USB disconnect), reproducible; skip-listed |

## Full parity table (fps_sync, Linux vs Windows)

| Model | Windows fps | Linux fps | Diff |
|---|---|---|---|
| vision_all_minilm_l6_v2 | 161.89 | 161.09 | -0.5% |
| vision_all_minilm_l6_v2_v2a | 163.54 | 158.82 | -2.9% |
| vision_arcface_mobilefacenet | 450.29 | 466.98 | +3.7% |
| vision_arcface_r50 | 172.10 | 173.86 | +1.0% |
| vision_bert_base_uncased | 2.58 | 2.49 | -3.7% |
| vision_bisenetv2 | 13.55 | 13.30 | -1.9% |
| vision_bytetrack_s_mot17 | 44.45 | 45.01 | +1.3% |
| vision_bytetrack_tiny_mot17 | 49.72 | 50.50 | +1.6% |
| vision_cabinet_mnv3l_uavid | 26.34 | 26.44 | +0.4% |
| vision_cas_vit_m | 61.27 | 62.82 | +2.5% |
| vision_cas_vit_s | 76.12 | 77.23 | +1.4% |
| vision_cas_vit_t | 56.00 | 56.66 | +1.2% |
| vision_centernet_resnet_v1_18_postprocess | 20.89 | 20.71 | -0.9% |
| vision_centernet_resnet_v1_50_postprocess | 23.81 | 23.54 | -1.1% |
| vision_centerpose_regnetx_800mf | 31.33 | 30.64 | -2.2% |
| vision_chibifire_efficientnet_lite0 | 247.98 | 245.39 | -1.0% |
| vision_clip_resnet_50_image_encoder | 133.24 | 133.61 | +0.3% |
| vision_clip_resnet_50_text_encoder | 43.17 | 43.37 | +0.5% |
| vision_clip_resnet_50x4_image_encoder | 58.95 | 60.08 | +1.9% |
| vision_clip_resnet_50x4_text_encoder | 36.35 | 36.45 | +0.3% |
| vision_clip_vit_b_16_image_encoder | 54.99 | 55.35 | +0.7% |
| vision_clip_vit_b_16_text_encoder | 43.67 | 43.94 | +0.6% |
| vision_clip_vit_b_32_image_encoder | 71.10 | 74.42 | +4.7% |
| vision_clip_vit_b_32_text_encoder | 44.16 | 44.70 | +1.2% |
| vision_clip_vit_l_14_336_image_encoder | 6.51 | 6.53 | +0.2% |
| vision_clip_vit_l_14_laion2B_image_encoder | 15.99 | 16.06 | +0.5% |
| vision_clip_vit_l_14_laion2B_text_encoder | 28.93 | 28.98 | +0.2% |
| vision_clip_vit_l_14_text_encoder | 27.50 | 27.58 | +0.3% |
| vision_damoyolo_tinynasL20_T | 35.16 | 31.63 | -10.1% |
| vision_damoyolo_tinynasL25_S | 28.91 | 26.77 | -7.4% |
| vision_damoyolo_tinynasL35_M | 25.30 | 23.59 | -6.8% |
| vision_davit_tiny | 19.93 | 20.13 | +1.0% |
| vision_ddrnet_23_slim | 14.06 | 13.83 | -1.6% |
| vision_deeplab_v3_mobilenet_v2 | 6.21 | 6.15 | -1.0% |
| vision_deeplab_v3_mobilenet_v2_wo_dilation | 62.52 | 60.65 | -3.0% |
| vision_deit_base | 47.94 | 48.78 | +1.7% |
| vision_deit_small | 109.68 | 112.15 | +2.3% |
| vision_deit_tiny | 111.73 | 114.29 | +2.3% |
| vision_depth_anything_v2_vits | 58.62 | 58.88 | +0.4% |
| vision_depth_anything_vits | 55.17 | 55.51 | +0.6% |
| vision_detr_resnet_v1_18_bn | 27.10 | 27.32 | +0.8% |
| vision_dinov2_vits14_lc | 72.67 | 73.83 | +1.6% |
| vision_dncnn3 | 35.95 | 35.44 | -1.4% |
| vision_dncnn_color_blind | 25.73 | 25.31 | -1.6% |
| vision_efficientdet_lite0 | 17.90 | 17.98 | +0.4% |
| vision_efficientdet_lite1 | 12.75 | 12.80 | +0.4% |
| vision_efficientdet_lite2 | 9.50 | 9.52 | +0.2% |
| vision_efficientnet_l | 104.62 | 107.27 | +2.5% |
| vision_efficientnet_lite0 | 270.18 | 287.91 | +6.6% |
| vision_efficientnet_lite1 | 168.69 | 178.29 | +5.7% |
| vision_efficientnet_lite2 | 154.81 | 165.99 | +7.2% |
| vision_efficientnet_lite3 | 129.79 | 133.78 | +3.1% |
| vision_efficientnet_lite4 | 111.50 | 114.38 | +2.6% |
| vision_efficientnet_m | 105.23 | 108.75 | +3.3% |
| vision_efficientnet_s | 169.29 | 172.85 | +2.1% |
| vision_espcn_x2 | 200.94 | 181.24 | -9.8% |
| vision_espcn_x3 | 203.97 | 185.99 | -8.8% |
| vision_espcn_x4 | 207.27 | 187.05 | -9.8% |
| vision_face_attr_resnet_v1_18 | 433.66 | 434.49 | +0.2% |
| vision_face_landmarks_lite | 444.99 | 471.65 | +6.0% |
| vision_fast_depth | 225.16 | 239.18 | +6.2% |
| vision_fast_sam_s | 14.87 | 14.56 | -2.1% |
| vision_fastvit_sa12 | 208.67 | 217.49 | +4.2% |
| vision_fcn8_resnet_v1_18 | 13.20 | 13.00 | -1.5% |
| vision_hand_landmark_lite | 206.11 | 215.74 | +4.7% |
| vision_hardnet39ds | 347.38 | 344.25 | -0.9% |
| vision_hardnet68 | 168.88 | 178.90 | +5.9% |
| vision_inception_v1 | 265.59 | 271.82 | +2.3% |
| vision_levit128 | 155.25 | 159.59 | +2.8% |
| vision_levit192 | 155.82 | 163.39 | +4.9% |
| vision_levit256 | 145.54 | 152.11 | +4.5% |
| vision_levit384 | 96.73 | 99.24 | +2.6% |
| vision_lightface_slim | 197.99 | 205.11 | +3.6% |
| vision_mivolo_d1 | 16.08 | 16.19 | +0.6% |
| vision_mobilenet_v1 | 417.42 | 436.13 | +4.5% |
| vision_mobilenet_v2_1.0 | 364.80 | 376.58 | +3.2% |
| vision_mobilenet_v2_1.4 | 269.10 | 279.94 | +4.0% |
| vision_mobilenet_v3 | 299.67 | 303.06 | +1.1% |
| vision_mobilenetv4_conv_small | 353.92 | 364.22 | +2.9% |
| vision_mobilenetv4_conv_small_l1 | 342.15 | 371.48 | +8.6% |
| vision_mspn_regnetx_800mf | 183.97 | 180.29 | -2.0% |
| vision_nanodet_repvgg | 124.38 | 125.63 | +1.0% |
| vision_nanodet_repvgg_a12 | 92.49 | 93.50 | +1.1% |
| vision_nanodet_repvgg_a1_640 | 63.75 | 63.77 | +0.0% |
| vision_nextvit_base | 57.35 | 58.37 | +1.8% |
| vision_nextvit_small | 87.32 | 90.34 | +3.5% |
| vision_osnet_x1_0 | 227.19 | 233.82 | +2.9% |
| vision_paddle_ocr_v5_mobile_detection | 15.31 | 15.11 | -1.3% |
| vision_paddle_ocr_v5_mobile_recognition | 40.04 | 39.45 | -1.5% |
| vision_paddle_ocr_v6_medium_detection | 14.53 | 14.40 | -0.9% |
| vision_paddle_ocr_v6_medium_recognition | 29.98 | 29.75 | -0.8% |
| vision_paddle_ocr_v6_small_detection | 27.80 | 27.38 | -1.5% |
| vision_paddle_ocr_v6_small_recognition | 44.32 | 43.92 | -0.9% |
| vision_paddle_ocr_v6_tiny_detection | 35.92 | 35.08 | -2.3% |
| vision_paddle_ocr_v6_tiny_recognition | 107.87 | 101.47 | -5.9% |
| vision_person_attr_resnet_v1_18 | 390.17 | 397.76 | +1.9% |
| vision_pidnet_l | 10.00 | 9.93 | -0.7% |
| vision_pidnet_s | 14.30 | 14.14 | -1.1% |
| vision_poolformer_s12 | 67.92 | 68.97 | +1.5% |
| vision_pp_liteseg_b | 11.87 | 11.64 | -2.0% |
| vision_pp_liteseg_t | 13.00 | 12.71 | -2.2% |
| vision_r3d_18 | 47.14 | 48.37 | +2.6% |
| vision_real_esrgan_x2 | 2.62 | 2.61 | -0.5% |
| vision_regnetx_1.6gf | 271.32 | 308.01 | +13.5% |
| vision_regnetx_800mf | 314.14 | 323.52 | +3.0% |
| vision_repghost_1_0x | 243.92 | 254.57 | +4.4% |
| vision_repghost_2_0x | 164.72 | 167.42 | +1.6% |
| vision_repvgg_a0_person_reid_512 | 540.28 | 519.03 | -3.9% |
| vision_repvgg_a1 | 319.53 | 333.43 | +4.3% |
| vision_repvgg_a2 | 238.23 | 258.84 | +8.7% |
| vision_resmlp12_relu | 104.66 | 107.92 | +3.1% |
| vision_resnet_v1_18 | 388.78 | 391.25 | +0.6% |
| vision_resnet_v1_34 | 250.26 | 261.74 | +4.6% |
| vision_resnet_v1_50 | 233.40 | 247.57 | +6.1% |
| vision_resnext26_32x4d | 225.99 | 238.13 | +5.4% |
| vision_resnext50_32x4d | 190.59 | 197.92 | +3.8% |
| vision_retinaface_mobilenet_v1 | 26.13 | 25.83 | -1.1% |
| vision_scdepthv3 | 120.93 | 119.14 | -1.5% |
| vision_scrfd_10g | 45.63 | 45.83 | +0.5% |
| vision_scrfd_10g_384_640 | 75.64 | 73.23 | -3.2% |
| vision_scrfd_2.5g | 58.98 | 59.36 | +0.6% |
| vision_scrfd_2.5g_384_640 | 105.34 | 105.50 | +0.2% |
| vision_scrfd_500m | 60.31 | 60.40 | +0.2% |
| vision_segformer_b0_bn | 14.08 | 13.95 | -0.9% |
| vision_siglip2_b_16_text_encoder | 33.98 | 34.28 | +0.9% |
| vision_siglip2_b_32_256_image_encoder | 59.96 | 61.41 | +2.4% |
| vision_siglip2_b_32_256_text_encoder | 33.75 | 34.13 | +1.1% |
| vision_siglip2_l_16_256_text_encoder | 8.22 | 8.13 | -1.0% |
| vision_siglip_b_16_image_encoder | 31.55 | 31.93 | +1.2% |
| vision_siglip_b_16_text_encoder | 33.95 | 34.30 | +1.0% |
| vision_siglip_l_16_256_image_encoder | 15.49 | 15.57 | +0.5% |
| vision_siglip_l_16_256_text_encoder | 8.21 | 8.14 | -0.8% |
| vision_span_x2 | 1.68 | 1.66 | -0.8% |
| vision_span_x4 | 2.76 | 2.67 | -3.3% |
| vision_spanf_x4 | 2.92 | 2.84 | -2.9% |
| vision_squeezenet_v1.1 | 546.83 | 555.54 | +1.6% |
| vision_ssd_mobilenet_v1 | 99.11 | 100.76 | +1.7% |
| vision_ssd_mobilenet_v2 | 82.62 | 84.74 | +2.6% |
| vision_stark_lightning_repvgg_a0 | 213.76 | 228.19 | +6.8% |
| vision_stdc1 | 10.75 | 10.56 | -1.7% |
| vision_stereonet | 13.56 | 13.44 | -0.9% |
| vision_swin_small | 25.95 | 26.20 | +1.0% |
| vision_swin_tiny | 46.07 | 47.08 | +2.2% |
| vision_tddfa_mobilenet_v1 | 625.57 | 590.34 | -5.6% |
| vision_tiny_yolov3 | 82.31 | 79.91 | -2.9% |
| vision_tiny_yolov4 | 92.21 | 89.56 | -2.9% |
| vision_tinyclip_vit_39m_16_text_19m_yfcc15m_image_encoder | 81.38 | 82.32 | +1.2% |
| vision_tinyclip_vit_39m_16_text_19m_yfcc15m_text_encoder | 78.04 | 77.83 | -0.3% |
| vision_tinyclip_vit_40m_32_text_19m_laion400m_image_encoder | 110.83 | 114.21 | +3.1% |
| vision_tinyclip_vit_40m_32_text_19m_laion400m_text_encoder | 81.61 | 81.88 | +0.3% |
| vision_tinyclip_vit_61m_32_text_29m_laion400m_image_encoder | 95.04 | 96.52 | +1.6% |
| vision_tinyclip_vit_61m_32_text_29m_laion400m_text_encoder | 55.77 | 55.77 | +0.0% |
| vision_tinyclip_vit_8m_16_text_3m_yfcc15m_image_encoder | 138.78 | 140.56 | +1.3% |
| vision_tinyclip_vit_8m_16_text_3m_yfcc15m_text_encoder | 261.46 | 259.16 | -0.9% |
| vision_unet_mobilenet_v2 | 88.21 | 84.04 | -4.7% |
| vision_vit_base | 57.39 | 58.43 | +1.8% |
| vision_vit_base_bn | 69.51 | 70.71 | +1.7% |
| vision_vit_large | 18.73 | 18.85 | +0.6% |
| vision_vit_pose_small | 58.81 | 58.82 | +0.0% |
| vision_vit_pose_small_bn | 85.85 | 85.67 | -0.2% |
| vision_vit_small | 96.04 | 98.25 | +2.3% |
| vision_vit_small_bn | 142.84 | 148.37 | +3.9% |
| vision_vit_tiny | 109.71 | 113.99 | +3.9% |
| vision_vit_tiny_bn | 202.67 | 216.27 | +6.7% |
| vision_wturbo_enc_b08_15 | 9.43 | 9.36 | -0.7% |
| vision_yamnet | 737.15 | 752.50 | +2.1% |
| vision_yolact_regnetx_1.6gf | 7.74 | 7.51 | -3.1% |
| vision_yolact_regnetx_800mf | 7.92 | 7.63 | -3.7% |
| vision_yolo26l_seg | 15.69 | 15.52 | -1.1% |
| vision_yolo26l_sem | 9.58 | 9.52 | -0.6% |
| vision_yolo26m | 27.63 | 27.53 | -0.4% |
| vision_yolo26m_seg | 15.70 | 15.44 | -1.6% |
| vision_yolo26m_sem | 12.66 | 12.53 | -1.1% |
| vision_yolo26n | 34.64 | 34.60 | -0.1% |
| vision_yolo26n_seg | 20.91 | 20.32 | -2.8% |
| vision_yolo26n_sem | 16.62 | 16.41 | -1.3% |
| vision_yolo26n_sem_aeroscapes | 58.32 | 57.37 | -1.6% |
| vision_yolo26n_sem_uavid | 63.12 | 62.55 | -0.9% |
| vision_yolo26s | 35.92 | 35.91 | -0.0% |
| vision_yolo26s_768_448 | 44.51 | 44.01 | -1.1% |
| vision_yolo26s_768_576 | 34.51 | 33.73 | -2.3% |
| vision_yolo26s_seg | 18.94 | 18.75 | -1.0% |
| vision_yolo26s_sem | 14.75 | 14.63 | -0.8% |
| vision_yolo26s_sem_aeroscapes | 48.25 | 47.69 | -1.2% |
| vision_yolo26s_sem_uavid | 51.43 | 51.01 | -0.8% |
| vision_yolo_world_v2m | 15.69 | 15.61 | -0.5% |
| vision_yolo_world_v2s | 28.89 | 29.16 | +0.9% |
| vision_yolov10b | 34.27 | 34.58 | +0.9% |
| vision_yolov10n | 60.89 | 61.22 | +0.5% |
| vision_yolov10s | 62.96 | 63.69 | +1.2% |
| vision_yolov10x | 18.68 | 18.77 | +0.5% |
| vision_yolov11l | 30.62 | 30.97 | +1.2% |
| vision_yolov11l_seg | 14.92 | 14.63 | -1.9% |
| vision_yolov11m | 36.82 | 37.00 | +0.5% |
| vision_yolov11m_obb | 15.67 | 15.63 | -0.3% |
| vision_yolov11m_seg | 18.42 | 17.74 | -3.7% |
| vision_yolov11n | 60.79 | 61.21 | +0.7% |
| vision_yolov11n_obb | 18.63 | 18.17 | -2.5% |
| vision_yolov11n_seg | 20.74 | 19.83 | -4.4% |
| vision_yolov11s | 49.31 | 50.10 | +1.6% |
| vision_yolov11s_obb | 16.71 | 16.58 | -0.8% |
| vision_yolov11s_seg | 22.56 | 21.36 | -5.3% |
| vision_yolov11x | 22.61 | 22.64 | +0.1% |
| vision_yolov11x_obb | 8.57 | 8.53 | -0.5% |
| vision_yolov11x_seg | 11.29 | 11.08 | -1.9% |
| vision_yolov12n | 35.73 | 35.93 | +0.6% |
| vision_yolov3 | 11.72 | 11.47 | -2.1% |
| vision_yolov3_416 | 23.17 | 22.92 | -1.1% |
| vision_yolov3_gluon | 14.36 | 14.11 | -1.8% |
| vision_yolov3_gluon_416 | 28.64 | 28.40 | -0.9% |
| vision_yolov4_leaky | 22.68 | 22.22 | -2.1% |
| vision_yolov5l_seg | 10.05 | 9.72 | -3.3% |
| vision_yolov5m | 70.01 | 70.78 | +1.1% |
| vision_yolov5m6_6.1 | 25.38 | 25.60 | +0.8% |
| vision_yolov5m_6.1 | 68.88 | 74.60 | +8.3% |
| vision_yolov5m_seg | 10.94 | 10.52 | -3.9% |
| vision_yolov5m_wo_spp | 73.85 | 75.11 | +1.7% |
| vision_yolov5n_seg | 11.15 | 10.71 | -3.9% |
| vision_yolov5s | 74.31 | 75.41 | +1.5% |
| vision_yolov5s_bbox_decoding_only | 15.93 | 15.54 | -2.4% |
| vision_yolov5s_c3tr | 71.13 | 71.79 | +0.9% |
| vision_yolov5s_seg | 11.43 | 11.00 | -3.7% |
| vision_yolov5s_wo_spp | 77.03 | 76.89 | -0.2% |
| vision_yolov5xs_wo_spp | 109.86 | 110.34 | +0.4% |
| vision_yolov6n | 80.49 | 79.82 | -0.8% |
| vision_yolov6n_0.2.1 | 41.10 | 39.14 | -4.8% |
| vision_yolov6n_0.2.1_nms_core | 70.44 | 71.16 | +1.0% |
| vision_yolov7 | 47.79 | 48.01 | +0.5% |
| vision_yolov7_tiny | 79.57 | 79.89 | +0.4% |
| vision_yolov7e6 | 13.30 | 13.30 | +0.0% |
| vision_yolov7x | 29.79 | 29.98 | +0.6% |
| vision_yolov8l | 29.28 | 29.42 | +0.5% |
| vision_yolov8m | 38.90 | 38.93 | +0.1% |
| vision_yolov8m_pose | 28.27 | 26.04 | -7.9% |
| vision_yolov8m_seg | 20.24 | 19.32 | -4.5% |
| vision_yolov8n | 63.38 | 63.69 | +0.5% |
| vision_yolov8n_seg | 20.41 | 19.37 | -5.1% |
| vision_yolov8s | 51.99 | 52.89 | +1.7% |
| vision_yolov8s_bbox_decoding_only | 15.89 | 15.70 | -1.2% |
| vision_yolov8s_pose | 32.56 | 29.73 | -8.7% |
| vision_yolov8s_seg | 18.90 | 18.47 | -2.3% |
| vision_yolov8x | 20.91 | 20.96 | +0.2% |
| vision_yolov9c | 35.51 | 35.57 | +0.2% |
| vision_yolox_l_leaky | 36.16 | 36.34 | +0.5% |
| vision_yolox_s_leaky | 70.16 | 70.27 | +0.2% |
| vision_yolox_s_wide_leaky | 55.71 | 55.41 | -0.6% |
| vision_yolox_tiny | 130.73 | 130.67 | -0.1% |
| vision_zero_dce | 33.85 | 33.35 | -1.5% |
| vision_zero_dce_pp | 33.65 | 32.98 | -2.0% |

## Windows-only results (not re-measured on Linux)

- vision_yolov5n_seg_hpp: Windows 35.81 fps (status ok) — yolov5n_seg_hpp fails on Linux (HPP limitation, see above)
