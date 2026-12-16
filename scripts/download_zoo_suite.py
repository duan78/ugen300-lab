#!/usr/bin/env python3
"""Download ~50 flagship Hailo-10H Zoo v5.5.0 HEFs covering ALL 33 categories."""
import concurrent.futures
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATALOG = json.loads((ROOT / "bench/zoo_catalog_hailo10h.json").read_text(encoding="utf-8"))
DEST = ROOT / "models/zoo_bench"
DEST.mkdir(parents=True, exist_ok=True)

# Curated flagship picks covering every single missing category + architectural scaling
TARGETS = [
    # Missing categories (1 model each minimum, covering all 33 categories!)
    ("age_gender_classification", "mivolo_d1"),
    ("audio_classification", "yamnet"),
    ("depth_estimation", "fast_depth"),
    ("depth_estimation", "scdepthv3"),
    ("face_attribute", "face_attr_resnet_v1_18"),
    ("facial_landmark_detection", "face_landmarks_lite"),
    ("multiple_object_tracking", "bytetrack_s_mot17"),
    ("oriented_object_detection", "yolov11n_obb"),
    ("oriented_object_detection", "yolov11s_obb"),
    ("person_attribute", "person_attr_resnet_v1_18"),
    ("person_re_id", "osnet_x1_0"),
    ("single_object_tracking", "stark_lightning_repvgg_a0"),
    ("single_person_pose_estimation", "vit_pose_small"),
    ("stereo_depth_estimation", "stereonet"),
    ("text_classification", "bert_base_uncased"),
    ("video_classification", "r3d_18"),
    ("zero_shot_instance_segmentation", "fast_sam_s"),

    # Classification: CNN -> Hybrid -> Swin -> ViT scaling (previously 0/54!)
    ("classification", "mobilenet_v3"),
    ("classification", "efficientnet_lite0"),
    ("classification", "efficientnet_lite4"),
    ("classification", "resnet_v1_50"),
    ("classification", "regnetx_1.6gf"),
    ("classification", "fastvit_sa12"),
    ("classification", "dinov2_vits14_lc"),
    ("classification", "swin_tiny"),
    ("classification", "vit_tiny"),
    ("classification", "vit_small"),
    ("classification", "vit_base"),

    # Semantic Segmentation (previously 0/21!)
    ("semantic_segmentation", "bisenetv2"),
    ("semantic_segmentation", "ddrnet_23_slim"),
    ("semantic_segmentation", "pp_liteseg_b"),
    ("semantic_segmentation", "segformer_b0_bn"),
    ("semantic_segmentation", "yolo26s_sem"),

    # Text-Image Retrieval / CLIP / SigLIP text & image encoders
    ("text_image_retrieval", "clip_vit_b_32_text_encoder"),
    ("text_image_retrieval", "siglip2_b_32_256_text_encoder"),
    ("zero_shot_classification", "clip_vit_b_32_image_encoder"),
    ("zero_shot_classification", "clip_vit_l_14_336_image_encoder"),
    ("zero_shot_classification", "siglip_b_16_image_encoder"),

    # Object detection generation scaling (v5 -> v8 -> v10 -> v11 -> v12 -> DETR)
    ("object_detection", "yolov5s"),
    ("object_detection", "yolov8n"),
    ("object_detection", "yolov8l"),
    ("object_detection", "yolov10n"),
    ("object_detection", "yolov10s"),
    ("object_detection", "yolov11n"),
    ("object_detection", "yolov11s"),
    ("object_detection", "yolov11l"),
    ("object_detection", "yolov12n"),
    ("object_detection", "detr_resnet_v1_18_bn"),

    # Extra variants in segmentation, SR, OCR, zero-shot detection, face, pose
    ("instance_segmentation", "yolo26n_seg"),
    ("instance_segmentation", "yolo26m_seg"),
    ("instance_segmentation", "yolov11s_seg"),
    ("super_resolution", "espcn_x4"),
    ("super_resolution", "span_x4"),
    ("text_detection", "paddle_ocr_v6_small_detection"),
    ("text_recognition", "paddle_ocr_v6_medium_recognition"),
    ("zero_shot_object_detection", "yolo_world_v2m"),
    ("face_recognition", "arcface_r50"),
    ("face_detection", "scrfd_2.5g"),
    ("pose_estimation", "centerpose_regnetx_800mf"),
    ("image_denoising", "dncnn3"),
    ("low_light_enhancement", "zero_dce_pp"),
]

url_map = {}
for cat, items in CATALOG.items():
    for it in items:
        url_map[(cat, it["name"])] = it["url"]

jobs = []
for cat, name in TARGETS:
    u = url_map.get((cat, name))
    if not u:
        print(f"MISSING URL in catalog: {cat}/{name}")
        continue
    out = DEST / f"{name}.hef"
    # Skip if already present in models/vision
    existing = ROOT / "models/vision" / f"{name}.hef"
    if existing.exists() and existing.stat().st_size > 1000:
        print(f"ALREADY IN vision/: {name}")
        continue
    if out.exists() and out.stat().st_size > 1000:
        continue
    jobs.append((cat, name, u, out))

print(f"Downloading {len(jobs)} Zoo HEFs into {DEST} ...")

def dl(job):
    cat, name, url, out = job
    tmp = out.with_suffix(".hef.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
            while True:
                buf = r.read(1 << 16)
                if not buf:
                    break
                f.write(buf)
        tmp.replace(out)
        return (cat, name, True, round(out.stat().st_size / 1e6, 2))
    except Exception as e:
        if tmp.exists():
            tmp.unlink()
        return (cat, name, False, str(e))

ok = 0
fail = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for cat, name, status, info in ex.map(dl, jobs):
        if status:
            ok += 1
            print(f"  [OK {ok:2d}] {name:38s} ({cat:28s}) {info:6.2f} MB", flush=True)
        else:
            fail += 1
            print(f"  [FAIL]  {name:38s} ({cat:28s}) -> {info}", flush=True)

print(f"DONE: ok={ok}, fail={fail}, total_in_zoo_bench={len(list(DEST.glob('*.hef')))}")
