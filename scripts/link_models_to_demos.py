"""
link_models_to_demos.py - gives every ASUS demo its model files without duplicating them.
Hard links are created from models/ into repos/ugen300-demos/ (same NTFS volume); where a
link is not possible the file is copied. Usage: python scripts/link_models_to_demos.py
"""
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = {p.name: p for sub in ("vision", "genai") for p in (ROOT / "models" / sub).glob("*.hef")}
DEMOS = ROOT / "repos" / "ugen300-demos"

TARGETS = {
    "models": ["Qwen2-VL-2B-Instruct.hef", "Whisper-Base.hef", "Qwen2.5-1.5B-Instruct.hef",
               "Qwen3-1.7B-Instruct.hef", "Llama3.2-1B-Instruct.hef", "Qwen2.5-Coder-1.5B-Instruct.hef"],
    "Y1": ["yolov8m.hef"], "MissingCheck": ["yolov8m.hef"], "HeadCount": ["yolov8m.hef"],
    "Y2": ["yolov8s_pose.hef"], "Y3": ["yolov8s_pose.hef"], "Y4": ["yolov8s_pose.hef"],
    "Y5": ["yolov8s_pose.hef"], "WakeUp": ["yolov8s_pose.hef"],
    "HandDemos": ["yolov8s_pose.hef", "hand_landmark_lite.hef"],
    "PhotoRestore": ["zero_dce.hef", "dncnn_color_blind.hef", "real_esrgan_x2.hef"],
    "FaceCheckIn": ["scrfd_10g.hef", "arcface_mobilefacenet.hef"],
    "Classroom": ["yolov8m_pose.hef", "yolov11m.hef"],
    "Traffic": ["yolov8s.hef", "paddle_ocr_v5_mobile_detection.hef", "paddle_ocr_v5_mobile_recognition.hef"],
    "EdgeVsCloud": ["yolov8s.hef"],
}

linked = copied = 0
for folder, names in TARGETS.items():
    dst_dir = DEMOS / folder
    if not dst_dir.is_dir():
        print(f"skip {folder}: folder not found")
        continue
    for name in names:
        dst = dst_dir / name
        if dst.exists():
            continue
        src = SRC.get(name)
        if src is None:
            print(f"missing model: {name}")
            continue
        try:
            os.link(src, dst)
            linked += 1
        except OSError:
            shutil.copy2(src, dst)
            copied += 1
print(f"{linked} hard link(s), {copied} copy(ies)")
