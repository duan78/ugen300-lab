import urllib.request, os
files = [
 ("chibifire/hailo-ugen300-artifacts", "hailo/big_1080p.hef", "big_1080p.hef"),
 ("chibifire/hailo-ugen300-artifacts", "hailo/big_4K.hef", "big_4K.hef"),
 ("chibifire/hailo-ugen300-artifacts", "hailo/big_512p.hef", "big_512p.hef"),
 ("chibifire/hailo-ugen300-artifacts", "hailo/big_720p.hef", "big_720p.hef"),
 ("chibifire/hailo-ugen300-artifacts", "hailo/efficientnet_lite0.hef", "chibifire_efficientnet_lite0.hef"),
 ("chibifire/hailo-ugen300-artifacts", "hailo/lad_base.hef", "lad_base.hef"),
 ("chibifire/hailo-ugen300-artifacts", "hailo/lad_scale.hef", "lad_scale.hef"),
 ("chibifire/hailo-ugen300-artifacts", "hailo/lad_weights.hef", "lad_weights.hef"),
 ("yazan-j/edge-ai-yolo11s-hailo", "yolo11s_kitti_quant.hef", "yolo11s_kitti.hef"),
]
os.makedirs("models/community", exist_ok=True)
for repo, path, dst in files:
    out = f"models/community/{dst}"
    if os.path.exists(out) and os.path.getsize(out) > 100000:
        print("skip", dst, flush=True); continue
    try:
        urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{path}", out)
        print("ok", dst, round(os.path.getsize(out)/1e6, 1), "MB", flush=True)
    except Exception as e:
        print("FAIL", dst, str(e)[:80], flush=True)
print("DONE")
