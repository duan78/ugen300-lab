# bisect3.sh - (in the compiler container) the rank-3-input Whisper encoder (host does the stem),
# parse + optimize. This is the all_minilm-style graph: no reshape/transpose before attention.
cd /ugen300/custom_models
python3 - <<'PY' 2>&1 | grep -a -E "STAGE" | cut -c1-220
import numpy as np
from hailo_sdk_client import ClientRunner
try:
    r = ClientRunner(hw_arch="hailo10h")
    r.translate_onnx_model("_downloads/whisper_turbo_hoststem/whisper_turbo_encoder_fixed.onnx",
                           net_name="wturbo_hs", net_input_shapes={"input": [1, 1500, 1280]})
    calib = np.load("_downloads/whisper_turbo_encoder_mha/calib_set.npy")[:4]
    r.optimize(calib)
    r.save_har("_downloads/whisper_turbo_hoststem/whisper_turbo_encoder_quantized.har")
    print("STAGE hoststem parse+optimize OK")
except Exception as e:
    print(f"STAGE hoststem FAILED {type(e).__name__}: {str(e)[:200]}")
PY
