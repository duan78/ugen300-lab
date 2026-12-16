# probe_whisper_stem.sh - (in the compiler container) parse the Whisper encoder ONNX truncated
# after successive nodes, to find where translation starts failing.
cd /ugen300/custom_models
python3 - <<'PY' 2>&1 | grep -a -E "OK|FAIL" | cut -c1-200
from hailo_sdk_client import ClientRunner
for end in (["node_add"], ["node_layer_norm"], ["node_linear"], ["node_MatMul_23"]):
    r = ClientRunner(hw_arch="hailo10h")
    try:
        r.translate_onnx_model("_downloads/whisper_turbo_encoder/whisper_turbo_encoder.onnx",
            net_name="wstem", end_node_names=end, net_input_shapes={"input": [1,128,1,3000]})
        print(f"OK parses up to {end}")
    except Exception as e:
        print(f"FAIL at {end}: {type(e).__name__}: {str(e)[:110]}")
PY
