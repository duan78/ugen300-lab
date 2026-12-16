# recompile_level.sh - (inside the compiler container) compile MobileNetV4-Conv-Small with the
# 1024-image calibration set and the optimisation level given as argument, in build_l<level>,
# then check each step in the emulator.
cd /ugen300/custom_models
LEVEL="${LEVEL:-1}"   # passed as LEVEL=2 for a try; see README section 6
python3 compile_sdk.py _downloads/mobilenetv4_conv_small --level "$LEVEL" --out "build_l$LEVEL" 2>&1 | grep -a -v "Calibration:\|torchvision" | grep -a -i -E "warning|compile\]|error|Traceback" | cut -c1-260
python3 tools/verify_har.py _downloads/mobilenetv4_conv_small "build_l$LEVEL" 2>&1 | grep -a "images"
