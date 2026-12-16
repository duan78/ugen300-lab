# compile_whisper.sh - (inside the compiler container, via scripts/wsl_dfc_exec.sh) compile the
# Whisper encoder ONNX to HEF, then check the quantization in the emulator (cosine similarity).
# Usage: wsl_dfc_exec.sh scripts/dfc/compile_whisper.sh [level, default 1]
cd /ugen300/custom_models
LEVEL="${LEVEL:-1}"
python3 compile_whisper_encoder.py _downloads/whisper_turbo_encoder_mha --out build --level "$LEVEL" 2>&1 \
  | grep -a -E "warning|\[compile\]|error|Error|Traceback|File \"|ValueError|NotImplemented|Optimization" | cut -c1-260
ls -l _downloads/whisper_turbo_encoder_mha/build/*.hef 2>/dev/null
