#!/usr/bin/env bash
# compile_in_docker.sh - runs compile_sdk.py inside the Hailo Dataflow Compiler image.
# Run inside WSL2 (Ubuntu) once Docker Desktop is running and the compiler image is loaded
# (see README.md, section 2):   bash compile_in_docker.sh <model folder> [extra compile_sdk.py args]
set -euo pipefail
FOLDER="$(readlink -f "${1:?usage: compile_in_docker.sh <model folder> [args]}")"
shift || true
IMAGE="${DFC_IMAGE:-$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -i -m1 'dataflow\|hailoai/dfc\|hailo.*compiler')}"
[ -n "$IMAGE" ] || { echo "no Hailo compiler image found (docker images). Load it first, see README.md" >&2; exit 3; }
echo "compiler image: $IMAGE"
docker run --rm -v /mnt/c/Users/Arnaud/Desktop/ugen300:/local -w "$PWD" "$IMAGE" \
  python3 /local/custom_models/compile_sdk.py "/local/custom_models/${FOLDER#/mnt/c/Users/Arnaud/Desktop/ugen300/custom_models/}" "$@" \
  2>&1 | tee -a "${FOLDER}/build.log"
find "$FOLDER" -maxdepth 2 -name '*.hef' -exec ls -la {} \;
echo "Then: copy the .hef to ugen300/models/vision/, run bench/run_all.py --only vision --model <name>"
echo "      and custom_models/check_hef.py to measure the accuracy lost by quantification."
