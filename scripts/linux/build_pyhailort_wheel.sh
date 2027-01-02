#!/usr/bin/env bash
# build_pyhailort_wheel.sh - Build the patched pyhailort 5.5.0 wheel on Ubuntu 24.04 x86_64.
#
# Applies docs/patches/pyhailort-5.5.0-ugen300.patch (including C1/C2/C3 Linux GCC fixes)
# and compiles against /usr/lib/libhailort.so (no full libhailort build needed).
#
# Usage: scripts/linux/build_pyhailort_wheel.sh [tarball_or_src_dir] [output_dir]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PATCH="$ROOT/docs/patches/pyhailort-5.5.0-ugen300.patch"
TAR="${1:-$ROOT/_dl/hailort-550/hailort-5.5.0.tar.gz}"
OUTDIR="${2:-$ROOT/_dl/hailort-550/wheelout_linux}"
WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

if [ -d "$TAR" ]; then
    SRC="$TAR"
else
    tar -xzf "$TAR" -C "$WORKDIR"
    SRC="$WORKDIR/hailort-5.5.0"
    patch -d "$SRC" -p1 < "$PATCH"
fi

mkdir -p "$OUTDIR"
cd "$SRC/hailort/libhailort/bindings/python/platform"
CMAKE_ARGS="-DLIBHAILORT_PATH=/usr/lib/libhailort.so -DHAILORT_INCLUDE_DIR=/usr/include" \
    python3 -m pip wheel . -w "$OUTDIR" --no-deps

echo "[build_pyhailort_wheel] Built wheel in $OUTDIR:"
ls -lh "$OUTDIR"/hailort-5.5.0-*.whl
