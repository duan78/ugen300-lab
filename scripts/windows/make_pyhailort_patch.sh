#!/usr/bin/env bash
# make_pyhailort_patch.sh - regenerate docs/patches/pyhailort-5.5.0-ugen300.patch
#
# The patched binding sources live in a gitignored tree (_dl/hailort-550/hailort-5.5.0); this
# stores the delta against the pristine hailort-5.5.0.tar.gz in git so the rebuild is
# reproducible:   tar xzf hailort-5.5.0.tar.gz && patch -p1 < docs/patches/pyhailort-5.5.0-ugen300.patch
#
# Usage: scripts/windows/make_pyhailort_patch.sh [source root] [pristine tarball]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="${1:-$ROOT/_dl/hailort-550/hailort-5.5.0}"
TAR="${2:-$ROOT/_dl/hailort-550/hailort-5.5.0.tar.gz}"
OUT="$ROOT/docs/patches/pyhailort-5.5.0-ugen300.patch"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
tar -xzf "$TAR" -C "$TMP" \
  'hailort-5.5.0/hailort/libhailort/bindings/python/src' \
  'hailort-5.5.0/hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py' \
  'hailort-5.5.0/hailort/libhailort/bindings/python/platform/pyproject.toml'
PRISTINE="$TMP/hailort-5.5.0"
mkdir -p "$(dirname "$OUT")"
# Paths in the diff are relative to the source root so `patch -p1` applies from there.
(cd "$PRISTINE" && find hailort/libhailort/bindings/python/src hailort/libhailort/bindings/python/platform/hailo_platform/pyhailort/pyhailort.py hailort/libhailort/bindings/python/platform/pyproject.toml -type f | LC_ALL=C sort) > "$TMP/files"
: > "$OUT"
while read -r f; do
  if [ ! -f "$SRC/$f" ]; then continue; fi
  if ! diff -u --strip-trailing-cr --label "a/$f" --label "b/$f" "$PRISTINE/$f" "$SRC/$f" >> "$OUT"; then
    : # diff exits 1 when files differ - that is the point
  fi
done < "$TMP/files"
echo "[patch] $(grep -c '^+++ ' "$OUT") files changed -> $OUT ($(wc -l < "$OUT") lines)"
