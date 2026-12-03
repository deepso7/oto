#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Rebuilds the committed hicolor icons in packaging/linux/icons from the artwork in
# packaging/brand: oto-icon.svg for 48 px and up (and as the scalable SVG), oto-icon-small.svg
# (fewer, heavier strokes) for 16 and 32 px, like scripts/macos/make-icon.sh. Needs rsvg-convert
# (librsvg2-bin). Run this after changing the artwork.
#
#   scripts/linux/make-icons.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BRAND="$ROOT/packaging/brand"
OUT="$ROOT/packaging/linux/icons"
command -v rsvg-convert > /dev/null || { echo "error: rsvg-convert is required (librsvg2-bin)." >&2; exit 1; }

mkdir -p "$OUT"
install -m0644 "$BRAND/oto-icon.svg" "$OUT/dev.oto.app.svg"
for px in 16 32 48 64 128 256 512; do
    svg="$BRAND/oto-icon.svg"
    [ "$px" -le 32 ] && svg="$BRAND/oto-icon-small.svg"
    rsvg-convert -w "$px" -h "$px" "$svg" -o "$OUT/dev.oto.app-$px.png"
done
echo "==> $OUT"
