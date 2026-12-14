#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Builds target/linux/Oto-<version>-linux-<arch>.AppImage (+ .sha256) for the host's architecture
# (x86_64 or aarch64): an AppDir with the release oto-app and oto binaries and no bundled
# libraries, packed as a zstd squashfs behind the pinned, patched type2-runtime (scripts/linux/build-type2-runtime.sh). See packaging/linux/README.md.
#
#   scripts/linux/appimage.sh                          build the binaries, then the AppImage
#   OTO_OFFICIAL_BUILD=1 scripts/linux/appimage.sh     release CI build
#   SKIP_BUILD=1 scripts/linux/appimage.sh             use binaries already in target/release
#   OTO_TYPE2_RUNTIME=<path> scripts/linux/appimage.sh reuse a runtime-<arch> (checked by SHA-256)
#
# Without OTO_TYPE2_RUNTIME the runtime is cached at target/linux/runtime-<arch> and only built
# (with Docker) when that file is missing or wrong. Needs mksquashfs (squashfs-tools) with zstd.
#
#   AppDir/
#     AppRun                       packaging/linux/AppRun (exec, never fork)
#     dev.oto.app.desktop  dev.oto.app.svg  dev.oto.app.png  .DirIcon -> dev.oto.app.png
#     usr/bin/oto-app  usr/bin/oto
#     usr/share/{applications,metainfo,icons/hicolor,doc/oto}/...
set -euo pipefail

# shellcheck source=scripts/linux/common.sh
. "$(dirname "$0")/common.sh"

for tool in mksquashfs unsquashfs readelf objdump ldd sha256sum; do
    command -v "$tool" > /dev/null || die "$tool is required (squashfs-tools, binutils)."
done
# squashfs-tools 4.6 lists compressors in -help; 4.7 moved them to -help-section compression.
grep -qw zstd <<< "$({ mksquashfs -help; mksquashfs -help-section compression; } 2>&1 || true)" || die "this mksquashfs has no zstd support."

RUNTIME_SCRIPT="$ROOT/scripts/linux/build-type2-runtime.sh"
RUNTIME_SHA256="$("$RUNTIME_SCRIPT" --arch "$ARCH" --print-sha256)"

# 1. The runtime: reuse OTO_TYPE2_RUNTIME if it matches the pin, else build/cache our own.
if [ -n "${OTO_TYPE2_RUNTIME:-}" ] && "$RUNTIME_SCRIPT" --arch "$ARCH" --check "$OTO_TYPE2_RUNTIME"; then
    RUNTIME="$OTO_TYPE2_RUNTIME"
else
    [ -z "${OTO_TYPE2_RUNTIME:-}" ] || warn "OTO_TYPE2_RUNTIME=$OTO_TYPE2_RUNTIME is unusable; building the runtime."
    RUNTIME="$OUT_DIR/runtime-$ARCH"
    "$RUNTIME_SCRIPT" --arch "$ARCH" --out "$RUNTIME"
fi
[ "$(sha256sum "$RUNTIME" | cut -d' ' -f1)" = "$RUNTIME_SHA256" ] || die "$RUNTIME changed under us."

# 2. The binaries.
build_binaries
check_binaries "$BIN_DIR/oto-app" "$BIN_DIR/oto"

# 3. The AppDir.
NAME="Oto-$VERSION-linux-$ARCH.AppImage"
APPIMAGE="$OUT_DIR/$NAME"
APPDIR="$OUT_DIR/Oto.AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR"
echo "==> Assembling ${APPDIR#"$ROOT"/}"
install -m0755 "$PKG/AppRun" "$APPDIR/AppRun"
# shellcheck disable=SC2016 # literal $HERE and $@
grep -qx 'exec "$HERE/usr/bin/oto-app" "$@"' "$APPDIR/AppRun" || die "AppRun must exec oto-app."
install_tree "$APPDIR/usr"
install -m0644 "$PKG/$APP_ID.desktop" "$APPDIR/$APP_ID.desktop"
install -m0644 "$PKG/icons/$APP_ID.svg" "$APPDIR/$APP_ID.svg"
install -m0644 "$PKG/icons/$APP_ID-256.png" "$APPDIR/$APP_ID.png"
ln -s "$APP_ID.png" "$APPDIR/.DirIcon"
check_no_bundled_libs "$APPDIR"
if command -v desktop-file-validate > /dev/null; then
    desktop-file-validate "$APPDIR/$APP_ID.desktop"
fi

# 4. The squashfs, reproducibly: fixed owner, timestamps and sort order.
EPOCH="$(source_date_epoch)"
SQUASHFS="$OUT_DIR/Oto.squashfs"
rm -f "$SQUASHFS"
echo "==> mksquashfs (zstd)"
mksquashfs "$APPDIR" "$SQUASHFS" -comp zstd -Xcompression-level 19 -b 128K \
    -root-owned -all-root -no-xattrs -noappend -no-progress -quiet \
    -mkfs-time "$EPOCH" -all-time "$EPOCH" -reproducible > /dev/null

# 5. runtime + squashfs. The runtime finds the squashfs at the end of its own ELF image.
TMP_IMG="$(mktemp "$OUT_DIR/.$NAME.XXXXXX")"
trap 'rm -f "$TMP_IMG"' EXIT
cat "$RUNTIME" "$SQUASHFS" > "$TMP_IMG"
chmod 0755 "$TMP_IMG"
mv -f "$TMP_IMG" "$APPIMAGE"
rm -f "$SQUASHFS"

# 6. Verify: ELF + type-2 magic, mode, the runtime prefix, and the payload round-trips.
is_elf "$APPIMAGE" || die "$APPIMAGE is not ELF."
[ "$(dd if="$APPIMAGE" bs=1 skip=8 count=3 2> /dev/null | od -An -tx1 | tr -d ' \n')" = 414902 ] ||
    die "$APPIMAGE lacks the AppImage type-2 magic (AI\\x02 at offset 8)."
[ "$(stat -c %a "$APPIMAGE")" = 755 ] || die "$APPIMAGE is not mode 0755."
RUNTIME_SIZE="$(stat -c %s "$RUNTIME")"
[ "$(head -c "$RUNTIME_SIZE" "$APPIMAGE" | sha256sum | cut -d' ' -f1)" = "$RUNTIME_SHA256" ] ||
    die "$APPIMAGE does not start with the pinned runtime."
CHECK="$(mktemp -d "$OUT_DIR/.appimage-check.XXXXXX")"
trap 'rm -f "$TMP_IMG"; rm -rf "$CHECK"' EXIT
unsquashfs -q -n -o "$RUNTIME_SIZE" -d "$CHECK/root" "$APPIMAGE" > /dev/null ||
    die "can't read the squashfs back out of $APPIMAGE."
for f in AppRun usr/bin/oto-app usr/bin/oto "$APP_ID.desktop"; do
    [ -f "$CHECK/root/$f" ] || die "$APPIMAGE lacks $f."
done
cmp -s "$CHECK/root/usr/bin/oto-app" "$BIN_DIR/oto-app" || die "packed oto-app differs from $BIN_DIR/oto-app."
check_no_bundled_libs "$CHECK/root"
rm -rf "$APPDIR"

(cd "$OUT_DIR" && sha256sum "$NAME" > "$NAME.sha256")
echo "==> $APPIMAGE"
cat "$APPIMAGE.sha256"
