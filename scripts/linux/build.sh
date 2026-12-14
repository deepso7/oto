#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Builds the release oto-app and oto binaries for Linux on the host's architecture (x86_64 or
# aarch64), checks that they link only against system libraries (PipeWire, glibc, the GPU and
# windowing stacks come from the user's distro), and writes
# target/linux/oto-<version>-linux-<arch>.tar.gz (+ .sha256). See packaging/linux/README.md.
#
#   scripts/linux/build.sh                        local build
#   OTO_OFFICIAL_BUILD=1 scripts/linux/build.sh   release CI build (self-update enabled, glibc <= 2.39 enforced)
#   SKIP_BUILD=1 scripts/linux/build.sh           package binaries already in target/release
#
# Build on Ubuntu 24.04 for release: the binaries then need glibc <= 2.39 (MAX_GLIBC). Build deps:
# libpipewire-0.3-dev libclang-dev pkg-config. The tarball layout:
#
#   oto-<version>-linux-<arch>/
#     bin/oto-app  bin/oto
#     share/applications/dev.oto.app.desktop
#     share/metainfo/dev.oto.app.metainfo.xml
#     share/icons/hicolor/{16x16,...,512x512,scalable}/apps/dev.oto.app.{png,svg}
#     share/doc/oto/{LICENSE-MIT,LICENSE-APACHE,THIRD_PARTY_NOTICES.md}
#     README.md
set -euo pipefail

# shellcheck source=scripts/linux/common.sh
. "$(dirname "$0")/common.sh"

for tool in readelf objdump ldd tar gzip sha256sum; do
    command -v "$tool" > /dev/null || die "$tool is required."
done

build_binaries
check_binaries "$BIN_DIR/oto-app" "$BIN_DIR/oto"

NAME="oto-$VERSION-linux-$ARCH"
STAGE="$OUT_DIR/stage"
TARBALL="$OUT_DIR/$NAME.tar.gz"
rm -rf "$STAGE"
mkdir -p "$STAGE/$NAME"

echo "==> Staging $NAME"
install_tree "$STAGE/$NAME"
cat > "$STAGE/$NAME/README.md" << EOF
# Oto $VERSION for Linux ($ARCH)

Needs PipeWire >= 1.0 and glibc >= 2.39 (Ubuntu 24.04, Fedora 40 or newer) and a Vulkan driver
(Ubuntu/Debian: mesa-vulkan-drivers). Install for your user:

    cp -r bin share ~/.local/
    update-desktop-database ~/.local/share/applications 2> /dev/null || true

Then run \`oto-app\` (or Oto from your app menu) and pick "Oto Microphone" in your call app.
More: https://github.com/deepso7/oto/blob/main/packaging/linux/README.md
EOF
check_no_bundled_libs "$STAGE/$NAME"

echo "==> Writing $TARBALL"
EPOCH="$(source_date_epoch)"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$EPOCH" \
    --pax-option=exthdr.name=%d/PaxHeaders/%f,delete=atime,delete=ctime \
    -C "$STAGE" -cf - "$NAME" | gzip -n -9 > "$TARBALL.tmp"
mv -f "$TARBALL.tmp" "$TARBALL"
(cd "$OUT_DIR" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")

# Re-check what actually went into the archive.
LISTING="$(tar -tzf "$TARBALL")"
grep -qx "$NAME/bin/oto-app" <<< "$LISTING" || die "$TARBALL lacks bin/oto-app."
grep -qx "$NAME/bin/oto" <<< "$LISTING" || die "$TARBALL lacks bin/oto."
if grep -Eq '\.so(\.|$)' <<< "$LISTING"; then
    die "$TARBALL contains a shared library."
fi
rm -rf "$STAGE"

echo "==> $TARBALL"
cat "$TARBALL.sha256"
