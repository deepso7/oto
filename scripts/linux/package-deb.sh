#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Builds target/linux/oto_<version>_<amd64|arm64>.deb (+ .sha256) for the host's architecture
# with cargo-deb from oto-app's [package.metadata.deb], then checks the package's metadata and
# contents. See packaging/linux/README.md.
#
#   scripts/linux/package-deb.sh                          build the binaries, then the .deb
#   OTO_OFFICIAL_BUILD=1 scripts/linux/package-deb.sh     release CI build
#   SKIP_BUILD=1 scripts/linux/package-deb.sh             use binaries already in target/release
#   scripts/linux/package-deb.sh --verify <file.deb>      only check an existing .deb
#
# Needs cargo-deb (cargo install cargo-deb --locked) and dpkg-deb. The .deb must install
# /usr/bin/oto-app, /usr/bin/oto, the desktop entry, the AppStream metainfo and the hicolor icons,
# depend on the system PipeWire library (>= 1.0) and recommend Mesa's Vulkan drivers. It must
# not ship a shared library: PipeWire, glibc, Mesa, Vulkan, Wayland and X11 come from the distro.
set -euo pipefail

# shellcheck source=scripts/linux/common.sh
. "$(dirname "$0")/common.sh"

PIPEWIRE_DEP='libpipewire-0.3-0t64 (>= 1.0) | libpipewire-0.3-0 (>= 1.0)'

verify_deb() {
    local deb="$1" info contents s f want missing=()
    command -v dpkg-deb > /dev/null || die "dpkg-deb is required."
    [ -f "$deb" ] || die "$deb does not exist."
    echo "==> Verifying $(basename "$deb")"
    info="$(dpkg-deb -I "$deb")"
    contents="$(dpkg-deb -c "$deb")"
    field() { dpkg-deb -f "$deb" "$1"; }

    [ "$(field Package)" = oto ] || die "Package is '$(field Package)', want 'oto'."
    [ "$(field Architecture)" = "$DEB_ARCH" ] || die "Architecture is '$(field Architecture)', want '$DEB_ARCH'."
    [[ "$(field Version)" == "$VERSION" || "$(field Version)" == "$VERSION"-* ]] ||
        die "Version is '$(field Version)', want '$VERSION'."
    # Depends is a comma-separated list; the PipeWire alternative must be one whole entry.
    awk -v want="$PIPEWIRE_DEP" 'BEGIN { RS = ","; found = 0 }
        { gsub(/^[ \n]+|[ \n]+$/, ""); if ($0 == want) found = 1 } END { exit !found }' \
        <<< "$(field Depends)" || die "Depends lacks '$PIPEWIRE_DEP' (got '$(field Depends)')."
    [[ ",$(field Recommends | tr -d ' ')," == *",mesa-vulkan-drivers,"* ]] ||
        die "Recommends lacks mesa-vulkan-drivers (got '$(field Recommends)')."

    want=(
        ./usr/bin/oto-app
        ./usr/bin/oto
        "./usr/share/applications/$APP_ID.desktop"
        "./usr/share/metainfo/$APP_ID.metainfo.xml"
        "./usr/share/icons/hicolor/scalable/apps/$APP_ID.svg"
    )
    for s in "${ICON_SIZES[@]}"; do
        want+=("./usr/share/icons/hicolor/${s}x${s}/apps/$APP_ID.png")
    done
    for f in "${want[@]}"; do
        grep -Eq "[[:space:]]${f//./\\.}\$" <<< "$contents" || missing+=("$f")
    done
    [ "${#missing[@]}" -eq 0 ] || die "$(basename "$deb") lacks: ${missing[*]}"
    grep -Eq '^-rwxr-xr-x .* \./usr/bin/oto-app$' <<< "$contents" || die "/usr/bin/oto-app is not 0755."
    grep -Eq '^-rwxr-xr-x .* \./usr/bin/oto$' <<< "$contents" || die "/usr/bin/oto is not 0755."
    if grep -Eq '\.so(\.[0-9.]+)?$' <<< "$contents"; then
        grep -E '\.so(\.[0-9.]+)?$' <<< "$contents" >&2
        die "$(basename "$deb") ships a shared library."
    fi
    if grep -Eq '/(spa-0\.2|pipewire-0\.3|dri)/' <<< "$contents"; then
        die "$(basename "$deb") ships PipeWire/SPA or Mesa plugin dirs."
    fi
    echo "$info" | sed -n '/^ Package:/,$p' | sed 's/^/    /'
    echo "==> $(basename "$deb") OK"
}

if [ "${1:-}" = --verify ]; then
    [ $# -eq 2 ] || die "usage: $0 --verify <file.deb>"
    verify_deb "$2"
    exit 0
fi
[ $# -eq 0 ] || die "usage: $0 [--verify <file.deb>]"

command -v cargo-deb > /dev/null || cargo deb --version > /dev/null 2>&1 ||
    die "cargo-deb is required: cargo install cargo-deb --locked"
command -v dpkg-deb > /dev/null || die "dpkg-deb is required."
grep -q '^\[package\.metadata\.deb\]' "$ROOT/crates/oto-app/Cargo.toml" ||
    die "crates/oto-app/Cargo.toml has no [package.metadata.deb] section (Plan 0005, Phase 4)."

build_binaries
check_binaries "$BIN_DIR/oto-app" "$BIN_DIR/oto"

DEB="$OUT_DIR/oto_${VERSION}_${DEB_ARCH}.deb"
mkdir -p "$OUT_DIR"
rm -f "$DEB"
echo "==> cargo deb"
# --no-build: the binaries above are the ones that were checked. --no-strip: cargo already strips
# release builds per the workspace profile, and we package exactly what was checked.
(cd "$ROOT" && cargo deb -p oto-app --no-build --no-strip --output "$DEB")
verify_deb "$DEB"

# The packaged binaries must be the ones whose linkage was checked.
CHECK="$(mktemp -d "$OUT_DIR/.deb-check.XXXXXX")"
trap 'rm -rf "$CHECK"' EXIT
dpkg-deb -x "$DEB" "$CHECK"
cmp -s "$CHECK/usr/bin/oto-app" "$BIN_DIR/oto-app" || die "packaged oto-app differs from $BIN_DIR/oto-app."
cmp -s "$CHECK/usr/bin/oto" "$BIN_DIR/oto" || die "packaged oto differs from $BIN_DIR/oto."
check_no_bundled_libs "$CHECK"

(cd "$OUT_DIR" && sha256sum "$(basename "$DEB")" > "$(basename "$DEB").sha256")
echo "==> $DEB"
cat "$DEB.sha256"
