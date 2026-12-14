# SPDX-License-Identifier: MIT OR Apache-2.0
# Shared helpers for scripts/linux/*.sh. Source it, don't run it:
#   # shellcheck source=scripts/linux/common.sh
#   . "$(dirname "$0")/common.sh"
# shellcheck shell=bash
# shellcheck disable=SC2034 # ROOT, PKG, ARCH, OUT_DIR, ... are used by the sourcing scripts

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PKG="$ROOT/packaging/linux"
APP_ID="dev.oto.app"
# Every architecture Linux releases ship for. release.yml reads this line from the tag's tree to
# pick its build matrix, so keep it a single quoted, space-separated list.
LINUX_ARCHES="x86_64 aarch64"
# Packages are built natively: the host's architecture is the one being packaged.
ARCH="$(uname -m)"
# Newest glibc symbol version the release binaries may need (Ubuntu 24.04 ships 2.39). Enforced for
# OTO_OFFICIAL_BUILD=1, warned about otherwise (a local build on a newer distro needs more).
MAX_GLIBC="${MAX_GLIBC:-2.39}"
# Hicolor sizes shipped as PNG (plus scalable SVG). 16 and 32 come from oto-icon-small.svg.
ICON_SIZES=(16 32 48 64 128 256 512)

die() {
    echo "error: $*" >&2
    exit 1
}

warn() {
    echo "warning: $*" >&2
}

[ "$(id -u)" -ne 0 ] || die "run this as yourself, not as root."
[ "$(uname -s)" = Linux ] || die "Linux packaging scripts must run on Linux."

# The Debian architecture name and the standard glibc dynamic loader for ARCH.
case "$ARCH" in
    x86_64)
        DEB_ARCH=amd64
        ELF_INTERP=/lib64/ld-linux-x86-64.so.2
        ;;
    aarch64)
        DEB_ARCH=arm64
        ELF_INTERP=/lib/ld-linux-aarch64.so.1
        ;;
    *) die "unsupported architecture '$ARCH' (Oto ships for: $LINUX_ARCHES)." ;;
esac
[[ " $LINUX_ARCHES " == *" $ARCH "* ]] || die "'$ARCH' is not in LINUX_ARCHES ($LINUX_ARCHES)."

VERSION="$(awk '/^\[workspace\.package\]/ { in_pkg = 1; next } /^\[/ { in_pkg = 0 }
    in_pkg && $1 == "version" { gsub(/"/, "", $3); print $3; exit }' "$ROOT/Cargo.toml")"
[[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "couldn't read the version from Cargo.toml (got '$VERSION')."

# Cargo's real target dir (mbx and CARGO_TARGET_DIR can move it away from $ROOT/target).
target_dir() {
    if [ -n "${CARGO_TARGET_DIR:-}" ]; then
        echo "$CARGO_TARGET_DIR"
        return
    fi
    local dir
    dir="$(cd "$ROOT" && cargo metadata --format-version 1 --no-deps 2> /dev/null |
        sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p')"
    echo "${dir:-$ROOT/target}"
}
TARGET_DIR="$(target_dir)"
OUT_DIR="$TARGET_DIR/linux"
BIN_DIR="$TARGET_DIR/release"

# Builds the release oto-app and oto binaries, unless SKIP_BUILD=1 (then they must already exist).
# OTO_OFFICIAL_BUILD=1 is passed through only when set to exactly 1 (release CI); otherwise it is
# removed so a stray value can't turn a local build into an "official" one.
build_binaries() {
    if [ "${SKIP_BUILD:-0}" = 1 ]; then
        echo "==> Using existing binaries in $BIN_DIR (SKIP_BUILD=1)"
    else
        echo "==> Building oto-app and oto (release${OTO_OFFICIAL_BUILD:+, OTO_OFFICIAL_BUILD=$OTO_OFFICIAL_BUILD})"
        if [ "${OTO_OFFICIAL_BUILD:-}" = 1 ]; then
            (cd "$ROOT" && OTO_OFFICIAL_BUILD=1 cargo build --release --locked -p oto-app -p oto-cli)
        else
            (cd "$ROOT" && env -u OTO_OFFICIAL_BUILD cargo build --release --locked -p oto-app -p oto-cli)
        fi
    fi
    local b
    for b in oto-app oto; do
        [ -x "$BIN_DIR/$b" ] || die "missing $BIN_DIR/$b."
    done
}

# True if the file starts with the ELF magic.
is_elf() {
    [ "$(head -c 4 "$1" 2> /dev/null | od -An -tx1 | tr -d ' \n')" = 7f454c46 ]
}

# Library sonames that must come from the user's system, never from a package: PipeWire and its SPA
# plugins, glibc, the GPU stack (Mesa, Vulkan, GL/EGL, DRM), and the windowing stack (Wayland, X11).
FORBIDDEN_LIB_RE='^(libpipewire-0\.3|libspa-|libc\.so|libm\.so|libpthread|libdl\.so|librt\.so|libresolv|libutil\.so|ld-linux|libgcc_s|libstdc\+\+|libvulkan|libVkLayer|libGL|libEGL|libGLX|libGLdispatch|libOpenGL|libgbm|libdrm|libglapi|libxcb|libX|libxkbcommon|libwayland-)'

# Fails if anything under <dir> is a shared library or a library directory the system must provide.
# Oto ships no shared libraries at all, so any .so (or SPA plugin dir, or Mesa DRI driver) is a bug.
check_no_bundled_libs() {
    local dir="$1" bad=() f name
    while IFS= read -r -d '' f; do
        name="$(basename "$f")"
        case "$f" in
            */spa-0.2/* | */pipewire-0.3/* | */dri/* | */vulkan/icd.d/* | */glvnd/*)
                bad+=("${f#"$dir"/} (system plugin/driver dir)")
                continue
                ;;
        esac
        if [[ "$name" =~ $FORBIDDEN_LIB_RE ]]; then
            bad+=("${f#"$dir"/} (system library)")
        elif [[ "$name" == *.so || "$name" == *.so.* ]]; then
            bad+=("${f#"$dir"/} (bundled shared library)")
        elif [ -f "$f" ] && is_elf "$f" && grep -q 'Type:.*DYN' <<< "$(readelf -h "$f" 2> /dev/null)" &&
            ! grep -q 'INTERP' <<< "$(readelf -l "$f" 2> /dev/null)"; then
            bad+=("${f#"$dir"/} (bundled shared object)")
        fi
    done < <(find "$dir" \( -type f -o -type l \) -print0)
    if [ "${#bad[@]}" -gt 0 ]; then
        printf '  %s\n' "${bad[@]}" >&2
        die "$dir bundles libraries that must come from the system."
    fi
    echo "==> No bundled libraries in ${dir#"$ROOT"/}"
}

# Checks a release binary links only against system libraries: no RPATH/RUNPATH, ARCH's standard
# interpreter (ELF_INTERP), every NEEDED library resolved by ldd to a system path, and no glibc
# symbol version above MAX_GLIBC (fatal when <strict> is 1).
check_binary_links() {
    local bin="$1" strict="$2" needed newest line lib path
    is_elf "$bin" || die "$bin is not an ELF file."
    if grep -Eq '\((RPATH|RUNPATH)\)' <<< "$(readelf -d "$bin")"; then
        die "$bin has an RPATH/RUNPATH; release binaries must use the system library path only."
    fi
    grep -qF "[Requesting program interpreter: $ELF_INTERP]" <<< "$(readelf -l "$bin")" ||
        die "$bin does not use the standard $ELF_INTERP interpreter."
    needed="$(readelf -d "$bin" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p' | tr '\n' ' ')"
    echo "    $(basename "$bin") NEEDED: $needed"
    while IFS= read -r line; do
        case "$line" in
            *"not found"*) die "$(basename "$bin"): unresolved library: ${line%% *} (install it, e.g. libpipewire-0.3-0t64)" ;;
        esac
        if [[ "$line" =~ ^[[:space:]]*([^[:space:]]+)[[:space:]]=\>[[:space:]]([^[:space:]]+) ]]; then
            lib="${BASH_REMATCH[1]}"
            path="${BASH_REMATCH[2]}"
            case "$path" in
                /lib/* | /lib64/* | /usr/lib/* | /usr/lib64/*) ;;
                *) die "$(basename "$bin"): $lib resolves outside the system library dirs: $path" ;;
            esac
        fi
    done < <(ldd "$bin")
    newest="$(objdump -T "$bin" | grep -o 'GLIBC_[0-9][0-9.]*' | sed 's/GLIBC_//' | sort -Vu | tail -n 1)"
    echo "    $(basename "$bin") needs glibc ${newest:-?} (max $MAX_GLIBC)"
    if [ -n "$newest" ] && [ "$(printf '%s\n%s\n' "$newest" "$MAX_GLIBC" | sort -V | tail -n 1)" != "$MAX_GLIBC" ]; then
        if [ "$strict" = 1 ]; then
            die "$(basename "$bin") needs glibc $newest > $MAX_GLIBC; build on Ubuntu 24.04."
        fi
        warn "$(basename "$bin") needs glibc $newest > $MAX_GLIBC; it won't run on Ubuntu 24.04 (fine for local use)."
    fi
}

check_binaries() {
    local strict=0 b
    [ "${OTO_OFFICIAL_BUILD:-}" = 1 ] && strict=1
    [ "${STRICT_GLIBC:-}" = 1 ] && strict=1
    echo "==> Checking linkage (system libraries only)"
    for b in "$@"; do
        check_binary_links "$b" "$strict"
    done
}

# Installs the FHS tree shared by the tarball, AppImage and .deb checks under <prefix>
# (bin/, share/applications, share/metainfo, share/icons/hicolor, share/doc/oto).
install_tree() {
    local prefix="$1" s
    install -Dm0755 "$BIN_DIR/oto-app" "$prefix/bin/oto-app"
    install -Dm0755 "$BIN_DIR/oto" "$prefix/bin/oto"
    install -Dm0644 "$PKG/$APP_ID.desktop" "$prefix/share/applications/$APP_ID.desktop"
    install -Dm0644 "$PKG/$APP_ID.metainfo.xml" "$prefix/share/metainfo/$APP_ID.metainfo.xml"
    install -Dm0644 "$PKG/icons/$APP_ID.svg" "$prefix/share/icons/hicolor/scalable/apps/$APP_ID.svg"
    for s in "${ICON_SIZES[@]}"; do
        install -Dm0644 "$PKG/icons/$APP_ID-$s.png" "$prefix/share/icons/hicolor/${s}x${s}/apps/$APP_ID.png"
    done
    install -Dm0644 -t "$prefix/share/doc/oto" \
        "$ROOT/LICENSE-MIT" "$ROOT/LICENSE-APACHE" "$ROOT/THIRD_PARTY_NOTICES.md"
}

# Deterministic timestamps for archives: the commit time, unless SOURCE_DATE_EPOCH is set.
source_date_epoch() {
    if [ -n "${SOURCE_DATE_EPOCH:-}" ]; then
        echo "$SOURCE_DATE_EPOCH"
    else
        git -C "$ROOT" log -1 --format=%ct 2> /dev/null || echo 0
    fi
}
