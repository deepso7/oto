#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Builds the pinned, patched AppImage type2-runtime (runtime-<arch>, x86_64 or aarch64) that
# scripts/linux/appimage.sh prepends to the squashfs, and checks it against that architecture's
# pinned SHA-256. The patch
# (packaging/linux/type2-runtime-oto-appimage-fd.patch) hands the exact backing-image fd the FUSE
# daemon mounts to the payload as OTO_APPIMAGE_FD. See packaging/linux/README.md and Plan 0005,
# Decision 6.
#
#   scripts/linux/build-type2-runtime.sh                     build into target/linux/runtime-<arch>
#   scripts/linux/build-type2-runtime.sh --out <path>        build into <path> (or RUNTIME_PATH=<path>)
#   scripts/linux/build-type2-runtime.sh --check <path>      only check <path>'s SHA-256, never build
#   scripts/linux/build-type2-runtime.sh --force             rebuild even if the output already matches
#   scripts/linux/build-type2-runtime.sh --arch <arch>       x86_64 or aarch64 (default: this host's)
#   scripts/linux/build-type2-runtime.sh --print-sha256      print the pinned SHA-256 for <arch>
#
# If the output path already holds a file with the pinned SHA-256, nothing is built (cache hit), so
# CI can cache the file and tests can call this freely. Needs docker (run as a user in the docker
# group), git and sha256sum. Build each architecture natively: another architecture needs QEMU
# binfmt emulation, which works but is slow. Scratch files go under ${TMPDIR:-/tmp} and are always removed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PATCH="$ROOT/packaging/linux/type2-runtime-oto-appimage-fd.patch"

# The Phase 0B recipe. Changing any of these changes the runtimes: update every pinned SHA-256
# below with it. BASE_IMAGE is a multi-architecture index; Docker picks the variant for --arch.
UPSTREAM_REPO="https://github.com/AppImage/type2-runtime"
UPSTREAM_COMMIT="fedfad51acc2860b2916a1eef32ba4a500ff31ef"
BASE_IMAGE="alpine:3.21@sha256:bc21487101ae47172509130ee1092cc273a831968d64b617776d1f69c81e42ab"
VERSION_STRING="https://github.com/AppImage/type2-runtime/commit/fedfad5-oto1"
# The pinned runtime per architecture.
EXPECTED_SHA256_X86_64="55e46503341d279b233dc202010c640bf901437d6b18b01a4cd4a01c1d5fc3eb"
# Not pinned yet: a build prints its SHA-256 and fails until it is recorded here.
EXPECTED_SHA256_AARCH64=""

die() {
    echo "error: $*" >&2
    exit 1
}

usage() {
    sed -n '/^#   /s/^# *//p' "$0" >&2
    exit 2
}

sha256_of() {
    sha256sum "$1" | cut -d' ' -f1
}

matches() {
    [ -f "$1" ] && [ ! -L "$1" ] && [ "$(sha256_of "$1")" = "$EXPECTED_SHA256" ]
}

ARCH="$(uname -m)"
OUT="${RUNTIME_PATH:-}"
FORCE=0
CHECK=""
PRINT=0
while [ $# -gt 0 ]; do
    case "$1" in
        --out)
            [ $# -ge 2 ] || usage
            OUT="$2"
            shift 2
            ;;
        --out=*)
            OUT="${1#--out=}"
            shift
            ;;
        --check)
            [ $# -ge 2 ] || usage
            CHECK="$2"
            shift 2
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --arch)
            [ $# -ge 2 ] || usage
            ARCH="$2"
            shift 2
            ;;
        --arch=*)
            ARCH="${1#--arch=}"
            shift
            ;;
        --print-sha256)
            PRINT=1
            shift
            ;;
        -h | --help) usage ;;
        *) usage ;;
    esac
done

case "$ARCH" in
    x86_64)
        DOCKER_PLATFORM=linux/amd64
        EXPECTED_SHA256="$EXPECTED_SHA256_X86_64"
        ;;
    aarch64)
        DOCKER_PLATFORM=linux/arm64
        EXPECTED_SHA256="$EXPECTED_SHA256_AARCH64"
        ;;
    *) die "unsupported architecture '$ARCH' (x86_64 or aarch64)." ;;
esac
RUNTIME_NAME="runtime-$ARCH"
BUILD_IMAGE="oto-type2-runtime-build:${UPSTREAM_COMMIT:0:7}-oto1-$ARCH"
OUT="${OUT:-${CARGO_TARGET_DIR:-$ROOT/target}/linux/$RUNTIME_NAME}"

if [ "$PRINT" -eq 1 ]; then
    [ -n "$EXPECTED_SHA256" ] || die "no $RUNTIME_NAME is pinned yet (EXPECTED_SHA256_${ARCH^^} in $0)."
    echo "$EXPECTED_SHA256"
    exit 0
fi

if [ -n "$CHECK" ]; then
    [ -n "$EXPECTED_SHA256" ] || die "no $RUNTIME_NAME is pinned yet (EXPECTED_SHA256_${ARCH^^} in $0)."
    if matches "$CHECK"; then
        echo "==> $CHECK matches the pinned type2-runtime ($EXPECTED_SHA256)"
        exit 0
    fi
    [ -e "$CHECK" ] || die "$CHECK does not exist."
    die "$CHECK is not the pinned type2-runtime (sha256 $(sha256_of "$CHECK"), want $EXPECTED_SHA256)."
fi

[ -n "$OUT" ] || die "empty output path."
if [ "$FORCE" -eq 0 ] && matches "$OUT"; then
    echo "==> $OUT is already the pinned type2-runtime ($EXPECTED_SHA256); not rebuilding"
    exit 0
fi

[ "$(uname -m)" = "$ARCH" ] || echo "warning: building $DOCKER_PLATFORM on $(uname -m) needs binfmt emulation." >&2
for tool in docker git sha256sum; do
    command -v "$tool" > /dev/null || die "$tool is required."
done
docker info > /dev/null 2>&1 || die "can't talk to the Docker daemon (is it running, and are you in the docker group?)."
[ -f "$PATCH" ] || die "missing $PATCH."

mkdir -p "${TMPDIR:-/tmp}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/oto-type2-runtime.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
SRC="$WORK/src"
BUILT="$WORK/out"
mkdir -p "$SRC" "$BUILT"

echo "==> Fetching $UPSTREAM_REPO at $UPSTREAM_COMMIT"
git -C "$SRC" init -q
git -C "$SRC" fetch -q --depth 1 "$UPSTREAM_REPO" "$UPSTREAM_COMMIT"
git -C "$SRC" -c advice.detachedHead=false checkout -q FETCH_HEAD
[ "$(git -C "$SRC" rev-parse HEAD)" = "$UPSTREAM_COMMIT" ] || die "fetched the wrong commit."

echo "==> Applying $(basename "$PATCH")"
git -C "$SRC" apply --check "$PATCH" || die "the patch no longer applies to $UPSTREAM_COMMIT."
git -C "$SRC" apply "$PATCH"
printf '%s\n' "$VERSION_STRING" > "$SRC/src/runtime/version"

# Pin the build container's base image by digest. Upstream's Dockerfile says `FROM alpine:3.21`;
# refuse anything else so a silent upstream change can't slip through.
DOCKERFILE="$SRC/scripts/docker/Dockerfile"
[ "$(head -n 1 "$DOCKERFILE")" = "FROM alpine:3.21" ] || die "unexpected first line in upstream Dockerfile: $(head -n 1 "$DOCKERFILE")"
sed -i "1s|.*|FROM $BASE_IMAGE|" "$DOCKERFILE"

echo "==> Building the build container ($BUILD_IMAGE)"
docker build --platform "$DOCKER_PLATFORM" -t "$BUILD_IMAGE" -f "$DOCKERFILE" "$SRC"

echo "==> Building $RUNTIME_NAME"
# Upstream's scripts/build-runtime.sh, run the way scripts/docker/build-with-docker.sh runs it:
# as the calling user, with the source at /ws and the output in /ws/out.
docker run --rm --platform "$DOCKER_PLATFORM" -u "$(id -u):$(id -g)" \
    -w /ws -v "$SRC":/ws -v "$BUILT":/ws/out \
    "$BUILD_IMAGE" bash scripts/build-runtime.sh

RUNTIME="$BUILT/$RUNTIME_NAME"
[ -f "$RUNTIME" ] || die "the build did not produce $RUNTIME_NAME."
# ELF + AppImage type-2 magic at offset 8 ('AI' 0x02).
[ "$(head -c 4 "$RUNTIME" | od -An -tx1 | tr -d ' \n')" = 7f454c46 ] || die "$RUNTIME_NAME is not ELF."
[ "$(dd if="$RUNTIME" bs=1 skip=8 count=3 2> /dev/null | od -An -tx1 | tr -d ' \n')" = 414902 ] ||
    die "$RUNTIME_NAME lacks the AppImage type-2 magic."
GOT="$(sha256_of "$RUNTIME")"
if [ -z "$EXPECTED_SHA256" ]; then
    die "$RUNTIME_NAME built with sha256 $GOT, but none is pinned yet. Build it again (--force) on
       another machine; if both match, set EXPECTED_SHA256_${ARCH^^}=\"$GOT\" in $0."
fi
if [ "$GOT" != "$EXPECTED_SHA256" ]; then
    die "$RUNTIME_NAME is not reproducible: sha256 $GOT, want $EXPECTED_SHA256.
       Upstream packages in the Alpine image may have moved; investigate before changing the pin."
fi

mkdir -p "$(dirname "$OUT")"
TMP_OUT="$(mktemp "$(dirname "$OUT")/.$RUNTIME_NAME.XXXXXX")"
install -m 0755 "$RUNTIME" "$TMP_OUT"
mv -f "$TMP_OUT" "$OUT"
echo "==> $OUT ($EXPECTED_SHA256)"
