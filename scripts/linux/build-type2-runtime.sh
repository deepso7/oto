#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Builds the pinned, patched AppImage type2-runtime (runtime-x86_64) that scripts/linux/appimage.sh
# prepends to the squashfs, and checks it against the pinned SHA-256. The patch
# (packaging/linux/type2-runtime-oto-appimage-fd.patch) hands the exact backing-image fd the FUSE
# daemon mounts to the payload as OTO_APPIMAGE_FD. See packaging/linux/README.md and Plan 0005,
# Decision 6.
#
#   scripts/linux/build-type2-runtime.sh                     build into target/linux/runtime-x86_64
#   scripts/linux/build-type2-runtime.sh --out <path>        build into <path> (or RUNTIME_PATH=<path>)
#   scripts/linux/build-type2-runtime.sh --check <path>      only check <path>'s SHA-256, never build
#   scripts/linux/build-type2-runtime.sh --force             rebuild even if the output already matches
#
# If the output path already holds a file with the pinned SHA-256, nothing is built (cache hit), so
# CI can cache the file and tests can call this freely. Needs docker (run as a user in the docker
# group), git and sha256sum. Scratch files go under ${TMPDIR:-/tmp} and are always removed.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PATCH="$ROOT/packaging/linux/type2-runtime-oto-appimage-fd.patch"

# The Phase 0B recipe. Changing any of these changes the runtime: update EXPECTED_SHA256 with it.
UPSTREAM_REPO="https://github.com/AppImage/type2-runtime"
UPSTREAM_COMMIT="fedfad51acc2860b2916a1eef32ba4a500ff31ef"
BASE_IMAGE="alpine:3.21@sha256:bc21487101ae47172509130ee1092cc273a831968d64b617776d1f69c81e42ab"
VERSION_STRING="https://github.com/AppImage/type2-runtime/commit/fedfad5-oto1"
EXPECTED_SHA256="55e46503341d279b233dc202010c640bf901437d6b18b01a4cd4a01c1d5fc3eb"
BUILD_IMAGE="oto-type2-runtime-build:${UPSTREAM_COMMIT:0:7}-oto1"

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

OUT="${RUNTIME_PATH:-${CARGO_TARGET_DIR:-$ROOT/target}/linux/runtime-x86_64}"
FORCE=0
CHECK=""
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
        --print-sha256)
            echo "$EXPECTED_SHA256"
            exit 0
            ;;
        -h | --help) usage ;;
        *) usage ;;
    esac
done

if [ -n "$CHECK" ]; then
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

[ "$(uname -m)" = x86_64 ] || echo "warning: building linux/amd64 on $(uname -m) needs binfmt emulation." >&2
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
docker build --platform linux/amd64 -t "$BUILD_IMAGE" -f "$DOCKERFILE" "$SRC"

echo "==> Building runtime-x86_64"
# Upstream's scripts/build-runtime.sh, run the way scripts/docker/build-with-docker.sh runs it:
# as the calling user, with the source at /ws and the output in /ws/out.
docker run --rm --platform linux/amd64 -u "$(id -u):$(id -g)" \
    -w /ws -v "$SRC":/ws -v "$BUILT":/ws/out \
    "$BUILD_IMAGE" bash scripts/build-runtime.sh

RUNTIME="$BUILT/runtime-x86_64"
[ -f "$RUNTIME" ] || die "the build did not produce runtime-x86_64."
GOT="$(sha256_of "$RUNTIME")"
if [ "$GOT" != "$EXPECTED_SHA256" ]; then
    die "runtime-x86_64 is not reproducible: sha256 $GOT, want $EXPECTED_SHA256.
       Upstream packages in the Alpine image may have moved; investigate before changing the pin."
fi
# ELF + AppImage type-2 magic at offset 8 ('AI' 0x02).
[ "$(head -c 4 "$RUNTIME" | od -An -tx1 | tr -d ' \n')" = 7f454c46 ] || die "runtime-x86_64 is not ELF."
[ "$(dd if="$RUNTIME" bs=1 skip=8 count=3 2> /dev/null | od -An -tx1 | tr -d ' \n')" = 414902 ] ||
    die "runtime-x86_64 lacks the AppImage type-2 magic."

mkdir -p "$(dirname "$OUT")"
TMP_OUT="$(mktemp "$(dirname "$OUT")/.runtime-x86_64.XXXXXX")"
install -m 0755 "$RUNTIME" "$TMP_OUT"
mv -f "$TMP_OUT" "$OUT"
echo "==> $OUT ($EXPECTED_SHA256)"
