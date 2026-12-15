#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# The signed index of the apt repository at https://tryo.to/apt, for one release. The index files
# are release assets; web/lib/apt.ts serves them from the latest release and sends pool/ requests
# to the .deb files on GitHub Releases. See packaging/linux/README.md, "apt repository".
#
#   scripts/linux/apt-repo.sh build --tag vX.Y.Z --out <dir> [--pubkey <file>] <deb>...
#       Write apt-Packages-<arch> (one per .deb architecture), apt-Release, apt-InRelease and
#       apt-Release.gpg into <dir>, signed with the ASCII-armored secret key in
#       OTO_APT_SIGNING_KEY, which must be the key in --pubkey. Then verify them.
#   scripts/linux/apt-repo.sh verify --tag vX.Y.Z --dir <dir> [--pubkey <file>] <deb>...
#       Check those files: both signatures by --pubkey, InRelease signs exactly Release, Release
#       lists exactly the Packages files with their sizes and SHA-256s, and the Packages files
#       list exactly the given .debs, each with its size and SHA-256.
#   scripts/linux/apt-repo.sh tree --tag vX.Y.Z --dir <dir> --out <tree> <deb>...
#       Lay the files out as tryo.to/apt serves them (dists/stable/..., pool/vX.Y.Z/*.deb), to
#       test with apt over plain HTTP.
#
# --pubkey defaults to web/public/apt/oto.gpg, the key published at https://tryo.to/apt/oto.gpg.
# Needs apt-ftparchive (apt-utils), dpkg-deb, gpg, gpgv and sha256sum.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SUITE=stable
COMPONENT=main

die() {
    echo "error: $*" >&2
    exit 1
}

usage() {
    sed -n '/^#   /,/^# --pubkey/{/^# --pubkey/d;s/^# \{0,1\}//;p}' "$0" >&2
    exit 2
}

[ $# -ge 1 ] || usage
CMD="$1"
shift
TAG=""
OUT=""
DIR=""
PUBKEY="$ROOT/web/public/apt/oto.gpg"
DEBS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --tag) TAG="${2:?}"; shift 2 ;;
        --out) OUT="${2:?}"; shift 2 ;;
        --dir) DIR="${2:?}"; shift 2 ;;
        --pubkey) PUBKEY="${2:?}"; shift 2 ;;
        -h | --help) usage ;;
        -*) usage ;;
        *) DEBS+=("$1"); shift ;;
    esac
done
[[ "$TAG" =~ ^v([0-9]+\.[0-9]+\.[0-9]+)$ ]] || die "--tag must be vX.Y.Z (got '$TAG')."
VERSION="${BASH_REMATCH[1]}"
[ "${#DEBS[@]}" -gt 0 ] || die "no .deb files given."
[ -f "$PUBKEY" ] || die "no public key at $PUBKEY."
for tool in apt-ftparchive dpkg-deb gpg gpgv sha256sum; do
    command -v "$tool" > /dev/null || die "$tool is required (apt-utils, dpkg, gnupg, coreutils)."
done

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
# Never the user's keyring: every gpg call below gets a private, empty home.
export GNUPGHOME="$WORK/gnupg"
mkdir -m 700 "$GNUPGHOME"

sha256() { sha256sum "$1" | cut -d ' ' -f 1; }
size() { stat -c %s "$1"; }

# Every .deb is oto at the tag's version, one per architecture. Prints its Debian architecture.
deb_arch() {
    local deb="$1" arch
    [ -f "$deb" ] || die "$deb does not exist."
    [ "$(dpkg-deb -f "$deb" Package)" = oto ] || die "$deb is not the oto package."
    # cargo-deb adds a Debian revision (0.1.0-1).
    [[ "$(dpkg-deb -f "$deb" Version)" =~ ^${VERSION//./\\.}(-[0-9A-Za-z.+~]+)?$ ]] ||
        die "$deb is version $(dpkg-deb -f "$deb" Version), not $VERSION."
    arch="$(dpkg-deb -f "$deb" Architecture)"
    [ "$(basename "$deb")" = "oto_${VERSION}_$arch.deb" ] ||
        die "$deb should be named oto_${VERSION}_$arch.deb."
    echo "$arch"
}
ARCHES=()
for deb in "${DEBS[@]}"; do
    arch="$(deb_arch "$deb")"
    [[ " ${ARCHES[*]} " != *" $arch "* ]] || die "two .debs for $arch."
    ARCHES+=("$arch")
done
mapfile -t ARCHES < <(printf '%s\n' "${ARCHES[@]}" | sort)
INDEX_FILES=(apt-Release apt-InRelease apt-Release.gpg)
for arch in "${ARCHES[@]}"; do INDEX_FILES+=("apt-Packages-$arch"); done

# The fingerprint of the single primary key in a keyring file.
key_fpr() {
    local fprs
    fprs="$(gpg --batch --with-colons --show-keys "$1" 2> /dev/null | awk -F: '/^pub:/ { p = 1; next } p && /^fpr:/ { print $10; p = 0 }')"
    [ "$(wc -l <<< "$fprs")" = 1 ] && [ -n "$fprs" ] || die "$1 must hold exactly one key."
    echo "$fprs"
}

# The tree apt sees, built from the flat files in <dir>.
layout() {
    local dir="$1" tree="$2" arch deb
    mkdir -p "$tree/dists/$SUITE" "$tree/pool/$TAG"
    for f in Release InRelease Release.gpg; do
        cp "$dir/apt-$f" "$tree/dists/$SUITE/$f"
    done
    for arch in "${ARCHES[@]}"; do
        mkdir -p "$tree/dists/$SUITE/$COMPONENT/binary-$arch"
        cp "$dir/apt-Packages-$arch" "$tree/dists/$SUITE/$COMPONENT/binary-$arch/Packages"
    done
    for deb in "${DEBS[@]}"; do
        cp "$deb" "$tree/pool/$TAG/"
    done
}

verify() {
    local dir="$1" f arch deb name want got section
    for f in "${INDEX_FILES[@]}"; do
        [ -f "$dir/$f" ] || die "missing $dir/$f."
    done
    # gpgv takes a binary keyring; --pubkey may also be ASCII-armored.
    if grep -q '^-----BEGIN PGP PUBLIC KEY BLOCK-----' "$PUBKEY"; then
        gpg --batch --yes --dearmor -o "$WORK/keyring.gpg" < "$PUBKEY"
    else
        cp "$PUBKEY" "$WORK/keyring.gpg"
    fi
    gpgv --quiet --keyring "$WORK/keyring.gpg" "$dir/apt-Release.gpg" "$dir/apt-Release" 2> /dev/null ||
        die "apt-Release.gpg is not a good signature of apt-Release by $PUBKEY."
    gpgv --quiet --keyring "$WORK/keyring.gpg" --output "$WORK/inrelease.txt" "$dir/apt-InRelease" 2> /dev/null ||
        die "apt-InRelease is not signed by $PUBKEY."
    cmp -s "$WORK/inrelease.txt" "$dir/apt-Release" || die "apt-InRelease does not sign apt-Release."

    grep -qx "Suite: $SUITE" "$dir/apt-Release" || die "apt-Release is not for suite $SUITE."
    grep -qx "Architectures: ${ARCHES[*]}" "$dir/apt-Release" ||
        die "apt-Release does not list Architectures: ${ARCHES[*]}."
    # The SHA256 section lists exactly binary-<arch>/Packages for each architecture.
    section="$(awk '/^SHA256:/ { p = 1; next } /^[^ ]/ { p = 0 } p { print $1, $2, $3 }' "$dir/apt-Release" | sort)"
    want="$(for arch in "${ARCHES[@]}"; do
        f="$dir/apt-Packages-$arch"
        echo "$(sha256 "$f") $(size "$f") $COMPONENT/binary-$arch/Packages"
    done | sort)"
    [ "$section" = "$want" ] || die "apt-Release's SHA256 list doesn't match the Packages files:
$section
want:
$want"

    for arch in "${ARCHES[@]}"; do
        f="$dir/apt-Packages-$arch"
        [ "$(grep -c '^Package: ' "$f")" = 1 ] || die "apt-Packages-$arch must list exactly one package."
        for deb in "${DEBS[@]}"; do
            [ "$(dpkg-deb -f "$deb" Architecture)" = "$arch" ] || continue
            name="$(basename "$deb")"
            got="$(awk '/^Filename: / { fn = $2 } /^Size: / { s = $2 } /^SHA256: / { h = $2 } END { print fn, s, h }' "$f")"
            [ "$got" = "pool/$TAG/$name $(size "$deb") $(sha256 "$deb")" ] ||
                die "apt-Packages-$arch describes '$got', not $name."
        done
    done
    echo "==> apt index for $TAG OK (${ARCHES[*]}, key $(key_fpr "$PUBKEY"))"
}

build() {
    local out="$1" tree="$WORK/tree" arch fpr want_fpr
    [ -n "${OTO_APT_SIGNING_KEY:-}" ] || die "OTO_APT_SIGNING_KEY is not set."
    mkdir -p "$out" "$tree/pool/$TAG"
    for deb in "${DEBS[@]}"; do cp "$deb" "$tree/pool/$TAG/"; done

    for arch in "${ARCHES[@]}"; do
        mkdir -p "$tree/dists/$SUITE/$COMPONENT/binary-$arch"
        (cd "$tree" && apt-ftparchive --arch "$arch" packages "pool/$TAG") \
            > "$tree/dists/$SUITE/$COMPONENT/binary-$arch/Packages"
    done
    # Release covers only the Packages files under dists/stable. No Valid-Until: the index is
    # only re-signed on release, which can be months apart.
    (cd "$tree/dists/$SUITE" && apt-ftparchive \
        -o APT::FTPArchive::Release::Origin=Oto \
        -o APT::FTPArchive::Release::Label=Oto \
        -o APT::FTPArchive::Release::Suite="$SUITE" \
        -o APT::FTPArchive::Release::Codename="$SUITE" \
        -o APT::FTPArchive::Release::Architectures="${ARCHES[*]}" \
        -o APT::FTPArchive::Release::Components="$COMPONENT" \
        -o APT::FTPArchive::Release::Description="Oto $VERSION, noise-cancelling virtual microphone" \
        -o APT::FTPArchive::MD5=false -o APT::FTPArchive::SHA1=false -o APT::FTPArchive::SHA512=false \
        release .) > "$WORK/Release"

    gpg --batch --quiet --import <<< "$OTO_APT_SIGNING_KEY" 2> /dev/null ||
        die "OTO_APT_SIGNING_KEY is not an importable secret key."
    fpr="$(gpg --batch --with-colons --list-secret-keys | awk -F: '/^sec:/ { p = 1; next } p && /^fpr:/ { print $10; exit }')"
    want_fpr="$(key_fpr "$PUBKEY")"
    [ "$fpr" = "$want_fpr" ] || die "OTO_APT_SIGNING_KEY is key ${fpr:-none}, but $PUBKEY is $want_fpr."
    local sign=(gpg --batch --yes --quiet --pinentry-mode loopback --passphrase '' --local-user "$fpr" --digest-algo SHA512)
    "${sign[@]}" --clearsign -o "$WORK/InRelease" "$WORK/Release"
    "${sign[@]}" --armor --detach-sign -o "$WORK/Release.gpg" "$WORK/Release"

    cp "$WORK/Release" "$out/apt-Release"
    cp "$WORK/InRelease" "$out/apt-InRelease"
    cp "$WORK/Release.gpg" "$out/apt-Release.gpg"
    for arch in "${ARCHES[@]}"; do
        cp "$tree/dists/$SUITE/$COMPONENT/binary-$arch/Packages" "$out/apt-Packages-$arch"
    done
    verify "$out"
}

case "$CMD" in
    build)
        [ -n "$OUT" ] || die "build needs --out <dir>."
        build "$OUT"
        ;;
    verify)
        [ -n "$DIR" ] || die "verify needs --dir <dir>."
        verify "$DIR"
        ;;
    tree)
        [ -n "$DIR" ] && [ -n "$OUT" ] || die "tree needs --dir <dir> and --out <tree>."
        verify "$DIR"
        layout "$DIR" "$OUT"
        echo "==> $OUT"
        ;;
    *) usage ;;
esac
