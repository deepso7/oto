#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# The `publish` job of .github/workflows/release.yml. Runs under the global
# `oto-release-publish` concurrency lock, on Linux, with the `release` environment's secrets.
# See packaging/macos/README.md, "Releasing from CI", and packaging/linux/README.md.
#
#   TAG                     vX.Y.Z
#   SHA                     the commit validate-tag verified the tag points to
#   DMG_RESULT              result of the `dmg` job (success / skipped / ...)
#   ARTIFACTS               directory holding the `dmg` job's artifact (draft releases only)
#   HAS_LINUX               true if the tag ships Linux packages (its tree has scripts/linux/),
#                           false (the default) for macOS-only releases, e.g. historical tags
#   LINUX_ARCHES            the Linux architectures the tag ships, space-separated (default
#                           x86_64; tags whose scripts/linux/common.sh has LINUX_ARCHES list it)
#   LINUX_RESULT            result of the `linux` job, all architectures (success / skipped / ...)
#   LINUX_ARTIFACTS         directory holding every `linux` job artifact, merged (draft releases
#                           with HAS_LINUX=true only)
#   OTO_SIGN                  path to a built oto-sign
#   OTO_UPDATE_SIGNING_KEY    <key_id>:<base64 seed>[,...] (required for drafts; optional on re-runs)
#   OTO_UPDATE_VERIFY_PUBKEYS <key_id>:<base64 pub>[,...] (optional; used to verify published releases,
#                             including historical releases signed by retired keys, without private seeds)
#   OTO_APT_SIGNING_KEY       ASCII-armored GPG secret key for the apt repository index (required for
#                             drafts with HAS_LINUX=true; its public key is web/public/apt/oto.gpg)
#   HOMEBREW_TAP_TOKEN        token that can push to $HOMEBREW_TAP (optional; no tap update without)
#   HOMEBREW_TAP            owner/name of the tap (default deepso7/homebrew-oto)
#   GITHUB_REPOSITORY, GH_TOKEN  as set by Actions
#
# With HAS_LINUX=true the release also carries, for each of LINUX_ARCHES, the .deb, the AppImage
# and the .tar.gz (each with a .sha256), and update.json lists each AppImage as
# linux-<arch>-appimage next to macos-universal: the macOS manifest and the per-architecture
# Linux fragments (update-payload-linux-<arch>.json) are merged with `oto-sign merge-payload`
# before signing. It also carries the signed index of the apt repository at https://tryo.to/apt
# (apt-Release, apt-InRelease, apt-Release.gpg, apt-Packages-<amd64|arm64>), written by
# scripts/linux/apt-repo.sh from the .debs; tryo.to serves the latest release's copy. Published
# releases from before the apt repository have none, and are re-verified without it.
#
# If the release is still a draft: signs update-payload.json into update.json, uploads all
# assets, verifies them through the API, publishes (marked latest only if it is the newest
# version), then updates the tap. If it is already published (immutable): uploads nothing,
# re-verifies the published assets and envelope, and reconciles the tap. Both paths are safe
# to re-run.
set -euo pipefail

: "${TAG:?}" "${SHA:?}" "${OTO_SIGN:?}" "${GITHUB_REPOSITORY:?}"
REPO="$GITHUB_REPOSITORY"
HOMEBREW_TAP="${HOMEBREW_TAP:-deepso7/homebrew-oto}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION="${TAG#v}"
DMG="Oto-$VERSION.dmg"
ZIP="Oto-$VERSION-macos.zip"
ASSETS=("$DMG" "$DMG.sha256" "$ZIP" "$ZIP.sha256" update.json)
HAS_LINUX="${HAS_LINUX:-false}"
LINUX_ARCHES="${LINUX_ARCHES:-x86_64}"

die() {
    echo "::error::$*" >&2
    exit 1
}

[[ "$TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "tag '$TAG' is not vX.Y.Z"

# Per architecture: the Debian name, the three packages, and the update.json platform key.
deb_arch() {
    case "$1" in
        x86_64) echo amd64 ;;
        aarch64) echo arm64 ;;
        *) die "unknown Linux architecture '$1' in LINUX_ARCHES ($LINUX_ARCHES)" ;;
    esac
}
deb_of() { echo "oto_${VERSION}_$(deb_arch "$1").deb"; }
appimage_of() { echo "Oto-$VERSION-linux-$1.AppImage"; }
tarball_of() { echo "oto-$VERSION-linux-$1.tar.gz"; }
platform_of() { echo "linux-$1-appimage"; }

read -r -a ARCHES <<< "$LINUX_ARCHES"
[ "${#ARCHES[@]}" -gt 0 ] || die "LINUX_ARCHES is empty"
LINUX_FILES=()
LINUX_PLATFORMS=()
for arch in "${ARCHES[@]}"; do
    deb_arch "$arch" > /dev/null
    for f in "$(deb_of "$arch")" "$(appimage_of "$arch")" "$(tarball_of "$arch")"; do
        LINUX_FILES+=("$f" "$f.sha256")
    done
    LINUX_PLATFORMS+=("$(platform_of "$arch")")
done
case "$HAS_LINUX" in
    true) ASSETS+=("${LINUX_FILES[@]}") ;;
    false) LINUX_PLATFORMS=() ;;
    *) die "HAS_LINUX is '$HAS_LINUX', want true or false" ;;
esac
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
LOCAL_DIR="$WORK/assets"

sha256() { sha256sum "$1" | cut -d ' ' -f 1; }
size() { stat -c %s "$1"; }

# --- Under the lock: the tag still points at the verified commit, and the draft state now. ---
tag_commit() {
    local ref type sha
    ref="$(gh api "repos/$REPO/git/ref/tags/$TAG" --jq '.object.type + " " + .object.sha')" || return 1
    read -r type sha <<< "$ref"
    # Annotated tags point at a tag object; peel to the commit.
    while [ "$type" = tag ]; do
        ref="$(gh api "repos/$REPO/git/tags/$sha" --jq '.object.type + " " + .object.sha')" || return 1
        read -r type sha <<< "$ref"
    done
    [ "$type" = commit ] || return 1
    echo "$sha"
}
REMOTE_SHA="$(tag_commit)" || die "couldn't resolve refs/tags/$TAG on $REPO"
[ "$REMOTE_SHA" = "$SHA" ] || die "refs/tags/$TAG now points to $REMOTE_SHA, not the verified $SHA; refusing to publish"
IS_DRAFT="$(gh release view "$TAG" --repo "$REPO" --json isDraft --jq .isDraft)" ||
    die "there is no GitHub release for $TAG"
echo "$TAG → $SHA, draft: $IS_DRAFT"

# The apt index: built for every draft with Linux packages (a latest release without it would
# break `apt update` for everyone on tryo.to/apt); re-verified on a published release that has it.
APT=false
APT_FILES=(apt-Release apt-InRelease apt-Release.gpg)
for arch in "${ARCHES[@]}"; do APT_FILES+=("apt-Packages-$(deb_arch "$arch")"); done
DEBS=()
for arch in "${ARCHES[@]}"; do DEBS+=("$LOCAL_DIR/$(deb_of "$arch")"); done
if [ "$HAS_LINUX" = true ]; then
    if [ "$IS_DRAFT" = true ]; then
        [ -n "${OTO_APT_SIGNING_KEY:-}" ] || die "OTO_APT_SIGNING_KEY is not set in the release environment"
        APT=true
    else
        NAMES="$(gh release view "$TAG" --repo "$REPO" --json assets --jq '.assets[].name')" ||
            die "couldn't list the assets of $TAG"
        # Any index file means the whole index must be there and verify.
        if grep -q '^apt-' <<< "$NAMES"; then APT=true; fi
    fi
fi
[ "$APT" != true ] || ASSETS+=("${APT_FILES[@]}")

# --- The asset set to check: local files (draft) or freshly downloaded ones (published). ---
LOCAL="$LOCAL_DIR"
mkdir -p "$LOCAL"
if [ "$IS_DRAFT" = true ]; then
    [ -n "${OTO_UPDATE_SIGNING_KEY:-}" ] ||
        die "OTO_UPDATE_SIGNING_KEY is not set in the release environment"
    [ "${DMG_RESULT:-}" = success ] ||
        die "$TAG is still a draft but the build job did not succeed (${DMG_RESULT:-unknown}); re-run: gh workflow run release.yml --ref main -f tag=$TAG"
    : "${ARTIFACTS:?}"
    for f in "$DMG" "$DMG.sha256" "$ZIP" "$ZIP.sha256" update-payload.json; do
        [ -f "$ARTIFACTS/$f" ] || die "the build artifact has no $f"
        cp "$ARTIFACTS/$f" "$LOCAL/$f"
    done
    PAYLOAD="$LOCAL/update-payload.json"
    if [ "$HAS_LINUX" = true ]; then
        [ "${LINUX_RESULT:-}" = success ] ||
            die "$TAG is still a draft but the Linux build did not succeed (${LINUX_RESULT:-unknown}); re-run: gh workflow run release.yml --ref main -f tag=$TAG"
        : "${LINUX_ARTIFACTS:?}"
        FRAGMENTS=(--fragment "$LOCAL/update-payload.json")
        for f in "${LINUX_FILES[@]}"; do
            [ -f "$LINUX_ARTIFACTS/$f" ] || die "the Linux build artifacts have no $f"
            cp "$LINUX_ARTIFACTS/$f" "$LOCAL/$f"
        done
        for arch in "${ARCHES[@]}"; do
            f="update-payload-linux-$arch.json"
            [ -f "$LINUX_ARTIFACTS/$f" ] || die "the Linux build artifacts have no $f"
            cp "$LINUX_ARTIFACTS/$f" "$WORK/$f"
            FRAGMENTS+=(--fragment "$WORK/$f")
            # Artifacts don't keep file modes; the AppImage ships (and is verified) as 0755.
            chmod 0755 "$LOCAL/$(appimage_of "$arch")"
        done
        # Refuses differing version/tag/URLs and duplicate platforms; macOS's driver revisions win.
        "$OTO_SIGN" merge-payload "${FRAGMENTS[@]}" --repo "$REPO" \
            --out "$WORK/update-payload-merged.json" > /dev/null
        PAYLOAD="$WORK/update-payload-merged.json"
        "$ROOT/scripts/linux/apt-repo.sh" build --tag "$TAG" --out "$LOCAL" "${DEBS[@]}" ||
            die "couldn't build the apt repository index"
    fi
    "$OTO_SIGN" sign --payload "$PAYLOAD" --out "$LOCAL/update.json"
    rm "$LOCAL/update-payload.json"
else
    [ "$IS_DRAFT" = false ] || die "unexpected isDraft '$IS_DRAFT'"
    echo "$TAG is already published: verifying its assets, uploading nothing."
    PATTERNS=()
    for f in "${ASSETS[@]}"; do PATTERNS+=(--pattern "$f"); done
    gh release download "$TAG" --repo "$REPO" --dir "$LOCAL" "${PATTERNS[@]}" ||
        die "couldn't download the published assets of $TAG"
    if [ "$HAS_LINUX" = true ]; then
        for arch in "${ARCHES[@]}"; do chmod 0755 "$LOCAL/$(appimage_of "$arch")"; done
    fi
fi

# --- Content checks: checksums, envelope signature, and manifest agree with the files. ---
for f in "${ASSETS[@]}"; do [ -f "$LOCAL/$f" ] || die "missing $f"; done
DMG_SHA="$(sha256 "$LOCAL/$DMG")"
ZIP_SHA="$(sha256 "$LOCAL/$ZIP")"
[ "$(cut -d ' ' -f 1 < "$LOCAL/$DMG.sha256")" = "$DMG_SHA" ] || die "$DMG.sha256 does not match $DMG"
[ "$(cut -d ' ' -f 1 < "$LOCAL/$ZIP.sha256")" = "$ZIP_SHA" ] || die "$ZIP.sha256 does not match $ZIP"
VERIFY_ARGS=()
if [ "$IS_DRAFT" = true ]; then
    VERIFY_ARGS+=(--key-env OTO_UPDATE_SIGNING_KEY)
else
    if [ -n "${OTO_UPDATE_VERIFY_PUBKEYS:-}" ]; then
        IFS=',' read -r -a PUBKEYS <<< "$OTO_UPDATE_VERIFY_PUBKEYS"
        for pk in "${PUBKEYS[@]}"; do
            pk="${pk#"${pk%%[![:space:]]*}"}"
            pk="${pk%"${pk##*[![:space:]]}"}"
            [ -n "$pk" ] && VERIFY_ARGS+=(--pubkey "$pk")
        done
    fi
    if [ -n "${OTO_UPDATE_SIGNING_KEY:-}" ]; then
        VERIFY_ARGS+=(--key-env OTO_UPDATE_SIGNING_KEY)
    fi
    [ "${#VERIFY_ARGS[@]}" -gt 0 ] ||
        die "set OTO_UPDATE_VERIFY_PUBKEYS (or OTO_UPDATE_SIGNING_KEY) to verify published update.json"
fi
"$OTO_SIGN" verify --envelope "$LOCAL/update.json" --repo "$REPO" "${VERIFY_ARGS[@]}" > "$WORK/manifest.json" ||
    die "update.json does not verify against the configured release keys"
jq -e --arg v "$VERSION" --arg sha "$ZIP_SHA" --argjson size "$(size "$LOCAL/$ZIP")" \
    --arg url "https://github.com/$REPO/releases/download/$TAG/$ZIP" \
    '.version == $v and .platforms["macos-universal"].sha256 == $sha
     and .platforms["macos-universal"].size == $size and .platforms["macos-universal"].url == $url' \
    "$WORK/manifest.json" > /dev/null || die "update.json's manifest does not describe $ZIP for $TAG"
if [ "$HAS_LINUX" = true ]; then
    for arch in "${ARCHES[@]}"; do
        APPIMAGE="$(appimage_of "$arch")"
        for f in "$(deb_of "$arch")" "$APPIMAGE" "$(tarball_of "$arch")"; do
            [ "$(cut -d ' ' -f 1 < "$LOCAL/$f.sha256")" = "$(sha256 "$LOCAL/$f")" ] || die "$f.sha256 does not match $f"
        done
        APPIMAGE_SHA="$(sha256 "$LOCAL/$APPIMAGE")"
        # The updater's own AppImage check (regular file, size, ELF + AI\x02 magic, SHA-256).
        "$OTO_SIGN" verify-appimage --appimage "$LOCAL/$APPIMAGE" --expected-sha256 "$APPIMAGE_SHA" \
            --expected-size "$(size "$LOCAL/$APPIMAGE")" > /dev/null || die "$APPIMAGE fails the updater's checks"
        jq -e --arg p "$(platform_of "$arch")" --arg sha "$APPIMAGE_SHA" --argjson size "$(size "$LOCAL/$APPIMAGE")" \
            --arg url "https://github.com/$REPO/releases/download/$TAG/$APPIMAGE" \
            '.platforms[$p].sha256 == $sha and .platforms[$p].size == $size and .platforms[$p].url == $url' \
            "$WORK/manifest.json" > /dev/null || die "update.json's manifest does not describe $APPIMAGE for $TAG"
    done
fi
if [ "$APT" = true ]; then
    "$ROOT/scripts/linux/apt-repo.sh" verify --tag "$TAG" --dir "$LOCAL" "${DEBS[@]}" ||
        die "the apt repository index does not match the release"
fi
# update.json must advertise exactly the Linux updates the release carries (none if macOS-only).
WANT_LINUX="$(printf '%s\n' "${LINUX_PLATFORMS[@]}" | jq -R . | jq -sc 'map(select(. != "")) | sort')"
GOT_LINUX="$(jq -c '[.platforms | keys[] | select(startswith("linux-"))] | sort' "$WORK/manifest.json")"
[ "$GOT_LINUX" = "$WANT_LINUX" ] ||
    die "update.json lists Linux platforms $GOT_LINUX, but the release carries $WANT_LINUX"

# --- Upload (drafts only; --clobber so a re-run replaces a half-finished upload). ---
if [ "$IS_DRAFT" = true ]; then
    (cd "$LOCAL" && gh release upload "$TAG" "${ASSETS[@]}" --clobber --repo "$REPO")
fi

# --- Every asset as GitHub stores it: uploaded, exact size, and the same SHA-256. ---
API_URL="$(gh release view "$TAG" --repo "$REPO" --json apiUrl --jq .apiUrl)"
gh api --paginate "${API_URL#https://api.github.com/}/assets" --jq '.[]' > "$WORK/assets.jsonl"
for f in "${ASSETS[@]}"; do
    rec="$(jq -c --arg n "$f" 'select(.name == $n)' "$WORK/assets.jsonl")"
    [ "$(wc -l <<< "$rec" | tr -d ' ')" = 1 ] && [ -n "$rec" ] || die "release $TAG has no single asset named $f"
    [ "$(jq -r .state <<< "$rec")" = uploaded ] || die "$f is not fully uploaded (state $(jq -r .state <<< "$rec"))"
    [ "$(jq -r .size <<< "$rec")" = "$(size "$LOCAL/$f")" ] || die "$f is $(jq -r .size <<< "$rec") bytes on GitHub, expected $(size "$LOCAL/$f")"
    want="$(sha256 "$LOCAL/$f")"
    digest="$(jq -r '.digest // empty' <<< "$rec")"
    if [ -n "$digest" ]; then
        [ "$digest" = "sha256:$want" ] || die "$f digest on GitHub is $digest, expected sha256:$want"
    else
        # No digest from the API: download it again and hash what GitHub serves.
        mkdir -p "$WORK/redownload"
        gh release download "$TAG" --repo "$REPO" --dir "$WORK/redownload" --pattern "$f" --clobber
        [ "$(sha256 "$WORK/redownload/$f")" = "$want" ] || die "$f as served by GitHub does not match"
    fi
    echo "ok: $f ($(size "$LOCAL/$f") bytes, sha256 $want)"
done

# --- Publish, marking it latest only if it is newer than the current latest. ---
if [ "$IS_DRAFT" = true ]; then
    # Only a confirmed 404 means no published release exists yet; any API/network failure must
    # abort so an older backfill can never be promoted to latest.
    LATEST_ERR="$WORK/latest.err"
    CURRENT=""
    if ! CURRENT="$(gh api "repos/$REPO/releases/latest" --jq .tag_name 2>"$LATEST_ERR")"; then
        if grep -q 'HTTP 404' "$LATEST_ERR"; then
            CURRENT=""
        else
            die "couldn't query the current latest release: $(cat "$LATEST_ERR")"
        fi
    fi
    LATEST_FLAG=--latest
    if [ -n "$CURRENT" ] && ! "$OTO_SIGN" check-version-gt --candidate "$TAG" --current "$CURRENT"; then
        LATEST_FLAG=--latest=false
    fi
    echo "Publishing $TAG ($LATEST_FLAG; current latest: ${CURRENT:-none})"
    gh release edit "$TAG" --repo "$REPO" --draft=false "$LATEST_FLAG"
    [ "$(gh release view "$TAG" --repo "$REPO" --json isDraft --jq .isDraft)" = false ] || die "$TAG is still a draft"
fi

# --- Homebrew tap: monotonic and idempotent; only moves forward, and fixes a wrong checksum. ---
if [ -z "${HOMEBREW_TAP_TOKEN:-}" ]; then
    echo "::notice::HOMEBREW_TAP_TOKEN is not set; skipping the Homebrew tap"
    exit 0
fi
TAP="$WORK/tap"
git clone --quiet --depth 1 "https://x-access-token:$HOMEBREW_TAP_TOKEN@github.com/$HOMEBREW_TAP.git" "$TAP" ||
    die "couldn't clone $HOMEBREW_TAP"
CASK="$TAP/Casks/oto.rb"
TAP_VERSION=""
TAP_SHA=""
if [ -f "$CASK" ]; then
    TAP_VERSION="$(sed -nE 's/^[[:space:]]*version "([^"]*)".*/\1/p' "$CASK" | head -n 1)"
    TAP_SHA="$(sed -nE 's/^[[:space:]]*sha256 "([^"]*)".*/\1/p' "$CASK" | head -n 1)"
fi
if [ -n "$TAP_VERSION" ] && [ "$TAP_VERSION" != "$VERSION" ] &&
    ! "$OTO_SIGN" check-version-gt --candidate "$VERSION" --current "$TAP_VERSION" > /dev/null; then
    echo "The tap already has $TAP_VERSION, newer than $VERSION; leaving it."
    exit 0
fi
if [ "$TAP_VERSION" = "$VERSION" ] && [ "$TAP_SHA" = "$DMG_SHA" ]; then
    echo "The tap already has $VERSION with the published DMG checksum."
    exit 0
fi
mkdir -p "$TAP/Casks"
sed -e "s/@VERSION@/$VERSION/g" -e "s/@SHA256@/$DMG_SHA/g" "$ROOT/packaging/homebrew/oto.rb" > "$CASK"
grep -q '@' <<< "$(grep -E '^[[:space:]]*(version|sha256) ' "$CASK")" && die "unrendered placeholder in the cask"
git -C "$TAP" add Casks/oto.rb
git -C "$TAP" -c user.name="oto-release" -c user.email="oto-release@users.noreply.github.com" \
    commit --quiet -m "oto $VERSION"
git -C "$TAP" push --quiet origin HEAD || die "couldn't push to $HOMEBREW_TAP; re-run: gh workflow run release.yml --ref main -f tag=$TAG"
echo "Updated $HOMEBREW_TAP to $VERSION (${TAP_VERSION:-new cask} → $VERSION)"
