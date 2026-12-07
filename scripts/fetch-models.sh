#!/usr/bin/env bash
# Download and verify the pre-trained model weights pinned in MODELS.toml.
#
# Weights are hosted as GitHub Release assets in deepso7/oto-models rather than committed to git
# history. This script is idempotent: files that already exist with the pinned SHA-256 are skipped.
#
# Usage:
#   scripts/fetch-models.sh             # download missing or outdated weights and verify SHA-256
#   scripts/fetch-models.sh --check     # verify local weights without downloading
#   scripts/fetch-models.sh --manifest path/to/MODELS.toml
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MANIFEST="$ROOT/MODELS.toml"
CHECK_ONLY=0

while [ $# -gt 0 ]; do
    case "$1" in
        --check)
            CHECK_ONLY=1
            shift
            ;;
        --manifest)
            [ $# -ge 2 ] || { echo "fetch-models: --manifest requires a path" >&2; exit 2; }
            MANIFEST="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "fetch-models: unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

[ -f "$MANIFEST" ] || { echo "fetch-models: manifest not found: $MANIFEST" >&2; exit 1; }

sha256_file() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        echo "fetch-models: need sha256sum or shasum" >&2
        exit 1
    fi
}

TMP_PART=""
cleanup() {
    if [ -n "$TMP_PART" ] && [ -e "$TMP_PART" ]; then
        rm -f "$TMP_PART"
    fi
}
trap cleanup EXIT INT TERM

# Parse [models.<key>] tables from MODELS.toml into tab-separated: key, path, sha256, url.
entries="$(awk '
    function flush() {
        if (key != "" && path != "") {
            printf "%s\t%s\t%s\t%s\n", key, path, sha256, url
        }
        key = ""; path = ""; sha256 = ""; url = ""
    }
    function unquote(line,    s) {
        s = line
        sub(/^[^=]*=[[:space:]]*"/, "", s)
        sub(/".*$/, "", s)
        return s
    }
    /^[[:space:]]*\[models\.[^]]+\][[:space:]]*(#.*)?$/ {
        flush()
        key = $0
        sub(/^[[:space:]]*\[models\./, "", key)
        sub(/\].*$/, "", key)
        next
    }
    /^[[:space:]]*\[/ {
        flush()
        next
    }
    key != "" && /^[[:space:]]*path[[:space:]]*=/ { path = unquote($0); next }
    key != "" && /^[[:space:]]*sha256[[:space:]]*=/ { sha256 = unquote($0); next }
    key != "" && /^[[:space:]]*url[[:space:]]*=/ { url = unquote($0); next }
    END { flush() }
' "$MANIFEST")"

if [ -z "$entries" ]; then
    echo "fetch-models: no model entries with path found in $MANIFEST" >&2
    exit 1
fi

fetched=0
cached=0
failed=0

while IFS=$'\t' read -r key rel_path want_sha url; do
    case "$rel_path" in
        /*|*../*|..|*/..)
            echo "fetch-models: [$key] unsafe path: $rel_path" >&2
            failed=$((failed + 1))
            continue
            ;;
    esac
    if [[ ! "$want_sha" =~ ^[0-9a-f]{64}$ ]]; then
        echo "fetch-models: [$key] invalid sha256 in manifest: '$want_sha'" >&2
        failed=$((failed + 1))
        continue
    fi

    dest="$ROOT/$rel_path"

    if [ -f "$dest" ]; then
        got_sha="$(sha256_file "$dest")"
        if [ "$got_sha" = "$want_sha" ]; then
            echo "ok (cached): $rel_path"
            cached=$((cached + 1))
            continue
        fi
        if [ "$CHECK_ONLY" -eq 1 ]; then
            echo "MISMATCH: $rel_path (got $got_sha, expected $want_sha)" >&2
            failed=$((failed + 1))
            continue
        fi
        echo "outdated: $rel_path (re-downloading)"
    elif [ "$CHECK_ONLY" -eq 1 ]; then
        echo "MISSING: $rel_path" >&2
        failed=$((failed + 1))
        continue
    fi

    case "$url" in
        https://*) ;;
        *)
            echo "fetch-models: [$key] missing or non-HTTPS url in manifest: '$url'" >&2
            failed=$((failed + 1))
            continue
            ;;
    esac

    mkdir -p "$(dirname "$dest")"
    TMP_PART="${dest}.part.$$"
    echo "fetching: $rel_path <- $url"
    if ! curl --fail --silent --show-error --location \
        --proto '=https' --tlsv1.2 \
        --retry 3 --retry-delay 2 \
        -o "$TMP_PART" "$url"; then
        echo "fetch-models: [$key] download failed: $url" >&2
        rm -f "$TMP_PART"
        TMP_PART=""
        failed=$((failed + 1))
        continue
    fi

    got_sha="$(sha256_file "$TMP_PART")"
    if [ "$got_sha" != "$want_sha" ]; then
        echo "fetch-models: [$key] SHA-256 mismatch for $url" >&2
        echo "  expected: $want_sha" >&2
        echo "  got:      $got_sha" >&2
        rm -f "$TMP_PART"
        TMP_PART=""
        failed=$((failed + 1))
        continue
    fi

    mv -f "$TMP_PART" "$dest"
    TMP_PART=""
    echo "ok (fetched): $rel_path"
    fetched=$((fetched + 1))
done <<< "$entries"

if [ "$failed" -gt 0 ]; then
    echo "fetch-models: $failed model(s) failed verification" >&2
    exit 1
fi

echo "fetch-models: $fetched fetched, $cached cached"
