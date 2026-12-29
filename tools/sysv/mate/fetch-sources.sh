#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Download and SHA-256 verify the pinned upstream MATE release tarballs
# (issue #573).  Upstream licenses and attribution stay inside each tarball
# (COPYING / COPYING.LIB) and are installed unchanged with each component.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../.." && pwd)
MANIFEST="${ROOT}/tools/sysv/mate/sources.sha256"
DEST="${REUNIX_MATE_SOURCES:-$HOME/.capy/work/reunix-mate/sources}"

mkdir -p "$DEST"
failed=0
count=0
while read -r checksum file url; do
    case "$checksum" in ''|'#'*) continue ;; esac
    target="$DEST/$file"
    if [ ! -f "$target" ]; then
        echo "fetch $file"
        curl -fsSL -o "$target" "$url" || { echo "FAIL $file: download failed" >&2; failed=$((failed + 1)); continue; }
    fi
    actual=$(shasum -a 256 "$target" | awk '{print $1}')
    if [ "$actual" != "$checksum" ]; then
        echo "FAIL $file: sha256 $actual != $checksum" >&2
        failed=$((failed + 1))
        continue
    fi
    echo "OK   $file"
    count=$((count + 1))
done < "$MANIFEST"

if [ "$failed" -ne 0 ]; then
    echo "error: $failed source(s) failed verification" >&2
    exit 1
fi
echo "Verified $count upstream MATE sources in $DEST."

DEPS_MANIFEST="${ROOT}/tools/sysv/mate/sources-deps.sha256"
DEPS_DEST="${REUNIX_MATE_DEPS_SOURCES:-$HOME/.capy/work/reunix-mate/sources-deps}"
if [ -f "$DEPS_MANIFEST" ]; then
    mkdir -p "$DEPS_DEST"
    dcount=0
    while read -r checksum file url; do
        case "$checksum" in ''|'#'*) continue ;; esac
        target="$DEPS_DEST/$file"
        if [ ! -f "$target" ]; then
            echo "fetch $file"
            curl -fsSL -o "$target" "$url" || { echo "FAIL $file: download failed" >&2; failed=$((failed + 1)); continue; }
        fi
        actual=$(shasum -a 256 "$target" | awk '{print $1}')
        if [ "$actual" != "$checksum" ]; then
            echo "FAIL $file: sha256 $actual != $checksum" >&2
            failed=$((failed + 1))
            continue
        fi
        echo "OK   $file"
        dcount=$((dcount + 1))
    done < "$DEPS_MANIFEST"
    if [ "$failed" -ne 0 ]; then
        echo "error: $failed dependency source(s) failed verification" >&2
        exit 1
    fi
    echo "Verified $dcount upstream dependency sources in $DEPS_DEST."
fi

DESKTOP_MANIFEST="${ROOT}/tools/sysv/mate/sources-desktop.sha256"
DESKTOP_DEST="${REUNIX_MATE_DESKTOP_SOURCES:-$HOME/.capy/work/reunix-mate/sources-desktop}"
if [ -f "$DESKTOP_MANIFEST" ]; then
    mkdir -p "$DESKTOP_DEST"
    dcount=0
    while read -r checksum file url; do
        case "$checksum" in ''|'#'*) continue ;; esac
        target="$DESKTOP_DEST/$file"
        if [ ! -f "$target" ]; then
            echo "fetch $file"
            curl -fsSL -o "$target" "$url" || { echo "FAIL $file: download failed" >&2; failed=$((failed + 1)); continue; }
        fi
        actual=$(shasum -a 256 "$target" | awk '{print $1}')
        if [ "$actual" != "$checksum" ]; then
            echo "FAIL $file: sha256 $actual != $checksum" >&2
            failed=$((failed + 1))
            continue
        fi
        echo "OK   $file"
        dcount=$((dcount + 1))
    done < "$DESKTOP_MANIFEST"
    if [ "$failed" -ne 0 ]; then
        echo "error: $failed desktop source(s) failed verification" >&2
        exit 1
    fi
    echo "Verified $dcount desktop data sources in $DESKTOP_DEST."
fi
