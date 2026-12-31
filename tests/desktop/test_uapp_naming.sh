#!/bin/sh
# ReUnix project code; not part of original AT&T / Bell Labs Unix.
# Verify that U-prefixed app names follow U + CamelCase (UNote, UDrive, ...)
# and stay consistent across the registry, the MATE app .desktop entries,
# the branding overlays, and the System V MATE image staging script.
set -eu

ROOT=${1:-$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)}
REG="$ROOT/src/desktop/app_registry.c"
IMG="$ROOT/tools/sysv/mate/build-mate-image.sh"
BRAND="$ROOT/mate/branding/applications"
APPS="$ROOT/tools/sysv/mate/apps/desktop"
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
RC=0
fail() { echo "FAIL: $*" >&2; RC=1; }

grep -o '"[U][A-Za-z0-9]*"' "$REG" | tr -d '"' | sort -u > "$WORK/reg_names"
while IFS= read -r name; do
    case "$name" in
        U[A-Z]*) ;;
        *) fail "registry name '$name' breaks U + CamelCase" ;;
    esac
    grep -q "\"/usr/bin/$name\"" "$REG" || \
        fail "registry name '$name' has no matching staged /usr/bin/$name"
done < "$WORK/reg_names"

for f in "$BRAND"/*.desktop; do
    base=$(basename "$f" .desktop)
    name=$(sed -n 's/^Name=//p' "$f" | head -1)
    case "$name" in
        *" - "*) name=${name##* - } ;;
    esac
    case "$name" in
        U[A-Z][A-Za-z0-9]*) ;;
        *) fail "$(basename "$f"): Name=$name breaks U + CamelCase" ;;
    esac
    [ "$base" = "$name" ] || fail "$(basename "$f"): filename does not match $name"
    grep -qx "$name" "$WORK/reg_names" || \
        fail "$(basename "$f"): Name=$name missing from registry"
done

for name in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    f="$APPS/$name.desktop"
    [ -f "$f" ] || { fail "missing $f"; continue; }
    grep -qx "Name=HYBRID - $name" "$f" || fail "$name.desktop: wrong Name label"
    grep -qx "Exec=/usr/local/mate/bin/$name" "$f" || fail "$name.desktop: wrong Exec"
    grep -q 'usr/bin/\$f' "$IMG" || fail "image staging missing /usr/bin U names"
    grep -q '"/usr/local/mate/bin/$f" "$PAYLOAD/usr/bin/$f"' "$IMG" || \
        fail "image staging missing /usr/bin/$name symlink"
done
grep -q 'U\*\.desktop' "$IMG" || fail "image staging does not stage U*.desktop entries"
grep -q 'MODERN-\*\.desktop' "$IMG" && \
    fail "image staging exposes duplicate MODERN (non-U) MATE names"
for stale in 'Name=Files' 'Name=Terminal' 'Name=Text Editor (vi)' \
             'applications/caja.desktop' 'applications/xterm.desktop' \
             'applications/vi.desktop'; do
    if grep -Fq "$stale" "$IMG"; then
        fail "image staging still references plain MATE name: $stale"
    fi
done

if [ "$RC" -eq 0 ]; then
    echo "U-app naming checks passed"
fi
exit "$RC"
