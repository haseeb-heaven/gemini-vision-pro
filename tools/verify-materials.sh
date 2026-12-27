#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Verifies pinned external build inputs in the local materials root.
# With --fetch, delegates to tools/fetch-reunix-inputs.sh, which only downloads
# inputs pinned to an immutable URL, revision and SHA-256.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
MATERIALS="${REUNIX_MATERIALS:-$ROOT/reunix-materials}"
FETCH=0

usage() {
    cat <<EOF
usage: tools/verify-materials.sh [options]

  --materials DIR   materials root (default: \$REUNIX_MATERIALS or $ROOT/reunix-materials)
  --fetch           fetch/stage permitted inputs from tools/inputs.manifest
  -h, --help        show this help

Pinned inventory: tools/inputs.manifest
Required image inputs:
  hd0.img  f2aee043d6847008b00330cc72e168ff8e59ada5e2ddfa50808708c0ff7793df
  boot     3a3a3b1c2687dbbd38687c410eb63fc48b9f709d3201c07efd02ebf2310001c8
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --materials) MATERIALS="$2"; shift 2 ;;
        --fetch) FETCH=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ "$FETCH" -eq 1 ]; then
    exec sh "$ROOT/tools/fetch-reunix-inputs.sh" --materials "$MATERIALS" --scope image
fi
exec sh "$ROOT/tools/verify-inputs.sh" --materials "$MATERIALS" --scope image
