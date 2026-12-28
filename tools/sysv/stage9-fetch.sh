#!/usr/bin/env bash
# Stage 9 media fetch/prepare helper: FreeType 2.1.10 + ReUnix Desktop 1.0.
# All media stays outside the repository under ~/.capy/work/sysv/.
set -euo pipefail

WORKDIR="${REUNIX_SYSV_WORKDIR:-$HOME/.capy/work/sysv}"
TFTP="${UNIXWARE_TFTP_DIR:-$WORKDIR/modern/tftproot}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/modern-desktop"
mkdir -p "$WORKDIR/srcarch" "$TFTP"

FT_URL="https://github.com/freetype/freetype/archive/refs/tags/VER-2-1-10.tar.gz"
FT_TAR="$WORKDIR/srcarch/freetype-2.1.10.upstream.tar.gz"
FT_SHA="634eb3587e02db31baebe2a59f39b09836e6685eed8fe437b8d5cbb95b018f72"
if [[ ! -f "$FT_TAR" ]]; then
    echo "fetching FreeType 2.1.10 (VER-2-1-10) from $FT_URL"
    curl --proto =https --tlsv1.2 -sSLf -o "$FT_TAR" "$FT_URL"
fi
got="$(shasum -a 256 "$FT_TAR" 2>/dev/null | awk '{print $1}')"
if [[ "${REUNIX_SKIP_FT_SHA:-0}" != "1" && "$got" != "$FT_SHA" ]]; then
    echo "FreeType tarball SHA-256 mismatch: expected $FT_SHA got $got" >&2
    exit 1
fi

# Repack the GitHub tarball as a plain USTAR gzip (no pax headers) because the
# UnixWare 1.0 tar cannot read pax_global_header.
python3 - "$FT_TAR" "$TFTP/freetype-2.1.10.tar.gz" <<'PY'
import io, os, sys, tarfile
src, out = sys.argv[1], sys.argv[2]
tf = tarfile.open(src, 'r:gz')
members = [m for m in tf.getmembers() if not m.name.endswith('pax_global_header')]
with tarfile.open(out, 'w:gz', format=tarfile.USTAR_FORMAT) as o:
    for m in members:
        data = tf.extractfile(m).read() if m.isfile() else None
        o.addfile(m, io.BytesIO(data) if data is not None else None)
print('repacked', out, os.path.getsize(out))
PY

cp "$SRC"/rd.h "$SRC"/rd_ui.h "$SRC"/rd_gfx.c "$SRC"/rd_apps.c "$SRC"/rd_suite.c "$SRC"/rd_suite2.c "$SRC"/rd_desktop.c "$TFTP"/
cp "$SRC"/ftconfig.h "$SRC"/ftmodule.h "$TFTP"/
cp "$HERE"/stage9-guest-build.sh "$HERE"/stage9-modern-session.sh "$TFTP"/
# System V image font set (DejaVu, open-licensed) + fontconfig config.
cp "$HERE"/fonts/DejaVuSans.ttf "$HERE"/fonts/DejaVuSans-Bold.ttf \
   "$HERE"/fonts/DejaVuSansMono.ttf "$HERE"/fonts/fonts.conf "$TFTP"/

cat <<EOF
Stage 9 media staged in $TFTP.
Boot the image and run in the guest:
  sh /tmp/stage9-guest-build.sh
(the script fetches the staged files over QEMU TFTP from 192.168.1.10).
EOF
