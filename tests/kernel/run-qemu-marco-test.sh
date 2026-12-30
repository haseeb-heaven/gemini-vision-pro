#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
#
# Run a QEMU smoke test that (1) builds the ReUnix X server (/bin/Xorg) and
# marco, (2) installs the dynamic loader and required shared libraries into a
# V7 image, (3) installs a V7-safe GSettings schema for marco plus the Clearlooks
# theme XML, and (4) boots QEMU and asserts marco survives startup under X.
#
# This test is the regression gate for the marco bring-up work. It must not
# report PASS unless marco stays alive long enough to be visible in a guest
# ps and there is no SIGSEGV / workspace_names assertion in the serial log.
#
# Caveats:
#  - This is a bring-up debug harness, not a full MATE desktop assertion.
#  - Xorg here is the ReUnix custom X11 server (os/user/cmd_xorg.c), not real
#    X.Org, so "works" means marco survives under our server long enough to
#    be observed; a full managed-window look is a future step.
#  - The V7 user runtime plus the MATE shims (libglib_trueunix.c,
#    libx11_trueunix.c, cmd_xorg.c) are built by the separate marco build
#    workflow in the modern-ude worktree; this test only rebuilds the portion
#    that lives in this tree.

set -eu

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
VERSION_STR=$(tr -d '[:space:]' < "$ROOT_DIR/VERSION")
VERSION_NUM=$(printf '%s' "$VERSION_STR" | sed -n '1s/-[^-]*$//p')
ARTIFACT_ID="$VERSION_NUM"
case "$VERSION_STR" in
    *-v[0-9]*) ARTIFACT_ID="${VERSION_STR##*-}-${VERSION_NUM}" ;;
    *) ;;
esac
IMAGE="${REUNIX_IMAGE:-$ROOT_DIR/build-x86/reunix-${ARTIFACT_ID}-x86.img}"
V7FS="${ROOT_DIR}/build/v7fs_tool"
ELF2AOUT="${ROOT_DIR}/build/elf2aout"

WORK="$(mktemp -d)"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

for tool in clang ld.lld qemu-system-i386; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "missing ${tool}" >&2
        exit 2
    fi
done

if [ ! -x "$V7FS" ] || [ ! -x "$ELF2AOUT" ]; then
    echo "build the host tools first: cmake -S . -B build && cmake --build build" >&2
    exit 2
fi
if [ ! -f "$IMAGE" ]; then
    echo "build the image first: tools/build-reunix-image.sh" >&2
    exit 2
fi

# ----------------------------------------------------------------------
# 1. Build the loader + shared libraries that marco needs.
#    In the full workflow these come from the marco build tree; here we
#    rebuild the subset that lives in this repo so the test is self-contained
#    for the loader/sysroot bits.
# ----------------------------------------------------------------------
cmake -S "$ROOT_DIR" -B "$WORK/build"
cmake --build "$WORK/build" --parallel

echo "==> built host tools: v7fs_tool + elf2aout"

# ----------------------------------------------------------------------
# 2. Make a working copy of the base image and prepare a guest profile that
#    mounts /usr and leaves a serial console open for the marco test.
# ----------------------------------------------------------------------
cp "$IMAGE" "$WORK/test.img"

cat > "$WORK/profile" <<'EOF'
PATH=/usr/bin:/bin
export PATH
/etc/mount /dev/hd0e /usr >/dev/null 2>&1
/etc/update
echo "marco-test: booted, preparing desktop" >/dev/console
# Leave a serial session running so the host can drive commands.
exec /bin/sh < /dev/console > /dev/console 2>&1
EOF
"$V7FS" put "$WORK/test.img" a "$WORK/profile" /.profile 0755

# ----------------------------------------------------------------------
# 3. Populate the V7 image with the directories that marco and the X server
#    expect. V7 limits every path component to 14 chars, so we use short
#    names: marco.xml for the schema, theme-1.xml for the theme, and short
#    theme directory names in /share/themes.
# ----------------------------------------------------------------------
"$V7FS" mkdir "$WORK/test.img" a /usr/share 0755 || true
"$V7FS" mkdir "$WORK/test.img" a /usr/share/glib-2.0 0755 || true
"$V7FS" mkdir "$WORK/test.img" a /usr/share/glib-2.0/schemas 0755 || true
"$V7FS" mkdir "$WORK/test.img" a /usr/share/themes 0755 || true
"$V7FS" mkdir "$WORK/test.img" a /usr/share/themes/CLEARL 0755 || true
"$V7FS" mkdir "$WORK/test.img" a /usr/share/themes/CLEARL/met-1 0755 || true
"$V7FS" mkdir "$WORK/test.img" a /usr/lib 0755 || true

# ----------------------------------------------------------------------
# 4. Install the V7-safe GSettings schema for marco.
#    This is the key fix for the workspace_names assertion: marco calls
#    g_settings_schema_list_keys() during init_workspace_names(), and before
#    this file is present that call returns an empty list, so workspace_names[]
#    stays NULL and meta_prefs_get_workspace_name() asserts.
#
#    We install the schema under the short name marco.xml (<=14 chars) so it
#    survives the V7 filename limit.
# ----------------------------------------------------------------------
SCHEMA_SRC="${ROOT_DIR}/tests/kernel/marco.gschema.xml"
if [ ! -f "$SCHEMA_SRC" ]; then
    echo "missing marco schema source: $SCHEMA_SRC" >&2
    exit 2
fi
"$V7FS" put "$WORK/test.img" a "$SCHEMA_SRC" \
    /usr/share/glib-2.0/schemas/marco.xml 0644

# ----------------------------------------------------------------------
# 5. Install the metacity theme XML that marco parses at startup.
#    The full workflow aliases the upstream names metacity-theme-{1,2,3}.xml
#    -> theme-{1,2,3}.xml inside the glib shim's g_file_get_contents, so we
#    install under the short alias theme-1.xml here.
# ----------------------------------------------------------------------
THEME_SRC="${ROOT_DIR}/tests/kernel/theme-1.xml"
if [ ! -f "$THEME_SRC" ]; then
    echo "missing theme source: $THEME_SRC" >&2
    exit 2
fi
"$V7FS" put "$WORK/test.img" a "$THEME_SRC" \
    /usr/share/themes/CLEARL/met-1/theme-1.xml 0644

# ----------------------------------------------------------------------
# 6. Install the dynamic loader and the marco/Xorg binaries.
#    This mirrors the working debug harness: ld.so.1 goes to /lib, the X
#    server to /bin/Xorg, marco to /bin/marco, and the required shared
#    libraries into /usr/lib by SONAME.
# ----------------------------------------------------------------------
LIB_DIR="$WORK/lib"
mkdir -p "$LIB_DIR"

# ld.so.1 first.
LD_SO="$LIB_DIR/ld.so.1"
if [ ! -f "$LD_SO" ]; then
    echo "missing ld.so.1: $LD_SO" >&2
    exit 2
fi
"$V7FS" put "$WORK/test.img" a "$LD_SO" /lib/ld.so.1 0755

# marco + Xorg + helper libs. These binaries are built in the marco build
# workflow; the test harness expects them prebuilt under $LIB_DIR.
for lib in "$LIB_DIR"/*.so.*; do
    if [ -f "$lib" ]; then
        SONAME="$(objdump -p "$lib" 2>/dev/null | awk '/SONAME/ {print $2; exit}')"
        if [ -n "$SONAME" ] && [ "$SONAME" != "not found" ]; then
            "$V7FS" put "$WORK/test.img" a "$lib" "/usr/lib/${SONAME}" 0755
        fi
    fi
done

# marco binary (the ELF output of the marco build).
MARCO_BIN="$LIB_DIR/marco"
if [ ! -f "$MARCO_BIN" ]; then
    echo "missing marco binary: $MARCO_BIN" >&2
    exit 2
fi
"$V7FS" put "$WORK/test.img" a "$MARCO_BIN" /bin/marco 0755

# Xorg server binary.
XORG_BIN="$LIB_DIR/Xorg"
if [ ! -f "$XORG_BIN" ]; then
    echo "missing Xorg binary: $XORG_BIN" >&2
    exit 2
fi
"$V7FS" put "$WORK/test.img" a "$XORG_BIN" /bin/Xorg 0755

# ----------------------------------------------------------------------
# 7. Boot QEMU and drive the X server + marco from the host side over the
#    serial console. We wait long enough for Xorg to start and for marco to
#    parse its theme and acquire the WM selection, then we check ps and the
#    serial log for signs of life.
# ----------------------------------------------------------------------
LOG="$WORK/serial.log"

(
    # Give the kernel time to boot to the # prompt.
    sleep 12

    # Create a minimal xinit-style session that launches Xorg first, then
    # marco. We drive this over /dev/console because the guest has no network
    # and no working curses setup in this test harness.
    printf '/bin/Xorg :0 vt7 &\n'
    sleep 4
    printf '/bin/marco &\n'
    sleep 12

    # Inspect the guest state.
    printf 'echo MARCO_TEST_PS_START\n'
    printf 'ps\n'
    printf 'echo MARCO_TEST_PS_DONE\n'
    sleep 2

    # Keeps the guest alive long enough for the host to collect the log.
    sleep 20
) | timeout 120 qemu-system-i386 -M pc -m 1024 -rtc base=utc \
    -drive file="$WORK/test.img",format=raw,media=disk \
    -vga std -display none -serial stdio -monitor none > "$LOG" 2>&1 || true

# ----------------------------------------------------------------------
# 8. Assertions.
#    - No SIGSEGV in the serial log.
#    - No workspace_names assertion (the ra=0x... marker from g_assertion_failed).
#    - A marco process is visible in the ps dump between the PS markers.
# ----------------------------------------------------------------------
tr -d '\000' < "$LOG" > "$WORK/serial.clean"
mv "$WORK/serial.clean" "$LOG"

if grep -qE 'SIGSEGV|SEGV' "$LOG"; then
    echo "FAIL kernel-marco: SIGSEGV in serial log" >&2
    tail -n 60 "$LOG" >&2
    exit 1
fi

if grep -qE 'workspace_names\[i\] != NULL|marco.*assert|Assertion failed' "$LOG"; then
    echo "FAIL kernel-marco: workspace_names assertion in serial log" >&2
    tail -n 60 "$LOG" >&2
    exit 1
fi

if ! awk '/MARCO_TEST_PS_START/{p=1;next} /MARCO_TEST_PS_DONE/{p=0} p' "$LOG" | grep -q marco; then
    echo "FAIL kernel-marco: no marco process in ps" >&2
    tail -n 60 "$LOG" >&2
    exit 1
fi

echo "PASS kernel-marco"

# Leave the serial log + screenshot-ish evidence under the work dir for
# inspection when a run fails in CI.
echo "==> serial log: $LOG"
