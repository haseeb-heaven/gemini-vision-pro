#!/bin/sh
# ReUnix project code; not part of original AT&T Unix.
# Host acceptance test for the MATE hybrid wrappers: exact casing of the
# wrapper binaries, .desktop entries, menu labels and acceptance markers
# (UNote, UDrive, UCalculator, UTerminal, UFiles, UEditor), plus the
# tool-driving --cli operations against stub original AT&T Unix tools.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
SRC="$ROOT/tools/sysv/mate/apps/mate-apps.c"
DESKTOP="$ROOT/tools/sysv/mate/apps/desktop"
BRANDING="$ROOT/mate/branding/applications"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/mate-apps-test.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

FAILS=0
pass() { printf 'PASS %s\n' "$1"; }
fail() { printf 'FAIL %s: %s\n' "$1" "$2"; FAILS=$((FAILS + 1)); }

# Host build (with GTK 3 when available so the UI code is type-checked too).
GTK_CFLAGS=""
GTK_LIBS=""
if pkg-config --exists gtk+-3.0 2>/dev/null; then
    GTK_CFLAGS=$(pkg-config --cflags gtk+-3.0)
    GTK_LIBS=$(pkg-config --libs gtk+-3.0)
fi

build_app() {
    name="$1"
    def="$2"
    if [ -n "$GTK_LIBS" ]; then
        # shellcheck disable=SC2086
        cc -std=c11 -O1 -DREUNIX_HAVE_GTK -DMATE_APP_$def $GTK_CFLAGS \
            "$SRC" -o "$WORK/$name" $GTK_LIBS 2>"$WORK/$name.build.log" && return 0
    fi
    # shellcheck disable=SC2086
    cc -std=c11 -O1 -DMATE_APP_$def $GTK_CFLAGS "$SRC" -o "$WORK/$name" ||
        { cat "$WORK/$name.build.log" 2>/dev/null || true; return 1; }
}

for spec in UNote:UNOTE UDrive:UDRIVE UCalculator:UCALCULATOR \
            UTerminal:UTERMINAL UFiles:UFILES UEditor:UEDITOR; do
    name=${spec%%:*}
    def=${spec##*:}
    build_app "$name" "$def" || { echo "FAIL build $name"; exit 1; }
done

# ---------------------------------------------------------------- labels
check_label() {
    name="$1"
    expect="$2"
    got=$("$WORK/$name" --label)
    if [ "$got" = "$expect" ]; then
        pass "REUNIX_MATE_APP_${name}_LABEL"
    else
        fail "REUNIX_MATE_APP_${name}_LABEL" "got '$got' want '$expect'"
    fi
}
check_label UNote "[HYBRID] UNote - C11 front-end + AT&T System V /usr/bin/ed"
check_label UDrive "[HYBRID] UDrive - C11 front-end + AT&T System V df/du"
check_label UCalculator "[HYBRID] UCalculator - C11 front-end + AT&T System V bc/dc"
check_label UTerminal "[HYBRID] UTerminal - MATE terminal + AT&T System V /bin/sh"
check_label UFiles "[HYBRID] UFiles - C11 front-end + AT&T System V ls/cp/mv/tar/compress"
check_label UEditor "[HYBRID] UEditor - C11 front-end + AT&T System V /usr/bin/ed"

# ------------------------------------------------------------ .desktop files
for name in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    f="$DESKTOP/$name.desktop"
    if [ ! -f "$f" ]; then
        fail "REUNIX_MATE_APP_${name}_DESKTOP" "missing $f"
        continue
    fi
    if grep -qx "Name=HYBRID - $name" "$f" && \
       grep -qx "Exec=/usr/local/mate/bin/$name" "$f"; then
        pass "REUNIX_MATE_APP_${name}_DESKTOP"
    else
        fail "REUNIX_MATE_APP_${name}_DESKTOP" "label or Exec mismatch"
    fi
done
for lower in UNote UDrive UCalculator UTerminal UFiles UEditor; do
    l=$(printf '%s' "$lower" | sed 's/^U/u/')
    if ls "$DESKTOP" | grep -Fxq "$l.desktop"; then
        fail "REUNIX_MATE_APP_${lower}_CASING" "lowercase entry $l.desktop exists"
    fi
done
if grep -qx 'Name=ORIGINAL - ed (AT&T UNIX System V)' "$DESKTOP/ORIGINAL-ed.desktop" && \
   grep -qx 'Name=ORIGINAL - vi (AT&T UNIX System V)' "$DESKTOP/ORIGINAL-vi.desktop" && \
   grep -qx 'Name=ORIGINAL - sh (AT&T UNIX System V)' "$DESKTOP/ORIGINAL-sh.desktop" && \
   grep -qx 'Name=MODERN - MATE Terminal' "$DESKTOP/MODERN-mate-terminal.desktop" && \
   grep -qx 'Name=MODERN - Pluma (MATE editor)' "$DESKTOP/MODERN-pluma.desktop" && \
   grep -qx 'Name=MODERN - Caja (MATE files)' "$DESKTOP/MODERN-caja.desktop"; then
    pass "REUNIX_MATE_LABELS_ORIGINAL_MODERN"
else
    fail "REUNIX_MATE_LABELS_ORIGINAL_MODERN" "ORIGINAL/MODERN menu labels incomplete"
fi
bad=""
for f in "$BRANDING"/*.desktop; do
    b=$(basename "$f")
    case "$b" in
        U[A-Z]*) ;;
        *) bad="$bad $b" ;;
    esac
done
if [ -z "$bad" ]; then
    pass "REUNIX_MATE_BRANDING_CASING"
else
    fail "REUNIX_MATE_BRANDING_CASING" "non U+CamelCase entries:$bad"
fi

# ---------------------------------------------------------------- stub tools
TROOT="$WORK/root"
STUB_LOG="$WORK/stub.log"
mkdir -p "$TROOT/usr/bin" "$TROOT/usr/X/bin" "$TROOT/bin" "$TROOT/usr/local/mate/bin"
mkstub() {
    tool="$1"
    cat > "$tool" <<'STUB'
#!/bin/sh
echo "$(basename "$0")" >> "$STUB_LOG"
cat > "$STUB_LOG.stdin"
case "$(basename "$0")" in
  df) echo "Filesystem 1024-blocks Used Stripe";;
  dc|bc) echo "5";;
  ed) echo "ed-stub-output";;
  ls) echo "ls-stub-output";;
  *) echo "ok";;
esac
exit 0
STUB
    chmod 755 "$tool"
}
for t in ed df du dc bc ls cp mv mkdir rm compress; do
    mkstub "$TROOT/usr/bin/$t"
done
mkdir -p "$TROOT/usr/sbin"
mkstub "$TROOT/usr/sbin/tar"
mkstub "$TROOT/usr/X/bin/xterm"
cp "$TROOT/usr/X/bin/xterm" "$TROOT/bin/sh"
export REUNIX_TOOL_ROOT="$TROOT"
export STUB_LOG

reset_log() {
    : > "$STUB_LOG"
    : > "$STUB_LOG.stdin"
}
out=$("$WORK/UNote" --cli add "$WORK/notes.txt" "hello world")
if grep -q '^ed$' "$STUB_LOG" && \
   grep -q hello "$STUB_LOG.stdin" && \
   printf '%s' "$out" | grep -q 'ed-stub-output'; then
    pass "REUNIX_MATE_APP_UNOTE_OK"
else
    fail "REUNIX_MATE_APP_UNOTE_OK" "add note did not drive ed: $out"
fi
reset_log
touch "$WORK/notes.txt"
"$WORK/UNote" --cli list "$WORK/notes.txt" >/dev/null
if grep -q '^ed$' "$STUB_LOG" && grep -q '1,$p' "$STUB_LOG.stdin"; then
    pass "REUNIX_MATE_APP_UNOTE_LIST_OK"
else
    fail "REUNIX_MATE_APP_UNOTE_LIST_OK" "list did not send 1,\$p to ed"
fi
reset_log
"$WORK/UNote" --cli clear "$WORK/notes.txt" >/dev/null
if grep -q '1,$d' "$STUB_LOG.stdin"; then
    pass "REUNIX_MATE_APP_UNOTE_CLEAR_OK"
else
    fail "REUNIX_MATE_APP_UNOTE_CLEAR_OK" "clear did not send 1,\$d to ed"
fi

reset_log
out=$("$WORK/UDrive" --cli drives)
if grep -q '^df$' "$STUB_LOG" && printf '%s' "$out" | grep -q 'Filesystem'; then
    pass "REUNIX_MATE_APP_UDRIVE_OK"
else
    fail "REUNIX_MATE_APP_UDRIVE_OK" "df not driven: $out"
fi
reset_log
"$WORK/UDrive" --cli usage /tmp >/dev/null
if grep -q '^du$' "$STUB_LOG" && grep -q '^du$' "$STUB_LOG"; then
    pass "REUNIX_MATE_APP_UDRIVE_USAGE_OK"
else
    fail "REUNIX_MATE_APP_UDRIVE_USAGE_OK" "du not driven"
fi

reset_log
out=$("$WORK/UCalculator" --cli eval "2 3 +")
if grep -q '^bc$' "$STUB_LOG" && grep -q '2 3 +' "$STUB_LOG.stdin" && \
   printf '%s' "$out" | grep -q '^5$'; then
    pass "REUNIX_MATE_APP_UCALCULATOR_OK"
else
    fail "REUNIX_MATE_APP_UCALCULATOR_OK" "bc not driven: $out"
fi
rm -f "$TROOT/usr/bin/bc"
reset_log
out=$("$WORK/UCalculator" --cli eval "2 3 +")
if grep -q '^dc$' "$STUB_LOG" && grep -q '2 3 + p' "$STUB_LOG.stdin" && \
   printf '%s' "$out" | grep -q '^5$'; then
    pass "REUNIX_MATE_APP_UCALCULATOR_DC_OK"
else
    fail "REUNIX_MATE_APP_UCALCULATOR_DC_OK" "dc fallback not driven: $out"
fi

out=$("$WORK/UTerminal" --cli spawntest)
if printf '%s' "$out" | grep -q '/usr/X/bin/xterm' && \
   printf '%s' "$out" | grep -q '/bin/sh'; then
    pass "REUNIX_MATE_APP_UTERMINAL_OK"
else
    fail "REUNIX_MATE_APP_UTERMINAL_OK" "terminal resolution failed: $out"
fi
reset_log
"$WORK/UTerminal" --cli open >/dev/null
sleep 0.3
if grep -q '^xterm$' "$STUB_LOG"; then
    pass "REUNIX_MATE_APP_UTERMINAL_OPEN_OK"
else
    fail "REUNIX_MATE_APP_UTERMINAL_OPEN_OK" "xterm not spawned"
fi

reset_log
out=$("$WORK/UFiles" --cli list "$WORK")
if grep -q '^ls$' "$STUB_LOG" && printf '%s' "$out" | grep -q 'ls-stub-output'; then
    pass "REUNIX_MATE_APP_UFILES_OK"
else
    fail "REUNIX_MATE_APP_UFILES_OK" "ls not driven: $out"
fi
for spec in "copy:a:b" "move:a:b" "mkdir:a:" "remove:a:" "compress:a:"; do
    op=${spec%%:*}
    rest=${spec#*:}
    arg1=${rest%%:*}
    arg2=${rest#*:}
    reset_log
    if [ "$op" = "copy" ] || [ "$op" = "move" ]; then
        "$WORK/UFiles" --cli "$op" "/tmp/$arg1" "/tmp/$arg2" >/dev/null
    else
        "$WORK/UFiles" --cli "$op" "/tmp/$arg1" >/dev/null
    fi
    case "$op" in
        copy) tool=cp ;;
        move) tool=mv ;;
        mkdir) tool=mkdir ;;
        remove) tool=rm ;;
        compress) tool=compress ;;
    esac
    if grep -q "^$tool\$" "$STUB_LOG"; then
        pass "REUNIX_MATE_APP_UFILES_$(echo "$op" | tr 'a-z' 'A-Z')_OK"
    else
        fail "REUNIX_MATE_APP_UFILES_$(echo "$op" | tr 'a-z' 'A-Z')_OK" "$tool not driven"
    fi
done

reset_log
"$WORK/UFiles" --cli tar "/tmp/a" "/tmp/a.tar" >/dev/null
if grep -q '^tar$' "$STUB_LOG"; then
    pass "REUNIX_MATE_APP_UFILES_TAR_OK"
else
    fail "REUNIX_MATE_APP_UFILES_TAR_OK" "tar not driven"
fi

reset_log
out=$("$WORK/UEditor" --cli open "$WORK/does-not-exist.txt")
if printf '%s' "$out" | grep -q 'New file'; then
    pass "REUNIX_MATE_APP_UEDITOR_NEW_OK"
else
    fail "REUNIX_MATE_APP_UEDITOR_NEW_OK" "new file not reported: $out"
fi
printf 'old line\n' > "$WORK/edit.txt"
reset_log
"$WORK/UEditor" --cli open "$WORK/edit.txt" >/dev/null
if grep -q '^ed$' "$STUB_LOG" && grep -q '1,$p' "$STUB_LOG.stdin"; then
    pass "REUNIX_MATE_APP_UEDITOR_OPEN_OK"
else
    fail "REUNIX_MATE_APP_UEDITOR_OPEN_OK" "ed not driven"
fi
reset_log
"$WORK/UEditor" --cli save "$WORK/edit.txt" "new line" >/dev/null
if grep -q '^ed$' "$STUB_LOG" && grep -q '1,$c' "$STUB_LOG.stdin" && \
   grep -q 'new line' "$STUB_LOG.stdin"; then
    pass "REUNIX_MATE_APP_UEDITOR_SAVE_OK"
else
    fail "REUNIX_MATE_APP_UEDITOR_SAVE_OK" "ed change script not sent"
fi
reset_log
"$WORK/UEditor" --cli save "$WORK/brand-new.txt" "fresh text" >/dev/null
if grep -q '^ed$' "$STUB_LOG" && grep -q '^a$\|^a' "$STUB_LOG.stdin" && \
   grep -q 'fresh text' "$STUB_LOG.stdin"; then
    pass "REUNIX_MATE_APP_UEDITOR_CREATE_OK"
else
    fail "REUNIX_MATE_APP_UEDITOR_CREATE_OK" "ed append script not sent"
fi

if [ "$FAILS" -eq 0 ]; then
    echo "ALL MATE HYBRID APP CHECKS PASS"
    exit 0
fi
echo "MATE HYBRID APP CHECKS FAILED: $FAILS"
exit 1
