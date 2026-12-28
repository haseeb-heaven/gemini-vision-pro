#!/bin/sh
# ReUnix project code; not part of original Research Unix V7.
# Host tests for the POSIX options added to the clean-room userland:
# cat -u, cp -f, mv -f, mkdir -p, mkfifo -m and touch -c.

set -eu

BIN_DIR="${1:-.}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

fail() {
    echo "FAIL posix-options: $1" >&2
    exit 1
}

cd "${TMP_DIR}"

printf 'alpha\nbeta\n' > in
printf 'gamma\n' > other

# --- cat -u ---------------------------------------------------------------
"${OLDPWD}/${BIN_DIR}/cat" -u in > cat.out
cmp -s in cat.out || fail "cat -u file"
printf 'from stdin\n' | "${OLDPWD}/${BIN_DIR}/cat" -u > cat.stdin
printf 'from stdin\n' > cat.exp
cmp -s cat.stdin cat.exp || fail "cat -u stdin"
"${OLDPWD}/${BIN_DIR}/cat" -u in other > cat.multi
cat in other > cat.multi.exp
cmp -s cat.multi cat.multi.exp || fail "cat -u multiple files"

# --- cp -f ----------------------------------------------------------------
printf 'replacement\n' > src
printf 'old\n' > dst
chmod 400 dst
"${OLDPWD}/${BIN_DIR}/cp" -f src dst || fail "cp -f read-only target"
cmp -s src dst || fail "cp -f content"
mkdir cdir
"${OLDPWD}/${BIN_DIR}/cp" src cdir || fail "cp into directory"
cmp -s src cdir/src || fail "cp into directory content"
[ "$("${OLDPWD}/${BIN_DIR}/cp" src cdir | wc -l | tr -d ' ')" = "0" ] || fail "cp into directory output"

# --- mv -f ----------------------------------------------------------------
printf 'new\n' > m1
printf 'old\n' > m2
chmod 400 m2
"${OLDPWD}/${BIN_DIR}/mv" -f m1 m2 || fail "mv -f read-only target"
[ "$(cat m2)" = "new" ] || fail "mv -f content"
[ ! -e m1 ] || fail "mv -f removed source"
mkdir mdir
printf 'move\n' > m3
"${OLDPWD}/${BIN_DIR}/mv" m3 mdir || fail "mv into directory"
[ "$(cat mdir/m3)" = "move" ] || fail "mv into directory content"
[ ! -e m3 ] || fail "mv into directory removed source"

# --- mkdir -p -------------------------------------------------------------
"${OLDPWD}/${BIN_DIR}/mkdir" -p a/b/c || fail "mkdir -p nested"
[ -d a/b/c ] || fail "mkdir -p created nested"
"${OLDPWD}/${BIN_DIR}/mkdir" -p a/b/c || fail "mkdir -p existing directory"
printf 'file\n' > blocker
if "${OLDPWD}/${BIN_DIR}/mkdir" -p blocker/sub 2>/dev/null; then
    fail "mkdir -p through regular file"
fi
"${OLDPWD}/${BIN_DIR}/mkdir" -m 700 priv || fail "mkdir -m"
[ "$(ls -ld priv | cut -c1-10)" = "drwx------" ] || fail "mkdir -m mode bits"

# --- mkfifo -m ------------------------------------------------------------
"${OLDPWD}/${BIN_DIR}/mkfifo" -m 600 fifo1 || fail "mkfifo -m"
[ -p fifo1 ] || fail "mkfifo created FIFO"
[ "$(ls -ld fifo1 | cut -c1-10)" = "prw-------" ] || fail "mkfifo -m mode bits"
"${OLDPWD}/${BIN_DIR}/mkfifo" -m640 fifo2 || fail "mkfifo -mMODE"
[ "$(ls -ld fifo2 | cut -c1-10)" = "prw-r-----" ] || fail "mkfifo -mMODE bits"

# --- touch -c -------------------------------------------------------------
rm -f missing
"${OLDPWD}/${BIN_DIR}/touch" -c missing || fail "touch -c missing file status"
[ ! -e missing ] || fail "touch -c created a file"
"${OLDPWD}/${BIN_DIR}/touch" created || fail "touch create"
[ -f created ] || fail "touch created file"
"${OLDPWD}/${BIN_DIR}/touch" -c created || fail "touch -c existing"
[ -f created ] || fail "touch -c removed file"

echo "PASS posix-options"
