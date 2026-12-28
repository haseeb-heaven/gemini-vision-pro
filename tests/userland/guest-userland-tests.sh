PATH=/usr/bin:/bin
export PATH
HOME=/
export HOME
cd /tmp || exit 1
echo "=== USERLAND_GUEST_BEGIN ==="
echo a | tr a-z A-Z > pipe.out
printf 'A\n' > pipe.exp
if cmp -s pipe.out pipe.exp; then echo PASS-shell-pipeline; else echo FAIL-shell-pipeline; fi
echo one > redir.out
echo two >> redir.out
cat < redir.out > redir.copy
printf 'one\ntwo\n' > redir.exp
if cmp -s redir.copy redir.exp; then echo PASS-shell-redirection; else echo FAIL-shell-redirection; fi
bt=`echo hello`
printf 'hello\n' > bt.exp
echo "$bt" > bt.out
if cmp -s bt.out bt.exp; then echo PASS-shell-backquote; else echo FAIL-shell-backquote; fi
echo 'single $HOME' > quote.out
printf 'single $HOME\n' > quote.exp
if cmp -s quote.out quote.exp; then echo PASS-shell-single-quote; else echo FAIL-shell-single-quote; fi
echo "double $HOME" > dquote.out
printf 'double /\n' > dquote.exp
if cmp -s dquote.out dquote.exp; then echo PASS-shell-env; else echo FAIL-shell-env; fi
echo "$PATH" > path.out
printf '/usr/bin:/bin\n' > path.exp
if cmp -s path.out path.exp; then echo PASS-shell-path; else echo FAIL-shell-path; fi
false
status=$?
if test "$status" = "1"; then echo PASS-shell-status-false; else echo FAIL-shell-status-false "$status"; fi
/bin/sh -c 'exit 13'
status=$?
if test "$status" = "13"; then echo PASS-shell-exit-status; else echo FAIL-shell-exit-status "$status"; fi
/bin/sh -c 'echo sub_ok; exit 9' > sub.out
status=$?
printf 'sub_ok\n' > sub.exp
if cmp -s sub.out sub.exp && test "$status" = "9"; then echo PASS-shell-sh-c; else echo FAIL-shell-sh-c; fi
ls /bin/c* > glob.out
if test -s glob.out; then echo PASS-shell-glob; else echo FAIL-shell-glob; fi
echo alpha > edfile
ed edfile > ed.log <<EOF1
a
beta
.
w
q
EOF1
printf 'alpha\nbeta\n' > ed.exp
if cmp -s edfile ed.exp; then echo PASS-ed-edit; else echo FAIL-ed-edit; fi
echo "=== USERLAND_V7_COMMANDS ==="
mkdir v7t
echo content > v7t/a
cp v7t/a v7t/b
mv v7t/b v7t/c
cat v7t/c > v7t/catout
printf 'content\n' > v7t/exp
if cmp -s v7t/catout v7t/exp; then echo PASS-v7-cp-mv-cat; else echo FAIL-v7-cp-mv-cat; fi
rm v7t/c
ls v7t/a > v7t/lsout
if grep 'v7t/a' v7t/lsout > /dev/null; then echo PASS-v7-ls; else echo FAIL-v7-ls; fi
printf 'a\nb\n' > v7t/lines
wc -l v7t/lines > v7t/wcout
if grep '2' v7t/wcout > /dev/null; then echo PASS-v7-wc; else echo FAIL-v7-wc; fi
printf 'b\na\n' | sort > v7t/sortout
printf 'a\nb\n' > v7t/sortexp
if cmp -s v7t/sortout v7t/sortexp; then echo PASS-v7-sort; else echo FAIL-v7-sort; fi
echo hello | grep hello > v7t/grepout
if grep 'hello' v7t/grepout > /dev/null; then echo PASS-v7-grep; else echo FAIL-v7-grep; fi
echo hello | sed 's/hello/world/' > v7t/sedout
printf 'world\n' > v7t/sedexp
if cmp -s v7t/sedout v7t/sedexp; then echo PASS-v7-sed; else echo FAIL-v7-sed; fi
date > v7t/dateout
if test -s v7t/dateout; then echo PASS-v7-date; else echo FAIL-v7-date; fi
echo "=== USERLAND_COMMANDS ==="
seq 1 5 > s5
printf '1\n2\n3\n4\n5\n' > exp_s5
if cmp -s s5 exp_s5; then echo PASS-seq; else echo FAIL-seq; fi
printf '08\n09\n10\n' > exp_w
seq -w 8 10 > got_w
if cmp -s got_w exp_w; then echo PASS-seq-w; else echo FAIL-seq-w; fi
printf '3:5:7\n' > exp_s
seq -s : 3 2 7 > got_s
if cmp -s got_s exp_s; then echo PASS-seq-sep; else echo FAIL-seq-sep; fi
printf '1\n2\n3\n' > exp_h
head -n 3 s5 > got_h
if cmp -s got_h exp_h; then echo PASS-head-n; else echo FAIL-head-n; fi
printf '4\n5\n' > exp_t
tail -n 2 s5 > got_t
if cmp -s got_t exp_t; then echo PASS-tail-n; else echo FAIL-tail-n; fi
printf '3\n4\n5\n' > exp_t3
tail -3 s5 > got_t3
if cmp -s got_t3 exp_t3; then echo PASS-tail-N; else echo FAIL-tail-N; fi
printf '4\n5\n' > exp_tp
tail +4 s5 > got_tp
if cmp -s got_tp exp_tp; then echo PASS-tail-plus; else echo FAIL-tail-plus; fi
printf 'abcdef' > abc
printf 'def' > exp_tc
tail -c 3 abc > got_tc
if cmp -s got_tc exp_tc; then echo PASS-tail-c; else echo FAIL-tail-c; fi
printf 'cdef' > exp_tcp
tail -c +3 abc > got_tcp
if cmp -s got_tcp exp_tcp; then echo PASS-tail-cplus; else echo FAIL-tail-cplus; fi
printf 'a:b:c\n1:2:3\n' > cutin
printf 'a:c\n1:3\n' > exp_cutf
cut -d: -f1,3 cutin > got_cutf
if cmp -s got_cutf exp_cutf; then echo PASS-cut-f; else echo FAIL-cut-f; fi
printf 'a:\n1:\n' > exp_cutc
cut -c1-2 cutin > got_cutc
if cmp -s got_cutc exp_cutc; then echo PASS-cut-c; else echo FAIL-cut-c; fi
printf 'x\n' > p1
printf '1\n' > p2
printf 'x:1\n' > exp_paste
paste -d: p1 p2 > got_paste
if cmp -s got_paste exp_paste; then echo PASS-paste; else echo FAIL-paste; fi
printf 'abcd\nefgh\nij\n' > exp_fold
printf 'abcdefghij\n' | fold -w 4 > got_fold
if cmp -s got_fold exp_fold; then echo PASS-fold; else echo FAIL-fold; fi
printf 'a\tb\n' | expand -t 4 > exp_expand
printf 'a   b\n' > got_expand
if cmp -s exp_expand got_expand; then echo PASS-expand; else echo FAIL-expand; fi
printf 'a\tb\n' > exp_unexp
printf 'a       b\n' | unexpand -a > got_unexp
if cmp -s got_unexp exp_unexp; then echo PASS-unexpand; else echo FAIL-unexpand; fi
printf 'one two\nthree four\nfive six\n' > exp_fmt
printf 'one two three four five six\n' | fmt -w 10 > got_fmt
if cmp -s got_fmt exp_fmt; then echo PASS-fmt; else echo FAIL-fmt; fi
printf 'a b\nc d\n' > exp_xn
printf 'a b c d\n' | xargs -n 2 echo > got_xn
if cmp -s got_xn exp_xn; then echo PASS-xargs-n; else echo FAIL-xargs-n; fi
printf 'XaY\nXbY\n' > exp_xi
printf 'a\nb\n' | xargs -i echo X{}Y > got_xi
if cmp -s got_xi exp_xi; then echo PASS-xargs-i; else echo FAIL-xargs-i; fi
printf 'a b\nc d\n' > exp_xl
printf 'a b\nc d\n' | xargs -l1 echo > got_xl
if cmp -s got_xl exp_xl; then echo PASS-xargs-l; else echo FAIL-xargs-l; fi
printf '/usr/bin\n' > exp_dir
dirname /usr/bin/cut > got_dir
if cmp -s got_dir exp_dir; then echo PASS-dirname; else echo FAIL-dirname; fi
REUNIX_Z=zed printenv REUNIX_Z > got_pe
printf 'zed\n' > exp_pe
if cmp -s got_pe exp_pe; then echo PASS-printenv; else echo FAIL-printenv; fi
printf '\000\001hello\000world\000' > strin
printf 'hello\nworld\n' > exp_str
strings -n 4 strin > got_str
if cmp -s got_str exp_str; then echo PASS-strings; else echo FAIL-strings; fi
printf '%s %d\n' hello 42 > got_pf1
printf 'hello 42\n' > exp_pf1
if cmp -s got_pf1 exp_pf1; then echo PASS-printf; else echo FAIL-printf; fi
printf '%05d|%-4s|%x|%o\n' 42 ab 255 8 > got_pf2
printf '00042|ab  |ff|10\n' > exp_pf2
if cmp -s got_pf2 exp_pf2; then echo PASS-printf-flags; else echo FAIL-printf-flags; fi
id | grep 'uid=' > id.out
if test -s id.out; then echo PASS-id; else echo FAIL-id; fi
groups | grep 'wheel' > groups.out
if test -s groups.out; then echo PASS-groups; else echo FAIL-groups; fi
vmstat | grep 'memory' > vmstat.out
if test -s vmstat.out; then echo PASS-vmstat; else echo FAIL-vmstat; fi
renice 5 $$
if test "$?" = "0"; then echo PASS-renice; else echo FAIL-renice; fi
ps | grep 'COMMAND' > ps.out
if test -s ps.out; then echo PASS-ps; else echo FAIL-ps; fi
TERM=vt100 tput cols > tc.out
printf '80\n' > tc.exp
if cmp -s tc.out tc.exp; then echo PASS-tput-cols; else echo FAIL-tput-cols; fi
TERM=vt100 tput clear > tcl.out
printf '\033[;H\033[2J' > tcl.exp
if cmp -s tcl.out tcl.exp; then echo PASS-tput-clear; else echo FAIL-tput-clear; fi
TERM=vt100 tput cup 3 5 > tcup.out
printf '\033[04;06H' > tcup.exp
if cmp -s tcup.out tcup.exp; then echo PASS-tput-cup; else echo FAIL-tput-cup; fi
printf '2+3\n' | hoc > got_hoc
printf '5\n' > exp_hoc
if cmp -s got_hoc exp_hoc; then echo PASS-hoc; else echo FAIL-hoc; fi
mkdir mkw
cd mkw || exit 1
echo data > in
printf 'out: in\n\techo built > out\n' > mkfile
mk
printf 'built\n' > exp_mk
if cmp -s out exp_mk; then echo PASS-mk; else echo FAIL-mk; fi
cd /tmp || exit 1
printf 'reunix cpio payload\n' > csrc.txt
printf 'csrc.txt\n' | cpio -o > c.cpio
printf 'csrc.txt\n' > exp_cpio_t
cpio -it < c.cpio > got_cpio_t
if cmp -s got_cpio_t exp_cpio_t; then echo PASS-cpio-t; else echo FAIL-cpio-t; fi
mkdir cx
cd cx || exit 1
cpio -i < ../c.cpio
if cmp -s csrc.txt ../csrc.txt; then echo PASS-cpio-i; else echo FAIL-cpio-i; fi
cd /tmp || exit 1
printf 'ABABABABABABABAB_REUNIX_LZW_TEST\n' > lzw.in
compress -c lzw.in > lzw.Z
compress -d -c lzw.Z > lzw.out
if cmp -s lzw.in lzw.out; then echo PASS-compress; else echo FAIL-compress; fi
zcat lzw.Z > lzw.zout
if cmp -s lzw.in lzw.zout; then echo PASS-zcat-alias; else echo FAIL-zcat-alias; fi
uncompress -c lzw.Z > lzw.uout
if cmp -s lzw.in lzw.uout; then echo PASS-uncompress-alias; else echo FAIL-uncompress-alias; fi
printf 'printf: %o\n' 8 > o.out
printf 'printf: 10\n' > o.exp
if cmp -s o.out o.exp; then echo PASS-libc-printf-octal; else echo FAIL-libc-printf-octal; fi
echo "=== USERLAND_ACCOUNTS ==="
mkdir uetc
mkdir newhome
cp /etc/passwd uetc/passwd
cp /etc/group uetc/group
REUNIX_ETC=/tmp/uetc useradd -u 2000 -g 1000 -d /tmp/newhome testu > uadd.out 2>&1
if grep '^testu:' uetc/passwd > /dev/null; then echo PASS-useradd; else echo FAIL-useradd; cat uadd.out; fi
REUNIX_ETC=/tmp/uetc userdel testu > udel.out 2>&1
if grep '^testu:' uetc/passwd > /dev/null; then echo FAIL-userdel; else echo PASS-userdel; fi
echo "=== USERLAND_LIBC ==="
REUNIX_LIBC_VAR=value /bin/libc_test arg1 > libc.out
libc_rc=$?
if test "$libc_rc" = "42"; then echo PASS-libc-exit-status; else echo FAIL-libc-exit-status "$libc_rc"; fi
if grep 'LIBC_FAIL' libc.out > libc_fail.out; then echo FAIL-libc-checks; cat libc_fail.out; else echo PASS-libc-checks; fi
if grep 'LIBC_SUMMARY failures=0' libc.out > /dev/null; then echo PASS-libc-summary; else echo FAIL-libc-summary; fi
echo "=== USERLAND_FORMATS_AND_TOOLS ==="
/usr/bin/elfhello > elf.out
if grep 'REUNIX_ELF32_EXEC_OK' elf.out > /dev/null; then echo PASS-elf32-exec; else echo FAIL-elf32-exec; fi
cat /usr/bin/cut > cut.aout
if test -s cut.aout; then echo PASS-aout-command; else echo FAIL-aout-command; fi
ls /bin/cc /bin/make /bin/as /bin/ld > tools.out
if test -s tools.out; then echo PASS-dev-tools-present; else echo FAIL-dev-tools-present; fi
echo 'main() { write(1, "hi\n", 3); }' > hello.c
cc -o hello hello.c > cc.out 2>&1
cc_rc=$?
printf 'hi\n' > hello.exp
./hello > hello.out
if test "$cc_rc" = "0" && cmp -s hello.out hello.exp; then echo PASS-dev-cc; else echo FAIL-dev-cc; fi
printf 'all: hello\n' > makefile
make > make.out 2>&1
if test "$?" = "0"; then echo PASS-dev-make; else echo FAIL-dev-make; fi
echo "=== USERLAND_POSIX_OPTIONS ==="
rm -rf /tmp/opt
mkdir /tmp/opt
cd /tmp/opt || exit 1
printf 'one\ntwo\n' > in
cat -u in > cat.out
if cmp -s in cat.out; then echo PASS-cat-u; else echo FAIL-cat-u; fi
printf 'replacement\n' > src
printf 'old\n' > dst
chmod 400 dst
cp -f src dst
if cmp -s src dst; then echo PASS-cp-f; else echo FAIL-cp-f; fi
printf 'new\n' > m1
printf 'old\n' > m2
printf 'new\n' > m2.exp
chmod 400 m2
mv -f m1 m2
if cmp -s m2 m2.exp; then echo PASS-mv-f; else echo FAIL-mv-f; fi
mkdir -p a/b/c
if test -d a/b/c; then echo PASS-mkdir-p; else echo FAIL-mkdir-p; fi
mkfifo -m 600 f1
ls -l f1 > f1.out
if grep 'rw-------' f1.out > /dev/null; then echo PASS-mkfifo-m; else echo FAIL-mkfifo-m; cat f1.out; fi
touch -c missing
if test ! -f missing; then echo PASS-touch-c; else echo FAIL-touch-c; fi
cd /tmp || exit 1
echo "=== USERLAND_GUEST_END ==="
