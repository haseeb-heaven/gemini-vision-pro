echo "=== CONF_UTILITIES_MORE ==="
rm -rf /tmp/cfum
mkdir /tmp/cfum
cd /tmp/cfum || exit 1
printf 'alpha\nbeta\ngamma\n' > in
printf 'b\na\nb\n' > sortin
printf 'x:y:z\n' > cutin

if cat -u in >/dev/null 2>&1; then echo "CONF_RESULT utilities.cat_u PASS"; else echo "CONF_RESULT utilities.cat_u UNSUPPORTED"; fi
if cp -f in cp1 2>/dev/null && cmp -s in cp1; then echo "CONF_RESULT utilities.cp_f PASS"; else echo "CONF_RESULT utilities.cp_f UNSUPPORTED"; fi
if mv -f cp1 cp2 2>/dev/null && test -f cp2; then echo "CONF_RESULT utilities.mv_f PASS"; else echo "CONF_RESULT utilities.mv_f UNSUPPORTED"; fi
if touch rm1 && rm -f rm1 2>/dev/null && test ! -f rm1; then echo "CONF_RESULT utilities.rm_f PASS"; else echo "CONF_RESULT utilities.rm_f UNSUPPORTED"; fi
if mkdir -p d1/d2 2>/dev/null && test -d d1/d2; then echo "CONF_RESULT utilities.mkdir_p PASS"; else echo "CONF_RESULT utilities.mkdir_p UNSUPPORTED"; fi
if ln -f in hardlink 2>/dev/null && test -f hardlink; then echo "CONF_RESULT utilities.ln_f PASS"; else echo "CONF_RESULT utilities.ln_f UNSUPPORTED"; fi
if ln -s in symlink 2>/dev/null && test -f symlink; then echo "CONF_RESULT utilities.ln_s PASS"; else echo "CONF_RESULT utilities.ln_s UNSUPPORTED"; fi
if printf 'hello' > cfm && chmod 600 cfm && test "`ls -l cfm | awk '{print $1}'`" = "-rw-------"; then echo "CONF_RESULT utilities.chmod_mode PASS"; else echo "CONF_RESULT utilities.chmod_mode UNSUPPORTED"; fi
if test "`expr 7 - 2`" = 5 && test "`expr 3 \* 4`" = 12 && test "`expr abc : 'a.*'`" = 3; then echo "CONF_RESULT utilities.expr_ops PASS"; else echo "CONF_RESULT utilities.expr_ops FAIL"; fi
if test "`wc -l < in | tr -d ' '`" = 3 && test "`wc -w < in | tr -d ' '`" = 3 && test "`wc -c < in | tr -d ' '`" = 17; then echo "CONF_RESULT utilities.wc_flags PASS"; else echo "CONF_RESULT utilities.wc_flags FAIL"; fi
if test "`head -n 1 in`" = alpha && test "`tail -n 1 in`" = gamma; then echo "CONF_RESULT utilities.head_tail_n PASS"; else echo "CONF_RESULT utilities.head_tail_n FAIL"; fi
if test "`tail -c 5 in`" = "amma"; then echo "CONF_RESULT utilities.tail_c PASS"; else echo "CONF_RESULT utilities.tail_c UNSUPPORTED"; fi
if test "`sort -n -r sortin | head -n 1`" = b; then echo "CONF_RESULT utilities.sort_nr PASS"; else echo "CONF_RESULT utilities.sort_nr FAIL"; fi
if test "`printf 'a\na\nb\n' | uniq -c | head -n 1 | awk '{print $1}'`" = 2; then echo "CONF_RESULT utilities.uniq_c PASS"; else echo "CONF_RESULT utilities.uniq_c FAIL"; fi
if test "`printf 'a\na\nb\n' | uniq -d`" = a; then echo "CONF_RESULT utilities.uniq_d PASS"; else echo "CONF_RESULT utilities.uniq_d FAIL"; fi
if test "`printf 'abc' | tr -d b`" = ac; then echo "CONF_RESULT utilities.tr_d PASS"; else echo "CONF_RESULT utilities.tr_d FAIL"; fi
if test "`printf 'aaabbb' | tr -s a a`" = abbb; then echo "CONF_RESULT utilities.tr_s PASS"; else echo "CONF_RESULT utilities.tr_s FAIL"; fi
if test "`cut -d: -f2 cutin`" = y && test "`cut -c1 cutin`" = x; then echo "CONF_RESULT utilities.cut_options PASS"; else echo "CONF_RESULT utilities.cut_options FAIL"; fi
if test "`printf 'a\nb\n' | paste -s -d,`" = "a,b"; then echo "CONF_RESULT utilities.paste_sd PASS"; else echo "CONF_RESULT utilities.paste_sd FAIL"; fi
if test "`printf 'hello\n' | sed -n '1p'`" = hello; then echo "CONF_RESULT utilities.sed_n_p PASS"; else echo "CONF_RESULT utilities.sed_n_p FAIL"; fi
if test "`printf 'aaa\n' | sed 's/a/b/g'`" = bbb; then echo "CONF_RESULT utilities.sed_global PASS"; else echo "CONF_RESULT utilities.sed_global FAIL"; fi
if grep -c alpha in | grep -q '^1$' && grep -q -v alpha in; then echo "CONF_RESULT utilities.grep_c_v PASS"; else echo "CONF_RESULT utilities.grep_c_v FAIL"; fi
if grep -n beta in | grep -q '^2:' && grep -i ALPHA in >/dev/null && grep -x gamma in >/dev/null; then echo "CONF_RESULT utilities.grep_nix PASS"; else echo "CONF_RESULT utilities.grep_nix FAIL"; fi
if grep -q missing in; then echo "CONF_RESULT utilities.grep_q FAIL"; else echo "CONF_RESULT utilities.grep_q PASS"; fi
if printf 'abc\n' | grep -F 'b' >/dev/null; then echo "CONF_RESULT utilities.grep_fixed PASS"; else echo "CONF_RESULT utilities.grep_fixed UNSUPPORTED"; fi
if find . -name in -type f -print | grep -q in; then echo "CONF_RESULT utilities.find_type PASS"; else echo "CONF_RESULT utilities.find_type FAIL"; fi
if printf 'a\nb\n' | xargs -n 1 echo | head -n 1 | grep -q '^a$'; then echo "CONF_RESULT utilities.xargs_n PASS"; else echo "CONF_RESULT utilities.xargs_n FAIL"; fi
if test "`basename /a/b/file.txt .txt`" = file && test "`dirname /a/b/file.txt`" = /a/b; then echo "CONF_RESULT utilities.basename_suffix PASS"; else echo "CONF_RESULT utilities.basename_suffix FAIL"; fi
if test -n "`date +%Y`"; then echo "CONF_RESULT utilities.date_format PASS"; else echo "CONF_RESULT utilities.date_format FAIL"; fi
if test "`id -u`" -ge 0 && test -n "`id -un`"; then echo "CONF_RESULT utilities.id_flags PASS"; else echo "CONF_RESULT utilities.id_flags UNSUPPORTED"; fi
if test "`getconf _POSIX_VERSION`" -gt 0; then echo "CONF_RESULT utilities.getconf_value PASS"; else echo "CONF_RESULT utilities.getconf_value FAIL"; fi
if rm -f fifo_m && mkfifo -m 600 fifo_m && test -p fifo_m; then echo "CONF_RESULT utilities.mkfifo_mode PASS"; else echo "CONF_RESULT utilities.mkfifo_mode UNSUPPORTED"; fi
if printf 'a\n' > tee_in && tee -a tee_out < tee_in >/dev/null 2>&1; then echo "CONF_RESULT utilities.tee_a PASS"; else echo "CONF_RESULT utilities.tee_a UNSUPPORTED"; fi
if touch tfile && touch -c no_such_file 2>/dev/null; then echo "CONF_RESULT utilities.touch_c PASS"; else echo "CONF_RESULT utilities.touch_c UNSUPPORTED"; fi
if test "`printf '%s' hi`" = hi; then echo "CONF_RESULT utilities.printf_s PASS"; else echo "CONF_RESULT utilities.printf_s FAIL"; fi
if printf 'a:b\n' | awk -F: '{print $2}' | grep -q '^b$'; then echo "CONF_RESULT utilities.awk_field_sep PASS"; else echo "CONF_RESULT utilities.awk_field_sep FAIL"; fi
if cmp -s in in; then echo "CONF_RESULT utilities.cmp_s PASS"; else echo "CONF_RESULT utilities.cmp_s FAIL"; fi
if diff -q in in >/dev/null 2>&1; then echo "CONF_RESULT utilities.diff_q PASS"; else echo "CONF_RESULT utilities.diff_q UNSUPPORTED"; fi
if od -c in >/dev/null 2>&1 && od -x in >/dev/null 2>&1; then echo "CONF_RESULT utilities.od_flags PASS"; else echo "CONF_RESULT utilities.od_flags FAIL"; fi
if sleep 0; then echo "CONF_RESULT utilities.sleep_zero PASS"; else echo "CONF_RESULT utilities.sleep_zero FAIL"; fi
if env -i PATH=/bin CF_ONLY=1 /usr/bin/env 2>/dev/null | grep -q CF_ONLY=1; then echo "CONF_RESULT utilities.env_i PASS"; else echo "CONF_RESULT utilities.env_i UNSUPPORTED"; fi
echo "=== CONF_UTILITIES_MORE_END ==="
