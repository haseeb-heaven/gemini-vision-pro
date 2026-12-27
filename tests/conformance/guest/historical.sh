echo "=== CONF_HISTORICAL ==="
rm -rf /tmp/confhist
mkdir /tmp/confhist
cd /tmp/confhist || exit 1
printf 'line one\nline two\n' > h.in

if test -f /bin/v7sh; then
  out=`/bin/v7sh -c 'echo v7sh'`
  test "$out" = v7sh && echo "CONF_RESULT historical.v7_sh PASS" || echo "CONF_RESULT historical.v7_sh FAIL"
else echo "CONF_RESULT historical.v7_sh UNSUPPORTED"; fi

if test -f /bin/ed; then
  printf 'alpha\nbeta\n' > ed.in
  ed ed.in >/dev/null 2>&1 <<EDEOF
2a
gamma
.
w
q
EDEOF
  out=`cat ed.in`
  exp=`printf 'alpha\nbeta\ngamma'`
  test "$out" = "$exp" && echo "CONF_RESULT historical.v7_ed PASS" || echo "CONF_RESULT historical.v7_ed FAIL"
else echo "CONF_RESULT historical.v7_ed UNSUPPORTED"; fi

if test -f /bin/sort; then
  out=`printf 'c\na\nb\n' | sort`
  exp=`printf 'a\nb\nc'`
  test "$out" = "$exp" && echo "CONF_RESULT historical.v7_sort PASS" || echo "CONF_RESULT historical.v7_sort FAIL"
else echo "CONF_RESULT historical.v7_sort UNSUPPORTED"; fi

if test -f /bin/grep; then
  grep 'line two' h.in >/dev/null && echo "CONF_RESULT historical.v7_grep PASS" || echo "CONF_RESULT historical.v7_grep FAIL"
else echo "CONF_RESULT historical.v7_grep UNSUPPORTED"; fi

if test -f /bin/sed; then
  out=`sed 's/one/1/' h.in | head -n 1`
  test "$out" = "line 1" && echo "CONF_RESULT historical.v7_sed PASS" || echo "CONF_RESULT historical.v7_sed FAIL"
else echo "CONF_RESULT historical.v7_sed UNSUPPORTED"; fi

if test -f /bin/awk; then
  out=`printf '4 5\n' | awk '{print $2}'`
  test "$out" = 5 && echo "CONF_RESULT historical.v7_awk PASS" || echo "CONF_RESULT historical.v7_awk FAIL"
else echo "CONF_RESULT historical.v7_awk UNSUPPORTED"; fi

if test -f /bin/cc; then
  printf 'int main(void){return 0;}\n' > c.c
  if cc c.c -o c.bin >/dev/null 2>&1 && test -f c.bin; then echo "CONF_RESULT historical.v7_cc PASS"; else echo "CONF_RESULT historical.v7_cc FAIL"; fi
else echo "CONF_RESULT historical.v7_cc UNSUPPORTED"; fi

if test -f /bin/make; then
  printf 'made:\n\techo made > made.txt\n' > Makefile
  if make >/dev/null 2>&1 && test -f made.txt; then echo "CONF_RESULT historical.v7_make PASS"; else echo "CONF_RESULT historical.v7_make FAIL"; fi
else echo "CONF_RESULT historical.v7_make UNSUPPORTED"; fi

if test -f /bin/ar; then
  ar >/dev/null 2>&1; test $? -ne 127 && echo "CONF_RESULT historical.v7_ar PASS" || echo "CONF_RESULT historical.v7_ar FAIL"
else echo "CONF_RESULT historical.v7_ar UNSUPPORTED"; fi

if test -f /bin/csh; then
  out=`/bin/csh -c 'echo cshok' 2>/dev/null`
  test "$out" = cshok && echo "CONF_RESULT historical.v7_csh PASS" || echo "CONF_RESULT historical.v7_csh FAIL"
else echo "CONF_RESULT historical.v7_csh UNSUPPORTED"; fi

echo "=== CONF_HISTORICAL_END ==="
