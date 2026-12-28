PATH=/usr/bin:/bin
export PATH
HOME=/
export HOME
cd /tmp || exit 1
echo "=== APPS_GUEST_BEGIN ==="

printf 'a\naa\naaa\naaaa\nb\n' > rep.in
grep -E '^a{2,3}$' rep.in > rep.out
printf 'aa\naaa\n' > rep.exp
if cmp -s rep.out rep.exp; then echo PASS-apps-grep-ere-brace; else echo FAIL-apps-grep-ere-brace; cat rep.out; fi
grep '^a\{2\}$' rep.in > rep2.out
printf 'aa\n' > rep2.exp
if cmp -s rep2.out rep2.exp; then echo PASS-apps-grep-bre-brace; else echo FAIL-apps-grep-bre-brace; cat rep2.out; fi
printf '9\nx\n' > cls.in
grep '[[:digit:]]' cls.in > cls.out
printf '9\n' > cls.exp
if cmp -s cls.out cls.exp; then echo PASS-apps-grep-posix-class; else echo FAIL-apps-grep-posix-class; cat cls.out; fi
printf 'cat\nconcat\n' > word.in
grep -w cat word.in > word.out
printf 'cat\n' > word.exp
if cmp -s word.out word.exp; then echo PASS-apps-grep-word; else echo FAIL-apps-grep-word; fi
printf 'a\nb\n\n' > empty.in
grep '' empty.in > empty.out
if cmp -s empty.in empty.out; then echo PASS-apps-grep-empty-pattern; else echo FAIL-apps-grep-empty-pattern; cat empty.out; fi

printf '%.2f\n' 3.14159 > pf.out
printf '3.14\n' > pf.exp
if cmp -s pf.out pf.exp; then echo PASS-apps-printf-float; else echo FAIL-apps-printf-float; cat pf.out; fi
printf '%.3s|%05d\n' abcdef 42 > ps.out
printf 'abc|00042\n' > ps.exp
if cmp -s ps.out ps.exp; then echo PASS-apps-printf-precision; else echo FAIL-apps-printf-precision; cat ps.out; fi

if test -z "`seq 5 1`"; then echo PASS-apps-seq-no-decrement; else echo FAIL-apps-seq-no-decrement; fi

echo "=== APPS_BUILD_AND_RUN ==="
cat > miniword.c <<'EOF'
#include <stdio.h>
int main()
{
    int c, lines, inword, words;
    lines = 0;
    words = 0;
    inword = 0;
    while ((c = getchar()) != -1) {
        if (c == '\n') {
            lines++;
        }
        if (c == ' ' || c == '\n' || c == '\t') {
            inword = 0;
        } else if (!inword) {
            inword = 1;
            words++;
        }
    }
    printf("%d %d\n", lines, words);
    return 0;
}
EOF
cc -o miniword miniword.c > cc.log 2>&1
if test "$?" = "0"; then echo PASS-apps-cc; else echo FAIL-apps-cc; cat cc.log; fi
printf 'one two\nthree\n' > mw.in
./miniword < mw.in > mw.out
printf '2 3\n' > mw.exp
if cmp -s mw.out mw.exp; then echo PASS-apps-run; else echo FAIL-apps-run; cat mw.out; fi
printf 'all: miniword\n' > makefile
make > make.log 2>&1
if test "$?" = "0"; then echo PASS-apps-make; else echo FAIL-apps-make; cat make.log; fi

echo "=== APPS_PIPELINE ==="
cat > access.log <<'EOF'
GET /index.html 200
GET /about.html 200
POST /login 302
GET /index.html 200
GET /missing 404
GET /index.html 200
EOF
grep -E '^(GET|POST) ' access.log > req.log
cut -d' ' -f2 req.log > paths.log
sort paths.log | uniq -c > counts.log
sort -rn counts.log > sorted.log
head -n 1 sorted.log > top.log
./miniword < top.log > top.words
printf '1 2\n' > top.exp
if cmp -s top.words top.exp; then echo PASS-apps-pipeline; else echo FAIL-apps-pipeline; cat top.log; cat top.words; fi

echo "=== APPS_DESKTOP_CATALOG ==="
if test -f /usr/bin/ude; then echo PASS-apps-ude-binary; else echo FAIL-apps-ude-binary; fi
strings /usr/bin/ude > ude.str
grep -i 'Terminal' ude.str | head -1 > ude.term
if test -s ude.term; then echo PASS-apps-catalog-terminal; else echo FAIL-apps-catalog-terminal; fi
grep -i 'Calculator' ude.str | head -1 > ude.calc
if test -s ude.calc; then echo PASS-apps-catalog-calculator; else echo FAIL-apps-catalog-calculator; fi
grep -i 'System Monitor' ude.str | head -1 > ude.mon
if test -s ude.mon; then echo PASS-apps-catalog-monitor; else echo FAIL-apps-catalog-monitor; fi

echo "=== APPS_GUEST_END ==="
