echo "=== CONF_SHELL_POSIX_MORE ==="
PS=/usr/bin/posix-sh

if $PS -c 'i=0; until test $i -ge 3; do i=$((i+1)); done; test $i = 3' >/dev/null 2>&1; then echo "CONF_RESULT shell.until_loop PASS"; else echo "CONF_RESULT shell.until_loop FAIL"; fi
if $PS -c 'set -- a b; for x in "$@"; do :; done; test $# = 2' >/dev/null 2>&1; then echo "CONF_RESULT shell.for_positional PASS"; else echo "CONF_RESULT shell.for_positional FAIL"; fi
if $PS -c 'set -- "a b" c; n=0; for x in "$@"; do n=$((n+1)); done; test $n = 2' >/dev/null 2>&1; then echo "CONF_RESULT shell.dollar_at_spaces PASS"; else echo "CONF_RESULT shell.dollar_at_spaces FAIL"; fi
if $PS -c 'set -- a b c; IFS=:; v="$*"; test "$v" = "a:b:c"' >/dev/null 2>&1; then echo "CONF_RESULT shell.dollar_star_ifs PASS"; else echo "CONF_RESULT shell.dollar_star_ifs FAIL"; fi
if $PS -c 'IFS=:; x="a:b:c"; set -- $x; test $# = 3 && test "$2" = b' >/dev/null 2>&1; then echo "CONF_RESULT shell.ifs_splitting PASS"; else echo "CONF_RESULT shell.ifs_splitting FAIL"; fi
if $PS -c 'v=x; test "${v:+yes}" = yes; unset v; test -z "${v:+yes}"' >/dev/null 2>&1; then echo "CONF_RESULT shell.param_alt PASS"; else echo "CONF_RESULT shell.param_alt FAIL"; fi
if $PS -c 'v=a-b-c; test "${v##*-}" = c' >/dev/null 2>&1; then echo "CONF_RESULT shell.param_remove_largest_prefix PASS"; else echo "CONF_RESULT shell.param_remove_largest_prefix FAIL"; fi
if $PS -c 'v=a-b-c; test "${v%%-*}" = a' >/dev/null 2>&1; then echo "CONF_RESULT shell.param_remove_largest_suffix PASS"; else echo "CONF_RESULT shell.param_remove_largest_suffix FAIL"; fi
if $PS -c 'unset U; ( : "${U:?missing}" )' >/dev/null 2>&1; then echo "CONF_RESULT shell.param_error FAIL"; else echo "CONF_RESULT shell.param_error PASS"; fi
printf '%s\n' 'a\b' > /tmp/cf_readr
if $PS -c 'read -r x < /tmp/cf_readr; test "$x" = "a\b"' >/dev/null 2>&1; then echo "CONF_RESULT shell.read_raw PASS"; else echo "CONF_RESULT shell.read_raw FAIL"; fi
if $PS -c 'echo "one two three" | { read a b; test "$a" = one && test "$b" = "two three"; }' >/dev/null 2>&1; then echo "CONF_RESULT shell.read_rest PASS"; else echo "CONF_RESULT shell.read_rest FAIL"; fi
if $PS -c 'read x < /dev/null' >/dev/null 2>&1; then echo "CONF_RESULT shell.read_eof FAIL"; else echo "CONF_RESULT shell.read_eof PASS"; fi
if $PS -c 'printf "%05d" 42' 2>/dev/null | grep -q '^00042$'; then echo "CONF_RESULT shell.printf_width PASS"; else echo "CONF_RESULT shell.printf_width FAIL"; fi
if $PS -c 'printf "%s-%s" a b' 2>/dev/null | grep -q '^a-b$'; then echo "CONF_RESULT shell.printf_strings PASS"; else echo "CONF_RESULT shell.printf_strings FAIL"; fi
$PS -c 'cf_no_such_cmd_xyz' >/dev/null 2>&1; rc=$?; if test $rc = 127; then echo "CONF_RESULT shell.command_not_found PASS"; else echo "CONF_RESULT shell.command_not_found FAIL"; fi
if $PS -c 'sleep 0 & p=$!; test $p -gt 0; wait $p' >/dev/null 2>&1; then echo "CONF_RESULT shell.background_wait PASS"; else echo "CONF_RESULT shell.background_wait FAIL"; fi
if $PS -c 'false & p=$!; wait $p; test $? = 1' >/dev/null 2>&1; then echo "CONF_RESULT shell.wait_status PASS"; else echo "CONF_RESULT shell.wait_status FAIL"; fi
if $PS -c 'trap "exit 7" TERM; kill -TERM $$' >/dev/null 2>&1; then echo "CONF_RESULT shell.trap_term FAIL"; else rc=$?; if test $rc = 7; then echo "CONF_RESULT shell.trap_term PASS"; else echo "CONF_RESULT shell.trap_term FAIL"; fi; fi
if $PS -c 'set -u; echo $CF_UNSET_VALUE_XYZ' >/dev/null 2>&1; then echo "CONF_RESULT shell.nounset FAIL"; else echo "CONF_RESULT shell.nounset PASS"; fi
if $PS -c 'set -- a; shift 2' >/dev/null 2>&1; then echo "CONF_RESULT shell.shift_overflow FAIL"; else echo "CONF_RESULT shell.shift_overflow PASS"; fi
if $PS -c 'set -- a b; set --; test $# = 0' >/dev/null 2>&1; then echo "CONF_RESULT shell.set_clear PASS"; else echo "CONF_RESULT shell.set_clear FAIL"; fi
if $PS -c 'test $((2 + 3 * 4)) = 14' >/dev/null 2>&1; then echo "CONF_RESULT shell.arithmetic_precedence PASS"; else echo "CONF_RESULT shell.arithmetic_precedence FAIL"; fi
if $PS -c 'test $((5 > 3)) = 1 && test $((2 == 3)) = 0' >/dev/null 2>&1; then echo "CONF_RESULT shell.arithmetic_compare PASS"; else echo "CONF_RESULT shell.arithmetic_compare FAIL"; fi
if $PS -c 'x=b; case $x in a|b) exit 0;; *) exit 1;; esac' >/dev/null 2>&1; then echo "CONF_RESULT shell.case_alternation PASS"; else echo "CONF_RESULT shell.case_alternation FAIL"; fi
if $PS -c 'n=0; for x in a b c; do n=$((n+1)); done; test $n = 3' >/dev/null 2>&1; then echo "CONF_RESULT shell.for_list PASS"; else echo "CONF_RESULT shell.for_list FAIL"; fi
if $PS -c 'x=1; { x=2; }; test $x = 2' >/dev/null 2>&1; then echo "CONF_RESULT shell.brace_group_env PASS"; else echo "CONF_RESULT shell.brace_group_env FAIL"; fi
$PS -c '(exit 7)' >/dev/null 2>&1; rc=$?; if test $rc = 7; then echo "CONF_RESULT shell.subshell_exit PASS"; else echo "CONF_RESULT shell.subshell_exit FAIL"; fi
rm -f /tmp/cf_over
if $PS -c 'set -C; echo hi >| /tmp/cf_over; test -s /tmp/cf_over' >/dev/null 2>&1; then echo "CONF_RESULT shell.noclobber_override PASS"; else echo "CONF_RESULT shell.noclobber_override FAIL"; fi
if $PS -c 'export CF_X=1; /usr/bin/posix-sh -c "test \"\$CF_X\" = 1" && unset CF_X && /usr/bin/posix-sh -c "test -z \"\$CF_X\""' >/dev/null 2>&1; then echo "CONF_RESULT shell.export_unset PASS"; else echo "CONF_RESULT shell.export_unset FAIL"; fi
if $PS -c 'x=1; f() { local x=2; test $x = 2; }; f; test $x = 1' >/dev/null 2>&1; then echo "CONF_RESULT shell.local_scope PASS"; else echo "CONF_RESULT shell.local_scope FAIL"; fi
$PS -c 'f() { false; }; f' >/dev/null 2>&1; rc=$?; if test $rc = 1; then echo "CONF_RESULT shell.function_status PASS"; else echo "CONF_RESULT shell.function_status FAIL"; fi
rm -f /tmp/cf_err
if $PS -c '/bin/sh -c "echo oops >&2" 2>/tmp/cf_err; test -s /tmp/cf_err' >/dev/null 2>&1; then echo "CONF_RESULT shell.stderr_redirect PASS"; else echo "CONF_RESULT shell.stderr_redirect FAIL"; fi
cat > /tmp/cf_hd_script.sh <<'HDSCRIPT'
cat <<'END' > /tmp/cf_hd_out
$HOME
END
grep -q '^\$HOME$' /tmp/cf_hd_out
HDSCRIPT
if $PS /tmp/cf_hd_script.sh >/dev/null 2>&1; then echo "CONF_RESULT shell.quoted_heredoc PASS"; else echo "CONF_RESULT shell.quoted_heredoc FAIL"; fi
rm -rf /tmp/cf_globdir; mkdir /tmp/cf_globdir; touch /tmp/cf_globdir/a1 /tmp/cf_globdir/b2 /tmp/cf_globdir/c3
if $PS -c 'cd /tmp/cf_globdir; set -- ?; test $# = 3; set -- [ab]*; test $# = 2' >/dev/null 2>&1; then echo "CONF_RESULT shell.glob_bracket PASS"; else echo "CONF_RESULT shell.glob_bracket FAIL"; fi
if $PS -c 'v=$(printf "x\n\n\n"); test "$v" = x' >/dev/null 2>&1; then echo "CONF_RESULT shell.cmdsub_strip_newlines PASS"; else echo "CONF_RESULT shell.cmdsub_strip_newlines FAIL"; fi
mkdir -p /tmp/cf_home
if HOME=/tmp/cf_home $PS -c 'cd; pwd' 2>/dev/null | grep -q '^/tmp/cf_home$'; then echo "CONF_RESULT shell.cd_home PASS"; else echo "CONF_RESULT shell.cd_home FAIL"; fi
if $PS -c 'cd /tmp; test "$(pwd)" = /tmp' >/dev/null 2>&1; then echo "CONF_RESULT shell.pwd_builtin PASS"; else echo "CONF_RESULT shell.pwd_builtin FAIL"; fi
if $PS -c ':; test $? = 0' >/dev/null 2>&1; then echo "CONF_RESULT shell.colon_status PASS"; else echo "CONF_RESULT shell.colon_status FAIL"; fi
$PS -c 'false; exit' >/dev/null 2>&1; rc=$?; if test $rc = 1; then echo "CONF_RESULT shell.exit_default_status PASS"; else echo "CONF_RESULT shell.exit_default_status FAIL"; fi
if $PS -c 'echo() { printf wrong; }; command echo right' 2>/dev/null | grep -q '^right$'; then echo "CONF_RESULT shell.command_bypass_function PASS"; else echo "CONF_RESULT shell.command_bypass_function FAIL"; fi
if $PS -c 'set -- -a -b val; getopts "ab:" o || exit 1; test "$o" = a || exit 2; getopts "ab:" o || exit 3; test "$o" = b || exit 4; test "$OPTARG" = val || exit 5' >/dev/null 2>&1; then echo "CONF_RESULT shell.getopts_short PASS"; else echo "CONF_RESULT shell.getopts_short FAIL"; fi
if $PS -c 'x=1; readonly x; x=2 2>/dev/null; test $? -ne 0; test $x = 1' >/dev/null 2>&1; then echo "CONF_RESULT shell.readonly_guard PASS"; else echo "CONF_RESULT shell.readonly_guard FAIL"; fi
if $PS -c 'cd /tmp; mkdir -p cf_tf; test -d cf_tf && test ! -f cf_tf; touch cf_tf/f; test -f cf_tf/f && test ! -d cf_tf/f; rm -rf cf_tf' >/dev/null 2>&1; then echo "CONF_RESULT shell.test_file_ops PASS"; else echo "CONF_RESULT shell.test_file_ops FAIL"; fi
if $PS -c '! false' >/dev/null 2>&1; then echo "CONF_RESULT shell.pipeline_negate PASS"; else echo "CONF_RESULT shell.pipeline_negate FAIL"; fi
if $PS -c 'false && echo bad || echo ok' 2>/dev/null | grep -q '^ok$'; then echo "CONF_RESULT shell.and_or_shortcircuit PASS"; else echo "CONF_RESULT shell.and_or_shortcircuit FAIL"; fi
if $PS -c 'i=0; while test $i -lt 5; do i=$((i+1)); if test $i = 2; then continue; fi; if test $i = 4; then break; fi; done; test $i = 4' >/dev/null 2>&1; then echo "CONF_RESULT shell.while_break_continue PASS"; else echo "CONF_RESULT shell.while_break_continue FAIL"; fi
echo "=== CONF_SHELL_POSIX_MORE_END ==="
