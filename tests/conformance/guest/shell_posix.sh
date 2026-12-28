echo "=== CONF_SHELL_POSIX ==="

if /usr/bin/posix-sh -c 'v=`echo hi`; test "$v" = hi' >/dev/null 2>&1; then echo "CONF_RESULT shell.backtick_substitution PASS"; else echo "CONF_RESULT shell.backtick_substitution FAIL"; fi
if /usr/bin/posix-sh -c 'v=$(echo hi); test "$v" = hi' >/dev/null 2>&1; then echo "CONF_RESULT shell.dollar_paren_substitution PASS"; else echo "CONF_RESULT shell.dollar_paren_substitution FAIL"; fi
if /usr/bin/posix-sh -c 'test $((2 + 3)) = 5' >/dev/null 2>&1; then echo "CONF_RESULT shell.arithmetic_expansion PASS"; else echo "CONF_RESULT shell.arithmetic_expansion FAIL"; fi
if /usr/bin/posix-sh -c 'unset U; test "${U:-def}" = def' >/dev/null 2>&1; then echo "CONF_RESULT shell.parameter_default PASS"; else echo "CONF_RESULT shell.parameter_default FAIL"; fi
if /usr/bin/posix-sh -c 'v=abcdef; test "${#v}" = 6' >/dev/null 2>&1; then echo "CONF_RESULT shell.parameter_length PASS"; else echo "CONF_RESULT shell.parameter_length FAIL"; fi
if /usr/bin/posix-sh -c 'v=prefix-body-suffix; test "${v#prefix-}" = "body-suffix"' >/dev/null 2>&1; then echo "CONF_RESULT shell.parameter_strip_prefix PASS"; else echo "CONF_RESULT shell.parameter_strip_prefix FAIL"; fi
if /usr/bin/posix-sh -c 'v=prefix-body-suffix; test "${v%-suffix}" = "prefix-body"' >/dev/null 2>&1; then echo "CONF_RESULT shell.parameter_strip_suffix PASS"; else echo "CONF_RESULT shell.parameter_strip_suffix FAIL"; fi
if /usr/bin/posix-sh -c 'set -- a b c; test "$#" = 3' >/dev/null 2>&1; then echo "CONF_RESULT shell.positional_params PASS"; else echo "CONF_RESULT shell.positional_params FAIL"; fi
if /usr/bin/posix-sh -c 'f() { return 5; }; f; test $? = 5' >/dev/null 2>&1; then echo "CONF_RESULT shell.functions PASS"; else echo "CONF_RESULT shell.functions FAIL"; fi
if /usr/bin/posix-sh -c 'case ab in a*) exit 0;; *) exit 1;; esac' >/dev/null 2>&1; then echo "CONF_RESULT shell.case_statement PASS"; else echo "CONF_RESULT shell.case_statement FAIL"; fi
if /usr/bin/posix-sh -c 'i=0; while test $i -lt 1; do i=2; done; test $i = 2' >/dev/null 2>&1; then echo "CONF_RESULT shell.while_loop PASS"; else echo "CONF_RESULT shell.while_loop FAIL"; fi
if /usr/bin/posix-sh -c 'set -e; false; echo unexpected' >/dev/null 2>&1; then echo "CONF_RESULT shell.set_e FAIL"; else echo "CONF_RESULT shell.set_e PASS"; fi
if echo hello | /usr/bin/posix-sh -c 'read x; test "$x" = hello' >/dev/null 2>&1; then echo "CONF_RESULT shell.read_builtin PASS"; else echo "CONF_RESULT shell.read_builtin FAIL"; fi
if /usr/bin/posix-sh -c 'echo out > /tmp/conf_sh_redir; echo err 2>&1 >> /tmp/conf_sh_redir; test -s /tmp/conf_sh_redir' >/dev/null 2>&1; then echo "CONF_RESULT shell.redirection PASS"; else echo "CONF_RESULT shell.redirection FAIL"; fi
if /usr/bin/posix-sh -c 'trap "echo TRAPPED" 0; true' 2>/dev/null | grep TRAPPED >/dev/null 2>&1; then echo "CONF_RESULT shell.trap_exit PASS"; else echo "CONF_RESULT shell.trap_exit FAIL"; fi
if /usr/bin/posix-sh -c 'XYZ=bar; export XYZ; /usr/bin/posix-sh -c "test \"\$XYZ\" = bar"' >/dev/null 2>&1; then echo "CONF_RESULT shell.export_env PASS"; else echo "CONF_RESULT shell.export_env FAIL"; fi
if /usr/bin/posix-sh -c 'command -v echo >/dev/null' >/dev/null 2>&1; then echo "CONF_RESULT shell.command_builtin PASS"; else echo "CONF_RESULT shell.command_builtin FAIL"; fi
if /usr/bin/posix-sh -c 'echo "s=`echo src`" > /tmp/conf_sh_src; . /tmp/conf_sh_src; test "$s" = src' >/dev/null 2>&1; then echo "CONF_RESULT shell.dot_source PASS"; else echo "CONF_RESULT shell.dot_source FAIL"; fi
if /usr/bin/posix-sh -c 'exit 13' >/dev/null 2>&1; then echo "CONF_RESULT shell.exit_status FAIL"; else rc=$?; if test $rc = 13; then echo "CONF_RESULT shell.exit_status PASS"; else echo "CONF_RESULT shell.exit_status FAIL"; fi; fi
if /usr/bin/posix-sh -c 'false' >/dev/null 2>&1; then echo "CONF_RESULT shell.false_exit FAIL"; else rc=$?; if test $rc = 1; then echo "CONF_RESULT shell.false_exit PASS"; else echo "CONF_RESULT shell.false_exit FAIL"; fi; fi
if /usr/bin/posix-sh -c 'test "a\$b" = "a\$b" && test "x y" = "x y"' >/dev/null 2>&1; then echo "CONF_RESULT shell.quoting PASS"; else echo "CONF_RESULT shell.quoting FAIL"; fi
if /usr/bin/posix-sh -c 'printf "%d\n" 42' 2>/dev/null | grep 42 >/dev/null 2>&1; then echo "CONF_RESULT shell.printf_builtin PASS"; else echo "CONF_RESULT shell.printf_builtin FAIL"; fi
if /usr/bin/posix-sh -c 'test 2 -lt 10 && test x = x && test ! -f /tmp/cf_absent' >/dev/null 2>&1; then echo "CONF_RESULT shell.test_builtin PASS"; else echo "CONF_RESULT shell.test_builtin FAIL"; fi
if /usr/bin/posix-sh -c 'cat <<END >/tmp/cf_here
heredoc
END
grep heredoc /tmp/cf_here >/dev/null' >/dev/null 2>&1; then echo "CONF_RESULT shell.heredoc PASS"; else echo "CONF_RESULT shell.heredoc FAIL"; fi
if /usr/bin/posix-sh -c 'false | true' >/dev/null 2>&1; then echo "CONF_RESULT shell.pipeline_status PASS"; else echo "CONF_RESULT shell.pipeline_status FAIL"; fi
rm -f /tmp/cf_umask; /usr/bin/posix-sh -c 'umask 077; echo x > /tmp/cf_umask' 2>/dev/null; perm=`ls -l /tmp/cf_umask | awk '{print $1}'`; if test "$perm" = "-rw-------"; then echo "CONF_RESULT shell.umask_builtin PASS"; else echo "CONF_RESULT shell.umask_builtin FAIL"; fi
if /usr/bin/posix-sh -c 'test "$$" -gt 0 && test "$0" = "/usr/bin/posix-sh"' >/dev/null 2>&1; then echo "CONF_RESULT shell.special_params PASS"; else echo "CONF_RESULT shell.special_params FAIL"; fi
rm -f /tmp/cf_nocl
if /usr/bin/posix-sh -c 'set -C; echo a > /tmp/cf_nocl' >/dev/null 2>&1; then
  if /usr/bin/posix-sh -c 'set -C; echo b > /tmp/cf_nocl' >/dev/null 2>&1; then echo "CONF_RESULT shell.noclobber FAIL"; else echo "CONF_RESULT shell.noclobber PASS"; fi
else echo "CONF_RESULT shell.noclobber FAIL"; fi
if /usr/bin/posix-sh -c 'f() { echo "$1:$2"; }; test "$(f a b)" = "a:b"' >/dev/null 2>&1; then echo "CONF_RESULT shell.function_arguments PASS"; else echo "CONF_RESULT shell.function_arguments FAIL"; fi
if /usr/bin/posix-sh -c 'test "$(echo $(echo nested))" = nested' >/dev/null 2>&1; then echo "CONF_RESULT shell.nested_substitution PASS"; else echo "CONF_RESULT shell.nested_substitution FAIL"; fi
if /usr/bin/posix-sh -c 'x=6; y=7; test $((x * y)) = 42' >/dev/null 2>&1; then echo "CONF_RESULT shell.arithmetic_variables PASS"; else echo "CONF_RESULT shell.arithmetic_variables FAIL"; fi
if /usr/bin/posix-sh -c 'unset Z; v=${Z:=set}; test "$v" = set && test "$Z" = set' >/dev/null 2>&1; then echo "CONF_RESULT shell.parameter_assign_default PASS"; else echo "CONF_RESULT shell.parameter_assign_default FAIL"; fi
if /usr/bin/posix-sh -c 'd=/tmp/cf_glob; rm -rf $d; mkdir $d; cd $d; touch a.c b.c c.h; set -- *.c; test "$#" = 2 && test "$1" = a.c && test "$2" = b.c' >/dev/null 2>&1; then echo "CONF_RESULT shell.glob_expansion PASS"; else echo "CONF_RESULT shell.glob_expansion FAIL"; fi
if /usr/bin/posix-sh -c 'x=1; (x=2); test $x = 1' >/dev/null 2>&1; then echo "CONF_RESULT shell.subshell_isolation PASS"; else echo "CONF_RESULT shell.subshell_isolation FAIL"; fi
echo "=== CONF_SHELL_POSIX_END ==="
