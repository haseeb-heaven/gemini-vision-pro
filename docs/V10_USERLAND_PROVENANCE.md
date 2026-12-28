# Research Unix V10 Userland Provenance & Integration

## Licensing & Provenance Policy

Research Unix V10 (`v10/`) is covered by historical academic/research licensing distinct from the Caldera-licensed Research Unix V7 baseline preserved in `kernel/`, `userland/`, `utils/`, and `shell/`.

**Current state (updated for issue #578, 2026-12-27):** this document originally described the pre-`v0.2.0-v10` policy in which no V10 source was copied into the repo. Since `v0.2.0-v10` the 41 Research Unix V10 command sources compiled into ReUnix Original are vendored **verbatim** under `vendor/research-unix-v10/v10/cmd/` with `vendor/research-unix-v10/NOTICE.md` and a SHA-256 manifest (`vendor/research-unix-v10/v10/MANIFEST.sha256`, 41/41 verified). The rest of the V10 snapshot (kernel, libc, libraries, networking, games) is still fetched locally by `tools/fetch-v10-source.sh` (commit `59b9cdae24725c9832d4ff615cf22507d26796f3`) and is not redistributed.

- The 41 vendored commands are compiled unmodified by `tools/build-v10-userland.sh` against the ReUnix V7 runtime and installed into `/usr/bin` on the ReUnix Original image.
- Utilities under `user/commands/` are **clean-room C11 implementations** authored for ReUnix, using only V7-compatible syscalls and ReUnix's freestanding `os/user/v7_libc.c` interfaces.
- Original V7 commands, `/bin/sh`, kernel, and libc remain byte-identical and intact.

## Commands implemented (`user/commands/`)

All 17 commands named in issue #55 are implemented, plus `fmt`, `cpio`, `compress`, `tput` and `ps`.

| Utility | Implementation notes |
|---|---|
| `cut` | `-c`, `-f`, `-d`, `-s`, range lists |
| `paste` | `-d`, `-s`, multi-file and `-` stdin |
| `head` | `-n N` / `-N`, multi-file headers |
| `tail` | `-n N` / `-N`, `-c N`, `+N` from start, multi-file headers, `-` stdin; bounded ring buffer |
| `fold` | `-w N` / `-N`, `-s` space break, tab columns |
| `expand` | `-t list` / `-N`, default 8-column stops |
| `unexpand` | `-a`, leading blanks by default |
| `fmt` | `-w N` / `-N`, paragraph reflow |
| `xargs` | `-n`, `-l N`, `-i[text]`, `-t`, `fork`/`exec`/`wait` on IA-32 |
| `dirname` | Trailing slash normalization and root handling |
| `printenv` | `environ` lookup and exit status |
| `strings` | `-n N`, `-t d\|o\|x` offsets, `-o` octal |
| `seq` | `LAST`, `FIRST LAST`, `FIRST INCR LAST`, `-s`, `-w` equal width |
| `printf` | Escape processing, `%s %c %d %i %u %o %x %X`, `*` width, format reuse |
| `id` | `-u -g -U -G -l`, passwd/group name lookup |
| `groups` | Primary gid plus `/etc/group` memberships |
| `vmstat` | `/dev/fb0` CPU, memory, swap and process statistics |
| `renice` | Uses the ReUnix `setprio` kernel syscall; the guest test reads the changed nice value back from the kernel process table |
| `ps` | `/dev/fb0` process table: PID, PPID, user, state, priority, nice, CPU weight, name |
| `cpio` | Portable `070707` ASCII header (`-o`, `-i`, `-t`, `-v`) |
| `compress` | 12-bit LZW `.Z` (`0x1f 0x9d`) compress/decompress |
| `tput` | Termcap capability lookup on top of `libtermlib` |
| `hoc` | Calculator: arithmetic, `^`, variables and assignment, `sqrt`/`abs`/`int`/`floor`, `print`, comparisons and `&&`/`||`, `if`/`else`, `while` and `{ }` blocks |
| `mk` | Build tool: mkfile targets, prerequisites, tab recipes, `$VAR`/`${VAR}` macros, mtime rebuild checks, `-n` and `-f` |

## POSIX option coverage (2026-12-28)

The six option gaps reported by the expanded conformance run are implemented
by clean-room C11 commands in `user/commands/` (the pristine historical sources
under `vendor/` are untouched):

| Utility | Option | Implementation |
|---|---|---|
| `cat` | `-u` | `user/commands/cat.c` writes through unbuffered and concatenates files or stdin |
| `cp` | `-f` | `user/commands/cp.c` unlinks and retries the target when the forced open fails; directory targets and mode preservation supported |
| `mv` | `-f` | `user/commands/mv.c` removes an existing non-directory target before the link/unlink rename shim and falls back to copy+remove |
| `mkdir` | `-p` | `user/commands/mkdir.c` creates intermediate components, treats existing directories as success, and supports `-m` |
| `mkfifo` | `-m MODE` | `user/commands/mkfifo.c` parses octal modes in `-m MODE` or `-mMODE` form and applies the exact permission bits |
| `touch` | `-c` | `user/commands/touch.c` silently skips a missing file instead of creating or reporting an error; uses the V7 read/rewrite timestamp update |

These commands are built for the host and for the IA-32 guest by
`tools/build-v7-userland.sh`, installed into `/usr/bin` by
`tools/build-reunix-image.sh`, and covered by `tests/apps/test_posix_options.sh`
(CTest `posix-options`) and the `USERLAND_POSIX_OPTIONS` section of
`tests/userland/guest-userland-tests.sh`.

## Libraries (`userland/v10/`)

| V10 library | ReUnix location | Status |
|---|---|---|
| `libtermlib` | `userland/v10/libtermlib/termlib.c`, header `userland/v10/include/termlib.h` | Ported clean-room: `tgetent`, `tgetflag`, `tgetnum`, `tgetstr`, `tgoto`, `tputs`; exercised by `tput` against the real `/etc/termcap` in QEMU |
| `libcurses` | `userland/v10/libcurses/curses.c`, header `userland/v10/include/curses.h` | Ported subset with multiple windows: `initscr`, `endwin`, `newwin`, `delwin`, `mvwin`, per-window `wmove`/`waddch`/`waddstr`/`wprintw`/`werase`/`wclrtoeol`/`wclrtobot`/`wrefresh`, mode control, `box`, `insch`/`delch`, `insertln`/`deleteln`, `scroll`, `napms`, `getstr`; `subwin` is not implemented (returns NULL); host test `tests/v10/test_curses.c` |
| `libpicfile` | - | Deferred: targets the AT&T 5620 (Jerq) graphics terminal protocol; no compatible display driver in ReUnix |
| `libdbm`, `libm`, `libmp` | existing `userland/libdbm`, `userland/libm`, `userland/libmp` | Evaluated: keep the working V7 copies; V10 versions are not imported without a compatibility and licensing review |

## Headers

`userland/v10/include/` holds only headers for ported components (`termlib.h`). V7 headers are not overwritten.

## Development-tool comparison (V10 vs V7)

The V7 tree already contains `utils/lex`, `utils/yacc` and `utils/lint`; the V10
copies differ substantially and were not imported.

| Tool | V10 source | Difference from the V7 copy | Porting requirement |
|---|---|---|---|
| `lex` | `v10/cmd/lex/` | `parser.y`, `ldefs.c`, `sub1.c`, `once.c` and `header.c` differ; V10 adds `ncform`, `o.lex` and an `old/` tree | Reconcile the grammar and regenerate the parser tables; test against V7 lex grammars |
| `yacc` | `v10/cmd/yacc/` | The V10 version is the 1978 strongly-typed yacc: `%start`, `%type`/`%union`-style typing, better error recovery, nonterminal productivity checks, `# line` directives in `y.tab.c`, and `yaccpar`/`yaccnews`/`yaccdiffs` documentation | Import the V10 `yaccpar` and `y1`-`y4` changes together; existing grammars should keep working |
| `lint` | `v10/cmd/lint/` | V10 lint is a multi-pass implementation (`cgram.c`, `lint1.c`, `lint2.c`, `lint.sh`, `lint.h`, `llib-lc`, `llib-lipc`); V7 has the older single `lint.c` | Needs the V10 C grammar, the lint libraries and a compatible C preprocessor |

**Differential tests:** original V10 binaries cannot be built here (they need
the V10 libc, headers and kernel interfaces, and there is no V10 toolchain), so
behavioural diffing against a running V10 is not possible. What is done instead:
source-level comparison against the pinned snapshot, POSIX-documented behaviour
tests for the ported commands, and QEMU runs inside ReUnix.

## Remaining V10 evaluation

| Component | Assessment | Status |
|---|---|---|
| `lex`, `yacc`, `lint` | V7 versions already exist in `utils/`; V10 comparison is documented above, V10 code not integrated | Deferred |
| `u9fs` | Needs a Plan 9 file-service protocol and networking | Deferred |
| V10 `ipc/` | Uses V10 kernel IPC services (messages, semaphores, shared memory) absent from V7 | Deferred |
| V10 `netfs/` | Remote filesystem over the V10 networking stack; ReUnix V7 has no network stack | Deferred |

## Compatibility hardening (2026-12-28)

The clean-room utilities were audited against POSIX behaviour and the real
guest runtime. Real defects fixed in `user/commands/`:

| Utility | Defect fixed |
|---|---|
| `grep` | An empty pattern matched nothing; ERE `{m,n}` and BRE `\{m,n\}` repetitions were treated as literals; POSIX character classes (`[[:digit:]]`, `[[:alpha:]]`, ...) were not recognised; `-x` and `-w` were missing |
| `printf` | `%f`/`%e`/`%g` were emitted as literal text; precision (`.Ns`, `.*`) was ignored by the freestanding V7 libc; formatting is now performed in the utility itself, with float, precision, width and alternate-form support and no dependency on 64-bit helpers |
| `seq` | Two-operand `seq FIRST LAST` auto-decremented when `FIRST > LAST`; POSIX uses increment 1, so it now prints nothing |
| `tail` | A single line longer than the 32 KiB ring buffer was truncated; the buffer now grows up to 16 MiB |

The six POSIX-only command sources (`env`, `locale`, `getconf`, `mkfifo`,
`grep`, `od`) are now also built on the host so their behaviour is covered by
CTest instead of only by a guest boot.

## Verification

- **Host CTest**: `tests/commands/test_v10_commands.sh` (`v10-userland-commands`) verifies the utilities, pipes, exit codes and error cases; `tests/apps/test_userland_apps.sh` (`apps-userland-integration`) covers regex classes/braces, printf float/precision formatting, `seq` range direction, a 40 KB `tail` line and an application pipeline. Both pass on the re-run host build (2026-12-28).
- **Application integration guest suite**: `tests/apps/run-qemu-apps-test.sh` (`apps-qemu`) boots the ReUnix Original image, runs the new utility behaviour through the preserved V7 shell, builds a C application on target with `cc` and `make`, runs it in a multi-stage pipeline, and verifies the UDE app catalog strings in `/usr/bin/ude`.
- **Vendored V10 sources**: `(cd vendor/research-unix-v10/v10/cmd && shasum -a 256 -c ../MANIFEST.sha256)` — 41/41 OK.
- **IA-32 image**: the vendored V10 commands are installed on partition `e` (`/usr/bin`) by `tools/build-reunix-image.sh`, then exercised in QEMU through a serial shell; the recorded transcript is in `docs/evidence/reunix-original-v10.md` (stored guest evidence).
- **Provenance**: `sh tools/verify-provenance.sh` passes after the changes; no historical source tree was touched.
- **OpenQodex**: local agent review of the change passes with no findings.
