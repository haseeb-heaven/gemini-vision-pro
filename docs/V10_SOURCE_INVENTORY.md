# Research Unix V10 source inventory

Inventory of the pinned V10 snapshot used as reference for issue #55.
Upstream: <https://github.com/Alhadis/Research-Unix-v10>, commit
`59b9cdae24725c9832d4ff615cf22507d26796f3`, fetched locally by
`tools/fetch-v10-source.sh`. The full snapshot is not redistributed; only the
41 command sources compiled into ReUnix Original are vendored verbatim under
`vendor/research-unix-v10/v10/cmd/` (see below and `vendor/research-unix-v10/NOTICE.md`).

Measured sizes of the `v10/` tree in the local snapshot (they are context, not
API guarantees):

| Area | Size | Contents |
|---|---|---|
| `v10/cmd/` | ~121 MB, 378 entries | commands, development tools, games, graphics programs |
| `v10/libc/` | ~1.6 MB | C library |
| `v10/libcurses/` | ~228 KB | terminal screen library |
| `v10/libtermlib/` | ~32 KB | termcap support |
| `v10/libplot/` | ~520 KB | plotting library |
| `v10/libpicfile/` | ~68 KB | picture-file support for the 5620/Jerq |
| `v10/libdbm`, `libm`, `libmp` | small | database, math and multiple-precision libraries |
| `v10/ipc/` | ~1.6 MB | V10 IPC services and libraries |
| `v10/netfs/` | ~324 KB | network file system |
| `v10/sys/` | ~2.8 MB | kernel sources (not imported) |

The `jerq/`, `r70/` and `docs/` trees of the upstream repository are outside the
ReUnix scope; the 5620/Jerq graphics environment is not part of UDE.

## Integrated in ReUnix Original (`v0.2.0-v10`)

The fetched snapshot is compiled into the ReUnix Original image through
`tools/build-v10-userland.sh`. 41 original V10 commands are vendored verbatim
under `vendor/research-unix-v10/v10/cmd/` (checksums in
`vendor/research-unix-v10/v10/MANIFEST.sha256`) and installed into `/usr/bin`:

`basename`, `cal`, `cat`, `cmp`, `col`, `comm`, `ctags`, `dd`, `echo`,
`false`, `fgrep`, `fold`, `getopt`, `head`, `ln`, `look`, `mkdir`, `mknod`,
`nice`, `number`, `od`, `paste`, `printenv`, `printf`, `pwd`, `random`, `rev`,
`rmdir`, `sleep`, `sync`, `tee`, `touch`, `tr`, `true`, `tty`, `unexpand`,
`uniq`, `uuencode`, `wc`, `xargs`, `yes`.

The sources are compiled unmodified with the historical V7-era C dialect
(`-std=gnu89`) against the ReUnix V7 runtime plus the V10 compatibility shim in
`os/user/v10_userland_shim.c`. The rest of the snapshot (`v10/cmd` commands
that depend on V10-only kernel/header interfaces, `sys/`, `ipc/`, `netfs/`) is
kept local as reference and is not built.

## Disposition in ReUnix

| Area | ReUnix action | Status |
|---|---|---|
| Commands named in issue #55 | Clean-room C11 ports in `user/commands/` | Done |
| `libtermlib` | Clean-room port in `userland/v10/libtermlib` | Done |
| `libcurses` | Clean-room subset in `userland/v10/libcurses` | Partial |
| `libpicfile` | Not imported | Deferred: targets the 5620/Jerq graphics terminal |
| `libdbm`, `libm`, `libmp` | Keep the existing V7 copies in `userland/` | Evaluated |
| `ipc/` | Not imported | Incompatible: needs V10 kernel IPC services |
| `netfs/` | Not imported | Incompatible: needs the V10 networking stack |
| `sys/` | Not imported | Out of scope: ReUnix keeps the V7 kernel |
| Development tools (`lex`, `yacc`, `lint`) | V7 versions already under `utils/` | Evaluated: no V10 backport yet |
| `u9fs` | Not imported | Deferred: needs a Plan 9 file-service peer |
| `mk` | Clean-room port in `user/commands/mk.c` | Done |

## Library comparison

- `libdbm`: the V10 tree has `dbm.c`/`dbm.h`, as does `userland/libdbm`. The V7
  copy is retained until a behavioural difference is demonstrated.
- `libm`: the V10 tree contains only `dummy.c`; ReUnix's `userland/libm` is the
  real V7 math library, so there is nothing to gain from the V10 copy.
- `libmp`: both trees contain the same multiple-precision routines (`gcd`,
  `madd`, `mdiv`, `mout`, `msqrt`, ...); the V7 copy is retained.

## Inventory rules

1. The snapshot stays local; only pins, checksums and decisions are tracked.
2. A component is imported only when it is compatible with the V7 kernel,
   process model, filesystem and 32-bit IA-32 runtime.
3. Every imported component keeps its upstream license and provenance.
4. No component is copied verbatim into a historical V7 tree.
