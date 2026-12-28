# Third-party and historical sources

ReUnix distinguishes new project code from historical and third-party material.

## Planned historical foundation

- Robert Nordier, V7/x86: <https://www.nordier.com/v7x86/>
- V7/x86 source archive: <https://www.nordier.com/v7x86/v7x86-0.8a-all.tar.xz>
- Original Unix V7 source reference: <https://www.tuhs.org/cgi-bin/utree.pl?file=V7>

## Imported historical foundation

The original Research Unix V7 source tree is imported verbatim at the repository root:

- `kernel/` — V7 kernel, system calls, drivers, configuration, and headers.
- `userland/` — V7 C library, support libraries, startup code, and public headers.
- `utils/` — V7 commands, tools, and games.
- `shell/` — V7 Bourne shell.

The import maps every directory to its V7 source path and records exact upstream revision data in `vendor/unix-v7/PROVENANCE.md`. The `vendor-v7-sources` C test verifies the manifest and the markers on each imported directory.

The original copyright and licensing notices are preserved verbatim inside the imported files. No historical file has been modified during the import; the only files that are not original V7 code are the four `NOTICE.md` markers.

## Vendored third-party libraries

These are tracked in `vendor/third_party/` so a clean checkout builds without a separate download. Each keeps its upstream license verbatim.

| Library | Version | License | Used for |
|---|---|---|---|
| Nuklear | commit `4a6686d7460b1d2d5c4aae0c1e5d5e4c80c82f87` | MIT or public domain (upstream dual license) | Immediate-mode widgets in selected UDE overlays |

Nuklear provenance and checksums are recorded in `vendor/third_party/nuklear/PROVENANCE.md`.

## Bundled System V desktop fonts

The System V image build and the GTK 3 harness ship a small open-licensed font
set from DejaVu Fonts 2.37 under `tools/sysv/fonts/`:

| File | Source | License |
|---|---|---|
| `DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`, `DejaVuSansMono.ttf` | DejaVu Fonts 2.37 (Bitstream Vera / Arev derivatives) | `tools/sysv/fonts/LICENSE` (Bitstream Vera and Arev permissive licenses) |

The accompanying `tools/sysv/fonts/fonts.conf` maps the generic sans-serif,
serif and monospace families onto those faces.

## New ReUnix code

New code in this repository is MIT-licensed unless a file says otherwise. The MIT license does not alter historical or third-party terms.

## Compatibility policy

The listed GUI libraries are optional candidates, not replacements for the original V7 kernel or userland. UDE may adapt them only when their dependencies fit the 32-bit x86 runtime and their original licenses are preserved.

