# Issue #486 check script

`scripts/check-486.sh` runs the issue #486 checks end to end:

1. **AT&T / Bell Labs authenticity** — runs `tools/verify-provenance.sh` and
   reads the real counts from `vendor/unix-v7/MANIFEST.sha256`,
   `vendor/unix-v7/TUHS_V7_ONLY.sha256`, `vendor/v7x86/FILE_ORIGIN.tsv`, and the
   historical source trees (`kernel/`, `userland/`, `utils/`, `shell/`).
2. **POSIX/SUS conformance probe score** — runs
   `tests/conformance/runner/run-conformance.sh` in the actual IA-32 ReUnix
   guest under QEMU and compares the live `results.json` summary with
   `docs/POSIX_CONFORMANCE_MATRIX.md`. A disagreement is printed as a warning
   and fails the script.
3. **UNIX certification gaps** — lists the remaining items from
   `docs/UNIX_CERTIFICATION_ROADMAP.md` and the status lines from
   `docs/TRUE_UNIX_CONFORMANCE_SCORECARD.md`.

The counts printed are read from the live runs and repository data; nothing is
hardcoded.

## Run

```sh
scripts/check-486.sh
```

Options:

- `--no-build` — pass through to the conformance runner to reuse the existing
  image and sysroot in `build-x86/`.

## Output location

All scratch output lands in `scratch/486/` (gitignored, not committed):

- `provenance.log` — `tools/verify-provenance.sh` output
- `conformance-run.log` — conformance runner output
- `conformance/` — `results.json`, `results.md`, `results.html`, `journal.log`,
  `build.log`, `work/meta.json`

Override the output directory with `SCRATCH_DIR=/path scripts/check-486.sh`.

The first run builds the host tools, the IA-32 sysroot, and the bootable
`build-x86/reunix-v10-0.2.1-x86.img` image if they are missing. Without
`build-x86/` you need the local materials kit for image assembly
(`REUNIX_MATERIALS`, see `docs/BUILDING.md`) and `qemu-system-i386`.

## Reading the result

This is an engineering measurement. The project-authored conformance probes
are not The Open Group's authorized VSX-PCTS2016 / VSC-PCTS2016 / Northwood
campaign and do not confer POSIX conformance or UNIX certification.
