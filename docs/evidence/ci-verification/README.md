# CI verification evidence (issues #571/#572)

These logs are from the local development host (macOS arm64, Homebrew Clang
23.1.8, LLD 23.1.8, CMake 4.5.1, QEMU 11.2.0) using pinned inputs fetched by
`tools/fetch-reunix-inputs.sh` into a fresh materials root. Commit:
`88db7a037512e9f7d0845e1bd778693539839088` (evidence run before the final
documentation commits).

## Host tier (`host/`)

<!-- -->

```sh
sh tools/verify-ci-suites.sh --report-dir docs/evidence/ci-verification/host host
```

Result: 6 PASS / 0 FAIL / 0 SKIP / 0 UNSUPPORTED / 0 BLOCKED. Includes
`host-build`, `host-ctest` (44/44 CTest tests, 100%), `host-make-test`,
`host-provenance`, `host-manifest-check` (63 entries, all QEMU scripts
registered) and `host-inputs-manifest` (18 pinned rows). Raw logs:
`host/logs/`.

## POSIX/SUS conformance (`conformance/`)

```sh
sh tools/verify-conformance.sh --report-dir docs/evidence/ci-verification/conformance --no-build
```

Result: total 128, PASS 117, FAIL 11, UNSUPPORTED 0, NOT_RUN 0 (91.41%), no
regressions versus the committed baseline (`docs/evidence/posix-conformance/results.json`).
The gate passes only because there are no regressions; the 11 baseline FAILs
are reported as failures and are never counted as PASS.

## Selected QEMU guest suites (`qemu-check/`)

```sh
sh tools/verify-ci-suites.sh --report-dir docs/evidence/ci-verification/qemu-check --no-build \
  boot-test kernel-v10-userland kernel-x11-fb userland-qemu filesystem-suite \
  process-model networking-af-unix drivers-console security-kernel-guard
```

Result: 8 PASS, 1 FAIL, 0 SKIP, 0 BLOCKED.

- PASS: `boot-test` (serial boot/login/shell markers), `kernel-v10-userland`,
  `kernel-x11-fb`, `userland-qemu`, `process-model`, `networking-af-unix`,
  `drivers-console`, `security-kernel-guard`.
- FAIL: `filesystem-suite` — `rmdir refuses non-empty directory (missing:
  not empty)`. The kernel/userland reports `rmdir /tmp/fsp/dir1: error`
  instead of the expected `not empty` diagnostic. This is a pre-existing
  behavior issue outside the CI/reproducibility change; the suite is left
  failing (no test weakening) and CI will report it as FAIL. See
  `qemu-check/logs/filesystem-suite.log`.

## Newly registered QEMU suites

- `kernel-x11-w2` (`x11-w2/`): PASS after adding the missing serial-shell
  profile setup required by the test (it previously waited for a shell prompt
  that the default UDE profile never provides).
- `w3-zlib`: PASS (builds its pinned zlib dependency inside the suite).
- `kernel-marco`, `w3-gio`, `w3-glib`: report BLOCKED because they require
  separate out-of-tree build products (`cmake`/host tools in a different
  layout and `tools/w3/build-deps.sh glib`); CI lists them explicitly with
  `--environment-blocked` and does not count them as PASS.
- `kernel-v10-userland` and `kernel-x11-w2` exercise the active image name
  `reunix-v10-0.2.1-x86.img`; `tools/build-reunix-image.sh` also creates a
  compatibility symlink at the legacy name `reunix-0.2.1-x86.img` so older
  test scripts find the same image.

## Full clean-clone reproducibility evidence

See [`docs/evidence/reproducible-build/`](../reproducible-build/): two clean
clones produced identical `unix`, `unix.elf`, IMG and ISO hashes, host CTest
passed 44/44, and the image booted in QEMU.
