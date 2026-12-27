# ReUnix release process

`develop` is the default and integration branch; work lands through pull
requests into `develop`. `master` is the stable line. Release tags are cut from
a verified commit (checked out and tagged `v<VERSION>`), and this document is the
exact procedure for cutting a V7/V10 Original release. The System V train has its
own script (`tools/sysv/release-sysv.sh`) and tags, see section 7.

## 1. What "fully working" means (verify-all gate)

A release may be published only when every item below is green on the commit
being released:

| Gate | Command | Expected result |
|---|---|---|
| Host build | `cmake -S . -B build && cmake --build build --parallel` | exit 0 |
| Host test suite | `ctest --test-dir build --output-on-failure` | `100% tests passed` (45 tests at `0affae33`) |
| Historical provenance | `./tools/verify-provenance.sh` | `Provenance OK: ... historical files verified.` |
| Materials kit | `./tools/verify-materials.sh` | `Materials OK: ...` |
| Kernel | `./tools/build-kernel.sh` | exit 0, `build-x86/unix` built |
| Disk image | `./tools/build-reunix-image.sh` | exit 0, `build-x86/reunix-<ver>-x86.img` built |
| ISO packaging | `./tools/build-reunix-iso.sh` | exit 0, `build-x86/reunix-<ver>-x86.iso` built |
| Headless boot | `./tools/test-boot.sh` | `PASS test-boot: all serial markers found` |
| ISO content boot | extract the `.img` from the ISO and run `tools/test-boot.sh --image` | `PASS test-boot: all serial markers found` |

A `SKIP` from `test-boot.sh` is never a pass. If any gate fails or is skipped,
`tools/release.sh` still builds what it can but creates a **draft** GitHub
release so the failure is visible and the artifacts are not published as a
finished release.

### Known limitations carried into the gate

- The V7 kernel roots from the primary IDE disk (`hd0`); the ISO therefore
  packages the bootable disk image (`reunix-<ver>-x86.img`) rather than booting
  as a live CD. Boot the `.img` directly in QEMU. The release gate extracts the
  disk image from the ISO and boots that copy to prove the packaged image is
  good.
- The System V / UnixWare 1.0 track (base image, KDE 1.1.2 and ReUnix
  Desktop 1.0 Preview) is a separate release train with its own tags,
  artifacts and prerelease status; see section 7 below.
- Networking is loopback-only (`AF_UNIX` + `AF_INET` loopback).

## 2. Required host tools and materials

- macOS arm64 (verified host) or Linux with the same toolchain: Clang (with
  `i386-unknown-none-elf` target), `ld.lld`, CMake, QEMU (`qemu-system-i386`),
  `xorriso`, `gh`.
- The local V7/x86 materials kit (not in git):

```sh
export REUNIX_MATERIALS=/Users/haseeb-mir/Documents/Code/ReUnix/reunix-materials
./tools/verify-materials.sh
```

The two required inputs are
`extracted/v7x86-vm/v7x86-0.8a-vm/hd0.img` and
`extracted/v7x86-source/source-tree/boot`; their hashes are recorded in
`docs/BUILDING.md` and checked by `verify-materials.sh`.

## 3. Prepare the release from a clean checkout

```sh
git clone https://github.com/haseeb-heaven/reunix.git
cd reunix
git checkout master
export REUNIX_MATERIALS=/absolute/path/to/reunix-materials

cmake -S . -B build
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./tools/verify-provenance.sh
./tools/verify-materials.sh
./tools/build-kernel.sh
./tools/build-reunix-image.sh
./tools/build-reunix-iso.sh
./tools/test-boot.sh
```

Then bump the version and changelog on a feature branch:

1. Update `VERSION` (for example `0.0.5-alpha`).
2. Update `CHANGELOG.md` with the release date and changes.
3. Open a pull request into `develop`; do not merge it yourself.
4. After review and merge, check out the verified commit and run the release script.

## 4. One-command release

```sh
export REUNIX_MATERIALS=/absolute/path/to/reunix-materials
export GH_TOKEN=$(gh auth token --user haseeb-heaven)
./tools/release.sh
```

`tools/release.sh` performs, in order:

1. `cmake` configure/build and `ctest` (skip host build with `--skip-build`).
2. `verify-provenance.sh` and `verify-materials.sh`.
3. Kernel, disk image and ISO builds.
4. Headless boot test of the disk image (`tools/test-boot.sh`).
5. Extraction of the disk image from the ISO and the identical headless boot
   test against that copy.
6. Staging of `dist/`:

   | File | Description |
   |---|---|
   | `dist/reunix-<ver>-x86.img` | Bootable IA-32 V7/x86 disk image (152 MB). |
   | `dist/reunix-<ver>-x86.iso` | El Torito ISO packaging the same disk image. |
   | `dist/SHA256SUMS` | SHA-256 checksums for the image, ISO, changelog, boot log and verify summary. |
   | `dist/CHANGELOG.md` | Release changelog. |
   | `dist/RELEASE_NOTES.md` | GitHub release body (current version section plus verification summary). |
   | `dist/boot-test-<ver>.log` | Raw serial log from the passing headless boot test. |
   | `dist/VERIFY_ALL.txt` | PASS/FAIL summary of every verify-all gate. |

7. Creation or update of the GitHub release `v<ver>` on the current commit,
   attaching the image, ISO, checksums, changelog, boot log and verify summary.
   - If `VERIFY_OK=1`, the release is published (and marked prerelease for
     `alpha`/`beta`/`rc` versions).
   - If any gate failed or `--force-draft` was passed, the release is created
     as a draft.
8. Prints the release URL.

Useful options:

```sh
./tools/release.sh --no-github      # build + verify + dist/SHA256SUMS only
./tools/release.sh --skip-build     # reuse existing build/ and build-x86/
./tools/release.sh --force-draft    # always draft
./tools/release.sh --tag TAG       # override tag (default v<VERSION>)
```

Large artifacts (`*.img`, `*.iso`, `dist/`) are ignored by git and live only on
the GitHub release page; only source, docs, scripts and screenshots are
committed.

## 5. Verify a downloaded release

```sh
gh release download v0.2.2-v10 -R haseeb-heaven/reunix
shasum -a 256 -c SHA256SUMS        # macOS
sha256sum -c SHA256SUMS            # Linux
```

Boot the image headlessly and interact on VGA, or run the automated boot test:

```sh
qemu-system-i386 -M pc -m 32M -rtc base=utc \
  -drive file=reunix-v10-0.2.2-x86.img,format=raw,media=disk \
  -vga std -display none -serial file:serial.log \
  -monitor unix:/tmp/reunix-mon.sock,server,nowait
```

The default image boots to `ReUnix login:`. Default accounts provisioned for
the test image are `root` / `root`, `reunix` / `reunix`, `guest` / `guest`
(see `tools/build-reunix-image.sh`); change them before any real use. After
logging in as `root`, run `/usr/bin/ude` to start the UDE desktop.

## 6. Release stability on `master`

`master` is the single default branch and shares the `v<VERSION>` tag scheme.
There is no separate `develop`/`main` promotion step: once a release tag is
verified on `master`, the artifact attached to the tag is the released
artifact.

## 7. System V track releases (UnixWare 1.0, KDE 1.1.2, Desktop 1.0 Preview)

The System V track publishes three live releases alongside the V7/x86 release,
each with a bootable qcow2 disk image (`.img`) and an ISO-9660 carrier
(`.iso`):

| Kind | Tag | Image content |
|---|---|---|
| `base` | `v0.1.0-sysv-uw` | Pristine UnixWare 1.0 Personal Edition (AT&T SVR4.2, Univel 1992) from the LEMU kit; boots to the stock Univel graphical login. |
| `kde112` | `v0.1.2-kde112` | UnixWare 1.0 + Qt 1.44 + KDE 1.1.2 (`kwm`, `kpanel`, `kfm`, `krootwm`, `kvt`, `kedit`, `kcalc`, `kfind`) + hybrid C11 apps + ORIGINAL lock/logout entries (`xlock`, xdm logout helper); autostarts the KDE session at boot. |
| desktop | `v0.1.3-sysv-desktop` | UnixWare 1.0 + ReUnix Desktop 1.0 Preview (native C11/Xlib desktop, FreeType 2.1.10, full C11 app suite, 4 workspaces, Alt+Tab and visible pointer); autostarts the desktop session at boot. |

The earlier Xfce 3.8 prerelease (`v0.1.0-xfce38`) was deleted; see
[CHANGELOG.md](../CHANGELOG.md). The three rows above plus the ReUnix Original
release `v0.2.2-v10` are the four live ReUnix releases.

### Artifact format (honest description)

- The guests are installed SVR4.2 qcow2 disk images that must boot under
  Tenox's **LEMU QEMU fork** (it adds the UnixWare 1.0 `cmd-during-drq` IDE fix
  and the `wd8003` NIC). Standard QEMU does not boot them reliably.
- `.img` is the bootable qcow2 disk (486 MiB virtual disk, ~180–470 MiB file).
- `.iso` is an **ISO-9660 archive-style carrier**, not a bootable El Torito
  disc: it holds the same `.img`, `run-<image>.sh` (LEMU QEMU launcher),
  `README.TXT` and a `SHA256SUMS` of the image. A bootloader for the SVR4.2
  disk is not practical, so the ISO is documented as a carrier and is not
  claimed to boot.

### Prerequisites (host)

- macOS arm64 (verified) or Linux with `xorriso`, `python3`, `nc`, `gh`, and
  the LEMU QEMU kit unpacked at
  `$REUNIX_SYSV_WORKDIR/unixware10/unixware10x86-lemu/` (default work dir
  `~/.capy/work/sysv`).
- The working images (outside git):
  - base: extracts automatically from
    `$REUNIX_SYSV_WORKDIR/unixware10/unixware10x86-lemu.tar.lz` into
    `$REUNIX_SYSV_WORKDIR/unixware10-base/` (or set `REUNIX_BASE_IMAGE`).
  - KDE: `$REUNIX_SYSV_WORKDIR/kde112/unixware10.qcow2` (or
    `REUNIX_KDE_IMAGE`; falls back to
    `$REUNIX_SYSV_WORKDIR/unixware10/unixware10x86-lemu/unixware10.qcow2`).
    Rebuild with `tools/sysv/kde-desktop.sh` and the Stage 8 autostart scripts
    (`tools/sysv/stage8-guest-autostart.sh`).
  - Xfce: `$REUNIX_SYSV_WORKDIR/cde/uxdir/unixware10.qcow2` (or
    `REUNIX_XFCE_IMAGE`). Rebuild with `tools/sysv/stage6-*.sh` and the
    Stage 8 autostart installer.
- The working images are mutated by the desktop build/autostart threads, so
  each release is a validated snapshot. Build the release when the working
  images are quiescent; the script copies the image and never modifies the
  source.

### Rebuild and publish

```sh
export GH_TOKEN=$(gh auth token --user haseeb-heaven)
tools/sysv/release-sysv.sh --kind kde112        # one kind: base | kde112 | desktop | xfce38
tools/sysv/release-sysv.sh --kind desktop --no-github   # build + validate only
```

Per kind, `tools/sysv/release-sysv.sh`:

1. Copies the source qcow2 to `dist-sysv/<kind>/reunix-sysv-<name>.img`.
2. Stages the ISO carrier with the launcher, README and image checksum; builds
   the ISO twice with fixed timestamp/ownership and fails unless both builds
   are byte-identical.
3. Extracts the image from the ISO with `xorriso -osirrox` and fails unless its
   SHA-256 equals the standalone `.img`.
4. Runs `tools/sysv/release-boot-test.sh` headlessly under LEMU QEMU on a
   temporary copy of the image: guest telnet login (`user`/`user`, then
   `su -` with `root`/`root`), `uname -a` contains `UNIX_SV uxw 4.2`, expected
   desktop processes are running (`kde112`: `kwm`+`kpanel`+`kfm`+`kvt`+
   `kedit`+`kcalc`; `desktop`: `reunix-desktop`+`/usr/X/bin/X`; `xfce38`:
   `xfwm`+`xfce`; `base`: stock X graphical login), and a QEMU screendump is
   non-blank. For `kde112` it also checks the
   ORIGINAL Lock Screen / Log Out desktop entries, the xlock and
   `reunix-logout.sh` hooks, xlock locking the framebuffer and the logout
   helper handing `:0` back to AT&T xdm. Output is `boot-test.log` +
   `boot-screen.png` (kept locally, not attached).
5. Writes `RELEASE_NOTES.md` (commit, what it is, launch command, checksums,
   boot-test output, known limits, licensing note) and `SHA256SUMS` (img and
   iso).
6. Creates or updates the GitHub release with `.img`, `.iso` and
   `SHA256SUMS` (release body from `RELEASE_NOTES.md`; no screenshots are
   attached to the release page), then prints `gh release view` JSON for
   verification. `kde112` and `xfce38` are marked prerelease; `base` and
   `desktop` are published.
7. After publishing, download the release assets, verify `SHA256SUMS`, run
   the e2e suite against the downloaded images, append the evidence to the
   release body and record it in `docs/evidence/releases/YYYY-MM-DD.md`.

### Known limits and licensing

- Networking is limited to the WD8003E NIC behind QEMU user-mode NAT
  (guest 192.168.1.112, host 192.168.1.10): no default route/DNS. The guest
  telnet console is forwarded to `127.0.0.1:25023`.
- The images contain USL/AT&T UnixWare 1.0 binaries and historical third-party
  software, published for historical preservation and hobby testing only. No
  USL/AT&T source or binaries are committed to the repository; they live only
  on the release page. The KDE 1.1.2 release is marked prerelease; the base and
  Desktop 1.0 Preview releases are published.
- Do not modify or delete the ReUnix Original release (`v0.2.2-v10`) when
  publishing System V track releases.
