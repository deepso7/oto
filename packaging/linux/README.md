# Packaging Oto for Linux

Oto for Linux ships for `x86_64` and `aarch64` in three forms, each built natively on Ubuntu 24.04
for its architecture (`<arch>` is `x86_64` or `aarch64`; the `.deb` uses Debian's `amd64` and
`arm64`):

| Artifact | Built by | For |
|---|---|---|
| `oto_<version>_<amd64\|arm64>.deb` | `scripts/linux/package-deb.sh` | Ubuntu 24.04+, Debian 13+ |
| `Oto-<version>-linux-<arch>.AppImage` | `scripts/linux/appimage.sh` | Any distro on the floor below; updates itself |
| `oto-<version>-linux-<arch>.tar.gz` | `scripts/linux/build.sh` | Manual installs, AUR `-bin`, Nix |

Releases up to v0.0.13 are `x86_64` only. Each file comes with a `.sha256`. All three contain
the same two binaries: `oto-app` (the desktop app) and `oto` (the command-line tool).

## System floor

- **glibc ≥ 2.39** (Ubuntu 24.04, Fedora 40 or newer). Ubuntu 22.04 and Debian 12 are too old.
- **PipeWire ≥ 1.0**, running as your session's audio server, with WirePlumber (0.4.17 or 0.5.x).
  PulseAudio apps (Chrome, Discord, Electron apps) see Oto through `pipewire-pulse`. There is
  no PulseAudio-only or JACK backend.
- **A Vulkan driver.** The app's UI renders with Vulkan only. On Ubuntu/Debian install
  `mesa-vulkan-drivers` (the `.deb` recommends it); NVIDIA's proprietary driver brings its own
  Vulkan ICD. Without one, `oto-app` can't open a window; `oto` (the CLI) doesn't need it.

Nothing needs root. Oto adds "Oto Microphone" to PipeWire from its own process while it runs
and removes it when it quits: no config files, no PipeWire restart, no driver.

### Nothing system-level is bundled

None of the packages ship a shared library. `libpipewire-0.3` and its SPA plugins, glibc,
Mesa, the Vulkan loader, and the Wayland and X11 client libraries always come from your
distribution, so they match your running PipeWire daemon and GPU driver. Every build script
fails if anything like that ends up in its output, and checks that both binaries link only
against system library paths (no RPATH/RUNPATH) and need no glibc newer than 2.39 (enforced
for release builds; set `MAX_GLIBC` to change it).

## Installing

### `.deb`

```sh
sudo apt install ./oto_<version>_amd64.deb      # or _arm64.deb
```

It installs `/usr/bin/oto-app`, `/usr/bin/oto`, the desktop entry
(`/usr/share/applications/dev.oto.app.desktop`), the AppStream metainfo
(`/usr/share/metainfo/dev.oto.app.metainfo.xml`) and the hicolor icons, and depends on
`libpipewire-0.3-0t64 (>= 1.0) | libpipewire-0.3-0 (>= 1.0)`. A packaged install never
updates itself: Oto tells you when a release is out and you update through your package
manager or by installing the new `.deb`.

### apt repository (`https://tryo.to/apt`)

From the first release after v0.0.14, `apt` can install and update Oto on Ubuntu 24.04+ and
Debian 13+ (`amd64` and `arm64`):

```sh
sudo install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://tryo.to/apt/oto.gpg | sudo tee /etc/apt/keyrings/oto.gpg > /dev/null
echo "deb [signed-by=/etc/apt/keyrings/oto.gpg] https://tryo.to/apt stable main" |
    sudo tee /etc/apt/sources.list.d/oto.list
sudo apt update && sudo apt install oto
```

The repository is signed with an Ed25519 key used for nothing else:

| | |
|---|---|
| Key | `Oto apt repository (https://tryo.to/apt)` |
| Fingerprint | `77B3 2592 6328 C902 CADC  313A 18DE AD92 0D2A 3DA0` |
| Public key | [`web/public/apt/oto.gpg`](../../web/public/apt/oto.gpg), served at `https://tryo.to/apt/oto.gpg` |
| Secret key | Only in the `release` environment secret `OTO_APT_SIGNING_KEY` (no other copy) |

How it works: every release carries its own signed index as assets (`apt-InRelease`,
`apt-Release`, `apt-Release.gpg`, `apt-Packages-amd64`, `apt-Packages-arm64`), written by
`scripts/linux/apt-repo.sh` in the `publish` job of `release.yml`, which refuses to publish a
release with Linux packages without them. The tryo.to Worker (`web/lib/apt.ts`) serves
`dists/stable/...` from the assets of the release GitHub calls latest, and redirects
`pool/vX.Y.Z/oto_X.Y.Z_<arch>.deb` to the `.deb` on GitHub Releases. apt checks every file
against the key, so neither the Worker nor GitHub is trusted with integrity. Only the latest
version is offered, and nothing is committed or deployed per release: `apt update` sees a new
release within about five minutes of it being published. A client that updates in the moment
the latest release changes can see a `Hash Sum mismatch`; the next `apt update` fixes it.

`scripts/linux/apt-repo.sh verify` re-checks a release's index (signatures, hashes, the `.deb`s
it lists), and `tree` lays it out for testing with a local HTTP server, as
`linux-pr-check.yml` does on every PR. To rotate the key: generate a new one and replace
`web/public/apt/oto.gpg` and the secret together (the `publish` job refuses a key that doesn't
match the committed one). From the first release signed with it, `apt update` fails for anyone
holding the old key until they fetch `oto.gpg` again, so say so in that release's notes.

### AppImage

```sh
chmod +x Oto-<version>-linux-x86_64.AppImage    # or -aarch64
./Oto-<version>-linux-x86_64.AppImage
```

The AppImage mounts itself with FUSE 3: it needs `/dev/fuse` and `fusermount3` (package `fuse3`,
installed by default on Ubuntu 24.04 and Fedora). It does **not** need the old `libfuse2`.

The AppImage updates itself in place when it lives in a directory you own that nobody else can
write to (e.g. `~/Applications` or `~/.local/bin`, not `/tmp` or `~/Downloads` if that is
shared), on a filesystem that supports `renameat2(RENAME_EXCHANGE)` (ext4, btrfs, xfs, …; not
FAT or FUSE mounts). Elsewhere it only tells you about new releases.

#### Without FUSE: `--appimage-extract-and-run`

In containers, or where `/dev/fuse` is unavailable:

```sh
./Oto-<version>-linux-x86_64.AppImage --appimage-extract-and-run
# or
APPIMAGE_EXTRACT_AND_RUN=1 ./Oto-<version>-linux-x86_64.AppImage
```

This extracts the payload and runs it from disk instead of mounting it. **Self-update is off
in this mode:** Oto can't prove which AppImage file it is running from without the FUSE mount,
so it only notifies you about new releases (`NotifyOnly(RequiresManualInstall)`). Download the
new AppImage yourself.

The runtime extracts to `$TMPDIR/appimage_extracted_<md5 of the AppImage>` (`/tmp` if `TMPDIR`
is unset) and runs the app from there as a child process. Upstream `type2-runtime` means to
delete that directory when the app exits, but its cleanup calls `nftw()` with `nopenfd = 0`,
which the runtime's static musl libc treats as "do nothing", so **the directory is never
removed** (verified with this pinned runtime). It is reused by later runs of the same AppImage;
each new version leaves another one (a few MB). Delete old `appimage_extracted_*` directories
by hand when Oto isn't running.

You can also unpack it once with `--appimage-extract` (into `./squashfs-root`) and run
`squashfs-root/AppRun`; that copy never updates itself either.

### `.tar.gz`

```sh
tar -xzf oto-<version>-linux-x86_64.tar.gz
cd oto-<version>-linux-x86_64
cp -r bin share ~/.local/        # or: sudo cp -r bin share /usr/local/
```

It has the same layout as an FHS prefix (`bin/`, `share/applications`, `share/metainfo`,
`share/icons/hicolor`, `share/doc/oto`). It never updates itself.

## Running

Pick **Oto Microphone** as the microphone in your call app, browser, or system settings. In
Flatpak apps it shows up like any other source.

### The tray icon on GNOME

Oto lives in the system tray (StatusNotifierItem) when your desktop has one: KDE Plasma, Xfce,
Cinnamon, Budgie, and Ubuntu's GNOME (which ships the AppIndicator extension enabled). Stock
GNOME Shell (Fedora, Debian) has no tray; install and enable the extension to get one:

```sh
sudo apt install gnome-shell-extension-appindicator      # Debian/Ubuntu
sudo dnf install gnome-shell-extension-appindicator      # Fedora
gnome-extensions enable appindicatorsupport@rgcjonas.gmail.com   # then log out and back in
```

Without a tray, Oto opens as an ordinary window with its own header bar; closing that window
quits Oto. Oto follows the tray as it comes and goes: if the extension is turned on later,
Oto moves into the tray, and if it's turned off, the window comes back. Started at login
(`--autostart`), Oto waits up to 10 seconds for a tray to appear before falling back to the
window.

Works on Wayland and X11.

## Updates

| Install | Updates |
|---|---|
| AppImage in a private, user-owned directory | Downloads, verifies and swaps itself atomically (Ed25519-signed `update.json`, SHA-256) |
| AppImage run via `--appimage-extract-and-run`, in `/tmp`, or a shared directory | Notifies only |
| `.deb`, `/usr`, `/opt`, `/nix/store`, Flatpak, Snap | Notifies only |
| Built from source (no `OTO_OFFICIAL_BUILD=1`) | No update checks |

Set `OTO_NO_UPDATE_CHECK=1` in the environment to turn update checks off entirely.

**Distro packagers:** your package manager owns updates. Packages in `/usr` already get notify
only; to drop the check (and its network request) too, build without the updater's cargo
feature (`cargo build --release -p oto-app --no-default-features`, which also leaves out the HTTP
and TLS stack) or ship with `OTO_NO_UPDATE_CHECK=1` set. Never set `OTO_OFFICIAL_BUILD=1`: it
marks release CI builds and enables self-update.

## Building

On Ubuntu 24.04 (use it for anything you distribute; newer distros produce binaries that need
a newer glibc). The scripts package the host's architecture; there is no cross-compiling:

```sh
sudo apt install build-essential pkg-config libclang-dev libpipewire-0.3-dev libxkbcommon-dev \
    squashfs-tools dpkg-dev docker.io
cargo install cargo-deb --locked

scripts/linux/build.sh          # target/linux/oto-<v>-linux-<arch>.tar.gz
scripts/linux/package-deb.sh    # target/linux/oto_<v>_<amd64|arm64>.deb
scripts/linux/appimage.sh       # target/linux/Oto-<v>-linux-<arch>.AppImage
```

`target/` here is cargo's target directory (`CARGO_TARGET_DIR`, or wherever `cargo metadata`
says). Common knobs:

| Variable | Effect |
|---|---|
| `OTO_OFFICIAL_BUILD=1` | Release CI only: enables self-update and makes the glibc ≤ 2.39 check fatal |
| `SKIP_BUILD=1` | Package the binaries already in `<target>/release` instead of running cargo |
| `MAX_GLIBC=2.39` | Newest glibc symbol version the binaries may need |
| `STRICT_GLIBC=1` | Make the glibc check fatal without `OTO_OFFICIAL_BUILD` |
| `OTO_TYPE2_RUNTIME=<path>` | `appimage.sh`: use this prebuilt runtime if its SHA-256 matches |
| `SOURCE_DATE_EPOCH` | Timestamp for the tarball and squashfs (default: the last commit's time) |

`package-deb.sh --verify <file.deb>` re-checks an existing package: the `Depends` and
`Recommends` fields, every installed path, and that no shared library is inside.

`scripts/linux/make-icons.sh` rebuilds the committed icons in `icons/` from the artwork in
`packaging/brand` (needs `rsvg-convert`).

### Files here

| File | Installed as |
|---|---|
| `dev.oto.app.desktop` | `/usr/share/applications/dev.oto.app.desktop` (and the AppDir root) |
| `dev.oto.app.metainfo.xml` | `/usr/share/metainfo/dev.oto.app.metainfo.xml` |
| `icons/dev.oto.app.svg` | `/usr/share/icons/hicolor/scalable/apps/dev.oto.app.svg` |
| `icons/dev.oto.app-<N>.png` | `/usr/share/icons/hicolor/<N>x<N>/apps/dev.oto.app.png` (N = 16 … 512) |
| `AppRun` | The AppImage entry point |
| `type2-runtime-oto-appimage-fd.patch` | Applied to the AppImage runtime (below) |

Check them with `desktop-file-validate dev.oto.app.desktop` and
`appstreamcli validate --no-net dev.oto.app.metainfo.xml`.

## The AppImage runtime

An AppImage is a small static ELF program, the *runtime*, followed by a squashfs of the app.
Oto uses its own build of upstream [`type2-runtime`](https://github.com/AppImage/type2-runtime)
with one small patch, and the build is reproducible bit for bit:

| | |
|---|---|
| Upstream commit | `fedfad51acc2860b2916a1eef32ba4a500ff31ef` |
| Build image base | `alpine:3.21@sha256:bc21487101ae47172509130ee1092cc273a831968d64b617776d1f69c81e42ab` |
| Version string (`src/runtime/version`) | `https://github.com/AppImage/type2-runtime/commit/fedfad5-oto1` |
| Patch | `type2-runtime-oto-appimage-fd.patch` |
| SHA-256 of `runtime-x86_64` | `55e46503341d279b233dc202010c640bf901437d6b18b01a4cd4a01c1d5fc3eb` |
| SHA-256 of `runtime-aarch64` | `88068fc2ac2a350fa19db3c729ccb0886a2cf74b470a80624810c60d33ccaf05` |

`scripts/linux/build-type2-runtime.sh` fetches that commit, applies the patch, writes the
version string, pins upstream's Dockerfile to the digest above (a multi-architecture index), runs
upstream's own `scripts/build-runtime.sh` in that container as your user, and refuses the result
unless its SHA-256 matches the pin for the architecture (`--arch`, default the host's). Building
another architecture needs QEMU binfmt emulation and is slow; CI builds each natively. It skips the build when the output file already matches, so CI can cache it:

```sh
scripts/linux/build-type2-runtime.sh --out ~/.cache/oto/runtime-$(uname -m)
scripts/linux/build-type2-runtime.sh --check ~/.cache/oto/runtime-$(uname -m)
```

Scratch files go under `$TMPDIR` (default `/tmp`) and are always removed. Upstream's build
downloads libfuse 3.15.0 and squashfuse 0.5.2 and checks their SHA-256s; Alpine packages come
from the 3.21 repositories, so if those ever change in a way that moves the hash, the build
fails loudly instead of shipping a different runtime.

### Why the patch

The self-updater has to know, with certainty, which file on disk is the AppImage it is
running from before it replaces it. `$APPIMAGE` is only a path, and stock `type2-runtime`
daemonizes its FUSE worker, so the app can't find it through its parent or children either.
The patch (four small hunks in `runtime.c`'s `main`):

1. drops any `OTO_APPIMAGE_FD` inherited from the environment, so only the runtime can set it;
2. opens the AppImage **once** (`O_RDONLY | O_CLOEXEC`) and has the FUSE daemon mount
   `/proc/self/fd/<n>`, i.e. exactly that inode rather than a path that could be swapped;
3. just before starting the app, clears `FD_CLOEXEC` on that fd and sets
   `OTO_APPIMAGE_FD=<n>`.

`AppRun` then `exec`s `oto-app` (never forks), so `oto-app` keeps the runtime's PID and
inherits the fd. As the first thing in `main()`, before any thread starts, `oto-app` records
the fd's device and inode, closes it, and removes the variable; the updater compares that
identity with the file at `$APPIMAGE`. Extract-and-run mode never sets `OTO_APPIMAGE_FD`,
which is why it falls back to notify only.
