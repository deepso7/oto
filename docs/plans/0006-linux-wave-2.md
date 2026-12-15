# 0006: Linux wave 2 — aarch64 builds, distro channels and Flatpak

**Status:** In progress (Phase 1 shipped in v0.0.14, Phase 2 in v0.0.15; Phase 1's ARM benchmark and Phases 3–4 remain) · 2026-12-15

[← Docs index](../README.md)

## Goal

Take Linux releases from "three x86_64 files on GitHub Releases" to the places Linux users install from, on both architectures that matter:

1. **aarch64**: the `.deb`, AppImage and `.tar.gz` for `aarch64` on every release, with the AppImage self-updating like the x86_64 one.
2. **Distro channels**: a signed apt repository at `https://tryo.to/apt`, an AUR `oto-bin` package, a Nix flake, and `.rpm` packages through COPR.
3. **Flatpak**: a `dev.oto.app` manifest submitted to Flathub.

## Background

As of `v0.0.13`, every release carries `oto_<v>_amd64.deb`, `Oto-<v>-linux-x86_64.AppImage` and `oto-<v>-linux-x86_64.tar.gz`, built by the `linux` job of `release.yml` on `ubuntu-24.04` ([plan 0005](0005-linux-support.md)). Wave 2 was left out of plan 0005 on purpose; what it found already in place:

- `oto-sign` defines `linux-aarch64-appimage`, `merge-payload` takes any number of fragments, and the AppImage verifier is architecture-neutral (the platform key in the signed manifest decides which AppImage a client takes).
- `oto-app`'s updater selects `linux-aarch64-appimage` when built for `aarch64`.
- `oto-dsp` has NEON kernels (shipped on Apple silicon), and `MODELS.toml` clears every model for `aarch64-unknown-linux-gnu`.
- The pinned Alpine build image for the AppImage runtime is a multi-architecture index including `linux/arm64/v8`, and upstream `type2-runtime`'s `build-runtime.sh` builds whatever architecture it runs on.
- What assumed x86_64: `scripts/linux/*` (names, the `amd64` check, the ELF interpreter, the single runtime pin), both Linux workflows, and `scripts/macos/publish-release.sh`.
- The repository is public, so GitHub's `ubuntu-24.04-arm` runners are free.

## Decisions

1. **Native builds, not cross-compilation.** Each architecture builds on its own Ubuntu 24.04 runner. That keeps the glibc floor (2.39), `ldd`-based linkage checks, and the packaged-AppImage and PipeWire tests meaningful on both, and avoids a cross sysroot for `libpipewire`.
2. **One pinned runtime per architecture.** `build-type2-runtime.sh` keeps one recipe and a SHA-256 per architecture (`EXPECTED_SHA256_X86_64`, `EXPECTED_SHA256_AARCH64`). The aarch64 hash is pinned only after two independent builds agree.
3. **The tag decides its architectures.** `scripts/linux/common.sh` holds `LINUX_ARCHES="x86_64 aarch64"`; `release.yml` reads that line from the tag's tree to build its matrix, and tags without it (v0.0.11 to v0.0.13) stay x86_64-only when re-verified or rebuilt, and get the update fragment under the name their own `publish-release.sh` expects. `publish-release.sh` requires `update.json` to list exactly the Linux platforms the release carries.
4. **The apt repository lives on tryo.to, the packages on GitHub Releases.** The `publish` job builds and GPG-signs `dists/stable/{Release,InRelease}` and `Packages` for `amd64` and `arm64`, and uploads them as release assets. The `web/` Worker serves `/apt/dists/...` from the latest release's assets (cached) and redirects `/apt/pool/...` to the `.deb` on GitHub Releases; the public key is a static `/apt/oto.gpg`. Nothing is committed per release, the repository changes only when `publish` has verified a release, and it offers the latest version only. The signing key is new and only for apt (`OTO_APT_SIGNING_KEY`, `release` environment).
5. **Recipes live in `packaging/linux/`, CI pushes them out.** The PKGBUILD, Nix flake and RPM `.spec` are templates rendered by `publish` with the release's version and checksums and pushed to the AUR and COPR, the way the Homebrew tap is updated. `web/` serves only the apt repository and install docs.
6. **Distro and Flatpak builds never self-update.** They are already `NotifyOnly(PackageManaged)` (`/usr`, `/nix/store`, `FLATPAK_ID`); packagers may build without the `updater` feature.

## Work

### Phase 1: aarch64

- `scripts/linux/common.sh`: `ARCH` from `uname -m`, `DEB_ARCH`, the per-architecture ELF interpreter, `LINUX_ARCHES`.
- `build.sh`, `package-deb.sh`, `appimage.sh`: architecture-specific names (`oto_<v>_arm64.deb`, `Oto-<v>-linux-aarch64.AppImage`, `oto-<v>-linux-aarch64.tar.gz`).
- `build-type2-runtime.sh`: `--arch`, a pin per architecture; `runtime-aarch64` pinned at `88068fc2…` after two from-scratch builds on separate `ubuntu-24.04-arm` runners matched.
- `linux-pr-check.yml`: the `build` job on `ubuntu-24.04` and `ubuntu-24.04-arm`.
- `release.yml`: a `linux` matrix from the tag's `LINUX_ARCHES`, one artifact and `update-payload-linux-<arch>.json` per architecture; `publish` merges them all.
- `oto-app` tests: asset names and platform keys from `std::env::consts::ARCH`.
- Measure Oto-1 and Oto-1 Lite on the arm runner (`oto bench`) and record it in [Status](../status.md).

### Phase 2: apt repository on tryo.to

- `scripts/linux/apt-repo.sh`: from the `.deb`s, write `Packages` per architecture, `Release` (SHA-256 only, `Architectures: amd64 arm64`, `Suite: stable`; no `Valid-Until`, since the index is only re-signed on release), `InRelease` and `Release.gpg`; `verify` and `tree` for checks. Tested with real apt (gpgv on Ubuntu 24.04, sqv on Ubuntu 26.04 and Debian 13), and on every PR by `linux-pr-check.yml`.
- `publish-release.sh`: build, sign, upload and verify those files with the other assets (drafts; refuses without the key), re-verify them on published releases that have them.
- `web/`: `pages/apt/[...path].astro` + `lib/apt.ts` (the `/apt/dists/*` and `/apt/pool/*` routes) and `public/apt/oto.gpg`. Public install instructions in `web/docs/installation.mdx`. Live since v0.0.15: `apt install oto` from `https://tryo.to/apt` verified in clean Ubuntu 24.04, Ubuntu 26.04 and Debian 13 containers (amd64), and the arm64 package fetched and hash-checked through it.
- Release environment secret `OTO_APT_SIGNING_KEY`: Ed25519 key `77B3 2592 6328 C902 CADC 313A 18DE AD92 0D2A 3DA0`, no other copy.

### Phase 3: AUR, Nix, COPR

- `packaging/linux/aur/PKGBUILD.in` (`oto-bin`, both architectures, from the tarballs), pushed by `publish` with an `AUR_SSH_KEY` secret.
- `flake.nix` at the repository root: a `oto-bin` package from the tarballs (`autoPatchelfHook` against `pipewire`, `vulkan-loader`, `libxkbcommon`, Wayland and X11 libraries), updated by `publish`. A from-source nixpkgs package can follow.
- `packaging/linux/rpm/oto.spec` and a COPR project building for Fedora 40+ on `x86_64` and `aarch64`; `publish` triggers the build with a COPR API token.

### Phase 4: Flatpak / Flathub

- `packaging/linux/flatpak/dev.oto.app.yml` on the GNOME runtime, building from source with vendored cargo sources, `--socket=wayland --socket=fallback-x11 --device=dri --filesystem=xdg-run/pipewire-0 --talk-name=org.kde.StatusNotifierWatcher`.
- Login autostart through the Background portal (`login.rs` reports `Unavailable` under `FLATPAK_ID` today).
- Check the tray, the virtual microphone and notify-only updates inside the sandbox; submit to Flathub.

## Done when

- A release carries all six Linux packages (plus checksums), `update.json` lists `linux-x86_64-appimage` and `linux-aarch64-appimage`, and an aarch64 AppImage updates itself from the previous release.
- `sudo apt install oto` works on Ubuntu 24.04 (amd64 and arm64) after adding `https://tryo.to/apt`, and `apt upgrade` picks up the next release.
- `yay -S oto-bin`, `nix run github:deepso7/oto` and `dnf copr enable … && dnf install oto` install the current release.
- Oto is on Flathub.

## Risks

- **The aarch64 runtime may not reproduce** across machines (e.g. QEMU vs native). Pin only after two independent builds agree; if they don't, find out why before shipping.
- **arm runner capacity.** `ubuntu-24.04-arm` queues can be slower; the release is blocked until both architectures finish.
- **Realtime headroom on small ARM chips** (Raspberry Pi class) is unmeasured; the `ubuntu-24.04-arm` (Neoverse) numbers won't speak for them.
- **The apt Worker depends on `releases/latest`.** A release published as not-latest (a backfill) never reaches apt, which is intended; a broken latest release breaks `apt update` until fixed.
- **Flathub review** may push back on the PipeWire socket permission.

## Out of scope

- Windows (the roadmap places it after v1), Snap, and other architectures (`armhf`, `riscv64`). Source builds for them still work and get no update download.
- Older versions in the apt repository.
