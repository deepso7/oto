# Oto

A realtime noise-cancelling virtual microphone for macOS and Linux, written in Rust. Any app that can pick a microphone picks "Oto Microphone" and gets a clean voice. Open source and free.

**Status:** signed, notarized macOS releases (12+, Apple silicon and Intel) on [GitHub Releases](https://github.com/deepso7/oto/releases/latest). Linux (`x86_64` and `aarch64`, PipeWire ≥ 1.0): an apt repository at `https://tryo.to/apt`, plus `.deb`, AppImage and `.tar.gz` packages, no driver and no root ([plan 0005](docs/plans/0005-linux-support.md), [packaging/linux](packaging/linux/README.md)). See [docs/status.md](docs/status.md) and [tryo.to](https://tryo.to).

## Try it from source (macOS)

```bash
./scripts/fetch-models.sh
scripts/macos/install-driver.sh
```

```bash
scripts/macos/bundle.sh && open target/bundle/Oto.app
```

`fetch-models.sh` downloads the pre-trained `.otow` weights from [deepso7/oto-models](https://github.com/deepso7/oto-models/releases) and checks their SHA-256 against `MODELS.toml`. `install-driver.sh` builds the audio driver and installs it, which needs your password and briefly interrupts all audio. The headless alternative to the app is `cargo run --release -p oto-cli -- run`.

## Try it from source (Linux)

```bash
sudo apt install build-essential pkg-config libclang-dev libpipewire-0.3-dev libxkbcommon-dev
./scripts/fetch-models.sh
cargo run --release -p oto-cli -- run
```

No driver: Oto adds "Oto Microphone" to PipeWire from its own process while it runs.

## Updates

In Settings → General, **Check for updates automatically** checks daily.
On eligible macOS and Linux AppImage installations, **Download and install when idle**
also downloads and verifies the update in the background. Oto restarts after five
minutes without a call or mic test. New installations enable both switches.
Existing installations keep their check preference and can opt into automatic installation.

Turn off the second switch for notifications only, or the first for manual checks only.
Manual checks always let you choose when to download and restart. Driver updates remain
manual. For packages managed by apt, use apt to install updates.

## Layout

| Path | What |
|---|---|
| `crates/oto-dsp` | Signal chain and the pure-Rust Oto-1 models |
| `crates/oto-engine` | Audio devices, the realtime path, the virtual microphone backends |
| `crates/oto-app` | Menu-bar / tray app, built on [Rune](https://github.com/anomalyco/rune) |
| `crates/oto-cli` | `oto`: headless run, status, latency and benchmark tools |
| `driver/macos` | The Core Audio driver that provides "Oto Microphone" on macOS |
| `packaging/`, `scripts/` | macOS DMG and Linux `.deb` / AppImage / `.tar.gz` builds |
| `docs/` | [Design, roadmap, status and plans](docs/README.md) |

## Licence

MIT or Apache-2.0, at your option.
