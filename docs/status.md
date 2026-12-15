# Status: what exists today

[← Docs index](README.md)

As of `v0.0.10` plus the Linux work on `feat/linux-support` ([plan 0005](plans/0005-linux-support.md)).

| Platform | Virtual microphone | State |
|---|---|---|
| macOS 12+ (Apple silicon and Intel) | Core Audio HAL plug-in (`driver/macos`), loopback through a hidden sink | Released: signed, notarized DMG + in-app updater |
| Linux `x86_64` and `aarch64`, PipeWire ≥ 1.0 | In-process PipeWire `Audio/Source` from `oto-engine`, no driver, no root | In progress ([plan 0005](plans/0005-linux-support.md)) |
| Browser | Oto-1 compiled to WASM in an `AudioWorklet` (`crates/oto-wasm`, [tryo.to/demo](https://tryo.to/demo)) | Live |

- **`oto-dsp`**: the chain (80 Hz high-pass → Oto-1 denoise → Voice Enhancer → −1 dBFS limiter) at 48 kHz. Non-finite input is zeroed at the chain's entry. It has **no external dependencies**: no ONNX Runtime, no `tract`, no third-party models ([#38](https://github.com/deepso7/oto/pull/38)). Four first-party Oto-1 models (Clean, Isolate, Lite Clean, Lite Isolate, MIT/Apache-2.0) run on hand-written kernels with runtime-dispatched SIMD (AVX2+FMA on `x86_64`, NEON on Apple silicon, SIMD128 in WASM). `HOP = 512`, so every model's chain delay is **21.3 ms**. Voice Enhancer presets (Off, Natural, Warm, Broadcast) add no delay. `[profile.dev.package.oto-dsp] opt-level = 3` keeps debug builds realtime.
- **Realtime path**: every model runs **inline in the audio callback**; there is no DSP worker thread any more ([#39](https://github.com/deepso7/oto/pull/39)). The callback does not allocate after its first call (`no_alloc` tests in `oto-dsp` and `oto-engine`). Voice Isolation fails closed: on a load or inference fault Oto-1 Isolate outputs silence, never the raw mic (`oto fault-check`).
- **`driver/macos`**: the C HAL plug-in. A visible "Oto Microphone" and a hidden "Oto Sink" share one clock; the sink loops to the mic through time-tagged slots, so it plays silence (never stale audio) when nothing is playing. Its revision (`driver/macos/DRIVER_VERSION`) is checked by the engine.
- **`oto-engine`**: OS audio behind a `Platform` trait. On macOS it captures the chosen mic, runs the chain and plays into Oto Sink with fill-driven `rubato` drift control. It runs the chain only while an app records from Oto Microphone, handles hot-plug and default-device changes, allows one engine at a time, and remembers the previous default input on disk so a crash cannot strand the system on a silent microphone. The Linux backend (`platform/linux/`) is being built: a process-wide PipeWire service that publishes `oto_microphone` and a capture stream pinned to the physical mic in one clock group.
- **`oto-cli`**: `oto run | devices | status | latency | bench | process | fault-check | recover-update`.
- **`oto-app`**: Rune menu-bar app (`tray-icon` status item on macOS) with a popover that toggles Oto on and off, live mic monitoring, mode, strength, Voice Enhancer and device controls, meters, onboarding (install the driver, allow the microphone, optionally make Oto the system microphone) and settings. Linux tray/window, single-instance and XDG autostart are plan 0005 Phase 2.
- **Driver install from the app (macOS)**: the app installs only the prebuilt driver inside its own bundle, checks its signature, and runs a fixed command sequence as root through `oto-hal-helper`. Settings can uninstall it. Linux needs no driver.
- **Updates** ([plan 0003](plans/0003-app-updates.md)): Ed25519-signed `update.json` (`oto-sign`), bounded ZIP extraction, atomic `renamex_np` bundle swap with commit/rollback and `oto recover-update`, decoupled driver revisions. `oto-sign` already knows the Linux AppImage platform and can merge per-platform manifest fragments (`merge-payload`); the Linux updater itself is plan 0005 Phase 3.
- **Release pipeline**: `release-plz` + `.github/workflows/release.yml` publish `Oto-<ver>.dmg`, `Oto-<ver>-macos.zip` and `update.json` (v0.0.10 is the latest). The app is 25 MB; the `oto` CLI 4.9 MB. The Homebrew cask (`packaging/homebrew/oto.rb`) is rendered by CI once the `deepso7/homebrew-oto` tap and its token exist.
- **Linux packaging** (`packaging/linux/`, `scripts/linux/`): `oto_<ver>_<amd64|arm64>.deb`, `Oto-<ver>-linux-<x86_64|aarch64>.AppImage` (pinned, reproducible `type2-runtime` per architecture with the `OTO_APPIMAGE_FD` patch; needs FUSE 3, not `libfuse2`) and `oto-<ver>-linux-<arch>.tar.gz`, built natively on Ubuntu 24.04 with no bundled system libraries, in every release since v0.0.14 (aarch64) and checked on every PR ([plan 0006](plans/0006-linux-wave-2.md)). From v0.0.15 the `.deb`s are also in a signed apt repository at `https://tryo.to/apt`. See [`packaging/linux/README.md`](../packaging/linux/README.md).

Measured on an i7-9750H (`rem`, Ubuntu 26.04, PipeWire 1.6.2), release build, Dec 2026: **Oto-1 Clean 2.25% of a core** (p99 348 µs per 10.7 ms hop), **Oto-1 Lite 1.15%** (p99 159 µs). On Apple silicon Oto-1 Clean uses about 1.7% of a core and Lite about 0.8%. 0% when no app is recording.

Not done yet:
- Linux: the PipeWire backend, Linux onboarding and copy, tray/window, updater, `linux-pr-check.yml` and the Linux release job (plan 0005 Phases 1–4), and a measured end-to-end latency (target ≤ 42 ms median).
- macOS: install of a published DMG on a Mac that never ran Oto, the Homebrew tap, and live E2E runs of the updater.
- Which apps are using Oto Microphone (only "in use" is shown).
- Live checks for unplug, sleep and Bluetooth mics.

```bash
cargo test
# macOS
make -C driver/macos && scripts/macos/install-driver.sh
scripts/macos/bundle.sh && open target/bundle/Oto.app
# Either OS
cargo run --release -p oto-cli -- run
```
