# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.19](https://github.com/deepso7/oto/compare/v0.0.18...v0.0.19) - 2026-12-30

### Added

- default to Voice Isolation on new installs and in the CLI ([#71](https://github.com/deepso7/oto/pull/71))

## [0.0.18](https://github.com/deepso7/oto/compare/v0.0.17...v0.0.18) - 2026-12-30

### Fixed

- *(app)* align release notes with update status text ([#69](https://github.com/deepso7/oto/pull/69))

## [0.0.17](https://github.com/deepso7/oto/compare/v0.0.16...v0.0.17) - 2026-12-30

### Added

- *(app)* download updates automatically and restart after five idle minutes ([#67](https://github.com/deepso7/oto/pull/67))

## [0.0.16](https://github.com/deepso7/oto/compare/v0.0.15...v0.0.16) - 2026-12-30

### Added

- *(app)* put microphone and strength controls on the main panel and refresh dependencies ([#65](https://github.com/deepso7/oto/pull/65))

### Other

- update Cargo.lock dependencies

## [0.0.15](https://github.com/deepso7/oto/compare/v0.0.14...v0.0.15) - 2026-12-15

### Other

- *(updater)* note that apt-repo installs update with apt upgrade

## [0.0.14](https://github.com/deepso7/oto/compare/v0.0.13...v0.0.14) - 2026-12-14

### Added

- *(linux)* ship Oto for ARM Linux (aarch64 .deb, AppImage and tarball) ([#56](https://github.com/deepso7/oto/pull/56))

## [0.0.13](https://github.com/deepso7/oto/compare/v0.0.12...v0.0.13) - 2026-12-13

### Fixed

- stop stale engine banners, reject invalid PipeWire ports early, and tighten updater URL checks ([#52](https://github.com/deepso7/oto/pull/52))

### Other

- add Tear property and model-based tests with CI workflow ([#54](https://github.com/deepso7/oto/pull/54))

## [0.0.12](https://github.com/deepso7/oto/compare/v0.0.11...v0.0.12) - 2026-12-09

### Fixed

- *(updater)* let macOS updates restart instead of failing with "The updater couldn't start" ([#50](https://github.com/deepso7/oto/pull/50))

## [0.0.11](https://github.com/deepso7/oto/compare/v0.0.10...v0.0.11) - 2026-12-09

### Added

- give the app and share cards the site's new orange look ([#49](https://github.com/deepso7/oto/pull/49))
- add Linux support with PipeWire virtual mic, desktop app, AppImage updater, and packaging ([#43](https://github.com/deepso7/oto/pull/43))

### Other

- host model weights in oto-models releases and fetch web demo assets ([#47](https://github.com/deepso7/oto/pull/47))
- *(engine)* wait for the spawned child's environ before checking APPIMAGE

## [0.0.10](https://github.com/deepso7/oto/compare/v0.0.9...v0.0.10) - 2026-12-02

### Added

- *(app)* simplify popover to pure toggle and add live mic monitoring ([#41](https://github.com/deepso7/oto/pull/41))

## [0.0.9](https://github.com/deepso7/oto/compare/v0.0.8...v0.0.9) - 2026-12-01

### Other

- remove dormant DSP worker thread, cutting 1,359 lines of dead code ([#39](https://github.com/deepso7/oto/pull/39))

## [0.0.8](https://github.com/deepso7/oto/compare/v0.0.7...v0.0.8) - 2026-12-01

### Added

- *(oto1)* upgrade default Oto-1 to Path A+ Q8 (0.29 leak) and keep compact models as Oto-1 Lite ([#37](https://github.com/deepso7/oto/pull/37))
- *(web)* initialize Blume site for tryo.to and fold in WASM demo ([#34](https://github.com/deepso7/oto/pull/34))
- *(oto1)* add .otow Q8 weight packing and Path A+ training recipe ([#33](https://github.com/deepso7/oto/pull/33))
- *(dsp)* boost Voice Enhancer loudness and tighten speech lock-on ([#31](https://github.com/deepso7/oto/pull/31))

### Other

- ship pure-Rust Oto-1 only, cutting app size from 67 MB to 25 MB ([#38](https://github.com/deepso7/oto/pull/38))

## [0.0.7](https://github.com/deepso7/oto/compare/v0.0.6...v0.0.7) - 2026-11-30

### Added

- ship Oto-1 Clean & Isolate with presence-gated Voice Enhancer (Phase 4) ([#30](https://github.com/deepso7/oto/pull/30))
- add Oto-1 pure-Rust/WASM kernel, Krisp eval harness, and PyTorch trainer ([#18](https://github.com/deepso7/oto/pull/18))

### Other

- tiled SIMD conv/GEMV speedups, Candidate B C=24 width lock, and demo fixes ([#20](https://github.com/deepso7/oto/pull/20))

## [0.0.6](https://github.com/deepso7/oto/compare/v0.0.5...v0.0.6) - 2026-11-27

### Added

- *(app)* give the popover a Liquid Glass look that doesn't feel generic ([#16](https://github.com/deepso7/oto/pull/16))

## [0.0.5](https://github.com/deepso7/oto/compare/v0.0.4...v0.0.5) - 2026-11-27

### Added

- add end-to-end app and macOS HAL driver update flow ([#14](https://github.com/deepso7/oto/pull/14))

### Other

- add 2026-11 update signing public key to TRUSTED_KEYS

## [0.0.4](https://github.com/deepso7/oto/compare/v0.0.3...v0.0.4) - 2026-11-26

### Added

- add the Oto logo as the app icon and menu-bar glyph ([#13](https://github.com/deepso7/oto/pull/13))

### Fixed

- anchor macOS tray popover under menu bar and show on reopen ([#11](https://github.com/deepso7/oto/pull/11))

## [0.0.3](https://github.com/deepso7/oto/compare/v0.0.2...v0.0.3) - 2026-11-24

### Added

- add fail-closed Voice Isolation (Nearfield v2.3) and Hear the Difference ([#10](https://github.com/deepso7/oto/pull/10))
- add offline WAV processing, speech-onset latency, and eval harness ([#8](https://github.com/deepso7/oto/pull/8))

## [0.0.2](https://github.com/deepso7/oto/compare/v0.0.1...v0.0.2) - 2026-11-11

### Added

- add DPDFNet-2 and FastEnhancer-S, switchable from a Model menu ([#6](https://github.com/deepso7/oto/pull/6))

## [0.0.1](https://github.com/deepso7/oto/releases/tag/v0.0.1) - 2026-11-11

### Other

- ship signed, notarized macOS DMGs via release-plz releases ([#4](https://github.com/deepso7/oto/pull/4))
- DeepFilterNet3 is the default: much stronger noise removal, with a Low CPU mode for RNNoise ([#3](https://github.com/deepso7/oto/pull/3))
- Make the macOS installer safe to ship and fix audio recovery bugs ([#2](https://github.com/deepso7/oto/pull/2))
- Oto works on macOS: a system-wide noise-cancelling mic with ~35 ms latency ([#1](https://github.com/deepso7/oto/pull/1))
- Add project plan and workspace scaffold
