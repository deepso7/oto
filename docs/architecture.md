# Architecture

[← Docs index](README.md)

```
            ┌──────────────── oto-app (Rune UI) ───────────────┐
            │ tray/menu bar · popover · onboarding · settings  │
            └──────┬─────────────────────────────▲─────────────┘
          Command  │                             │ Event, Live<f32> levels
            ┌──────▼─────────────────────────────┴─────────────┐
            │                   oto-engine                      │
            │ device watch · state machine · drift control      │
            │                                                   │
 real mic ──► capture ─► resample ─► oto-dsp chain ─► virtual mic backend ──► Zoom, Meet,
            │            to 48k      HPF → Oto-1 →     (per OS, below)    │    Discord, OBS…
            │                        enhancer → limiter                   │
            └───────────────────────────────────────────────────┘
```

**One process, three kinds of thread.** The realtime audio thread runs the whole DSP chain inline, Oto-1 included, and never allocates, locks or blocks once a stream is running (`no_alloc` tests in `oto-dsp` and `oto-engine`). Oto-1 is our own pure-Rust model: `oto-dsp` has no external dependencies, no ML runtime and no worker thread; it processes 48 kHz audio in hops of 512 samples (`HOP`), so the chain delay is 21.3 ms for every model. A control thread owns devices and reacts to hot-plug, sleep and default-device changes. The UI thread is Rune's. They talk through lock-free ring buffers (`rtrb`) for audio and channels for control. On Linux a fourth thread, `oto-pw`, runs the PipeWire main loop (below); the audio callbacks themselves run on PipeWire's realtime data thread.

**The engine is a library with a message boundary.** The UI and the `oto` CLI only send `Command`s and receive `Event`s. That keeps a headless mode cheap now (useful on GNOME, where tray icons need an extension) and lets the engine move into its own daemon later without touching callers. We do not build the daemon in v1.

**Workspace**

| Path | Role |
|---|---|
| `crates/oto-dsp` | Signal chain: frame adapter, filters, Oto-1 models and SIMD kernels (AVX2+FMA, NEON, SIMD128), Voice Enhancer. No dependencies, no device code. |
| `crates/oto-engine` | Capture, virtual mic backends (`platform/macos`, `platform/linux`), drift control, device watching, `Command`/`Event`. |
| `crates/oto-app` | Rune UI: tray/menu bar, popover, onboarding, settings, updater. |
| `crates/oto-cli` | `oto` binary: `run`, `devices`, `status`, `latency`, `bench`, `process`, `fault-check`, `recover-update`. |
| `crates/oto-sign` | Ed25519-signed update manifests and payload verification (macOS ZIP, Linux AppImage). |
| `crates/oto-wasm` | Oto-1 for the browser demo. |
| `driver/macos` | The CoreAudio HAL plug-in. |
| `packaging/`, `scripts/` | macOS DMG/Homebrew and Linux `.deb`/AppImage/`.tar.gz` builds. |
| `tools/eval`, `tools/train` | Python quality harness and training (not shipped). |

## Virtual microphone, per OS

### Linux: PipeWire, in-process

`x86_64`, **PipeWire ≥ 1.0** with WirePlumber 0.4.17 or 0.5.x (Ubuntu 24.04, Fedora 40, Debian 13 or newer). The design is [plan 0005](plans/0005-linux-support.md); this is its shape.

One PipeWire client, using the `pipewire` crate (0.10.x) against the system `libpipewire-0.3` (never bundled):

- A process-wide `PwService` owns the PipeWire main loop on its own thread, `oto-pw`, because `pipewire` types are not `Send`. Other threads reach it through an `eventfd`-woken request queue; CLI commands with no engine running use a short one-shot connection.
- An output stream `oto_microphone` with `media.class=Audio/Source`, `node.description="Oto Microphone"`, `node.virtual=true`. It stays published for the engine's lifetime and plays silence while idle, so call apps never lose the device. Not `node.passive`.
- A capture stream pinned to the physical mic by `object.serial` with `node.dont-fallback`/`dont-reconnect`/`dont-move`. It only feeds audio once every input port is linked to exactly that mic, so making Oto the default input cannot loop back and Voice Isolation stays fail-closed. It connects only while an app records from Oto Microphone.
- Both streams share one `node.group`/`node.link-group`, so they run on the same graph clock; `rubato` drift control stays as a safety net. `FrameAdapter` absorbs quantum changes.
- "Use Oto as the system microphone" sets `default.configured.audio.source` in WirePlumber's `default` metadata and remembers the previous value (including "unset") on disk, so it is restored on quit or after a crash.

No root, no `setcap`, no config files to edit, no PipeWire restart: "Oto Microphone" exists while Oto runs and disappears when it quits. PulseAudio clients (Chrome, Discord, Electron) see it through `pipewire-pulse`, Flatpak apps like any other source. PulseAudio-only, JACK-only and ALSA-only systems are out of scope.

Packages: `.deb`, AppImage (self-updating) and `.tar.gz`, described in [`packaging/linux/README.md`](../packaging/linux/README.md).

### macOS: HAL plug-in as a loopback

The only API that can present a virtual input device is an AudioServerPlugIn in `/Library/Audio/Plug-Ins/HAL`. DriverKit is not permitted for virtual devices and Core Audio taps only capture output.

- **v1 design: loopback, no custom IPC.** The driver exposes a visible "Oto Microphone" and a hidden sink. The app captures the real mic, processes it, and plays into the hidden sink as an ordinary Core Audio client; the driver loops that to the microphone side. A known implementation of this pattern measures about 10.7 ms of loopback delay.
- **Driver language.** The driver holds no DSP, only a ring buffer, so start from Apple's NullAudio sample in C (about 1.5k lines). A pure-Rust driver is proven possible but buys little here. Revisit if the C becomes a burden.
- **Clock drift.** The mic and the virtual device run on different clocks. Keep a small reserve in the ring and correct with an adaptive resampler (`rubato`) driven by fill level.
- **When the app is not running**, the device outputs silence, never stale audio.
- **Later optimisation:** replace the loopback hop with a shared-memory ring through a Mach service declared in the driver's Info.plist. Lower latency, more moving parts. Only if the latency budget demands it.

Install needs an admin prompt and a coreaudiod restart, which interrupts all audio for a moment. The driver ships Developer ID signed inside a notarized installer. Only the Oto app needs microphone permission.

### Windows: later

A virtual mic needs a kernel-mode audio driver (SysVAD-derived, C++) signed through a Partner Center account with an EV certificate, which requires a legal entity. Several open projects stalled exactly there. The interim option is to support an existing virtual cable such as VB-Cable. Nothing in v1 should make this harder: the engine's backend trait is the only seam needed.

## Signal chain

```
high-pass (80 Hz) → Oto-1 denoise → Voice Enhancer (EQ → auto-gain → compressor) → limiter (−1 dBFS)
```

Everything runs at 48 kHz; other mic rates are resampled on capture. Oto-1 adds one hop (512 samples) of model delay and the frame adapter another, so the chain delay is 21.3 ms. The Voice Enhancer (`oto-dsp/src/enhance.rs`, presets Off, Natural, Warm, Broadcast) adds none: hand-written biquads, auto-gain that only tracks loudness while Oto-1's presence estimate says someone is speaking, and a gentle compressor, crossfaded so preset changes never click. A de-esser and pitch/formant shifting (about 43 ms) are not built.

Stop the whole chain when the virtual mic has no listeners.

## UI with Rune

Rune is a native GPU-rendered Rust UI framework: winit + wgpu, plain-Rust builder functions, one app-owned state struct. It is three weeks old and pre-release, so we pin a `dev` revision and bump on purpose.

**What fits well**

- `Live<f32>` is a lock-free latest-wins value that redraws without re-running the view. It is made for level meters. Publish from a metering thread fed by a ring buffer, not from the audio callback.
- `AppHandle` lets the engine's control thread update UI state.
- `App::windowless().keep_running().accessory()` gives a background app with no Dock icon.
- Global shortcuts are built in, including Wayland.
- `rune-kit` has Switch, Select, Combobox, Popover, Menu, Tooltip, Toast, SegmentedControl.
- Every app renders headless snapshots (`--snap`), and views are unit-testable.

**Gaps we fill**

| Gap | Fill |
|---|---|
| No macOS menu-bar icon | `tray-icon` crate (`NSStatusItem`) on Rune's main thread. |
| No Slider in `rune-kit` | Hand-roll with `.on_drag`; Rune's examples have three to copy from. |
| Wayland cannot position windows or keep them on top | No tray-anchored popover on Wayland; open a normal small window there. |
| Linux tray menu is flat, GNOME needs an extension | `rune::Tray` (StatusNotifierItem) with a toggle / open / quit menu; Oto tracks tray hosts as they come and go and falls back to an ordinary window. CLI works without either. |
| No autostart | `auto-launch` on macOS; an XDG `~/.config/autostart` entry on Linux. |
| No packaging, notarization, updater | Our own scripts (`scripts/macos`, `scripts/linux`) and updater (`oto-sign` + `oto-app/src/updater`). |
| No Linux notifications | `notify-rust`. |

**Screens**

1. **Popover / main window:** on/off toggle, mode (Noise Cancellation / Voice Isolation), strength, Voice Enhancer preset, input device picker, live meters and mic monitoring.
2. **Onboarding:** install driver and allow the microphone (macOS only) → offer to make Oto Microphone the system default → test recording. Linux skips straight to the default-mic step, or explains that PipeWire is not running.
3. **Settings:** model (Oto-1 or Oto-1 Lite), start at login, updates, driver removal (macOS).

On quit, restore the previous default input.
