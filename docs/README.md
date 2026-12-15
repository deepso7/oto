# Oto docs

| Doc | What it covers | Changes |
|---|---|---|
| [Product](product.md) | What Oto does, who it is for, the targets we hold it to | Rarely |
| [Architecture](architecture.md) | Process and thread layout, the virtual microphone on each OS (macOS Core Audio HAL, Linux PipeWire), the signal chain, the UI | When the design changes |
| [Models](models.md) | The noise-suppression models we evaluated and why | When research changes |
| [Roadmap](roadmap.md) | Phases, risks and settled decisions | Each phase |
| [Status](status.md) | What exists in the code today, per platform, with measurements | Every merged change that alters behaviour |
| [Research sources](research.md) | Links, and what the research could not verify | Rarely |

## Plans

A plan describes one piece of work before it is built. Plans live in [`plans/`](plans/), are numbered in the order they were written, and are never renumbered.

| # | Plan | Status |
|---|---|---|
| 0001 | [DeepFilterNet3 as the default model](plans/0001-deepfilternet3-default.md) | Implemented, then superseded: Oto-1 replaced every third-party model in [#38](https://github.com/deepso7/oto/pull/38) |
| 0002 | [End-to-end roadmap: evaluation, Linux, Voice Isolation, our own model](plans/0002-e2e-roadmap.md) | Accepted (Phase 1 Track A in progress) |
| 0003 | [End-to-end app and driver update flow](plans/0003-app-updates.md) | Implemented (pending release key & live E2E) |
| 0004 | [Oto-1: custom 48 kHz pure-Rust & WASM model (Clean & Isolate)](plans/0004-oto-v1-model-and-wasm.md) | Proposed; Oto-1 and Oto-1 Lite ship in current releases (see [Status](status.md)) |
| 0005 | [Linux support: PipeWire virtual microphone, desktop app, updater and packaging](plans/0005-linux-support.md) | Proposed (council-reviewed) |
| 0006 | [Linux wave 2: aarch64 builds, distro channels and Flatpak](plans/0006-linux-wave-2.md) | In progress (aarch64 shipped in v0.0.14; apt repository live from the next release) |

Linux packaging and install notes are in [`packaging/linux/README.md`](../packaging/linux/README.md); macOS release steps in [`packaging/macos/README.md`](../packaging/macos/README.md).

Model provenance (sources, hashes, licences, what may ship) is machine-readable in [`MODELS.toml`](../MODELS.toml). Training and evaluation datasets are classified in the [training-data audit](training-data-audit.md); the evaluation harness is in [`tools/eval/`](../tools/eval/README.md).

Each plan starts with a status line: **Proposed** (written, not agreed), **Accepted** (agreed, not started), **In progress**, **Done** or **Dropped**. When a plan is done, its outcome moves into [Status](status.md) and, if it changed the design, into [Architecture](architecture.md) or [Models](models.md). The plan file stays as the record of why.

To add one, copy the headings of the latest plan: Goal, Background, Decisions, Work, Done when, Risks, Out of scope.
