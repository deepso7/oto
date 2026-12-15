# Oto website

The Oto site ([tryo.to](https://tryo.to)), built with Blume: the landing page (`pages/index.astro`), the docs (`docs/`, served under `/docs`) and the Oto-1 browser demo (`pages/demo.astro`, served at `/demo`).

```sh
cd web
pnpm install
pnpm dev              # local dev server (syncs the demo models first)
pnpm build            # static site into dist/ (syncs the demo models first)
pnpm run doctor       # Blume config checks
pnpm exec blume validate  # broken links, missing pages
```

## Look and the landing page hero

- `theme.css` and `theme` in `blume.config.ts` set the Studio look (Manrope / DM Mono) for the landing page, `/demo` and the docs: graphite by default, silver from the header toggle. Blume's components pick it up through the `--blume-*` tokens. The spectrogram in `components/Studio.astro` stays dark in both.
- **Play sample** runs without mic permission. `lib/sample.ts` plays `public/comparison.mp3` as two synchronized mono signals: synthetic speech (FFmpeg Flite, SLT voice) with pink noise on the left, the same signal processed by Oto-1 Clean on the right, aligned before encoding. The switch crossfades between them. The sample and live mic share the spectrogram and header waveform.
- The header (`components/OtoHeader.astro`) is the site's own: a navigation bar with a scope that draws the hero's live waveform (`lib/scope.ts`) while the demo runs. Docs pages get it through the `Header` override (`components.ts`). Blume's `PageLayout` takes no overrides, so the custom pages render it at the top of the page and hide PageLayout's header (rendered without search, so there is one search dialog). On those pages it also renders its own "Skip to content" (Blume's targets `<main>`, which the header sits inside). It carries a copy of Blume's header click handlers (theme toggle, docs drawer); re-check that copy on Blume upgrades.
- The landing page hero (`pages/index.astro`) is a live spectrogram of the visitor's own mic. `lib/oto-live.ts` runs Oto-1 Lite Clean through the same `public/demo/worklet.js`, wasm and weights as `/demo`; switching Oto off posts `bypass`, so both sides have the same 21.33 ms delay. `lib/spectrogram.ts` draws it, and paints a drawn example until the visitor starts. Without the wasm or weights (see Deployment) the hero says the live demo is unavailable rather than faking it.

## Deployment (Cloudflare Workers)

[blume.config.ts](./blume.config.ts) uses Blume's `cloudflare({ site: "https://tryo.to" })` adapter (`@astrojs/cloudflare`), which builds a Cloudflare Workers bundle with static assets and `Accept: text/markdown` content negotiation for AI agents. [wrangler.jsonc](./wrangler.jsonc) sets the Worker name (`oto-web`) and compatibility date; `blume build` writes the generated deploy config into `.wrangler/deploy/` (gitignored). [pnpm-workspace.yaml](./pnpm-workspace.yaml) approves `esbuild` and `workerd` install scripts for pnpm 12.

Cloudflare Workers Builds (connected to the GitHub repo) builds and deploys on pushes to `main` (root directory `web`, build command `pnpm build`, deploy command `npx wrangler deploy`). `prebuild` (`scripts/sync-demo-models.mjs`) fetches and SHA-256-verifies both the `.otow` weights (`../MODELS.toml`) and the prebuilt `/demo/wasm/oto-{simd,scalar}.wasm` binaries (`demo-wasm.json`) from [deepso7/oto-models](https://github.com/deepso7/oto-models/releases).

`/apt` is the apt repository ([`packaging/linux/README.md`](../packaging/linux/README.md#apt-repository-httpstrytoapt)): `pages/apt/[...path].astro` renders on demand and returns `lib/apt.ts`'s response, which serves the latest release's signed index and redirects `.deb` downloads to GitHub Releases. Its public key is the static `public/apt/oto.gpg`. It's an `.astro` page rather than an endpoint because Blume only mounts `.astro` files from `pages/`. `tests/apt.test.mjs` covers the routes.

For a manual local deploy (after building WASM and running `pnpm build`):

```sh
cd web && pnpm dlx wrangler deploy
```

## Oto-1 browser demo (`/demo`)

`/demo` runs Oto-1 (`crates/oto-wasm`) inside an `AudioWorkletProcessor`. It doesn't need a bundler, `wasm-bindgen`, `SharedArrayBuffer` or COOP/COEP headers.

Layout:

- `pages/demo.astro`: the page (controls, stats, log) inside the site chrome. It loads `/demo/main.js`.
- `public/demo/`: the browser runtime, served as-is: `main.js`, `worklet.js`, `bench-core.js`, `bench-worker.js`. Every URL in `main.js` is absolute (`/demo/...`), because the page is served at `/demo` with no trailing slash. `public/demo/package.json` marks these files as CommonJS for Node (`web/package.json` is `"type": "module"`), so `bench-core.js` can still be `require`d by `scripts/bench-node.mjs` and `tools/train/tests/test_rust_parity.py`.
- `public/demo/wasm/oto-{simd,scalar}.wasm` (gitignored): fetched and SHA-256-verified from `demo-wasm.json` during `pnpm dev` / `pnpm build`. To test locally built binaries from `crates/oto-wasm/build-wasm.sh` without replacing them, run with `OTO_LOCAL_WASM=1`.
- `public/demo/models/oto1_*.otow` (gitignored): synced by `scripts/sync-demo-models.mjs`, which runs before `pnpm dev` and `pnpm build` (or directly: `pnpm sync-models`). It reads `../MODELS.toml`, copies verified local weights from `crates/oto-dsp/models/` when present, or downloads and SHA-256-verifies them directly from [deepso7/oto-models](https://github.com/deepso7/oto-models/releases).
- `scripts/bench-node.mjs` and `tests/worklet.test.mjs`: Node-only tools, kept out of `public/` so they never ship in `dist/`.

```sh
OTO_WASM_TOOLCHAIN=stable crates/oto-wasm/build-wasm.sh   # from the repo root; → web/public/demo/wasm/oto-{simd,scalar}.wasm
OTO_LOCAL_WASM=1 pnpm dev                                 # in web/; keeps your local wasm build, then open /demo on the dev server
pnpm bench 5                                              # in web/; V8 timing + parity without a browser
node web/scripts/bench-node.mjs 5 --weights crates/oto-dsp/models/oto1_clean.otow --label oto1-clean --build simd   # from the repo root; time any .otow
pnpm test                                                 # in web/; worklet hop-ring & overload unit tests
```

`OTO_WASM_TOOLCHAIN` is only needed if the pinned toolchain lacks the `wasm32-unknown-unknown` target.

Models (the **Model** menu):

- **Random weights, Candidate A / B**: seeded random benchmark models built inside the wasm. They time the real kernels but don't denoise.
- **Oto-1 Clean / Isolate (trained)**: the shipped weights, fetched from `/demo/models/` (synced from `crates/oto-dsp/models/`, see above). If the fetch fails, the log says what it tried, and you can pick the file with the file picker instead. The wasm binaries never embed weights (`oto-dsp` only compiles them into native builds).
- **.otow file**: any file you pick (picking one selects this entry).

**Voice Enhancer** (`Off`, `Natural`, `Warm`, `Broadcast`): the `oto-dsp` presence-gated `VoiceEnhancer` (EQ, auto-gain and compression, with the model's target presence gating the loudness tracker), then a −1 dBFS limiter. It runs inside `oto_process_hop` on the model output, so it adds no latency. It switches live without clicks: a 20 ms crossfade to and from Off, and a 50 ms glide between presets. `Off` (the default) skips both stages, so the output is the raw model's, bit for bit.

Runtime files:

- **`public/demo/main.js`** (main thread):
  - Probes for SIMD with `WebAssembly.validate` and picks `oto-simd.wasm` or `oto-scalar.wasm`.
  - Compiles the build and passes the `WebAssembly.Module` through `processorOptions`, with the raw bytes alongside (cloned, not transferred). The worklet uses the bytes if the Module can't be cloned or won't instantiate there.
  - Benchmarks the build, and runs it live on the mic.
- **`public/demo/worklet.js`** (the processor):
  - Instantiates the wasm synchronously and loads either a `.otow` file or random weights.
  - Voice Enhancer: `processorOptions.voicePreset` (0–3 or a preset name) applies before the warm-up. `port.postMessage({ type: "voicePreset", preset })` switches presets live (from the next hop on), and the processor answers `{ type: "voicePreset", preset }` with the code in effect. The `ready` and `stats` messages report it too.
  - Runs 300 warm-up hops in the constructor so V8 tiers the code up to TurboFan.
  - Collects render quanta in a ring and runs one 512-sample hop as soon as 512 samples are in (every 4th quantum at the usual 128 samples; other quantum sizes work too, with the same timing).
  - Keeps a matched 1024-sample dry delay for bypass.
  - Overload monitor: if more than 2% of hops in a second take over 2 ms, it switches to bypass.
  - Supports only 48 kHz. At any other context rate it stays in matched-delay bypass and reports why (the demo doesn't resample).
- **`public/demo/bench-worker.js`, `public/demo/bench-core.js`**: timing in a Worker. "Racing" runs hops back to back. "Paced" runs one hop per 10.67 ms of wall time. The selected Voice Enhancer preset is timed along with the model.
- **`scripts/bench-node.mjs`**: the same timing in Node, plus a parity check against the native reference vectors. `--weights <path.otow>` times a trained or custom-width model instead of the random A/B models (no parity check), `--label <name>` names the row, and `--build simd|scalar|both` picks the builds (default both).
- **`tests/worklet.test.mjs`**: zero-dependency Node tests (`pnpm test`) exercising boundary-crossing render quanta, 1024-sample delay, mid-hop `unoverload` recovery + 2-hop refill, non-48 kHz bypass, module→bytes fallback, zero-alloc percentiles, and `voicePreset` handling (`processorOptions`, live switching at the hop boundary, names and unknown codes, old binaries without the exports, init failure).

Caveats:

- The live `AudioWorklet` path needs no `SharedArrayBuffer` and no COOP/COEP headers, so any static server works.
- `performance.now()` is coarse without cross-origin isolation. The racing mean comes from total wall time, so it stays exact. For high-resolution (5–20 µs) per-hop timings in the Worker benchmark, serve the page with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.
- Inside the worklet only `Date.now()` exists on Chromium and WebKit, so live per-hop timings are in 1 ms steps (shown as `Date.now (1 ms steps)` in the stats line). A hop still counts as slow only when the reading is over 2 ms: with a 1 ms clock, a hop that really takes t ms in [2, 3) reads 3 with probability t − 2, so the overload trip point stays near 2 ms.
- Real added latency in a browser is the 21.33 ms chain delay plus the context and device latency, which the live view prints.
