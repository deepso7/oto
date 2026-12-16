// Oto-1 browser demo: picks the SIMD or scalar build, benchmarks it (Worker + OfflineAudioContext)
// and runs it live on the microphone through worklet.js.

// Smallest module using a v128 instruction (wasm-feature-detect's SIMD probe).
const SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
const HOP_MS = (512 / 48000) * 1000;
const PRESET_NAMES = ["Off", "Natural", "Warm", "Broadcast"];
// Trained weights: web/scripts/sync-demo-models.mjs (predev/prebuild) copies them from
// crates/oto-dsp/models/ into the gitignored web/public/demo/models/, so they are never duplicated in git.
// Every URL is absolute: the page is served at /demo (no trailing slash), where relative URLs would
// resolve against / instead of /demo/.
const BASE = "/demo";
const TRAINED = {
  oto1_clean: "Oto-1 Clean",
  oto1_isolate: "Oto-1 Isolate",
  oto1_lite_clean: "Oto-1 Lite Clean",
  oto1_lite_isolate: "Oto-1 Lite Isolate",
};

const $ = (id) => document.getElementById(id);
function log(...a) {
  const out = $("log");
  if (!out) return;
  out.textContent += a.map((x) => (typeof x === "string" ? x : JSON.stringify(x, null, 1))).join(" ") + "\n";
  out.scrollTop = out.scrollHeight;
}
const f = (x) => x.toFixed(3);

function simdSupported() {
  return WebAssembly.validate(SIMD_PROBE);
}

function buildName() {
  const want = $("build").value;
  if (want === "auto") return simdSupported() ? "simd" : "scalar";
  return want;
}

const cache = {};
async function loadWasm(name) {
  if (!cache[name]) {
    const bytes = await (await fetch(`${BASE}/wasm/oto-${name}.wasm`)).arrayBuffer();
    cache[name] = { bytes, module: await WebAssembly.compile(bytes) };
  }
  return cache[name];
}

const trainedCache = {};
async function fetchTrained(id) {
  if (trainedCache[id]) return trainedCache[id];
  const gen = pageGen;
  const url = `${BASE}/models/${id}.otow`;
  const fail = (reason) => {
    throw new Error(
      `${TRAINED[id]} weights not found (${url}: ${reason}). Run \`pnpm sync-models\` in web/ ` +
        `(pnpm dev and pnpm build do it for you), or pick crates/oto-dsp/models/${id}.otow with the file picker.`,
    );
  };
  let r;
  try {
    r = await fetch(url);
  } catch (e) {
    fail(e.message || e);
  }
  if (!r.ok) fail(`HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  // A server that answers unknown paths with an HTML page would otherwise surface as a parse error.
  const m = new Uint8Array(buf, 0, Math.min(4, buf.byteLength));
  if (String.fromCharCode(...m) !== "OTOW") fail("not a .otow file");
  if (gen === pageGen) log(`   ${TRAINED[id]} weights: ${url} (${(buf.byteLength / 1024).toFixed(0)} KiB)`);
  return (trainedCache[id] = buf);
}

// Snapshot the UI's model selection once before any async fetch so changing the dropdown while
// weights download can never pair one model's weights with another model's label or isolating flag.
function snapshotModel() {
  const model = $("model").value;
  const file = model === "file" ? $("weights").files[0] || null : null;
  let label;
  if (model in TRAINED) label = TRAINED[model];
  else if (model === "file") label = `.otow file ${file ? file.name : "(none)"}`;
  else label = `random Candidate ${model === "random-2" ? "B" : "A"}`;
  return {
    model,
    file,
    label,
    opts: {
      arch: model === "random-2" ? 2 : 1,
      seed: 1,
      voicePreset: voicePreset(),
      isolating: model === "oto1_isolate" || model === "oto1_lite_isolate",
    },
  };
}

// The weights for a snapshotted model selection: an ArrayBuffer, or null for random weights.
async function weights(snap) {
  if (snap.model in TRAINED) return fetchTrained(snap.model);
  if (snap.model === "file") {
    if (!snap.file) throw new Error("Model is set to .otow file but no file is picked");
    return snap.file.arrayBuffer();
  }
  return null;
}

function voicePreset() {
  return Number($("voice").value);
}

function fmt(name, s) {
  return `${name}: mean ${f(s.mean)} ms, p50 ${f(s.p50)}, p95 ${f(s.p95)}, p99 ${f(s.p99)}, max ${f(s.max)} (n=${s.n})`;
}

let pageGen = 0;
const activeWorkers = new Set();

async function benchWorker() {
  const gen = pageGen;
  const name = buildName();
  const snap = snapshotModel();
  const pacedSeconds = Number($("paced").value);
  const { bytes } = await loadWasm(name);
  if (gen !== pageGen) return;
  const w = await weights(snap);
  if (gen !== pageGen) return;
  log(`\n== Worker kernel benchmark (not AudioWorklet): ${name} build, ${snap.label}, Voice Enhancer ${PRESET_NAMES[snap.opts.voicePreset]}, ${pacedSeconds} s paced`);
  log(`   hop = 512 samples = ${f(HOP_MS)} ms; quantum ceiling 2.667 ms; Worker kernel reference: racing mean <= 0.5 ms, paced p99 <= 2.0 ms`);
  log(`   performance.now() resolution here is coarsened unless cross-origin isolated (Chrome ~0.1 ms, Firefox 1 ms); racing mean uses total wall time`);
  const worker = new Worker(`${BASE}/bench-worker.js`);
  let cancel;
  const stop = () => {
    activeWorkers.delete(stop);
    worker.onmessage = null;
    worker.terminate();
    if (cancel) cancel();
  };
  activeWorkers.add(stop);
  try {
    const result = await new Promise((resolve, reject) => {
      cancel = () => resolve(null);
      worker.onmessage = (e) => {
        if (gen !== pageGen) return stop();
        if (e.data.type === "progress") log("   " + fmt("racing", e.data.r) + " ... pacing");
        if (e.data.type === "result") resolve(e.data.result);
        if (e.data.type === "error") reject(new Error(e.data.message));
      };
      worker.postMessage({ bytes, weights: w, ...snap.opts, racingHops: 3000, pacedSeconds });
    });
    if (!result || gen !== pageGen) return;
    const r = result;
    log(`   simd=${r.simd} params=${r.params} MAC/hop=${r.macs} (${f((r.macs / HOP_MS) / 1e3)} GMAC/s needed); warm-up ${r.warmup.hops} hops in ${f(r.warmup.ms)} ms`);
    log("   " + fmt("kernel racing", r.racing));
    log("   " + fmt("kernel paced ", r.paced));
    log(`   kernel timings (Worker): racing mean ${r.racing.mean <= 0.5 ? "PASS" : "FAIL"}, paced p99 ${r.paced.p99 <= 2.0 ? "PASS" : "FAIL"} (run Live Mic for the AudioWorklet render-thread gate)`);
  } finally {
    stop();
  }
}

// Runs the real worklet (same processor as live) in an OfflineAudioContext: per-hop cost including
// the JS ring buffer and render-quantum plumbing.
async function benchOffline() {
  const gen = pageGen;
  const name = buildName();
  const snap = snapshotModel();
  const transfer = $("transfer").value;
  const wasm = await loadWasm(name);
  if (gen !== pageGen) return;
  const seconds = 20;
  const ctx = new OfflineAudioContext(1, 48000 * seconds, 48000);
  await ctx.audioWorklet.addModule(`${BASE}/worklet.js`);
  if (gen !== pageGen) return;
  const w = await weights(snap);
  if (gen !== pageGen) return;
  const buf = ctx.createBuffer(1, 48000 * seconds, 48000);
  const d = buf.getChannelData(0);
  for (let i = 0; i < d.length; i++) d[i] = 0.1 * (Math.random() - 0.5) + 0.2 * Math.sin((2 * Math.PI * 220 * i) / 48000);
  const src = ctx.createBufferSource();
  src.buffer = buf;
  const node = makeNode(ctx, wasm, snap, w, transfer, { disableOverload: true });
  const ready = new Promise((res) => (node.port.onmessage = (e) => { if (e.data.type === "ready" || e.data.type === "error") res(e.data); }));
  src.connect(node).connect(ctx.destination);
  src.start();
  const t0 = performance.now();
  const rendered = await ctx.startRendering();
  const ms = performance.now() - t0;
  const r = await ready;
  if (gen !== pageGen) return;
  if (r.type === "error") return log("worklet error: " + r.message);
  const hops = (48000 * seconds) / 512;
  log(`\n== OfflineAudioContext throughput (unpaced) through worklet.js: ${name} build, ${snap.label}, Voice Enhancer ${PRESET_NAMES[r.voicePreset]}`);
  log(`   ${seconds} s of audio in ${f(ms)} ms (incl. ${r.warmup} warm-up hops = ${f(r.warmupMs)} ms): ${f((ms - r.warmupMs) / hops)} ms per hop all-in, ${f((48000 * seconds) / 48 / (ms - r.warmupMs))}x realtime`);
  let e = 0;
  for (const v of rendered.getChannelData(0)) e += v * v;
  log(`   output energy ${e.toExponential(3)} (non-zero = model ran)`);
}

function makeNode(ctx, wasm, snap, w, prefer, extra = {}) {
  const base = { ...snap.opts, weights: w, warmup: 300, ...extra };
  const nodeOpts = {
    numberOfInputs: 1,
    numberOfOutputs: 1,
    channelCount: 1,
    channelCountMode: "explicit",
    outputChannelCount: [1],
  };
  if (prefer === "module") {
    try {
      // bytes ride along (structured-cloned, not transferred, so the cached buffer stays usable): the
      // worklet falls back to them if the Module arrives but won't instantiate in its scope.
      return new AudioWorkletNode(ctx, "oto-processor", { ...nodeOpts, processorOptions: { ...base, module: wasm.module, bytes: wasm.bytes } });
    } catch (e) {
      log(`   Module not cloneable into the worklet (${e.name}); falling back to bytes`);
    }
  }
  return new AudioWorkletNode(ctx, "oto-processor", { ...nodeOpts, processorOptions: { ...base, bytes: wasm.bytes } });
}

let live = null;
let pending = null;
let liveGen = 0;
let micSwitchGen = 0;
let micRefreshGen = 0;

function micConstraints(deviceId) {
  return {
    audio: {
      ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: 1,
    },
  };
}

async function openMic(deviceId) {
  try {
    return await navigator.mediaDevices.getUserMedia(micConstraints(deviceId));
  } catch (e) {
    if (deviceId && (e?.name === "NotFoundError" || e?.name === "OverconstrainedError")) {
      log("live: selected microphone not found, falling back to system default");
      return navigator.mediaDevices.getUserMedia(micConstraints(""));
    }
    throw e;
  }
}

const UNAVAILABLE_MIC = "__unavailable__";

async function refreshMics(selectedId) {
  const sel = $("mic");
  if (!sel || !navigator.mediaDevices?.enumerateDevices) return;
  const gen = pageGen;
  const rGen = ++micRefreshGen;
  let devices;
  try {
    devices = await navigator.mediaDevices.enumerateDevices();
  } catch {
    return;
  }
  if (gen !== pageGen || rGen !== micRefreshGen) return;
  const prev = selectedId !== undefined ? selectedId : sel.value === UNAVAILABLE_MIC ? "" : sel.value;
  const mics = devices.filter((d) => d.kind === "audioinput" && d.deviceId && d.label);
  sel.textContent = "";
  const def = document.createElement("option");
  def.value = "";
  def.textContent = "System default";
  sel.append(def);
  for (const m of mics) {
    const opt = document.createElement("option");
    opt.value = m.deviceId;
    opt.textContent = m.label;
    sel.append(opt);
  }
  const activeTrack = live?.stream?.getAudioTracks()[0];
  const activeId = activeTrack?.getSettings?.().deviceId || "";
  const activeLabel = activeTrack?.label || "";
  const activeLive = !activeTrack || activeTrack.readyState === "live";
  const activePresent =
    !activeTrack ||
    (activeLive &&
      (activeId
        ? mics.some((m) => m.deviceId === activeId)
        : Boolean(activeLabel && mics.some((m) => m.label === activeLabel))));
  if (!activePresent) {
    // Active mic was unplugged or its track ended while live: show it as unavailable so remaining
    // mics (including a reconnected mic or System default) stay selectable.
    const gone = document.createElement("option");
    gone.value = UNAVAILABLE_MIC;
    gone.disabled = true;
    gone.selected = true;
    gone.textContent = `${activeLabel || "Previous microphone"} (${activeLive ? "unavailable" : "disconnected"})`;
    sel.prepend(gone);
    return;
  }
  sel.value = prev && mics.some((m) => m.deviceId === prev) ? prev : "";
}

async function switchLiveMic() {
  micRefreshGen++;
  if (!live) return;
  const cur = live;
  const switchGen = ++micSwitchGen;
  const wanted = $("mic")?.value || "";
  if (wanted === UNAVAILABLE_MIC) return;
  let nextStream;
  try {
    nextStream = await navigator.mediaDevices.getUserMedia(micConstraints(wanted));
  } catch (e) {
    if (live === cur && switchGen === micSwitchGen) {
      log("error: couldn't switch microphone: " + (e && e.message ? e.message : e));
      void refreshMics(cur.wantedMic);
    }
    return;
  }
  if (live !== cur || switchGen !== micSwitchGen) {
    nextStream.getTracks().forEach((t) => t.stop());
    return;
  }
  const nextSrc = cur.ctx.createMediaStreamSource(nextStream);
  try {
    cur.src.disconnect();
  } catch {}
  cur.stream.getTracks().forEach((t) => t.stop());
  cur.src = nextSrc;
  cur.stream = nextStream;
  cur.wantedMic = wanted;
  cur.src.connect(cur.node);
  if (cur.ctx.state === "suspended") await cur.ctx.resume().catch(() => {});
  if (live !== cur || switchGen !== micSwitchGen) return;
  const track = nextStream.getAudioTracks()[0];
  log(`live: switched microphone to ${track?.label || "System default"}`);
  void refreshMics(cur.wantedMic);
}

function cleanupSession(s) {
  if (!s) return;
  if (s.cancel) {
    const cancel = s.cancel;
    s.cancel = null;
    cancel();
  }
  if (s.src) {
    try {
      s.src.disconnect();
    } catch {}
    s.src = null;
  }
  if (s.node) {
    s.node.port.onmessage = null;
    s.node = null;
  }
  if (s.stream) {
    s.stream.getTracks().forEach((t) => t.stop());
    s.stream = null;
  }
  if (s.ctx) {
    const c = s.ctx;
    s.ctx = null;
    c.close().catch(() => {});
  }
}

function statsText(d, gate) {
  return `AudioWorklet paced: hops ${d.hops}, slow ${d.slow}, mean ${f(d.meanMs)} ms, p50 ${f(d.p50Ms)}, p95 ${f(d.p95Ms)}, p99 ${f(d.p99Ms)}, max(1 s) ${f(d.maxMs)} ms [${d.timer}] | gate(p99<=2.0 ms): ${gate} | p_target ${d.pTarget.toFixed(2)}, ${d.bypass ? "BYPASS" : "model on"}, voice ${PRESET_NAMES[d.voicePreset]}`;
}

async function startLive() {
  if (live || pending) return;
  const gen = ++liveGen;
  const session = { gen, stream: null, ctx: null, node: null, src: null, cancel: null };
  pending = session;
  // Fill the stats line now, in the click, so the first worklet report doesn't push the log down.
  const stats = $("stats");
  if (stats) stats.textContent = statsText({ hops: 0, slow: 0, meanMs: 0, p50Ms: 0, p95Ms: 0, p99Ms: 0, maxMs: 0, timer: "Date.now (1 ms steps)", pTarget: 0, bypass: $("bypass").checked, voicePreset: voicePreset() }, "N/A");
  try {
    const name = buildName();
    const snap = snapshotModel();
    const transfer = $("transfer").value;
    const wantedMic = $("mic")?.value === UNAVAILABLE_MIC ? "" : $("mic")?.value || "";
    const wasm = await loadWasm(name);
    if (gen !== liveGen) return;
    // getUserMedia before the context: Safari may change the hardware rate when capture starts.
    session.stream = await openMic(wantedMic);
    if (gen !== liveGen) return;
    const track = session.stream.getAudioTracks()[0];
    void refreshMics();
    session.ctx = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
    const rateBypass = session.ctx.sampleRate !== 48000;
    if (rateBypass) log(`!! context runs at ${session.ctx.sampleRate} Hz, not 48000: Oto-1 cannot run (resampling is not implemented in the demo; Isolate outputs silence unless Bypass is checked)`);
    await session.ctx.audioWorklet.addModule(`${BASE}/worklet.js`);
    if (gen !== liveGen) return;
    const w = await weights(snap);
    if (gen !== liveGen) return;
    const preset0 = voicePreset();
    const node = makeNode(session.ctx, wasm, snap, w, transfer, { forcedBypass: $("bypass").checked, voicePreset: preset0 });
    session.node = node;
    let initReady = false;
    let initError = false;
    node.port.onmessage = (e) => {
      if (gen !== liveGen) return;
      const d = e.data;
      if (d.type === "ready") {
        initReady = true;
        log(`live: ${name} build ready, ${snap.label}${d.isolating ? " (Isolate: fails closed to silence on overload/error; explicit bypass passes dry audio)" : ""}, simd=${d.simd}, ${d.params} params, Voice Enhancer ${PRESET_NAMES[d.voicePreset]}, warm-up ${d.warmup} hops in ${f(d.warmupMs)} ms, chain delay ${d.latencySamples} samples (21.33 ms) + context/device latency`);
      }
      if (d.type === "error") {
        initError = true;
        log(d.code === "sampleRate" ? "live: Oto-1 bypassed: " + d.message : "live: worklet error, bypassing: " + d.message);
      }
      if (d.type === "voicePreset") log(`live: Voice Enhancer ${PRESET_NAMES[d.preset]}`);
      if (d.type === "overload") log(`live: OVERLOAD (${d.slow}/${d.hops} hops > ${d.slowMs} ms${d.coarseTimer ? " on the 1 ms Date.now() clock" : ""} in the last second) -> bypass`);
      if (d.type === "stats") {
        const gate = rateBypass ? "N/A (rate)" : initError || d.overloaded || (d.hops > 0 && d.p99Ms > 2.0) ? "FAIL" : (!initReady || d.hops === 0 ? "N/A" : "PASS");
        const stats = $("stats");
        if (stats) stats.textContent = statsText(d, gate);
      }
    };
    const src = session.ctx.createMediaStreamSource(session.stream);
    session.src = src;
    src.connect(node).connect(session.ctx.destination);
    // The context may have been created suspended (no user activation left after the awaits above).
    // Race resume() against both stopLive() and a timeout: a broken audio daemon can leave it pending forever.
    let timer = null;
    try {
      const resumeP = session.ctx.resume();
      resumeP.catch(() => {});
      await Promise.race([
        resumeP,
        new Promise((res) => { session.cancel = res; }),
        new Promise((_, rej) => { timer = setTimeout(() => rej(new Error("AudioContext.resume() timed out (no audio output device?)")), 5000); }),
      ]);
    } finally {
      clearTimeout(timer);
      session.cancel = null;
    }
    if (gen !== liveGen) return;
    // Re-sync bypass and preset in case either control changed while resume() was pending.
    // Never OR rateBypass into bypass: an unsupported sampleRate is an automatic failure, so
    // isolating models must stay silenced unless the user explicitly checks Bypass.
    node.port.postMessage({ type: "bypass", value: $("bypass").checked });
    if (voicePreset() !== preset0) node.port.postMessage({ type: "voicePreset", preset: voicePreset() });
    log(`live: mic "${track?.label || "System default"}", baseLatency ${f(session.ctx.baseLatency * 1000)} ms, outputLatency ${f((session.ctx.outputLatency || 0) * 1000)} ms, state ${session.ctx.state}`);
    live = { ctx: session.ctx, stream: session.stream, node, src, wantedMic };
    session.stream = null;
    session.ctx = null;
    session.node = null;
    session.src = null;
    const currentMic = $("mic")?.value === UNAVAILABLE_MIC ? "" : $("mic")?.value || "";
    if (currentMic !== wantedMic) void switchLiveMic();
  } catch (e) {
    if (gen === liveGen) log("error: " + (e && e.message ? e.message : e));
  } finally {
    if (pending === session) pending = null;
    cleanupSession(session);
  }
}

async function stopLive(silent = false) {
  const stopGen = ++liveGen;
  micSwitchGen++;
  const gen = pageGen;
  const pend = pending;
  pending = null;
  cleanupSession(pend);
  const cur = live;
  live = null;
  const stats = $("stats");
  if (stats) stats.textContent = "";
  if (cur) {
    cur.node.port.onmessage = null;
    try {
      cur.src.disconnect();
    } catch {}
    cur.stream.getTracks().forEach((t) => t.stop());
    if (!silent) void refreshMics();
    try {
      await cur.ctx.close();
    } catch (e) {
      if (!silent && stopGen === liveGen && gen === pageGen) log("error: " + (e && e.message ? e.message : e));
    }
  }
}

const guard = (fn) => () => {
  const gen = pageGen;
  fn().catch((e) => {
    if (gen === pageGen) log("error: " + (e && e.message ? e.message : e));
  });
};

const onDeviceChange = () => void refreshMics();

function teardownPage() {
  pageGen++;
  navigator.mediaDevices?.removeEventListener("devicechange", onDeviceChange);
  for (const stop of [...activeWorkers]) stop();
  void stopLive(true);
}

function bindUI() {
  const liveBtn = $("live");
  if (!liveBtn || liveBtn.dataset.otoBound) return;
  liveBtn.dataset.otoBound = "1";
  $("bench").onclick = guard(benchWorker);
  $("offline").onclick = guard(benchOffline);
  liveBtn.onclick = guard(startLive);
  $("stop").onclick = guard(stopLive);
  $("bypass").onchange = (e) => live && live.node.port.postMessage({ type: "bypass", value: e.target.checked });
  $("voice").onchange = () => live && live.node.port.postMessage({ type: "voicePreset", preset: voicePreset() });
  $("mic").onchange = guard(switchLiveMic);
  // Picking a file means using it.
  $("weights").onchange = () => {
    if ($("weights").files[0]) $("model").value = "file";
  };
  navigator.mediaDevices?.addEventListener("devicechange", onDeviceChange);
  void refreshMics();
  log(`WebAssembly SIMD: ${simdSupported() ? "yes" : "no"}; auto build = ${simdSupported() ? "simd" : "scalar"}; UA ${navigator.userAgent}`);
}

document.addEventListener("astro:before-swap", teardownPage);
window.addEventListener("pagehide", teardownPage);
window.addEventListener("pageshow", (e) => {
  if (e.persisted && $("live")) {
    navigator.mediaDevices?.addEventListener("devicechange", onDeviceChange);
    void refreshMics();
  }
});
document.addEventListener("astro:page-load", bindUI);
bindUI();
