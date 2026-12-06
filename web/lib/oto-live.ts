// Live Oto-1 on the visitor's microphone, for the landing page hero.
//
// mic → oto-processor (public/demo/worklet.js) → speakers, with analysers on both sides of the
// processor. Turning Oto off posts `bypass`, which the worklet answers with its matched
// 1024-sample dry delay, so "on" and "off" are heard with the same 21.33 ms latency and the only
// difference is Oto. Uses the same wasm builds and trained weights as /demo (see web/README.md).

const SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
const MODEL = "/demo/models/oto1_lite_clean.otow";
const FFT_SIZE = 2048;

export type LiveErrorCode = "mic-denied" | "no-mic" | "unsupported" | "assets" | "sample-rate" | "worklet";

export class LiveError extends Error {
  constructor(
    readonly code: LiveErrorCode,
    message: string,
  ) {
    super(message);
  }
}

export interface LiveSession {
  readonly sampleRate: number;
  readonly bins: number;
  setOn(on: boolean): void;
  /** dB per FFT bin (0 … sampleRate / 2) of what the visitor hears: Oto's output, or the delayed raw mic. */
  spectrum(out: Float32Array<ArrayBuffer>): void;
  /** Called when the worklet reports an overload or a runtime error; it has switched to bypass. */
  onFault?: (message: string) => void;
  stop(): void;
}

async function fetchBytes(url: string, check?: (b: ArrayBuffer) => boolean): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new LiveError("assets", `${url}: HTTP ${r.status}`);
  const b = await r.arrayBuffer();
  if (check && !check(b)) throw new LiveError("assets", `${url}: unexpected content`);
  return b;
}

const isOtow = (b: ArrayBuffer) => b.byteLength > 4 && String.fromCharCode(...new Uint8Array(b, 0, 4)) === "OTOW";
const isWasm = (b: ArrayBuffer) => b.byteLength > 4 && new Uint8Array(b, 0, 4).join() === "0,97,115,109";

let assets: Promise<{ bytes: ArrayBuffer; weights: ArrayBuffer }> | null = null;
/** Start downloading the wasm and weights early (on hover or focus of the start button). */
export function preload() {
  if (!assets) {
    const build = WebAssembly.validate(SIMD_PROBE) ? "simd" : "scalar";
    assets = Promise.all([fetchBytes(`/demo/wasm/oto-${build}.wasm`, isWasm), fetchBytes(MODEL, isOtow)]).then(([bytes, weights]) => ({
      bytes,
      weights,
    }));
    assets.catch(() => (assets = null));
  }
  return assets;
}

export async function startLive(on: boolean): Promise<LiveSession> {
  if (!navigator.mediaDevices?.getUserMedia || typeof AudioWorkletNode === "undefined") {
    throw new LiveError("unsupported", "This browser can't run the live demo (no AudioWorklet or microphone access).");
  }
  // Assets first: a deploy missing the wasm fails here, before the visitor is asked for their mic.
  const { bytes, weights } = await preload();
  let stream: MediaStream;
  try {
    // Before the context: Safari may change the hardware rate when capture starts.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
    });
  } catch (e) {
    const name = (e as DOMException)?.name;
    if (name === "NotFoundError" || name === "OverconstrainedError") throw new LiveError("no-mic", "No microphone found.");
    throw new LiveError("mic-denied", "Microphone access was blocked.");
  }
  let ctx: AudioContext | null = null;
  try {
    ctx = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
    if (ctx.sampleRate !== 48000) {
      throw new LiveError("sample-rate", `Your browser opened audio at ${ctx.sampleRate} Hz; the browser demo needs 48 kHz.`);
    }
    await ctx.audioWorklet.addModule("/demo/worklet.js");
    const node = new AudioWorkletNode(ctx, "oto-processor", {
      processorOptions: { arch: 1, seed: 1, voicePreset: 0, isolating: false, weights, bytes, warmup: 300, forcedBypass: !on },
    });
    // The processor answers its first render with `ready` or `error`; wait for it so a failed
    // init is reported as a start failure instead of a stuck bypass.
    const init = new Promise<{ type: string }>((resolve) => {
      node.port.onmessage = (e: MessageEvent) => {
        if (e.data?.type === "ready" || e.data?.type === "error") resolve(e.data);
      };
    });
    const src = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    analyser.smoothingTimeConstant = 0.2;
    src.connect(node).connect(analyser).connect(ctx.destination);
    await ctx.resume();
    const first = await Promise.race([init, new Promise<null>((r) => setTimeout(() => r(null), 10000))]);
    if (first?.type !== "ready") throw new LiveError("worklet", "Oto-1 couldn't start in this browser.");

    const live = ctx;
    const session: LiveSession = {
      sampleRate: live.sampleRate,
      bins: analyser.frequencyBinCount,
      setOn: (v) => node.port.postMessage({ type: "bypass", value: !v }),
      spectrum: (out) => analyser.getFloatFrequencyData(out),
      stop() {
        node.port.onmessage = null;
        stream.getTracks().forEach((t) => t.stop());
        void live.close().catch(() => {});
      },
    };
    node.port.onmessage = (e: MessageEvent) => {
      const d = e.data;
      if (d?.type === "overload") session.onFault?.("This device is too slow for live Oto-1 in the browser, so it switched to bypass.");
      if (d?.type === "error") session.onFault?.(d.code === "sampleRate" ? d.message : "Oto-1 hit an error and switched to bypass.");
    };
    return session;
  } catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    void ctx?.close().catch(() => {});
    throw e instanceof LiveError ? e : new LiveError("worklet", "Oto-1 couldn't start in this browser.");
  }
}
