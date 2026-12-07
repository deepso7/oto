// Live Oto-1 on the visitor's microphone, for the landing page hero.
//
// mic → oto-processor (public/demo/worklet.js) → speakers, with analysers on both sides of the
// processor. Turning Oto off posts `bypass`, which the worklet answers with its matched
// 1024-sample dry delay, so "on" and "off" are heard with the same 21.33 ms latency and the only
// difference is Oto. Uses the same wasm builds and trained weights as /demo (see web/README.md).

const SIMD_PROBE = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);
const MODEL = "/demo/models/oto1_lite_clean.otow";
const FFT_SIZE = 2048;

export type LiveErrorCode = "mic-denied" | "no-mic" | "unsupported" | "assets" | "sample-rate" | "worklet" | "aborted";

export interface AudioInputDevice {
  readonly deviceId: string;
  readonly label: string;
}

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
  readonly deviceId: string;
  readonly deviceLabel: string;
  readonly trackEnded: boolean;
  setOn(on: boolean): void;
  /** Switch to another microphone without restarting Oto-1. Pass `""` for the system default. */
  setDevice(deviceId?: string): Promise<void>;
  /** dB per FFT bin (0 … sampleRate / 2) of what the visitor hears: Oto's output, or the delayed raw mic. */
  spectrum(out: Float32Array<ArrayBuffer>): void;
  /** The latest `fftSize` time-domain samples of the same signal, for the header's scope. */
  waveform(out: Float32Array<ArrayBuffer>): void;
  readonly fftSize: number;
  /** Called when the worklet reports an overload or a runtime error; it has switched to bypass. */
  onFault?: (message: string) => void;
  stop(): void;
}

/**
 * List available audio input devices that have labels (browsers hide labels until microphone
 * permission has been granted for this origin).
 */
export async function listMics(): Promise<AudioInputDevice[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices
      .filter((d) => d.kind === "audioinput" && d.deviceId && d.label)
      .map((d) => ({ deviceId: d.deviceId, label: d.label }));
  } catch {
    return [];
  }
}

function micConstraints(deviceId?: string): MediaStreamConstraints {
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

function trackInfo(stream: MediaStream): { deviceId: string; label: string } {
  const track = stream.getAudioTracks()[0];
  return {
    deviceId: track?.getSettings?.().deviceId ?? "",
    label: track?.label ?? "",
  };
}

async function captureMic(deviceId: string | undefined, signal: AbortSignal): Promise<MediaStream> {
  const open = (id?: string) => {
    const p = navigator.mediaDevices.getUserMedia(micConstraints(id));
    // A mic granted after an abort is released straight away.
    p.then((s) => signal.aborted && s.getTracks().forEach((t) => t.stop())).catch(() => {});
    return p;
  };
  try {
    return await open(deviceId);
  } catch (e) {
    const name = (e as DOMException)?.name;
    // A previously chosen mic may have been unplugged; fall back to the system default if we
    // asked for a specific deviceId.
    if (deviceId && (name === "NotFoundError" || name === "OverconstrainedError") && !signal.aborted) {
      return open(undefined);
    }
    throw e;
  }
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

/**
 * Start Oto-1 on the visitor's mic. Aborting `signal` (the page navigating away) rejects with
 * code "aborted" and releases anything acquired so far, including a mic granted afterwards.
 */
export async function startLive(on: boolean, signal: AbortSignal, deviceId?: string): Promise<LiveSession> {
  if (!navigator.mediaDevices?.getUserMedia || typeof AudioWorkletNode === "undefined") {
    throw new LiveError("unsupported", "This browser can't run the live demo (no AudioWorklet or microphone access).");
  }
  const aborted = new Promise<never>((_, reject) => {
    const fire = () => reject(new LiveError("aborted", "Stopped before it started."));
    if (signal.aborted) fire();
    else signal.addEventListener("abort", fire, { once: true });
  });
  aborted.catch(() => {});
  const until = <T>(p: Promise<T>) => Promise.race([p, aborted]);

  // Assets first: a deploy missing the wasm fails here, before the visitor is asked for their mic.
  const { bytes, weights } = await until(preload());
  // The abort can land between preload settling and this line; never prompt for a mic after it.
  if (signal.aborted) throw new LiveError("aborted", "Stopped before it started.");
  let stream: MediaStream;
  // Before the context: Safari may change the hardware rate when capture starts.
  try {
    stream = await until(captureMic(deviceId, signal));
  } catch (e) {
    if (e instanceof LiveError) throw e;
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
    await until(ctx.audioWorklet.addModule("/demo/worklet.js"));
    const node = new AudioWorkletNode(ctx, "oto-processor", {
      numberOfInputs: 1,
      numberOfOutputs: 1,
      channelCount: 1,
      channelCountMode: "explicit",
      outputChannelCount: [1],
      processorOptions: { arch: 1, seed: 1, voicePreset: 0, isolating: false, weights, bytes, warmup: 300, forcedBypass: !on },
    });
    // The processor answers its first render with `ready` or `error`. Start counts only once the
    // context is running and the processor is ready; an error, a stall or an abort fails it.
    const init = new Promise<void>((resolve, reject) => {
      node.port.onmessage = (e: MessageEvent) => {
        if (e.data?.type === "ready") resolve();
        if (e.data?.type === "error") reject(new LiveError("worklet", "Oto-1 couldn't start in this browser."));
      };
    });
    let activeStream = stream;
    let activeSrc = ctx.createMediaStreamSource(activeStream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = FFT_SIZE;
    analyser.smoothingTimeConstant = 0.2;
    activeSrc.connect(node);
    node.connect(analyser);
    node.connect(ctx.destination);
    let timer = 0;
    const deadline = new Promise<never>((_, reject) => {
      timer = window.setTimeout(() => reject(new LiveError("worklet", "Oto-1 took too long to start.")), 10000);
    });
    try {
      await until(Promise.race([Promise.all([ctx.resume(), init]), deadline]));
    } finally {
      clearTimeout(timer);
    }

    const live = ctx;
    let info = trackInfo(activeStream);
    let stopped = false;
    let switchGen = 0;
    const session: LiveSession = {
      sampleRate: live.sampleRate,
      bins: analyser.frequencyBinCount,
      get deviceId() {
        return info.deviceId;
      },
      get deviceLabel() {
        return info.label;
      },
      get trackEnded() {
        return activeStream.getAudioTracks().every((t) => t.readyState !== "live");
      },
      setOn: (v) => {
        if (live.state === "suspended") void live.resume().catch(() => {});
        node.port.postMessage({ type: "bypass", value: !v });
      },
      async setDevice(nextDeviceId?: string) {
        if (stopped) throw new LiveError("aborted", "Session is stopped.");
        const gen = ++switchGen;
        let nextStream: MediaStream;
        try {
          nextStream = await navigator.mediaDevices.getUserMedia(micConstraints(nextDeviceId));
        } catch (e) {
          if (stopped || gen !== switchGen) return;
          const name = (e as DOMException)?.name;
          if (name === "NotFoundError" || name === "OverconstrainedError") throw new LiveError("no-mic", "Selected microphone is unavailable.");
          throw new LiveError("mic-denied", "Microphone access was blocked.");
        }
        if (stopped || gen !== switchGen) {
          nextStream.getTracks().forEach((t) => t.stop());
          return;
        }
        const prevSrc = activeSrc;
        const prevStream = activeStream;
        activeSrc = live.createMediaStreamSource(nextStream);
        activeStream = nextStream;
        info = trackInfo(nextStream);
        prevSrc.disconnect();
        prevStream.getTracks().forEach((t) => t.stop());
        activeSrc.connect(node);
        if (live.state === "suspended") await live.resume().catch(() => {});
      },
      spectrum: (out) => analyser.getFloatFrequencyData(out),
      waveform: (out) => analyser.getFloatTimeDomainData(out),
      fftSize: analyser.fftSize,
      stop() {
        stopped = true;
        switchGen++;
        node.port.onmessage = null;
        try {
          activeSrc.disconnect();
        } catch {}
        activeStream.getTracks().forEach((t) => t.stop());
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
