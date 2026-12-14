import type { LiveSession } from "./oto-live.ts";

// Both channels share one clock: left = noisy synthetic speech, right = the
// same clip through Oto-1 Clean, aligned to compensate for processing delay.
export type Sample = Pick<LiveSession, "setOn" | "stop" | "sampleRate" | "bins" | "fftSize" | "spectrum" | "waveform">;

export async function playSample(on: boolean, signal: AbortSignal, ended: () => void): Promise<Sample> {
  const ctx = new AudioContext({ sampleRate: 48000 });
  function stop() {
    signal.removeEventListener("abort", stop);
    if (ctx.state !== "closed") void ctx.close();
  }
  signal.addEventListener("abort", stop, { once: true });
  try {
    await ctx.resume();
    const response = await fetch("/comparison.mp3", { signal });
    if (!response.ok) throw new Error("Missing comparison audio");
    const buffer = await ctx.decodeAudioData(await response.arrayBuffer());
    signal.throwIfAborted();
    if (buffer.numberOfChannels !== 2) throw new Error("Expected a stereo comparison");
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    const split = ctx.createChannelSplitter(2);
    source.connect(split);
    const analyser = ctx.createAnalyser();
    const gains = [0, 1].map((channel) => {
      const gain = ctx.createGain();
      gain.gain.value = Number(channel === Number(on));
      split.connect(gain, channel);
      gain.connect(analyser);
      return gain.gain;
    });
    analyser.connect(ctx.destination);
    source.onended = ended;
    source.start();
    return {
      sampleRate: ctx.sampleRate,
      bins: analyser.frequencyBinCount,
      fftSize: analyser.fftSize,
      spectrum: (data) => analyser.getFloatFrequencyData(data),
      waveform: (data) => analyser.getFloatTimeDomainData(data),
      setOn(enabled) {
        // A short fade avoids a click when switching mid-word.
        gains[0].setTargetAtTime(enabled ? 0 : 1, ctx.currentTime, 0.008);
        gains[1].setTargetAtTime(enabled ? 1 : 0, ctx.currentTime, 0.008);
      },
      stop() {
        source.onended = null;
        stop();
      },
    };
  } catch (error) {
    stop();
    throw error;
  }
}
