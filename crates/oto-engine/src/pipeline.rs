//! The realtime path, independent of any audio API: capture stage (downmix → resample to 48 kHz →
//! chain → ring) and output stage (ring → drift-correcting resampler → device).
//!
//! Everything here is called from device callbacks, so after construction nothing allocates,
//! locks or blocks. Cross-thread state is atomics in [`Shared`].
//!
//! # Where the chain runs
//!
//! All Oto-1 models are pure Rust with zero per-frame heap allocation and run directly inside
//! the capture callback.
//!
//! # Drift control and latency
//!
//! The mic and the sink run on different clocks, so the ring between them would slowly fill or
//! drain. The output stage measures the ring fill every callback and steers an adaptive resampler
//! (`rubato::Async`, polynomial) with a PI controller ([`DriftController`]) so the *mean* fill
//! sits at a small target:
//!
//! ```text
//! target = out_block + in_block / 2 + OUT_CHUNK + MARGIN_FRAMES      (frames at 48 kHz)
//! ```
//!
//! `out_block` must be available at every output callback; `in_block / 2` covers the producer's
//! sawtooth (fill is sampled at random phases of the input cycle); `OUT_CHUNK` is the resampler's
//! granularity; `MARGIN_FRAMES` (2 ms) absorbs callback jitter. With the default IO buffers
//! (256 frames in, 128 out, 48 kHz) that is 128 + 128 + 32 + 96 = 384 frames = 8 ms of ring
//! latency. Corrections are clamped to ±2000 ppm (≈3.5 cents), far below audibility, and real
//! crystals are within ±200 ppm, so steady-state corrections are tiny.
//!
//! The integrator only runs while the correction is not clamped (anti-windup), so a large
//! transient cannot wind it up and cause an undershoot afterwards.
//!
//! If the ring runs dry the output plays silence, re-primes to the target (counted as an
//! underrun) and fades back in over [`FADE_S`]. Excess latency, e.g. after the output stalled,
//! is handled in three bands, each counted as a resync when frames are dropped:
//!
//! - more than [`MAX_EXCESS`] (100 ms) over target: dropped at once, down to a fill that is safe
//!   at any phase of the input cycle, then faded in;
//! - a mean of more than [`TRIM_EXCESS`] (10 ms) over target across [`TRIM_WINDOW_S`]: the
//!   output fades out, exactly the mean excess is dropped, and it fades back in (a ~6 ms dip
//!   instead of tens of seconds of extra latency);
//! - less than that: bled off by the drift controller at up to 2000 ppm (under ~5 s).

use std::sync::Arc;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, AtomicU32, AtomicU64};

use oto_dsp::{Chain, Model, SAMPLE_RATE, VoicePreset};
use rtrb::{Consumer, Producer};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Adjustable, Async, FixedAsync, PolynomialDegree, Resampler};

use crate::Levels;

/// Ring capacity in frames at 48 kHz (≈341 ms). Only the target fill is normally used.
pub const RING_CAPACITY: usize = 16_384;
/// Largest slab processed in one go; device blocks larger than this are split.
pub const MAX_BLOCK: usize = 4096;
/// Output resampler chunk, in output frames.
pub const OUT_CHUNK: usize = 32;
/// Input resampler chunk (only used when the mic is not at 48 kHz), in input frames.
pub const IN_CHUNK: usize = 64;
/// Safety margin in the ring target, frames at 48 kHz (2 ms).
pub const MARGIN_FRAMES: usize = 96;
/// Fill beyond `target + MAX_EXCESS` is dropped at once (100 ms).
pub const MAX_EXCESS: usize = 4800;
/// A mean fill beyond `target + TRIM_EXCESS` (10 ms) over [`TRIM_WINDOW_S`] is trimmed with a
/// short fade; anything smaller is left to the drift controller.
pub const TRIM_EXCESS: usize = 480;
/// Window over which the mean fill is measured for trimming, seconds. Long enough to average
/// the input block sawtooth of any realistic device.
pub const TRIM_WINDOW_S: f64 = 0.25;
/// Length of the fade applied when audio resumes after priming or a resync, seconds.
pub const FADE_S: f64 = 0.003;
/// Length of the fade-out before the streams stop (a model switch, say), seconds.
pub const STOP_FADE_S: f64 = 0.010;

/// [`Shared::stop_fade`] states.
pub const STOP_FADE_IDLE: u8 = 0;
/// Set by the control thread: the output callback fades to silence and holds it.
pub const STOP_FADE_REQUESTED: u8 = 1;
/// Set by the output callback once its output is silent.
pub const STOP_FADE_DONE: u8 = 2;

const RATE: f64 = SAMPLE_RATE as f64;

/// Mean ring fill to aim for, in frames at 48 kHz. Block sizes are in device frames.
pub fn target_fill(in_block: usize, in_rate: f64, out_block: usize, out_rate: f64) -> usize {
    let in48 = in_block as f64 * RATE / in_rate;
    let out48 = out_block as f64 * RATE / out_rate;
    (out48 + in48 / 2.0).ceil() as usize + OUT_CHUNK + MARGIN_FRAMES
}

/// IO buffer size to request from a device running at `rate`, lasting as long as
/// `frames_at_48k` does at 48 kHz (so a 16 kHz headset is not asked for a 3× longer buffer).
pub fn scaled_io_frames(frames_at_48k: u32, rate: f64) -> u32 {
    if !rate.is_finite() || rate <= 0.0 {
        return frames_at_48k;
    }
    ((frames_at_48k as f64 * rate / RATE).round() as u32).max(1)
}

/// `want` limited to a device's allowed buffer range. Devices occasionally report nonsense
/// (min > max, NaN); such a range is ignored rather than trusted (`f64::clamp` would panic).
pub fn clamp_io_frames(want: u32, min: f64, max: f64) -> u32 {
    if min.is_finite() && max.is_finite() && min <= max && max >= 1.0 {
        (want as f64).clamp(min.max(1.0), max) as u32
    } else {
        want.max(1)
    }
}

/// Estimated mic-to-sink latency in seconds. Latencies and blocks are in frames at their own
/// device's rate; `chain48` (input resampler + chain) and `target48` are at 48 kHz. The ring
/// target already contains the output block, so that is not added again.
pub fn estimate_latency_s(
    in_block: usize,
    in_latency: usize,
    in_rate: f64,
    chain48: usize,
    target48: usize,
    out_latency: usize,
    out_rate: f64,
) -> f64 {
    (in_block + in_latency) as f64 / in_rate
        + (chain48 + target48) as f64 / RATE
        + out_latency as f64 / out_rate
}

/// Callback durations of one stream: maximum and a fixed log-scale histogram, so a worst case
/// and p50/p99 can be read without allocating or locking on the audio thread.
///
/// Buckets: index 0 holds everything under [`CallbackTimes::MIN_NS`]; above that every octave of
/// nanoseconds is split into [`CallbackTimes::SUB`] equal-width buckets, so a bucket's upper
/// edge is at most 25% above its lower edge; the last bucket is open-ended (≥ ~134 ms).
///
/// The first callback after [`CallbackTimes::reset`] is kept apart in `first_ns` rather than in
/// the histogram and maximum: it primes the model on the audio thread (the one documented
/// exception to the no-allocation rule), so it would otherwise always be the maximum.
pub struct CallbackTimes {
    buckets: [AtomicU64; CallbackTimes::BUCKETS],
    max_ns: AtomicU64,
    first_ns: AtomicU64,
    /// Callbacks recorded since the last reset, including the first.
    calls: AtomicU64,
    /// Callbacks past the first that took longer than `period_ns` (when it is set).
    deadline_misses: AtomicU64,
    /// The device IO buffer duration, ns, set by the backend when the stream starts.
    pub period_ns: AtomicU64,
}

impl CallbackTimes {
    /// log2 of the lowest resolved duration (1024 ns ≈ 1 µs).
    const MIN_LOG2: u32 = 10;
    pub const MIN_NS: u64 = 1 << Self::MIN_LOG2;
    /// log2 of the start of the open-ended last bucket (2^27 ns ≈ 134 ms).
    const MAX_LOG2: u32 = 27;
    /// Buckets per octave (a power of two).
    const SUB: usize = 4;
    const SUB_BITS: u32 = Self::SUB.trailing_zeros();
    pub const BUCKETS: usize = 2 + (Self::MAX_LOG2 - Self::MIN_LOG2) as usize * Self::SUB;

    pub fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            max_ns: AtomicU64::new(0),
            first_ns: AtomicU64::new(0),
            calls: AtomicU64::new(0),
            deadline_misses: AtomicU64::new(0),
            period_ns: AtomicU64::new(0),
        }
    }

    /// The bucket a duration falls into.
    pub fn bucket(ns: u64) -> usize {
        if ns < Self::MIN_NS {
            return 0;
        }
        let e = 63 - ns.leading_zeros();
        if e >= Self::MAX_LOG2 {
            return Self::BUCKETS - 1;
        }
        let sub = ((ns >> (e - Self::SUB_BITS)) as usize) & (Self::SUB - 1);
        1 + (e - Self::MIN_LOG2) as usize * Self::SUB + sub
    }

    /// The exclusive upper edge of a bucket, ns (`u64::MAX` for the last one).
    pub fn upper_ns(bucket: usize) -> u64 {
        if bucket == 0 {
            return Self::MIN_NS;
        }
        if bucket >= Self::BUCKETS - 1 {
            return u64::MAX;
        }
        let i = bucket - 1;
        let e = Self::MIN_LOG2 + (i / Self::SUB) as u32;
        let sub = (i % Self::SUB) as u64;
        (1u64 << e) + ((sub + 1) << (e - Self::SUB_BITS))
    }

    /// Record one callback's duration. Realtime-safe: a few relaxed atomic operations.
    pub fn record(&self, ns: u64) {
        if self.calls.fetch_add(1, Relaxed) == 0 {
            self.first_ns.store(ns, Relaxed);
            return;
        }
        self.buckets[Self::bucket(ns)].fetch_add(1, Relaxed);
        self.max_ns.fetch_max(ns, Relaxed);
        let p = self.period_ns.load(Relaxed);
        if p > 0 && ns > p {
            self.deadline_misses.fetch_add(1, Relaxed);
        }
    }

    /// Forget everything recorded so far. Call while the stream's callback is not running.
    pub fn reset(&self) {
        for b in &self.buckets {
            b.store(0, Relaxed);
        }
        self.max_ns.store(0, Relaxed);
        self.first_ns.store(0, Relaxed);
        self.calls.store(0, Relaxed);
        self.deadline_misses.store(0, Relaxed);
    }

    /// The `q`-quantile (0.0..=1.0) of the recorded durations, ns: the upper edge of the bucket
    /// it falls in, capped at the maximum, so it errs high by at most one bucket width (25%).
    /// `None` before any callback past the first was recorded.
    pub fn quantile_ns(&self, q: f64) -> Option<u64> {
        let counts: [u64; Self::BUCKETS] = std::array::from_fn(|i| self.buckets[i].load(Relaxed));
        let total: u64 = counts.iter().sum();
        if total == 0 {
            return None;
        }
        // The rank of the sample at quantile q, 1-based.
        let rank = ((q.clamp(0.0, 1.0) * total as f64).ceil() as u64).max(1);
        let max = self.max_ns.load(Relaxed);
        let mut seen = 0;
        for (i, &c) in counts.iter().enumerate() {
            seen += c;
            if seen >= rank {
                return Some(Self::upper_ns(i).min(max));
            }
        }
        Some(max)
    }

    pub fn max_ns(&self) -> u64 {
        self.max_ns.load(Relaxed)
    }

    pub fn first_ns(&self) -> u64 {
        self.first_ns.load(Relaxed)
    }

    pub fn calls(&self) -> u64 {
        self.calls.load(Relaxed)
    }

    /// Callbacks past the first that overran `period_ns`, the time they had. Counted only
    /// while `period_ns` is set.
    pub fn deadline_misses(&self) -> u64 {
        self.deadline_misses.load(Relaxed)
    }
}

impl Default for CallbackTimes {
    fn default() -> Self {
        Self::new()
    }
}

/// State shared between the control thread and both callbacks. All lock-free.
pub struct Shared {
    /// Denoise on (true) or bypassed (false). The chain still runs HPF and limiter when bypassed.
    pub denoise: AtomicBool,
    /// Skip the entire DSP chain (HPF, denoiser, Voice Enhancer, limiter) and forward raw 48 kHz
    /// mic audio straight to the ring. Used only by live monitoring in "Original" mode.
    pub raw_monitor: AtomicBool,
    pub max_atten_bits: AtomicU32,
    /// The voice enhancer preset ([`VoicePreset::to_u8`]), applied by the chain's runner at
    /// the next block without restarting streams.
    pub voice_preset: AtomicU8,
    pub levels: Arc<Levels>,
    pub running: AtomicBool,
    /// Number of times streams were started on this engine (> 1 means a restart happened).
    pub stream_starts: AtomicU64,
    pub in_cycles: AtomicU64,
    pub out_cycles: AtomicU64,
    /// Nanoseconds spent inside both callbacks, cumulative.
    pub busy_ns: AtomicU64,
    /// Per-callback durations of the capture (mic) and output (sink) streams.
    pub capture_times: CallbackTimes,
    pub output_times: CallbackTimes,
    /// A fail-closed model's most recent inference failed, so its output is silence.
    pub inference_degraded: AtomicBool,
    /// Set by the control thread: the output callback fades to silence and holds it, without
    /// stopping (while Voice Isolation preloads, so the previous, non-isolating stream stops
    /// leaking background voices at once). Cleared when the next streams start.
    pub mute_output: AtomicBool,
    /// Set by the output callback once [`Shared::mute_output`] has faded it to silence.
    pub mute_silent: AtomicBool,
    /// Fade-out handshake before stopping streams: `STOP_FADE_*`.
    pub stop_fade: AtomicU8,
    /// The model the running streams use ([`encode_model`]), 0 when nothing runs.
    pub model: AtomicU8,
    pub underruns: AtomicU64,
    pub resyncs: AtomicU64,
    pub overflows: AtomicU64,
    pub fill_frames: AtomicU32,
    pub target_frames: AtomicU32,
    /// Current drift correction in ppm (positive = consuming faster than nominal).
    pub correction_ppm: AtomicI32,
    pub in_rate: AtomicU32,
    pub out_rate: AtomicU32,
    /// Estimated input-to-sink latency of the running streams, microseconds.
    pub estimate_us: AtomicU32,
    pub probe: Option<Arc<Probe>>,
    /// Development: mono samples looped in place of the mic signal (see `EngineOptions::source`).
    pub source: Option<Arc<[f32]>>,
}

impl Shared {
    pub fn new(levels: Arc<Levels>, probe: Option<Arc<Probe>>) -> Self {
        Self {
            denoise: AtomicBool::new(true),
            raw_monitor: AtomicBool::new(false),
            max_atten_bits: AtomicU32::new(24f32.to_bits()),
            voice_preset: AtomicU8::new(VoicePreset::Off.to_u8()),
            levels,
            running: AtomicBool::new(false),
            stream_starts: AtomicU64::new(0),
            in_cycles: AtomicU64::new(0),
            out_cycles: AtomicU64::new(0),
            busy_ns: AtomicU64::new(0),
            capture_times: CallbackTimes::new(),
            output_times: CallbackTimes::new(),
            inference_degraded: AtomicBool::new(false),
            mute_output: AtomicBool::new(false),
            mute_silent: AtomicBool::new(false),
            stop_fade: AtomicU8::new(STOP_FADE_IDLE),
            model: AtomicU8::new(0),
            underruns: AtomicU64::new(0),
            resyncs: AtomicU64::new(0),
            overflows: AtomicU64::new(0),
            fill_frames: AtomicU32::new(0),
            target_frames: AtomicU32::new(0),
            correction_ppm: AtomicI32::new(0),
            in_rate: AtomicU32::new(0),
            out_rate: AtomicU32::new(0),
            estimate_us: AtomicU32::new(0),
            probe,
            source: None,
        }
    }
}

/// [`Shared::model`]'s encoding: 0 is "nothing running".
pub fn encode_model(m: Option<Model>) -> u8 {
    match m {
        None => 0,
        Some(Model::Oto1Clean) => 1,
        Some(Model::Oto1Isolate) => 2,
        Some(Model::Oto1LiteClean) => 3,
        Some(Model::Oto1LiteIsolate) => 4,
    }
}

pub fn decode_model(v: u8) -> Option<Model> {
    match v {
        1 => Some(Model::Oto1Clean),
        2 => Some(Model::Oto1Isolate),
        3 => Some(Model::Oto1LiteClean),
        4 => Some(Model::Oto1LiteIsolate),
        _ => None,
    }
}

/// The test signal a [`Probe`] injects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stimulus {
    /// A 10 ms 1 kHz cosine burst every 0.5 s. Denoisers may suppress it; measure with
    /// denoising bypassed.
    #[default]
    Tone,
    /// A 120 ms voiced, formant-shaped burst (a sustained vowel at ~140 Hz pitch) with a 2 ms
    /// onset, every 0.8 s. Speech is what the denoisers are built to keep, so this measures the
    /// path with the model active.
    Speech,
}

impl Stimulus {
    /// Seconds between burst onsets.
    pub fn period_s(self) -> f64 {
        match self {
            Stimulus::Tone => Probe::PERIOD_S,
            Stimulus::Speech => 0.8,
        }
    }

    /// Burst length, seconds.
    pub fn burst_s(self) -> f64 {
        match self {
            Stimulus::Tone => Probe::BURST_S,
            Stimulus::Speech => 0.120,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Stimulus::Tone => "tone",
            Stimulus::Speech => "speech",
        }
    }

    /// One burst at `rate` Hz, peak [`Probe::AMPLITUDE`]. Allocates; not for the realtime path.
    pub fn burst(self, rate: f64) -> Vec<f32> {
        let n = ((self.burst_s() * rate) as usize).max(1);
        match self {
            Stimulus::Tone => {
                let w = std::f64::consts::TAU * Probe::FREQ_HZ / rate;
                (0..n)
                    .map(|i| Probe::AMPLITUDE * (w * i as f64).cos() as f32)
                    .collect()
            }
            Stimulus::Speech => speech_burst(n, rate),
        }
    }
}

/// A vowel-like burst of `n` samples at `rate`: glottal harmonics (cosines, so each pitch
/// period starts with a pulse) under a −6 dB/octave tilt and three moving formants, pitch gliding
/// 150 → 125 Hz with subtle jitter and breath (so aggressive neural models like DPDFNet-2 do not
/// classify the synthetic pulse train as stationary hum), a 2 ms linear attack ending on the
/// first pulse and a 20 ms raised-cosine release, peak [`Probe::AMPLITUDE`].
fn speech_burst(n: usize, rate: f64) -> Vec<f32> {
    let mut rng = oto_dsp::signal::Rng::new(0x070B_0057);
    let attack = (0.002 * rate).max(1.0);
    let release = (0.020 * rate).max(1.0);
    let top = (rate * 0.45).min(5_400.0);
    // Start so the first glottal pulse lands as the attack completes: a voiced onset at 2 ms.
    let mut phase = 1.0 - (attack / rate * 150.0).fract();
    let mut out: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f64 / n as f64;
            let jitter = 1.0 + 0.015 * rng.uniform() as f64;
            let vibrato = 1.0 + 0.01 * (std::f64::consts::TAU * 5.5 * i as f64 / rate).sin();
            let f0 = (150.0 - 25.0 * t) * jitter * vibrato;
            let formants = [
                (700.0 - 200.0 * t, 100.0),
                (1220.0 + 580.0 * t, 100.0),
                (2600.0 - 150.0 * t, 150.0),
            ];
            let mut s = 0.0;
            let mut h = 1;
            while h as f64 * f0 < top {
                let fh = h as f64 * f0;
                let mut g = 0.02;
                for (fc, bw) in formants {
                    g += 1.0 / (1.0 + ((fh - fc) / bw).powi(2));
                }
                s += (g / h as f64) * (std::f64::consts::TAU * phase * h as f64).cos();
                h += 1;
            }
            let breath = 0.05 * rng.uniform() as f64;
            phase = (phase + f0 / rate).fract();
            let left = (n - 1 - i) as f64;
            let env = (i as f64 / attack).min(1.0)
                * if left < release {
                    0.5 - 0.5 * (std::f64::consts::PI * left / release).cos()
                } else {
                    1.0
                };
            ((s + breath) * env) as f32
        })
        .collect();
    let peak = out.iter().fold(0.0f32, |m, x| m.max(x.abs())).max(1e-9);
    out.iter_mut().for_each(|x| *x *= Probe::AMPLITUDE / peak);
    out
}

/// Test hook for `oto latency`: replaces the mic signal with a train of [`Stimulus`] bursts and
/// records when each burst's onset was captured, in host-clock nanoseconds.
pub struct Probe {
    pub stimulus: Stimulus,
    /// Capture time of the latest burst's onset: its first sample above
    /// [`Probe::THRESHOLD`], where a recorder detects it.
    pub last_inject_ns: AtomicU64,
    pub injections: AtomicU64,
}

impl Probe {
    /// Seconds between tone bursts ([`Stimulus::Tone`]).
    pub const PERIOD_S: f64 = 0.5;
    /// Tone burst length, seconds. A 1 kHz cosine at 0.5 FS, so the onset sample is at full
    /// amplitude.
    pub const BURST_S: f64 = 0.010;
    pub const FREQ_HZ: f64 = 1000.0;
    pub const AMPLITUDE: f32 = 0.5;
    /// Detection threshold: a burst's onset is its first sample above this magnitude.
    pub const THRESHOLD: f32 = 0.1;

    /// A tone-burst probe.
    pub fn new() -> Self {
        Self::with_stimulus(Stimulus::Tone)
    }

    pub fn with_stimulus(stimulus: Stimulus) -> Self {
        Self {
            stimulus,
            last_inject_ns: AtomicU64::new(0),
            injections: AtomicU64::new(0),
        }
    }
}

impl Default for Probe {
    fn default() -> Self {
        Self::new()
    }
}

/// Plays a [`Probe`]'s bursts on the capture path. The burst is rendered at construction, so
/// [`ProbeGen::fill`] only copies and never allocates.
pub struct ProbeGen {
    probe: Arc<Probe>,
    rate: f64,
    burst: Box<[f32]>,
    /// Index into `burst` of the onset (first sample above [`Probe::THRESHOLD`]).
    onset: usize,
    period: usize,
    pos: usize,
}

impl ProbeGen {
    /// Allocates; call off the realtime thread.
    pub fn new(probe: Arc<Probe>, rate: f64) -> Self {
        let burst = probe.stimulus.burst(rate);
        let onset = burst
            .iter()
            .position(|x| x.abs() > Probe::THRESHOLD)
            .unwrap_or(0);
        let period = ((probe.stimulus.period_s() * rate) as usize).max(burst.len() + 1);
        Self {
            probe,
            rate,
            burst: burst.into(),
            onset,
            period,
            pos: 0,
        }
    }

    /// Overwrite `buf` with the next samples of the burst train. `first_ns` is the capture time
    /// of `buf[0]`, or 0 if unknown (then no onset is stamped).
    pub fn fill(&mut self, buf: &mut [f32], first_ns: u64) {
        for (i, s) in buf.iter_mut().enumerate() {
            if self.pos == self.onset && first_ns != 0 {
                let t = first_ns + (i as f64 * 1e9 / self.rate) as u64;
                self.probe.last_inject_ns.store(t, Release);
                self.probe.injections.fetch_add(1, Release);
            }
            *s = self.burst.get(self.pos).copied().unwrap_or(0.0);
            self.pos = (self.pos + 1) % self.period;
        }
    }
}

/// Mixes interleaved `input` (with `channels` channels) into `out`, scaled by `scale`.
/// `out` must hold `input.len() / channels` frames.
fn downmix_add(input: &[f32], channels: usize, out: &mut [f32], scale: f32) {
    if channels == 1 {
        for (o, x) in out.iter_mut().zip(input) {
            *o += x * scale;
        }
        return;
    }
    for (o, frame) in out.iter_mut().zip(input.chunks_exact(channels)) {
        *o += frame.iter().sum::<f32>() * scale;
    }
}

/// Downmixes one device callback's buffers to mono in `out`.
///
/// `buffers` yields each device buffer as `(interleaved samples, channel count)`: an interleaved
/// device has one buffer with all channels, a non-interleaved one has a mono buffer per channel,
/// and mixtures occur. Buffers must cover the same frames; an empty slice stands for a buffer
/// with no data.
///
/// Devices with one or two input channels are averaged (a stereo mic). Devices with more are
/// audio interfaces, where a mic sits on one input and the others carry nothing or something
/// else: only the first channel is used, at full level, instead of an average that would bury
/// it by `20·log10(channels)` dB under the other inputs' noise.
pub fn downmix<'a, I>(buffers: I, out: &mut [f32])
where
    I: Iterator<Item = (&'a [f32], usize)> + Clone,
{
    out.fill(0.0);
    let total: usize = buffers.clone().map(|(_, ch)| ch).sum();
    if total > 2 {
        if let Some((data, ch)) = buffers.into_iter().find(|(d, ch)| *ch > 0 && !d.is_empty()) {
            for (o, frame) in out.iter_mut().zip(data.chunks_exact(ch)) {
                *o = frame[0];
            }
        }
        return;
    }
    if total == 0 {
        return;
    }
    let scale = 1.0 / total as f32;
    for (data, ch) in buffers {
        if ch > 0 {
            downmix_add(data, ch, out, scale);
        }
    }
}

/// Peak level in dBFS, floored at -120.
pub fn peak_dbfs(buf: &[f32]) -> f32 {
    let peak = buf.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    if peak <= 1e-6 {
        -120.0
    } else {
        20.0 * peak.log10()
    }
}

/// The chain running inside the capture callback.
struct InlineChain {
    chain: Chain,
    settings: Applied,
    /// Whether `Chain::prime` has run on the audio thread yet.
    primed: bool,
}

impl InlineChain {
    fn process(&mut self, buf: &mut [f32], shared: &Shared) {
        self.settings.apply(&mut self.chain, shared);
        self.chain.process(buf);
        if self.chain.is_fail_closed() {
            shared
                .inference_degraded
                .store(self.chain.last_inference_failed(), Relaxed);
        }
    }
}

/// The settings last copied from [`Shared`] into the chain.
#[derive(Clone, Copy)]
struct Applied {
    denoise: bool,
    atten: f32,
    preset: VoicePreset,
}

impl Applied {
    fn of(chain: &Chain) -> Self {
        Self {
            denoise: chain.enabled(),
            atten: chain.max_attenuation_db(),
            preset: chain.voice_preset(),
        }
    }

    /// Copies changed bypass, strength and voice preset settings from `shared` into `chain`.
    /// Lock- and allocation-free.
    fn apply(&mut self, chain: &mut Chain, shared: &Shared) {
        let d = shared.denoise.load(Relaxed);
        if d != self.denoise {
            self.denoise = d;
            chain.set_enabled(d);
        }
        let a = f32::from_bits(shared.max_atten_bits.load(Relaxed));
        if a.to_bits() != self.atten.to_bits() {
            self.atten = a;
            chain.set_max_attenuation_db(a);
        }
        let p = VoicePreset::from_u8(shared.voice_preset.load(Relaxed));
        if p != self.preset {
            self.preset = p;
            chain.set_voice_preset(p);
        }
    }
}

/// Mic side: device-rate mono in, 48 kHz processed audio into the ring.
///
/// Runs the chain inline inside [`Self::process`]; never allocates after the first call.
pub struct CaptureStage {
    mono: Box<[f32]>,
    stage: Box<[f32]>,
    stage_len: usize,
    resampler: Option<Async<f32>>,
    out48: Box<[f32]>,
    chain: Box<InlineChain>,
    producer: Producer<f32>,
    shared: Arc<Shared>,
    probe: Option<ProbeGen>,
    source: Option<(Arc<[f32]>, usize)>,
    level_raw: f32,
    level_clean: f32,
    /// Previous block skipped the DSP chain (`Shared::raw_monitor`); reset the chain before
    /// resuming so stale buffered audio never replays.
    was_raw: bool,
}

impl CaptureStage {
    /// Allocates; call off the realtime thread.
    pub fn new(
        rate: f64,
        chain: Chain,
        producer: Producer<f32>,
        shared: Arc<Shared>,
    ) -> Result<Self, String> {
        let resampler = if (rate - RATE).abs() > 0.5 {
            let params = rubato::SincInterpolationParameters {
                sinc_len: 64,
                f_cutoff: None,
                oversampling_factor: 128,
                interpolation: rubato::SincInterpolationType::Cubic,
                window: rubato::WindowFunction::BlackmanHarris2,
            };
            let r =
                Async::<f32>::new_sinc(RATE / rate, 1.0, &params, IN_CHUNK, 1, FixedAsync::Input)
                    .map_err(|e| format!("input resampler: {e}"))?;
            Some(r)
        } else {
            None
        };
        let max_out = (MAX_BLOCK as f64 * RATE / rate).ceil() as usize
            + resampler.as_ref().map_or(0, |r| r.output_frames_max())
            + 16;
        let probe = shared.probe.clone().map(|probe| ProbeGen::new(probe, rate));
        let source = shared
            .source
            .clone()
            .filter(|s| !s.is_empty())
            .map(|s| (s, 0));
        let mut chain = chain;
        let denoise = shared.denoise.load(Relaxed);
        let atten = f32::from_bits(shared.max_atten_bits.load(Relaxed));
        chain.set_enabled(denoise);
        chain.set_max_attenuation_db(atten);
        chain.set_voice_preset(VoicePreset::from_u8(shared.voice_preset.load(Relaxed)));
        let chain = Box::new(InlineChain {
            settings: Applied::of(&chain),
            chain,
            primed: false,
        });
        Ok(Self {
            mono: vec![0.0; MAX_BLOCK].into(),
            stage: vec![0.0; IN_CHUNK].into(),
            stage_len: 0,
            resampler,
            out48: vec![0.0; max_out].into(),
            chain,
            producer,
            shared,
            source,
            probe,
            level_raw: -120.0,
            level_clean: -120.0,
            was_raw: false,
        })
    }

    /// Delay added by the input resampler and the chain, in frames at 48 kHz.
    pub fn latency_frames(&self) -> usize {
        let rs = self
            .resampler
            .as_ref()
            .map_or(0, |r| r.output_delay() + IN_CHUNK);
        rs + self.chain.chain.latency()
    }

    /// Scratch buffer (`MAX_BLOCK` long) to downmix device audio into before [`Self::process`].
    pub fn mono_mut(&mut self) -> &mut [f32] {
        &mut self.mono
    }

    /// Process the first `n` (≤ `MAX_BLOCK`) samples of [`Self::mono_mut`]. `first_ns` is the
    /// host-clock capture time of the first sample, or 0 if unknown.
    ///
    /// Never allocates; the first call primes the model on the calling thread.
    pub fn process(&mut self, n: usize, first_ns: u64) {
        if !self.chain.primed {
            self.chain.chain.prime();
            self.chain.primed = true;
        }
        let n = n.min(MAX_BLOCK);
        // A glitching device can hand us NaN or infinity; keep it out of the resampler too.
        oto_dsp::sanitize(&mut self.mono[..n]);
        if let Some(p) = &mut self.probe {
            p.fill(&mut self.mono[..n], first_ns);
        }
        if let Some((src, pos)) = &mut self.source {
            for s in &mut self.mono[..n] {
                *s = src[*pos];
                *pos = (*pos + 1) % src.len();
            }
        }
        let len = match &mut self.resampler {
            None => {
                self.out48[..n].copy_from_slice(&self.mono[..n]);
                n
            }
            Some(rs) => {
                let mut produced = 0;
                let mut at = 0;
                while at < n {
                    let take = (IN_CHUNK - self.stage_len).min(n - at);
                    self.stage[self.stage_len..self.stage_len + take]
                        .copy_from_slice(&self.mono[at..at + take]);
                    self.stage_len += take;
                    at += take;
                    if self.stage_len == IN_CHUNK {
                        self.stage_len = 0;
                        let room = self.out48.len() - produced;
                        let input = InterleavedSlice::new(&self.stage[..], 1, IN_CHUNK);
                        let output =
                            InterleavedSlice::new_mut(&mut self.out48[produced..], 1, room);
                        if let (Ok(i), Ok(mut o)) = (input, output)
                            && let Ok((_, written)) = rs.process_into_buffer(&i, &mut o, None)
                        {
                            produced += written;
                        }
                    }
                }
                produced
            }
        };
        if len == 0 {
            return;
        }
        let buf = &mut self.out48[..len];
        self.level_raw = peak_dbfs(buf);
        if self.shared.raw_monitor.load(Relaxed) {
            self.was_raw = true;
            self.level_clean = self.level_raw;
        } else {
            if self.was_raw {
                self.chain.chain.reset();
                self.was_raw = false;
            }
            self.chain.process(buf, &self.shared);
            self.level_clean = peak_dbfs(buf);
        }
        self.shared.levels.set(self.level_raw, self.level_clean);
        let (_, rest) = self.producer.push_partial_slice(buf);
        if !rest.is_empty() {
            self.shared.overflows.fetch_add(1, Relaxed);
        }
    }
}

/// PI controller from ring fill to a relative resample ratio.
pub struct DriftController {
    target: f64,
    ema: Option<f64>,
    integ: f64,
}

impl DriftController {
    /// Fill smoothing time constant, seconds.
    pub const TAU_S: f64 = 0.5;
    /// Proportional gain, per frame of error (100 frames off → 1000 ppm).
    pub const KP: f64 = 1e-5;
    /// Integral gain, per frame·second of error.
    pub const KI: f64 = 1e-6;
    /// Largest correction applied, as a ratio (2000 ppm).
    pub const MAX_CORR: f64 = 0.002;

    pub fn new(target: usize) -> Self {
        Self {
            target: target as f64,
            ema: None,
            integ: 0.0,
        }
    }

    pub fn target(&self) -> f64 {
        self.target
    }

    /// Feed the fill (frames) seen `dt` seconds after the previous update. Returns the
    /// correction: positive means the ring is too full, so consume faster than nominal.
    pub fn update(&mut self, fill: f64, dt: f64) -> f64 {
        let ema = match self.ema {
            None => fill,
            Some(e) => e + (1.0 - (-dt / Self::TAU_S).exp()) * (fill - e),
        };
        self.ema = Some(ema);
        let err = ema - self.target;
        // Anti-windup: while the output is clamped and the error still pushes it further into
        // the clamp, integrating would only store up an overshoot for later.
        let raw = Self::KP * err + Self::KI * self.integ;
        if raw.abs() < Self::MAX_CORR || raw * err < 0.0 {
            let lim = Self::MAX_CORR / Self::KI;
            self.integ = (self.integ + err * dt).clamp(-lim, lim);
        }
        (Self::KP * err + Self::KI * self.integ).clamp(-Self::MAX_CORR, Self::MAX_CORR)
    }

    /// Forget the smoothed fill (after a re-prime), keeping the learned clock offset. The next
    /// [`update`](Self::update) seeds it from the fill it is given.
    pub fn rebase(&mut self) {
        self.ema = None;
    }

    /// Set the smoothed fill to a known mean (after trimming a measured excess), keeping the
    /// learned clock offset.
    pub fn reseed(&mut self, mean_fill: f64) {
        self.ema = Some(mean_fill);
    }
}

/// Sink side: pulls 48 kHz audio from the ring and resamples it to the sink's clock.
pub struct OutputStage {
    consumer: Consumer<f32>,
    resampler: Async<f32>,
    inbuf: Box<[f32]>,
    pend: Box<[f32]>,
    pend_pos: usize,
    pend_len: usize,
    ctl: DriftController,
    priming: bool,
    rate: f64,
    shared: Arc<Shared>,
    /// Output gain and its per-sample step. `gain_step == 0` means steady at 1.0; positive is
    /// a fade-in; negative a fade-out that holds at 0.0 until the pending trim is done.
    gain: f32,
    gain_step: f32,
    fade_step: f32,
    /// Frames to drop from the ring once the fade-out has reached silence.
    trim_pending: usize,
    /// Fill integrated over the current trim window (frame·seconds) and the window's length.
    win_sum: f64,
    win_t: f64,
    /// The previous callback saw more than `target + TRIM_EXCESS`.
    was_over: bool,
    /// Gain of the fade-out before a stop ([`Shared::stop_fade`]) and its per-sample step.
    stop_gain: f32,
    stop_step: f32,
    /// Gain of the [`Shared::mute_output`] fade (same step as the stop fade).
    mute_gain: f32,
    /// When priming ends, drop whatever is above the target at once (see
    /// [`Self::trim_on_prime`]).
    prime_trim: bool,
}

impl OutputStage {
    /// Allocates; call off the realtime thread. `target` is the mean ring fill in 48 kHz frames.
    pub fn new(
        consumer: Consumer<f32>,
        rate: f64,
        target: usize,
        shared: Arc<Shared>,
    ) -> Result<Self, String> {
        let resampler = Async::<f32>::new_poly(
            rate / RATE,
            1.01,
            PolynomialDegree::Quintic,
            OUT_CHUNK,
            1,
            FixedAsync::Output,
        )
        .map_err(|e| format!("output resampler: {e}"))?;
        let inbuf = vec![0.0; resampler.input_frames_max()].into();
        let pend = vec![0.0; resampler.output_frames_max()].into();
        shared.target_frames.store(target as u32, Relaxed);
        shared.stop_fade.store(STOP_FADE_IDLE, Relaxed);
        let mute_gain = if shared.mute_output.load(Acquire) {
            0.0
        } else {
            1.0
        };
        Ok(Self {
            consumer,
            resampler,
            inbuf,
            pend,
            pend_pos: 0,
            pend_len: 0,
            ctl: DriftController::new(target),
            priming: true,
            rate,
            shared,
            gain: 0.0,
            gain_step: 0.0,
            fade_step: (1.0 / (FADE_S * rate).max(1.0)) as f32,
            trim_pending: 0,
            win_sum: 0.0,
            win_t: 0.0,
            was_over: false,
            stop_gain: 1.0,
            stop_step: (1.0 / (STOP_FADE_S * rate).max(1.0)) as f32,
            mute_gain,
            prime_trim: false,
        })
    }

    /// For a producer on the same clock delivering whole blocks (PipeWire's capture and
    /// source streams in one graph cycle): priming ends with the fill anywhere in
    /// `[target, target + block)`, and the drift controller would take seconds to drain that
    /// excess at its maximum rate. Dropped instead while the output is still silent, so the
    /// fade-in starts at the target latency.
    pub fn trim_on_prime(mut self) -> Self {
        self.prime_trim = true;
        self
    }

    /// Start from silence and ramp up: audio is (re)entering after silence or a discontinuity.
    fn restart_faded(&mut self) {
        self.gain = 0.0;
        self.gain_step = self.fade_step;
        self.trim_pending = 0;
        self.win_sum = 0.0;
        self.win_t = 0.0;
        self.was_over = false;
    }

    fn discard(&mut self, frames: usize) {
        let n = frames.min(self.consumer.slots());
        if let Ok(chunk) = self.consumer.read_chunk(n) {
            chunk.commit_all();
        }
    }

    fn fill_now(&self) -> f64 {
        self.consumer.slots() as f64 + (self.pend_len - self.pend_pos) as f64 * RATE / self.rate
    }

    #[inline]
    fn apply_gain(&mut self, buf: &mut [f32]) {
        if self.gain_step == 0.0 {
            return;
        }
        for s in buf {
            self.gain = (self.gain + self.gain_step).clamp(0.0, 1.0);
            *s *= self.gain;
        }
        if self.gain_step > 0.0 && self.gain >= 1.0 {
            self.gain_step = 0.0;
        }
    }

    /// Delay of the output resampler, in output frames.
    pub fn latency_frames(&self) -> usize {
        self.resampler.output_delay()
    }

    /// Fill `out` (mono, device rate).
    pub fn render(&mut self, out: &mut [f32]) {
        if self.stop_gain <= 0.0 {
            // Faded out for a stop: hold silence until the stream is stopped.
            out.fill(0.0);
            return;
        }
        self.render_ring(out);
        let muted = self.shared.mute_output.load(Acquire);
        if muted || self.mute_gain < 1.0 {
            let step = if muted {
                -self.stop_step
            } else {
                self.stop_step
            };
            for s in out.iter_mut() {
                self.mute_gain = (self.mute_gain + step).clamp(0.0, 1.0);
                *s *= self.mute_gain;
            }
            if muted && self.mute_gain <= 0.0 {
                self.shared.mute_silent.store(true, Release);
            }
        }
        if self.shared.stop_fade.load(Acquire) == STOP_FADE_REQUESTED {
            for s in out.iter_mut() {
                self.stop_gain = (self.stop_gain - self.stop_step).max(0.0);
                *s *= self.stop_gain;
            }
            if self.stop_gain <= 0.0 {
                self.shared.stop_fade.store(STOP_FADE_DONE, Release);
            }
        }
    }

    fn render_ring(&mut self, out: &mut [f32]) {
        let dt = out.len() as f64 / self.rate;
        let mut fill = self.fill_now();
        let target = self.ctl.target();

        if self.priming {
            if fill < target {
                self.shared.fill_frames.store(fill as u32, Relaxed);
                out.fill(0.0);
                return;
            }
            self.priming = false;
            if self.prime_trim {
                let excess = (fill - target).floor().max(0.0) as usize;
                self.discard(excess);
                fill = self.fill_now();
            }
            self.ctl.rebase();
            self.restart_faded();
        }
        if fill > target + MAX_EXCESS as f64 {
            // Far behind (the output stalled): drop the stale audio now. We are at an unknown
            // phase of the input cycle, so keep what priming would leave at its lowest phase
            // plus half an input block; the trim below or the controller removes the rest.
            let out48 = out.len() as f64 * RATE / self.rate;
            let half_in = (target - out48 - (OUT_CHUNK + MARGIN_FRAMES) as f64).max(0.0);
            let keep = (target + half_in).ceil() as usize;
            self.discard(self.consumer.slots().saturating_sub(keep));
            self.shared.resyncs.fetch_add(1, Relaxed);
            self.ctl.rebase();
            self.restart_faded();
            // The controller must see the fill that is left, not the one that was dropped.
            fill = self.fill_now();
        } else if self.trim_pending > 0 {
            if self.gain <= 0.0 {
                // Faded out: drop the measured excess while nothing is audible, then fade in.
                self.discard(self.trim_pending);
                self.shared.resyncs.fetch_add(1, Relaxed);
                self.ctl.reseed(target);
                self.restart_faded();
                fill = self.fill_now();
            }
        } else {
            let over = fill > target + TRIM_EXCESS as f64;
            if over && !self.was_over {
                // Excess just appeared: measure it from here, undiluted by what came before.
                self.win_sum = 0.0;
                self.win_t = 0.0;
            }
            self.was_over = over;
            self.win_sum += fill * dt;
            self.win_t += dt;
            if self.win_t >= TRIM_WINDOW_S {
                let excess = self.win_sum / self.win_t - target;
                if excess > TRIM_EXCESS as f64 {
                    self.trim_pending = excess as usize;
                    self.gain_step = -self.fade_step;
                }
                self.win_sum = 0.0;
                self.win_t = 0.0;
            }
        }
        self.shared.fill_frames.store(fill as u32, Relaxed);

        let corr = self.ctl.update(fill, dt);
        self.shared
            .correction_ppm
            .store((corr * 1e6) as i32, Relaxed);
        let _ = self.resampler.set_resample_ratio_relative(1.0 - corr, true);

        let mut at = 0;
        while at < out.len() {
            if self.pend_pos < self.pend_len {
                let n = (self.pend_len - self.pend_pos).min(out.len() - at);
                out[at..at + n].copy_from_slice(&self.pend[self.pend_pos..self.pend_pos + n]);
                self.apply_gain(&mut out[at..at + n]);
                self.pend_pos += n;
                at += n;
                continue;
            }
            let need = self.resampler.input_frames_next();
            if self
                .consumer
                .pop_entire_slice(&mut self.inbuf[..need])
                .is_err()
            {
                out[at..].fill(0.0);
                self.priming = true;
                self.shared.underruns.fetch_add(1, Relaxed);
                return;
            }
            let input = InterleavedSlice::new(&self.inbuf[..need], 1, need);
            let cap = self.pend.len();
            let output = InterleavedSlice::new_mut(&mut self.pend[..], 1, cap);
            self.pend_pos = 0;
            self.pend_len = match (input, output) {
                (Ok(i), Ok(mut o)) => self
                    .resampler
                    .process_into_buffer(&i, &mut o, None)
                    .map_or(0, |(_, w)| w),
                _ => 0,
            };
            if self.pend_len == 0 {
                out[at..].fill(0.0);
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rtrb::RingBuffer;

    #[test]
    fn callback_buckets_are_contiguous_and_narrow() {
        assert_eq!(CallbackTimes::bucket(0), 0);
        assert_eq!(CallbackTimes::bucket(CallbackTimes::MIN_NS - 1), 0);
        assert_eq!(CallbackTimes::bucket(CallbackTimes::MIN_NS), 1);
        assert_eq!(CallbackTimes::bucket(u64::MAX), CallbackTimes::BUCKETS - 1);
        // Every bucket's upper edge is the next bucket's lower edge.
        for b in 0..CallbackTimes::BUCKETS - 1 {
            let hi = CallbackTimes::upper_ns(b);
            assert_eq!(CallbackTimes::bucket(hi - 1), b, "bucket {b}");
            assert_eq!(CallbackTimes::bucket(hi), b + 1, "bucket {b}");
        }
        // Resolution: an upper edge is at most 25% above the lower edge.
        for b in 2..CallbackTimes::BUCKETS - 1 {
            let (lo, hi) = (CallbackTimes::upper_ns(b - 1), CallbackTimes::upper_ns(b));
            assert!(
                hi as f64 <= lo as f64 * 1.25 + 1.0,
                "bucket {b}: {lo}..{hi}"
            );
        }
        // The open-ended bucket starts past 100 ms.
        assert!(CallbackTimes::upper_ns(CallbackTimes::BUCKETS - 2) > 100_000_000);
    }

    #[test]
    fn callback_percentiles_max_and_reset() {
        let t = CallbackTimes::new();
        assert_eq!(t.quantile_ns(0.5), None);
        // The first callback primes the model: kept apart from the statistics.
        t.record(50_000_000);
        assert_eq!(t.first_ns(), 50_000_000);
        assert_eq!(t.quantile_ns(0.5), None);
        assert_eq!(t.max_ns(), 0);
        // 98 callbacks at 100 µs, one at 1 ms, one at 3 ms.
        for _ in 0..98 {
            t.record(100_000);
        }
        t.record(1_000_000);
        t.record(3_000_000);
        assert_eq!(t.calls(), 101);
        assert_eq!(t.max_ns(), 3_000_000);
        let p50 = t.quantile_ns(0.5).unwrap();
        assert!((100_000..=125_000).contains(&p50), "p50 {p50}");
        let p99 = t.quantile_ns(0.99).unwrap();
        assert!((1_000_000..=1_250_000).contains(&p99), "p99 {p99}");
        // The top quantile is capped at the true maximum rather than the bucket edge.
        assert_eq!(t.quantile_ns(1.0), Some(3_000_000));
        t.reset();
        assert_eq!(t.quantile_ns(0.5), None);
        assert_eq!((t.max_ns(), t.first_ns(), t.calls()), (0, 0, 0));
        // After a reset the next callback is a first callback again.
        t.record(7);
        assert_eq!(t.first_ns(), 7);
        assert_eq!(t.quantile_ns(0.5), None);
    }

    #[test]
    fn deadline_misses_count_overruns_of_the_period() {
        let t = CallbackTimes::new();
        // No period yet: nothing can miss.
        t.record(1);
        t.record(9_000_000);
        assert_eq!(t.deadline_misses(), 0);
        t.period_ns.store(5_000_000, Relaxed);
        t.reset();
        // The first (priming) callback never counts, however long.
        t.record(50_000_000);
        t.record(5_000_000); // exactly on time
        t.record(5_000_001);
        t.record(100_000);
        t.record(20_000_000);
        assert_eq!(t.deadline_misses(), 2);
        // p99.9 sits between p99 and the maximum.
        let (p99, p999) = (t.quantile_ns(0.99).unwrap(), t.quantile_ns(0.999).unwrap());
        assert!(p99 <= p999 && p999 <= t.max_ns());
        t.reset();
        assert_eq!(t.deadline_misses(), 0);
        // `reset` keeps the period.
        assert_eq!(t.period_ns.load(Relaxed), 5_000_000);
    }

    #[test]
    fn tone_probe_matches_the_original_burst_train() {
        let probe = Arc::new(Probe::new());
        assert_eq!(probe.stimulus, Stimulus::Tone);
        let mut g = ProbeGen::new(probe.clone(), 48_000.0);
        let mut buf = vec![9.0f32; 48_000];
        g.fill(&mut buf, 1_000_000_000);
        // Onset at the first sample, at full amplitude; 480 samples of 1 kHz, then silence.
        assert_eq!(buf[0], Probe::AMPLITUDE);
        assert!(
            (buf[48] - Probe::AMPLITUDE).abs() < 1e-4,
            "one 1 kHz period later"
        );
        assert!(buf[480..24_000].iter().all(|&x| x == 0.0));
        assert_eq!(buf[24_000], Probe::AMPLITUDE);
        assert_eq!(probe.injections.load(Relaxed), 2);
        assert_eq!(probe.last_inject_ns.load(Relaxed), 1_500_000_000);
    }

    #[test]
    fn speech_probe_is_a_voiced_burst_stamped_at_its_onset() {
        for rate in [16_000.0, 44_100.0, 48_000.0] {
            let probe = Arc::new(Probe::with_stimulus(Stimulus::Speech));
            let mut g = ProbeGen::new(probe.clone(), rate);
            let n = (rate * 1.6) as usize;
            let mut buf = vec![9.0f32; n];
            g.fill(&mut buf, 1_000_000_000);
            let period = (0.8 * rate) as usize;
            let burst = (0.12 * rate) as usize;
            let peak = buf.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            assert!(
                (peak - Probe::AMPLITUDE).abs() < 1e-4,
                "{rate}: peak {peak}"
            );
            // Silence between bursts, the same burst again one period later.
            assert!(buf[burst..period].iter().all(|&x| x == 0.0), "{rate}");
            assert_eq!(buf[..burst], buf[period..period + burst], "{rate}");
            // Stamped at the first sample a recorder would detect, within the 2 ms attack.
            let onset = buf.iter().position(|x| x.abs() > Probe::THRESHOLD).unwrap();
            assert!(onset as f64 <= 0.003 * rate, "{rate}: onset at {onset}");
            assert_eq!(probe.injections.load(Relaxed), 2);
            let want = 1_000_000_000 + ((period + onset) as f64 * 1e9 / rate) as u64;
            assert_eq!(probe.last_inject_ns.load(Relaxed), want, "{rate}");
            // Speech-like voiced burst (with mild breath): far more zero crossings than a slow
            // ramp, far fewer than white noise (~0.5 crossings/sample).
            let zc = buf[..burst]
                .windows(2)
                .filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0))
                .count();
            assert!(
                zc > 20 && zc < burst / 4,
                "{rate}: {zc} zero crossings (burst {burst})"
            );
        }
    }

    #[test]
    fn model_encoding_round_trips() {
        assert_eq!(decode_model(encode_model(None)), None);
        for m in Model::ALL {
            assert_eq!(decode_model(encode_model(Some(m))), Some(m));
        }
    }

    /// The capture stage copies a changed preset into its chain at the next block, and a new stage
    /// starts with the preset already in `Shared` (a stream restart keeps it).
    #[test]
    fn voice_preset_reaches_the_chain_live_and_across_restarts() {
        let sh = shared();
        let mut chain = lite_clean();
        let mut applied = Applied::of(&chain);
        for p in VoicePreset::ALL.into_iter().rev() {
            sh.voice_preset.store(p.to_u8(), Relaxed);
            applied.apply(&mut chain, &sh);
            assert_eq!(chain.voice_preset(), p);
        }
        sh.voice_preset.store(VoicePreset::Warm.to_u8(), Relaxed);
        let (prod, _cons) = RingBuffer::new(RING_CAPACITY);
        let mut cap = CaptureStage::new(48_000.0, lite_clean(), prod, sh.clone()).unwrap();
        assert_eq!(cap.chain.chain.voice_preset(), VoicePreset::Warm);
        sh.voice_preset
            .store(VoicePreset::Broadcast.to_u8(), Relaxed);
        cap.process(256, 0);
        assert_eq!(cap.chain.chain.voice_preset(), VoicePreset::Broadcast);
    }

    /// Fast inline chain for realtime pipeline plumbing tests.
    fn lite_clean() -> Chain {
        Chain::with_model(Model::Oto1LiteClean).unwrap()
    }

    fn shared() -> Arc<Shared> {
        let s = Shared::new(Arc::new(Levels::default()), None);
        // Keep the denoiser out of signal-shape assertions once the real chain lands.
        s.denoise.store(false, Relaxed);
        Arc::new(s)
    }

    #[test]
    fn downmix_averages_mono_and_stereo() {
        // Stale contents of `out` must not leak into the mix.
        let mut out = [9.0; 3];
        downmix([(&[0.1f32, 0.2, 0.3][..], 1)].into_iter(), &mut out);
        assert_eq!(out, [0.1, 0.2, 0.3]);
        // Interleaved stereo.
        let input = [1.0f32, 0.0, 0.5, 0.5, -1.0, 1.0];
        downmix([(&input[..], 2)].into_iter(), &mut out);
        assert_eq!(out, [0.5, 0.5, 0.0]);
        // Non-interleaved stereo: one mono buffer per channel.
        let mut out = [9.0; 2];
        let (l, r) = ([1.0f32, 1.0], [0.0f32, -1.0]);
        downmix([(&l[..], 1), (&r[..], 1)].into_iter(), &mut out);
        assert_eq!(out, [0.5, 0.0]);
    }

    #[test]
    fn downmix_takes_first_channel_of_multichannel_devices() {
        // Interleaved 8-input interface: mic on input 1, noise elsewhere.
        let mut inter = [-0.9f32; 8 * 3];
        for f in 0..3 {
            inter[f * 8] = 0.25 * (f + 1) as f32;
        }
        let mut out = [9.0; 3];
        downmix([(&inter[..], 8)].into_iter(), &mut out);
        assert_eq!(out, [0.25, 0.5, 0.75]);
        // Non-interleaved, 3 mono buffers.
        let (a, b, c) = ([0.5f32, -0.5, 0.25], [1.0f32; 3], [1.0f32; 3]);
        downmix(
            [(&a[..], 1), (&b[..], 1), (&c[..], 1)].into_iter(),
            &mut out,
        );
        assert_eq!(out, [0.5, -0.5, 0.25]);
        // Mixed layout (a stereo buffer then mono ones): still channel 0 of the first buffer.
        let st = [0.1f32, 0.9, 0.2, 0.9, 0.3, 0.9];
        downmix([(&st[..], 2), (&b[..], 1)].into_iter(), &mut out);
        assert_eq!(out, [0.1, 0.2, 0.3]);
        // A leading buffer without data is skipped rather than read.
        downmix([(&[][..], 2), (&a[..], 1)].into_iter(), &mut out);
        assert_eq!(out, [0.5, -0.5, 0.25]);
        // Nothing at all is silence.
        downmix(std::iter::empty(), &mut out);
        assert_eq!(out, [0.0; 3]);
    }

    #[test]
    fn io_frames_scale_with_rate_and_survive_bad_ranges() {
        assert_eq!(scaled_io_frames(256, 48_000.0), 256);
        assert_eq!(scaled_io_frames(256, 16_000.0), 85);
        assert_eq!(scaled_io_frames(256, 44_100.0), 235);
        assert_eq!(scaled_io_frames(128, 96_000.0), 256);
        assert_eq!(scaled_io_frames(128, 0.0), 128);
        assert_eq!(scaled_io_frames(128, f64::NAN), 128);
        assert_eq!(clamp_io_frames(85, 16.0, 4096.0), 85);
        assert_eq!(clamp_io_frames(85, 240.0, 4096.0), 240);
        assert_eq!(clamp_io_frames(512, 16.0, 256.0), 256);
        // min > max, NaN or an empty range must not panic.
        assert_eq!(clamp_io_frames(128, 512.0, 64.0), 128);
        assert_eq!(clamp_io_frames(128, f64::NAN, 64.0), 128);
        assert_eq!(clamp_io_frames(128, 0.0, 0.0), 128);
        assert_eq!(clamp_io_frames(0, 0.0, 1e9), 1);
    }

    #[test]
    fn latency_estimate_counts_the_output_block_once() {
        // 256 in, 128 out at 48 kHz, no device latency, 960-frame chain: the ring target (384)
        // already holds the output block.
        let target = target_fill(256, 48_000.0, 128, 48_000.0);
        let s = estimate_latency_s(256, 0, 48_000.0, 960, target, 0, 48_000.0);
        assert!((s - (256 + 960 + 384) as f64 / 48_000.0).abs() < 1e-12);
    }

    #[test]
    fn capture_survives_non_finite_input() {
        let (prod, mut cons) = RingBuffer::new(1 << 16);
        let mut cap = CaptureStage::new(44_100.0, lite_clean(), prod, shared()).unwrap();
        for block in 0..200 {
            for (i, s) in cap.mono_mut()[..441].iter_mut().enumerate() {
                let k = (block * 441 + i) as f64;
                *s = 0.3 * (2.0 * std::f64::consts::PI * 1000.0 * k / 44_100.0).sin() as f32;
            }
            if block == 20 {
                cap.mono_mut()[7] = f32::NAN;
                cap.mono_mut()[8] = f32::INFINITY;
            }
            cap.process(441, 0);
        }
        let mut out = vec![0.0; cons.slots()];
        cons.pop_entire_slice(&mut out).unwrap();
        assert!(out.iter().all(|s| s.is_finite()));
        let (f, rms) = freq_rms(&out, 48_000.0, 48_000);
        assert!((f - 1000.0).abs() < 2.0, "frequency {f}");
        assert!((rms - 0.3 / 2f64.sqrt()).abs() < 0.01, "rms {rms}");
    }

    #[test]
    fn peak_is_in_dbfs() {
        assert_eq!(peak_dbfs(&[0.0; 4]), -120.0);
        assert!((peak_dbfs(&[0.5, -1.0]) - 0.0).abs() < 1e-6);
        assert!((peak_dbfs(&[0.1]) + 20.0).abs() < 1e-4);
    }

    #[test]
    fn target_fill_matches_documented_default() {
        assert_eq!(target_fill(256, 48_000.0, 128, 48_000.0), 384);
    }

    /// Frequency by zero crossings and RMS, skipping the first `skip` samples.
    fn freq_rms(x: &[f32], rate: f64, skip: usize) -> (f64, f64) {
        let x = &x[skip..];
        let crossings = x.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        let rms = (x.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
        (crossings as f64 * rate / x.len() as f64, rms)
    }

    #[test]
    fn capture_resamples_44k1_to_48k_preserving_pitch_and_level() {
        let (prod, mut cons) = RingBuffer::new(1 << 20);
        let mut cap = CaptureStage::new(44_100.0, lite_clean(), prod, shared()).unwrap();
        let total = 44_100 * 2;
        let mut t = 0usize;
        for block in [441usize, 512, 37, 1000].iter().cycle() {
            if t >= total {
                break;
            }
            let n = (*block).min(total - t);
            for (i, s) in cap.mono_mut()[..n].iter_mut().enumerate() {
                let k = (t + i) as f64;
                *s = 0.3 * (2.0 * std::f64::consts::PI * 1000.0 * k / 44_100.0).sin() as f32;
            }
            cap.process(n, 0);
            t += n;
        }
        let got = cons.slots();
        let expect = total as f64 * 48_000.0 / 44_100.0;
        assert!(
            (got as f64 - expect).abs() < 200.0,
            "got {got} frames, expected ≈{expect}"
        );
        let mut out = vec![0.0; got];
        cons.pop_entire_slice(&mut out).unwrap();
        let (f, rms) = freq_rms(&out, 48_000.0, 2000);
        assert!((f - 1000.0).abs() < 2.0, "frequency {f}");
        assert!((rms - 0.3 / 2f64.sqrt()).abs() < 0.01, "rms {rms}");
    }

    #[test]
    fn capture_at_48k_is_bit_transparent_with_stub_chain_bypassed() {
        let (prod, cons) = RingBuffer::new(4096);
        let mut cap = CaptureStage::new(48_000.0, lite_clean(), prod, shared()).unwrap();
        assert_eq!(cap.latency_frames(), lite_clean().latency());
        for (i, s) in cap.mono_mut()[..100].iter_mut().enumerate() {
            *s = i as f32 / 1000.0;
        }
        cap.process(100, 0);
        assert_eq!(cons.slots(), 100);
    }

    fn run_capture(
        rate: f64,
        block: usize,
        blocks: usize,
        sh: Arc<Shared>,
        source: impl Fn(usize) -> f32,
        mut each: impl FnMut(usize, &Shared),
    ) -> Vec<f32> {
        let (prod, mut cons) = RingBuffer::new(1 << 22);
        let mut cap = CaptureStage::new(rate, lite_clean(), prod, sh.clone()).unwrap();
        let mut k = 0;
        let mut out = Vec::new();
        for b in 0..blocks {
            each(b, &sh);
            for s in &mut cap.mono_mut()[..block] {
                *s = source(k);
                k += 1;
            }
            cap.process(block, 0);
            let n = cons.slots();
            let at = out.len();
            out.resize(at + n, 0.0);
            cons.pop_entire_slice(&mut out[at..]).unwrap();
        }
        out
    }

    fn max_step(x: &[f32]) -> f32 {
        x.windows(2).fold(0.0, |m, w| m.max((w[1] - w[0]).abs()))
    }

    #[test]
    fn bypass_and_strength_reach_the_chain() {
        let audio = oto_dsp::signal::noisy_speech(48_000 * 4, 3);
        let schedule = |b: usize, s: &Shared| {
            let (on, db) = match b {
                0..100 => (true, 24.0),
                100..200 => (true, 12.0),
                200..300 => (false, 24.0),
                300..450 => (true, f32::INFINITY),
                _ => (true, 24.0),
            };
            s.denoise.store(on, Relaxed);
            s.max_atten_bits.store(f32::to_bits(db), Relaxed);
        };
        let src = |k: usize| audio[k];
        let varied = run_capture(48_000.0, 256, 700, shared(), src, schedule);
        let fixed = run_capture(48_000.0, 256, 700, shared(), src, |_, s| {
            s.denoise.store(true, Relaxed);
        });
        let differs = |a: usize, b: usize| (a * 256..b * 256).any(|k| varied[k] != fixed[k]);
        assert!(differs(110, 200) && differs(210, 300) && differs(310, 450));
    }

    #[test]
    fn mute_output_fades_holds_silence_and_unmutes_smoothly() {
        let sh = shared();
        let (mut prod, cons) = RingBuffer::new(RING_CAPACITY);
        let mut out = OutputStage::new(cons, 48_000.0, 300, sh.clone()).unwrap();
        // Under the 100 ms resync threshold, enough for all 20 callbacks.
        prod.push_entire_slice(&[0.5; 4000]).unwrap();
        let mut buf = [0.0f32; 128];
        for _ in 0..4 {
            out.render(&mut buf);
        }
        sh.mute_output.store(true, Release);
        let mut rec = Vec::new();
        for _ in 0..8 {
            out.render(&mut buf);
            rec.extend_from_slice(&buf);
        }
        assert!(sh.mute_silent.load(Acquire));
        assert!(
            rec[480..].iter().all(|&s| s == 0.0),
            "holds silence after 10 ms"
        );
        assert!(max_step(&rec) <= 0.5 / 480.0 + 1e-6);
        sh.mute_output.store(false, Release);
        rec.clear();
        for _ in 0..8 {
            out.render(&mut buf);
            rec.extend_from_slice(&buf);
        }
        assert!(max_step(&rec) <= 0.5 / 480.0 + 1e-6);
        assert!((rec.last().unwrap() - 0.5).abs() < 1e-3);
        // Streams built while muted start silent.
        sh.mute_output.store(true, Release);
        let (mut p2, c2) = RingBuffer::new(RING_CAPACITY);
        p2.push_entire_slice(&[0.5; 2000]).unwrap();
        let mut o2 = OutputStage::new(c2, 48_000.0, 300, sh.clone()).unwrap();
        for _ in 0..4 {
            o2.render(&mut buf);
            assert!(buf.iter().all(|&s| s == 0.0));
        }
    }

    #[test]
    fn trim_on_prime_drops_the_excess_block_before_fading_in() {
        let target = 2048;
        let block = 512;
        let run = |trim: bool| {
            let sh = shared();
            let (mut prod, cons) = RingBuffer::new(RING_CAPACITY);
            let out = OutputStage::new(cons, 48_000.0, target, sh.clone()).unwrap();
            let mut out = if trim { out.trim_on_prime() } else { out };
            // Priming ends a whole block above the target, as with PipeWire's same-clock blocks.
            prod.push_entire_slice(&vec![0.5; target + block]).unwrap();
            let mut buf = [0.0f32; 128];
            out.render(&mut buf);
            sh.fill_frames.load(Relaxed) as usize
        };
        assert_eq!(run(true), target, "excess dropped at once");
        assert_eq!(run(false), target + block, "kept for the drift controller");
    }

    #[test]
    fn stop_fade_ramps_to_silence_and_reports_done() {
        let sh = shared();
        let (mut prod, cons) = RingBuffer::new(RING_CAPACITY);
        let mut out = OutputStage::new(cons, 48_000.0, 300, sh.clone()).unwrap();
        prod.push_entire_slice(&[0.5; 2000]).unwrap();
        let mut buf = [0.0f32; 128];
        for _ in 0..4 {
            out.render(&mut buf);
        }
        assert!(buf.iter().all(|&s| (s - 0.5).abs() < 1e-3));
        sh.stop_fade.store(STOP_FADE_REQUESTED, Release);
        let mut faded = Vec::new();
        for _ in 0..6 {
            out.render(&mut buf);
            faded.extend_from_slice(&buf);
        }
        assert_eq!(sh.stop_fade.load(Acquire), STOP_FADE_DONE);
        // 10 ms at 48 kHz = 480 samples: a ramp, then held silence.
        assert!(faded[479..].iter().all(|&s| s == 0.0));
        assert!(
            max_step(&faded) <= 0.5 / 480.0 + 1e-6,
            "{}",
            max_step(&faded)
        );
        assert!(faded[0] > 0.49);
        // A new stage (the next start) clears the request.
        let (_p, c) = RingBuffer::<f32>::new(16);
        let _next = OutputStage::new(c, 48_000.0, 300, sh.clone()).unwrap();
        assert_eq!(sh.stop_fade.load(Relaxed), STOP_FADE_IDLE);
    }

    struct SimResult {
        mean_fill: f64,
        corr_ppm: f64,
        late_underruns: u64,
        freq: f64,
        rms: f64,
    }

    /// Mic at `48 kHz × (1 + ppm)` in blocks of `in_block`, sink at exactly 48 kHz in blocks
    /// of `out_block`, connected by the real stages and ring. Event-driven simulated time.
    fn simulate(ppm: f64, in_block: usize, out_block: usize, seconds: f64) -> SimResult {
        let sh = shared();
        let (prod, cons) = RingBuffer::new(RING_CAPACITY);
        let mut cap = CaptureStage::new(48_000.0, lite_clean(), prod, sh.clone()).unwrap();
        let target = target_fill(in_block, 48_000.0, out_block, 48_000.0);
        let mut out = OutputStage::new(cons, 48_000.0, target, sh.clone()).unwrap();
        let in_period = in_block as f64 / (48_000.0 * (1.0 + ppm * 1e-6));
        let out_period = out_block as f64 / 48_000.0;
        let (mut tp, mut tc) = (0.0, 0.003);
        let mut phase = 0u64;
        let mut buf = vec![0.0; out_block];
        let (mut fill_sum, mut fill_n, mut corr_sum) = (0.0, 0u64, 0.0);
        let mut underruns_at_settle = None;
        let mut tail = Vec::new();
        while tc < seconds {
            if tp <= tc {
                for s in cap.mono_mut()[..in_block].iter_mut() {
                    // 997 Hz at the *mic's* clock.
                    *s = 0.25
                        * (2.0 * std::f64::consts::PI * 997.0 * phase as f64 / 48_000.0).sin()
                            as f32;
                    phase += 1;
                }
                cap.process(in_block, 0);
                tp += in_period;
            } else {
                out.render(&mut buf);
                if tc > seconds * 0.6 {
                    underruns_at_settle.get_or_insert(sh.underruns.load(Relaxed));
                    fill_sum += sh.fill_frames.load(Relaxed) as f64;
                    corr_sum += sh.correction_ppm.load(Relaxed) as f64;
                    fill_n += 1;
                    if tail.len() < 48_000 * 5 {
                        tail.extend_from_slice(&buf);
                    }
                }
                tc += out_period;
            }
        }
        let (freq, rms) = freq_rms(&tail, 48_000.0, 0);
        SimResult {
            mean_fill: fill_sum / fill_n as f64,
            corr_ppm: corr_sum / fill_n as f64,
            late_underruns: sh.underruns.load(Relaxed) - underruns_at_settle.unwrap(),
            freq,
            rms,
        }
    }

    #[test]
    fn drift_controller_converges_under_clock_mismatch() {
        for (ppm, inb, outb) in [
            (200.0, 256, 128),
            (-200.0, 256, 128),
            (200.0, 480, 512),
            (-200.0, 512, 441),
            (0.0, 256, 256),
        ] {
            let target = target_fill(inb, 48_000.0, outb, 48_000.0) as f64;
            let r = simulate(ppm, inb, outb, 200.0);
            eprintln!(
                "{ppm:+} ppm {inb}/{outb}: fill {:.1}/{target} frames, correction {:.1} ppm, \
                 {:.2} Hz, rms {:.4}",
                r.mean_fill, r.corr_ppm, r.freq, r.rms
            );
            assert!(
                (r.mean_fill - target).abs() < 0.1 * target,
                "{ppm} ppm {inb}/{outb}: mean fill {} vs target {target}",
                r.mean_fill
            );
            // The controller has learned the clock offset (sign: producer fast → consume faster).
            assert!(
                (r.corr_ppm - ppm).abs() < 30.0,
                "{ppm} ppm: correction {}",
                r.corr_ppm
            );
            assert_eq!(
                r.late_underruns, 0,
                "{ppm} ppm {inb}/{outb}: underruns after settling"
            );
            // The tone comes out at its pitch scaled by the sink/mic clock ratio, intact.
            let expect = 997.0 * (1.0 + ppm * 1e-6);
            assert!((r.freq - expect).abs() < 1.0, "{ppm} ppm: freq {}", r.freq);
            assert!(
                (r.rms - 0.25 / 2f64.sqrt()).abs() < 0.01,
                "{ppm} ppm: rms {}",
                r.rms
            );
        }
    }

    #[test]
    fn controller_alone_tracks_offset() {
        // Pure model: fill integrates the rate difference.
        let mut c = DriftController::new(400);
        let mut fill = 400.0;
        let dt = 128.0 / 48_000.0;
        let offset = 200e-6;
        for _ in 0..(120.0 / dt) as usize {
            let corr = c.update(fill, dt);
            fill += 48_000.0 * (offset - corr) * dt;
        }
        assert!((fill - 400.0).abs() < 2.0, "fill {fill}");
    }

    #[test]
    fn output_primes_then_recovers_from_underrun() {
        let sh = shared();
        let (mut prod, cons) = RingBuffer::new(RING_CAPACITY);
        let mut out = OutputStage::new(cons, 48_000.0, 300, sh.clone()).unwrap();
        let mut buf = [1.0f32; 128];
        out.render(&mut buf);
        assert!(buf.iter().all(|&s| s == 0.0), "silence while priming");
        prod.push_entire_slice(&[0.5; 600]).unwrap();
        out.render(&mut buf);
        // Audio re-enters through a short fade, not a step.
        assert!(buf[0].abs() < 0.01, "starts from silence, got {}", buf[0]);
        assert!(
            buf.windows(2)
                .all(|w| w[1] >= w[0] - 1e-6 && w[1] - w[0] < 0.02),
            "fade-in is a smooth ramp"
        );
        out.render(&mut buf);
        assert!(
            buf[32..].iter().all(|&s| (s - 0.5).abs() < 1e-3),
            "plays at full level once faded in"
        );
        for _ in 0..4 {
            out.render(&mut buf);
        }
        assert!(sh.underruns.load(Relaxed) >= 1);
        // Back to priming: silence until the target is reached again.
        prod.push_entire_slice(&[0.5; 100]).unwrap();
        out.render(&mut buf);
        assert!(buf.iter().all(|&s| s == 0.0));
        // And the re-entry fades in again.
        prod.push_entire_slice(&[0.5; 600]).unwrap();
        out.render(&mut buf);
        assert!(
            buf[0].abs() < 0.01 && buf[127] > 0.3,
            "{} {}",
            buf[0],
            buf[127]
        );
    }

    struct StallResult {
        /// Underruns counted after the stall ended.
        underruns: u64,
        resyncs: u64,
        /// Seconds after the stall until the fill stayed within 5 ms of the target.
        cleared_after: f64,
        /// Lowest fill seen at an output callback after the stall, frames.
        min_fill: f64,
        /// Largest sample-to-sample step in the output after the stall.
        max_step: f32,
        /// Mean correction and fill over the last second.
        corr_ppm: f64,
        mean_fill: f64,
        target: f64,
    }

    /// Steady 256/128 streams with the mic 50 ppm fast; at 10 s the output misses callbacks for
    /// `stall_s` while the mic keeps delivering, then `after_s` more seconds of steady running.
    fn simulate_stall(stall_s: f64, after_s: f64) -> StallResult {
        const PPM: f64 = 50.0;
        let (in_block, out_block) = (256usize, 128usize);
        let sh = shared();
        let (prod, cons) = RingBuffer::new(RING_CAPACITY);
        let mut cap = CaptureStage::new(48_000.0, lite_clean(), prod, sh.clone()).unwrap();
        let target = target_fill(in_block, 48_000.0, out_block, 48_000.0);
        let mut out = OutputStage::new(cons, 48_000.0, target, sh.clone()).unwrap();
        let in_period = in_block as f64 / (48_000.0 * (1.0 + PPM * 1e-6));
        let out_period = out_block as f64 / 48_000.0;
        let stall_at = 10.0;
        let resume = stall_at + stall_s;
        let end = resume + after_s;
        let (mut tp, mut tc) = (0.0, 0.003);
        let mut phase = 0u64;
        let mut buf = vec![0.0; out_block];
        let mut stalled = false;
        let mut underruns_at_resume = 0;
        let mut r = StallResult {
            underruns: 0,
            resyncs: 0,
            cleared_after: 0.0,
            min_fill: f64::MAX,
            max_step: 0.0,
            corr_ppm: 0.0,
            mean_fill: 0.0,
            target: target as f64,
        };
        let mut last = 0.0f32;
        let (mut n_tail, mut corr_sum, mut fill_sum) = (0u64, 0.0, 0.0);
        while tc < end {
            if tp <= tc {
                for s in cap.mono_mut()[..in_block].iter_mut() {
                    *s = 0.25
                        * (2.0 * std::f64::consts::PI * 300.0 * phase as f64 / 48_000.0).sin()
                            as f32;
                    phase += 1;
                }
                cap.process(in_block, 0);
                tp += in_period;
                continue;
            }
            if !stalled && tc >= stall_at {
                stalled = true;
                assert_eq!(sh.resyncs.load(Relaxed), 0, "no resync in steady state");
                underruns_at_resume = sh.underruns.load(Relaxed);
                tc += stall_s;
                continue;
            }
            out.render(&mut buf);
            if stalled {
                let fill = sh.fill_frames.load(Relaxed) as f64;
                r.min_fill = r.min_fill.min(fill);
                if (fill - target as f64).abs() > 240.0 {
                    r.cleared_after = tc + out_period - resume;
                }
                for &s in &buf {
                    r.max_step = r.max_step.max((s - last).abs());
                    last = s;
                }
                if tc > end - 1.0 {
                    corr_sum += sh.correction_ppm.load(Relaxed) as f64;
                    fill_sum += fill;
                    n_tail += 1;
                }
            } else {
                last = *buf.last().unwrap();
            }
            tc += out_period;
        }
        r.underruns = sh.underruns.load(Relaxed) - underruns_at_resume;
        r.resyncs = sh.resyncs.load(Relaxed);
        r.corr_ppm = corr_sum / n_tail as f64;
        r.mean_fill = fill_sum / n_tail as f64;
        r
    }

    /// A long output stall overfills the ring past `MAX_EXCESS`. The resync must leave the
    /// controller looking at the fill that remains: seeded with the pre-drop fill it pins at
    /// maximum correction and runs the ring dry a few seconds later.
    #[test]
    fn resync_after_long_stall_does_not_cause_a_follow_on_underrun() {
        let r = simulate_stall(0.3, 10.0);
        eprintln!(
            "0.3 s stall: {} resyncs, cleared after {:.2} s, min fill {}, correction {:.1} ppm",
            r.resyncs, r.cleared_after, r.min_fill, r.corr_ppm
        );
        assert!(r.resyncs >= 1, "the stale audio was dropped");
        assert_eq!(r.underruns, 0, "no underrun or re-prime after the resync");
        assert!(r.min_fill >= 128.0, "min fill {}", r.min_fill);
        assert!(r.cleared_after < 5.0, "cleared after {} s", r.cleared_after);
        assert!(
            (r.mean_fill - r.target).abs() < 0.1 * r.target,
            "fill {} vs target {}",
            r.mean_fill,
            r.target
        );
        // Back to tracking the 50 ppm clock offset, nowhere near the 2000 ppm clamp.
        assert!(
            (r.corr_ppm - 50.0).abs() < 100.0,
            "correction {}",
            r.corr_ppm
        );
    }

    /// A 50 ms stall leaves +50 ms in the ring, below the hard resync threshold. Bleeding that
    /// at 2000 ppm would take ~25 s; it must clear within a few seconds, without swinging below
    /// what one output block needs and without a click.
    #[test]
    fn moderate_excess_clears_quickly_without_undershoot() {
        let r = simulate_stall(0.05, 10.0);
        eprintln!(
            "50 ms stall: {} resyncs, cleared after {:.2} s, min fill {}, correction {:.1} ppm, \
             max step {:.4}",
            r.resyncs, r.cleared_after, r.min_fill, r.corr_ppm, r.max_step
        );
        assert_eq!(r.underruns, 0);
        assert!(r.cleared_after < 3.0, "cleared after {} s", r.cleared_after);
        assert!(r.min_fill >= 128.0, "min fill {}", r.min_fill);
        assert!(
            (r.mean_fill - r.target).abs() < 0.1 * r.target,
            "fill {} vs target {}",
            r.mean_fill,
            r.target
        );
        assert!(
            (r.corr_ppm - 50.0).abs() < 100.0,
            "correction {}",
            r.corr_ppm
        );
        // The trim is faded: a 300 Hz tone at 0.25 moves at most ~0.01 per sample, and the
        // 3 ms fades add little to that. A hard cut would step by up to 0.5.
        assert!(r.max_step < 0.03, "largest output step {}", r.max_step);
    }

    /// A small excess (5 ms) is bled by the controller alone, with no drop.
    #[test]
    fn small_excess_is_bled_without_a_drop_or_windup() {
        let r = simulate_stall(0.005, 12.0);
        eprintln!(
            "5 ms stall: {} resyncs, cleared after {:.2} s, min fill {}, mean fill {:.1}, \
             correction {:.1} ppm",
            r.resyncs, r.cleared_after, r.min_fill, r.mean_fill, r.corr_ppm
        );
        assert_eq!(r.resyncs, 0);
        assert_eq!(r.underruns, 0);
        assert!(r.min_fill >= 128.0, "min fill {}", r.min_fill);
        assert!(r.cleared_after < 6.0, "cleared after {} s", r.cleared_after);
        assert!(
            (r.mean_fill - r.target).abs() < 0.1 * r.target,
            "fill {} vs target {}",
            r.mean_fill,
            r.target
        );
        // Settling on the 50 ppm offset again, far from the 2000 ppm clamp.
        assert!(
            (r.corr_ppm - 50.0).abs() < 200.0,
            "correction {}",
            r.corr_ppm
        );
    }

    #[test]
    fn integrator_does_not_wind_up_while_saturated() {
        // 20 s pinned far above target, then back at target: the correction must drop to
        // (near) zero at once instead of staying high from a wound-up integrator.
        let mut c = DriftController::new(400);
        let dt = 128.0 / 48_000.0;
        c.update(400.0, dt);
        let mut corr = 0.0;
        for _ in 0..(20.0 / dt) as usize {
            corr = c.update(3000.0, dt);
        }
        assert_eq!(corr, DriftController::MAX_CORR);
        c.reseed(400.0);
        let corr = c.update(400.0, dt);
        assert!(corr.abs() < 20e-6, "correction after saturation {corr}");
    }
}
