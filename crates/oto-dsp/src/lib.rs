//! Oto's signal chain: everything that touches samples and nothing that touches devices.
//!
//! Rules for this crate: no allocation, locking or syscalls on the processing path, so it is
//! safe to call from a realtime audio callback.

mod bench;
#[cfg(feature = "dfn3")]
mod dfn3;
pub mod enhance;
pub mod filters;
#[cfg(feature = "nearfield")]
mod nearfield;
#[cfg(feature = "onnx")]
mod onnx;
#[cfg(feature = "oto1")]
pub mod oto1;
mod rnnoise;
pub mod signal;

pub use bench::{BENCH_BLOCK, BenchReport, bench, try_bench};
#[cfg(feature = "dfn3")]
pub use dfn3::DeepFilterNet3;
pub use enhance::{VoiceEnhancer, VoicePreset};
#[cfg(feature = "nearfield")]
pub use nearfield::Nearfield;
#[cfg(feature = "onnx")]
pub use onnx::DpdfNet;
#[cfg(feature = "fastenhancer")]
pub use onnx::FastEnhancer;
#[cfg(feature = "oto1")]
pub use oto1::Oto1;
pub use rnnoise::RnNoise;

use filters::{Delay, HighPass, Limiter};

/// The sample rate the whole pipeline runs at. Devices at other rates are resampled at the edges.
pub const SAMPLE_RATE: u32 = 48_000;

/// High-pass corner of the chain, in Hz.
pub const HIGH_PASS_HZ: f32 = 80.0;
/// Limiter ceiling of the chain, in dBFS.
pub const LIMITER_CEILING_DB: f32 = -1.0;

/// Largest input magnitude the chain accepts (+40 dBFS); anything beyond is clamped on entry.
/// Real devices stay within ±1.0, so this only catches garbage before it can overflow a filter
/// or a model.
pub const MAX_INPUT: f32 = 100.0;

/// Makes a block safe to feed to filters and models: NaN and ±infinity become 0.0 and the rest
/// is clamped to ±[`MAX_INPUT`]. One non-finite sample would otherwise stick in recursive state
/// (filters, the model's GRUs) and silence everything after it. Allocation-free.
pub fn sanitize(buf: &mut [f32]) {
    for s in buf {
        *s = if s.is_finite() {
            s.clamp(-MAX_INPUT, MAX_INPUT)
        } else {
            0.0
        };
    }
}

/// A streaming mono denoiser that consumes and produces fixed-size frames.
pub trait Denoiser: Send {
    /// Samples per frame (the model's hop size), e.g. 480 for 10 ms at 48 kHz.
    fn frame_size(&self) -> usize;
    /// Delay the model itself adds, in samples (window overlap plus lookahead).
    fn latency(&self) -> usize;
    /// Process exactly one frame. Both slices are `frame_size()` long.
    fn process_frame(&mut self, input: &[f32], output: &mut [f32]);
    /// Drop internal state, e.g. after a device change or a long gap.
    fn reset(&mut self) {}
    /// Limit how far the model may attenuate, in dB (`f32::INFINITY` = no limit). Return `true`
    /// if the model applies the limit itself; `false` (the default) makes [`Chain`] apply it as
    /// a dry-mix floor instead.
    fn set_max_attenuation_db(&mut self, _db: f32) -> bool {
        false
    }
    /// Fault injection for tests and `oto fault-check`: make the next `frames` inferences fail
    /// the way a real runtime error would. Returns `false` if the model has no such hook.
    #[doc(hidden)]
    fn inject_fault(&mut self, _frames: u32) -> bool {
        false
    }
    /// Whether the most recent `process_frame` hit an inference error (cleared on the next
    /// successful frame or `reset`).
    fn last_frame_failed(&self) -> bool {
        false
    }
    /// The model's probability (0..1) that the target voice is present in the most recent
    /// frame, if it estimates one (Oto-1 does). Gates the [`VoiceEnhancer`]'s auto-gain.
    fn target_presence(&self) -> Option<f32> {
        None
    }
}

impl<D: Denoiser + ?Sized> Denoiser for Box<D> {
    fn frame_size(&self) -> usize {
        (**self).frame_size()
    }
    fn latency(&self) -> usize {
        (**self).latency()
    }
    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) {
        (**self).process_frame(input, output)
    }
    fn reset(&mut self) {
        (**self).reset()
    }
    fn set_max_attenuation_db(&mut self, db: f32) -> bool {
        (**self).set_max_attenuation_db(db)
    }
    fn inject_fault(&mut self, frames: u32) -> bool {
        (**self).inject_fault(frames)
    }
    fn last_frame_failed(&self) -> bool {
        (**self).last_frame_failed()
    }
    fn target_presence(&self) -> Option<f32> {
        (**self).target_presence()
    }
}

/// Copies input to output. The baseline for latency and CPU measurements.
pub struct Passthrough {
    frame: usize,
}

impl Passthrough {
    pub fn new(frame: usize) -> Self {
        Self { frame }
    }
}

impl Denoiser for Passthrough {
    fn frame_size(&self) -> usize {
        self.frame
    }
    fn latency(&self) -> usize {
        0
    }
    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) {
        output.copy_from_slice(input);
    }
}

/// Lets a fixed-frame [`Denoiser`] run inside callbacks of any block size.
///
/// Audio hosts hand us whatever block size they like (PipeWire's quantum can change at runtime),
/// while models need exact frames. This adds exactly one frame of delay and never allocates
/// after construction.
pub struct FrameAdapter<D: Denoiser> {
    denoiser: D,
    inbuf: Box<[f32]>,
    outbuf: Box<[f32]>,
    pos: usize,
}

impl<D: Denoiser> FrameAdapter<D> {
    pub fn new(denoiser: D) -> Self {
        let n = denoiser.frame_size();
        assert!(n > 0, "frame size must be non-zero");
        Self {
            denoiser,
            inbuf: vec![0.0; n].into(),
            outbuf: vec![0.0; n].into(),
            pos: 0,
        }
    }

    /// Total delay in samples: the adapter's one frame plus the model's own.
    pub fn latency(&self) -> usize {
        self.inbuf.len() + self.denoiser.latency()
    }

    /// Process a block of any length. `input` and `output` must be the same length.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        debug_assert_eq!(input.len(), output.len());
        for (x, y) in input.iter().zip(output.iter_mut()) {
            *y = self.tick(*x);
        }
    }

    /// [`process`](Self::process), in place.
    pub fn process_in_place(&mut self, buf: &mut [f32]) {
        for s in buf {
            *s = self.tick(*s);
        }
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.outbuf[self.pos];
        self.inbuf[self.pos] = x;
        self.pos += 1;
        if self.pos == self.inbuf.len() {
            self.denoiser.process_frame(&self.inbuf, &mut self.outbuf);
            self.pos = 0;
        }
        y
    }

    pub fn denoiser(&self) -> &D {
        &self.denoiser
    }

    pub fn denoiser_mut(&mut self) -> &mut D {
        &mut self.denoiser
    }

    pub fn reset(&mut self) {
        self.inbuf.fill(0.0);
        self.outbuf.fill(0.0);
        self.pos = 0;
        self.denoiser.reset();
    }

    /// Silence the rest of the frame already computed and not yet played.
    fn drop_pending_output(&mut self) {
        self.outbuf[self.pos..].fill(0.0);
    }
}

/// Which denoising model a [`Chain`] runs.
///
/// The default is Oto-1 Clean wherever its weights are compiled in (the `oto1` feature, on by
/// default, on any non-wasm32 target), else DeepFilterNet3 with the `dfn3` feature, else
/// RNNoise. Measured with [`bench`] on an M2 Pro (release, 20 s): RNNoise
/// p50 43 µs / p99 50 µs per 10 ms block, 0.44% of a core, 20 ms chain latency; DeepFilterNet3
/// p50 730 µs / p99 810–900 µs, 6.5% of a core, 40 ms chain latency, and it allocates per
/// frame. With ~11 ms of macOS loopback plus device buffers on top, only RNNoise fits the
/// 50 ms end-to-end budget (and the 35 ms stretch); DFN3 lands near 55–65 ms. Re-run with
/// `cargo test -p oto-dsp --release --features dfn3 -- --ignored --nocapture bench_all`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Model {
    /// RNNoise via `nnnoiseless` (BSD-3-Clause). Always available.
    #[cfg_attr(all(not(oto1_embedded), not(feature = "dfn3")), default)]
    RNNoise,
    /// DeepFilterNet3 via `libDF` + `tract`. Needs the `dfn3` cargo feature.
    #[cfg_attr(all(not(oto1_embedded), feature = "dfn3"), default)]
    DeepFilterNet3,
    /// DPDFNet-2 (48 kHz) via ONNX Runtime. Needs the `onnx` cargo feature.
    DpdfNet,
    /// FastEnhancer-S (48 kHz) via ONNX Runtime. Needs the `fastenhancer` cargo feature. Weights
    /// licence unstated upstream: for local evaluation, not cleared to ship.
    FastEnhancer,
    /// Nearfield v2.3 `fast` (16 kHz, resampled) via ONNX Runtime: Voice Isolation, which also
    /// removes background voices. Needs the `nearfield` cargo feature (not in releases until
    /// its Phase 2 gates and provenance clear). Fails closed (see [`Model::is_isolating`]).
    Nearfield,
    /// Oto-1 Clean: our own 48 kHz model on the pure-Rust kernel (`oto1`), weights compiled in.
    /// Removes noise, keeps every voice. Needs the `oto1` feature on a non-wasm32 target.
    #[cfg_attr(oto1_embedded, default)]
    Oto1Clean,
    /// Oto-1 Isolate: the same network trained to also remove background voices. Fails closed
    /// (see [`Model::is_isolating`]). Needs the `oto1` feature on a non-wasm32 target.
    Oto1Isolate,
    /// Oto-1 Lite Clean: smaller, faster 374K-param Oto-1 Clean model for lower CPU usage.
    /// Needs the `oto1` feature on a non-wasm32 target.
    Oto1LiteClean,
    /// Oto-1 Lite Isolate: smaller, faster 374K-param Oto-1 Isolate model. Fails closed
    /// (see [`Model::is_isolating`]). Needs the `oto1` feature on a non-wasm32 target.
    Oto1LiteIsolate,
}

impl Model {
    pub const ALL: [Model; 9] = [
        Model::RNNoise,
        Model::DeepFilterNet3,
        Model::DpdfNet,
        Model::FastEnhancer,
        Model::Nearfield,
        Model::Oto1Clean,
        Model::Oto1Isolate,
        Model::Oto1LiteClean,
        Model::Oto1LiteIsolate,
    ];

    /// Whether the model removes background *voices* (Voice Isolation), not just noise.
    ///
    /// Such a chain fails closed: while denoising is on, the raw mic never reaches the output,
    /// not as a strength floor, not during warm-up and (in the engine) not when the worker
    /// starves or restarts. Silence is output instead. Explicit bypass still passes the mic.
    pub fn is_isolating(self) -> bool {
        matches!(
            self,
            Model::Nearfield | Model::Oto1Isolate | Model::Oto1LiteIsolate
        )
    }

    /// Whether this build can run the model.
    pub fn available(self) -> bool {
        match self {
            Model::RNNoise => true,
            Model::DeepFilterNet3 => cfg!(feature = "dfn3"),
            Model::DpdfNet => cfg!(feature = "onnx"),
            Model::FastEnhancer => cfg!(feature = "fastenhancer"),
            Model::Nearfield => cfg!(feature = "nearfield"),
            // The weights are only compiled in off wasm32 (build.rs): `oto-wasm` loads its own.
            Model::Oto1Clean
            | Model::Oto1Isolate
            | Model::Oto1LiteClean
            | Model::Oto1LiteIsolate => cfg!(oto1_embedded),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Model::RNNoise => "RNNoise",
            Model::DeepFilterNet3 => "DeepFilterNet3",
            Model::DpdfNet => "DPDFNet-2",
            Model::FastEnhancer => "FastEnhancer-S",
            Model::Nearfield => "Nearfield",
            Model::Oto1Clean => "Oto-1 Clean",
            Model::Oto1Isolate => "Oto-1 Isolate",
            Model::Oto1LiteClean => "Oto-1 Lite Clean",
            Model::Oto1LiteIsolate => "Oto-1 Lite Isolate",
        }
    }

    fn build(self) -> Result<Box<dyn Denoiser>, String> {
        match self {
            Model::RNNoise => Ok(Box::new(RnNoise::new())),
            #[cfg(feature = "dfn3")]
            Model::DeepFilterNet3 => Ok(Box::new(DeepFilterNet3::new()?)),
            #[cfg(not(feature = "dfn3"))]
            Model::DeepFilterNet3 => {
                Err("DeepFilterNet3 is not in this build (enable the `dfn3` feature)".into())
            }
            #[cfg(feature = "onnx")]
            Model::DpdfNet => Ok(Box::new(DpdfNet::new()?)),
            #[cfg(not(feature = "onnx"))]
            Model::DpdfNet => {
                Err("DPDFNet-2 is not in this build (enable the `onnx` feature)".into())
            }
            #[cfg(feature = "fastenhancer")]
            Model::FastEnhancer => Ok(Box::new(FastEnhancer::new()?)),
            #[cfg(not(feature = "fastenhancer"))]
            Model::FastEnhancer => Err(
                "FastEnhancer-S is not in this build (enable the `fastenhancer` feature)".into(),
            ),
            #[cfg(feature = "nearfield")]
            Model::Nearfield => Ok(Box::new(Nearfield::new()?)),
            #[cfg(not(feature = "nearfield"))]
            Model::Nearfield => {
                Err("Nearfield is not in this build (enable the `nearfield` feature)".into())
            }
            #[cfg(oto1_embedded)]
            Model::Oto1Clean => Ok(Box::new(Oto1::embedded_clean()?)),
            #[cfg(oto1_embedded)]
            Model::Oto1Isolate => Ok(Box::new(Oto1::embedded_isolate()?)),
            #[cfg(oto1_embedded)]
            Model::Oto1LiteClean => Ok(Box::new(Oto1::embedded_lite_clean()?)),
            #[cfg(oto1_embedded)]
            Model::Oto1LiteIsolate => Ok(Box::new(Oto1::embedded_lite_isolate()?)),
            #[cfg(not(oto1_embedded))]
            Model::Oto1Clean
            | Model::Oto1Isolate
            | Model::Oto1LiteClean
            | Model::Oto1LiteIsolate => Err(format!(
                "{} is not in this build (enable the `oto1` feature; its weights are not \
                 embedded on wasm32)",
                self.name()
            )),
        }
    }
}

/// The denoise stage as the [`FrameAdapter`] sees it: the model plus bypass, silence skipping,
/// the strength floor and click-free transitions between them.
///
/// A delay line keeps a dry copy aligned with the model's output, so latency is the same
/// whether the model runs or not, and the dry signal is available for the strength floor.
///
/// A fail-closed stage ([`Model::is_isolating`]) never lets that dry copy into the output while
/// it is enabled: no strength floor, and warm-up and enable ramps start from silence. Only an
/// explicit bypass (`enabled == false`) plays the dry signal.
struct Stage {
    model: Box<dyn Denoiser>,
    fail_closed: bool,
    dry: Delay,
    dry_buf: Box<[f32]>,
    wet_buf: Box<[f32]>,
    enabled: bool,
    /// Whether the model applies the attenuation limit itself.
    native_limit: bool,
    /// Target and current share of dry signal mixed into the model output (strength floor).
    floor: f32,
    floor_now: f32,
    /// Current share of the denoised path in the output; ramps 0 ↔ 1 over one frame.
    wet_gain: f32,
    /// Frames the model must run before its output is trusted after being idle.
    warmup: usize,
    warmup_frames: usize,
    silent_frames: usize,
    /// Consecutive all-zero frames after which inference stops; by then dry and model tails
    /// are both exactly flushed.
    skip_after: usize,
    inferences: u64,
    /// No frame processed since construction or reset.
    fresh: bool,
    /// The model's target presence for the frame this stage last produced (`None` when the
    /// model did not run for it, is bypassed, or has no estimate).
    presence: Option<f32>,
}

impl Stage {
    fn new(model: Box<dyn Denoiser>, fail_closed: bool) -> Self {
        let n = model.frame_size();
        let lat = model.latency();
        let settle = lat.div_ceil(n) + 1;
        Self {
            dry: Delay::new(lat),
            dry_buf: vec![0.0; n].into(),
            wet_buf: vec![0.0; n].into(),
            enabled: true,
            native_limit: false,
            floor: 0.0,
            floor_now: 0.0,
            wet_gain: 1.0,
            warmup: 0,
            warmup_frames: settle,
            silent_frames: 0,
            skip_after: settle,
            inferences: 0,
            fresh: true,
            presence: None,
            model,
            fail_closed,
        }
    }

    fn set_enabled(&mut self, enabled: bool) {
        if self.fresh {
            // Nothing processed since construction or reset: no transition to smooth.
            self.wet_gain = if enabled { 1.0 } else { 0.0 };
        } else if enabled && !self.enabled && self.wet_gain == 0.0 {
            // The model sat idle; let it re-converge on live audio before we listen to it.
            self.warmup = self.warmup_frames;
        }
        self.enabled = enabled;
    }

    fn set_max_attenuation_db(&mut self, db: f32) {
        let db = if db.is_nan() {
            f32::INFINITY
        } else {
            db.max(0.0)
        };
        self.native_limit = self.model.set_max_attenuation_db(db);
        // Fail closed: the floor is dry signal, which carries the voices being removed.
        self.floor = if self.fail_closed || self.native_limit || db.is_infinite() {
            0.0
        } else {
            10f32.powf(-db / 20.0)
        };
    }
}

impl Denoiser for Stage {
    fn frame_size(&self) -> usize {
        self.dry_buf.len()
    }

    fn latency(&self) -> usize {
        self.model.latency()
    }

    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) {
        let n = input.len();
        self.fresh = false;
        self.dry.process(input, &mut self.dry_buf);

        if input.iter().all(|&x| x == 0.0) {
            self.silent_frames = self.silent_frames.saturating_add(1);
        } else {
            self.silent_frames = 0;
        }
        let skipping = self.silent_frames > self.skip_after;
        let target = if self.enabled && self.warmup == 0 {
            1.0
        } else {
            0.0
        };
        let run = !skipping && (self.enabled || self.wet_gain > 0.0);

        self.presence = None;
        if run {
            self.model.process_frame(input, &mut self.wet_buf);
            self.inferences += 1;
            if self.enabled {
                self.warmup = self.warmup.saturating_sub(1);
                self.presence = self.model.target_presence();
            }
        } else if skipping {
            // Input, dry tail and model tail are all zero by now; so is the output.
            output.fill(0.0);
            self.wet_gain = target;
            self.floor_now = self.floor;
            return;
        } else {
            self.wet_buf.copy_from_slice(&self.dry_buf);
        }

        // Ramp wet gain and floor linearly across the frame: no clicks on toggles or strength.
        let step = 1.0 / n as f32;
        let g_step = (target - self.wet_gain) * step;
        let f_step = (self.floor - self.floor_now) * step;
        let (mut g, mut f) = (self.wet_gain, self.floor_now);
        if self.fail_closed && self.enabled {
            // Fail closed: the model's output against silence, never against the dry signal
            // (warm-up holds silence, enabling ramps up from it). The floor is always 0 here.
            for (y, &w) in output.iter_mut().zip(&*self.wet_buf) {
                g += g_step;
                *y = w * g;
            }
        } else {
            for ((y, &d), &w) in output.iter_mut().zip(&*self.dry_buf).zip(&*self.wet_buf) {
                g += g_step;
                f += f_step;
                let wet = w + (d - w) * f;
                *y = d + (wet - d) * g;
            }
        }
        self.wet_gain = target;
        self.floor_now = self.floor;
    }

    /// Resets the model too, which may allocate.
    fn reset(&mut self) {
        self.model.reset();
        self.dry.reset();
        self.silent_frames = 0;
        self.warmup = 0;
        self.wet_gain = if self.enabled { 1.0 } else { 0.0 };
        self.fresh = true;
        self.floor_now = self.floor;
        self.presence = None;
    }
}

/// The full signal chain: high-pass (80 Hz) → denoise → voice enhancer → limiter (−1 dBFS).
///
/// Mono, 48 kHz, any block size, in place. `process`, `set_enabled`, `set_max_attenuation_db`
/// and `set_voice_preset` never allocate with RNNoise or Oto-1 (DeepFilterNet3's libDF/tract
/// allocate inside inference). Construction and [`reset`](Self::reset) allocate.
///
/// - **High-pass**: 4th-order Butterworth at 80 Hz, zero latency.
/// - **Denoise**: the model behind a [`FrameAdapter`]. Disabled = dry signal through a matching
///   delay, so latency never changes and toggling crossfades over one 10 ms frame. Inference
///   also stops after a few frames of exact digital silence.
/// - **Strength**: [`set_max_attenuation_db`](Self::set_max_attenuation_db). DeepFilterNet3
///   limits natively. RNNoise has no such control, so the chain mixes the aligned dry signal
///   back in at `10^(-dB/20)`: noise is never pulled down by more than the limit, at the cost
///   of also leaving that much of the noise's original colour.
/// - **Voice enhancer**: [`VoiceEnhancer`], off by default
///   ([`set_voice_preset`](Self::set_voice_preset)). EQ, auto-gain gated by the model's target
///   presence (Oto-1) or by level, and a gentle compressor. Zero latency.
/// - **Limiter**: instant-attack, 50 ms release peak limiter at −1 dBFS, zero latency.
pub struct Chain {
    model: Model,
    hp: HighPass,
    denoise: FrameAdapter<Stage>,
    enhancer: VoiceEnhancer,
    limiter: Limiter,
    enabled: bool,
    max_attenuation_db: f32,
}

impl Chain {
    /// Build the chain at [`SAMPLE_RATE`] with the default [`Model`]. Allocates; call off the
    /// realtime thread.
    pub fn new() -> Self {
        Self::with_model(Model::default()).expect("the default model is always available")
    }

    /// Build the chain with a specific model. Fails if the model is not compiled in or does not
    /// load. Allocates; call off the realtime thread.
    pub fn with_model(model: Model) -> Result<Self, String> {
        let sr = SAMPLE_RATE as f32;
        let mut chain = Self {
            model,
            hp: HighPass::new(sr as f64, HIGH_PASS_HZ as f64),
            denoise: FrameAdapter::new(Stage::new(model.build()?, model.is_isolating())),
            enhancer: VoiceEnhancer::new(sr),
            limiter: Limiter::new(sr, LIMITER_CEILING_DB, 50.0),
            enabled: true,
            max_attenuation_db: 24.0,
        };
        chain.set_max_attenuation_db(chain.max_attenuation_db);
        Ok(chain)
    }

    /// A chain around any [`Denoiser`], reported as `model` (whose [`Model::is_isolating`]
    /// decides whether it fails closed). For fault-injection tests and mocks; not a stable API.
    #[doc(hidden)]
    pub fn with_denoiser(model: Model, denoiser: Box<dyn Denoiser>) -> Self {
        let sr = SAMPLE_RATE as f32;
        let mut chain = Self {
            model,
            hp: HighPass::new(sr as f64, HIGH_PASS_HZ as f64),
            denoise: FrameAdapter::new(Stage::new(denoiser, model.is_isolating())),
            enhancer: VoiceEnhancer::new(sr),
            limiter: Limiter::new(sr, LIMITER_CEILING_DB, 50.0),
            enabled: true,
            max_attenuation_db: 24.0,
        };
        chain.set_max_attenuation_db(chain.max_attenuation_db);
        chain
    }

    /// The model this chain runs.
    pub fn model(&self) -> Model {
        self.model
    }

    /// Whether this chain fails closed ([`Model::is_isolating`]): while enabled, the raw input
    /// never reaches the output. Callers that buffer around the chain (the engine's DSP
    /// worker) must then fill gaps with silence, not with the dry signal.
    pub fn is_fail_closed(&self) -> bool {
        self.denoise.denoiser().fail_closed
    }

    /// Whether the model's most recent inference failed (cleared on the next successful frame
    /// or `reset`).
    pub fn last_inference_failed(&self) -> bool {
        self.denoise.denoiser().model.last_frame_failed()
    }

    /// Fault injection: make the model's next `frames` inferences fail like a runtime error.
    /// Returns `false` if the model has no such hook. Not a stable API.
    #[doc(hidden)]
    pub fn inject_inference_error(&mut self, frames: u32) -> bool {
        self.denoise.denoiser_mut().model.inject_fault(frames)
    }

    /// When `false`, denoising is bypassed (high-pass and limiter still run) and no inference runs.
    pub fn set_enabled(&mut self, enabled: bool) {
        if enabled && !self.enabled && self.is_fail_closed() {
            // Up to one frame of bypassed (dry) output is still buffered: drop it and clear
            // post-denoise filter/limiter history so dry audio cannot ring out of EQ biquads
            // once isolation is switched back on.
            self.denoise.drop_pending_output();
            self.enhancer.reset();
            self.limiter.reset();
        }
        self.enabled = enabled;
        self.denoise.denoiser_mut().set_enabled(enabled);
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Strength: the most the denoiser may attenuate any band, in dB. `f32::INFINITY` = no limit.
    pub fn set_max_attenuation_db(&mut self, db: f32) {
        self.max_attenuation_db = db;
        self.denoise.denoiser_mut().set_max_attenuation_db(db);
    }

    pub fn max_attenuation_db(&self) -> f32 {
        self.max_attenuation_db
    }

    /// Voice shaping after the denoiser ([`VoicePreset::Off`] by default). Realtime-safe and
    /// click-free; latency does not change.
    pub fn set_voice_preset(&mut self, preset: VoicePreset) {
        self.enhancer.set_preset(preset);
    }

    pub fn voice_preset(&self) -> VoicePreset {
        self.enhancer.preset()
    }

    /// The model's target-voice presence (0..1) for the audio now leaving the denoiser, if the
    /// model estimates one and ran for it (Oto-1 does; `None` while bypassed or idle).
    pub fn target_presence(&self) -> Option<f32> {
        self.denoise.denoiser().presence
    }

    /// Delay the chain adds, in samples at [`SAMPLE_RATE`]. Constant for a given model, whether
    /// enabled or not: one frame of buffering plus the model's own delay.
    pub fn latency(&self) -> usize {
        self.denoise.latency()
    }

    /// Do this thread's one-time setup now, so later `process` calls on it never allocate.
    ///
    /// `nnnoiseless` caches its FFT plans and scratch buffers per thread, so the first model
    /// frame on any new thread allocates (and plans FFTs, ~1 ms). Call this once on the thread
    /// that will run [`process`](Self::process), before audio flows, e.g. at the top of the
    /// first audio callback or when a dedicated DSP thread starts. It runs the model on one
    /// frame of silence, which right after construction or `reset` changes nothing audible;
    /// mid-stream it would drop a frame of the model's history, so do not call it per callback.
    pub fn prime(&mut self) {
        let stage = self.denoise.denoiser_mut();
        let n = stage.wet_buf.len();
        // Borrow the dry buffer as an all-zero input; the next frame overwrites it anyway.
        stage.dry_buf.fill(0.0);
        stage
            .model
            .process_frame(&stage.dry_buf[..n], &mut stage.wet_buf);
    }

    /// Model frames run so far. Lets callers verify that bypass and silence really idle.
    pub fn inference_frames(&self) -> u64 {
        self.denoise.denoiser().inferences
    }

    /// Process one block in place. Non-finite input samples are treated as silence (see
    /// [`sanitize`]), so a glitching device cannot poison the filters or the model.
    pub fn process(&mut self, buf: &mut [f32]) {
        sanitize(buf);
        self.hp.process(buf);
        if self.enhancer.is_active() {
            // Split at the adapter's frame boundaries so every sample reaches the enhancer with
            // the presence of the model frame it came from, whatever the block size.
            let n = self.denoise.inbuf.len();
            let mut rest = &mut buf[..];
            while !rest.is_empty() {
                let len = (n - self.denoise.pos).min(rest.len());
                let (seg, tail) = rest.split_at_mut(len);
                let presence = self.denoise.denoiser().presence;
                let failed_silenced = self.is_fail_closed()
                    && self.enabled
                    && self.denoise.denoiser().model.last_frame_failed();
                self.denoise.process_in_place(seg);
                if failed_silenced {
                    // Fail closed through the enhancer too: clear EQ/compressor state so prior
                    // audio cannot ring out during a failed inference frame. Leave the limiter
                    // alone here (it runs once on `buf` after the loop, and limiting 0.0 is 0.0).
                    self.enhancer.reset();
                    seg.fill(0.0);
                } else {
                    self.enhancer.process(seg, presence);
                }
                rest = tail;
            }
        } else {
            self.denoise.process_in_place(buf);
        }
        self.limiter.process(buf);
    }

    /// Drop state after a device change or a long gap. Allocates (rebuilds model state); call
    /// off the realtime thread.
    pub fn reset(&mut self) {
        self.hp.reset();
        self.denoise.reset();
        self.enhancer.reset();
        self.limiter.reset();
    }
}

impl Default for Chain {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests;
