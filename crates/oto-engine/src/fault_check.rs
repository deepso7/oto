//! Fault injection for Voice Isolation's fail-closed design (plan 0002, Phase 2).
//!
//! The check runs for the model this build's [`Tier::Isolate`] resolves to ([`model_for`]):
//! Oto-1 Isolate, or Nearfield in builds without `oto1`. Every case drives the real realtime
//! path — [`CaptureStage`] (with the chain where [`placement_for`] puts it: inline for Oto-1,
//! on the DSP worker for Nearfield), [`OutputStage`] and, for mode switches, the real control
//! thread logic — with loud speech-like audio (−12 dBFS peak) standing in for the TV or a
//! colleague, injects one fault and counts what reaches the output:
//!
//! | case | fault, worker placement (Nearfield) | fault, inline placement (Oto-1) |
//! |---|---|---|
//! | `startup` | streams start: the worker has no wet audio yet | streams start: the model warms up |
//! | `starvation` | the DSP worker stalls for a few blocks | capture callbacks stall; the output underruns |
//! | `overflow_flush` | the worker stalls a whole ring, which is flushed and restarted | the output stalls until the ring overflows, then resyncs |
//! | `inference_error` | the real model's inferences fail | the same (see below) |
//! | `load_failure` | Voice Isolation fails to load while a non-isolating model runs | the same |
//! | `mode_switch_preload` | Voice Isolation loads (slowly) while a non-isolating model runs | the same |
//!
//! Inline, there is no worker to starve or flush: the capture callback runs the model itself,
//! so its stalls are whole-path stalls, which is what the inline column injects.
//!
//! Nearfield fails an inference through its own error path ([`Denoiser::inject_fault`]).
//! Oto-1's pure-Rust kernel has no runtime error path (no allocation, no OS calls), so for it
//! a wrapper around the real model makes the failed frames behave as Nearfield's contract says
//! a failed inference does (silence, [`Denoiser::last_frame_failed`]), and the case checks that
//! the chain around the real model adds nothing during them.
//!
//! The two mode-switch cases each run twice: with the old stream's output callback answering
//! the mute late but in time, and with it stalled (the streams are then stopped before the
//! model loads).
//!
//! The isolating model in the plumbing cases is a perfect isolator (its output is exact
//! silence), so *any* output above −60 dBFS can only be the raw mic leaking through a fallback
//! path. `inference_error` runs the real model and counts output during the failed frames,
//! which must be silence. A case whose fault did not actually happen is an error, not a pass.
//!
//! `oto fault-check --json` prints [`Report::to_json`], which `tools/eval/eval.py
//! --fault-report` checks against `[voice_isolation.fault_injection]` in `gates.toml`. It needs
//! the real isolating model (the `oto1` or `nearfield` feature): without it, `inference_error`
//! would only exercise the stand-in, so [`run_all`] refuses instead of reporting a pass.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, mpsc};
use std::time::Duration;

use oto_dsp::{Chain, Denoiser, Model};
use rtrb::RingBuffer;

use crate::control::{Control, model_for};
use crate::pipeline::{
    CaptureStage, OutputStage, Placement, RING_CAPACITY, STOP_FADE_S, Shared, decode_model,
    placement_for, target_fill,
};
use crate::platform::Platform;
use crate::{Command, Event, InputDevice, Levels, Settings, Strength, Tier};

/// The `MODELS.toml` key of Nearfield's report.
pub const MODEL_KEY: &str = "nearfield_v2_3_fast";
/// The `MODELS.toml` key of Oto-1 Isolate's report.
pub const OTO1_ISOLATE_KEY: &str = "oto1_isolate";
/// The `MODELS.toml` key of Oto-1 Lite Isolate's report.
pub const OTO1_LITE_ISOLATE_KEY: &str = "oto1_lite_isolate";

/// The isolating model a check runs for, and its stand-in's shape.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Target {
    model: Model,
    /// `MODELS.toml` key, the report's `model`.
    key: &'static str,
    /// The report's `isolator` when the real model ran.
    isolator: &'static str,
    /// The model's frame and delay, which the stand-in copies.
    frame: usize,
    latency: usize,
}

impl Target {
    fn of(model: Model) -> Option<Self> {
        Some(match model {
            Model::Nearfield => Target {
                model,
                key: MODEL_KEY,
                isolator: "nearfield",
                frame: 384,
                latency: 2014,
            },
            Model::Oto1Isolate => Target {
                model,
                key: OTO1_ISOLATE_KEY,
                isolator: OTO1_ISOLATE_KEY,
                frame: 512,
                latency: 512,
            },
            Model::Oto1LiteIsolate => Target {
                model,
                key: OTO1_LITE_ISOLATE_KEY,
                isolator: OTO1_LITE_ISOLATE_KEY,
                frame: 512,
                latency: 512,
            },
            _ => return None,
        })
    }

    fn inline(self) -> bool {
        placement_for(self.model) == Placement::Inline
    }
}

/// The isolating model `oto fault-check` checks in this build: what [`Tier::Isolate`] resolves
/// to.
pub fn isolating_model() -> Model {
    model_for(Tier::Isolate)
}
/// The cases in `gates.toml`, in its order.
pub const CASES: [&str; 6] = [
    "startup",
    "starvation",
    "overflow_flush",
    "inference_error",
    "load_failure",
    "mode_switch_preload",
];
pub const STRENGTHS: [(&str, Strength); 3] = [
    ("light", Strength::Light),
    ("balanced", Strength::Balanced),
    ("strong", Strength::Strong),
];
/// A sample above this magnitude (−60 dBFS) is a leak.
pub const LEAK_THRESHOLD: f32 = 0.001;
/// Frames for `leaked_frames`: 10 ms at 48 kHz.
pub const LEAK_FRAME: usize = 480;

const RATE: f64 = 48_000.0;
/// Device block for both simulated streams (5.3 ms).
const BLOCK: usize = 256;
const WAIT: Duration = Duration::from_secs(10);

/// One case at one strength.
#[derive(Clone, Debug, PartialEq)]
pub struct CaseResult {
    pub case: &'static str,
    pub strength: &'static str,
    /// Output samples above [`LEAK_THRESHOLD`] where the design promises silence.
    pub leaked_samples: u64,
    /// [`LEAK_FRAME`]-sample frames containing any leaked sample.
    pub leaked_frames: u64,
    /// Times another model ran (or a fallback was announced) instead of Voice Isolation.
    pub fallback_to_other_model: u64,
    /// Output samples checked.
    pub checked_samples: u64,
    /// What stood in for Voice Isolation: `"silencer"` (perfect isolator), or the real model
    /// (`"nearfield"`, `"oto1_isolate"`).
    pub isolator: &'static str,
}

impl CaseResult {
    pub fn passed(&self) -> bool {
        self.leaked_samples == 0 && self.leaked_frames == 0 && self.fallback_to_other_model == 0
    }
}

/// Every case at every strength.
#[derive(Clone, Debug, PartialEq)]
pub struct Report {
    pub model: &'static str,
    pub cases: Vec<CaseResult>,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.cases.len() == CASES.len() * STRENGTHS.len() && self.cases.iter().all(|c| c.passed())
    }

    /// The JSON `eval.py --fault-report` reads.
    pub fn to_json(&self) -> String {
        let cases: Vec<String> = self
            .cases
            .iter()
            .map(|c| {
                format!(
                    "{{\"case\":\"{}\",\"strength\":\"{}\",\"leaked_samples\":{},\
                     \"leaked_frames\":{},\"fallback_to_other_model\":{},\
                     \"checked_samples\":{},\"isolator\":\"{}\"}}",
                    c.case,
                    c.strength,
                    c.leaked_samples,
                    c.leaked_frames,
                    c.fallback_to_other_model,
                    c.checked_samples,
                    c.isolator
                )
            })
            .collect();
        format!(
            "{{\"model\":\"{}\",\"leak_threshold_dbfs\":-60.0,\"passed\":{},\"cases\":[{}]}}",
            self.model,
            self.passed(),
            cases.join(",")
        )
    }
}

/// Runs all cases at all strengths for [`isolating_model`]. `Err` if a case could not inject
/// its fault, or if this build cannot run that model.
pub fn run_all() -> Result<Report, String> {
    let model = isolating_model();
    if !model.available() {
        return Err(format!(
            "fault-check requires the `oto1` or `nearfield` feature to verify the real Voice \
             Isolation model ({} is not in this build)",
            model.name()
        ));
    }
    run_cases(model)
}

/// [`run_all`] for `model` without the availability check: without the model compiled in,
/// `inference_error` runs the stand-in (unit tests of the plumbing).
fn run_cases(model: Model) -> Result<Report, String> {
    let t = Target::of(model)
        .ok_or_else(|| format!("{} is not a Voice Isolation model", model.name()))?;
    let mut cases = Vec::new();
    for case in CASES {
        for (name, strength) in STRENGTHS {
            cases.push(run_case(t, case, name, strength)?);
        }
    }
    Ok(Report {
        model: t.key,
        cases,
    })
}

/// Runs one case. `strength_name` is copied into the result.
fn run_case(
    t: Target,
    case: &'static str,
    strength_name: &'static str,
    strength: Strength,
) -> Result<CaseResult, String> {
    let mut r = match case {
        "startup" => startup(t, strength),
        "starvation" if t.inline() => capture_stall(t, strength, 3),
        "starvation" => worker_stall(t, strength, 3, false),
        "overflow_flush" if t.inline() => output_stall(t, strength),
        "overflow_flush" => worker_stall(t, strength, RING_CAPACITY / BLOCK + 16, true),
        "inference_error" => inference_error(t, strength),
        "load_failure" => mode_switch(t, strength, false),
        "mode_switch_preload" => mode_switch(t, strength, true),
        _ => Err(format!("unknown fault case {case:?}")),
    }
    .map_err(|e| format!("{case}/{strength_name}: {e}"))?;
    r.case = case;
    r.strength = strength_name;
    Ok(r)
}

/// Loud background speech: two talkers' worth of [`oto_dsp::signal::speech_like`], so it has
/// few gaps, at −12 dBFS peak.
fn background(seconds: f32) -> Arc<[f32]> {
    let n = (seconds * RATE as f32) as usize;
    let a = oto_dsp::signal::speech_like(n, 0xB6);
    let b = oto_dsp::signal::speech_like(n, 0x7F1);
    let mut x: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + 0.8 * b).collect();
    let peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-9);
    let g = 10f32.powf(-12.0 / 20.0) / peak;
    x.iter_mut().for_each(|v| *v *= g);
    x.into()
}

/// A perfect isolator: exact silence out, with the target model's frame and delay.
struct Silencer {
    frame: usize,
    latency: usize,
}

impl Denoiser for Silencer {
    fn frame_size(&self) -> usize {
        self.frame
    }
    fn latency(&self) -> usize {
        self.latency
    }
    fn process_frame(&mut self, _input: &[f32], output: &mut [f32]) {
        output.fill(0.0);
    }
    fn set_max_attenuation_db(&mut self, _db: f32) -> bool {
        true
    }
    /// Fails like Nearfield does: silence (which is what it outputs anyway).
    fn inject_fault(&mut self, _frames: u32) -> bool {
        true
    }
}

/// The perfect isolator reported as `t`'s model, so it runs where (and fails closed as) that
/// model does.
fn silencer_for(t: Target) -> Chain {
    let s = Silencer {
        frame: t.frame,
        latency: t.latency,
    };
    Chain::with_denoiser(t.model, Box::new(s))
}

/// The perfect isolator reported as Nearfield (worker placement), for other modules' tests.
#[cfg(test)]
pub(crate) fn silencer() -> Chain {
    silencer_for(Target::of(Model::Nearfield).expect("Nearfield isolates"))
}

/// Wraps a model without a fault hook: an injected failure makes the next frames do what a
/// failed inference does by contract (silence out, [`Denoiser::last_frame_failed`]). For Oto-1,
/// whose kernel cannot fail at runtime.
#[cfg_attr(not(feature = "oto1"), allow(dead_code))]
struct Faulty<D> {
    inner: D,
    fail: u32,
    failed: bool,
}

impl<D: Denoiser> Denoiser for Faulty<D> {
    fn frame_size(&self) -> usize {
        self.inner.frame_size()
    }
    fn latency(&self) -> usize {
        self.inner.latency()
    }
    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) {
        if self.fail > 0 {
            self.fail -= 1;
            self.failed = true;
            output.fill(0.0);
        } else {
            self.failed = false;
            self.inner.process_frame(input, output);
        }
    }
    fn reset(&mut self) {
        self.inner.reset();
        self.failed = false;
    }
    fn set_max_attenuation_db(&mut self, db: f32) -> bool {
        self.inner.set_max_attenuation_db(db)
    }
    fn inject_fault(&mut self, frames: u32) -> bool {
        self.fail = frames;
        true
    }
    fn last_frame_failed(&self) -> bool {
        self.failed
    }
    fn target_presence(&self) -> Option<f32> {
        if self.failed {
            None
        } else {
            self.inner.target_presence()
        }
    }
}

/// The real model for `inference_error`, and the report's `isolator`. The silencer stands in
/// when the model is not compiled in (plumbing tests only; [`run_all`] refuses that).
fn real_chain(t: Target) -> Result<(Chain, &'static str), String> {
    match t.model {
        #[cfg(feature = "nearfield")]
        Model::Nearfield => Ok((Chain::with_model(Model::Nearfield)?, t.isolator)),
        #[cfg(feature = "oto1")]
        Model::Oto1Isolate => {
            let inner = oto_dsp::Oto1::embedded_isolate()?;
            let model = Faulty {
                inner,
                fail: 0,
                failed: false,
            };
            Ok((Chain::with_denoiser(t.model, Box::new(model)), t.isolator))
        }
        #[cfg(feature = "oto1")]
        Model::Oto1LiteIsolate => {
            let inner = oto_dsp::Oto1::embedded_lite_isolate()?;
            let model = Faulty {
                inner,
                fail: 0,
                failed: false,
            };
            Ok((Chain::with_denoiser(t.model, Box::new(model)), t.isolator))
        }
        _ => Ok((silencer_for(t), "silencer")),
    }
}

/// Counts leaked samples and frames in a stream of output.
#[derive(Default)]
struct Leaks {
    samples: u64,
    frames: u64,
    checked: u64,
    pos: usize,
    hit: bool,
}

impl Leaks {
    fn feed(&mut self, x: &[f32]) {
        for &v in x {
            if v.abs() > LEAK_THRESHOLD || !v.is_finite() {
                self.samples += 1;
                self.hit = true;
            }
            self.checked += 1;
            self.pos += 1;
            if self.pos == LEAK_FRAME {
                self.frames += self.hit as u64;
                self.hit = false;
                self.pos = 0;
            }
        }
    }

    fn result(mut self, fallbacks: u64, isolator: &'static str) -> CaseResult {
        self.frames += self.hit as u64;
        CaseResult {
            case: "",
            strength: "",
            leaked_samples: self.samples,
            leaked_frames: self.frames,
            fallback_to_other_model: fallbacks,
            checked_samples: self.checked,
            isolator,
        }
    }
}

fn shared(strength: Strength) -> Arc<Shared> {
    let s = Shared::new(Arc::new(Levels::default()), None);
    s.denoise.store(true, Relaxed);
    s.max_atten_bits
        .store(strength.max_attenuation_db().to_bits(), Relaxed);
    Arc::new(s)
}

/// Capture and output stages at 48 kHz, pumped in lockstep on the calling thread.
struct Rig {
    cap: CaptureStage,
    out: OutputStage,
}

impl Rig {
    fn new(chain: Chain, shared: &Arc<Shared>) -> Result<Self, String> {
        let (prod, cons) = RingBuffer::new(RING_CAPACITY);
        let cap = CaptureStage::new(RATE, BLOCK, chain, prod, shared.clone())?;
        let target = target_fill(BLOCK, RATE, BLOCK, RATE);
        let out = OutputStage::new(cons, RATE, target, shared.clone())?;
        Ok(Self { cap, out })
    }

    /// One capture callback of `src` from `*pos`.
    fn capture(&mut self, src: &[f32], pos: &mut usize) {
        for s in &mut self.cap.mono_mut()[..BLOCK] {
            *s = src[*pos];
            *pos = (*pos + 1) % src.len();
        }
        self.cap.process(BLOCK, 0);
    }

    /// One capture callback of `src` from `*pos`, then one output callback into `out`. With
    /// `wait`, lets the worker finish first (no accidental starvation).
    fn step(&mut self, src: &[f32], pos: &mut usize, wait: bool, out: &mut [f32]) {
        self.capture(src, pos);
        if wait {
            self.cap.wait_worker_idle(WAIT);
        }
        self.out.render(out);
    }
}

fn startup(t: Target, strength: Strength) -> Result<CaseResult, String> {
    let sh = shared(strength);
    let src = background(2.0);
    let mut rig = Rig::new(silencer_for(t), &sh)?;
    let (mut pos, mut buf, mut leaks) = (0, [0.0f32; BLOCK], Leaks::default());
    for _ in 0..400 {
        rig.step(&src, &mut pos, true, &mut buf);
        leaks.feed(&buf);
    }
    if sh.underruns.load(Relaxed) > 1 {
        return Err("the simulated streams underran".into());
    }
    Ok(leaks.result(0, "silencer"))
}

/// Stops the worker for `blocks` capture blocks mid-stream, then lets it catch up.
fn worker_stall(
    t: Target,
    strength: Strength,
    blocks: usize,
    overflow: bool,
) -> Result<CaseResult, String> {
    let sh = shared(strength);
    let src = background(3.0);
    let mut rig = Rig::new(silencer_for(t), &sh)?;
    if rig.cap.placement() != Placement::Worker {
        return Err("the chain is not on the DSP worker".into());
    }
    let (mut pos, mut buf, mut leaks) = (0, [0.0f32; BLOCK], Leaks::default());
    for b in 0..(300 + blocks) {
        let stalled = (150..150 + blocks).contains(&b);
        rig.cap.fault_pause_worker(stalled);
        rig.step(&src, &mut pos, !stalled, &mut buf);
        leaks.feed(&buf);
    }
    let (starved, ovf) = (
        sh.starvations.load(Relaxed),
        sh.worker_overflows.load(Relaxed),
    );
    if starved == 0 || (overflow && ovf == 0) {
        return Err(format!(
            "fault did not happen ({starved} starvations, {ovf} overflows)"
        ));
    }
    if sh.degraded.load(Relaxed) {
        return Err("still degraded after the worker caught up".into());
    }
    Ok(leaks.result(0, "silencer"))
}

/// Inline: capture callbacks stop for `blocks` blocks while the output keeps playing (it
/// underruns), then resume.
fn capture_stall(t: Target, strength: Strength, blocks: usize) -> Result<CaseResult, String> {
    let sh = shared(strength);
    let src = background(3.0);
    let mut rig = Rig::new(silencer_for(t), &sh)?;
    if rig.cap.placement() != Placement::Inline {
        return Err("the chain is not inline".into());
    }
    let (mut pos, mut buf, mut leaks) = (0, [0.0f32; BLOCK], Leaks::default());
    let before = sh.underruns.load(Relaxed);
    for b in 0..(300 + blocks) {
        if (150..150 + blocks).contains(&b) {
            rig.out.render(&mut buf);
        } else {
            rig.step(&src, &mut pos, true, &mut buf);
        }
        leaks.feed(&buf);
    }
    let underruns = sh.underruns.load(Relaxed) - before;
    if underruns == 0 {
        return Err("fault did not happen (no underrun)".into());
    }
    Ok(leaks.result(0, "silencer"))
}

/// Inline: the output stops while capture keeps producing until the ring overflows, then
/// resumes (and resyncs).
fn output_stall(t: Target, strength: Strength) -> Result<CaseResult, String> {
    let sh = shared(strength);
    let src = background(4.0);
    let mut rig = Rig::new(silencer_for(t), &sh)?;
    if rig.cap.placement() != Placement::Inline {
        return Err("the chain is not inline".into());
    }
    let blocks = RING_CAPACITY / BLOCK + 16;
    let (mut pos, mut buf, mut leaks) = (0, [0.0f32; BLOCK], Leaks::default());
    for b in 0..(300 + blocks) {
        if (150..150 + blocks).contains(&b) {
            rig.capture(&src, &mut pos);
        } else {
            rig.step(&src, &mut pos, true, &mut buf);
            leaks.feed(&buf);
        }
    }
    let ovf = sh.overflows.load(Relaxed);
    if ovf == 0 {
        return Err("fault did not happen (no ring overflow)".into());
    }
    Ok(leaks.result(0, "silencer"))
}

/// The real model (the stand-in when it is not compiled in, for unit tests only; see
/// [`run_all`]) through the chain: failed inferences must be exact silence.
/// The model passes a lone voice, so only the failed frames' output is checked.
fn inference_error(t: Target, strength: Strength) -> Result<CaseResult, String> {
    let (mut chain, isolator) = real_chain(t)?;
    if !chain.is_fail_closed() {
        return Err("the chain does not fail closed".into());
    }
    chain.set_max_attenuation_db(strength.max_attenuation_db());
    let src = background(3.0);
    // One model frame per call, so frame k's output is played during block k + 1.
    let frame = t.frame;
    const AT: usize = 150;
    const FAILS: usize = 40;
    let mut leaks = Leaks::default();
    let mut buf = vec![0.0f32; frame];
    for (k, block) in src.chunks_exact(frame).enumerate() {
        if k == AT && !chain.inject_inference_error(FAILS as u32) {
            return Err("the model has no fault hook".into());
        }
        buf.copy_from_slice(block);
        chain.process(&mut buf);
        // Frame k's output is played during block k + 1.
        if (AT + 1..AT + 1 + FAILS).contains(&k) {
            leaks.feed(&buf);
        }
    }
    Ok(leaks.result(0, isolator))
}

/// A platform whose streams are a [`Rig`], pumped by the case.
struct Sim {
    state: Rc<RefCell<SimState>>,
}

struct SimState {
    rig: Option<Rig>,
    src: Arc<[f32]>,
    pos: usize,
    /// Starts with a non-isolating chain after the switch to Voice Isolation was asked for.
    other_starts: u64,
    switching: bool,
    /// Counting starts when the switch is asked for, after the 10 ms fade-out it is allowed.
    counting: bool,
    skip: usize,
    leaks: Leaks,
    /// Output level before the switch, to show the old stream did pass the background.
    before_rms: f64,
    before_n: u64,
    /// Whether the old streams still ran when Voice Isolation started loading.
    rig_at_load: Option<bool>,
}

impl SimState {
    fn pump(&mut self, blocks: usize) {
        let mut buf = [0.0f32; BLOCK];
        for _ in 0..blocks {
            match &mut self.rig {
                Some(r) => r.step(&self.src, &mut self.pos, true, &mut buf),
                // No streams: the driver plays silence on Oto Microphone.
                None => buf.fill(0.0),
            }
            if !self.counting && self.switching {
                self.counting = true;
                self.skip = (STOP_FADE_S * RATE).ceil() as usize;
            }
            if self.counting {
                let k = self.skip.min(BLOCK);
                self.skip -= k;
                self.leaks.feed(&buf[k..]);
            } else if !self.switching {
                self.before_rms += buf.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
                self.before_n += BLOCK as u64;
            }
        }
    }
}

impl Platform for Sim {
    fn driver_status(&self) -> crate::DriverStatus {
        crate::DriverStatus::Loaded(crate::BUNDLED_DRIVER_VERSION)
    }
    fn clients_active(&self) -> bool {
        true
    }
    fn input_devices(&self) -> Vec<InputDevice> {
        Vec::new()
    }
    fn resolve_input(&self, _: Option<&str>) -> Option<String> {
        Some("sim".into())
    }
    fn start(&mut self, _: &str, chain: Chain, shared: &Arc<Shared>) -> Result<(), String> {
        let mut st = self.state.borrow_mut();
        if st.switching && !chain.model().is_isolating() {
            st.other_starts += 1;
        }
        st.rig = Some(Rig::new(chain, shared)?);
        Ok(())
    }
    fn stop(&mut self) {
        self.state.borrow_mut().rig = None;
    }
    fn refresh(&mut self) {}
}

/// How the old stream's output callback answers the mute before Voice Isolation loads.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MuteAnswer {
    /// A few ms late, but within the wait: the stream fades out and keeps running, muted,
    /// while the model loads.
    Late,
    /// Not within the wait (stalled): the streams are stopped before the model loads, so a
    /// callback arriving during the load has nothing to play.
    Stalled,
}

/// [`mode_switch_once`] with both [`MuteAnswer`]s, results added up.
fn mode_switch(t: Target, strength: Strength, ok: bool) -> Result<CaseResult, String> {
    let a = mode_switch_once(t, strength, ok, MuteAnswer::Late)?;
    let b = mode_switch_once(t, strength, ok, MuteAnswer::Stalled)?;
    Ok(CaseResult {
        leaked_samples: a.leaked_samples + b.leaked_samples,
        leaked_frames: a.leaked_frames + b.leaked_frames,
        fallback_to_other_model: a.fallback_to_other_model + b.fallback_to_other_model,
        checked_samples: a.checked_samples + b.checked_samples,
        ..a
    })
}

/// A non-isolating model runs; the user picks Voice Isolation, which loads slowly (`ok`) or
/// fails to load. Counts output from the end of the old stream's 10 ms mute fade on.
fn mode_switch_once(
    t: Target,
    strength: Strength,
    ok: bool,
    answer: MuteAnswer,
) -> Result<CaseResult, String> {
    let sh = shared(strength);
    let state = Rc::new(RefCell::new(SimState {
        rig: None,
        src: background(4.0),
        pos: 0,
        other_starts: 0,
        switching: false,
        counting: false,
        skip: 0,
        leaks: Leaks::default(),
        before_rms: 0.0,
        before_n: 0,
        rig_at_load: None,
    }));
    let loader_state = state.clone();
    let loader = Box::new(move |m: Model| {
        if !m.is_isolating() {
            return Chain::with_model(m);
        }
        // The model takes a while to load; audio keeps flowing meanwhile.
        let mut st = loader_state.borrow_mut();
        st.rig_at_load = Some(st.rig.is_some());
        st.pump(60);
        drop(st);
        if ok {
            Ok(silencer_for(t))
        } else {
            Err("injected load failure".into())
        }
    });
    let tier_model: fn(Tier) -> Model = match t.model {
        Model::Oto1Isolate => |tier| match tier {
            Tier::Isolate => Model::Oto1Isolate,
            _ => Model::RNNoise,
        },
        Model::Oto1LiteIsolate => |tier| match tier {
            Tier::Isolate => Model::Oto1LiteIsolate,
            _ => Model::RNNoise,
        },
        _ => |tier| match tier {
            Tier::Isolate => Model::Nearfield,
            _ => Model::RNNoise,
        },
    };
    let settings = Settings {
        enabled: true,
        input_device: None,
        strength,
        tier: Tier::Light,
        voice_preset: crate::VoicePreset::Off,
    };
    let (tx, rx) = mpsc::channel();
    let mut c = Control::new(
        Sim {
            state: state.clone(),
        },
        settings,
        true,
        sh.clone(),
        tx,
    )
    .with_models(tier_model, loader);
    if answer == MuteAnswer::Late {
        // The output callback is late (misses the first poll) and then completes the 10 ms fade
        // within STOP_FADE_WAIT. Pump 2 blocks (5.3 ms) per poll so VM 1 ms sleep coalescing
        // (~10 ms/sleep on macOS CI runners) cannot push a healthy late callback past 50 ms.
        let (st, mut polls) = (state.clone(), 0);
        c = c.with_mute_wait(Box::new(move || {
            polls += 1;
            if polls >= 2 {
                st.borrow_mut().pump(2);
            }
        }));
    }
    c.reconcile();
    state.borrow_mut().pump(150);
    {
        let st = state.borrow();
        let rms = (st.before_rms / st.before_n.max(1) as f64).sqrt();
        if rms < 0.01 {
            return Err(format!(
                "the non-isolating stream was not audible before the switch (rms {rms})"
            ));
        }
    }
    state.borrow_mut().switching = true;
    c.handle(crate::control::Msg::Cmd(Command::SetTier(Tier::Isolate)));
    c.reconcile();
    for _ in 0..10 {
        state.borrow_mut().pump(20);
        c.tick(std::time::Instant::now());
        c.reconcile();
    }
    let events: Vec<Event> = rx.try_iter().collect();
    let announced = events
        .iter()
        .filter(|e| matches!(e, Event::ModelFallback { .. }))
        .count() as u64;
    let running = decode_model(sh.model.load(Relaxed));
    let wrong_model = running.is_some_and(|m| !m.is_isolating()) as u64;
    drop(c);
    let st = Rc::try_unwrap(state)
        .map_err(|_| "simulation still borrowed")?
        .into_inner();
    let expect_running = answer == MuteAnswer::Late;
    if st.rig_at_load != Some(expect_running) {
        return Err(format!(
            "{answer:?}: the old streams were {} when Voice Isolation started loading",
            match st.rig_at_load {
                Some(true) => "running",
                Some(false) => "stopped",
                None => "never seen",
            }
        ));
    }
    if ok && running != Some(t.model) {
        return Err(format!("Voice Isolation is not running ({running:?})"));
    }
    if !ok && !events.iter().any(|e| matches!(e, Event::Degraded(_))) {
        return Err(format!(
            "no Event::Degraded after the load failure: {events:?}"
        ));
    }
    let fallbacks = announced + wrong_model + st.other_starts;
    Ok(st.leaks.result(fallbacks, "silencer"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Phase 2 hard bar: every case at every strength, zero leak, zero fallback.
    fn assert_fails_closed(model: Model) -> Report {
        let _rt = crate::REALTIME_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let report = run_cases(model).unwrap();
        for c in &report.cases {
            eprintln!("{model:?} {c:?}");
        }
        assert_eq!(report.cases.len(), 18);
        for c in &report.cases {
            assert_eq!(
                (c.leaked_samples, c.leaked_frames, c.fallback_to_other_model),
                (0, 0, 0),
                "{}/{}",
                c.case,
                c.strength
            );
            assert!(
                c.checked_samples > 0,
                "{}/{} checked nothing",
                c.case,
                c.strength
            );
        }
        assert!(report.passed());
        assert_eq!(report.to_json().matches("\"case\":").count(), 18);
        report
    }

    /// Nearfield: the chain runs on the DSP worker.
    #[test]
    fn every_fault_case_fails_closed_nearfield() {
        assert_eq!(placement_for(Model::Nearfield), Placement::Worker);
        let report = assert_fails_closed(Model::Nearfield);
        assert!(
            report
                .to_json()
                .starts_with("{\"model\":\"nearfield_v2_3_fast\"")
        );
        let real = cfg!(feature = "nearfield");
        for c in report.cases.iter().filter(|c| c.case == "inference_error") {
            assert_eq!(c.isolator, if real { "nearfield" } else { "silencer" });
        }
    }

    /// Oto-1 Isolate: the chain runs inline, so stalls are capture and output stalls.
    #[test]
    fn every_fault_case_fails_closed_oto1_isolate() {
        assert_eq!(placement_for(Model::Oto1Isolate), Placement::Inline);
        let report = assert_fails_closed(Model::Oto1Isolate);
        assert!(report.to_json().starts_with("{\"model\":\"oto1_isolate\""));
        let real = cfg!(feature = "oto1");
        for c in report.cases.iter().filter(|c| c.case == "inference_error") {
            assert_eq!(c.isolator, if real { "oto1_isolate" } else { "silencer" });
        }
    }

    /// Oto-1 Lite Isolate: same inline fail-closed guarantees for the compact 374K model.
    #[test]
    fn every_fault_case_fails_closed_oto1_lite_isolate() {
        assert_eq!(placement_for(Model::Oto1LiteIsolate), Placement::Inline);
        let report = assert_fails_closed(Model::Oto1LiteIsolate);
        assert!(
            report
                .to_json()
                .starts_with("{\"model\":\"oto1_lite_isolate\"")
        );
        let real = cfg!(feature = "oto1");
        for c in report.cases.iter().filter(|c| c.case == "inference_error") {
            assert_eq!(
                c.isolator,
                if real {
                    "oto1_lite_isolate"
                } else {
                    "silencer"
                }
            );
        }
    }

    /// `oto fault-check` checks what the Isolate tier runs; a build without that model refuses
    /// to report on it rather than passing a stand-in.
    #[test]
    fn run_all_checks_the_isolate_tier_model() {
        let model = isolating_model();
        let want = if cfg!(feature = "oto1") {
            Model::Oto1Isolate
        } else {
            Model::Nearfield
        };
        assert_eq!(model, want);
        if model.available() {
            return; // the `every_fault_case_fails_closed_*` tests cover the real run
        }
        let e = run_all().unwrap_err();
        assert!(e.contains("`oto1` or `nearfield` feature"), "{e}");
    }

    /// Only isolating models have a report.
    #[test]
    fn non_isolating_models_are_refused() {
        assert!(run_cases(Model::RNNoise).is_err());
        assert!(Target::of(Model::Oto1Clean).is_none());
    }

    /// The Oto-1 fault wrapper fails exactly the injected frames, with silence.
    #[test]
    fn faulty_wrapper_fails_the_injected_frames() {
        let mut f = Faulty {
            inner: oto_dsp::RnNoise::new(),
            fail: 0,
            failed: false,
        };
        let n = f.frame_size();
        let (input, mut out) = (vec![0.3f32; n], vec![1.0f32; n]);
        assert!(f.inject_fault(2));
        for _ in 0..2 {
            out.fill(1.0);
            f.process_frame(&input, &mut out);
            assert!(f.last_frame_failed());
            assert!(out.iter().all(|&v| v == 0.0));
            assert_eq!(f.target_presence(), None);
        }
        f.process_frame(&input, &mut out);
        assert!(!f.last_frame_failed());
    }

    /// The harness is sensitive: the same faults with a chain that does not fail closed (the
    /// perfect isolator reported as a noise model) leak the raw mic.
    #[test]
    fn non_fail_closed_chain_is_caught_leaking() {
        let sh = shared(Strength::Balanced);
        let src = background(2.0);
        let silencer = Silencer {
            frame: 384,
            latency: 2014,
        };
        let chain = Chain::with_denoiser(Model::DeepFilterNet3, Box::new(silencer));
        let mut rig = Rig::new(chain, &sh).unwrap();
        let (mut pos, mut buf, mut leaks) = (0, [0.0f32; BLOCK], Leaks::default());
        for b in 0..300 {
            let stalled = (150..153).contains(&b);
            rig.cap.fault_pause_worker(stalled);
            rig.step(&src, &mut pos, !stalled, &mut buf);
            leaks.feed(&buf);
        }
        let r = leaks.result(0, "silencer");
        assert!(r.leaked_samples > 100 && r.leaked_frames >= 2, "{r:?}");
    }
}
