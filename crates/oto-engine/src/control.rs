//! The control thread: owns settings and the platform backend, and decides which streams run.
//!
//! It is plain synchronous code driven by [`Msg`]s (commands from the UI, notifications from the
//! OS) plus a periodic tick, so the state machine is testable with a fake [`Platform`].

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use oto_dsp::{Chain, Model};

use crate::pipeline::{STOP_FADE_DONE, STOP_FADE_REQUESTED, Shared, encode_model};
use crate::platform::{HalEvent, Platform};
use crate::{Command, DriverStatus, Event, Settings, Tier};

pub(crate) enum Msg {
    Cmd(Command),
    Hal(HalEvent),
    /// Re-evaluate now (an update candidate just committed).
    Reconcile,
    /// Report a failure found outside the control thread (an update candidate committed, but
    /// Oto Microphone did not appear in time) as an [`Event::Error`].
    Error(String),
}

/// What the loaded driver allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gate {
    Ok,
    Missing,
    Incompatible(u32),
    /// Could not tell (transient): keep running streams, start none, report nothing new.
    Unknown,
}

/// What the engine should be doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Nobody records from Oto Microphone (or no driver): no streams, no CPU.
    Idle,
    /// Someone records but denoise is off: mic passes through, denoiser bypassed.
    Bypass,
    /// Someone records and denoise is on.
    Denoise,
}

pub fn decide(enabled: bool, clients_active: bool, driver_installed: bool) -> Mode {
    match (driver_installed && clients_active, enabled) {
        (false, _) => Mode::Idle,
        (true, false) => Mode::Bypass,
        (true, true) => Mode::Denoise,
    }
}

/// The model this build runs for a tier.
///
/// [`Tier::Lite`] is Oto-1 Lite Clean, [`Tier::Standard`] is Oto-1 Clean, and [`Tier::Isolate`]
/// (Voice Isolation) is Oto-1 Isolate. All Oto-1 models are pure Rust with zero per-frame heap
/// allocation and run inline inside the audio callback.
pub fn model_for(tier: Tier) -> Model {
    match tier {
        Tier::Lite => Model::Oto1LiteClean,
        Tier::Standard => Model::Oto1Clean,
        Tier::Isolate => Model::Oto1Isolate,
    }
}

const ALL_TIERS: [Tier; 3] = [Tier::Lite, Tier::Standard, Tier::Isolate];

/// The tiers worth offering: one per distinct model this build has, Lite first. Always
/// contains [`Tier::default`]. With a single entry the tier setting does nothing and a UI
/// should hide its picker.
pub fn available_tiers() -> &'static [Tier] {
    static TIERS: std::sync::OnceLock<Vec<Tier>> = std::sync::OnceLock::new();
    TIERS.get_or_init(|| {
        ALL_TIERS
            .into_iter()
            .filter(|&t| model_for(t).available())
            .collect()
    })
}

/// Called on the control thread when the system default input changed.
pub(crate) type Hook = Box<dyn Fn() + Send>;

/// Builds the chain for a model. [`Chain::with_model`] outside tests.
pub(crate) type Loader = Box<dyn FnMut(Model) -> Result<Chain, String>>;

/// What runs when the requested model cannot be loaded. Always compiled in. Never used in place
/// of an isolating model ([`Model::is_isolating`]) while denoising is on: Voice Isolation that
/// fails stays silent instead.
const FALLBACK: Model = Model::Oto1LiteClean;

/// Why Voice Isolation is degraded ([`Event::Degraded`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Degraded {
    /// The model failed to load; silent until the tier changes.
    Load,
    /// Inference hit an error; silent until it recovers.
    Inference,
}

const TICK: Duration = Duration::from_millis(250);
/// How long a stop waits for the output callback to fade to silence (it takes `STOP_FADE_S`,
/// 10 ms, plus up to one output callback). A stalled or dead output is not waited for longer.
const STOP_FADE_WAIT: Duration = Duration::from_millis(30);
const RETRY: Duration = Duration::from_secs(2);
const STALL: Duration = Duration::from_millis(1500);

/// What the running streams were built for. Keyed on the resolved model, not the tier: a tier
/// change that resolves to the same model must not restart audio.
#[derive(Clone, Debug, PartialEq)]
struct RunKey {
    input: String,
    model: Model,
}

pub(crate) struct Control<P: Platform> {
    p: P,
    settings: Settings,
    force_clients: bool,
    shared: Arc<Shared>,
    events: Sender<Event>,
    clients: bool,
    /// The driver problem last reported: missing ([`Event::Error`]) or incompatible
    /// ([`Event::DriverIncompatible`]).
    driver_problem: Option<Gate>,
    /// The oldest loaded driver revision streams run with.
    min_driver: u32,
    /// An uncommitted update candidate: never open streams.
    inert: Arc<AtomicBool>,
    running: Option<RunKey>,
    last_error: Option<String>,
    /// An error was reported and `Event::Recovered` has not been sent since.
    fault: bool,
    retry_at: Option<Instant>,
    watch: (Instant, u64, u64),
    load: (Instant, u64),
    on_default_input: Option<Hook>,
    /// The model a tier asks for. [`model_for`] outside tests.
    tier_model: fn(Tier) -> Model,
    loader: Loader,
    /// A model that failed to load. While set, a request for it resolves to [`FALLBACK`]
    /// without retrying (or, for an isolating model, to silence). Cleared when the tier
    /// changes; nothing retries on a timer.
    failed: Option<Model>,
    /// The [`Event::Degraded`] being reported, if any.
    degraded: Option<Degraded>,
    /// The running streams have played bypassed (raw) audio since they started.
    ran_bypassed: bool,
    /// Runs on each poll while [`Self::mute_output`] waits for the output to fade (fault
    /// injection: `fault_check` pumps its simulated callbacks here).
    mute_wait: Option<Box<dyn FnMut()>>,
}

impl<P: Platform> Control<P> {
    pub fn new(
        p: P,
        settings: Settings,
        force_clients: bool,
        shared: Arc<Shared>,
        events: Sender<Event>,
    ) -> Self {
        let now = Instant::now();
        Self {
            p,
            settings,
            force_clients,
            shared,
            events,
            clients: false,
            driver_problem: None,
            min_driver: crate::MIN_COMPATIBLE_DRIVER_VERSION,
            inert: Arc::new(AtomicBool::new(false)),
            running: None,
            last_error: None,
            fault: false,
            retry_at: None,
            watch: (now, 0, 0),
            load: (now, 0),
            on_default_input: None,
            tier_model: model_for,
            loader: Box::new(Chain::with_model),
            failed: None,
            degraded: None,
            ran_bypassed: false,
            mute_wait: None,
        }
    }

    /// Replaces the tier → model map and the chain loader (fault injection, `fault_check`).
    pub(crate) fn with_models(mut self, tier_model: fn(Tier) -> Model, loader: Loader) -> Self {
        self.tier_model = tier_model;
        self.loader = loader;
        self
    }

    /// Runs `f` on each poll while waiting for the output to fade before Voice Isolation loads.
    pub(crate) fn with_mute_wait(mut self, f: Box<dyn FnMut()>) -> Self {
        self.mute_wait = Some(f);
        self
    }

    /// The oldest driver revision to run streams with (0: any loaded driver).
    pub fn with_min_driver(mut self, min: u32) -> Self {
        self.min_driver = min;
        self
    }

    /// While `inert` is set, no streams open whatever the clients do.
    pub fn with_inert(mut self, inert: Arc<AtomicBool>) -> Self {
        self.inert = inert;
        self
    }

    pub fn on_default_input(mut self, hook: Hook) -> Self {
        self.on_default_input = Some(hook);
        self
    }

    pub fn run(mut self, rx: Receiver<Msg>) {
        self.reconcile();
        loop {
            match rx.recv_timeout(TICK) {
                Ok(Msg::Cmd(Command::Shutdown)) | Err(RecvTimeoutError::Disconnected) => break,
                Ok(msg) => self.handle(msg),
                Err(RecvTimeoutError::Timeout) => self.tick(Instant::now()),
            }
            self.reconcile();
        }
        self.stop();
    }

    fn emit(&self, e: Event) {
        let _ = self.events.send(e);
    }

    fn error(&mut self, e: String) {
        if self.last_error.as_ref() != Some(&e) {
            self.emit(Event::Error(e.clone()));
            self.last_error = Some(e);
            self.fault = true;
        }
    }

    /// The reported error no longer applies. Forgets it, so a recurrence is reported again.
    fn recovered(&mut self) {
        if self.fault {
            self.fault = false;
            self.last_error = None;
            self.emit(Event::Recovered);
        }
    }

    fn degrade(&mut self, why: Degraded, msg: String) {
        if self.degraded != Some(why) {
            self.degraded = Some(why);
            self.emit(Event::Degraded(msg));
        }
    }

    /// The reported [`Event::Degraded`] no longer applies.
    fn undegrade(&mut self) {
        if self.degraded.take().is_some() {
            self.emit(Event::DegradedCleared);
        }
    }

    pub fn handle(&mut self, msg: Msg) {
        match msg {
            Msg::Cmd(c) => match c {
                Command::SetEnabled(on) => self.settings.enabled = on,
                Command::SetInputDevice(d) => {
                    self.settings.input_device = d;
                    self.retry_at = None;
                }
                Command::SetStrength(s) => self.settings.strength = s,
                Command::SetVoicePreset(v) => {
                    // Live: the running chain picks it up at its next block; no restart.
                    self.settings.voice_preset = v;
                    self.shared.voice_preset.store(v.to_u8(), Relaxed);
                }
                Command::SetTier(t) => {
                    if t != self.settings.tier {
                        // The user asked again: give a model that failed to load another try.
                        self.failed = None;
                    }
                    self.settings.tier = t;
                    self.retry_at = None;
                }
                Command::Shutdown => {}
            },
            Msg::Hal(ev @ (HalEvent::DeviceList | HalEvent::DefaultInput)) => {
                if ev == HalEvent::DefaultInput
                    && let Some(hook) = &self.on_default_input
                {
                    hook();
                }
                self.p.refresh();
                self.retry_at = None;
                self.emit(Event::DevicesChanged);
            }
            Msg::Hal(HalEvent::MicClients) | Msg::Reconcile => {}
            Msg::Error(e) => self.error(e),
            Msg::Hal(HalEvent::StreamDevice) => {
                // A running device died or changed format: rebuild on the next reconcile.
                if self.running.is_some() {
                    self.stop();
                    self.retry_at = None;
                }
            }
        }
    }

    pub fn tick(&mut self, now: Instant) {
        if self.running.is_none() {
            return;
        }
        let (since, i0, o0) = self.watch;
        let (i, o) = (
            self.shared.in_cycles.load(Relaxed),
            self.shared.out_cycles.load(Relaxed),
        );
        if i != i0 && o != o0 {
            self.watch = (now, i, o);
            // Both callbacks are being called: whatever went wrong before is over.
            self.recovered();
        } else if now.duration_since(since) > STALL {
            // Typical after sleep/wake or a device reset: restart the streams.
            let which = if i == i0 { "microphone" } else { "Oto sink" };
            self.error(format!("{which} stream stalled; restarting audio"));
            self.stop();
            self.retry_at = None;
            return;
        }
        if self
            .running
            .as_ref()
            .is_some_and(|k| k.model.is_isolating())
        {
            // Fail-closed inference error is silence, not a leak, so tell the user.
            if self.settings.enabled && self.shared.inference_degraded.load(Relaxed) {
                self.degrade(
                    Degraded::Inference,
                    "Voice Isolation hit an inference error; Oto Microphone is silent until it \
                     recovers (the raw mic is never passed through)"
                        .into(),
                );
            } else if self.degraded == Some(Degraded::Inference) {
                self.undegrade();
            }
        }
        let (t0, b0) = self.load;
        let dt = now.duration_since(t0);
        if dt >= Duration::from_secs(1) {
            let busy = self.shared.busy_ns.load(Relaxed);
            let share = (busy - b0) as f64 / dt.as_nanos() as f64;
            self.load = (now, busy);
            self.emit(Event::Load(share.clamp(0.0, 1.0) as f32));
        }
    }

    fn stop(&mut self) {
        if self.running.take().is_some() {
            self.fade_out();
            self.p.stop();
            self.shared.running.store(false, Relaxed);
            self.shared.model.store(encode_model(None), Relaxed);
            self.shared.inference_degraded.store(false, Relaxed);
        }
        if self.degraded == Some(Degraded::Inference) {
            self.undegrade();
        }
    }

    /// Fades the running output to silence and holds it there without stopping the streams,
    /// waiting (bounded) for the fade to finish. Used before Voice Isolation loads, so a
    /// non-isolating stream stops passing background voices at once. Cleared by the next start.
    /// If the output callback does not confirm silence in time (stalled or late), the streams
    /// are stopped instead, so a late callback cannot play anything while the model loads.
    fn mute_output(&mut self) {
        let s = self.shared.clone();
        if !s.mute_output.swap(true, Release) {
            s.mute_silent.store(false, Release);
        }
        let deadline = Instant::now() + STOP_FADE_WAIT;
        while !s.mute_silent.load(Acquire) && Instant::now() < deadline {
            if let Some(f) = &mut self.mute_wait {
                f();
                if s.mute_silent.load(Acquire) {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        if !s.mute_silent.load(Acquire) {
            self.stop();
        }
    }

    /// Asks the output callback to fade to silence and waits (bounded) until it has, so stopping
    /// the streams does not cut audio mid-waveform (a click).
    fn fade_out(&self) {
        let s = &self.shared;
        s.stop_fade.store(STOP_FADE_REQUESTED, Release);
        let deadline = Instant::now() + STOP_FADE_WAIT;
        while s.stop_fade.load(Acquire) != STOP_FADE_DONE && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// The model to run: what the tier asks for, unless that failed to load. In bypass, an
    /// isolating tier uses `FALLBACK` so starting a call with processing off never depends on
    /// loading the isolation model; while denoising, a failed isolating model stays requested
    /// so `reconcile` runs nothing and stays fail-closed.
    fn effective_model(&self, mode: Mode, input: &str) -> Model {
        let requested = (self.tier_model)(self.settings.tier);
        let already_running = self
            .running
            .as_ref()
            .is_some_and(|r| r.model == requested && r.input == input);
        if mode == Mode::Bypass && requested.is_isolating() && !already_running {
            return FALLBACK;
        }
        if self.failed != Some(requested) || (requested.is_isolating() && mode == Mode::Denoise) {
            requested
        } else {
            FALLBACK
        }
    }

    /// Builds the chain for `key`. If its model cannot load and is not already the fallback,
    /// remembers the failure, reports it once and switches `key` to the fallback. An isolating
    /// model is never replaced: its failure is reported as [`Event::Degraded`] and returned.
    fn load_chain(&mut self, key: &mut RunKey) -> Result<Chain, String> {
        match (self.loader)(key.model) {
            Ok(c) => Ok(c),
            Err(reason) if key.model.is_isolating() => {
                self.failed = Some(key.model);
                self.degrade(
                    Degraded::Load,
                    format!(
                        "Voice Isolation ({}) could not load: {reason}. Oto Microphone is muted \
                         so background voices cannot leak; pick another mode to unmute",
                        key.model.name()
                    ),
                );
                Err(reason)
            }
            Err(reason) if key.model != FALLBACK => {
                let requested = key.model;
                self.failed = Some(requested);
                key.model = FALLBACK;
                self.emit(Event::ModelFallback {
                    requested,
                    effective: FALLBACK,
                    reason,
                });
                (self.loader)(FALLBACK)
            }
            Err(e) => Err(e),
        }
    }

    fn driver_gate(&self) -> Gate {
        match self.p.driver_status() {
            DriverStatus::Absent => Gate::Missing,
            DriverStatus::Unknown => Gate::Unknown,
            DriverStatus::Loaded(rev) if !crate::driver_compatible(rev, self.min_driver) => {
                Gate::Incompatible(rev)
            }
            DriverStatus::Loaded(_) => Gate::Ok,
        }
    }

    pub fn reconcile(&mut self) {
        let gate = self.driver_gate();
        // A transient Unknown (e.g. coreaudiod restarting) neither stops nor reopens running
        // streams, and leaves client/error state untouched until the driver can be queried again;
        // the next reconcile (device-list change or tick) asks again. Still honor Voice
        // Isolation's fail-closed invariant so a non-isolating or bypassed stream cannot leak
        // unisolated audio while reopening is deferred.
        if gate == Gate::Unknown {
            let requested = (self.tier_model)(self.settings.tier);
            if let Some(running) = &self.running {
                if !self.settings.enabled {
                    self.ran_bypassed = true;
                    self.shared.denoise.store(false, Relaxed);
                    self.shared.mute_output.store(false, Release);
                    if self.degraded == Some(Degraded::Inference) {
                        self.undegrade();
                    }
                } else if requested.is_isolating()
                    && (!running.model.is_isolating() || self.ran_bypassed)
                {
                    self.mute_output();
                } else if !requested.is_isolating() {
                    self.shared.denoise.store(true, Relaxed);
                    self.shared.mute_output.store(false, Release);
                }
            }
            return;
        }
        let driver = gate == Gate::Ok;
        let problem = (!driver).then_some(gate);
        if problem != self.driver_problem {
            match problem {
                Some(Gate::Incompatible(rev)) => {
                    self.emit(Event::DriverIncompatible {
                        loaded: rev,
                        min_required: self.min_driver,
                    });
                    self.last_error = None;
                    self.fault = true;
                }
                Some(_) => {
                    let msg = crate::mic_unavailable_message().to_owned();
                    self.emit(Event::Error(msg.clone()));
                    self.last_error = Some(msg);
                    self.fault = true;
                }
                None => {
                    // Driver is back: clear any remembered error so a still-present non-driver
                    // error (e.g. "no microphone found") is reported instead of deduplicated away.
                    self.last_error = None;
                }
            }
            self.driver_problem = problem;
        }
        // Client activity is independent of driver compatibility: a call on a legacy driver must
        // still look active so the UI does not install or uninstall mid-call.
        let clients = gate != Gate::Missing && (self.force_clients || self.p.clients_active());
        if clients != self.clients {
            self.clients = clients;
            self.emit(Event::ClientsActive(clients));
        }
        let mut mode = decide(self.settings.enabled, clients, driver);
        if self.inert.load(Acquire) {
            // An update candidate before its commit: the old app may still be finishing, so
            // touch no device. Apps waiting on Oto Microphone are served after the commit.
            mode = Mode::Idle;
        }
        let requested = (self.tier_model)(self.settings.tier);
        if (self.degraded == Some(Degraded::Load)
            && (self.failed != Some(requested) || !self.settings.enabled))
            || (self.degraded == Some(Degraded::Inference) && !self.settings.enabled)
        {
            // Another mode was picked, or processing was turned off (even while idle/bypassed):
            // the mic is no longer muted by the failure. `self.failed` stays cached so turning
            // Voice Isolation back on fails closed again.
            self.undegrade();
        }
        self.shared.denoise.store(mode == Mode::Denoise, Relaxed);
        self.shared.max_atten_bits.store(
            self.settings.strength.max_attenuation_db().to_bits(),
            Relaxed,
        );
        self.shared
            .voice_preset
            .store(self.settings.voice_preset.to_u8(), Relaxed);
        if mode == Mode::Idle {
            self.stop();
            self.retry_at = None;
            if gate == Gate::Ok {
                // Nothing needs to run and nothing is missing: any earlier error is moot.
                self.recovered();
            }
            return;
        }
        let Some(input) = self.p.resolve_input(self.settings.input_device.as_deref()) else {
            self.stop();
            self.error("no microphone found".into());
            return;
        };
        let model = self.effective_model(mode, &input);
        let mut key = RunKey { input, model };
        if self.running.is_some() && mode == Mode::Bypass {
            self.ran_bypassed = true;
        }
        if self.running.as_ref() == Some(&key) {
            if !(mode == Mode::Denoise && key.model.is_isolating() && self.ran_bypassed) {
                self.shared.mute_output.store(false, Release);
                return;
            }
            // Voice Isolation is back on mid-call, but the ring still holds bypassed (raw) mic
            // audio. Silence the output and rebuild the streams, so none of it plays.
            self.mute_output();
            self.stop();
        }
        if key.model.is_isolating()
            && self
                .running
                .as_ref()
                .is_some_and(|r| !r.model.is_isolating() || self.ran_bypassed)
        {
            // Voice Isolation is about to load (or has failed), or the old stream ran bypassed:
            // silence the old stream now so it cannot pass queued raw audio while loading.
            self.mute_output();
        }
        if key.model.is_isolating() && self.failed == Some(key.model) {
            // Failed to load before: stay silent until the tier changes (no retry timer).
            // Driver and mic are present, so clear any stale driver/mic error before reporting
            // Degraded (or re-emitting it after a prior bypass).
            self.stop();
            self.recovered();
            self.degrade(
                Degraded::Load,
                format!(
                    "Voice Isolation ({}) could not load. Oto Microphone is muted \
                     so background voices cannot leak; pick another mode to unmute",
                    key.model.name()
                ),
            );
            return;
        }
        if self.retry_at.is_some_and(|t| Instant::now() < t) {
            self.stop();
            return;
        }
        // Allocates and may load a model: fine here, this is the control thread. Loaded before
        // the old streams stop, so a model that fails to load falls back without a restart when
        // the fallback is what already runs.
        let chain = match self.load_chain(&mut key) {
            Ok(c) => c,
            Err(_) if key.model.is_isolating() => {
                // Fail closed: no fallback model, no raw mic. Degraded is reported; driver and
                // mic are healthy, so clear any stale driver/mic error.
                self.stop();
                self.recovered();
                return;
            }
            Err(e) => {
                self.stop();
                self.error(e);
                self.retry_at = Some(Instant::now() + RETRY);
                return;
            }
        };
        if self.running.as_ref() == Some(&key) {
            self.shared.mute_output.store(false, Release);
            return;
        }
        self.stop();
        // The new streams are what was asked for: unmuted from their first sample.
        self.shared.mute_output.store(false, Release);
        self.shared.mute_silent.store(false, Release);
        let started = self.p.start(&key.input, chain, &self.shared);
        // Opening devices can take a while (Bluetooth: seconds). The stall watchdog and the
        // load meter count from when the streams were actually started, not from before.
        let now = Instant::now();
        match started {
            Ok(()) => {
                self.shared
                    .model
                    .store(encode_model(Some(key.model)), Relaxed);
                self.running = Some(key);
                self.ran_bypassed = mode == Mode::Bypass;
                self.shared.stream_starts.fetch_add(1, Relaxed);
                self.shared.running.store(true, Relaxed);
                self.last_error = None;
                self.retry_at = None;
                let s = &self.shared;
                self.watch = (now, s.in_cycles.load(Relaxed), s.out_cycles.load(Relaxed));
                self.load = (now, s.busy_ns.load(Relaxed));
            }
            Err(e) => {
                self.error(e);
                self.retry_at = Some(now + RETRY);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{InputDevice, Levels, Strength, VoicePreset};
    use std::sync::mpsc;

    #[derive(Default)]
    struct Fake {
        driver: bool,
        /// Overrides `driver` when set.
        status: Option<DriverStatus>,
        clients: bool,
        inputs: Vec<&'static str>,
        default: Option<&'static str>,
        fail: bool,
        started: Vec<String>,
        stops: usize,
        live: bool,
    }

    impl Platform for Fake {
        fn driver_status(&self) -> DriverStatus {
            self.status.unwrap_or(if self.driver {
                DriverStatus::Loaded(crate::BUNDLED_DRIVER_VERSION)
            } else {
                DriverStatus::Absent
            })
        }
        fn clients_active(&self) -> bool {
            self.clients
        }
        fn input_devices(&self) -> Vec<InputDevice> {
            Vec::new()
        }
        fn resolve_input(&self, preferred: Option<&str>) -> Option<String> {
            preferred
                .filter(|p| self.inputs.contains(p))
                .or(self.default)
                .map(str::to_owned)
        }
        fn start(&mut self, input: &str, _chain: Chain, _s: &Arc<Shared>) -> Result<(), String> {
            if self.fail {
                return Err("boom".into());
            }
            assert!(!self.live, "start while running");
            self.live = true;
            self.started.push(input.to_owned());
            Ok(())
        }
        fn stop(&mut self) {
            assert!(self.live, "stop while stopped");
            self.live = false;
            self.stops += 1;
        }
        fn refresh(&mut self) {}
    }

    fn ctl(f: Fake, enabled: bool) -> (Control<Fake>, mpsc::Receiver<Event>) {
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared::new(Arc::new(Levels::default()), None));
        let s = Settings {
            enabled,
            ..Default::default()
        };
        (Control::new(f, s, false, shared, tx), rx)
    }

    fn fake() -> Fake {
        Fake {
            driver: true,
            inputs: vec!["builtin", "usb"],
            default: Some("builtin"),
            ..Default::default()
        }
    }

    #[test]
    fn decide_table() {
        assert_eq!(decide(true, false, true), Mode::Idle);
        assert_eq!(decide(false, false, true), Mode::Idle);
        assert_eq!(decide(false, true, true), Mode::Bypass);
        assert_eq!(decide(true, true, true), Mode::Denoise);
        assert_eq!(decide(true, true, false), Mode::Idle);
    }

    #[test]
    fn streams_follow_enabled_times_clients() {
        for enabled in [false, true] {
            let (mut c, rx) = ctl(fake(), enabled);
            c.reconcile();
            assert!(!c.p.live, "idle with no clients (enabled={enabled})");
            assert!(rx.try_iter().next().is_none());

            c.p.clients = true;
            c.reconcile();
            assert!(
                c.p.live,
                "streams run when clients are active (enabled={enabled})"
            );
            assert_eq!(c.shared.denoise.load(Relaxed), enabled);
            assert_eq!(
                rx.try_iter().collect::<Vec<_>>(),
                [Event::ClientsActive(true)]
            );

            // Toggling enabled while running only flips denoise, it does not restart streams.
            c.handle(Msg::Cmd(Command::SetEnabled(!enabled)));
            c.reconcile();
            assert_eq!(c.shared.denoise.load(Relaxed), !enabled);
            assert_eq!(c.p.started.len(), 1);

            c.p.clients = false;
            c.reconcile();
            assert!(!c.p.live);
            assert_eq!(
                rx.try_iter().collect::<Vec<_>>(),
                [Event::ClientsActive(false)]
            );
        }
    }

    #[test]
    fn no_driver_means_idle_and_one_error() {
        let (mut c, rx) = ctl(
            Fake {
                driver: false,
                clients: true,
                ..fake()
            },
            true,
        );
        c.reconcile();
        c.reconcile();
        assert!(!c.p.live);
        let ev: Vec<_> = rx.try_iter().collect();
        assert_eq!(ev.len(), 1);
        assert!(matches!(ev[0], Event::Error(_)));
    }

    #[test]
    fn incompatible_driver_refuses_streams_with_one_event() {
        let (c, rx) = ctl(
            Fake {
                clients: true,
                status: Some(DriverStatus::Loaded(1)),
                ..fake()
            },
            true,
        );
        let mut c = c.with_min_driver(2);
        c.reconcile();
        c.reconcile();
        assert!(!c.p.live);
        let ev: Vec<_> = rx.try_iter().collect();
        assert_eq!(
            ev,
            [
                Event::DriverIncompatible {
                    loaded: 1,
                    min_required: 2
                },
                Event::ClientsActive(true),
            ]
        );
        // Client activity continues to be tracked even while incompatible, without opening streams.
        c.p.clients = false;
        c.reconcile();
        assert!(!c.p.live);
        assert_eq!(
            rx.try_iter().collect::<Vec<_>>(),
            [Event::ClientsActive(false)]
        );
        c.p.clients = true;
        c.reconcile();
        assert!(!c.p.live);
        assert_eq!(
            rx.try_iter().collect::<Vec<_>>(),
            [Event::ClientsActive(true)]
        );
        // The driver is updated (and coreaudiod restarted): streams start.
        c.p.status = Some(DriverStatus::Loaded(2));
        c.handle(Msg::Hal(HalEvent::DeviceList));
        c.reconcile();
        assert!(c.p.live);
        // Nothing records any more and the driver is fine: the problem is over.
        c.p.clients = false;
        c.reconcile();
        assert!(rx.try_iter().any(|e| e == Event::Recovered));
    }

    #[test]
    fn legacy_driver_is_incompatible() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                status: Some(DriverStatus::Loaded(0)),
                ..fake()
            },
            true,
        );
        c.reconcile();
        c.reconcile();
        assert!(!c.p.live);
        let ev: Vec<_> = rx.try_iter().collect();
        assert_eq!(
            ev,
            [
                Event::DriverIncompatible {
                    loaded: 0,
                    min_required: crate::MIN_COMPATIBLE_DRIVER_VERSION
                },
                Event::ClientsActive(true),
            ]
        );
    }

    #[test]
    fn unknown_driver_at_start_waits_without_an_error() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                status: Some(DriverStatus::Unknown),
                ..fake()
            },
            true,
        );
        c.reconcile();
        c.reconcile();
        assert!(!c.p.live, "no streams on an unknown driver");
        assert!(
            !rx.try_iter().any(|e| matches!(e, Event::Error(_))),
            "Unknown is not reported as missing or incompatible"
        );
        // coreaudiod finished loading: the device-list change retries.
        c.p.status = None;
        c.handle(Msg::Hal(HalEvent::DeviceList));
        c.reconcile();
        assert!(c.p.live);
    }

    #[test]
    fn transient_unknown_keeps_running_streams() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.reconcile();
        assert!(c.p.live);
        let _ = rx.try_iter().count();
        // While Unknown, transient HAL errors (clients_active returning false) or settings changes
        // must neither stop nor reopen running streams until driver status is known again.
        c.p.status = Some(DriverStatus::Unknown);
        c.p.clients = false;
        c.handle(Msg::Cmd(Command::SetInputDevice(Some("usb".into()))));
        c.reconcile();
        c.reconcile();
        assert!(c.p.live, "not torn down on a transient Unknown");
        assert_eq!(c.p.stops, 0);
        assert_eq!(c.p.started, ["builtin"], "not reopened while Unknown");
        assert!(
            rx.try_iter().next().is_none(),
            "no error or ClientsActive(false) while Unknown"
        );
        // Restore clients for the next phase.
        c.p.clients = true;
        // A missing driver still reported earlier stays reported through Unknown (no repeat).
        c.p.status = Some(DriverStatus::Absent);
        c.reconcile();
        assert!(!c.p.live);
        c.p.status = Some(DriverStatus::Unknown);
        c.reconcile();
        c.p.status = Some(DriverStatus::Absent);
        c.reconcile();
        let errors = rx
            .try_iter()
            .filter(|e| matches!(e, Event::Error(_)))
            .count();
        assert_eq!(errors, 1);
    }

    #[test]
    fn inert_candidate_opens_no_streams_until_committed() {
        let inert = Arc::new(AtomicBool::new(true));
        let (c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        let mut c = c.with_inert(inert.clone());
        c.reconcile();
        c.handle(Msg::Hal(HalEvent::MicClients));
        c.reconcile();
        c.tick(Instant::now());
        c.reconcile();
        assert!(!c.p.live, "an inert candidate never opens streams");
        assert!(c.p.started.is_empty());
        assert!(!rx.try_iter().any(|e| matches!(e, Event::Error(_))));
        // Commit: the waiting client is served at once.
        inert.store(false, Release);
        c.handle(Msg::Reconcile);
        c.reconcile();
        assert!(c.p.live);
        assert_eq!(c.p.started, ["builtin"]);
    }

    #[test]
    fn device_choice_and_hotplug_fallback() {
        let (mut c, _rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.handle(Msg::Cmd(Command::SetInputDevice(Some("usb".into()))));
        c.reconcile();
        assert_eq!(c.p.started, ["usb"]);
        // Unplug: the device list changes and the chosen mic is gone, fall back to default.
        c.p.inputs.retain(|d| *d != "usb");
        c.handle(Msg::Hal(HalEvent::StreamDevice));
        c.handle(Msg::Hal(HalEvent::DeviceList));
        c.reconcile();
        assert_eq!(c.p.started, ["usb", "builtin"]);
        // Plug back in: preference wins again.
        c.p.inputs.push("usb");
        c.handle(Msg::Hal(HalEvent::DeviceList));
        c.reconcile();
        assert_eq!(c.p.started, ["usb", "builtin", "usb"]);
    }

    #[test]
    fn voice_preset_reaches_shared_state_without_restarting_streams() {
        let (mut c, _rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.reconcile();
        assert_eq!(c.p.started.len(), 1);
        assert_eq!(
            c.shared.voice_preset.load(Relaxed),
            VoicePreset::Off.to_u8()
        );
        for p in [VoicePreset::Broadcast, VoicePreset::Warm, VoicePreset::Off] {
            c.handle(Msg::Cmd(Command::SetVoicePreset(p)));
            // Live before any reconcile, and kept by it.
            assert_eq!(VoicePreset::from_u8(c.shared.voice_preset.load(Relaxed)), p);
            c.reconcile();
            assert_eq!(VoicePreset::from_u8(c.shared.voice_preset.load(Relaxed)), p);
            assert_eq!(c.settings.voice_preset, p);
        }
        assert_eq!(
            c.p.started.len(),
            1,
            "a preset change must not restart audio"
        );
    }

    #[test]
    fn initial_voice_preset_reaches_shared_state() {
        let (tx, _rx) = mpsc::channel();
        let shared = Arc::new(Shared::new(Arc::new(Levels::default()), None));
        let s = Settings {
            enabled: true,
            voice_preset: VoicePreset::Natural,
            ..Default::default()
        };
        let mut c = Control::new(
            Fake {
                clients: true,
                ..fake()
            },
            s,
            false,
            shared,
            tx,
        );
        c.reconcile();
        assert_eq!(
            VoicePreset::from_u8(c.shared.voice_preset.load(Relaxed)),
            VoicePreset::Natural
        );
    }

    #[test]
    fn strength_reaches_shared_state_and_tier_restarts_only_for_another_model() {
        let (mut c, _rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.handle(Msg::Cmd(Command::SetStrength(Strength::Light)));
        c.reconcile();
        assert_eq!(f32::from_bits(c.shared.max_atten_bits.load(Relaxed)), 12.0);
        // Each tier change restarts audio only if it resolves to another model.
        let mut starts = 1;
        let mut last = model_for(Tier::Standard);
        for t in [Tier::Lite, Tier::Standard, Tier::Isolate, Tier::Standard] {
            c.handle(Msg::Cmd(Command::SetTier(t)));
            c.reconcile();
            if model_for(t) != last {
                starts += 1;
                last = model_for(t);
            }
            assert_eq!(c.p.started.len(), starts, "after {t:?}");
        }
        assert_eq!(starts > 1, available_tiers().len() > 1);
    }

    #[test]
    fn available_tiers_resolve_to_distinct_available_models() {
        let tiers = available_tiers();
        assert!(tiers.contains(&Tier::default()));
        let models: Vec<_> = tiers.iter().map(|&t| model_for(t)).collect();
        for (i, m) in models.iter().enumerate() {
            assert!(m.available(), "{m:?} is not in this build");
            assert!(!models[..i].contains(m), "{m:?} offered twice");
        }
        // Nothing reachable is left out.
        for t in ALL_TIERS {
            assert!(models.contains(&model_for(t)) || !model_for(t).available());
        }
        assert_eq!(model_for(Tier::Isolate), Model::Oto1Isolate);
        assert!(Model::Oto1Isolate.is_isolating());
        assert_eq!(tiers, &[Tier::Lite, Tier::Standard, Tier::Isolate]);
    }

    fn errors_and_recoveries(rx: &mpsc::Receiver<Event>) -> Vec<Event> {
        rx.try_iter()
            .filter(|e| matches!(e, Event::Error(_) | Event::Recovered))
            .collect()
    }

    fn advance(c: &Control<Fake>) {
        c.shared.in_cycles.fetch_add(10, Relaxed);
        c.shared.out_cycles.fetch_add(10, Relaxed);
    }

    #[test]
    fn recovery_is_reported_once_when_audio_flows_again() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                fail: true,
                ..fake()
            },
            true,
        );
        c.reconcile();
        assert_eq!(errors_and_recoveries(&rx), [Event::Error("boom".into())]);
        // The start succeeds, but nothing has been heard from the callbacks yet.
        c.p.fail = false;
        c.retry_at = None;
        c.reconcile();
        assert!(c.p.live);
        c.tick(Instant::now());
        assert_eq!(errors_and_recoveries(&rx), []);
        // Both callbacks run: recovered, exactly once.
        advance(&c);
        c.tick(Instant::now());
        assert_eq!(errors_and_recoveries(&rx), [Event::Recovered]);
        advance(&c);
        c.tick(Instant::now());
        c.reconcile();
        assert_eq!(errors_and_recoveries(&rx), []);
    }

    #[test]
    fn no_recovery_without_a_prior_error() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.reconcile();
        advance(&c);
        c.tick(Instant::now());
        c.p.clients = false;
        c.reconcile();
        assert_eq!(errors_and_recoveries(&rx), []);
    }

    #[test]
    fn stall_then_restart_reports_recovery_and_a_repeat_is_reported_again() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.reconcile();
        for round in 0..2 {
            c.tick(Instant::now() + Duration::from_secs(2));
            let ev = errors_and_recoveries(&rx);
            assert!(
                matches!(&ev[..], [Event::Error(e)] if e.contains("stalled")),
                "round {round}: {ev:?}"
            );
            c.reconcile();
            assert!(c.p.live);
            assert_eq!(errors_and_recoveries(&rx), []);
            advance(&c);
            c.tick(Instant::now());
            assert_eq!(errors_and_recoveries(&rx), [Event::Recovered]);
        }
    }

    #[test]
    fn error_is_cleared_when_nothing_needs_to_run() {
        // No mic while an app records: an error. The app stops recording: nothing is wrong
        // any more. It records again: the error is reported again.
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                inputs: vec![],
                default: None,
                ..fake()
            },
            true,
        );
        c.reconcile();
        c.reconcile();
        assert_eq!(
            errors_and_recoveries(&rx),
            [Event::Error("no microphone found".into())]
        );
        c.p.clients = false;
        c.reconcile();
        c.reconcile();
        assert_eq!(errors_and_recoveries(&rx), [Event::Recovered]);
        c.p.clients = true;
        c.reconcile();
        assert_eq!(
            errors_and_recoveries(&rx),
            [Event::Error("no microphone found".into())]
        );
    }

    #[test]
    fn driver_coming_back_clears_its_error() {
        let (mut c, rx) = ctl(
            Fake {
                driver: false,
                ..fake()
            },
            true,
        );
        c.reconcile();
        assert!(matches!(&errors_and_recoveries(&rx)[..], [Event::Error(_)]));
        c.p.driver = true;
        c.reconcile();
        c.reconcile();
        assert_eq!(errors_and_recoveries(&rx), [Event::Recovered]);
    }

    #[test]
    fn stall_clock_starts_after_the_streams_started() {
        /// A device that takes longer than the stall limit to open.
        struct Slow(Fake);
        impl Platform for Slow {
            fn driver_status(&self) -> DriverStatus {
                self.0.driver_status()
            }
            fn clients_active(&self) -> bool {
                self.0.clients_active()
            }
            fn input_devices(&self) -> Vec<InputDevice> {
                Vec::new()
            }
            fn resolve_input(&self, p: Option<&str>) -> Option<String> {
                self.0.resolve_input(p)
            }
            fn start(&mut self, i: &str, c: Chain, s: &Arc<Shared>) -> Result<(), String> {
                std::thread::sleep(STALL + Duration::from_millis(100));
                self.0.start(i, c, s)
            }
            fn stop(&mut self) {
                self.0.stop()
            }
            fn refresh(&mut self) {}
        }
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared::new(Arc::new(Levels::default()), None));
        let s = Settings {
            enabled: true,
            ..Default::default()
        };
        let f = Fake {
            clients: true,
            ..fake()
        };
        let mut c = Control::new(Slow(f), s, false, shared, tx);
        c.reconcile();
        // The first tick right after a slow start must not see a stall.
        c.tick(Instant::now());
        assert!(c.p.0.live);
        assert_eq!(c.p.0.stops, 0);
        assert!(!rx.try_iter().any(|e| matches!(e, Event::Error(_))));
    }

    #[test]
    fn default_input_change_runs_the_hook() {
        use std::sync::atomic::AtomicUsize;
        let (c, _rx) = ctl(fake(), true);
        let n = Arc::new(AtomicUsize::new(0));
        let n2 = n.clone();
        let mut c = c.on_default_input(Box::new(move || {
            n2.fetch_add(1, Relaxed);
        }));
        c.handle(Msg::Hal(HalEvent::DeviceList));
        assert_eq!(n.load(Relaxed), 0);
        c.handle(Msg::Hal(HalEvent::DefaultInput));
        assert_eq!(n.load(Relaxed), 1);
    }

    #[test]
    fn start_failure_reports_once_and_backs_off() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                fail: true,
                ..fake()
            },
            true,
        );
        c.reconcile();
        c.reconcile();
        let errs = rx
            .try_iter()
            .filter(|e| matches!(e, Event::Error(_)))
            .count();
        assert_eq!(errs, 1);
        assert!(c.retry_at.is_some());
        c.p.fail = false;
        c.retry_at = Some(Instant::now());
        c.reconcile();
        assert!(c.p.live);
    }

    /// A controller whose Standard tier asks for Oto-1 Clean and whose Oto-1 Clean never loads
    /// (so it falls back to `FALLBACK` = Oto-1 Lite Clean). Returns the models it tried to load.
    fn clean_fails(c: &mut Control<Fake>) -> std::rc::Rc<std::cell::RefCell<Vec<Model>>> {
        c.tier_model = |t| match t {
            Tier::Lite => Model::Oto1LiteClean,
            Tier::Standard | Tier::Isolate => Model::Oto1Clean,
        };
        let loads = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let l = loads.clone();
        c.loader = Box::new(move |m| {
            l.borrow_mut().push(m);
            match m {
                Model::Oto1LiteClean => Ok(Chain::with_denoiser(
                    m,
                    Box::new(oto_dsp::Passthrough::new(512)),
                )),
                _ => Err(format!("cannot load {}", m.name())),
            }
        });
        loads
    }

    /// A loader for which every model loads cheaply (the Fake ignores the chain).
    fn loads_anything(m: Model) -> Result<Chain, String> {
        Ok(Chain::with_denoiser(
            m,
            Box::new(oto_dsp::Passthrough::new(512)),
        ))
    }

    /// What `Stats::model` reports.
    fn running_model<P: Platform>(c: &Control<P>) -> Option<Model> {
        crate::pipeline::decode_model(c.shared.model.load(Relaxed))
    }

    fn fallbacks(ev: &[Event]) -> usize {
        ev.iter()
            .filter(|e| matches!(e, Event::ModelFallback { .. }))
            .count()
    }

    #[test]
    fn model_load_failure_falls_back_once_without_restarting() {
        use Model::{Oto1Clean as Clean, Oto1LiteClean as Lite};
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        let loads = clean_fails(&mut c);
        c.reconcile();
        assert!(c.p.live);
        assert_eq!(*loads.borrow(), [Clean, Lite]);
        assert_eq!(running_model(&c), Some(Lite));
        let ev: Vec<_> = rx.try_iter().collect();
        assert!(
            ev.contains(&Event::ModelFallback {
                requested: Clean,
                effective: Lite,
                reason: "cannot load Oto-1 Clean".into(),
            }),
            "{ev:?}"
        );
        // A notice, not an error.
        assert!(!ev.iter().any(|e| matches!(e, Event::Error(_))));
        assert!(c.retry_at.is_none());

        // The tier still asks for Oto-1 Clean, but nothing retries or restarts.
        for _ in 0..10 {
            advance(&c);
            c.tick(Instant::now());
            c.reconcile();
        }
        assert_eq!(c.p.started.len(), 1);
        assert_eq!(c.p.stops, 0);
        assert_eq!(loads.borrow().len(), 2);

        // The app stops recording and starts again: Lite, without trying Clean.
        c.p.clients = false;
        c.reconcile();
        assert!(!c.p.live);
        assert_eq!(running_model(&c), None);
        c.p.clients = true;
        c.reconcile();
        assert!(c.p.live);
        assert_eq!(*loads.borrow(), [Clean, Lite, Lite]);
        assert_eq!(running_model(&c), Some(Lite));
        assert_eq!(fallbacks(&rx.try_iter().collect::<Vec<_>>()), 0);

        // Re-sending the same tier is not a change: still remembered.
        c.handle(Msg::Cmd(Command::SetTier(Tier::Standard)));
        c.reconcile();
        assert_eq!(loads.borrow().len(), 3);
        assert_eq!(c.p.started.len(), 2);
    }

    #[test]
    fn changing_tier_clears_the_remembered_failure() {
        use Model::{Oto1Clean as Clean, Oto1LiteClean as Lite};
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        let loads = clean_fails(&mut c);
        c.reconcile();
        assert_eq!(fallbacks(&rx.try_iter().collect::<Vec<_>>()), 1);
        // Standard → Isolate (mapped to Clean here) asks for the same model: tried again, fails
        // again, and since the fallback already runs, audio is not restarted.
        c.handle(Msg::Cmd(Command::SetTier(Tier::Isolate)));
        c.reconcile();
        assert_eq!(*loads.borrow(), [Clean, Lite, Clean, Lite]);
        assert_eq!(c.p.started.len(), 1);
        assert_eq!(c.p.stops, 0);
        assert_eq!(fallbacks(&rx.try_iter().collect::<Vec<_>>()), 1);
        // Lite is already running; back to Standard tries Clean again, which now loads.
        c.handle(Msg::Cmd(Command::SetTier(Tier::Lite)));
        c.reconcile();
        assert_eq!(loads.borrow().len(), 4, "Lite is already running");
        c.loader = Box::new(loads_anything);
        c.handle(Msg::Cmd(Command::SetTier(Tier::Standard)));
        c.reconcile();
        assert_eq!(running_model(&c), Some(Clean));
        assert_eq!(c.p.started.len(), 2);
        assert_eq!(fallbacks(&rx.try_iter().collect::<Vec<_>>()), 0);
    }

    fn isolate_tiers(t: Tier) -> Model {
        match t {
            Tier::Isolate => Model::Oto1Isolate,
            _ => Model::Oto1LiteClean,
        }
    }

    #[test]
    fn voice_isolation_load_failure_stays_silent_and_never_falls_back() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        let loads = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let l = loads.clone();
        c.tier_model = isolate_tiers;
        c.loader = Box::new(move |m| {
            l.borrow_mut().push(m);
            match m {
                Model::Oto1Isolate => Err("no weights".into()),
                _ => loads_anything(m),
            }
        });
        c.settings.tier = Tier::Isolate;
        for _ in 0..5 {
            c.reconcile();
            advance(&c);
            c.tick(Instant::now());
        }
        // Nothing runs (Oto Microphone is silent), one attempt, no fallback, no retry timer.
        assert!(!c.p.live);
        assert!(c.p.started.is_empty());
        assert_eq!(*loads.borrow(), [Model::Oto1Isolate]);
        assert_eq!(running_model(&c), None);
        assert!(c.retry_at.is_none());
        let ev: Vec<_> = rx.try_iter().collect();
        assert_eq!(fallbacks(&ev), 0, "{ev:?}");
        assert!(!ev.iter().any(|e| matches!(e, Event::Error(_))), "{ev:?}");
        let degraded: Vec<_> = ev
            .iter()
            .filter(|e| matches!(e, Event::Degraded(_)))
            .collect();
        assert_eq!(degraded.len(), 1, "{ev:?}");
        assert!(matches!(degraded[0], Event::Degraded(m) if m.contains("muted")));

        // Bypass is the user's explicit request for the raw mic: it plays (via the fallback
        // chain, bypassed); enabling again goes silent without a new load attempt.
        c.handle(Msg::Cmd(Command::SetEnabled(false)));
        c.reconcile();
        assert!(c.p.live);
        assert!(!c.shared.denoise.load(Relaxed));
        c.handle(Msg::Cmd(Command::SetEnabled(true)));
        c.reconcile();
        assert!(!c.p.live);
        assert_eq!(loads.borrow().len(), 2, "{:?}", loads.borrow());

        // Another mode clears it, and that mode runs.
        c.handle(Msg::Cmd(Command::SetTier(Tier::Lite)));
        c.reconcile();
        assert!(c.p.live);
        assert_eq!(running_model(&c), Some(Model::Oto1LiteClean));
        let ev: Vec<_> = rx.try_iter().collect();
        assert!(ev.contains(&Event::DegradedCleared), "{ev:?}");
        assert!(!ev.contains(&Event::Recovered), "{ev:?}");
        assert!(
            !c.shared.mute_output.load(Relaxed),
            "new streams start unmuted"
        );
    }

    #[test]
    fn switching_to_voice_isolation_mutes_the_old_stream_before_loading() {
        let (mut c, _rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.tier_model = isolate_tiers;
        let shared = c.shared.clone();
        let muted_at_load = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let m2 = muted_at_load.clone();
        c.loader = Box::new(move |m| {
            m2.borrow_mut().push((m, shared.mute_output.load(Relaxed)));
            loads_anything(m)
        });
        c.settings.tier = Tier::Lite;
        c.reconcile();
        c.handle(Msg::Cmd(Command::SetTier(Tier::Isolate)));
        c.reconcile();
        assert_eq!(
            *muted_at_load.borrow(),
            [(Model::Oto1LiteClean, false), (Model::Oto1Isolate, true)]
        );
        assert_eq!(running_model(&c), Some(Model::Oto1Isolate));
        assert!(!c.shared.mute_output.load(Relaxed), "unmuted once it runs");
        // Leaving Voice Isolation does not mute: the new stream is the user's choice.
        c.handle(Msg::Cmd(Command::SetTier(Tier::Lite)));
        c.reconcile();
        assert_eq!(
            muted_at_load.borrow().last(),
            Some(&(Model::Oto1LiteClean, false))
        );
    }

    #[test]
    fn voice_isolation_during_unknown_mutes_non_isolating_and_bypassed_streams() {
        let (mut c, _rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.tier_model = isolate_tiers;
        c.loader = Box::new(loads_anything);
        // Simulate a live output callback confirming the mute fade so streams stay running
        // (matching real audio callbacks instead of falling back to stop()).
        let sh = c.shared.clone();
        c.mute_wait = Some(Box::new(move || sh.mute_silent.store(true, Release)));
        c.settings.tier = Tier::Lite;
        c.reconcile();
        assert_eq!(running_model(&c), Some(Model::Oto1LiteClean));
        assert!(!c.shared.mute_output.load(Relaxed));

        // Selecting Voice Isolation while driver status is Unknown must mute the non-isolating
        // stream immediately without reopening streams.
        c.p.status = Some(DriverStatus::Unknown);
        c.handle(Msg::Cmd(Command::SetTier(Tier::Isolate)));
        c.reconcile();
        assert!(c.p.live, "stream stays running while muted");
        assert!(
            c.shared.mute_output.load(Relaxed),
            "fail closed while Unknown"
        );
        assert_eq!(c.p.started.len(), 1, "reopen deferred while Unknown");

        // Switching back to Lite during Unknown clears the transition mute without reopening.
        c.handle(Msg::Cmd(Command::SetTier(Tier::Lite)));
        c.reconcile();
        assert!(
            !c.shared.mute_output.load(Relaxed),
            "leaving Voice Isolation during Unknown unmutes the running stream"
        );
        assert_eq!(c.p.started.len(), 1);

        // Selecting Voice Isolation then disabling processing (bypass) during Unknown also clears
        // the transition mute.
        c.handle(Msg::Cmd(Command::SetTier(Tier::Isolate)));
        c.reconcile();
        assert!(c.shared.mute_output.load(Relaxed));
        c.handle(Msg::Cmd(Command::SetEnabled(false)));
        c.reconcile();
        assert!(!c.shared.mute_output.load(Relaxed));
        assert!(!c.shared.denoise.load(Relaxed));
        assert_eq!(c.p.started.len(), 1);

        // Even if the driver returns while matching the already-running Lite stream after a
        // transition mute, the matching-stream early return must clear mute_output.
        c.handle(Msg::Cmd(Command::SetEnabled(true)));
        c.reconcile();
        assert!(c.shared.mute_output.load(Relaxed));
        c.handle(Msg::Cmd(Command::SetTier(Tier::Lite)));
        c.p.status = None;
        c.reconcile();
        assert!(!c.shared.mute_output.load(Relaxed));
        assert_eq!(c.p.started.len(), 1, "no needless stream rebuild for Lite");

        // Now select Voice Isolation during Unknown and let the driver return: rebuilds to
        // Oto-1 Isolate and unmutes.
        c.p.status = Some(DriverStatus::Unknown);
        c.handle(Msg::Cmd(Command::SetTier(Tier::Isolate)));
        c.reconcile();
        assert!(c.shared.mute_output.load(Relaxed));
        c.p.status = None;
        c.reconcile();
        assert_eq!(running_model(&c), Some(Model::Oto1Isolate));
        assert!(!c.shared.mute_output.load(Relaxed));
        assert_eq!(c.p.started.len(), 2);

        // Bypassing then re-enabling Voice Isolation during Unknown must also fail closed until
        // the driver returns and streams can be rebuilt cleanly.
        c.p.status = Some(DriverStatus::Unknown);
        c.handle(Msg::Cmd(Command::SetEnabled(false)));
        c.reconcile();
        assert!(!c.shared.denoise.load(Relaxed));
        assert!(!c.shared.mute_output.load(Relaxed));
        c.handle(Msg::Cmd(Command::SetEnabled(true)));
        c.reconcile();
        assert!(
            c.shared.mute_output.load(Relaxed),
            "re-enabling bypassed Voice Isolation during Unknown must mute"
        );
        assert_eq!(c.p.started.len(), 2, "still deferred while Unknown");

        c.p.status = None;
        c.reconcile();
        assert_eq!(c.p.started.len(), 3, "rebuilt once driver status is known");
        assert!(!c.shared.mute_output.load(Relaxed));
    }

    #[test]
    fn fallback_to_running_stream_after_unknown_mute_unmutes() {
        let (mut c, _rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.tier_model = |t| match t {
            Tier::Isolate => Model::Oto1Isolate,
            Tier::Standard => Model::Oto1Clean,
            Tier::Lite => Model::Oto1LiteClean,
        };
        c.loader = Box::new(|m| match m {
            Model::Oto1Clean => Err("clean unavailable".into()),
            _ => loads_anything(m),
        });
        let sh = c.shared.clone();
        c.mute_wait = Some(Box::new(move || sh.mute_silent.store(true, Release)));
        c.settings.tier = Tier::Lite;
        c.reconcile();
        assert_eq!(running_model(&c), Some(Model::Oto1LiteClean));

        // Mute via Isolate during Unknown, then recover while selecting Standard whose model fails
        // to load and falls back to the already-running Lite stream: must unmute.
        c.p.status = Some(DriverStatus::Unknown);
        c.handle(Msg::Cmd(Command::SetTier(Tier::Isolate)));
        c.reconcile();
        assert!(c.shared.mute_output.load(Relaxed));
        c.handle(Msg::Cmd(Command::SetTier(Tier::Standard)));
        c.p.status = None;
        c.reconcile();
        assert_eq!(running_model(&c), Some(Model::Oto1LiteClean));
        assert_eq!(c.p.started.len(), 1, "kept running fallback stream");
        assert!(
            !c.shared.mute_output.load(Relaxed),
            "post-load matching-stream fallback must clear transition mute"
        );
    }

    #[test]
    fn voice_isolation_inference_error_is_reported_degraded_then_recovered() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.tier_model = isolate_tiers;
        c.loader = Box::new(loads_anything);
        c.settings.tier = Tier::Isolate;
        c.reconcile();
        assert_eq!(running_model(&c), Some(Model::Oto1Isolate));
        assert_eq!(
            rx.try_iter().collect::<Vec<_>>(),
            [Event::ClientsActive(true)]
        );
        advance(&c);
        c.tick(Instant::now());
        assert!(rx.try_iter().next().is_none());
        c.shared.inference_degraded.store(true, Relaxed);
        advance(&c);
        c.tick(Instant::now());
        c.shared.inference_degraded.store(false, Relaxed);
        advance(&c);
        c.tick(Instant::now());
        let ev: Vec<_> = rx.try_iter().collect();
        assert!(
            matches!(&ev[..], [Event::Degraded(m), Event::DegradedCleared] if m.contains("inference error")),
            "{ev:?}"
        );
        // Non-isolating models do not report inference errors as degraded.
        c.handle(Msg::Cmd(Command::SetTier(Tier::Lite)));
        c.reconcile();
        c.shared.inference_degraded.store(true, Relaxed);
        advance(&c);
        c.tick(Instant::now());
        assert!(!rx.try_iter().any(|e| matches!(e, Event::Degraded(_))));
    }

    #[test]
    fn device_start_failure_is_an_error_not_a_fallback() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                fail: true,
                ..fake()
            },
            true,
        );
        let loads = clean_fails(&mut c);
        // Oto-1 Clean loads here; it is the device that fails.
        c.loader = Box::new(loads_anything);
        c.reconcile();
        let ev: Vec<_> = rx.try_iter().collect();
        assert_eq!(fallbacks(&ev), 0);
        assert!(ev.contains(&Event::Error("boom".into())));
        assert!(c.retry_at.is_some());
        assert!(c.failed.is_none());
        assert!(loads.borrow().is_empty());
    }

    #[test]
    fn stalled_stream_is_restarted() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.reconcile();
        let t0 = Instant::now();
        c.tick(t0 + Duration::from_secs(2));
        assert!(!c.p.live);
        assert!(rx.try_iter().any(|e| matches!(e, Event::Error(_))));
        c.reconcile();
        assert!(c.p.live);
        assert_eq!(c.p.started.len(), 2);
    }

    /// Output blocks with the time they were rendered.
    type Recording = Arc<std::sync::Mutex<Vec<(Instant, Vec<f32>)>>>;

    /// A platform that runs the real capture and output stages on a thread paced in real time
    /// (256-frame mic, 128-frame sink, 48 kHz), recording every output block with its time.
    #[derive(Default)]
    struct Sim {
        live: Option<(
            Arc<std::sync::atomic::AtomicBool>,
            std::thread::JoinHandle<()>,
        )>,
        rec: Recording,
        models: Vec<Model>,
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
            use crate::pipeline::*;
            const IN: usize = 256;
            const OUT: usize = 128;
            self.models.push(chain.model());
            let (prod, cons) = rtrb::RingBuffer::new(RING_CAPACITY);
            let mut cap = CaptureStage::new(48_000.0, chain, prod, shared.clone())?;
            let target = target_fill(IN, 48_000.0, OUT, 48_000.0);
            let mut out = OutputStage::new(cons, 48_000.0, target, shared.clone())?;
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (st, rec, sh) = (stop.clone(), self.rec.clone(), shared.clone());
            let t = std::thread::spawn(move || {
                let t0 = Instant::now();
                let (mut ni, mut no) = (0u32, 0u32);
                let mut buf = vec![0.0; OUT];
                while !st.load(Acquire) {
                    let ti = Duration::from_secs_f64(ni as f64 * IN as f64 / 48_000.0);
                    let to = Duration::from_secs_f64(no as f64 * OUT as f64 / 48_000.0);
                    let due = ti.min(to);
                    if let Some(wait) = due.checked_sub(t0.elapsed()) {
                        std::thread::sleep(wait);
                    }
                    if ti <= to {
                        cap.process(IN, 0);
                        sh.in_cycles.fetch_add(1, Relaxed);
                        ni += 1;
                    } else {
                        out.render(&mut buf);
                        rec.lock().unwrap().push((Instant::now(), buf.clone()));
                        sh.out_cycles.fetch_add(1, Relaxed);
                        no += 1;
                    }
                }
            });
            self.live = Some((stop, t));
            Ok(())
        }
        fn stop(&mut self) {
            if let Some((stop, t)) = self.live.take() {
                stop.store(true, Release);
                t.join().unwrap();
            }
        }
        fn refresh(&mut self) {}
    }

    /// Voice Isolation turned back on mid-call (bypass → on, same model, same mic): the ring
    /// still holds bypassed raw mic audio from before the command. Past the 10 ms mute fade, not
    /// one sample of it may reach the sink.
    #[test]
    fn reenabling_voice_isolation_mid_call_plays_no_queued_raw_audio() {
        use crate::fault_check::{LEAK_THRESHOLD, silencer};
        use crate::pipeline::STOP_FADE_S;
        let _rt = crate::REALTIME_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut sh = Shared::new(Arc::new(Levels::default()), None);
        let tone: Vec<f32> = (0..4800)
            .map(|k| 0.3 * (2.0 * std::f32::consts::PI * 480.0 * k as f32 / 48_000.0).sin())
            .collect();
        sh.source = Some(tone.into());
        let (tx, _rx) = mpsc::channel();
        let s = Settings {
            enabled: true,
            tier: Tier::Isolate,
            ..Default::default()
        };
        let loader = Box::new(|m: Model| {
            if m.is_isolating() {
                Ok(silencer())
            } else {
                Chain::with_model(m)
            }
        });
        let mut c = Control::new(Sim::default(), s, true, Arc::new(sh), tx)
            .with_models(isolate_tiers, loader);
        c.reconcile();
        assert_eq!(running_model(&c), Some(Model::Oto1Isolate));
        // Bypass mid-call (streams stay on Oto-1 Isolate) so bypassed raw audio fills the ring.
        c.handle(Msg::Cmd(Command::SetEnabled(false)));
        c.reconcile();
        assert_eq!(running_model(&c), Some(Model::Oto1Isolate));
        let play = Duration::from_millis(400);
        let wait_deadline = Instant::now() + Duration::from_secs(3);
        std::thread::sleep(play);
        // On loaded CI VMs the initial bypass ramp can take longer; wait until the trailing
        // 100-block window actually has > 10_000 loud bypassed samples before re-enabling Voice
        // Isolation.
        loop {
            let loud = {
                let r = c.p.rec.lock().unwrap();
                let n = r.len();
                r[n.saturating_sub(100)..n]
                    .iter()
                    .flat_map(|(_, b)| b)
                    .filter(|x| x.abs() > LEAK_THRESHOLD)
                    .count()
            };
            if loud > 10_000 || Instant::now() >= wait_deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // Every block rendered from here on comes after the command.
        let at = c.p.rec.lock().unwrap().len();
        c.handle(Msg::Cmd(Command::SetEnabled(true)));
        c.reconcile();
        std::thread::sleep(play);
        c.stop();
        assert_eq!(c.p.models.len(), 2, "the streams were rebuilt");

        let rec = c.p.rec.lock().unwrap();
        let before = rec[at.saturating_sub(100)..at]
            .iter()
            .flat_map(|(_, b)| b)
            .filter(|x| x.abs() > LEAK_THRESHOLD)
            .count();
        assert!(
            before > 10_000,
            "bypass played the mic ({before} loud samples)"
        );
        // After the command the output may only fade out what was already playing: up to two
        // 128-frame blocks before the mute reaches the output callback, then its linear 10 ms
        // ramp to silence. A sample above that envelope is queued raw mic audio played after
        // Voice Isolation came back on (without the restart, ~15 ms of it at full level).
        let fade = STOP_FADE_S as f32 * 48_000.0;
        let lead = 2 * 128;
        let post: Vec<f32> = rec[at..]
            .iter()
            .flat_map(|(_, b)| b.iter().copied())
            .collect();
        let over: Vec<(usize, f32)> = post
            .iter()
            .enumerate()
            .filter(|&(k, x)| {
                let env = (1.0 - k.saturating_sub(lead) as f32 / fade).max(0.0);
                x.abs() > 0.32 * env + LEAK_THRESHOLD
            })
            .map(|(k, x)| (k, *x))
            .collect();
        assert!(post.len() > 10_000, "checked {}", post.len());
        assert!(
            over.is_empty(),
            "{} raw samples past the fade, first {:?}",
            over.len(),
            over.first()
        );
    }

    /// Plan 0001 step 5: a tier change during a call loads the new model while audio still
    /// plays, fades out over 10 ms, restarts and fades in. Measures the silent gap in both
    /// directions (Standard ↔ Lite) and checks there is no click.
    #[test]
    fn switching_models_mid_call_is_short_and_click_free() {
        let _rt = crate::REALTIME_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        const AUDIBLE: f32 = 0.01;
        let mut sh = Shared::new(Arc::new(Levels::default()), None);
        // 480 Hz at 0.3: a whole number of periods in the loop, < 0.019 per sample.
        let tone: Vec<f32> = (0..4800)
            .map(|k| 0.3 * (2.0 * std::f32::consts::PI * 480.0 * k as f32 / 48_000.0).sin())
            .collect();
        sh.source = Some(tone.into());
        let (tx, _rx) = mpsc::channel();
        // Bypassed, so the tone passes whatever the model (the delay is still the model's).
        let s = Settings {
            enabled: false,
            ..Default::default()
        };
        let mut c = Control::new(Sim::default(), s, true, Arc::new(sh), tx);
        c.tier_model = |t| match t {
            Tier::Lite => Model::Oto1LiteClean,
            Tier::Standard | Tier::Isolate => Model::Oto1Clean,
        };
        c.loader = Box::new(loads_anything);
        let play = Duration::from_millis(700);
        c.reconcile();
        std::thread::sleep(play);
        let mut switches = Vec::new();
        for tier in [Tier::Lite, Tier::Standard] {
            let t = Instant::now();
            c.handle(Msg::Cmd(Command::SetTier(tier)));
            c.reconcile();
            switches.push((t, t.elapsed()));
            std::thread::sleep(play);
        }
        c.stop();
        assert_eq!(
            c.p.models,
            [Model::Oto1Clean, Model::Oto1LiteClean, Model::Oto1Clean]
        );
        // A stalled simulation thread would cause underruns or a far-behind resync, both hard
        // cuts that have nothing to do with switching.
        let glitches = (
            c.shared.underruns.load(Relaxed),
            c.shared.resyncs.load(Relaxed),
        );
        assert_eq!(glitches, (0, 0), "the simulation glitched");

        // Every output sample with its approximate time.
        let rec = c.p.rec.lock().unwrap();
        let samples: Vec<(Instant, f32)> = rec
            .iter()
            .flat_map(|(t, b)| {
                let n = b.len();
                b.iter().enumerate().map(move |(i, &x)| {
                    (*t - Duration::from_secs_f64((n - i) as f64 / 48_000.0), x)
                })
            })
            .collect();
        for (i, &(at, took)) in switches.iter().enumerate() {
            // Audible before the switch, then the longest run without audio after it.
            let mut last = None;
            let mut gap = Duration::ZERO;
            let mut step = 0.0f32;
            let mut step_at = Duration::ZERO;
            let mut prev: Option<f32> = None;
            // Use `skip_while` rather than `filter`: when the simulation thread catches up on
            // two back-to-back blocks, wall-clock backdated sample timestamps can dip slightly
            // backwards across the block boundary; `filter` would splice out the start of the
            // next block and create a synthetic click right at `at - play / 2`.
            for &(t, x) in samples.iter().skip_while(|(t, _)| *t < at - play / 2) {
                if let Some(p) = prev
                    && (x - p).abs() > step
                {
                    step = (x - p).abs();
                    step_at = t.saturating_duration_since(at);
                }
                prev = Some(x);
                if x.abs() > AUDIBLE {
                    if let Some(l) = last {
                        gap = gap.max(t.saturating_duration_since(l));
                    }
                    last = Some(t);
                }
                if t > at + play - Duration::from_millis(100) {
                    break;
                }
            }
            eprintln!(
                "switch {i}: control thread busy {:.1} ms (model load + fade + restart), \
                 silent gap {:.1} ms, largest step {step:.4} at +{:.1} ms",
                took.as_secs_f64() * 1e3,
                gap.as_secs_f64() * 1e3,
                step_at.as_secs_f64() * 1e3,
            );
            assert!(gap < Duration::from_millis(500), "switch {i}: gap {gap:?}");
            assert!(gap > Duration::from_millis(5), "switch {i}: no gap at all?");
            // The tone moves < 0.019 per sample; a cut would step by up to 0.3.
            assert!(step < 0.03, "switch {i}: click, step {step}");
        }
    }

    #[test]
    fn bypass_clears_inference_degraded_and_tick_does_not_reemit() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                ..fake()
            },
            true,
        );
        c.tier_model = isolate_tiers;
        c.loader = Box::new(loads_anything);
        c.handle(Msg::Cmd(Command::SetTier(Tier::Isolate)));
        c.reconcile();
        assert_eq!(running_model(&c), Some(Model::Oto1Isolate));
        let _ = rx.try_iter().count();

        // Simulate a fail-closed inference error reported on tick.
        c.shared.inference_degraded.store(true, Relaxed);
        c.shared.in_cycles.fetch_add(1, Relaxed);
        c.shared.out_cycles.fetch_add(1, Relaxed);
        c.tick(Instant::now());
        let evs: Vec<_> = rx.try_iter().collect();
        assert!(
            evs.iter().any(|e| matches!(e, Event::Degraded(_))),
            "expected Degraded, got {evs:?}"
        );

        // Turning processing off (bypass) clears the banner immediately, and subsequent ticks
        // while bypassed do not re-emit it.
        c.handle(Msg::Cmd(Command::SetEnabled(false)));
        c.reconcile();
        let evs: Vec<_> = rx.try_iter().collect();
        assert!(
            evs.iter().any(|e| matches!(e, Event::DegradedCleared)),
            "expected DegradedCleared on bypass, got {evs:?}"
        );
        c.shared.in_cycles.fetch_add(1, Relaxed);
        c.shared.out_cycles.fetch_add(1, Relaxed);
        c.tick(Instant::now());
        let evs: Vec<_> = rx.try_iter().collect();
        assert!(
            !evs.iter().any(|e| matches!(e, Event::Degraded(_))),
            "bypass tick must not re-emit Degraded: {evs:?}"
        );
    }

    #[test]
    fn driver_recovery_reemits_persisting_no_microphone_error() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                inputs: vec![],
                default: None,
                ..fake()
            },
            true,
        );
        c.reconcile();
        let evs: Vec<_> = rx.try_iter().collect();
        assert!(
            evs.iter()
                .any(|e| matches!(e, Event::Error(m) if m == "no microphone found")),
            "expected initial no-mic error, got {evs:?}"
        );

        // Driver turns incompatible, then recovers while still no mic exists.
        c.p.status = Some(DriverStatus::Loaded(0));
        c.reconcile();
        let evs: Vec<_> = rx.try_iter().collect();
        assert!(
            evs.iter()
                .any(|e| matches!(e, Event::DriverIncompatible { .. })),
            "expected DriverIncompatible, got {evs:?}"
        );

        c.p.status = Some(DriverStatus::Loaded(crate::BUNDLED_DRIVER_VERSION));
        c.reconcile();
        let evs: Vec<_> = rx.try_iter().collect();
        assert!(
            evs.iter()
                .any(|e| matches!(e, Event::Error(m) if m == "no microphone found")),
            "driver recovery must report persisting no-mic error instead of suppressing it: {evs:?}"
        );
    }

    #[test]
    fn driver_recovery_clears_stale_driver_fault_on_isolate_load_failure() {
        let (mut c, rx) = ctl(
            Fake {
                clients: true,
                status: Some(DriverStatus::Loaded(0)),
                ..fake()
            },
            true,
        );
        c.tier_model = isolate_tiers;
        c.loader = Box::new(|m| {
            if m.is_isolating() {
                Err("missing weights".into())
            } else {
                loads_anything(m)
            }
        });
        c.handle(Msg::Cmd(Command::SetTier(Tier::Isolate)));
        c.reconcile();
        let evs: Vec<_> = rx.try_iter().collect();
        assert!(
            evs.iter()
                .any(|e| matches!(e, Event::DriverIncompatible { .. })),
            "expected DriverIncompatible, got {evs:?}"
        );

        // Driver recovers, but Voice Isolation fails closed: the stale driver fault must clear
        // via Event::Recovered alongside Event::Degraded.
        c.p.status = Some(DriverStatus::Loaded(crate::BUNDLED_DRIVER_VERSION));
        c.reconcile();
        let evs: Vec<_> = rx.try_iter().collect();
        assert!(
            evs.iter().any(|e| matches!(e, Event::Recovered)),
            "expected Recovered to clear stale driver error, got {evs:?}"
        );
        assert!(
            evs.iter().any(|e| matches!(e, Event::Degraded(_))),
            "expected Degraded for Isolate load failure, got {evs:?}"
        );
    }
}
