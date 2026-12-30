//! Model-based test for `oto_engine::control::Control<P: Platform>`.

use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use oto_engine::dsp::{Chain, Model, Passthrough};
use oto_engine::pipeline::{STOP_FADE_DONE, STOP_FADE_REQUESTED, Shared, decode_model};
use oto_engine::test_hooks::{Control, HalEvent, Msg, Platform};
use oto_engine::{
    BUNDLED_DRIVER_VERSION, Command, DriverStatus, Event, InputDevice, Levels, Settings, Strength,
    Tier, VoicePreset, model_for,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tear_host::{Choice, Failure, Host, HostCtx, Hosts, Sent, Test, TestInfo, World, expect_eq};

/// Planted bug gated on `ctx.bug` (never touches `crates/`).
/// When enabled, an Isolate load failure silently falls back to a Lite chain instead of failing closed.
const BUG: &str = "isolate-load-fail-falls-back-to-lite";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TierKind {
    Lite,
    Standard,
    Isolate,
}

impl TierKind {
    fn to_tier(self) -> Tier {
        match self {
            Self::Lite => Tier::Lite,
            Self::Standard => Tier::Standard,
            Self::Isolate => Tier::Isolate,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputChoice {
    Auto,
    MicA,
    MicB,
    Missing,
}

impl InputChoice {
    fn to_option(self) -> Option<String> {
        match self {
            Self::Auto => None,
            Self::MicA => Some("mic-a".into()),
            Self::MicB => Some("mic-b".into()),
            Self::Missing => Some("missing".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StrengthKind {
    Light,
    Balanced,
    Strong,
}

impl StrengthKind {
    fn to_strength(self) -> Strength {
        match self {
            Self::Light => Strength::Light,
            Self::Balanced => Strength::Balanced,
            Self::Strong => Strength::Strong,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PresetKind {
    Off,
    Natural,
    Broadcast,
    Warm,
}

impl PresetKind {
    fn to_preset(self) -> VoicePreset {
        match self {
            Self::Off => VoicePreset::Off,
            Self::Natural => VoicePreset::Natural,
            Self::Broadcast => VoicePreset::Broadcast,
            Self::Warm => VoicePreset::Warm,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HalKind {
    DeviceList,
    DefaultInput,
    MicClients,
    StreamDevice,
}

impl HalKind {
    fn to_hal(self) -> HalEvent {
        match self {
            Self::DeviceList => HalEvent::DeviceList,
            Self::DefaultInput => HalEvent::DefaultInput,
            Self::MicClients => HalEvent::MicClients,
            Self::StreamDevice => HalEvent::StreamDevice,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriverKind {
    Ok,
    Old,
    Absent,
    Unknown,
}

impl DriverKind {
    fn to_status(self) -> DriverStatus {
        match self {
            Self::Ok => DriverStatus::Loaded(BUNDLED_DRIVER_VERSION),
            Self::Old => DriverStatus::Loaded(0),
            Self::Absent => DriverStatus::Absent,
            Self::Unknown => DriverStatus::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicSet {
    Empty,
    AOnly,
    BOnly,
    AB,
}

impl MicSet {
    fn list(self) -> &'static [&'static str] {
        match self {
            Self::Empty => &[],
            Self::AOnly => &["mic-a"],
            Self::BOnly => &["mic-b"],
            Self::AB => &["mic-a", "mic-b"],
        }
    }

    fn default_mic(self) -> Option<&'static str> {
        self.list().first().copied()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TickKind {
    Flowing,
    CheckOnly,
    StallMic,
    StallSink,
    StallBoth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlAction {
    SetEnabled { enabled: bool },
    SetTier { tier: TierKind },
    SetInputDevice { device: InputChoice },
    SetStrength { strength: StrengthKind },
    SetVoicePreset { preset: PresetKind },
    Hal { event: HalKind },
    Reconcile,
    InjectError { code: u8 },
    SetDriver { status: DriverKind },
    SetClients { active: bool },
    SetMics { mics: MicSet, notify_hal: bool },
    SetInert { inert: bool },
    SetStartFails { fails: bool },
    SetLoadFails { tier: TierKind, fails: bool },
    SetMuteStalls { stalls: bool },
    SetInferenceDegraded { degraded: bool },
    Tick { mode: TickKind },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "ev", rename_all = "snake_case")]
pub enum EventRec {
    ClientsActive {
        active: bool,
    },
    DevicesChanged,
    Error {
        msg: String,
    },
    DriverIncompatible {
        loaded: u32,
        min_required: u32,
    },
    Recovered,
    ModelFallback {
        requested: String,
        effective: String,
    },
    Degraded {
        is_load: bool,
    },
    DegradedCleared,
}

impl EventRec {
    fn from_event(e: Event) -> Option<Self> {
        match e {
            Event::Load(_) => None, // wall-clock dependent, excluded for --twice determinism
            Event::ClientsActive(active) => Some(Self::ClientsActive { active }),
            Event::DevicesChanged => Some(Self::DevicesChanged),
            Event::Error(msg) => Some(Self::Error { msg }),
            Event::DriverIncompatible {
                loaded,
                min_required,
            } => Some(Self::DriverIncompatible {
                loaded,
                min_required,
            }),
            Event::Recovered => Some(Self::Recovered),
            Event::ModelFallback {
                requested,
                effective,
                ..
            } => Some(Self::ModelFallback {
                requested: requested.name().to_owned(),
                effective: effective.name().to_owned(),
            }),
            Event::Degraded(msg) => Some(Self::Degraded {
                is_load: msg.contains("could not load"),
            }),
            Event::DegradedCleared => Some(Self::DegradedCleared),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlReply {
    pub events: Vec<EventRec>,
    pub was_running: bool,
    pub is_running: bool,
    pub stream_starts_delta: u64,
    pub isolate_load_failed_this_step: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ControlSnap {
    pub enabled: bool,
    pub tier: TierKind,
    pub input_device: InputChoice,
    pub driver: DriverKind,
    pub clients_active: bool,
    pub mics: MicSet,
    pub inert: bool,
    pub start_fails: bool,
    pub load_fails_lite: bool,
    pub load_fails_standard: bool,
    pub load_fails_isolate: bool,
    pub mute_stalls: bool,
    pub inference_degraded: bool,
    pub running: bool,
    pub live: bool,
    pub model: Option<String>,
    pub chain_model: Option<String>,
    pub running_input: Option<String>,
    pub denoise: bool,
    pub mute_output: bool,
    pub ran_bypassed_while_live: bool,
    pub stream_starts: u64,
}

struct FakeState {
    driver: DriverKind,
    clients_active: bool,
    mics: MicSet,
    start_fails: bool,
    load_fails_lite: bool,
    load_fails_standard: bool,
    load_fails_isolate: bool,
    mute_stalls: bool,
    live: bool,
    running_input: Option<String>,
    running_chain_model: Option<Model>,
    platform_starts: u64,
    platform_stops: u64,
    platform_violation: Option<String>,
    isolate_load_failed_this_step: bool,
    bug_enabled: bool,
}

impl FakeState {
    fn new(bug_enabled: bool) -> Self {
        Self {
            driver: DriverKind::Ok,
            clients_active: false,
            mics: MicSet::AB,
            start_fails: false,
            load_fails_lite: false,
            load_fails_standard: false,
            load_fails_isolate: false,
            mute_stalls: false,
            live: false,
            running_input: None,
            running_chain_model: None,
            platform_starts: 0,
            platform_stops: 0,
            platform_violation: None,
            isolate_load_failed_this_step: false,
            bug_enabled,
        }
    }

    fn load_fails(&self, m: Model) -> bool {
        match m {
            Model::Oto1LiteClean => self.load_fails_lite,
            Model::Oto1Clean => self.load_fails_standard,
            Model::Oto1Isolate | Model::Oto1LiteIsolate => self.load_fails_isolate,
        }
    }
}

struct FakePlatform {
    st: Arc<Mutex<FakeState>>,
}

impl Platform for FakePlatform {
    fn driver_status(&self) -> DriverStatus {
        self.st.lock().unwrap().driver.to_status()
    }

    fn clients_active(&self) -> bool {
        self.st.lock().unwrap().clients_active
    }

    fn input_devices(&self) -> Vec<InputDevice> {
        let st = self.st.lock().unwrap();
        let def = st.mics.default_mic();
        st.mics
            .list()
            .iter()
            .map(|&id| InputDevice {
                id: id.to_owned(),
                name: id.to_owned(),
                is_default: def == Some(id),
            })
            .collect()
    }

    fn resolve_input(&self, preferred: Option<&str>) -> Option<String> {
        let st = self.st.lock().unwrap();
        let list = st.mics.list();
        preferred
            .filter(|p| list.contains(p))
            .or_else(|| st.mics.default_mic())
            .map(str::to_owned)
    }

    fn start(&mut self, input: &str, chain: Chain, _shared: &Arc<Shared>) -> Result<(), String> {
        let mut st = self.st.lock().unwrap();
        if st.start_fails {
            return Err("fake-start-failed".into());
        }
        if st.live {
            st.platform_violation = Some("Platform::start called while already live".into());
        }
        st.live = true;
        st.running_input = Some(input.to_owned());
        st.running_chain_model = Some(chain.model());
        st.platform_starts += 1;
        Ok(())
    }

    fn stop(&mut self) {
        let mut st = self.st.lock().unwrap();
        if !st.live {
            st.platform_violation = Some("Platform::stop called while not live".into());
        }
        st.live = false;
        st.running_input = None;
        st.running_chain_model = None;
        st.platform_stops += 1;
    }

    fn refresh(&mut self) {}
}

/// Wrapper around `Control<FakePlatform>` asserting `Send`.
///
/// SAFETY: `FakePlatform`, the `loader` closure, and the `mute_wait` closure only capture
/// `Send` types (`Arc<Mutex<FakeState>>`, `Arc<Shared>`), and `ControlApp` is owned exclusively
/// by one trial at a time (never accessed concurrently).
struct SendControl(Control<FakePlatform>);
unsafe impl Send for SendControl {}

pub struct ControlApp {
    control: SendControl,
    shared: Arc<Shared>,
    inert: Arc<AtomicBool>,
    events: mpsc::Receiver<Event>,
    fake: Arc<Mutex<FakeState>>,
    fade_stop: Arc<AtomicBool>,
    fade_thread: Option<JoinHandle<()>>,
    // Mirrored commanded settings (for snapshot & oracle assertions).
    enabled: bool,
    tier: TierKind,
    input_device: InputChoice,
    strength: StrengthKind,
    voice_preset: PresetKind,
    /// Ground-truth tracker: did the currently running stream ever have `denoise == false`?
    ran_bypassed_while_live: bool,
    last_stream_starts: u64,
}

impl Drop for ControlApp {
    fn drop(&mut self) {
        self.fade_stop.store(true, Relaxed);
        if let Some(t) = self.fade_thread.take() {
            let _ = t.join();
        }
    }
}

fn model_name(m: Option<Model>) -> Option<String> {
    m.map(|m| m.name().to_owned())
}

impl ControlApp {
    fn open(ctx: &HostCtx) -> Self {
        let bug_enabled = ctx.bug.as_deref() == Some(BUG);
        let fake = Arc::new(Mutex::new(FakeState::new(bug_enabled)));
        let shared = Arc::new(Shared::new(Arc::new(Levels::default()), None));
        let inert = Arc::new(AtomicBool::new(false));
        let (etx, events) = mpsc::channel();

        // Fast responder for `fade_out`'s `stop_fade` handshake so stops do not sleep 30 ms.
        let fade_stop = Arc::new(AtomicBool::new(false));
        let sh_fade = shared.clone();
        let sf = fade_stop.clone();
        let fade_thread = std::thread::spawn(move || {
            while !sf.load(Relaxed) {
                if sh_fade.stop_fade.load(Acquire) == STOP_FADE_REQUESTED {
                    sh_fade.stop_fade.store(STOP_FADE_DONE, Release);
                }
                std::thread::sleep(Duration::from_micros(150));
            }
        });

        let fake_loader = fake.clone();
        let loader = Box::new(move |m: Model| {
            let mut st = fake_loader.lock().unwrap();
            if st.load_fails(m) {
                if m.is_isolating() {
                    if st.bug_enabled {
                        // Planted bug: silently hand back a non-isolating Lite chain.
                        return Ok(Chain::with_denoiser(
                            Model::Oto1LiteClean,
                            Box::new(Passthrough::new(512)),
                        ));
                    }
                    st.isolate_load_failed_this_step = true;
                }
                Err(format!("fake-load-fail({})", m.name()))
            } else {
                Ok(Chain::with_denoiser(m, Box::new(Passthrough::new(512))))
            }
        });

        let fake_mute = fake.clone();
        let sh_mute = shared.clone();
        let mute_wait = Box::new(move || {
            if !fake_mute.lock().unwrap().mute_stalls {
                sh_mute.mute_silent.store(true, Release);
            }
        });

        let initial = Settings {
            enabled: true,
            input_device: None,
            strength: Strength::Balanced,
            tier: Tier::Standard,
            voice_preset: VoicePreset::Off,
        };

        let mut control = Control::new(
            FakePlatform { st: fake.clone() },
            initial,
            false,
            shared.clone(),
            etx,
        )
        .with_models(model_for, loader)
        .with_mute_wait(mute_wait)
        .with_inert(inert.clone());

        control.reconcile();
        // Drain any initial events (none expected with driver=Ok, clients=false).
        let _ = events.try_iter().count();

        let last_stream_starts = shared.stream_starts.load(Relaxed);
        let running = shared.running.load(Relaxed);
        let ran_bypassed_while_live = running && !shared.denoise.load(Relaxed);

        Self {
            control: SendControl(control),
            shared,
            inert,
            events,
            fake,
            fade_stop,
            fade_thread: Some(fade_thread),
            enabled: true,
            tier: TierKind::Standard,
            input_device: InputChoice::Auto,
            strength: StrengthKind::Balanced,
            voice_preset: PresetKind::Off,
            ran_bypassed_while_live,
            last_stream_starts,
        }
    }

    fn sync_bypass_tracker(&mut self) {
        let running = self.shared.running.load(Relaxed);
        let starts = self.shared.stream_starts.load(Relaxed);
        if !running {
            self.ran_bypassed_while_live = false;
        } else {
            if starts != self.last_stream_starts {
                self.ran_bypassed_while_live = !self.shared.denoise.load(Relaxed);
            } else if !self.shared.denoise.load(Relaxed) {
                self.ran_bypassed_while_live = true;
            }
        }
        self.last_stream_starts = starts;
    }

    fn apply(&mut self, action: ControlAction) -> ControlReply {
        let was_running = self.shared.running.load(Relaxed);
        let starts_before = self.shared.stream_starts.load(Relaxed);
        self.fake.lock().unwrap().isolate_load_failed_this_step = false;

        match action {
            ControlAction::SetEnabled { enabled } => {
                self.enabled = enabled;
                self.control
                    .0
                    .handle(Msg::Cmd(Command::SetEnabled(enabled)));
                self.control.0.reconcile();
            }
            ControlAction::SetTier { tier } => {
                self.tier = tier;
                self.control
                    .0
                    .handle(Msg::Cmd(Command::SetTier(tier.to_tier())));
                self.control.0.reconcile();
            }
            ControlAction::SetInputDevice { device } => {
                self.input_device = device;
                self.control
                    .0
                    .handle(Msg::Cmd(Command::SetInputDevice(device.to_option())));
                self.control.0.reconcile();
            }
            ControlAction::SetStrength { strength } => {
                self.strength = strength;
                self.control
                    .0
                    .handle(Msg::Cmd(Command::SetStrength(strength.to_strength())));
                self.control.0.reconcile();
            }
            ControlAction::SetVoicePreset { preset } => {
                self.voice_preset = preset;
                self.control
                    .0
                    .handle(Msg::Cmd(Command::SetVoicePreset(preset.to_preset())));
                self.control.0.reconcile();
            }
            ControlAction::Hal { event } => {
                self.control.0.handle(Msg::Hal(event.to_hal()));
                self.control.0.reconcile();
            }
            ControlAction::Reconcile => {
                self.control.0.handle(Msg::Reconcile);
                self.control.0.reconcile();
            }
            ControlAction::InjectError { code } => {
                self.control
                    .0
                    .handle(Msg::Error(format!("external-error-{code}")));
                self.control.0.reconcile();
            }
            ControlAction::SetDriver { status } => {
                self.fake.lock().unwrap().driver = status;
                self.control.0.reconcile();
            }
            ControlAction::SetClients { active } => {
                self.fake.lock().unwrap().clients_active = active;
                self.control.0.handle(Msg::Hal(HalEvent::MicClients));
                self.control.0.reconcile();
            }
            ControlAction::SetMics { mics, notify_hal } => {
                self.fake.lock().unwrap().mics = mics;
                if notify_hal {
                    self.control.0.handle(Msg::Hal(HalEvent::DeviceList));
                }
                self.control.0.reconcile();
            }
            ControlAction::SetInert { inert } => {
                self.inert.store(inert, Release);
                self.control.0.handle(Msg::Reconcile);
                self.control.0.reconcile();
            }
            ControlAction::SetStartFails { fails } => {
                self.fake.lock().unwrap().start_fails = fails;
                self.control.0.reconcile();
            }
            ControlAction::SetLoadFails { tier, fails } => {
                {
                    let mut st = self.fake.lock().unwrap();
                    match tier {
                        TierKind::Lite => st.load_fails_lite = fails,
                        TierKind::Standard => st.load_fails_standard = fails,
                        TierKind::Isolate => st.load_fails_isolate = fails,
                    }
                }
                self.control.0.reconcile();
            }
            ControlAction::SetMuteStalls { stalls } => {
                self.fake.lock().unwrap().mute_stalls = stalls;
            }
            ControlAction::SetInferenceDegraded { degraded } => {
                self.shared.inference_degraded.store(degraded, Relaxed);
                self.shared.in_cycles.fetch_add(10, Relaxed);
                self.shared.out_cycles.fetch_add(10, Relaxed);
                self.control.0.tick(Instant::now());
                self.control.0.reconcile();
            }
            ControlAction::Tick { mode } => {
                match mode {
                    TickKind::Flowing => {
                        self.shared.in_cycles.fetch_add(10, Relaxed);
                        self.shared.out_cycles.fetch_add(10, Relaxed);
                        self.control.0.tick(Instant::now());
                    }
                    TickKind::CheckOnly => {
                        self.control.0.tick(Instant::now());
                    }
                    TickKind::StallMic => {
                        self.shared.out_cycles.fetch_add(10, Relaxed);
                        self.control.0.tick(Instant::now() + Duration::from_secs(2));
                    }
                    TickKind::StallSink => {
                        self.shared.in_cycles.fetch_add(10, Relaxed);
                        self.control.0.tick(Instant::now() + Duration::from_secs(2));
                    }
                    TickKind::StallBoth => {
                        self.control.0.tick(Instant::now() + Duration::from_secs(2));
                    }
                }
                self.control.0.reconcile();
            }
        }

        self.sync_bypass_tracker();

        let events: Vec<EventRec> = self
            .events
            .try_iter()
            .filter_map(EventRec::from_event)
            .collect();
        let is_running = self.shared.running.load(Relaxed);
        let stream_starts_delta = self.shared.stream_starts.load(Relaxed) - starts_before;
        let isolate_load_failed_this_step = self.fake.lock().unwrap().isolate_load_failed_this_step;

        ControlReply {
            events,
            was_running,
            is_running,
            stream_starts_delta,
            isolate_load_failed_this_step,
        }
    }

    fn snapshot(&self) -> ControlSnap {
        let st = self.fake.lock().unwrap();
        ControlSnap {
            enabled: self.enabled,
            tier: self.tier,
            input_device: self.input_device,
            driver: st.driver,
            clients_active: st.clients_active,
            mics: st.mics,
            inert: self.inert.load(Acquire),
            start_fails: st.start_fails,
            load_fails_lite: st.load_fails_lite,
            load_fails_standard: st.load_fails_standard,
            load_fails_isolate: st.load_fails_isolate,
            mute_stalls: st.mute_stalls,
            inference_degraded: self.shared.inference_degraded.load(Relaxed),
            running: self.shared.running.load(Relaxed),
            live: st.live,
            model: model_name(decode_model(self.shared.model.load(Relaxed))),
            chain_model: model_name(st.running_chain_model),
            running_input: st.running_input.clone(),
            denoise: self.shared.denoise.load(Relaxed),
            mute_output: self.shared.mute_output.load(Relaxed),
            ran_bypassed_while_live: self.ran_bypassed_while_live,
            stream_starts: self.shared.stream_starts.load(Relaxed),
        }
    }
}

pub struct ControlHost;

impl Host for ControlHost {
    type App = ControlApp;
    type Action = ControlAction;
    type Reply = ControlReply;
    type Snap = ControlSnap;

    fn open(&self, ctx: &HostCtx) -> Result<ControlApp, Failure> {
        Ok(ControlApp::open(ctx))
    }

    fn act(
        &self,
        app: &mut ControlApp,
        action: ControlAction,
        _ctx: &HostCtx,
    ) -> Result<ControlReply, Failure> {
        Ok(app.apply(action))
    }

    fn observe(&self, app: &ControlApp, _ctx: &HostCtx) -> Option<ControlSnap> {
        Some(app.snapshot())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ErrorBanner {
    DriverIncompatible,
    DriverMissing,
    Other { msg: String },
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ControlOracle {
    pub degraded_active: bool,
    pub degraded_is_load: bool,
    pub fault_active: bool,
    pub error_banner: Option<ErrorBanner>,
    pub clients_reported: bool,
    /// True if Isolate failed to load since the last tier change.
    pub isolate_load_failed_cached: bool,
    pub last_tier: Option<TierKind>,
}

pub struct ControlTest;

impl Test for ControlTest {
    type State = ControlOracle;
    type Action = ControlAction;

    fn info(&self) -> TestInfo {
        TestInfo {
            id: "control".to_owned(),
            description: Some(
                "Model-based test of oto-engine's Control<Platform> audio state machine".to_owned(),
            ),
            max_steps: Some(28),
            bug: Some(BUG.to_owned()),
            services: None,
            hosts: vec!["ctl".to_owned()],
            concurrency: None,
            cover: None,
            allow_pending: None,
            processes: None,
        }
    }

    fn hosts(&self) -> Hosts {
        Hosts::new().host("ctl", ControlHost)
    }

    fn state(&self) -> ControlOracle {
        ControlOracle {
            last_tier: Some(TierKind::Standard),
            ..Default::default()
        }
    }

    fn choices(&self, w: &World<'_, ControlOracle>) -> Vec<Choice<ControlAction>> {
        let app = w.app::<ControlApp>("ctl");
        let st = app.fake.lock().unwrap();
        let running = app.shared.running.load(Relaxed);
        let inert = app.inert.load(Acquire);
        let inf_deg = app.shared.inference_degraded.load(Relaxed);

        let mut out = Vec::new();

        // Commands: Settings toggles.
        out.push(
            Choice::exact(ControlAction::SetEnabled {
                enabled: !app.enabled,
            })
            .weight(if inf_deg { 10 } else { 6 }),
        );
        for tier in [TierKind::Lite, TierKind::Standard, TierKind::Isolate] {
            let weight = if tier == TierKind::Isolate && app.tier != TierKind::Isolate {
                8
            } else if tier != app.tier {
                4
            } else {
                1
            };
            out.push(Choice::exact(ControlAction::SetTier { tier }).weight(weight));
        }
        for device in [
            InputChoice::Auto,
            InputChoice::MicA,
            InputChoice::MicB,
            InputChoice::Missing,
        ] {
            if device != app.input_device {
                out.push(Choice::exact(ControlAction::SetInputDevice { device }).weight(1));
            }
        }
        for strength in [
            StrengthKind::Light,
            StrengthKind::Balanced,
            StrengthKind::Strong,
        ] {
            if strength != app.strength {
                out.push(Choice::exact(ControlAction::SetStrength { strength }).weight(1));
            }
        }
        for preset in [
            PresetKind::Off,
            PresetKind::Natural,
            PresetKind::Broadcast,
            PresetKind::Warm,
        ] {
            if preset != app.voice_preset {
                out.push(Choice::exact(ControlAction::SetVoicePreset { preset }).weight(1));
            }
        }

        // HAL events and Reconcile / external Error.
        for event in [
            HalKind::DeviceList,
            HalKind::DefaultInput,
            HalKind::MicClients,
            HalKind::StreamDevice,
        ] {
            out.push(Choice::exact(ControlAction::Hal { event }).weight(1));
        }
        out.push(Choice::exact(ControlAction::Reconcile).weight(1));
        out.push(Choice::exact(ControlAction::InjectError { code: 1 }).weight(1));

        // Platform state toggles.
        for status in [
            DriverKind::Ok,
            DriverKind::Old,
            DriverKind::Absent,
            DriverKind::Unknown,
        ] {
            if status != st.driver {
                let weight = match status {
                    DriverKind::Ok => 8,
                    DriverKind::Unknown => 5,
                    DriverKind::Old | DriverKind::Absent => 2,
                };
                out.push(Choice::exact(ControlAction::SetDriver { status }).weight(weight));
            }
        }

        out.push(
            Choice::exact(ControlAction::SetClients {
                active: !st.clients_active,
            })
            .weight(if st.clients_active { 3 } else { 9 }),
        );

        for mics in [MicSet::Empty, MicSet::AOnly, MicSet::BOnly, MicSet::AB] {
            if mics != st.mics {
                let w_notify = if mics == MicSet::Empty { 1 } else { 2 };
                out.push(
                    Choice::exact(ControlAction::SetMics {
                        mics,
                        notify_hal: true,
                    })
                    .weight(w_notify),
                );
                out.push(
                    Choice::exact(ControlAction::SetMics {
                        mics,
                        notify_hal: false,
                    })
                    .weight(1),
                );
            }
        }

        out.push(
            Choice::exact(ControlAction::SetInert { inert: !inert }).weight(if inert {
                6
            } else {
                2
            }),
        );

        out.push(
            Choice::exact(ControlAction::SetStartFails {
                fails: !st.start_fails,
            })
            .weight(if st.start_fails { 4 } else { 1 }),
        );

        out.push(
            Choice::exact(ControlAction::SetLoadFails {
                tier: TierKind::Isolate,
                fails: !st.load_fails_isolate,
            })
            .weight(if st.load_fails_isolate { 5 } else { 3 }),
        );
        out.push(
            Choice::exact(ControlAction::SetLoadFails {
                tier: TierKind::Standard,
                fails: !st.load_fails_standard,
            })
            .weight(2),
        );
        out.push(
            Choice::exact(ControlAction::SetLoadFails {
                tier: TierKind::Lite,
                fails: !st.load_fails_lite,
            })
            .weight(1),
        );

        out.push(
            Choice::exact(ControlAction::SetMuteStalls {
                stalls: !st.mute_stalls,
            })
            .weight(if st.mute_stalls { 3 } else { 1 }),
        );

        if running {
            let shared_model = decode_model(app.shared.model.load(Relaxed));
            let denoise = app.shared.denoise.load(Relaxed);
            // In real `oto-dsp`, only an active (non-bypassed) isolating model runs inference and
            // sets/clears `inference_degraded`.
            if denoise && shared_model.is_some_and(|m| m.is_isolating()) {
                out.push(
                    Choice::exact(ControlAction::SetInferenceDegraded { degraded: !inf_deg })
                        .weight(10),
                );
            }
            out.push(
                Choice::exact(ControlAction::Tick {
                    mode: TickKind::Flowing,
                })
                .weight(3),
            );
            out.push(
                Choice::exact(ControlAction::Tick {
                    mode: TickKind::CheckOnly,
                })
                .weight(2),
            );
            out.push(
                Choice::exact(ControlAction::Tick {
                    mode: TickKind::StallMic,
                })
                .weight(1),
            );
            out.push(
                Choice::exact(ControlAction::Tick {
                    mode: TickKind::StallSink,
                })
                .weight(1),
            );
            out.push(
                Choice::exact(ControlAction::Tick {
                    mode: TickKind::StallBoth,
                })
                .weight(1),
            );
        } else {
            out.push(
                Choice::exact(ControlAction::Tick {
                    mode: TickKind::Flowing,
                })
                .weight(1),
            );
        }

        out
    }

    fn act(&self, w: &mut World<'_, ControlOracle>, action: ControlAction) -> Result<(), Failure> {
        w.send("ctl", action);
        Ok(())
    }

    fn reply(
        &self,
        w: &mut World<'_, ControlOracle>,
        sent: &Sent,
        reply: Value,
    ) -> Result<(), Failure> {
        let action: ControlAction = sent.decode()?;
        let reply: ControlReply = serde_json::from_value(reply)
            .map_err(|e| Failure::assert("reply-decode", format!("bad reply: {e}")))?;

        if let ControlAction::SetTier { tier } = action
            && w.state.last_tier != Some(tier)
        {
            w.state.isolate_load_failed_cached = false;
            w.state.last_tier = Some(tier);
        }
        if reply.isolate_load_failed_this_step {
            w.state.isolate_load_failed_cached = true;
        }

        let (app_enabled, app_tier) = {
            let app = w.app::<ControlApp>("ctl");
            (app.enabled, app.tier)
        };

        // Validate every emitted event for balance and consistency.
        for ev in &reply.events {
            match ev {
                EventRec::ClientsActive { active } => {
                    if *active == w.state.clients_reported {
                        return Err(Failure::assert(
                            "clients-active-no-duplicate",
                            format!("duplicate Event::ClientsActive({active})"),
                        ));
                    }
                    w.state.clients_reported = *active;
                }
                EventRec::Error { msg } => {
                    w.state.fault_active = true;
                    if msg.contains("is not running") || msg.contains("is not installed") {
                        w.state.error_banner = Some(ErrorBanner::DriverMissing);
                    } else {
                        w.state.error_banner = Some(ErrorBanner::Other { msg: msg.clone() });
                    }
                }
                EventRec::DriverIncompatible { .. } => {
                    w.state.fault_active = true;
                    w.state.error_banner = Some(ErrorBanner::DriverIncompatible);
                }
                EventRec::Recovered => {
                    if !w.state.fault_active {
                        return Err(Failure::assert(
                            "recovered-requires-prior-fault",
                            "Event::Recovered emitted with no active Error/DriverIncompatible",
                        ));
                    }
                    w.state.fault_active = false;
                    w.state.error_banner = None;
                }
                EventRec::ModelFallback {
                    requested,
                    effective,
                } => {
                    if app_enabled && app_tier == TierKind::Isolate {
                        return Err(Failure::assert(
                            "isolate-never-falls-back",
                            format!(
                                "Event::ModelFallback({requested} -> {effective}) while enabled && tier == Isolate"
                            ),
                        ));
                    }
                }
                EventRec::Degraded { is_load } => {
                    w.state.degraded_active = true;
                    w.state.degraded_is_load = *is_load;
                }
                EventRec::DegradedCleared => {
                    if !w.state.degraded_active {
                        return Err(Failure::assert(
                            "degraded-cleared-without-degraded",
                            "Event::DegradedCleared emitted when no Degraded banner was active",
                        ));
                    }
                    w.state.degraded_active = false;
                    w.state.degraded_is_load = false;
                }
                EventRec::DevicesChanged => {}
            }
        }

        // Invariant 6: Changing VoicePreset or Strength while running must NOT restart streams.
        if matches!(
            action,
            ControlAction::SetVoicePreset { .. } | ControlAction::SetStrength { .. }
        ) && reply.was_running
        {
            expect_eq!(
                "no-spurious-restart-on-preset-or-strength",
                reply.stream_starts_delta,
                0u64
            );
        }

        // If Isolate load failed on this step, Degraded banner MUST be active.
        if reply.isolate_load_failed_this_step && !w.state.degraded_active {
            return Err(Failure::assert(
                "isolate-load-fail-emits-degraded",
                "Isolate load failed this step, but Degraded banner is not active",
            ));
        }

        Ok(())
    }

    fn check(&self, w: &World<'_, ControlOracle>) -> Result<(), Failure> {
        let app = w.app::<ControlApp>("ctl");
        let st = app.fake.lock().unwrap();
        let running = app.shared.running.load(Relaxed);
        let denoise = app.shared.denoise.load(Relaxed);
        let mute_output = app.shared.mute_output.load(Relaxed);
        let shared_model = decode_model(app.shared.model.load(Relaxed));
        let inert = app.inert.load(Acquire);

        // Platform start/stop contract.
        if let Some(v) = &st.platform_violation {
            return Err(Failure::assert("platform-lifecycle", v.clone()));
        }
        expect_eq!("shared-running-matches-platform-live", running, st.live);
        if !running {
            expect_eq!(
                "stopped-has-no-model",
                model_name(shared_model),
                None::<String>
            );
            expect_eq!(
                "stopped-has-no-chain-model",
                model_name(st.running_chain_model),
                None::<String>
            );
        }

        // Invariant 1: Voice Isolation fail-closed.
        if app.enabled && app.tier == TierKind::Isolate && running {
            let isolating_clean = shared_model.is_some_and(|m| m.is_isolating())
                && st.running_chain_model.is_some_and(|m| m.is_isolating())
                && !app.ran_bypassed_while_live
                && denoise;
            let muted_during_unknown = mute_output && st.driver == DriverKind::Unknown;
            if !isolating_clean && !muted_during_unknown {
                return Err(Failure::assert(
                    "voice-isolation-fail-closed",
                    format!(
                        "Voice Isolation leak! enabled=true tier=Isolate running=true \
                         driver={:?} shared_model={shared_model:?} chain_model={:?} \
                         denoise={denoise} mute_output={mute_output} ran_bypassed={}",
                        st.driver, st.running_chain_model, app.ran_bypassed_while_live
                    ),
                ));
            }
        }

        // Invariant 2: Inert candidate isolation.
        if inert && st.driver != DriverKind::Unknown && running {
            return Err(Failure::assert(
                "inert-candidate-no-streams",
                format!(
                    "streams running while inert=true and driver={:?}",
                    st.driver
                ),
            ));
        }

        // Invariant 3: Mode & driver gate agreement.
        match st.driver {
            DriverKind::Absent | DriverKind::Old => {
                if running {
                    return Err(Failure::assert(
                        "bad-driver-no-streams",
                        format!("streams running while driver={:?}", st.driver),
                    ));
                }
            }
            DriverKind::Ok => {
                if !st.clients_active && running {
                    return Err(Failure::assert(
                        "no-clients-no-streams",
                        "streams running while driver=Ok and clients_active=false",
                    ));
                }
                if st.mics == MicSet::Empty && running {
                    return Err(Failure::assert(
                        "no-mics-no-streams",
                        "streams running while driver=Ok and mics=Empty",
                    ));
                }
            }
            DriverKind::Unknown => {}
        }

        // Invariant 4: Denoise / bypass & unmuted consistency when driver=Ok && !inert.
        if running && st.driver == DriverKind::Ok && !inert {
            expect_eq!("denoise-matches-enabled", denoise, app.enabled);
            if mute_output {
                return Err(Failure::assert(
                    "running-ok-not-stuck-muted",
                    format!(
                        "running stream stuck with mute_output=true when driver=Ok (model={shared_model:?}, tier={:?}, enabled={})",
                        app.tier, app.enabled
                    ),
                ));
            }
            expect_eq!(
                "voice-preset-matches-shared",
                app.shared.voice_preset.load(Relaxed),
                app.voice_preset.to_preset().to_u8()
            );
            expect_eq!(
                "strength-matches-shared",
                app.shared.max_atten_bits.load(Relaxed),
                app.strength.to_strength().max_attenuation_db().to_bits()
            );
        }

        // Invariant 5: Degraded banner consistency.
        if st.driver == DriverKind::Ok {
            if (!app.enabled || app.tier != TierKind::Isolate) && w.state.degraded_active {
                return Err(Failure::assert(
                    "no-stuck-degraded-banner",
                    format!(
                        "Degraded banner still active when driver=Ok, enabled={}, tier={:?} \
                         (running={running}, model={shared_model:?}, degraded_is_load={})",
                        app.enabled, app.tier, w.state.degraded_is_load
                    ),
                ));
            }
            if !inert
                && st.clients_active
                && app.enabled
                && app.tier == TierKind::Isolate
                && st.mics != MicSet::Empty
                && w.state.isolate_load_failed_cached
                && !running
                && !w.state.degraded_active
            {
                return Err(Failure::assert(
                    "missing-degraded-on-cached-isolate-fail",
                    "Isolate load failed while active and streams are stopped, but Degraded banner is inactive",
                ));
            }
            // Error banner staleness: when driver is now Ok & compatible and no streams will run
            // (either no mic found, or Isolate failed closed), a stale DriverMissing /
            // DriverIncompatible banner must not remain stuck forever.
            let stale_driver_banner = matches!(
                w.state.error_banner,
                Some(ErrorBanner::DriverMissing | ErrorBanner::DriverIncompatible)
            );
            if stale_driver_banner && !running && !inert && st.clients_active {
                if st.mics == MicSet::Empty {
                    return Err(Failure::assert(
                        "stale-driver-banner-hides-no-mic",
                        "driver recovered to Ok with no mics, but error banner stayed stale",
                    ));
                }
                if app.enabled
                    && app.tier == TierKind::Isolate
                    && w.state.isolate_load_failed_cached
                {
                    return Err(Failure::assert(
                        "stale-driver-banner-on-isolate-degraded",
                        "driver recovered into fail-closed Isolate load failure, but stale driver banner never cleared",
                    ));
                }
            }
        }

        Ok(())
    }
}
