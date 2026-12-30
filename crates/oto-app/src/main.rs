//! Oto's menu-bar app. `cargo run -p oto-app` starts it in the menu bar (the window opens on
//! its own only when the driver still needs installing); a click on the status item opens the
//! popover. On Linux the status item is a StatusNotifierItem where a tray host shows one, and
//! otherwise Oto is a small window whose close button quits. `cargo run -p oto-app -- --snap oto.png --scene main-on-with-levels` renders a
//! scene headless; `--list-scenes` lists them.

mod driver;
mod host;
mod login;
mod meter;
mod permission;
mod prefs;
#[cfg(target_os = "linux")]
mod single_instance;
#[cfg(target_os = "linux")]
mod sni;
mod state;
mod tray;
mod updater;
mod view;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use oto_engine::test_capture::LiveMonitor;
use oto_engine::{
    BUNDLED_DRIVER_VERSION, CandidateToken, DriverStatus, Engine, EngineOptions, InputDevice,
    Nonce, Settings, Strength, Tier, UpdatePaths, VoicePreset,
};
use rune::{App, AppHandle, AppSpec, Tx};

use crate::meter::Meter;
use crate::permission::Mic;
use crate::state::{
    EngineState, HearJob, HearTest, Hooks, Install, Link, Open, Page, Probe, SettingsTab, State,
    UpdateJob, UpdateState,
};
use crate::updater::apply::{self, CliMode, InstallMode, PreparedUpdate};
use crate::updater::verify::{self, StagedUpdate, UpdateInfo};

/// The running app's handle, for hooks that are plain `fn`s.
static HANDLE: OnceLock<AppHandle<State>> = OnceLock::new();
/// The current engine host thread, so quitting can wait for it to put things back.
static HOST: Mutex<Option<JoinHandle<()>>> = Mutex::new(None);
/// "Hear yourself" live monitoring session. Held behind a mutex so off-thread startup and
/// UI-thread stop/live parameter updates are strictly serialized.
static HEAR_MONITOR: Mutex<Option<LiveMonitor>> = Mutex::new(None);
/// Serializes off-thread `LiveMonitor::start` and teardown so a replacement always waits for
/// any stopped or canceled monitor to finish fading out and releasing hardware before opening
/// streams again, without ever blocking the UI thread.
static HEAR_START_LOCK: Mutex<()> = Mutex::new(());
/// Stopped monitors waiting to fade out and drop off the UI thread under [`HEAR_START_LOCK`].
static HEAR_DROPS: Mutex<Vec<LiveMonitor>> = Mutex::new(Vec::new());
/// [`refresh`] slot: idle, one probe running, or a follow-up probe queued behind the running one.
const REFRESH_IDLE: u8 = 0;
const REFRESH_RUNNING: u8 = 1;
const REFRESH_PENDING: u8 = 2;
static REFRESH_STATE: AtomicU8 = AtomicU8::new(REFRESH_IDLE);
/// This process is an update's new build (`--update-ack`) that hasn't committed yet: engines it
/// starts are the update's candidate. Taken at commit, so a later restart is an ordinary one.
static CANDIDATE: Mutex<Option<CandidateToken>> = Mutex::new(None);

/// The window couldn't be made and nothing else could show Oto: exit with an error.
pub(crate) static WINDOW_FAILED: AtomicBool = AtomicBool::new(false);
/// An update candidate's stage-2 ack waits for this: the tray (verified) or the window (drawn
/// while visible) is up. Taken once.
static READY_GATE: Mutex<Option<(Nonce, AppHandle<State>)>> = Mutex::new(None);
/// Started from the login item: wait a little for a tray host (Linux).
static AUTOSTART: AtomicBool = AtomicBool::new(false);
/// This process's single-instance claim (Linux), held for as long as it runs.
#[cfg(target_os = "linux")]
static INSTANCE: Mutex<Option<single_instance::Instance>> = Mutex::new(None);
/// The latest activation a second launch forwarded before [`HANDLE`] was installed (Linux).
#[cfg(target_os = "linux")]
static PENDING_ACTIVATE: PendingActivation = PendingActivation::new();

/// Holds the latest activation that arrives before the app handle exists, so a launch that the
/// claim already answered isn't dropped. Its lock covers the handle check or install *and* the
/// dispatch, so an activation is either dispatched or delivered at install, never lost in
/// between, and activations are dispatched in the order they arrived (a kept one never lands
/// after a newer one). `dispatch` must therefore not block and must not re-enter this type
/// ([`present`] only queues onto the app's update channel).
#[cfg(any(target_os = "linux", test))]
struct PendingActivation(Mutex<Option<Option<String>>>);

#[cfg(any(target_os = "linux", test))]
impl PendingActivation {
    const fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// Dispatches `token` now if `handle` is installed, else keeps it (the latest wins).
    fn activate<H>(
        &self,
        handle: &OnceLock<H>,
        token: Option<String>,
        dispatch: impl FnOnce(&H, Option<String>),
    ) {
        let mut pending = self.0.lock().unwrap();
        match handle.get() {
            Some(h) => dispatch(h, token),
            None => *pending = Some(token),
        }
    }

    /// Installs `h` and delivers the activation kept while there was none.
    fn install<H>(&self, handle: &OnceLock<H>, h: H, dispatch: impl FnOnce(&H, Option<String>)) {
        let mut pending = self.0.lock().unwrap();
        let _ = handle.set(h);
        if let (Some(token), Some(h)) = (pending.take(), handle.get()) {
            dispatch(h, token);
        }
    }
}

/// Shows Oto for a forwarded activation (Linux).
#[cfg(target_os = "linux")]
fn present(h: &AppHandle<State>, token: Option<String>) {
    let h2 = h.clone();
    h.update(move |s, _| tray::present(s, &h2, token));
}

/// This build's version, which an update must be newer than.
const VERSION: &str = env!("CARGO_PKG_VERSION");
/// When the first automatic update check runs after launch.
const FIRST_UPDATE_CHECK: Duration = Duration::from_secs(20);
/// How often the automatic check looks whether a day has passed since the last check.
const UPDATE_TICK: Duration = Duration::from_secs(60 * 60);
/// How often an update candidate looks for its commit.
const CANDIDATE_POLL: Duration = Duration::from_millis(500);
/// How long an update candidate waits for its engine before giving up (the helper's stage-2
/// deadline is 35 s after launch).
const CANDIDATE_START_WAIT: Duration = Duration::from_secs(25);

/// How long launch waits for the engine before showing the UI anyway. The check for another
/// running Oto is the first thing `Engine::start` does and answers at once; the rest of the
/// start can take as long as Core Audio does.
const START_WAIT: Duration = Duration::from_secs(2);
/// How long a new status item needs to take its place in the menu bar.
const TRAY_SETTLE: Duration = Duration::from_millis(400);

/// What headless snapshots start from: a Mac with the driver in, mic access and two mics.
fn demo() -> State {
    let mut s = State::new(
        prefs::Prefs {
            onboarded: true,
            ..prefs::Prefs::default()
        },
        true,
    );
    s.popover = cfg!(target_os = "macos");
    s.install_mode = InstallMode::SelfUpdatable {
        bundle: PathBuf::from(if cfg!(target_os = "linux") {
            "/home/me/Applications/Oto.AppImage"
        } else {
            "/Applications/Oto.app"
        }),
    };
    s.devices = vec![
        InputDevice {
            id: "builtin".into(),
            name: if cfg!(target_os = "linux") {
                "Built-in Audio Analog Stereo"
            } else {
                "MacBook Pro Microphone"
            }
            .into(),
            is_default: true,
        },
        InputDevice {
            id: "usb".into(),
            name: "Shure MV7".into(),
            is_default: false,
        },
        InputDevice {
            id: "airpods".into(),
            name: "AirPods Pro".into(),
            is_default: false,
        },
    ];
    s
}

fn active(s: &mut State) {
    s.on_event(oto_engine::Event::ClientsActive(true));
    s.on_event(oto_engine::Event::Load(0.042));
    s.set_running(Some((oto_engine::model_for(s.prefs.tier), 56.0)));
    for i in 0..meter::COLUMNS {
        let voice = -48.0 + 38.0 * (i as f32 * 0.17).sin().abs() * (i as f32 * 2.1).cos().abs();
        s.meter
            .sample(voice.max(-30.0 + (i as f32).sin() * 5.0), voice);
    }
}

/// A first launch: no driver, never asked for the microphone.
fn fresh(s: &mut State) {
    s.prefs.onboarded = false;
    s.driver_installed = false;
    s.driver_on_disk = false;
    s.mic = Mic::NotDetermined;
}

/// Setup with the driver in.
fn driver_in(s: &mut State) {
    fresh(s);
    s.driver_installed = true;
    s.driver_on_disk = true;
}

/// An offer for the snapshot scenes.
fn demo_update() -> UpdateInfo {
    UpdateInfo {
        version: "0.1.0".into(),
        notes_url: "https://github.com/deepso7/oto/releases/tag/v0.1.0".into(),
        asset_url: "https://github.com/deepso7/oto/releases/download/v0.1.0/Oto-0.1.0-macos.zip"
            .into(),
        sha256: "0".repeat(64),
        size: 48_000_000,
        min_os: "13.0".into(),
        driver_version: BUNDLED_DRIVER_VERSION,
        min_driver_version: oto_engine::MIN_COMPATIBLE_DRIVER_VERSION,
        published_at: "2026-11-27T00:00:00Z".into(),
    }
}

type Scene = (&'static str, fn(&mut State));

const SCENES: &[Scene] = &[
    ("onboarding", fresh),
    ("onboarding-installing", |s| {
        fresh(s);
        s.install = Install::Running;
    }),
    ("onboarding-failed", |s| {
        fresh(s);
        s.install = Install::Failed("This copy of Oto doesn't include the driver.".into());
    }),
    ("onboarding-restart", |s| {
        fresh(s);
        s.installed(
            driver::Outcome::InstalledNeedsReboot,
            Probe::new(
                DriverStatus::Absent,
                Some(BUNDLED_DRIVER_VERSION),
                Mic::NotDetermined,
            ),
        );
    }),
    ("onboarding-mic", driver_in),
    ("onboarding-mic-denied", |s| {
        driver_in(s);
        s.mic = Mic::Denied;
    }),
    ("onboarding-done", |s| {
        driver_in(s);
        s.mic = Mic::Authorized;
        s.prefs.system_microphone = true;
    }),
    ("main-off", |s| s.prefs.enabled = false),
    ("main-on", |_| {}),
    ("main-on-with-levels", active),
    ("main-error", |s| {
        active(s);
        s.on_event(oto_engine::Event::Error(
            "Your microphone was disconnected. Oto switched to the system default.".into(),
        ));
    }),
    ("main-mic-ask", |s| s.mic = Mic::NotDetermined),
    ("main-mic-denied", |s| s.mic = Mic::Denied),
    ("main-mic-restricted", |s| s.mic = Mic::Restricted),
    ("engine-failed", |s| s.engine_failed("no audio hardware")),
    ("engine-starting", |s| s.engine = EngineState::Starting),
    ("device-picker", |s| s.open = Some(Open::Device)),
    ("strength-picker", |s| s.open = Some(Open::Strength)),
    ("settings", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::Audio;
    }),
    ("settings-general", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::General;
        s.prefs.start_at_login = true;
        s.prefs.system_microphone = true;
    }),
    ("settings-no-driver", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::General;
        s.driver_installed = false;
        s.driver_on_disk = false;
        s.skipped_onboarding = true;
        s.login_available = false;
    }),
    ("settings-uninstalling", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::General;
        s.install = Install::Removing;
    }),
    ("settings-restart", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::General;
        s.uninstalled(
            driver::UninstallOutcome::RemovedNeedsReboot,
            Probe::new(
                DriverStatus::Loaded(BUNDLED_DRIVER_VERSION),
                None,
                Mic::Authorized,
            ),
        );
    }),
    ("settings-low-cpu", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::Audio;
        s.tiers = vec![Tier::Lite, Tier::Standard];
        s.prefs.tier = Tier::Lite;
    }),
    ("main-voice-isolation", |s| {
        s.tiers = vec![Tier::Lite, Tier::Standard, Tier::Isolate];
        s.set_tier(Tier::Isolate);
        active(s);
        s.set_running(Some((oto_engine::model_for(Tier::Isolate), 42.0)));
    }),
    ("main-voice-enhancer", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::Audio;
        s.prefs.voice_preset = oto_engine::VoicePreset::Broadcast;
    }),
    ("main-degraded", |s| {
        s.tiers = vec![Tier::Lite, Tier::Standard, Tier::Isolate];
        s.set_tier(Tier::Isolate);
        active(s);
        s.set_running(Some((oto_engine::model_for(Tier::Isolate), 42.0)));
        s.on_event(oto_engine::Event::Degraded(
            "Voice Isolation couldn\u{2019}t load, so Oto Microphone is muted.".into(),
        ));
    }),
    ("settings-hear-starting", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::Audio;
        s.hear = HearTest::Starting { cleaned: true };
    }),
    ("settings-hear-active", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::Audio;
        s.hear = HearTest::Active {
            cleaned: true,
            is_bluetooth_hfp: false,
        };
        s.hear_meter.show(-14.0, -21.0);
    }),
    ("settings-hear-hfp", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::Audio;
        s.hear = HearTest::Active {
            cleaned: true,
            is_bluetooth_hfp: true,
        };
        s.hear_meter.show(-16.0, -24.0);
    }),
    ("settings-models", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::Audio;
        s.tiers = vec![Tier::Lite, Tier::Standard, Tier::Isolate];
        s.set_tier(Tier::Lite);
        s.set_tier(Tier::Isolate);
    }),
    ("main-model-fallback", |s| {
        s.prefs.tier = Tier::Standard;
        active(s);
        s.on_event(oto_engine::Event::ModelFallback {
            requested: oto_engine::model_for(Tier::Standard),
            effective: oto_engine::dsp::Model::Oto1LiteClean,
            reason: "corrupt weights".into(),
        });
        s.set_running(Some((oto_engine::dsp::Model::Oto1LiteClean, 36.0)));
    }),
    ("update-available", |s| {
        s.update = UpdateState::Available(UpdateInfo {
            min_driver_version: BUNDLED_DRIVER_VERSION + 1,
            driver_version: BUNDLED_DRIVER_VERSION + 1,
            ..demo_update()
        });
    }),
    ("update-downloading", |s| {
        s.update = UpdateState::Downloading {
            info: demo_update(),
            pct: 42,
        };
    }),
    ("update-ready", |s| {
        active(s);
        s.update = UpdateState::Ready(StagedUpdate::unowned(
            demo_update(),
            PathBuf::from("/tmp/Oto.app"),
            PathBuf::from("/tmp"),
        ));
    }),
    ("update-notify-only", |s| {
        s.install_mode = InstallMode::NotifyOnly(apply::NotifyReason::NotInApplications);
        s.update = UpdateState::Available(demo_update());
    }),
    ("update-unrecognized-key", |s| {
        s.update = UpdateState::UnrecognizedKey {
            releases_url: updater::keys::RELEASES_URL.into(),
        };
    }),
    ("settings-updates", |s| {
        s.page = Page::Settings;
        s.settings_tab = SettingsTab::General;
        s.update = UpdateState::Downloading {
            info: demo_update(),
            pct: 42,
        };
    }),
    ("driver-update-available", |s| {
        s.driver_status = DriverStatus::Loaded(BUNDLED_DRIVER_VERSION.saturating_sub(1));
        s.on_disk_version = Some(BUNDLED_DRIVER_VERSION.saturating_sub(1));
    }),
    ("driver-update-restart", |s| {
        s.driver_status = DriverStatus::Loaded(BUNDLED_DRIVER_VERSION.saturating_sub(1));
        s.on_disk_version = Some(BUNDLED_DRIVER_VERSION);
    }),
];

/// What the system reports about the driver and the microphone permission. A Core Audio query
/// can stall while coreaudiod restarts: never call this on the UI thread.
pub(crate) fn probe() -> Probe {
    Probe::new(
        Engine::driver_status(),
        driver::on_disk_version(),
        permission::status(),
    )
}

/// Takes a [`probe`] into the state. The first one decides whether setup is due, and opens it.
/// If Core Audio couldn't say whether the driver is loaded, it asks again shortly.
pub(crate) fn apply_probe(s: &mut State, p: Probe, h: &AppHandle<State>) {
    let first = !s.driver_known;
    s.probed(p);
    if p.driver_status == DriverStatus::Unknown {
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_secs(2));
            refresh();
        });
    } else if first && s.onboarding() {
        open_setup_soon(h);
    }
}

/// Opens the window for setup once the status item has had time to take its place, so the
/// window lands under it. Does nothing if setup is no longer due or the window is up.
pub(crate) fn open_setup_soon(h: &AppHandle<State>) {
    let h = h.clone();
    std::thread::spawn(move || {
        std::thread::sleep(TRAY_SETTLE);
        let h2 = h.clone();
        h.update(move |s, _| {
            if s.onboarding() && s.tray.is_some() && !h2.is_visible() {
                tray::show_window(s, &h2);
            }
        });
    });
}

/// Claims the refresh slot; returns `true` when the caller should run the probe loop, or `false`
/// when an active probe was marked to re-run once it finishes.
fn begin_refresh(state: &AtomicU8) -> bool {
    loop {
        match state.load(Ordering::Acquire) {
            REFRESH_IDLE => {
                if state
                    .compare_exchange(
                        REFRESH_IDLE,
                        REFRESH_RUNNING,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    return true;
                }
            }
            REFRESH_RUNNING => {
                if state
                    .compare_exchange(
                        REFRESH_RUNNING,
                        REFRESH_PENDING,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    )
                    .is_ok()
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// Finishes one probe pass; returns `true` if another refresh arrived while probing and should
/// run immediately, or `false` once the slot returns to idle.
fn finish_refresh(state: &AtomicU8) -> bool {
    match state.compare_exchange(
        REFRESH_RUNNING,
        REFRESH_IDLE,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => false,
        Err(_) => {
            state.store(REFRESH_RUNNING, Ordering::Release);
            true
        }
    }
}

/// Re-reads the driver and permission status off the UI thread. One at a time: if Core Audio
/// is stuck, later calls coalesce into one follow-up probe instead of piling up threads or
/// dropping a recovery refresh.
pub(crate) fn refresh() {
    let Some(h) = HANDLE.get().cloned() else {
        return;
    };
    if !begin_refresh(&REFRESH_STATE) {
        return;
    }
    std::thread::spawn(move || {
        loop {
            let p = probe();
            let h2 = h.clone();
            h.update(move |s, _| apply_probe(s, p, &h2));
            if !finish_refresh(&REFRESH_STATE) {
                break;
            }
        }
    });
}

/// A system prompt Oto raised (the installer's password prompt, the microphone prompt) is
/// gone. While it was up the popover ignored losing focus; now it takes focus back, so the
/// result is seen and the next click elsewhere dismisses it. If focus doesn't come back, it
/// hides: an always-on-top popover must not be left stuck open.
fn after_prompt(s: &mut State, h: &AppHandle<State>) {
    if !s.popover || s.focused || s.holding() || !h.is_visible() {
        return;
    }
    h.open();
    let h = h.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(800));
        let h2 = h.clone();
        h.update(move |s, _| {
            if s.popover && !s.focused && !s.holding() && h2.is_visible() {
                s.open = None;
                s.stop_hear_test();
                h2.hide();
            }
        });
    });
}

/// Starts the driver installer off the UI thread and reports back.
fn install() {
    let Some(h) = HANDLE.get().cloned() else {
        return;
    };
    std::thread::spawn(move || {
        // Checked again by the privileged step right before restarting coreaudiod; this only
        // tells the log why an install may end needing a restart.
        if let Ok(true) = driver::audio_busy() {
            eprintln!("oto: audio is in use; the driver may finish installing on the next restart");
        }
        let outcome = driver::install();
        let p = probe();
        let h2 = h.clone();
        h.update(move |s, _| {
            s.installed(outcome, p);
            after_prompt(s, &h2);
        });
    });
}

/// Starts the driver uninstaller off the UI thread and reports back.
fn uninstall() {
    let Some(h) = HANDLE.get().cloned() else {
        return;
    };
    std::thread::spawn(move || {
        let outcome = driver::uninstall();
        let p = probe();
        let h2 = h.clone();
        h.update(move |s, _| {
            s.uninstalled(outcome, p);
            after_prompt(s, &h2);
        });
    });
}

/// Shows the system's microphone prompt and reports the answer.
fn request_mic() {
    let Some(h) = HANDLE.get().cloned() else {
        return;
    };
    permission::request(move |_| {
        let mic = permission::status();
        let h2 = h.clone();
        h.update(move |s, _| {
            s.mic_answered(mic);
            after_prompt(s, &h2);
        });
    });
}

/// Publishes `mon` into `slot` only if `cancel` is still clear. Leaves output muted so the
/// UI thread only unmutes it after validating the session in [`State::hear_started`]. Drops
/// any canceled or replaced monitor outside the lock.
fn publish_monitor<T>(slot: &Mutex<Option<T>>, cancel: &AtomicBool, mon: T) -> bool {
    let mut guard = slot.lock().unwrap();
    if cancel.load(Ordering::Acquire) {
        drop(guard);
        drop(mon);
        return false;
    }
    let old = guard.replace(mon);
    drop(guard);
    drop(old);
    true
}

/// Drains stopped monitors and drops them outside the queue lock (called under
/// [`HEAR_START_LOCK`] so teardown finishes before any next `LiveMonitor::start` opens hardware).
fn drain_pending_drops<T>(queue: &Mutex<Vec<T>>) {
    let drops = std::mem::take(&mut *queue.lock().unwrap());
    drop(drops);
}

/// How long live monitoring tolerates zero callback progress from either device before
/// reporting a stall (e.g. an unplugged USB microphone that sent no rate-change notice).
const HEAR_STALL_TIMEOUT: Duration = Duration::from_secs(2);

/// Starts "Hear yourself" live monitoring off the UI thread and reports back, then watches
/// for mid-session device sample-rate changes or callback stalls until canceled.
fn start_hear_test(job: HearJob) {
    let Some(h) = HANDLE.get().cloned() else {
        return;
    };
    let (h_done, h_err, cancel_err) = (h.clone(), h.clone(), job.cancel.clone());
    let spawned = std::thread::Builder::new()
        .name("oto-hear-start".into())
        .spawn(move || {
            let health = {
                let _op = HEAR_START_LOCK.lock().unwrap();
                drain_pending_drops(&HEAR_DROPS);
                if job.cancel.load(Ordering::Acquire) {
                    return;
                }
                match LiveMonitor::start(
                    job.device.as_deref(),
                    job.model,
                    job.cleaned,
                    job.strength,
                    job.voice_preset,
                    &job.cancel,
                ) {
                    Ok(mon) => {
                        let hfp = mon.is_bluetooth_hfp();
                        let levels = mon.levels();
                        let health = mon.health();
                        if !publish_monitor(&HEAR_MONITOR, &job.cancel, mon) {
                            return;
                        }
                        let h_vis = h_done.clone();
                        meter::spawn(Arc::downgrade(&levels), job.meter, move || {
                            h_vis.is_visible()
                        });
                        let cancel_ui = job.cancel.clone();
                        h_done.update(move |s, _| s.hear_started(&cancel_ui, Ok(hfp)));
                        Some(health)
                    }
                    Err(e) => {
                        let cancel_ui = job.cancel.clone();
                        h_done.update(move |s, _| s.hear_started(&cancel_ui, Err(e)));
                        None
                    }
                }
            };
            // Watch for device sample-rate changes or stalled callbacks (e.g. unplugged USB mic)
            // so a silent stream never leaves the UI showing monitoring as active.
            if let Some(health) = health {
                let (mut last_in, mut last_out) = health.cycles();
                let mut last_in_at = Instant::now();
                let mut last_out_at = Instant::now();
                while !job.cancel.load(Ordering::Acquire) {
                    if health.rate_changed() {
                        let cancel_ui = job.cancel.clone();
                        h_done.update(move |s, _| {
                            s.hear_interrupted(
                                &cancel_ui,
                                "Audio sample rate changed. Turn on again to retry.".into(),
                            );
                        });
                        return;
                    }
                    let (in_c, out_c) = health.cycles();
                    let now = Instant::now();
                    if in_c > last_in {
                        last_in = in_c;
                        last_in_at = now;
                    }
                    if out_c > last_out {
                        last_out = out_c;
                        last_out_at = now;
                    }
                    if now.duration_since(last_in_at) >= HEAR_STALL_TIMEOUT
                        || now.duration_since(last_out_at) >= HEAR_STALL_TIMEOUT
                    {
                        let cancel_ui = job.cancel.clone();
                        h_done.update(move |s, _| {
                            s.hear_interrupted(
                                &cancel_ui,
                                "Audio device stopped responding. Turn on again to retry.".into(),
                            );
                        });
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
            }
        });
    if let Err(e) = spawned {
        let msg = format!("Couldn\u{2019}t start mic test: {e}");
        h_err.update(move |s, _| s.hear_started(&cancel_err, Err(msg)));
    }
}

fn unmute_hear_test() {
    if let Some(m) = HEAR_MONITOR.lock().unwrap().as_ref() {
        m.unmute();
    }
}

fn stop_hear_test() {
    // Take under lock and hand teardown to a worker under `HEAR_START_LOCK` so the 40 ms
    // fade-out and Core Audio teardown never block the UI thread, while any subsequent
    // `start_hear_test` still waits for teardown to complete before reopening hardware.
    let Some(old) = HEAR_MONITOR.lock().unwrap().take() else {
        return;
    };
    HEAR_DROPS.lock().unwrap().push(old);
    if std::thread::Builder::new()
        .name("oto-hear-stop".into())
        .spawn(|| {
            let _op = HEAR_START_LOCK.lock().unwrap();
            drain_pending_drops(&HEAR_DROPS);
        })
        .is_err()
    {
        let _op = HEAR_START_LOCK.lock().unwrap();
        drain_pending_drops(&HEAR_DROPS);
    }
}

fn set_hear_cleaned(on: bool) {
    if let Some(m) = HEAR_MONITOR.lock().unwrap().as_ref() {
        m.set_cleaned(on);
    }
}

fn set_hear_strength(s: Strength) {
    if let Some(m) = HEAR_MONITOR.lock().unwrap().as_ref() {
        m.set_strength(s);
    }
}

fn set_hear_voice_preset(v: VoicePreset) {
    if let Some(m) = HEAR_MONITOR.lock().unwrap().as_ref() {
        m.set_voice_preset(v);
    }
}

/// Starts an engine on a new host thread; `started` hears how `Engine::start_with` went. An
/// uncommitted update candidate's engine starts inert.
fn launch(
    settings: Settings,
    meter: Meter,
    started: Option<mpsc::SyncSender<Result<(), String>>>,
) -> Link {
    let Some(h) = HANDLE.get().cloned() else {
        return Link::None;
    };
    let opts = EngineOptions {
        update_candidate: CANDIDATE.lock().unwrap().clone(),
        ..EngineOptions::default()
    };
    let (tx, rx) = mpsc::channel();
    *HOST.lock().unwrap() = host::spawn(settings, opts, rx, h, meter, started);
    Link::Engine(tx)
}

// ----- updates ----------------------------------------------------------------------------------

/// Checks for an update off the UI thread.
fn check_update(job: UpdateJob) {
    let Some(h) = HANDLE.get().cloned() else {
        return;
    };
    std::thread::spawn(move || {
        // Distro builds without the `updater` feature, or `OTO_NO_UPDATE_CHECK=1`: no request.
        let os = if updater::keys::update_checks_enabled() {
            verify::current_os_version()
        } else {
            let e = "Update checks are turned off in this build.".to_owned();
            h.update(move |s, _| s.update_checked(job.generation, Err(e)));
            return;
        };
        let r = match os {
            Some(os) => verify::check_manifest(
                &*updater::http::system_transport(),
                VERSION,
                os,
                updater::keys::TRUSTED_KEYS,
                &job.cancel,
            ),
            None => Err(if cfg!(target_os = "linux") {
                "Couldn\u{2019}t read this system\u{2019}s version, so Oto can\u{2019}t check for updates."
            } else {
                "Updates need macOS."
            }
            .into()),
        };
        h.update(move |s, _| s.update_checked(job.generation, r));
    });
}

/// Downloads and verifies an update off the UI thread, reporting progress as it changes.
fn download_update(job: UpdateJob, info: UpdateInfo) {
    let Some(h) = HANDLE.get().cloned() else {
        return;
    };
    std::thread::spawn(move || {
        let generation = job.generation;
        let (mut last, mut verifying) = (u8::MAX, false);
        let hp = h.clone();
        let r = verify::download_and_verify(
            &*updater::http::system_transport(),
            &info,
            VERSION,
            &job.cancel,
            &mut |got, total| {
                let pct = (got.saturating_mul(100) / total.max(1)).min(100) as u8;
                if pct != last {
                    last = pct;
                    hp.update(move |s, _| s.update_progress(generation, pct));
                }
                if got >= total && !verifying {
                    verifying = true;
                    hp.update(move |s, _| s.update_verifying(generation));
                }
            },
        );
        h.update(move |s, _| s.update_downloaded(generation, r));
    });
}

/// Stages the update, has the engine shut down (unless a call started), and hands over to the
/// helper, which swaps the app once this process is gone. Any failure before the commit byte
/// leaves Oto running: a refused shutdown keeps the engine, a dead helper gets a new engine.
fn apply_update(job: UpdateJob, staged: StagedUpdate, target: PathBuf) {
    let Some(h) = HANDLE.get().cloned() else {
        return;
    };
    std::thread::spawn(move || {
        let generation = job.generation;
        let fail = |msg: String, restart: bool| {
            h.update(move |s, _| s.update_apply_failed(generation, msg, restart));
        };
        let prepared = match PreparedUpdate::prepare(&staged, &target, VERSION) {
            Ok(p) => p,
            Err(e) => return fail(e, false),
        };
        eprintln!(
            "oto: update {} ({}) staged at {} for {}; helper {}",
            prepared.new_version,
            prepared.nonce.as_str(),
            prepared.staging.display(),
            prepared.target.display(),
            prepared.helper_path.display()
        );
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        h.update(move |s, _| s.commit_shutdown(generation, ack_tx));
        match ack_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(msg)) => {
                prepared.cancel();
                return fail(msg, false);
            }
            Err(_) => {
                prepared.cancel();
                return fail("The update was cancelled.".into(), false);
            }
        }
        match prepared.commit_and_signal() {
            // The commit pipe stays open until this process exits: the helper's EOF is the
            // proof it's gone.
            Ok(()) => h.update(|s, tx| {
                s.update_committed();
                tx.quit();
            }),
            Err(e) => fail(e, true),
        }
    });
}

/// The detached `xdg-open` for `url`: `https://` only, no stdio, its own process group.
#[cfg(target_os = "linux")]
fn xdg_open(url: &str) -> Result<std::process::Command, String> {
    use std::os::unix::process::CommandExt;
    use std::process::Stdio;
    if !url.starts_with("https://") || url.chars().any(char::is_control) {
        return Err("Oto only opens https:// pages.".into());
    }
    let mut cmd = std::process::Command::new("xdg-open");
    cmd.arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);
    Ok(cmd)
}

/// Opens a project page with `/usr/bin/open` (macOS) or `xdg-open` (Linux).
fn open_url(url: &str) -> Result<(), String> {
    if !state::openable_url(url) {
        return Err("Oto only opens its GitHub pages.".into());
    }
    #[cfg(target_os = "linux")]
    {
        let mut child = xdg_open(url)?
            .spawn()
            .map_err(|e| format!("Couldn\u{2019}t open {url}: {e}"))?;
        // Reap it whenever it ends; the browser itself outlives it.
        std::thread::spawn(move || {
            let _ = child.wait();
        });
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("/usr/bin/open")
            .arg(url)
            .spawn()
            .map(|_| ())
            .map_err(|e| format!("Couldn't open {url}: {e}"))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        Err(format!("Open {url} in your browser."))
    }
}

/// Automatic checks: the first shortly after launch, then whenever a day has passed.
fn schedule_update_checks(h: AppHandle<State>) {
    std::thread::spawn(move || {
        std::thread::sleep(FIRST_UPDATE_CHECK);
        loop {
            h.update(|s, _| s.maybe_check_for_updates());
            let start = std::time::Instant::now();
            while start.elapsed() < UPDATE_TICK {
                std::thread::sleep(Duration::from_secs(30));
                h.update(|s, _| s.maybe_auto_restart(std::time::Instant::now()));
            }
        }
    });
}

/// The UI is up: the tray item a host shows (verified), or the window drawn while visible. An
/// update candidate (whose engine already holds `engine.lock`) now writes stage 2.
pub(crate) fn ui_ready() {
    if let Some((nonce, h)) = READY_GATE.lock().unwrap().take() {
        candidate_ready(nonce, h);
    }
}

/// Claims this session's one Oto (Linux). A normal start that finds another Oto shows that one
/// and exits; an update's committed new build takes over from the build it replaced.
#[cfg(target_os = "linux")]
fn claim_instance(mode: single_instance::Mode) {
    let on_activate: single_instance::OnActivate =
        Arc::new(|token| PENDING_ACTIVATE.activate(&HANDLE, token, present));
    match single_instance::claim(mode, on_activate) {
        Ok(single_instance::Claim::Primary(i)) => {
            if let single_instance::Via::Socket(path) = &i.via {
                eprintln!("oto: no session bus; answering {}", path.display());
            }
            *INSTANCE.lock().unwrap() = Some(i);
        }
        Ok(single_instance::Claim::Forwarded) => {
            eprintln!("oto: Oto is already running; showing it.");
            std::process::exit(0);
        }
        Err(e) => eprintln!("oto: couldn\u{2019}t check for another Oto: {e}"),
    }
}

/// The candidate is up (engine with `engine.lock`, status item or window): writes stage 2 and
/// waits for the helper's commit, then unlocks the app. Revoked or gone: exits at once, with
/// no side effects (the engine is still inert).
fn candidate_ready(nonce: Nonce, h: AppHandle<State>) {
    let Some(paths) = UpdatePaths::default_location() else {
        std::process::exit(0);
    };
    if apply::candidate_mark_ready(&paths, &nonce).is_err() {
        std::process::exit(0);
    }
    std::thread::spawn(move || {
        let stop = AtomicBool::new(false);
        match apply::candidate_wait_for_commit_or_takeover(&paths, &nonce, CANDIDATE_POLL, &stop) {
            apply::CandidateDecision::Committed => {
                CANDIDATE.lock().unwrap().take();
                let h2 = h.clone();
                h.update(move |s, _| {
                    s.commit_candidate();
                    // Only now, committed, does the new build take `dev.oto.app` over.
                    #[cfg(target_os = "linux")]
                    std::thread::spawn(|| claim_instance(single_instance::Mode::Replace));
                    if s.onboarding() {
                        open_setup_soon(&h2);
                    }
                });
            }
            apply::CandidateDecision::Exit => std::process::exit(0),
        }
    });
}

/// The real app's first state: saved preferences, the engine on its own thread, and the status
/// item once the event loop runs. Exits instead if another Oto already runs the engine.
fn live(h: AppHandle<State>) -> State {
    let mut prefs = prefs::load();
    // The system's login items are the truth; the file only mirrors them.
    prefs.start_at_login = login::is_enabled();
    let mut s = State::new(prefs, false);
    // Core Audio and the permission are asked on the engine's thread; until it answers the
    // app neither offers the installer nor claims the driver is there.
    s.driver_known = false;
    s.engine = EngineState::Starting;
    s.login_available = login::is_available();
    s.hooks = Hooks {
        save: prefs::save,
        set_login: login::set,
        install,
        uninstall,
        start_engine: |settings, meter| launch(settings, meter, None),
        request_mic,
        open_mic_settings: permission::open_settings,
        start_hear_test,
        unmute_hear_test,
        stop_hear_test,
        set_hear_cleaned,
        set_hear_strength,
        set_hear_voice_preset,
        check_update,
        download_update,
        apply_update,
        open_url,
        now: oto_engine::update_state::now_unix,
    };
    let candidate = CANDIDATE.lock().unwrap().as_ref().map(|t| t.nonce.clone());
    s.candidate_pending = candidate.is_some();
    let (started_tx, started_rx) = mpsc::sync_channel(1);
    s.link = launch(s.prefs.engine_settings(), s.meter.clone(), Some(started_tx));
    let wait = if candidate.is_some() {
        CANDIDATE_START_WAIT
    } else {
        START_WAIT
    };
    match started_rx.recv_timeout(wait) {
        Ok(Err(e)) if e == oto_engine::ALREADY_RUNNING || e == oto_engine::UPDATING => {
            // Before the status item exists: a second Oto (or one started mid-update) leaves no
            // trace.
            if e == oto_engine::ALREADY_RUNNING {
                if cfg!(target_os = "linux") {
                    eprintln!("oto: Oto is already running. Look for it in the system tray.");
                } else {
                    eprintln!("oto: Oto is already running. Look for it in the menu bar.");
                }
            }
            std::process::exit(0);
        }
        // A candidate acknowledges only with a running engine; without one, the helper rolls
        // back.
        Ok(Err(_)) | Err(_) if candidate.is_some() => std::process::exit(0),
        _ => {}
    }
    if let Some(nonce) = candidate {
        *READY_GATE.lock().unwrap() = Some((nonce, h.clone()));
    }
    let h2 = h.clone();
    #[cfg(target_os = "linux")]
    {
        // An update's candidate never waits for a host: `--autostart` is only the login item's.
        let autostart = AUTOSTART.load(Ordering::Acquire);
        h.update(move |_, _| {
            tray::linux::start(h2.clone(), autostart);
            schedule_update_checks(h2);
        });
    }
    #[cfg(not(target_os = "linux"))]
    h.update(move |s, _| {
        match tray::Tray::new(h2.clone(), s.prefs.enabled) {
            Ok(t) => {
                s.tray = Some(t);
                s.popover = true;
                ui_ready();
                if s.onboarding() {
                    open_setup_soon(&h2);
                }
            }
            Err(e) => {
                eprintln!("oto: no status item ({e}); opening a window instead");
                h2.open();
            }
        }
        schedule_update_checks(h2.clone());
    });
    s
}

/// The popover hides when it loses focus, as a menu-bar popover does, but not while a prompt
/// Oto raised (the installer's password prompt, the microphone prompt) has the focus:
/// [`after_prompt`] deals with it once that's gone.
fn on_focus(s: &mut State, focused: bool, tx: &mut Tx) {
    if s.focus_changed(focused) {
        s.open = None;
        // A hidden popover must not keep the mic or the speakers.
        s.stop_hear_test();
        s.hidden_at = Some(Instant::now());
        tx.close_window();
    } else if focused {
        refresh();
    }
}

/// Closing the window without a tray (Linux's fallback) quits: nothing could bring it back.
/// The engine shuts down and puts the default input back.
fn on_close(s: &mut State, tx: &mut Tx) {
    if cfg!(target_os = "linux") && s.tray.is_none() && !s.popover {
        s.shutdown();
        tx.quit();
    }
}

/// After each frame the window drew: once it's drawn while visible, the fallback window is up.
fn on_frame_drawn(rt: &rune::Runtime<State>) {
    if rt.state.tray.is_none()
        && READY_GATE.lock().unwrap().is_some()
        && HANDLE.get().is_some_and(|h| h.is_visible())
    {
        ui_ready();
    }
}

/// Reopening Oto while it already runs in the menu bar (Spotlight, Finder, Applications,
/// `open`) shows the popover under the status item.
fn on_reopen(s: &mut State, _has_visible_windows: bool, _tx: &mut Tx) -> bool {
    let Some(h) = HANDLE.get() else {
        return false;
    };
    tray::show_window(s, h);
    true
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn window_options() -> rune::WindowOptions {
    // Linux uses the same window for the tray popover and fallback as tray hosts come and go.
    let options = rune::WindowOptions::default()
        .borderless(true)
        .transparent(true)
        .resizable(false)
        .min_size((0.0, 0.0));
    #[cfg(target_os = "macos")]
    let options = options.always_on_top(true).macos(|mac| {
        mac.nonactivating_panel(true)
            .corner_radius(view::RADIUS)
            .shadow(true)
    });
    options
}

/// How this process starts once [`dispatch_cli`] returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Launch {
    /// A normal start (from the launcher, a terminal, or the login item).
    Normal,
    /// The old build, restored after a rolled-back update.
    Restored,
    /// An update's new build, inert until its update commits.
    Candidate,
    /// Rune's tooling (`--snap`, `--list-scenes`, …): demo state only.
    Tooling,
}

/// Rune's tooling flags, which render demo state; `--autostart` is Oto's own.
fn is_tooling(args: impl IntoIterator<Item = String>) -> bool {
    args.into_iter()
        .any(|a| a.starts_with("--") && a != login::AUTOSTART_ARG)
}

/// Handles the update modes before anything else starts: the helper, manual recovery, the
/// restored app waiting for the helper, the candidate's admission, and normal startup's
/// recovery and admission check. Returns only when the app should start.
fn dispatch_cli() -> Launch {
    let mode = match apply::parse_cli_mode(std::env::args_os().skip(1)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("oto: {e}");
            std::process::exit(0);
        }
    };
    let exe = || std::env::current_exe().and_then(|p| p.canonicalize()).ok();
    match mode {
        CliMode::FinishUpdate(args) => std::process::exit(apply::run_helper(&args)),
        CliMode::RecoverUpdate => std::process::exit(apply::run_recover_update()),
        CliMode::UpdateAck(nonce) => {
            // macOS: the executable inside the bundle; Linux: the AppImage proven to back this
            // process, and its digest.
            let token = UpdatePaths::default_location()
                .zip(apply::Identity::current(exe().as_deref()))
                .and_then(|(paths, me)| {
                    apply::candidate_admit_and_mark_started(&paths, &nonce, &me).ok()
                });
            match token {
                Some(t) => *CANDIDATE.lock().unwrap() = Some(t),
                // Not (or no longer) this update's candidate: no side effects at all.
                None => std::process::exit(0),
            }
            Launch::Candidate
        }
        CliMode::WaitUpdateRelease => {
            if let Some(paths) = UpdatePaths::default_location() {
                apply::wait_for_update_release(&paths, Duration::from_secs(5));
            }
            normal_startup(exe().as_deref());
            Launch::Restored
        }
        CliMode::Normal => {
            // Rune's tooling (`--snap`, `--list-scenes`, …) renders demo state: leave the real
            // update state alone.
            if is_tooling(std::env::args().skip(1)) {
                return Launch::Tooling;
            }
            normal_startup(exe().as_deref());
            AUTOSTART.store(
                std::env::args().skip(1).any(|a| a == login::AUTOSTART_ARG),
                Ordering::Release,
            );
            Launch::Normal
        }
    }
}

/// Recovers a transaction a dead helper left, cleans up, and exits quietly while an update
/// still blocks the engine.
fn normal_startup(exe: Option<&Path>) {
    if let Some(exe) = exe
        && apply::startup_recovery(exe).startup_should_exit()
    {
        std::process::exit(0);
    }
    if let Some(paths) = UpdatePaths::default_location() {
        apply::cleanup_stale_files(&paths);
        if oto_engine::update_state::update_blocked(&paths).is_some() {
            std::process::exit(0);
        }
    }
}

fn main() {
    // First, while this is the only thread: take the AppImage runtime's backing-file handoff
    // and mark every inherited descriptor (its keepalive pipe among them) close-on-exec, so no
    // child ever pins the AppImage's FUSE mount (Plan 0005, Decision 6).
    #[cfg(target_os = "linux")]
    updater::appimage::capture_handoff_and_seal_fds();
    let launch = dispatch_cli();
    // After the update modes are settled: never for the helper or recovery, and an update's
    // candidate claims only once its update commits (`candidate_ready`).
    #[cfg(target_os = "linux")]
    if matches!(launch, Launch::Normal | Launch::Restored) {
        claim_instance(single_instance::Mode::Normal);
    }
    let _ = launch;
    // Wayland `app_id` and X11 `WM_CLASS`, matching `StartupWMClass` in dev.oto.app.desktop.
    rune::set_app_id("dev.oto.app");
    let spec = AppSpec {
        scenes: SCENES,
        ..AppSpec::new("Oto", (view::WIDTH, 560.0), demo, view::view)
    };
    let mut app = App::new(spec)
        .windowless()
        .fit_content_height()
        .on_focus(on_focus)
        .on_close(on_close)
        .on_frame_drawn(on_frame_drawn)
        .on_reopen(on_reopen)
        .on_quit(|s, _| s.shutdown());
    #[cfg(target_os = "macos")]
    {
        app = app.accessory();
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        app = app.window_options(window_options());
    }
    let h = app.handle();
    #[cfg(target_os = "linux")]
    PENDING_ACTIVATE.install(&HANDLE, h.clone(), present);
    #[cfg(not(target_os = "linux"))]
    let _ = HANDLE.set(h.clone());
    app = app.init(move || {
        if rune::tooling::headless_run().is_some() {
            demo()
        } else {
            live(h)
        }
    });
    if let Err(e) = app.try_run() {
        #[cfg(target_os = "linux")]
        eprintln!("oto: {}", tray::linux::window_error_message(&e));
        #[cfg(not(target_os = "linux"))]
        eprintln!("oto: {e}");
        WINDOW_FAILED.store(true, Ordering::Release);
    }
    // Dropping the engine stops audio and puts back the default input if "Use Oto as the
    // system microphone" changed it: give the host thread a moment to do that.
    if let Some(host) = HOST.lock().unwrap().take() {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !host.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    if WINDOW_FAILED.load(Ordering::Acquire) {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_before_the_handle_is_kept_and_delivered_at_install() {
        let pending = PendingActivation::new();
        let handle: OnceLock<u8> = OnceLock::new();
        let seen = Mutex::new(Vec::new());
        let record = |h: &u8, t: Option<String>| seen.lock().unwrap().push((*h, t));
        // Before the handle: kept, the latest wins.
        pending.activate(&handle, Some("early".into()), record);
        pending.activate(&handle, Some("later".into()), record);
        assert!(seen.lock().unwrap().is_empty());
        pending.install(&handle, 7, record);
        assert_eq!(*seen.lock().unwrap(), vec![(7, Some("later".into()))]);
        // Delivered once; afterwards activations go straight through.
        pending.activate(&handle, None, record);
        assert_eq!(seen.lock().unwrap().len(), 2);
        assert_eq!(seen.lock().unwrap()[1], (7, None));
    }

    #[test]
    fn a_kept_activation_is_dispatched_before_a_newer_one() {
        for _ in 0..20 {
            let pending = PendingActivation::new();
            let handle: OnceLock<u8> = OnceLock::new();
            let seen = Mutex::new(Vec::new());
            let started = std::sync::Barrier::new(2);
            pending.activate(&handle, Some("early".into()), |_, _| unreachable!());
            std::thread::scope(|sc| {
                sc.spawn(|| {
                    pending.install(&handle, 7, |_, t| {
                        started.wait();
                        // The newer activation arrives while the kept one is being dispatched.
                        std::thread::sleep(Duration::from_millis(5));
                        seen.lock().unwrap().push(t);
                    })
                });
                started.wait();
                pending.activate(&handle, Some("newer".into()), |_, t| {
                    seen.lock().unwrap().push(t)
                });
            });
            assert_eq!(
                *seen.lock().unwrap(),
                vec![Some("early".to_string()), Some("newer".to_string())]
            );
        }
    }

    #[test]
    fn autostart_is_not_a_tooling_flag() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!is_tooling(args(&[])));
        assert!(!is_tooling(args(&["--autostart"])));
        assert!(is_tooling(args(&["--snap", "x.png"])));
        assert!(is_tooling(args(&["--autostart", "--list-scenes"])));
        // The update ack never carries `--autostart`, so a candidate never waits for a host.
        assert_eq!(
            apply::parse_cli_mode(["--autostart".into()]).unwrap(),
            CliMode::Normal
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn xdg_open_takes_only_https() {
        for bad in [
            "http://github.com/deepso7/oto/",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "-e https://x",
            "https://github.com/deepso7/oto/\nx",
        ] {
            assert!(xdg_open(bad).is_err(), "{bad}");
        }
        let cmd = xdg_open("https://github.com/deepso7/oto/releases").unwrap();
        assert_eq!(cmd.get_program(), "xdg-open");
        assert_eq!(
            cmd.get_args().collect::<Vec<_>>(),
            ["https://github.com/deepso7/oto/releases"]
        );
        // And the app's own check in front of it.
        assert!(open_url("http://github.com/deepso7/oto/").is_err());
        assert!(open_url("https://example.com/").is_err());
    }

    #[test]
    fn canceled_monitor_publication_never_replaces_active_session() {
        let slot = Mutex::new(Some("replacement"));
        let canceled = AtomicBool::new(true);
        assert!(!publish_monitor(&slot, &canceled, "stale"));
        assert_eq!(*slot.lock().unwrap(), Some("replacement"));

        let active = AtomicBool::new(false);
        assert!(publish_monitor(&slot, &active, "fresh"));
        assert_eq!(*slot.lock().unwrap(), Some("fresh"));
    }

    #[test]
    fn drain_pending_drops_releases_queued_monitors_without_holding_queue_lock() {
        struct DropRecorder {
            queue_unlocked: Arc<AtomicBool>,
            queue: Arc<Mutex<Vec<DropRecorder>>>,
        }
        impl Drop for DropRecorder {
            fn drop(&mut self) {
                if self.queue.try_lock().is_ok() {
                    self.queue_unlocked.store(true, Ordering::Release);
                }
            }
        }
        let queue = Arc::new(Mutex::new(Vec::new()));
        let queue_unlocked = Arc::new(AtomicBool::new(false));
        queue.lock().unwrap().push(DropRecorder {
            queue_unlocked: queue_unlocked.clone(),
            queue: queue.clone(),
        });
        drain_pending_drops(&queue);
        assert!(queue_unlocked.load(Ordering::Acquire));
        assert!(queue.lock().unwrap().is_empty());
    }

    #[test]
    fn refresh_queues_one_followup_when_called_during_active_probe() {
        let state = AtomicU8::new(REFRESH_IDLE);
        assert!(begin_refresh(&state), "first call claims the probe slot");
        // Additional calls during an in-flight probe coalesce into one follow-up pass.
        assert!(!begin_refresh(&state));
        assert!(!begin_refresh(&state));
        assert!(
            finish_refresh(&state),
            "in-flight probe must re-run for the queued request"
        );
        // With no newer calls during the follow-up pass, finish returns to idle.
        assert!(!finish_refresh(&state));
        assert!(
            begin_refresh(&state),
            "a later call can claim the idle slot again"
        );
        assert!(!finish_refresh(&state));
    }
}
