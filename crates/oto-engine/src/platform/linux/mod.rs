//! Linux: an in-process PipeWire backend (Plan 0005).
//!
//! The engine owns one [`Service`] (`oto-pw` thread) for its lifetime. It publishes **Oto
//! Microphone** (`node.name = oto_microphone`, `media.class = Audio/Source`) as a persistent
//! output stream, and opens a capture stream from the physical mic only while an app records.
//! Both share one `node.group` / `node.link-group`, so they run on the same graph clock.
//!
//! The free functions (`driver_status`, `input_devices`, …) ask the running engine's service
//! when there is one, and otherwise open a short-lived connection of their own (1.5 s budget)
//! on a helper thread, so `oto status` works without an engine.

mod ffi;
#[cfg(not(feature = "test-hooks"))]
pub(crate) mod graph;
#[cfg(feature = "test-hooks")]
#[doc(hidden)]
pub mod graph;
#[doc(hidden)]
pub mod rt;
mod service;
mod streams;

use std::sync::atomic::Ordering::{Acquire, Release};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use oto_dsp::Chain;
use rtrb::RingBuffer;

use super::{Platform, Uids};
use crate::control::Msg;
use crate::pipeline::{
    CaptureStage, MARGIN_FRAMES, OUT_CHUNK, OutputStage, RING_CAPACITY, Shared, estimate_latency_s,
};
use crate::state::RestoreValue;
use crate::{DeviceStatus, DriverStatus, InputDevice};

pub(crate) use service::{CallError, Handle, MIC_NODE, Service, ServiceOpts};
pub use streams::{MonoRecorder, Player, Recorder};

/// Hooks for the PipeWire integration tests (`tests/pipewire.rs`). Not a stable API.
#[doc(hidden)]
pub mod testing {
    pub use super::streams::{Recorder, ToneSource};
    use std::sync::atomic::Ordering::Acquire;

    /// The running engine's `(active capture generation, highest generation the source
    /// callback acknowledged as retired, generation last installed)`.
    pub fn capture_generations() -> Option<(u64, u64, u64)> {
        let h = super::live()?;
        let s = &h.0.source;
        Some((
            s.active_capture_gen.load(Acquire),
            s.ack_invalidated_gen.load(Acquire),
            s.last_installed_gen.load(Acquire),
        ))
    }

    /// Marks the running engine's source callback as never confirmed released (what a wedged
    /// data loop or an unverified loop thread leads to), to test the shutdown contract.
    pub fn simulate_wedge() -> bool {
        match super::live() {
            Some(h) => {
                h.0.status
                    .wedged
                    .store(true, std::sync::atomic::Ordering::Release);
                true
            }
            None => false,
        }
    }

    /// Whether the running engine's capture stream is admitted (all ports from the pinned mic).
    pub fn peer_verified() -> Option<bool> {
        Some(super::live()?.0.capture.peer_verified.load(Acquire))
    }
}

/// The quantum the capture stream asks for (`node.latency = 512/48000`), in frames.
pub(crate) const QUANTUM: u32 = 512;
/// Budget of a query, including a one-shot connection.
const QUERY: Duration = Duration::from_millis(1500);
/// How long `stop` waits for the source callback to apply an `Uninstall`.
const UNINSTALL_WAIT: Duration = Duration::from_millis(50);
/// How long `stop` waits for a verified data-loop quiesce.
const QUIESCE_WAIT: Duration = Duration::from_millis(100);

/// The engine's live service, so free functions use its connection.
static LIVE: Mutex<Option<Weak<service::Inner>>> = Mutex::new(None);
/// The last physical default any engine in this process saw (shared with "Hear yourself").
static LAST_PHYSICAL: Mutex<Option<String>> = Mutex::new(None);

/// Makes `h` the service free functions use. Replaces any earlier one.
pub(crate) fn register(h: &Handle) {
    *LIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::downgrade(&h.0));
}

/// Stops routing free functions to `h` (if it is still the registered one).
pub(crate) fn unregister(h: &Handle) {
    let mut g = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_ref().is_some_and(|w| w.ptr_eq(&Arc::downgrade(&h.0))) {
        *g = None;
    }
}

fn live() -> Option<Handle> {
    let g = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref()
        .and_then(Weak::upgrade)
        .filter(|i| !i.status.shutting_down.load(Acquire))
        .map(Handle)
}

/// Runs `f` on a coherent snapshot: the live service's, or a one-shot connection's.
fn query<R: Send + 'static>(
    f: impl FnOnce(&mut service::Svc) -> R + Send + 'static,
) -> Result<R, String> {
    query_within(QUERY, f)
}

fn query_within<R: Send + 'static>(
    timeout: Duration,
    f: impl FnOnce(&mut service::Svc) -> R + Send + 'static,
) -> Result<R, String> {
    if let Some(h) = live() {
        return h.with_snapshot(timeout, f);
    }
    // Bound the connection wait too, so a PipeWire stalled mid-connect cannot hold `oto status`
    // (or any query) past `timeout`.
    let deadline = Instant::now() + timeout;
    let svc = Service::start_within(
        ServiceOpts {
            publish: false,
            engine: None,
            one_shot: true,
        },
        Some(timeout),
    )?;
    let r = svc
        .handle
        .with_snapshot(deadline.saturating_duration_since(Instant::now()), f);
    svc.stop_quietly();
    r
}

fn eligible(svc: &service::Svc) -> Vec<graph::NodeG> {
    svc.graph
        .sources(svc.mic(), svc.group())
        .into_iter()
        .cloned()
        .collect()
}

/// The PipeWire server version, if reachable.
pub fn server_version() -> Result<String, String> {
    query(|s| {
        s.inner
            .server_version
            .lock()
            .ok()
            .and_then(|v| v.clone())
            .unwrap_or_default()
    })
}

pub fn input_devices(_uids: &Uids) -> Vec<InputDevice> {
    query(|s| {
        let default = s.graph.default_source_name();
        eligible(s)
            .into_iter()
            .filter_map(|n| {
                let id = n.name()?.to_owned();
                Some(InputDevice {
                    is_default: default.as_deref() == Some(id.as_str()),
                    name: n.description(),
                    id,
                })
            })
            .collect()
    })
    .unwrap_or_default()
}

/// `Loaded` iff PipeWire >= 1.0 is reachable; `Unknown` while an engine reconnects.
pub fn driver_status(_uids: &Uids) -> DriverStatus {
    if let Some(h) = live() {
        return h.0.driver_status();
    }
    query(|s| s.inner.driver_status()).unwrap_or(DriverStatus::Absent)
}

/// The effective default source (`default.audio.source`), for display.
pub fn default_input_uid() -> Result<Option<String>, String> {
    query(|s| s.graph.default_source_name())
}

/// `default.configured.audio.source`, what [`crate::state::RestoreTarget`] saves and restores.
pub(crate) fn configured_default() -> Result<RestoreValue, String> {
    configured_default_within(QUERY)
}

pub(crate) fn configured_default_within(timeout: Duration) -> Result<RestoreValue, String> {
    query_within(timeout, |s| s.configured())
}

/// Sets `default.configured.audio.source` and confirms it. Errors marked
/// [`crate::state::INDETERMINATE`] mean the change may have been applied.
pub(crate) fn set_configured_default(v: &RestoreValue) -> Result<(), String> {
    set_configured_default_within(v, QUERY)
}

pub(crate) fn set_configured_default_within(
    v: &RestoreValue,
    timeout: Duration,
) -> Result<(), String> {
    let v = v.clone();
    let run = move |h: &Handle| {
        let deadline = Instant::now() + timeout;
        h.call_async(timeout, move |svc, tx| {
            svc.when_ready(
                deadline,
                Box::new(move |svc, ok| {
                    if ok {
                        svc.set_configured(v, deadline, tx);
                    } else {
                        let _ = tx.send(Err(svc.unready_reason()));
                    }
                }),
            )
        })
        .map_err(|e| e.message("cannot change the default input"))
        .and_then(|r| r)
    };
    if let Some(h) = live() {
        return run(&h);
    }
    let svc = Service::start(ServiceOpts {
        publish: false,
        engine: None,
        one_shot: true,
    })?;
    let r = run(&svc.handle);
    svc.stop_quietly();
    r
}

/// `Err` while PipeWire is unreachable or its graph is not coherent yet; `Ok(None)` when it is
/// and Oto Microphone is not published; else whether an app (not a level meter) records.
pub fn is_oto_mic_active_checked(uids: &Uids) -> Result<Option<bool>, String> {
    let mic = uids.mic.clone();
    query(move |s| {
        let group = s.group().to_owned();
        s.graph
            .node_by_name(&mic)
            .map(|n| n.id)
            .map(|id| s.graph.clients_active(id, &mic, &group))
    })
}

/// The macOS driver-replacement check; nothing to replace on Linux.
pub fn any_audio_active_checked() -> Result<bool, String> {
    Ok(false)
}

pub fn device_status(uid: &str, _input: bool) -> Option<DeviceStatus> {
    let uid = uid.to_owned();
    query(move |s| {
        let n = s.graph.node_by_name(&uid)?;
        let group = s.group().to_owned();
        Some(DeviceStatus {
            name: n.description(),
            sample_rate: rt::RATE as f64,
            channels: if uid == MIC_NODE {
                1
            } else {
                n.channels().unwrap_or(0)
            },
            in_use: s.graph.clients_active(n.id, &uid, &group),
        })
    })
    .ok()
    .flatten()
}

/// The physical mic to capture from (see [`graph::Graph::resolve`]). `last` is the remembered
/// pre-Oto default (`restore-input`).
pub fn resolve_physical_input(
    _uids: &Uids,
    preferred: Option<&str>,
    last: Option<&str>,
) -> Option<String> {
    let preferred = preferred.map(str::to_owned);
    let last = last.map(str::to_owned);
    let mem = LAST_PHYSICAL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    query(move |s| {
        let lp = s.last_physical.clone().or(mem);
        s.graph.resolve(
            s.mic(),
            s.group(),
            preferred.as_deref(),
            last.as_deref(),
            lp.as_deref(),
        )
    })
    .ok()
    .flatten()
}

pub fn is_bluetooth(uid: &str) -> bool {
    let uid = uid.to_owned();
    query(move |s| s.graph.node_by_name(&uid).is_some_and(|n| n.is_bluetooth())).unwrap_or(false)
}

/// PipeWire converts to the graph rate, so Oto's streams always run at 48 kHz.
pub fn nominal_rate(uid: &str) -> Option<f64> {
    let uid = uid.to_owned();
    query(move |s| s.graph.node_by_name(&uid).is_some())
        .ok()
        .filter(|ok| *ok)
        .map(|_| rt::RATE as f64)
}

pub fn buffer_frames(_uid: &str) -> usize {
    QUANTUM as usize
}

/// A source's `object.serial`, native channel count and positions (for pinning a stream).
pub(crate) fn node_format(uid: &str) -> Result<(u64, u32, Option<Vec<u32>>), String> {
    let uid = uid.to_owned();
    query(move |s| {
        let n = s
            .graph
            .node_by_name(&uid)
            .ok_or_else(|| format!("no microphone named {uid}"))?;
        let serial = n.serial.ok_or("microphone has no serial")?;
        let ch = n
            .channels()
            .filter(|c| (1..=rt::MAX_CHANNELS).contains(c))
            .unwrap_or(2);
        let pos = n
            .prop("audio.position")
            .and_then(streams::positions)
            .filter(|p| p.len() == ch as usize);
        Ok((serial, ch, pos))
    })?
}

pub(crate) fn os_error(e: String) -> String {
    e
}

/// Mean ring fill (48 kHz frames) for capture and source on one graph clock: one quantum plus
/// the output resampler's chunk and a margin, whichever order the two run in within a cycle.
pub(crate) fn sync_target_fill(quantum: u32) -> usize {
    quantum as usize + OUT_CHUNK + MARGIN_FRAMES
}

fn wait_until(limit: Duration, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + limit;
    loop {
        if f() {
            return true;
        }
        if Instant::now() >= end {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// The [`Platform`] on the control thread: a handle to the engine's service.
pub(crate) struct Linux {
    uids: Uids,
    h: Handle,
    state_dir: Option<std::path::PathBuf>,
    running: Option<u64>,
}

pub(crate) type Backend = Linux;

impl Linux {
    pub fn new(
        uids: Uids,
        tx: Sender<Msg>,
        state_dir: Option<std::path::PathBuf>,
        h: Handle,
    ) -> Result<Self, String> {
        h.call(QUERY, move |svc| svc.hal = Some(tx))
            .map_err(|e| e.message("cannot reach the audio service"))?;
        let l = Self {
            uids,
            h,
            state_dir,
            running: None,
        };
        // Remember the physical default now (see the macOS backend).
        let _ = l.resolve_input(None);
        Ok(l)
    }

    fn src(&self) -> &rt::SourceShared {
        &self.h.0.source
    }
}

impl Platform for Linux {
    fn driver_status(&self) -> DriverStatus {
        self.h.0.driver_status()
    }

    fn clients_active(&self) -> bool {
        self.h.0.status.clients.load(Acquire)
    }

    fn input_devices(&self) -> Vec<InputDevice> {
        input_devices(&self.uids)
    }

    fn resolve_input(&self, preferred: Option<&str>) -> Option<String> {
        let remembered = self
            .state_dir
            .as_deref()
            .and_then(crate::state::remembered_input);
        let preferred = preferred.map(str::to_owned);
        let r = self
            .h
            .with_snapshot(QUERY, move |s| {
                if let Some(p) = s.graph.physical_default(s.mic(), s.group()) {
                    s.last_physical = Some(p);
                }
                let lp = s.last_physical.clone();
                (
                    s.graph.resolve(
                        s.mic(),
                        s.group(),
                        preferred.as_deref(),
                        remembered.as_deref(),
                        lp.as_deref(),
                    ),
                    lp,
                )
            })
            .ok()?;
        if let Some(lp) = r.1 {
            *LAST_PHYSICAL.lock().unwrap_or_else(|e| e.into_inner()) = Some(lp);
        }
        r.0
    }

    fn start(&mut self, input: &str, chain: Chain, shared: &Arc<Shared>) -> Result<(), String> {
        self.stop();
        if self.h.0.status.wedged.load(Acquire) {
            return Err(service::WEDGED.into());
        }
        if input == self.uids.mic || input == MIC_NODE {
            return Err("refusing to capture from Oto Microphone (feedback loop)".into());
        }
        let rate = rt::RATE as f64;
        let (prod, cons) = RingBuffer::new(RING_CAPACITY);
        let target = sync_target_fill(QUANTUM);
        let cap = CaptureStage::new(rate, chain, prod, shared.clone())?;
        let out = OutputStage::new(cons, rate, target, shared.clone())?.trim_on_prime();
        // Capture and source run in the same graph cycle, and the capture timestamps already
        // place each frame at its capture time: the ring target (which holds the source's
        // quantum) plus the chain and the output resampler is the whole path.
        let est = estimate_latency_s(
            0,
            0,
            rate,
            cap.latency_frames(),
            target,
            out.latency_frames(),
            rate,
        );
        shared
            .estimate_us
            .store((est * 1e6) as u32, std::sync::atomic::Ordering::Relaxed);
        shared
            .in_rate
            .store(rt::RATE, std::sync::atomic::Ordering::Relaxed);
        shared
            .out_rate
            .store(rt::RATE, std::sync::atomic::Ordering::Relaxed);
        for t in [&shared.capture_times, &shared.output_times] {
            t.reset();
            t.period_ns.store(
                QUANTUM as u64 * 1_000_000_000 / rt::RATE as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        let generation = self.h.0.next_gen();
        let input = input.to_owned();
        match self.h.call(Duration::from_secs(2), move |svc| {
            svc.start(generation, &input, cap, Box::new(out))
        }) {
            Ok(Ok(())) => {
                self.running = Some(generation);
                Ok(())
            }
            Ok(Err(e)) => {
                // Anything installed before the failure is retired with this generation.
                self.running = Some(generation);
                self.stop();
                Err(e)
            }
            Err(CallError::Timeout) => {
                self.running = Some(generation);
                self.stop();
                Err("PipeWire did not answer when opening the microphone".into())
            }
            Err(CallError::NotSubmitted(e)) => Err(e),
        }
    }

    /// Detaches the stage from the source callback and closes capture. Never disconnects Oto
    /// Microphone. If the source callback cannot be proven to have let go of the stage (a
    /// wedged or unverified data loop), the stage and stream are kept forever, the backend
    /// refuses further starts, and the engine's shutdown reports a wedge.
    fn stop(&mut self) {
        let Some(generation) = self.running.take() else {
            return;
        };
        let src = self.src();
        src.source_mute.store(true, Release);
        let _ = self.h.call(QUERY, move |svc| svc.uninstall(generation));
        let applied = wait_until(UNINSTALL_WAIT, || {
            src.last_applied_gen.load(Acquire) >= generation
        });
        if !applied && src.last_installed_gen.load(Acquire) != 0 {
            src.quiesce_unverified.store(false, Release);
            let queued = matches!(self.h.call(QUERY, |svc| svc.quiesce()), Ok(Ok(())));
            let done = queued
                && wait_until(QUIESCE_WAIT, || {
                    src.quiesce_done_gen.load(Acquire) >= generation
                        || src.quiesce_unverified.load(Acquire)
                });
            if !done
                || src.quiesce_unverified.load(Acquire)
                || src.quiesce_done_gen.load(Acquire) < generation
            {
                self.h.0.status.wedged.store(true, Release);
                let _ = self.h.call(QUERY, |svc| svc.mark_wedged());
                return;
            }
        }
        // Both steps are idempotent, so a retry after a timed-out first call (which may still
        // run late) is safe.
        let destroy = || {
            self.h.call(Duration::from_secs(2), |svc| {
                svc.confirm_detached();
                svc.destroy_capture();
            })
        };
        if let Err(first) = destroy() {
            service::debug(|| format!("destroy_capture failed ({first:?}), retrying"));
            if let Err(e) = destroy() {
                eprintln!(
                    "oto: {}; it is destroyed when the PipeWire service stops",
                    e.message("cannot stop the capture stream")
                );
            }
        }
    }

    fn refresh(&mut self) {}
}
