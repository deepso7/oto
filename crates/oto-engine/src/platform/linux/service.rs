//! `PwService`: the `oto-pw` thread that owns the PipeWire connection.
//!
//! - **One thread, one main loop.** Everything PipeWire (core, registry, proxies, streams'
//!   main-loop events) lives on `oto-pw`. Other threads talk to it through [`Handle::call`]: a
//!   bounded `Mutex<VecDeque<Rpc>>` (locked only to push or pop, never across a PipeWire call)
//!   and an owned `eventfd` registered with the loop. Each RPC carries a cancellation state, so
//!   a caller that timed out before its job started can tell "never ran" (safe to undo) from
//!   "may have run" (indeterminate).
//! - **Two-phase snapshot.** After `get_registry()` a first `core.sync()` covers the initial
//!   globals, whose relevant ones (nodes, links, the `default` metadata) are bound from the
//!   registry callbacks; a second `core.sync()` issued after that covers their binds (an empty
//!   metadata object replays no properties, so nothing waits for one). Any relevant mutation
//!   clears `snapshot_ready` until a fresh post-bind sync completes.
//! - **Persistent source.** Oto Microphone (`node.name = oto_microphone`, `Audio/Source`) is
//!   published once and kept for the engine's lifetime, playing silence while idle. Capture is
//!   a separate stream created and destroyed per start/stop. The source is never disconnected
//!   to quiesce it: that would make WirePlumber move calls to the raw mic.
//! - **Disconnects.** A core error (PipeWire restarted) mutes the source, retires the capture
//!   generation and reports `Unknown` until the connection, and Oto Microphone, are back.

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::os::fd::OwnedFd;
use std::rc::Rc;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64};
use std::sync::mpsc::{Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pipewire as pw;
use pipewire::properties::PropertiesBox;
use pipewire::proxy::ProxyT;
use pipewire::spa::sys as spa_sys;
use pipewire::sys as pw_sys;
use pipewire::types::ObjectType;
use rtrb::{Consumer, Producer};

use super::ffi::{self, EventFd};
use super::graph::{
    Graph, KEY_CONFIGURED_SOURCE, KEY_DEFAULT_SOURCE, LinkG, LinkSt, NodeG, PortG, Verdict,
};
use super::rt::{self, CaptureRt, CaptureShared, SourceCmd, SourceRt, SourceShared};
use super::streams::{self, MainCtx, RawStream, StreamEvent};
use crate::DriverStatus;
use crate::control::Msg;
use crate::pipeline::{CaptureStage, OutputStage, Shared};
use crate::platform::HalEvent;
use crate::state::RestoreValue;

/// Oto Microphone's stable identity. WirePlumber keys saved volume and mute on
/// `Audio/Source:media.name:<media.name>`, so `media.name` must never change.
pub(crate) const MIC_NODE: &str = "oto_microphone";
pub(crate) const MIC_DESC: &str = "Oto Microphone";
/// The quantum asked for by the active capture stream only (never by the idle source).
pub(crate) const NODE_LATENCY: &str = "512/48000";
/// Most RPCs waiting at once; more are refused (not submitted).
const QUEUE_MAX: usize = 64;
/// How often the loop checks deadlines, drains retired stages and retries connecting.
const TICK: Duration = Duration::from_millis(100);
const RECONNECT: Duration = Duration::from_millis(500);

/// Diagnostics on stderr when `OTO_PW_DEBUG` is set.
pub(crate) fn debug(msg: impl FnOnce() -> String) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("OTO_PW_DEBUG").is_some()) {
        eprintln!("oto-pw: {}", msg());
    }
}

/// `node.group` / `node.link-group` shared by this engine's capture and source streams.
pub(crate) fn link_group() -> String {
    format!("oto-loopback-{}", std::process::id())
}

/// A job for `oto-pw`. Runs at most once, on that thread.
type Job = Box<dyn FnOnce(&mut Svc) + Send>;

const QUEUED: u8 = 0;
const RUNNING: u8 = 1;
const CANCELLED: u8 = 2;

struct Rpc {
    job: Job,
    state: Arc<AtomicU8>,
}

/// Why an RPC returned no answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CallError {
    /// The job never ran and never will (queue full, service gone, cancelled in time).
    NotSubmitted(String),
    /// The job started but did not answer in time: its effects are unknown.
    Timeout,
}

impl CallError {
    pub fn message(&self, what: &str) -> String {
        match self {
            Self::NotSubmitted(e) => format!("{what}: {e}"),
            Self::Timeout => {
                crate::state::indeterminate(format!("{what}: PipeWire did not answer"))
            }
        }
    }
}

/// Process-visible state, readable from any thread without an RPC.
#[derive(Default)]
pub(crate) struct Status {
    pub connected: AtomicBool,
    pub ever_connected: AtomicBool,
    /// The server is PipeWire >= 1.0 (set from the core info).
    pub server_ok: AtomicBool,
    pub snapshot_ready: AtomicBool,
    /// No retries: report failures at once (one-shot queries).
    pub one_shot: AtomicBool,
    pub connect_failed: AtomicBool,
    /// An app records from Oto Microphone (monitors and Oto's own streams excluded).
    pub clients: AtomicBool,
    /// Oto Microphone is in the graph.
    pub mic_present: AtomicBool,
    /// A source stage could not be confirmed detached: never start again, never free it.
    pub wedged: AtomicBool,
    pub shutting_down: AtomicBool,
}

pub(crate) struct Inner {
    queue: Mutex<VecDeque<Rpc>>,
    wake: OwnedFd,
    pub status: Status,
    pub source: Arc<SourceShared>,
    pub capture: Arc<CaptureShared>,
    /// Allocator of capture generations (also used to retire one on invalidation).
    gens: AtomicU64,
    pub server_version: Mutex<Option<String>>,
}

impl Inner {
    fn signal(&self) {
        let one: u64 = 1;
        unsafe {
            libc::write(
                std::os::fd::AsRawFd::as_raw_fd(&self.wake),
                (&one as *const u64).cast(),
                8,
            );
        }
    }

    pub fn next_gen(&self) -> u64 {
        self.gens.fetch_add(1, AcqRel) + 1
    }

    fn pop(&self) -> Option<Rpc> {
        self.queue
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
    }

    /// Mutes the source and retires the active capture generation: from the source callback's
    /// next run on, nothing the old capture produced can play.
    pub fn invalidate_capture(&self) {
        self.capture.peer_verified.store(false, Release);
        self.source.source_mute.store(true, Release);
        let g = self.next_gen();
        self.source.active_capture_gen.store(g, Release);
    }

    pub fn driver_status(&self) -> DriverStatus {
        let s = &self.status;
        if s.connected.load(Acquire) {
            if s.server_ok.load(Acquire) {
                DriverStatus::Loaded(crate::BUNDLED_DRIVER_VERSION)
            } else if self.server_version.lock().is_ok_and(|v| v.is_some()) {
                DriverStatus::Absent
            } else {
                DriverStatus::Unknown
            }
        } else if s.ever_connected.load(Acquire) && !s.one_shot.load(Acquire) {
            DriverStatus::Unknown
        } else {
            DriverStatus::Absent
        }
    }
}

/// A cheap, `Send + Sync` handle to a running service.
#[derive(Clone)]
pub(crate) struct Handle(pub Arc<Inner>);

impl Handle {
    /// Runs `f` on `oto-pw`; `f` answers through its `SyncSender` now or later (it may stash
    /// it in a [`Pending`]). Waits at most `timeout`.
    pub fn call_async<R: Send + 'static>(
        &self,
        timeout: Duration,
        f: impl FnOnce(&mut Svc, SyncSender<R>) + Send + 'static,
    ) -> Result<R, CallError> {
        if self.0.status.shutting_down.load(Acquire) {
            return Err(CallError::NotSubmitted(
                "the audio service is stopping".into(),
            ));
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let state = Arc::new(AtomicU8::new(QUEUED));
        {
            let mut q = self.0.queue.lock().unwrap_or_else(|e| e.into_inner());
            if q.len() >= QUEUE_MAX {
                return Err(CallError::NotSubmitted("the audio service is busy".into()));
            }
            q.push_back(Rpc {
                job: Box::new(move |svc| f(svc, tx)),
                state: state.clone(),
            });
        }
        self.0.signal();
        match rx.recv_timeout(timeout) {
            Ok(r) => Ok(r),
            Err(_) => {
                if state
                    .compare_exchange(QUEUED, CANCELLED, AcqRel, Acquire)
                    .is_ok()
                {
                    Err(CallError::NotSubmitted(
                        "PipeWire did not answer in time".into(),
                    ))
                } else {
                    // It ran (or is running): it may still answer right now.
                    rx.try_recv().map_err(|_| CallError::Timeout)
                }
            }
        }
    }

    /// [`Self::call_async`] for jobs that answer at once.
    pub fn call<R: Send + 'static>(
        &self,
        timeout: Duration,
        f: impl FnOnce(&mut Svc) -> R + Send + 'static,
    ) -> Result<R, CallError> {
        self.call_async(timeout, move |svc, tx| {
            let _ = tx.send(f(svc));
        })
    }

    /// Runs `f` once the graph snapshot is coherent (or fails if it is not by the deadline).
    pub fn with_snapshot<R: Send + 'static>(
        &self,
        timeout: Duration,
        f: impl FnOnce(&mut Svc) -> R + Send + 'static,
    ) -> Result<R, String> {
        let deadline = Instant::now() + timeout;
        self.call_async(timeout, move |svc, tx| {
            svc.when_ready(
                deadline,
                Box::new(move |svc, ok| {
                    let _ = tx.send(if ok {
                        Ok(f(svc))
                    } else {
                        Err(svc.unready_reason())
                    });
                }),
            );
        })
        .map_err(|e| e.message("PipeWire"))
        .and_then(|r| r)
    }
}

/// What a deferred operation waits for.
enum Wait {
    Snapshot,
    /// A `core.sync` on connection `conn` with sequence `seq`.
    Sync {
        conn: u64,
        seq: i32,
    },
    /// A `default` metadata property event after the `n`th.
    MetaChange(u64),
}

/// Called with `true` once the wait is satisfied, `false` on deadline or disconnect.
type Then = Box<dyn FnOnce(&mut Svc, bool)>;

struct Pending {
    wait: Wait,
    deadline: Instant,
    then: Then,
}

/// What PipeWire callbacks report; handled on `oto-pw` after the callback returns.
enum Ev {
    Global {
        id: u32,
        kind: ObjectType,
        props: BTreeMap<String, String>,
    },
    GlobalRemove(u32),
    NodeInfo {
        id: u32,
        props: BTreeMap<String, String>,
    },
    LinkInfo {
        id: u32,
        state: LinkSt,
    },
    MetaProp {
        /// The [`Svc::meta_gen`] of the `default` metadata proxy that reported it.
        meta_gen: u64,
        subject: u32,
        key: Option<String>,
        value: Option<String>,
    },
    CoreInfo(String),
    Done(i32),
    CoreError {
        id: u32,
        res: i32,
        msg: String,
    },
    Stream {
        capture: Option<u64>,
        ev: StreamEvent,
    },
}

thread_local! {
    static EVENTS: RefCell<VecDeque<Ev>> = const { RefCell::new(VecDeque::new()) };
    static SVC: RefCell<Option<Rc<RefCell<Svc>>>> = const { RefCell::new(None) };
    /// This thread's service eventfd (-1: none).
    static WAKE: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
}

/// Queues an event from a PipeWire callback. Never handles it right away: PipeWire calls back
/// from inside its own processing (a stream's `state_changed` from inside
/// `pw_impl_node_set_state`, …), and handling may destroy that very stream. The eventfd makes
/// the loop pump on its next iteration instead.
fn push(ev: Ev) {
    EVENTS.with(|q| q.borrow_mut().push_back(ev));
    let fd = WAKE.with(std::cell::Cell::get);
    if fd >= 0 {
        let one: u64 = 1;
        unsafe { libc::write(fd, (&one as *const u64).cast(), 8) };
    }
}

/// Processes queued events and RPCs now, unless `oto-pw` is already inside `Svc` (then the
/// outer pump picks them up before returning).
fn kick() {
    let svc = SVC.with(|s| s.borrow().clone());
    if let Some(svc) = svc
        && let Ok(mut s) = svc.try_borrow_mut()
    {
        s.pump();
    }
}

fn dict(d: Option<&pw::spa::utils::dict::DictRef>) -> BTreeMap<String, String> {
    d.map(|d| {
        d.iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    })
    .unwrap_or_default()
}

/// One connection to PipeWire: core, registry and bound proxies.
struct Conn {
    id: u64,
    core: pw::core::CoreRc,
    registry: pw::registry::RegistryRc,
    _core_l: pw::core::Listener,
    _reg_l: pw::registry::Listener,
    nodes: BTreeMap<u32, (pw::node::Node, pw::node::NodeListener)>,
    links: BTreeMap<u32, (pw::link::Link, pw::link::LinkListener)>,
    meta: Option<(u32, pw::metadata::Metadata, pw::metadata::MetadataListener)>,
    /// Local proxy id -> global id of every bound proxy, to attribute `core` errors.
    proxies: BTreeMap<u32, u32>,
    /// First `core.sync` (initial globals) done.
    phase_a: Option<i32>,
    /// The latest post-bind `core.sync` the snapshot waits for.
    resync: Option<i32>,
    last_done: i32,
}

/// The persistent Oto Microphone stream.
struct Source {
    stream: RawStream,
    rt: *mut SourceRt,
    /// What the data-loop quiesce invoke gets (boxed: its address must stay put).
    quiesce: Box<rt::SourceQuiesce>,
    cmds: Producer<SourceCmd>,
    drops: Consumer<Box<OutputStage>>,
}

struct Capture {
    generation: u64,
    stream: RawStream,
    rt: *mut CaptureRt,
    serial: u64,
    channels: u32,
    node: Option<u32>,
    verified_once: bool,
}

/// The service state, on `oto-pw` only. Field order is drop order: the connection goes
/// before the context, the context before its loop.
pub(crate) struct Svc {
    conn: Option<Conn>,
    /// A connection PipeWire dropped, kept until no stream created on it remains (destroying
    /// a stream after its core is gone would touch freed memory).
    dead: Option<Conn>,
    context: pw::context::ContextRc,
    mainloop: pw::main_loop::MainLoopRc,
    pub inner: Arc<Inner>,
    conns: u64,
    /// `oto-pw`'s eventfd, for the source's quiesce to wake us.
    source_wake: i32,
    pub graph: Graph,
    /// Publish Oto Microphone (false for an inert update candidate and one-shot queries).
    publish: bool,
    source: Option<Source>,
    capture: Option<Capture>,
    /// A source stage was handed over and not confirmed detached since.
    stage_out: bool,
    engine: Option<Arc<Shared>>,
    pub hal: Option<Sender<Msg>>,
    pending: Vec<Pending>,
    next_connect: Option<Instant>,
    pub last_physical: Option<String>,
    group: String,
    /// Debounce state for notifications to the control thread.
    last_clients: bool,
    last_mic: bool,
    /// `default` metadata property events seen (for confirming our own writes).
    meta_events: u64,
    /// Bumped on every `default` metadata (re)bind, removal and (dis)connect: queued
    /// property events of an earlier proxy carry an older one and are ignored.
    meta_gen: u64,
}

pub(crate) struct ServiceOpts {
    pub publish: bool,
    pub engine: Option<Arc<Shared>>,
    pub one_shot: bool,
}

/// The `oto-pw` thread and its handle. Dropping without [`Service::shutdown`] detaches it.
pub(crate) struct Service {
    pub handle: Handle,
    thread: Option<std::thread::JoinHandle<()>>,
    done: std::sync::mpsc::Receiver<()>,
}

impl Service {
    pub fn start(opts: ServiceOpts) -> Result<Self, String> {
        Self::start_within(opts, None)
    }

    /// [`start`](Self::start), but gives up after `timeout` (if any) when `oto-pw` has not
    /// finished its first connection attempt: the thread is then told to stop and detached,
    /// never joined, so a stalled PipeWire cannot hold the caller past `timeout`.
    pub fn start_within(opts: ServiceOpts, timeout: Option<Duration>) -> Result<Self, String> {
        streams::init();
        let efd = EventFd::new()?;
        let inner = Arc::new(Inner {
            queue: Mutex::new(VecDeque::new()),
            wake: efd.try_clone()?,
            status: Status::default(),
            source: Arc::new(SourceShared::default()),
            capture: Arc::new(CaptureShared::default()),
            gens: AtomicU64::new(0),
            server_version: Mutex::new(None),
        });
        inner.status.one_shot.store(opts.one_shot, Release);
        inner.source.source_mute.store(true, Release);
        let (done_tx, done) = std::sync::mpsc::sync_channel(1);
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let inner2 = inner.clone();
        let thread = std::thread::Builder::new()
            .name("oto-pw".into())
            .spawn(move || {
                run(inner2, efd, opts, ready_tx);
                let _ = done_tx.send(());
            })
            .map_err(|e| format!("cannot spawn oto-pw: {e}"))?;
        let ready = match timeout {
            Some(t) => ready_rx.recv_timeout(t).map_err(|e| match e {
                std::sync::mpsc::RecvTimeoutError::Timeout => true,
                std::sync::mpsc::RecvTimeoutError::Disconnected => false,
            }),
            None => ready_rx.recv().map_err(|_| false),
        };
        match ready {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(true) => {
                // Stalled connecting: the loop quits once it runs and sees `shutting_down`.
                inner.status.shutting_down.store(true, Release);
                inner.signal();
                drop(thread);
                return Err("PipeWire did not answer in time".into());
            }
            Err(false) => return Err("oto-pw died during start".into()),
        }
        Ok(Self {
            handle: Handle(inner),
            thread: Some(thread),
            done,
        })
    }

    /// Publishes Oto Microphone (an update candidate's commit) and waits, bounded by
    /// `timeout`, until it is in the graph. `Err` when `oto-pw` could not be reached, or when
    /// Oto Microphone did not appear in time (PipeWire unreachable or slow). Once the call
    /// reaches `oto-pw`, publishing stays enabled either way, so the source still appears
    /// when PipeWire (re)connects.
    pub fn publish(&self, timeout: Duration) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        self.handle
            .call(timeout, |svc| {
                svc.publish = true;
                svc.ensure_source();
            })
            .map_err(|e| e.message("cannot publish Oto Microphone"))?;
        if self.wait_published(deadline.saturating_duration_since(Instant::now())) {
            Ok(())
        } else {
            Err(format!(
                "Oto Microphone did not appear within {} ms; it is published once PipeWire \
                 (re)connects",
                timeout.as_millis()
            ))
        }
    }

    /// Waits (bounded) until Oto Microphone is in the graph, so callers that ask right after
    /// starting an engine see it. Returns whether it appeared: `false` at once if PipeWire was
    /// never reached, or once `timeout` passes.
    pub fn wait_published(&self, timeout: Duration) -> bool {
        let st = &self.handle.0.status;
        let end = Instant::now() + timeout;
        loop {
            if st.mic_present.load(Acquire) && st.snapshot_ready.load(Acquire) {
                return true;
            }
            if (st.connect_failed.load(Acquire) && !st.ever_connected.load(Acquire))
                || Instant::now() >= end
            {
                return false;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Unpublishes Oto Microphone, stops the loop and joins `oto-pw`, all by `deadline`.
    /// `Err` (wedged) if the thread did not finish in time or a stage was never confirmed
    /// detached: the caller must then keep `engine.lock` until the process exits.
    pub fn shutdown(mut self, deadline: Instant) -> Result<(), String> {
        let inner = self.handle.0.clone();
        let left = deadline.saturating_duration_since(Instant::now());
        let _ = self.handle.call(left, |svc| svc.begin_shutdown());
        inner.status.shutting_down.store(true, Release);
        inner.signal();
        let left = deadline.saturating_duration_since(Instant::now());
        match self.done.recv_timeout(left) {
            Ok(()) => {
                if let Some(t) = self.thread.take() {
                    let _ = t.join();
                }
            }
            Err(_) => {
                // Never join a wedged thread: detach it.
                self.thread.take();
                return Err("the PipeWire thread (oto-pw) did not stop in time".into());
            }
        }
        if inner.status.wedged.load(Acquire) {
            return Err("Oto Microphone's audio callback was never confirmed stopped".into());
        }
        Ok(())
    }

    /// Stops a one-shot service, waiting briefly; never blocks on a wedged thread.
    pub fn stop_quietly(self) {
        let _ = self.shutdown(Instant::now() + Duration::from_millis(500));
    }
}

fn run(inner: Arc<Inner>, efd: EventFd, opts: ServiceOpts, ready: SyncSender<Result<(), String>>) {
    let setup = || -> Result<_, String> {
        let ml = pw::main_loop::MainLoopRc::new(None).map_err(|e| format!("PipeWire: {e}"))?;
        let ctx = pw::context::ContextRc::new(&ml, None).map_err(|e| format!("PipeWire: {e}"))?;
        Ok((ml, ctx))
    };
    let (mainloop, context) = match setup() {
        Ok(v) => v,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let svc = Rc::new(RefCell::new(Svc {
        conn: None,
        dead: None,
        context,
        mainloop: mainloop.clone(),
        inner: inner.clone(),
        conns: 0,
        source_wake: efd.raw(),
        graph: Graph::default(),
        publish: opts.publish,
        source: None,
        capture: None,
        stage_out: false,
        engine: opts.engine,
        hal: None,
        pending: Vec::new(),
        next_connect: Some(Instant::now()),
        last_physical: None,
        group: link_group(),
        last_clients: false,
        last_mic: false,
        meta_events: 0,
        meta_gen: 0,
    }));
    SVC.with(|s| *s.borrow_mut() = Some(svc.clone()));
    WAKE.with(|w| w.set(efd.raw()));
    let io = mainloop
        .loop_()
        .add_io(efd, pw::spa::support::system::IoFlags::IN, |e| {
            e.drain();
            kick();
        });
    let timer = mainloop.loop_().add_timer(|_| {
        let svc = SVC.with(|s| s.borrow().clone());
        if let Some(svc) = svc
            && let Ok(mut s) = svc.try_borrow_mut()
        {
            s.tick();
            s.pump();
        }
    });
    let _ = timer.update_timer(Some(TICK), Some(TICK));
    // Try to connect before answering, so a one-shot query knows at once if PipeWire is down.
    svc.borrow_mut().tick();
    let _ = ready.send(Ok(()));
    svc.borrow_mut().pump();
    mainloop.run();
    drop(timer);
    drop(io);
    // Tear down on this thread, unless something could still be running in a callback.
    let wedged = inner.status.wedged.load(Acquire);
    SVC.with(|s| s.borrow_mut().take());
    WAKE.with(|w| w.set(-1));
    EVENTS.with(|q| q.borrow_mut().clear());
    match Rc::try_unwrap(svc) {
        Ok(cell) => {
            let s = cell.into_inner();
            if wedged {
                s.leak();
            } else {
                drop(s);
            }
        }
        Err(rc) => std::mem::forget(rc),
    }
    // Fail anything still queued.
    while inner.pop().is_some() {}
}

impl Drop for Svc {
    fn drop(&mut self) {
        self.destroy_capture();
        self.destroy_source();
        self.conn = None;
        self.dead = None;
    }
}

impl Svc {
    /// Abandons everything a wedged data loop might still touch (streams, their callback
    /// data, the context whose data-loop thread cannot be joined).
    fn leak(mut self) {
        if let Some(c) = self.capture.take() {
            c.stream.leak();
        }
        if let Some(s) = self.source.take() {
            s.stream.leak();
            std::mem::forget(s.cmds);
            std::mem::forget(s.drops);
            // A queued or timed-out data-loop invoke may still read it (and its wake fd).
            std::mem::forget(s.quiesce);
        }
        std::mem::forget(self);
    }

    pub fn mic(&self) -> &str {
        MIC_NODE
    }

    pub fn group(&self) -> &str {
        &self.group
    }

    /// Handles queued events, RPCs and satisfied waits until nothing is left.
    fn pump(&mut self) {
        loop {
            let mut progressed = false;
            while let Some(ev) = EVENTS.with(|q| q.borrow_mut().pop_front()) {
                self.handle(ev);
                progressed = true;
            }
            while let Some(rpc) = self.inner.pop() {
                if rpc
                    .state
                    .compare_exchange(QUEUED, RUNNING, AcqRel, Acquire)
                    .is_ok()
                {
                    (rpc.job)(self);
                }
                progressed = true;
            }
            progressed |= self.poll_pending();
            if !progressed {
                break;
            }
        }
        self.publish_status();
    }

    fn tick(&mut self) {
        self.drain_drops();
        // Oto Microphone's stream failed on its own (not a disconnect): build a new one.
        if !self.stage_out
            && self.conn.is_some()
            && self.source.as_ref().is_some_and(|s| {
                s.stream.main.state.load(Acquire) == pw_sys::pw_stream_state_PW_STREAM_STATE_ERROR
            })
        {
            self.destroy_source();
            self.ensure_source();
        }
        if self.conn.is_none()
            && !self.inner.status.shutting_down.load(Acquire)
            && self.next_connect.is_some_and(|t| Instant::now() >= t)
        {
            self.try_connect();
        }
        if self.inner.status.shutting_down.load(Acquire) && self.pending.is_empty() {
            self.mainloop.quit();
        }
    }

    fn try_connect(&mut self) {
        // After a disconnect, old streams go only once no callback can hold a stage.
        if self.stage_out || self.capture.is_some() {
            self.next_connect = Some(Instant::now() + RECONNECT);
            return;
        }
        self.destroy_source();
        self.dead = None;
        self.next_connect = None;
        match self.connect() {
            Ok(()) => {}
            Err(_) => {
                self.inner.status.connect_failed.store(true, Release);
                if !self.inner.status.one_shot.load(Acquire) {
                    self.next_connect = Some(Instant::now() + RECONNECT * 2);
                }
            }
        }
    }

    fn connect(&mut self) -> Result<(), String> {
        let core = self
            .context
            .connect_rc(None)
            .map_err(|_| "PipeWire is not running".to_string())?;
        self.conns += 1;
        let conn_id = self.conns;
        let core_l = core
            .add_listener_local()
            .info(|info| push(Ev::CoreInfo(info.version().to_owned())))
            .done(|id, seq| {
                if id == pw_sys::PW_ID_CORE {
                    push(Ev::Done(seq.seq()))
                }
            })
            .error(|id, _seq, res, msg| {
                push(Ev::CoreError {
                    id,
                    res,
                    msg: msg.to_owned(),
                })
            })
            .register();
        let registry = core.get_registry_rc().map_err(|e| e.to_string())?;
        let reg_l = registry
            .add_listener_local()
            .global(|g| {
                if matches!(
                    g.type_,
                    ObjectType::Node | ObjectType::Port | ObjectType::Link | ObjectType::Metadata
                ) {
                    push(Ev::Global {
                        id: g.id,
                        kind: g.type_.clone(),
                        props: dict(g.props),
                    });
                }
            })
            .global_remove(|id| push(Ev::GlobalRemove(id)))
            .register();
        let seq = core.sync(0).map_err(|e| e.to_string())?.seq();
        self.graph = Graph::default();
        self.meta_gen += 1;
        self.conn = Some(Conn {
            id: conn_id,
            core,
            registry,
            _core_l: core_l,
            _reg_l: reg_l,
            nodes: BTreeMap::new(),
            links: BTreeMap::new(),
            meta: None,
            proxies: BTreeMap::new(),
            phase_a: Some(seq),
            resync: None,
            last_done: 0,
        });
        let st = &self.inner.status;
        st.connected.store(true, Release);
        st.ever_connected.store(true, Release);
        st.connect_failed.store(false, Release);
        st.snapshot_ready.store(false, Release);
        Ok(())
    }

    /// Marks the snapshot stale and asks for a fresh post-bind sync.
    fn resync(&mut self) {
        let Some(c) = &mut self.conn else { return };
        if c.phase_a.is_some() {
            return; // Phase A still running: phase B follows it anyway.
        }
        self.inner.status.snapshot_ready.store(false, Release);
        if let Ok(s) = c.core.sync(0) {
            c.resync = Some(s.seq());
        }
    }

    fn handle(&mut self, ev: Ev) {
        match ev {
            Ev::Global { id, kind, props } => self.on_global(id, kind, props),
            Ev::GlobalRemove(id) => self.on_remove(id),
            Ev::NodeInfo { id, props } => {
                if let Some(n) = self.graph.nodes.get_mut(&id) {
                    n.props.extend(props);
                    n.info = true;
                }
                self.retry_snapshot();
                self.graph_changed();
            }
            Ev::LinkInfo { id, state } => {
                if let Some(l) = self.graph.links.get_mut(&id) {
                    l.state = state;
                    l.info = true;
                }
                self.retry_snapshot();
                self.graph_changed();
            }
            Ev::MetaProp {
                meta_gen,
                subject,
                key,
                value,
            } => self.on_meta(meta_gen, subject, key, value),
            Ev::CoreInfo(v) => {
                let ok = version_at_least_1(&v);
                if let Ok(mut g) = self.inner.server_version.lock() {
                    *g = Some(v);
                }
                self.inner.status.server_ok.store(ok, Release);
            }
            Ev::Done(seq) => self.on_done(seq),
            Ev::CoreError { id, res, msg } => {
                if id == pw_sys::PW_ID_CORE && res == -libc::EPIPE {
                    self.on_disconnect(&msg);
                } else if let Some(g) = self.conn.as_ref().and_then(|c| c.proxies.get(&id)) {
                    // A node, link or metadata proxy failed: the snapshot is not trustworthy.
                    self.graph.broken.insert(*g);
                    self.inner.status.snapshot_ready.store(false, Release);
                } else if self.capture.as_ref().and_then(|c| c.node) == Some(id) {
                    self.capture_failed(format!("microphone stream error: {msg}"));
                }
            }
            Ev::Stream { capture, ev } => self.on_stream(capture, ev),
        }
    }

    fn on_global(&mut self, id: u32, kind: ObjectType, props: BTreeMap<String, String>) {
        let serial = props.get("object.serial").and_then(|s| s.parse().ok());
        let Some(conn) = &mut self.conn else { return };
        let pnum = |k: &str| props.get(k).and_then(|v| v.parse::<u32>().ok());
        match kind {
            ObjectType::Node => {
                let node = NodeG {
                    id,
                    serial,
                    props: props.clone(),
                    info: false,
                };
                self.graph.nodes.insert(id, node);
                let obj = global(id, ObjectType::Node);
                if let Ok(n) = conn.registry.bind::<pw::node::Node, _>(&obj) {
                    conn.proxies.insert(n.upcast_ref().id(), id);
                    let l = n
                        .add_listener_local()
                        .info(move |info| {
                            push(Ev::NodeInfo {
                                id,
                                props: dict(info.props()),
                            })
                        })
                        .register();
                    conn.nodes.insert(id, (n, l));
                } else {
                    self.graph.broken.insert(id);
                }
                self.resync();
            }
            ObjectType::Port => {
                if let Some(node) = pnum("node.id") {
                    let input = props.get("port.direction").map(String::as_str) == Some("in");
                    self.graph.ports.insert(id, PortG { id, node, input });
                    self.graph_changed();
                }
            }
            ObjectType::Link => {
                let (Some(out_node), Some(out_port), Some(in_node), Some(in_port)) = (
                    pnum("link.output.node"),
                    pnum("link.output.port"),
                    pnum("link.input.node"),
                    pnum("link.input.port"),
                ) else {
                    return;
                };
                self.graph.links.insert(
                    id,
                    LinkG {
                        id,
                        out_node,
                        out_port,
                        in_node,
                        in_port,
                        state: LinkSt::Unknown,
                        info: false,
                    },
                );
                let obj = global(id, ObjectType::Link);
                if let Ok(l) = conn.registry.bind::<pw::link::Link, _>(&obj) {
                    conn.proxies.insert(l.upcast_ref().id(), id);
                    let li = l
                        .add_listener_local()
                        .info(move |info| {
                            push(Ev::LinkInfo {
                                id,
                                state: link_state(info.state()),
                            })
                        })
                        .register();
                    conn.links.insert(id, (l, li));
                } else {
                    self.graph.broken.insert(id);
                }
                self.resync();
                self.graph_changed();
            }
            ObjectType::Metadata => {
                if props.get("metadata.name").map(String::as_str) != Some("default") {
                    return;
                }
                let obj = global(id, ObjectType::Metadata);
                // A rebind starts from an empty view: properties are replayed on bind.
                self.graph.configured_source = None;
                self.graph.default_source = None;
                self.meta_gen += 1;
                let meta_gen = self.meta_gen;
                if let Ok(m) = conn.registry.bind::<pw::metadata::Metadata, _>(&obj) {
                    conn.proxies.insert(m.upcast_ref().id(), id);
                    let l = m
                        .add_listener_local()
                        .property(move |subject, key, _type, value| {
                            push(Ev::MetaProp {
                                meta_gen,
                                subject,
                                key: key.map(str::to_owned),
                                value: value.map(str::to_owned),
                            });
                            0
                        })
                        .register();
                    conn.meta = Some((id, m, l));
                } else {
                    // Never mistake an unreadable `default` for an unset one.
                    conn.meta = None;
                    self.graph.broken.insert(id);
                }
                self.resync();
            }
            _ => {}
        }
    }

    fn on_remove(&mut self, id: u32) {
        let mut relevant = false;
        if let Some(c) = &mut self.conn {
            c.nodes.remove(&id);
            c.links.remove(&id);
            c.proxies.retain(|_, g| *g != id);
            if c.meta.as_ref().is_some_and(|(m, _, _)| *m == id) {
                c.meta = None;
                self.meta_gen += 1;
                self.graph.configured_source = None;
                self.graph.default_source = None;
                relevant = true;
                self.notify(HalEvent::DefaultInput);
            }
        }
        if let Some(l) = self.graph.links.remove(&id) {
            let mic = self.graph.node_by_name(MIC_NODE).map(|n| n.id);
            relevant |= Some(l.out_node) == mic;
        }
        if self.graph.nodes.remove(&id).is_some() {
            self.notify(HalEvent::DeviceList);
        }
        self.graph.ports.remove(&id);
        self.graph.broken.remove(&id);
        if relevant {
            self.resync();
        }
        self.retry_snapshot();
        self.graph_changed();
    }

    /// Re-syncs a snapshot that settled incomplete once it may have become complete.
    fn retry_snapshot(&mut self) {
        let Some(c) = &self.conn else { return };
        if c.phase_a.is_none()
            && c.resync.is_none()
            && !self.inner.status.snapshot_ready.load(Acquire)
            && self.graph.complete()
        {
            self.resync();
        }
    }

    fn on_meta(&mut self, meta_gen: u64, subject: u32, key: Option<String>, value: Option<String>) {
        // Queued by a `default` proxy since replaced: its values are not this binding's.
        if meta_gen != self.meta_gen || subject != 0 {
            return;
        }
        self.meta_events += 1;
        match key.as_deref() {
            None => {
                // Cleared all.
                self.graph.configured_source = None;
                self.graph.default_source = None;
            }
            Some(KEY_CONFIGURED_SOURCE) => self.graph.configured_source = value,
            Some(KEY_DEFAULT_SOURCE) => self.graph.default_source = value,
            Some(_) => return,
        }
        if let Some(p) = self.graph.physical_default(MIC_NODE, &self.group) {
            self.last_physical = Some(p);
        }
        self.notify(HalEvent::DefaultInput);
    }

    fn on_done(&mut self, seq: i32) {
        let Some(c) = &mut self.conn else { return };
        c.last_done = c.last_done.max(seq);
        if c.phase_a == Some(seq) {
            // Phase A: every initial global is known and its bind issued. Phase B: one more
            // round trip covers those binds' replies.
            c.phase_a = None;
            if let Ok(s) = c.core.sync(0) {
                c.resync = Some(s.seq());
            }
        } else if c.resync == Some(seq) {
            c.resync = None;
            if !self.graph.complete() {
                // A proxy failed or a node/link has not reported yet: stay unready until it
                // reports ([`Self::retry_snapshot`]) or the global goes.
                return;
            }
            self.inner.status.snapshot_ready.store(true, Release);
            if let Some(p) = self.graph.physical_default(MIC_NODE, &self.group) {
                self.last_physical = Some(p);
            }
            self.ensure_source();
            self.graph_changed();
        }
    }

    fn on_disconnect(&mut self, msg: &str) {
        if self.conn.is_none() {
            return;
        }
        let _ = msg;
        self.inner.invalidate_capture();
        // Keep the dead core until its streams are destroyed (after the control thread has
        // detached the source's stage).
        self.dead = self.conn.take();
        self.graph = Graph::default();
        self.meta_gen += 1;
        let st = &self.inner.status;
        st.connected.store(false, Release);
        st.snapshot_ready.store(false, Release);
        st.clients.store(false, Release);
        st.mic_present.store(false, Release);
        self.next_connect = (!st.one_shot.load(Acquire)).then(|| Instant::now() + RECONNECT);
        // The capture stream died with the connection: let the control thread stop and
        // restart once the connection is back.
        self.notify(HalEvent::StreamDevice);
        self.notify(HalEvent::DeviceList);
    }

    fn on_stream(&mut self, capture: Option<u64>, ev: StreamEvent) {
        match capture {
            None => {
                if let StreamEvent::State { state, .. } = ev
                    && state == pw_sys::pw_stream_state_PW_STREAM_STATE_ERROR
                {
                    // The source died (not by our hand): recreate it on the next tick.
                    self.inner.status.mic_present.store(false, Release);
                }
            }
            Some(generation) => {
                let Some(c) = &mut self.capture else { return };
                if c.generation != generation {
                    return;
                }
                match ev {
                    StreamEvent::State { state, error } => {
                        if c.node.is_none() {
                            c.node = c.stream.node_id();
                        }
                        if state == pw_sys::pw_stream_state_PW_STREAM_STATE_ERROR {
                            self.capture_failed(format!(
                                "microphone stream failed: {}",
                                error.unwrap_or_default()
                            ));
                            return;
                        }
                        self.verify_capture();
                    }
                    StreamEvent::Format(None) => {
                        self.inner.capture.channels.store(0, Release);
                        self.capture_failed(
                            "the microphone's format could not be negotiated as 48 kHz float"
                                .into(),
                        );
                    }
                    StreamEvent::Format(Some(n)) => {
                        c.channels = n;
                        self.inner.capture.channels.store(n, Release);
                        self.verify_capture();
                    }
                }
            }
        }
    }

    /// Something about the graph changed: recompute client activity and peer admission.
    fn graph_changed(&mut self) {
        self.verify_capture();
        self.publish_status();
    }

    fn publish_status(&mut self) {
        let mic = self.graph.node_by_name(MIC_NODE).map(|n| n.id);
        let clients = mic.is_some_and(|m| self.graph.clients_active(m, MIC_NODE, &self.group));
        let st = &self.inner.status;
        st.mic_present.store(mic.is_some(), Release);
        st.clients.store(clients, Release);
        if clients != self.last_clients || mic.is_some() != self.last_mic {
            self.last_clients = clients;
            self.last_mic = mic.is_some();
            self.notify(HalEvent::MicClients);
        }
    }

    fn notify(&self, ev: HalEvent) {
        if let Some(tx) = &self.hal {
            let _ = tx.send(Msg::Hal(ev));
        }
    }

    // -----------------------------------------------------------------------------------------
    // Deferred waits

    pub fn when_ready(&mut self, deadline: Instant, then: Then) {
        self.pending.push(Pending {
            wait: Wait::Snapshot,
            deadline,
            then,
        });
    }

    /// Runs `then(true)` once every request sent so far on this connection was processed.
    pub fn after_sync(&mut self, deadline: Instant, then: Then) {
        let Some(c) = &mut self.conn else {
            then(self, false);
            return;
        };
        match c.core.sync(0) {
            Ok(s) => {
                let seq = s.seq();
                let conn = c.id;
                self.pending.push(Pending {
                    wait: Wait::Sync { conn, seq },
                    deadline,
                    then,
                });
            }
            Err(_) => then(self, false),
        }
    }

    pub fn unready_reason(&self) -> String {
        let st = &self.inner.status;
        if !st.connected.load(Acquire) {
            "PipeWire is not running (or not reachable)".into()
        } else {
            "PipeWire's graph is still changing; try again".into()
        }
    }

    fn poll_pending(&mut self) -> bool {
        if self.pending.is_empty() {
            return false;
        }
        let now = Instant::now();
        let ready = self.inner.status.snapshot_ready.load(Acquire);
        let st = &self.inner.status;
        let failed = self.conn.is_none()
            && ((st.one_shot.load(Acquire) && st.connect_failed.load(Acquire))
                || st.shutting_down.load(Acquire));
        let conn = self.conn.as_ref().map(|c| (c.id, c.last_done));
        let mut due = Vec::new();
        let mut keep = Vec::new();
        for p in std::mem::take(&mut self.pending) {
            let ok = match p.wait {
                Wait::Snapshot => ready,
                Wait::Sync { conn: id, seq } => conn.is_some_and(|(c, d)| c == id && d >= seq),
                Wait::MetaChange(n) => self.meta_events > n,
            };
            let dead = match p.wait {
                Wait::Sync { conn: id, .. } => conn.is_none_or(|(c, _)| c != id),
                Wait::Snapshot => failed,
                Wait::MetaChange(_) => conn.is_none(),
            };
            if ok || dead || now >= p.deadline {
                due.push((p.then, ok));
            } else {
                keep.push(p);
            }
        }
        self.pending = keep;
        let progressed = !due.is_empty();
        for (then, ok) in due {
            then(self, ok);
        }
        progressed
    }

    // -----------------------------------------------------------------------------------------
    // The persistent source

    /// Creates Oto Microphone if it should exist and does not.
    fn ensure_source(&mut self) {
        if !self.publish
            || self.source.is_some()
            || self.inner.status.wedged.load(Acquire)
            || !self.inner.status.snapshot_ready.load(Acquire)
        {
            return;
        }
        let Some(conn) = &self.conn else { return };
        let core = conn.core.as_raw_ptr();
        let (cmd_tx, cmd_rx) = rtrb::RingBuffer::new(rt::RING);
        let (drop_tx, drop_rx) = rtrb::RingBuffer::new(rt::RING);
        let rt_state = Box::new(SourceRt::new(
            self.inner.source.clone(),
            self.engine.clone(),
            cmd_rx,
            drop_tx,
        ));
        let rt_ptr = Box::into_raw(rt_state);
        let quiesce = Box::new(unsafe { rt::SourceQuiesce::new(rt_ptr, self.source_wake) });
        let mut main = MainCtx::new(Arc::new(std::sync::atomic::AtomicU32::new(0)));
        main.notify = Some(Box::new(|ev| push(Ev::Stream { capture: None, ev })));
        let mut p = PropertiesBox::new();
        p.insert("media.class", "Audio/Source");
        p.insert("media.type", "Audio");
        p.insert("media.name", MIC_DESC);
        p.insert("node.name", MIC_NODE);
        p.insert("node.description", MIC_DESC);
        p.insert("node.virtual", "true");
        p.insert("node.group", self.group.as_str());
        p.insert("node.link-group", self.group.as_str());
        p.insert("audio.position", "MONO");
        p.insert("application.name", "Oto");
        p.insert("device.icon-name", "audio-input-microphone");
        let stream = match unsafe {
            RawStream::new(
                core,
                "oto-microphone",
                p,
                rt::on_source_process,
                rt_ptr.cast(),
                main,
            )
        } {
            Ok(s) => s,
            Err(_) => {
                drop(unsafe { Box::from_raw(rt_ptr) });
                return;
            }
        };
        unsafe { (*rt_ptr).stream = stream.ptr };
        let pod = streams::format_pod(Some(1), Some(&[spa_sys::SPA_AUDIO_CHANNEL_MONO]));
        if stream
            .connect(spa_sys::SPA_DIRECTION_OUTPUT, None, streams::FLAGS, &pod)
            .is_err()
        {
            drop(stream);
            drop(unsafe { Box::from_raw(rt_ptr) });
            return;
        }
        self.source = Some(Source {
            stream,
            rt: rt_ptr,
            quiesce,
            cmds: cmd_tx,
            drops: drop_rx,
        });
    }

    /// Destroys Oto Microphone. Only when no stage can be inside its callback.
    fn destroy_source(&mut self) {
        if self.stage_out {
            return;
        }
        if let Some(mut s) = self.source.take() {
            s.stream.destroy();
            drop(s.stream);
            while s.drops.pop().is_ok() {}
            drop(unsafe { Box::from_raw(s.rt) });
        }
    }

    fn drain_drops(&mut self) {
        if let Some(s) = &mut self.source {
            while s.drops.pop().is_ok() {}
        }
    }

    // -----------------------------------------------------------------------------------------
    // Capture

    /// Starts capturing from the source node `input` (by `node.name`) as generation `generation`,
    /// with `out` installed in the source callback for that generation.
    pub fn start(
        &mut self,
        generation: u64,
        input: &str,
        stage: CaptureStage,
        out: Box<OutputStage>,
    ) -> Result<(), String> {
        if self.inner.status.wedged.load(Acquire) {
            return Err(WEDGED.into());
        }
        if !self.inner.status.snapshot_ready.load(Acquire) {
            return Err(self.unready_reason());
        }
        let Some(engine) = self.engine.clone() else {
            return Err("no engine".into());
        };
        self.destroy_capture();
        let Some(node) = self
            .graph
            .sources(MIC_NODE, &self.group)
            .into_iter()
            .find(|n| n.name() == Some(input))
            .cloned()
        else {
            return Err(format!("microphone {input} is gone"));
        };
        let Some(serial) = node.serial else {
            return Err(format!("microphone {input} has no serial"));
        };
        let ch = node
            .channels()
            .filter(|c| (1..=rt::MAX_CHANNELS).contains(c))
            .unwrap_or(2);
        let pos = node
            .prop("audio.position")
            .and_then(streams::positions)
            .filter(|p| p.len() == ch as usize);
        if self.source.is_none() {
            return Err("Oto Microphone is not published".into());
        }
        let Some(conn) = &self.conn else {
            return Err(self.unready_reason());
        };
        let core = conn.core.as_raw_ptr();
        // Install the output side first: it plays silence until capture is verified.
        self.drain_drops();
        let src = self.source.as_mut().expect("checked above");
        if src.cmds.slots() < 2 {
            return Err("Oto Microphone's command queue is full".into());
        }
        let cap = &self.inner.capture;
        cap.peer_verified.store(false, Release);
        cap.channels.store(0, Release);
        self.inner
            .source
            .active_capture_gen
            .store(generation, Release);
        self.inner
            .source
            .last_installed_gen
            .fetch_max(generation, AcqRel);
        if src
            .cmds
            .push(SourceCmd::Install {
                generation,
                stage: out,
            })
            .is_err()
        {
            return Err("Oto Microphone's command queue is full".into());
        }
        self.stage_out = true;
        self.inner.source.source_mute.store(false, Release);

        let rt_ptr = Box::into_raw(Box::new(CaptureRt {
            generation,
            stage,
            source: self.inner.source.clone(),
            cap: self.inner.capture.clone(),
            engine,
            stream: std::ptr::null_mut(),
        }));
        let mut main = MainCtx::new(Arc::new(std::sync::atomic::AtomicU32::new(0)));
        main.notify = Some(Box::new(move |ev| {
            push(Ev::Stream {
                capture: Some(generation),
                ev,
            })
        }));
        let mut p = PropertiesBox::new();
        p.insert("media.type", "Audio");
        p.insert("media.category", "Capture");
        p.insert("node.name", "oto_capture");
        p.insert("node.description", "Oto (microphone input)");
        p.insert("application.name", "Oto");
        p.insert("target.object", serial.to_string());
        p.insert("node.dont-fallback", "true");
        p.insert("node.dont-reconnect", "true");
        p.insert("node.dont-move", "true");
        p.insert("node.group", self.group.as_str());
        p.insert("node.link-group", self.group.as_str());
        p.insert("node.latency", NODE_LATENCY);
        p.insert("stream.dont-remix", "true");
        let stream = match unsafe {
            RawStream::new(
                core,
                "oto-capture",
                p,
                rt::on_capture_process,
                rt_ptr.cast(),
                main,
            )
        } {
            Ok(s) => s,
            Err(e) => {
                drop(unsafe { Box::from_raw(rt_ptr) });
                return Err(e);
            }
        };
        unsafe { (*rt_ptr).stream = stream.ptr };
        let flags = streams::FLAGS | pw_sys::pw_stream_flags_PW_STREAM_FLAG_DONT_RECONNECT;
        if let Err(e) = stream.connect(
            spa_sys::SPA_DIRECTION_INPUT,
            None,
            flags,
            &streams::format_pod(Some(ch), pos.as_deref()),
        ) {
            drop(stream);
            drop(unsafe { Box::from_raw(rt_ptr) });
            return Err(e);
        }
        self.capture = Some(Capture {
            generation,
            stream,
            rt: rt_ptr,
            serial,
            channels: ch,
            node: None,
            verified_once: false,
        });
        Ok(())
    }

    /// Re-checks the capture stream's links against the pinned mic.
    fn verify_capture(&mut self) {
        let Some(c) = &mut self.capture else { return };
        if c.node.is_none() {
            c.node = c.stream.node_id();
        }
        let Some(node) = c.node else { return };
        let negotiated = self.inner.capture.channels.load(Acquire);
        let channels = if negotiated == 0 {
            c.channels
        } else {
            negotiated
        };
        let verdict = self
            .graph
            .verify_peer(node, c.serial, channels, &self.group);
        debug(|| {
            format!(
                "capture node {node} serial {} ch {channels} (negotiated {negotiated}): {verdict:?}",
                c.serial
            )
        });
        match verdict {
            Verdict::Verified => {
                c.verified_once = true;
                if negotiated != 0 {
                    self.inner.capture.peer_verified.store(true, Release);
                }
            }
            Verdict::Pending if !c.verified_once => {}
            Verdict::Pending => {
                self.capture_failed("the microphone was unlinked from Oto".into());
            }
            Verdict::Rejected(why) => {
                self.capture_failed(format!("microphone link rejected: {why}"));
            }
        }
    }

    /// Fail closed: nothing from this capture plays again; the control thread restarts.
    fn capture_failed(&mut self, why: String) {
        if self.capture.is_none() {
            return;
        }
        debug(|| format!("capture failed: {why}"));
        let generation = self.capture.as_ref().map(|c| c.generation);
        if self.inner.source.active_capture_gen.load(Acquire) == generation.unwrap_or(0) {
            self.inner.invalidate_capture();
        }
        self.notify(HalEvent::StreamDevice);
    }

    /// Destroys the capture stream (blocks until its callback cannot run) and frees its data.
    pub fn destroy_capture(&mut self) {
        if let Some(mut c) = self.capture.take() {
            c.stream.destroy();
            drop(c.stream);
            drop(unsafe { Box::from_raw(c.rt) });
        }
        self.inner.capture.peer_verified.store(false, Release);
    }

    /// Sends `Uninstall { generation }` to the source callback.
    pub fn uninstall(&mut self, generation: u64) -> Result<(), String> {
        self.inner.source.source_mute.store(true, Release);
        let Some(s) = &mut self.source else {
            // No source: nothing can hold a stage.
            self.stage_out = false;
            return Ok(());
        };
        s.cmds
            .push(SourceCmd::Uninstall { generation })
            .map_err(|_| "Oto Microphone's command queue is full".to_string())
    }

    /// The source applied the uninstall (or a verified quiesce detached its stage).
    pub fn confirm_detached(&mut self) {
        self.stage_out = false;
        self.drain_drops();
    }

    /// Queues a non-blocking quiesce on the source's data loop.
    pub fn quiesce(&mut self) -> Result<(), String> {
        let Some(s) = &self.source else {
            return Ok(());
        };
        let l = unsafe { ffi::data_loop(s.stream.ptr, self.context.as_raw_ptr()) };
        unsafe {
            ffi::invoke_nonblocking(
                l,
                rt::quiesce_source,
                (&*s.quiesce as *const rt::SourceQuiesce).cast_mut().cast(),
            )
        }
    }

    /// The data loop never confirmed: keep everything it may touch forever.
    pub fn mark_wedged(&mut self) {
        self.inner.status.wedged.store(true, Release);
    }

    fn begin_shutdown(&mut self) {
        self.inner.status.shutting_down.store(true, Release);
        if self.inner.status.wedged.load(Acquire) {
            // Streams that may still run must keep their core: never free either.
            std::mem::forget(self.conn.take());
            std::mem::forget(self.dead.take());
        } else {
            self.destroy_capture();
            self.destroy_source();
            self.conn = None;
            self.dead = None;
        }
        self.mainloop.quit();
    }

    // -----------------------------------------------------------------------------------------
    // Metadata

    /// Sets (or clears) `default.configured.audio.source`, then confirms it by a `core.sync`
    /// round trip. Answers `Ok` only when the observed value matches.
    pub fn set_configured(
        &mut self,
        v: RestoreValue,
        deadline: Instant,
        tx: SyncSender<Result<(), String>>,
    ) {
        let Some(c) = &self.conn else {
            let _ = tx.send(Err("PipeWire is not running".into()));
            return;
        };
        let Some((_, meta, _)) = &c.meta else {
            let _ = tx.send(Err(
                "PipeWire has no default metadata (is WirePlumber running?)".into(),
            ));
            return;
        };
        debug(|| format!("set {KEY_CONFIGURED_SOURCE} = {:?}", v.to_json()));
        match v.to_json() {
            Some(j) => {
                meta.set_property(0, KEY_CONFIGURED_SOURCE, Some("Spa:String:JSON"), Some(&j))
            }
            None => meta.set_property(0, KEY_CONFIGURED_SOURCE, None, None),
        }
        self.confirm_configured(v, deadline, tx);
    }

    /// The `default` metadata lives in WirePlumber: a `core.sync` with the server only proves
    /// the request was forwarded. So: sync, compare; if it does not match yet, wait for the next
    /// property event and repeat, until it matches or the deadline passes (indeterminate). An
    /// absent key that stays absent (clearing an already-unset default) matches at the first
    /// sync, with no event at all.
    fn confirm_configured(
        &mut self,
        v: RestoreValue,
        deadline: Instant,
        tx: SyncSender<Result<(), String>>,
    ) {
        self.after_sync(
            deadline,
            Box::new(move |svc, ok| {
                if !ok {
                    let _ = tx.send(Err(crate::state::indeterminate(
                        "the default input change was not confirmed",
                    )));
                    return;
                }
                if svc.configured() == v {
                    let _ = tx.send(Ok(()));
                    return;
                }
                let n = svc.meta_events;
                svc.pending.push(Pending {
                    wait: Wait::MetaChange(n),
                    deadline,
                    then: Box::new(move |svc, ok| {
                        if ok {
                            svc.confirm_configured(v, deadline, tx);
                        } else {
                            let seen = svc.configured();
                            let _ = tx.send(Err(crate::state::indeterminate(format!(
                                "the default input is {seen:?} after setting {v:?}"
                            ))));
                        }
                    }),
                });
            }),
        );
    }

    pub fn configured(&self) -> RestoreValue {
        RestoreValue::from_json(self.graph.configured_source.as_deref())
    }
}

pub(crate) const WEDGED: &str =
    "Oto Microphone's audio thread stopped responding; restart Oto to use it again";

fn global(id: u32, kind: ObjectType) -> pw::registry::GlobalObject<PropertiesBox> {
    pw::registry::GlobalObject {
        id,
        permissions: pw::permissions::PermissionFlags::empty(),
        type_: kind,
        version: 0,
        props: None,
    }
}

fn link_state(s: pw::link::LinkState<'_>) -> LinkSt {
    use pw::link::LinkState as S;
    match s {
        S::Error(_) => LinkSt::Error,
        S::Unlinked => LinkSt::Unlinked,
        S::Init => LinkSt::Init,
        S::Negotiating => LinkSt::Negotiating,
        S::Allocating => LinkSt::Allocating,
        S::Paused => LinkSt::Paused,
        S::Active => LinkSt::Active,
    }
}

/// Whether a PipeWire version string (`"1.6.2"`) is at least 1.0.
pub(crate) fn version_at_least_1(v: &str) -> bool {
    v.split('.')
        .next()
        .and_then(|m| m.trim().parse::<u32>().ok())
        .is_some_and(|m| m >= 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert!(version_at_least_1("1.0.5"));
        assert!(version_at_least_1("1.6.2"));
        assert!(!version_at_least_1("0.3.79"));
        assert!(!version_at_least_1(""));
    }

    #[test]
    fn stale_metadata_generation_is_ignored() {
        streams::init();
        let mainloop = pw::main_loop::MainLoopRc::new(None).unwrap();
        let context = pw::context::ContextRc::new(&mainloop, None).unwrap();
        let efd = EventFd::new().unwrap();
        let mut svc = Svc {
            conn: None,
            dead: None,
            context,
            mainloop,
            inner: Arc::new(Inner {
                queue: Mutex::new(VecDeque::new()),
                wake: efd.try_clone().unwrap(),
                status: Status::default(),
                source: Arc::new(SourceShared::default()),
                capture: Arc::new(CaptureShared::default()),
                gens: AtomicU64::new(0),
                server_version: Mutex::new(None),
            }),
            conns: 0,
            source_wake: -1,
            graph: Graph::default(),
            publish: false,
            source: None,
            capture: None,
            stage_out: false,
            engine: None,
            hal: None,
            pending: Vec::new(),
            next_connect: None,
            last_physical: None,
            group: link_group(),
            last_clients: false,
            last_mic: false,
            meta_events: 0,
            meta_gen: 1,
        };
        let src = |v: &str| Some(format!("{{\"name\":\"{v}\"}}"));
        svc.on_meta(1, 0, Some(KEY_DEFAULT_SOURCE.into()), src("old"));
        assert_eq!(svc.graph.default_source, src("old"));
        // Rebind: the replacement starts empty; the old proxy's queued event must not fill it.
        svc.graph.default_source = None;
        svc.meta_gen = 2;
        svc.on_meta(1, 0, Some(KEY_DEFAULT_SOURCE.into()), src("stale"));
        assert_eq!(svc.graph.default_source, None);
        assert_eq!(svc.meta_events, 1, "a stale event confirms no write");
        svc.on_meta(2, 0, Some(KEY_DEFAULT_SOURCE.into()), src("new"));
        assert_eq!(svc.graph.default_source, src("new"));
    }

    #[test]
    fn link_group_is_per_process() {
        assert_eq!(link_group(), format!("oto-loopback-{}", std::process::id()));
    }
}
