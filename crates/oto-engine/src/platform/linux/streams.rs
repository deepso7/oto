//! Raw `pw_stream` plumbing shared by the service and the standalone test streams.
//!
//! Every stream gets two listeners: a realtime one with only `process` (its user data is owned
//! by that callback alone) and a main-loop one with only `state_changed` / `param_changed`
//! (touching main-loop state and atomics). PipeWire calls them on different threads, so they
//! must never share a `&mut`.
//!
//! [`Recorder`], [`MonoRecorder`] and [`Player`] (for `oto latency` and "Hear yourself") each
//! run their own short-lived connection on a thread of their own, and never carry the engine's
//! `node.link-group` (WirePlumber would refuse to link a recorder to Oto Microphone).

use std::ffi::{CString, c_void};
use std::sync::Arc;
use std::sync::atomic::Ordering::{Acquire, Release};
use std::sync::atomic::{AtomicI32, AtomicU32};
use std::time::Duration;

use pipewire as pw;
use pipewire::properties::PropertiesBox;
use pipewire::spa;
use pipewire::spa::sys as spa_sys;
use pipewire::sys as pw_sys;

use super::ffi::EventFd;
use super::rt::{self, MAX_CHANNELS, RATE};
use crate::pipeline::{MAX_BLOCK, downmix};

/// Calls `pw_init` once per process.
pub(crate) fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(pw::init);
}

/// `audio.position` names to SPA channel ids (the common ones; anything else is unknown).
fn channel_id(name: &str) -> Option<u32> {
    use spa_sys::*;
    Some(match name.trim() {
        "MONO" => SPA_AUDIO_CHANNEL_MONO,
        "FL" => SPA_AUDIO_CHANNEL_FL,
        "FR" => SPA_AUDIO_CHANNEL_FR,
        "FC" => SPA_AUDIO_CHANNEL_FC,
        "LFE" => SPA_AUDIO_CHANNEL_LFE,
        "SL" => SPA_AUDIO_CHANNEL_SL,
        "SR" => SPA_AUDIO_CHANNEL_SR,
        "FLC" => SPA_AUDIO_CHANNEL_FLC,
        "FRC" => SPA_AUDIO_CHANNEL_FRC,
        "RC" => SPA_AUDIO_CHANNEL_RC,
        "RL" => SPA_AUDIO_CHANNEL_RL,
        "RR" => SPA_AUDIO_CHANNEL_RR,
        n => {
            let aux: u32 = n.strip_prefix("AUX")?.parse().ok()?;
            (aux < 64).then_some(SPA_AUDIO_CHANNEL_AUX0 + aux)?
        }
    })
}

/// Channel ids for an `audio.position` value such as `"FL,FR"` (or `"[ FL FR ]"`), if every
/// name is known.
pub(crate) fn positions(s: &str) -> Option<Vec<u32>> {
    let s = s.trim().trim_start_matches('[').trim_end_matches(']');
    let v: Option<Vec<u32>> = s
        .split([',', ' '])
        .filter(|p| !p.is_empty())
        .map(channel_id)
        .collect();
    v.filter(|v| !v.is_empty())
}

/// An `EnumFormat` pod: F32LE at 48 kHz, with `channels` (and their positions) if given.
pub(crate) fn format_pod(channels: Option<u32>, position: Option<&[u32]>) -> Vec<u8> {
    let mut info = spa::param::audio::AudioInfoRaw::new();
    info.set_format(spa::param::audio::AudioFormat::F32LE);
    info.set_rate(RATE);
    if let Some(n) = channels {
        info.set_channels(n);
        if let Some(p) = position.filter(|p| p.len() == n as usize) {
            let mut pos = [0u32; spa_sys::SPA_AUDIO_MAX_CHANNELS as usize];
            for (d, s) in pos.iter_mut().zip(p) {
                *d = *s;
            }
            info.set_position(pos);
        }
    }
    let obj = spa::pod::Object {
        type_: spa_sys::SPA_TYPE_OBJECT_Format,
        id: spa_sys::SPA_PARAM_EnumFormat,
        properties: info.into(),
    };
    spa::pod::serialize::PodSerializer::serialize(
        std::io::Cursor::new(Vec::new()),
        &spa::pod::Value::Object(obj),
    )
    .map(|(c, _)| c.into_inner())
    .unwrap_or_default()
}

/// The channel count of a negotiated `Format` param, if it is raw F32LE at 48 kHz with
/// `1..=MAX_CHANNELS` channels.
///
/// # Safety
/// `param` is null or a valid pod.
pub(crate) unsafe fn accepted_channels(param: *const spa_sys::spa_pod) -> Option<u32> {
    if param.is_null() {
        return None;
    }
    let pod = unsafe { spa::pod::Pod::from_raw(param) };
    let (mt, mst) = spa::param::format_utils::parse_format(pod).ok()?;
    if mt != spa::param::format::MediaType::Audio || mst != spa::param::format::MediaSubtype::Raw {
        return None;
    }
    let mut info = spa::param::audio::AudioInfoRaw::new();
    info.parse(pod).ok()?;
    (info.format() == spa::param::audio::AudioFormat::F32LE
        && info.rate() == RATE
        && (1..=MAX_CHANNELS).contains(&info.channels()))
    .then_some(info.channels())
}

/// What the main-loop listener reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum StreamEvent {
    State {
        state: i32,
        error: Option<String>,
    },
    /// A `Format` was negotiated: its channel count, or `None` if Oto cannot use it.
    Format(Option<u32>),
}

/// Main-loop listener state. `notify` runs on the main loop thread only.
pub(crate) struct MainCtx {
    /// Negotiated channel count; 0 until an acceptable format.
    pub channels: Arc<AtomicU32>,
    /// Last `pw_stream_state`.
    pub state: Arc<AtomicI32>,
    pub notify: Option<Box<dyn Fn(StreamEvent)>>,
}

impl MainCtx {
    pub fn new(channels: Arc<AtomicU32>) -> Self {
        Self {
            channels,
            state: Arc::new(AtomicI32::new(0)),
            notify: None,
        }
    }
}

unsafe extern "C" fn on_state_changed(
    data: *mut c_void,
    _old: pw_sys::pw_stream_state,
    state: pw_sys::pw_stream_state,
    error: *const std::os::raw::c_char,
) {
    let ctx = unsafe { &*(data as *const MainCtx) };
    ctx.state.store(state, Release);
    if let Some(n) = &ctx.notify {
        let error = (!error.is_null()).then(|| {
            unsafe { std::ffi::CStr::from_ptr(error) }
                .to_string_lossy()
                .into_owned()
        });
        n(StreamEvent::State { state, error });
    }
}

unsafe extern "C" fn on_param_changed(data: *mut c_void, id: u32, param: *const spa_sys::spa_pod) {
    if id != spa_sys::SPA_PARAM_Format {
        return;
    }
    let ctx = unsafe { &*(data as *const MainCtx) };
    let ch = unsafe { accepted_channels(param) };
    ctx.channels.store(ch.unwrap_or(0), Release);
    if let Some(n) = &ctx.notify {
        n(StreamEvent::Format(ch));
    }
}

/// A `pw_stream` with its two listeners. Destroying it (drop) stops both callbacks before the
/// listener data can go; the owner frees that data after.
pub(crate) struct RawStream {
    pub ptr: *mut pw_sys::pw_stream,
    _rt_hook: Box<spa_sys::spa_hook>,
    _main_hook: Box<spa_sys::spa_hook>,
    _rt_events: Box<pw_sys::pw_stream_events>,
    _main_events: Box<pw_sys::pw_stream_events>,
    pub main: Box<MainCtx>,
    destroyed: bool,
}

impl RawStream {
    /// # Safety
    /// `core` is live; `rt_data` stays valid until this stream is destroyed and is used only
    /// by `process`.
    pub unsafe fn new(
        core: *mut pw_sys::pw_core,
        name: &str,
        props: PropertiesBox,
        process: unsafe extern "C" fn(*mut c_void),
        rt_data: *mut c_void,
        main: MainCtx,
    ) -> Result<Self, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let ptr = unsafe { pw_sys::pw_stream_new(core, cname.as_ptr(), props.into_raw()) };
        if ptr.is_null() {
            return Err(format!("cannot create stream {name}"));
        }
        let mut rt_events: Box<pw_sys::pw_stream_events> = Box::new(unsafe { std::mem::zeroed() });
        rt_events.version = pw_sys::PW_VERSION_STREAM_EVENTS;
        rt_events.process = Some(process);
        let mut main_events: Box<pw_sys::pw_stream_events> =
            Box::new(unsafe { std::mem::zeroed() });
        main_events.version = pw_sys::PW_VERSION_STREAM_EVENTS;
        main_events.state_changed = Some(on_state_changed);
        main_events.param_changed = Some(on_param_changed);
        let mut s = Self {
            ptr,
            _rt_hook: Box::new(unsafe { std::mem::zeroed() }),
            _main_hook: Box::new(unsafe { std::mem::zeroed() }),
            _rt_events: rt_events,
            _main_events: main_events,
            main: Box::new(main),
            destroyed: false,
        };
        unsafe {
            pw_sys::pw_stream_add_listener(ptr, &mut *s._rt_hook, &*s._rt_events, rt_data);
            let main_data = (&mut *s.main as *mut MainCtx).cast();
            pw_sys::pw_stream_add_listener(ptr, &mut *s._main_hook, &*s._main_events, main_data);
        }
        Ok(s)
    }

    pub fn connect(
        &self,
        direction: spa_sys::spa_direction,
        target: Option<u32>,
        flags: pw_sys::pw_stream_flags,
        pod: &[u8],
    ) -> Result<(), String> {
        let mut params = [pod.as_ptr() as *const spa_sys::spa_pod];
        let r = unsafe {
            pw_sys::pw_stream_connect(
                self.ptr,
                direction,
                target.unwrap_or(pw_sys::PW_ID_ANY),
                flags,
                params.as_mut_ptr(),
                1,
            )
        };
        if r < 0 {
            Err(format!(
                "cannot connect stream: {}",
                std::io::Error::from_raw_os_error(-r)
            ))
        } else {
            Ok(())
        }
    }

    /// The stream's node id once it exists in the graph.
    pub fn node_id(&self) -> Option<u32> {
        let id = unsafe { pw_sys::pw_stream_get_node_id(self.ptr) };
        (id != pw_sys::PW_ID_ANY).then_some(id)
    }

    /// Destroys the stream: blocks until its realtime callbacks can no longer run.
    pub fn destroy(&mut self) {
        if !self.destroyed {
            self.destroyed = true;
            unsafe { pw_sys::pw_stream_destroy(self.ptr) };
        }
    }

    /// Abandons the stream without destroying it (its data loop is wedged): its memory and
    /// callbacks' data are leaked on purpose so nothing they use is ever freed.
    pub fn leak(mut self) {
        self.destroyed = true;
        std::mem::forget(self);
    }
}

impl Drop for RawStream {
    fn drop(&mut self) {
        self.destroy();
    }
}

pub(crate) const FLAGS: pw_sys::pw_stream_flags = pw_sys::pw_stream_flags_PW_STREAM_FLAG_AUTOCONNECT
    | pw_sys::pw_stream_flags_PW_STREAM_FLAG_MAP_BUFFERS
    | pw_sys::pw_stream_flags_PW_STREAM_FLAG_RT_PROCESS;

// ---------------------------------------------------------------------------------------------
// Standalone streams: Recorder, MonoRecorder, Player.

/// One stream on its own connection and thread, until dropped.
struct Hosted {
    quit: EventFd,
    thread: Option<std::thread::JoinHandle<()>>,
}

/// What a hosted stream's builder returns: the stream and its realtime data (freed after the
/// stream is destroyed).
struct Built {
    stream: RawStream,
    rt: Box<dyn std::any::Any>,
}

impl Hosted {
    fn spawn<F>(name: &str, build: F) -> Result<Self, String>
    where
        F: FnOnce(*mut pw_sys::pw_core) -> Result<Built, String> + Send + 'static,
    {
        init();
        let quit = EventFd::new()?;
        let qfd = quit.try_clone()?;
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                let run = || -> Result<(), String> {
                    let ml = pw::main_loop::MainLoopRc::new(None).map_err(|e| e.to_string())?;
                    let ctx = pw::context::ContextRc::new(&ml, None).map_err(|e| e.to_string())?;
                    let core = ctx
                        .connect_rc(None)
                        .map_err(|_| "PipeWire is not running".to_string())?;
                    let built = build(core.as_raw_ptr())?;
                    let ml2 = ml.clone();
                    let _io =
                        ml.loop_()
                            .add_io(qfd, pw::spa::support::system::IoFlags::IN, move |_| {
                                ml2.quit();
                            });
                    let _ = ready_tx.send(Ok(()));
                    ml.run();
                    let Built { mut stream, rt } = built;
                    stream.destroy();
                    drop(stream);
                    drop(rt);
                    drop(core);
                    Ok(())
                };
                if let Err(e) = run() {
                    let _ = ready_tx.send(Err(e));
                }
            })
            .map_err(|e| format!("cannot spawn {name}: {e}"))?;
        let mut h = Self {
            quit,
            thread: Some(thread),
        };
        match ready_rx.recv_timeout(Duration::from_secs(3)) {
            Ok(Ok(())) => Ok(h),
            Ok(Err(e)) => Err(e),
            Err(_) => {
                // The thread is stuck in PipeWire: ask it to quit (the eventfd keeps the signal
                // for when it reaches its loop) and detach it instead of joining, so this returns
                // at the timeout rather than whenever PipeWire answers.
                h.quit.signal();
                drop(h.thread.take());
                Err(format!("{name}: PipeWire did not answer"))
            }
        }
    }
}

impl Drop for Hosted {
    fn drop(&mut self) {
        self.quit.signal();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn base_props(name: &str, category: &str) -> PropertiesBox {
    let mut p = PropertiesBox::new();
    p.insert("media.type", "Audio");
    p.insert("media.category", category);
    p.insert("node.name", name);
    p.insert("application.name", "Oto");
    p
}

type RecFn = Box<dyn FnMut(&[f32], usize, u64) + Send>;

struct RecCtx {
    f: RecFn,
    stream: *mut pw_sys::pw_stream,
    channels: Arc<AtomicU32>,
}

unsafe extern "C" fn on_record(data: *mut c_void) {
    let ctx = unsafe { &mut *(data as *mut RecCtx) };
    let first_ns = unsafe { rt::stream_first_ns(ctx.stream, RATE) };
    let b = unsafe { pw_sys::pw_stream_dequeue_buffer(ctx.stream) };
    if b.is_null() {
        return;
    }
    let ch = ctx.channels.load(Acquire);
    unsafe {
        let sb = (*b).buffer;
        if !sb.is_null()
            && (*sb).n_datas > 0
            && let Some((s, _)) = rt::validate_chunk(&*(*sb).datas, ch)
        {
            (ctx.f)(s, ch as usize, first_ns);
        }
        pw_sys::pw_stream_queue_buffer(ctx.stream, b);
    }
}

/// Records from a source node (by `node.name`) like any app would. The callback gets each
/// buffer's interleaved samples, its channel count and the `CLOCK_MONOTONIC` time of its first
/// frame (ns, 0 if unknown).
pub struct Recorder {
    _h: Hosted,
}

impl Recorder {
    pub fn start(uid: &str, f: RecFn) -> Result<Self, String> {
        Self::start_with(uid, &[], f)
    }

    /// [`Self::start`] with extra stream properties (tests: level meters, client names).
    pub fn start_with(uid: &str, extra: &[(&str, &str)], f: RecFn) -> Result<Self, String> {
        let uid = uid.to_owned();
        let extra: Vec<(String, String)> = extra
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        let h = Hosted::spawn("oto-recorder", move |core| {
            let channels = Arc::new(AtomicU32::new(0));
            let mut ctx = Box::new(RecCtx {
                f,
                stream: std::ptr::null_mut(),
                channels: channels.clone(),
            });
            let mut p = base_props("oto_latency_recorder", "Capture");
            p.insert("target.object", uid.as_str());
            p.insert("node.dont-reconnect", "true");
            p.insert("node.dont-fallback", "true");
            for (k, v) in &extra {
                p.insert(k.as_str(), v.as_str());
            }
            let data: *mut RecCtx = &mut *ctx;
            let s = unsafe {
                RawStream::new(
                    core,
                    "oto-recorder",
                    p,
                    on_record,
                    data.cast(),
                    MainCtx::new(channels),
                )?
            };
            ctx.stream = s.ptr;
            s.connect(
                spa_sys::SPA_DIRECTION_INPUT,
                None,
                FLAGS,
                &format_pod(None, None),
            )?;
            Ok(Built { stream: s, rt: ctx })
        })?;
        Ok(Self { _h: h })
    }
}

/// Gets each block (≤ `MAX_BLOCK` frames) of a recording, downmixed to mono like live capture.
type MonoFn = Box<dyn FnMut(&[f32]) + Send>;

struct MonoCtx {
    f: MonoFn,
    mono: Box<[f32]>,
    stream: *mut pw_sys::pw_stream,
    channels: Arc<AtomicU32>,
}

unsafe extern "C" fn on_mono_record(data: *mut c_void) {
    let ctx = unsafe { &mut *(data as *mut MonoCtx) };
    let b = unsafe { pw_sys::pw_stream_dequeue_buffer(ctx.stream) };
    if b.is_null() {
        return;
    }
    let ch = ctx.channels.load(Acquire);
    unsafe {
        let sb = (*b).buffer;
        if !sb.is_null()
            && (*sb).n_datas > 0
            && let Some((s, frames)) = rt::validate_chunk(&*(*sb).datas, ch)
        {
            let ch = ch as usize;
            let mut at = 0;
            while at < frames {
                let n = (frames - at).min(MAX_BLOCK);
                let mono = &mut ctx.mono[..n];
                downmix(std::iter::once((&s[at * ch..(at + n) * ch], ch)), mono);
                (ctx.f)(mono);
                at += n;
            }
        }
        pw_sys::pw_stream_queue_buffer(ctx.stream, b);
    }
}

/// Records mono from a physical mic (by `node.name`), downmixing exactly like live capture,
/// until dropped.
pub struct MonoRecorder {
    _h: Hosted,
}

impl MonoRecorder {
    pub fn start(
        uid: &str,
        cancel: &std::sync::atomic::AtomicBool,
        f: MonoFn,
    ) -> Result<Self, String> {
        if cancel.load(Acquire) {
            return Err("cancelled".into());
        }
        let (serial, ch, pos) = super::node_format(uid)?;
        let h = Hosted::spawn("oto-monitor-in", move |core| {
            let channels = Arc::new(AtomicU32::new(0));
            let mut ctx = Box::new(MonoCtx {
                f,
                mono: vec![0.0; MAX_BLOCK].into(),
                stream: std::ptr::null_mut(),
                channels: channels.clone(),
            });
            let mut p = base_props("oto_hear_yourself", "Capture");
            p.insert("target.object", serial.to_string());
            p.insert("node.dont-reconnect", "true");
            p.insert("node.dont-fallback", "true");
            p.insert("node.dont-move", "true");
            let data: *mut MonoCtx = &mut *ctx;
            let s = unsafe {
                RawStream::new(
                    core,
                    "oto-monitor-in",
                    p,
                    on_mono_record,
                    data.cast(),
                    MainCtx::new(channels),
                )?
            };
            ctx.stream = s.ptr;
            s.connect(
                spa_sys::SPA_DIRECTION_INPUT,
                None,
                FLAGS,
                &format_pod(Some(ch), pos.as_deref()),
            )?;
            Ok(Built { stream: s, rt: ctx })
        })?;
        if cancel.load(Acquire) {
            return Err("cancelled".into());
        }
        Ok(Self { _h: h })
    }

    /// PipeWire converts rates for us: a device rate change never reaches this stream.
    pub fn watch_rate(&mut self, _flag: Arc<std::sync::atomic::AtomicBool>) -> Result<(), String> {
        Ok(())
    }
}

/// Fills a mono block at 48 kHz. Runs on the stream's data thread.
type PlayFn = Box<dyn FnMut(&mut [f32]) + Send>;

struct PlayCtx {
    f: PlayFn,
    stream: *mut pw_sys::pw_stream,
}

unsafe extern "C" fn on_play(data: *mut c_void) {
    let ctx = unsafe { &mut *(data as *mut PlayCtx) };
    let b = unsafe { pw_sys::pw_stream_dequeue_buffer(ctx.stream) };
    if b.is_null() {
        return;
    }
    unsafe {
        let sb = (*b).buffer;
        if !sb.is_null() && (*sb).n_datas > 0 {
            let d = &mut *(*sb).datas;
            if !d.data.is_null() && !d.chunk.is_null() {
                let max = d.maxsize as usize / 4;
                let req = (*b).requested as usize;
                let frames = if req == 0 { max } else { req.min(max) };
                let out = std::slice::from_raw_parts_mut(d.data as *mut f32, frames);
                let mut at = 0;
                while at < frames {
                    let n = (frames - at).min(MAX_BLOCK);
                    (ctx.f)(&mut out[at..at + n]);
                    at += n;
                }
                (*d.chunk).offset = 0;
                (*d.chunk).stride = 4;
                (*d.chunk).size = (frames * 4) as u32;
                (*b).size = frames as u64;
            }
        }
        pw_sys::pw_stream_queue_buffer(ctx.stream, b);
    }
}

/// Plays a mono callback on the default output until dropped.
pub struct Player {
    _h: Hosted,
}

impl Player {
    pub fn start<B>(
        _rate_changed: Arc<std::sync::atomic::AtomicBool>,
        build: B,
    ) -> Result<Self, String>
    where
        B: FnOnce(f64, usize) -> Result<PlayFn, String>,
    {
        let f = build(RATE as f64, super::QUANTUM as usize)?;
        let h = Hosted::spawn("oto-monitor-out", move |core| {
            let mut ctx = Box::new(PlayCtx {
                f,
                stream: std::ptr::null_mut(),
            });
            let p = base_props("oto_hear_yourself_playback", "Playback");
            let data: *mut PlayCtx = &mut *ctx;
            let s = unsafe {
                RawStream::new(
                    core,
                    "oto-monitor-out",
                    p,
                    on_play,
                    data.cast(),
                    MainCtx::new(Arc::new(AtomicU32::new(0))),
                )?
            };
            ctx.stream = s.ptr;
            s.connect(
                spa_sys::SPA_DIRECTION_OUTPUT,
                None,
                FLAGS,
                &format_pod(Some(1), Some(&[spa_sys::SPA_AUDIO_CHANNEL_MONO])),
            )?;
            Ok(Built { stream: s, rt: ctx })
        })?;
        Ok(Self { _h: h })
    }
}

/// A fake microphone for tests: an `Audio/Source` node playing one sine per channel.
#[doc(hidden)]
pub struct ToneSource {
    _h: Hosted,
}

struct ToneCtx {
    freqs: Vec<f64>,
    phase: Vec<f64>,
    stream: *mut pw_sys::pw_stream,
}

unsafe extern "C" fn on_tone(data: *mut c_void) {
    let ctx = unsafe { &mut *(data as *mut ToneCtx) };
    let b = unsafe { pw_sys::pw_stream_dequeue_buffer(ctx.stream) };
    if b.is_null() {
        return;
    }
    unsafe {
        let sb = (*b).buffer;
        if !sb.is_null() && (*sb).n_datas > 0 {
            let d = &mut *(*sb).datas;
            let ch = ctx.freqs.len();
            if !d.data.is_null() && !d.chunk.is_null() && ch > 0 {
                let max = d.maxsize as usize / 4 / ch;
                let req = (*b).requested as usize;
                let frames = if req == 0 { max } else { req.min(max) };
                let out = std::slice::from_raw_parts_mut(d.data as *mut f32, frames * ch);
                for f in out.chunks_exact_mut(ch) {
                    for (c, s) in f.iter_mut().enumerate() {
                        *s = (0.3 * ctx.phase[c].sin()) as f32;
                        ctx.phase[c] += std::f64::consts::TAU * ctx.freqs[c] / RATE as f64;
                    }
                }
                (*d.chunk).offset = 0;
                (*d.chunk).stride = (ch * 4) as i32;
                (*d.chunk).size = (frames * ch * 4) as u32;
                (*b).size = frames as u64;
            }
        }
        pw_sys::pw_stream_queue_buffer(ctx.stream, b);
    }
}

impl ToneSource {
    /// A source node `name` with one channel per frequency (`MONO`, or `FL`, `FR`, `FC`, `LFE`):
    /// 1 to 4 channels, so `audio.channels` and `audio.position` always agree.
    pub fn start(name: &str, freqs: &[f64]) -> Result<Self, String> {
        const NAMES: [&str; 4] = ["FL", "FR", "FC", "LFE"];
        if !(1..=NAMES.len()).contains(&freqs.len()) {
            return Err(format!(
                "a tone source needs 1 to {} channels, not {}",
                NAMES.len(),
                freqs.len()
            ));
        }
        let name = name.to_owned();
        let freqs = freqs.to_vec();
        let h = Hosted::spawn("oto-test-mic", move |core| {
            let n = freqs.len();
            let mut ctx = Box::new(ToneCtx {
                phase: vec![0.0; n],
                freqs,
                stream: std::ptr::null_mut(),
            });
            let mut p = PropertiesBox::new();
            p.insert("media.class", "Audio/Source");
            p.insert("node.name", name.as_str());
            p.insert("node.description", name.as_str());
            p.insert("audio.channels", n.to_string());
            let pos = if n == 1 {
                "MONO".to_string()
            } else {
                NAMES[..n].join(",")
            };
            p.insert("audio.position", pos.as_str());
            p.insert("priority.session", "1000");
            let data: *mut ToneCtx = &mut *ctx;
            let s = unsafe {
                RawStream::new(
                    core,
                    "oto-test-mic",
                    p,
                    on_tone,
                    data.cast(),
                    MainCtx::new(Arc::new(AtomicU32::new(0))),
                )?
            };
            ctx.stream = s.ptr;
            let ids = positions(&pos);
            s.connect(
                spa_sys::SPA_DIRECTION_OUTPUT,
                None,
                FLAGS,
                &format_pod(Some(n as u32), ids.as_deref()),
            )?;
            Ok(Built { stream: s, rt: ctx })
        })?;
        Ok(Self { _h: h })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_positions_parse() {
        use spa_sys::*;
        assert_eq!(
            positions("FL,FR"),
            Some(vec![SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR])
        );
        assert_eq!(positions("[ MONO ]"), Some(vec![SPA_AUDIO_CHANNEL_MONO]));
        assert_eq!(
            positions("AUX0,AUX1"),
            Some(vec![SPA_AUDIO_CHANNEL_AUX0, SPA_AUDIO_CHANNEL_AUX0 + 1])
        );
        assert_eq!(positions("FL,WAT"), None);
        assert_eq!(positions(""), None);
    }

    #[test]
    fn format_pods_round_trip() {
        init();
        for (ch, ok) in [
            (Some(2), Some(2)),
            (Some(1), Some(1)),
            (Some(MAX_CHANNELS + 1), None),
        ] {
            let pod = format_pod(ch, None);
            assert!(!pod.is_empty());
            // An EnumFormat with fixed values parses back as a Format would.
            let got = unsafe { accepted_channels(pod.as_ptr().cast()) };
            assert_eq!(got, ok, "{ch:?}");
        }
        assert_eq!(unsafe { accepted_channels(std::ptr::null()) }, None);
    }
}
