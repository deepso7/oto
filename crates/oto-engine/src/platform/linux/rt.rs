//! The realtime side of the PipeWire backend: what runs inside the `process` callbacks of the
//! persistent Oto Microphone source stream and of the on-demand capture stream, plus the
//! non-blocking quiesce invoked on the source's data loop.
//!
//! Nothing here allocates, frees, locks or blocks once a stream runs (checked by
//! `tests/no_alloc.rs`). State crosses threads only through atomics and SPSC rings:
//!
//! - the control thread (via `oto-pw`) hands an [`OutputStage`] to the source callback as
//!   [`SourceCmd::Install`] and takes it back with [`SourceCmd::Uninstall`]; replaced stages
//!   come back on a drop ring and are freed off the realtime thread;
//! - every stage carries the capture generation it was built for. The source renders it only
//!   while that generation is [`SourceShared::active_capture_gen`] and the source is not muted,
//!   so bumping the generation (fail-closed invalidation) silences it from the next callback
//!   on, for good: no frame still buffered in its ring or resampler ever plays.

use std::ffi::c_void;
use std::os::fd::{AsRawFd, BorrowedFd, OwnedFd};
use std::sync::Arc;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64};

use pipewire::spa::sys as spa_sys;
use pipewire::sys as pw_sys;
use rtrb::{Consumer, Producer};

use super::ffi;
use crate::pipeline::{CaptureStage, MAX_BLOCK, OutputStage, Shared, downmix};

/// The graph rate both Oto streams negotiate.
pub const RATE: u32 = 48_000;
/// The most capture channels accepted (a mic is 1 or 2; interfaces have more).
pub const MAX_CHANNELS: u32 = 32;
/// Capacity of the command and drop rings (only a handful of stages are ever in flight).
pub const RING: usize = 16;

/// Source-stream state shared between `oto-pw`, the control thread and the source callback.
#[derive(Default)]
pub struct SourceShared {
    /// Output silence whatever is installed (stop, invalidation, disconnect).
    pub source_mute: AtomicBool,
    /// The only capture generation whose stage may play.
    pub active_capture_gen: AtomicU64,
    /// Highest generation whose command the callback has applied.
    pub last_applied_gen: AtomicU64,
    /// Highest generation ever sent in an `Install` (0: none yet).
    pub last_installed_gen: AtomicU64,
    /// Highest generation a verified data-loop quiesce completed for.
    pub quiesce_done_gen: AtomicU64,
    /// The data-loop invoke ran on a thread that is not the stream's: nothing was touched.
    pub quiesce_unverified: AtomicBool,
    /// Highest invalidated generation the callback has seen (and so silenced).
    pub ack_invalidated_gen: AtomicU64,
    /// Source callbacks run, ever.
    pub cycles: AtomicU64,
}

/// Commands to the source callback.
pub enum SourceCmd {
    Install {
        generation: u64,
        stage: Box<OutputStage>,
    },
    Uninstall {
        generation: u64,
    },
}

/// Owned by the source stream's `process` (and the quiesce invoke, on the same thread).
pub struct SourceRt {
    pub shared: Arc<SourceShared>,
    /// The engine's statistics; `None` for a source without an engine (tests).
    pub engine: Option<Arc<Shared>>,
    pub cmds: Consumer<SourceCmd>,
    pub drops: Producer<Box<OutputStage>>,
    stage: Option<(u64, Box<OutputStage>)>,
    /// `pw_stream` this state belongs to (set once the stream exists).
    pub stream: *mut pw_sys::pw_stream,
    /// Kernel tid of the thread running this stream's `process` (0 until it first runs).
    /// Per stream, so a recreated source never inherits its predecessor's thread.
    tid: Arc<AtomicI32>,
    tid_published: bool,
}

// The raw stream pointer is only used on the stream's own data thread.
unsafe impl Send for SourceRt {}

impl SourceRt {
    pub fn new(
        shared: Arc<SourceShared>,
        engine: Option<Arc<Shared>>,
        cmds: Consumer<SourceCmd>,
        drops: Producer<Box<OutputStage>>,
    ) -> Self {
        Self {
            shared,
            engine,
            cmds,
            drops,
            stage: None,
            stream: std::ptr::null_mut(),
            tid: Arc::new(AtomicI32::new(0)),
            tid_published: false,
        }
    }

    fn retire(&mut self, stage: Box<OutputStage>) {
        if let Err(rtrb::PushError::Full(s)) = self.drops.push(stage) {
            // Never free on the realtime thread; the ring is sized so this cannot happen.
            std::mem::forget(s);
        }
    }

    /// Applies queued commands. RT-safe.
    pub fn apply_commands(&mut self) {
        while let Ok(cmd) = self.cmds.pop() {
            let generation = match cmd {
                SourceCmd::Install { generation, stage } => {
                    if let Some((_, old)) = self.stage.replace((generation, stage)) {
                        self.retire(old);
                    }
                    generation
                }
                SourceCmd::Uninstall { generation } => {
                    if let Some((_, old)) = self.stage.take() {
                        self.retire(old);
                    }
                    generation
                }
            };
            self.shared.last_applied_gen.fetch_max(generation, Release);
        }
    }

    /// Fills `out` (mono, 48 kHz). Renders the installed stage only while its generation is
    /// active and the source is not muted; otherwise silence, acknowledging the invalidation.
    pub fn render(&mut self, out: &mut [f32]) {
        self.apply_commands();
        let active = self.shared.active_capture_gen.load(Acquire);
        let mute = self.shared.source_mute.load(Acquire);
        match &mut self.stage {
            Some((generation, stage)) if *generation == active && !mute => {
                let mut at = 0;
                while at < out.len() {
                    let n = (out.len() - at).min(MAX_BLOCK);
                    stage.render(&mut out[at..at + n]);
                    at += n;
                }
            }
            Some((generation, _)) => {
                out.fill(0.0);
                if *generation != active {
                    self.shared
                        .ack_invalidated_gen
                        .fetch_max(*generation, Release);
                }
            }
            None => out.fill(0.0),
        }
    }

    pub fn has_stage(&self) -> bool {
        self.stage.is_some()
    }

    /// Fills one dequeued source buffer: mono f32 frames, as many as PipeWire `requested`
    /// (bounded by the buffer), with `pw_buffer.size` set in frames.
    ///
    /// # Safety
    /// `b` is a buffer just dequeued from this source stream (or a well-formed fake).
    pub unsafe fn fill_buffer(&mut self, b: *mut pw_sys::pw_buffer) {
        let Some(d) = (unsafe { first_data(b) }) else {
            self.apply_commands();
            return;
        };
        let max_frames = d.maxsize as usize / 4;
        let req = unsafe { (*b).requested } as usize;
        let frames = if req == 0 {
            max_frames
        } else {
            req.min(max_frames)
        };
        let ptr = d.data as *mut f32;
        if !(ptr as usize).is_multiple_of(4) {
            self.apply_commands();
            return;
        }
        let out = unsafe { std::slice::from_raw_parts_mut(ptr, frames) };
        self.render(out);
        unsafe {
            let chunk = d.chunk;
            if !chunk.is_null() {
                (*chunk).offset = 0;
                (*chunk).stride = 4;
                (*chunk).size = (frames * 4) as u32;
                (*chunk).flags = 0;
            }
            (*b).size = frames as u64;
        }
    }

    /// The whole `process` body around one buffer: tid, stats and timing.
    ///
    /// # Safety
    /// As [`Self::fill_buffer`]; `b` may be null (no buffer available).
    pub unsafe fn process(&mut self, b: *mut pw_sys::pw_buffer, t0: u64) {
        if !self.tid_published {
            self.tid.store(ffi::gettid(), Release);
            self.tid_published = true;
        }
        if b.is_null() {
            self.apply_commands();
        } else {
            unsafe { self.fill_buffer(b) };
        }
        self.shared.cycles.fetch_add(1, Relaxed);
        if let Some(e) = &self.engine {
            e.out_cycles.fetch_add(1, Relaxed);
            if self.stage.is_some() {
                let dt = ffi::monotonic_ns().saturating_sub(t0);
                e.busy_ns.fetch_add(dt, Relaxed);
                e.output_times.record(dt);
            }
        }
    }
}

/// The first `spa_data` of a buffer, if the buffer has one with mapped memory.
unsafe fn first_data<'a>(b: *mut pw_sys::pw_buffer) -> Option<&'a mut spa_sys::spa_data> {
    if b.is_null() {
        return None;
    }
    let sb = unsafe { (*b).buffer };
    if sb.is_null() || unsafe { (*sb).n_datas } == 0 || unsafe { (*sb).datas }.is_null() {
        return None;
    }
    let d = unsafe { &mut *(*sb).datas };
    (!d.data.is_null()).then_some(d)
}

/// `process` of the source stream.
///
/// # Safety
/// `data` is the `SourceRt` registered with this stream's realtime listener.
pub unsafe extern "C" fn on_source_process(data: *mut c_void) {
    let rt = unsafe { &mut *(data as *mut SourceRt) };
    let t0 = ffi::monotonic_ns();
    let b = unsafe { pw_sys::pw_stream_dequeue_buffer(rt.stream) };
    unsafe { rt.process(b, t0) };
    if !b.is_null() {
        unsafe { pw_sys::pw_stream_queue_buffer(rt.stream, b) };
    }
}

/// What the quiesce invoke may read before it has proven it runs on the stream's thread: never
/// the [`SourceRt`] itself, which a live `process` may hold exclusively.
pub struct SourceQuiesce {
    tid: Arc<AtomicI32>,
    shared: Arc<SourceShared>,
    rt: *mut SourceRt,
    /// A duplicate of `oto-pw`'s eventfd, written after a quiesce so it re-checks promptly.
    /// Owned here so it stays open as long as this handle, even after `oto-pw` is gone.
    wake_fd: Option<OwnedFd>,
}

impl SourceQuiesce {
    /// # Safety
    /// `rt` is valid, its stream not yet running, and it outlives every invoke of this handle.
    /// `wake_fd` (-1: none) is open now; it is duplicated (close-on-exec), not borrowed.
    pub unsafe fn new(rt: *mut SourceRt, wake_fd: i32) -> Self {
        let r = unsafe { &*rt };
        let wake_fd = (wake_fd >= 0)
            .then(|| {
                unsafe { BorrowedFd::borrow_raw(wake_fd) }
                    .try_clone_to_owned()
                    .ok()
            })
            .flatten();
        Self {
            tid: r.tid.clone(),
            shared: r.shared.clone(),
            rt,
            wake_fd,
        }
    }
}

/// Run on the source's data loop by a non-blocking invoke when the source did not apply an
/// `Uninstall` in time (paused or unclocked). Touches the callback's state only after proving
/// it runs on the very thread that runs `process`.
///
/// # Safety
/// `user_data` is a [`SourceQuiesce`] of a stream whose `process` runs on this loop (or never ran).
pub unsafe extern "C" fn quiesce_source(
    _loop: *mut spa_sys::spa_loop,
    _async: bool,
    _seq: u32,
    _data: *const c_void,
    _size: usize,
    user_data: *mut c_void,
) -> i32 {
    let q = unsafe { &*(user_data as *const SourceQuiesce) };
    let tid = q.tid.load(Acquire);
    if tid > 0 && ffi::gettid() == tid {
        // Proven: `process` runs on this very thread, so it cannot be inside it now.
        let rt = unsafe { &mut *q.rt };
        rt.apply_commands();
        if let Some((_, s)) = rt.stage.take() {
            rt.retire(s);
        }
        let generation = q.shared.last_applied_gen.load(Acquire);
        q.shared.quiesce_done_gen.fetch_max(generation, Release);
    } else {
        q.shared.quiesce_unverified.store(true, Release);
    }
    if let Some(fd) = &q.wake_fd {
        let one: u64 = 1;
        unsafe { libc::write(fd.as_raw_fd(), (&one as *const u64).cast(), 8) };
    }
    0
}

/// Capture-stream state shared with `oto-pw` (which negotiates and verifies it).
#[derive(Default)]
pub struct CaptureShared {
    /// Every input port is linked to exactly the pinned mic ([`super::graph::Verdict`]).
    pub peer_verified: AtomicBool,
    /// Negotiated interleaved channel count; 0 until an acceptable F32LE/48 kHz format.
    pub channels: AtomicU32,
    /// Buffers dropped as malformed (bad stride, size or alignment).
    pub rejected: AtomicU64,
    /// Capture callbacks run.
    pub cycles: AtomicU64,
}

/// Owned by the capture stream's `process`.
pub struct CaptureRt {
    pub generation: u64,
    pub stage: CaptureStage,
    pub source: Arc<SourceShared>,
    pub cap: Arc<CaptureShared>,
    pub engine: Arc<Shared>,
    pub stream: *mut pw_sys::pw_stream,
}

unsafe impl Send for CaptureRt {}

/// Why a capture buffer was not used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// Not admitted (peer unverified, generation retired, format unknown).
    Gated,
    /// Malformed buffer.
    Invalid,
}

impl CaptureRt {
    /// Feeds one dequeued capture buffer through the stage. `first_ns` is the
    /// `CLOCK_MONOTONIC` time of its first frame (0 if unknown).
    ///
    /// # Safety
    /// `b` is a buffer just dequeued from this capture stream (or a well-formed fake).
    pub unsafe fn consume(
        &mut self,
        b: *mut pw_sys::pw_buffer,
        first_ns: u64,
    ) -> Result<usize, Skip> {
        let ch = self.cap.channels.load(Acquire);
        if !self.cap.peer_verified.load(Acquire)
            || self.source.active_capture_gen.load(Acquire) != self.generation
            || self.source.source_mute.load(Acquire)
            || ch == 0
        {
            return Err(Skip::Gated);
        }
        let Some(d) = (unsafe { first_data(b) }) else {
            return Err(Skip::Invalid);
        };
        let (data, frames) = unsafe { validate_chunk(d, ch) }.ok_or(Skip::Invalid)?;
        let ch = ch as usize;
        let mut at = 0;
        while at < frames {
            let n = (frames - at).min(MAX_BLOCK);
            let part = &data[at * ch..(at + n) * ch];
            downmix(std::iter::once((part, ch)), &mut self.stage.mono_mut()[..n]);
            let ns = if first_ns == 0 {
                0
            } else {
                first_ns + at as u64 * 1_000_000_000 / RATE as u64
            };
            self.stage.process(n, ns);
            at += n;
        }
        Ok(frames)
    }
}

/// The interleaved samples and frame count of a capture chunk, if it is well-formed for
/// `channels` F32 channels: offset and size inside the mapping, stride exactly one frame,
/// 4-byte aligned.
///
/// # Safety
/// `d.data` points to `d.maxsize` mapped bytes and `d.chunk` is null or valid.
pub unsafe fn validate_chunk(d: &spa_sys::spa_data, channels: u32) -> Option<(&[f32], usize)> {
    if !(1..=MAX_CHANNELS).contains(&channels) || d.chunk.is_null() || d.data.is_null() {
        return None;
    }
    let c = unsafe { &*d.chunk };
    let stride = channels as usize * 4;
    if c.stride != 0 && c.stride as usize != stride {
        return None;
    }
    let max = d.maxsize as usize;
    let off = if max == 0 { 0 } else { c.offset as usize % max };
    let size = c.size as usize;
    if off.checked_add(size)? > max || !size.is_multiple_of(stride) {
        return None;
    }
    let ptr = unsafe { (d.data as *const u8).add(off) };
    if !(ptr as usize).is_multiple_of(4) {
        return None;
    }
    let frames = size / stride;
    let s = unsafe { std::slice::from_raw_parts(ptr as *const f32, frames * channels as usize) };
    Some((s, frames))
}

/// `process` of the capture stream. Reads the stream time right before dequeuing (dequeuing
/// changes `queued`).
///
/// # Safety
/// `data` is the `CaptureRt` registered with this stream's realtime listener.
pub unsafe extern "C" fn on_capture_process(data: *mut c_void) {
    let rt = unsafe { &mut *(data as *mut CaptureRt) };
    let t0 = ffi::monotonic_ns();
    let first_ns = unsafe { stream_first_ns(rt.stream, RATE) };
    let b = unsafe { pw_sys::pw_stream_dequeue_buffer(rt.stream) };
    if b.is_null() {
        return;
    }
    if unsafe { rt.consume(b, first_ns) } == Err(Skip::Invalid) {
        rt.cap.rejected.fetch_add(1, Relaxed);
    }
    unsafe { pw_sys::pw_stream_queue_buffer(rt.stream, b) };
    rt.cap.cycles.fetch_add(1, Relaxed);
    rt.engine.in_cycles.fetch_add(1, Relaxed);
    let dt = ffi::monotonic_ns().saturating_sub(t0);
    rt.engine.busy_ns.fetch_add(dt, Relaxed);
    rt.engine.capture_times.record(dt);
}

/// Reads `pw_stream_get_time_n` and converts it to the first frame's time. RT-safe.
///
/// # Safety
/// `stream` is a live stream.
pub unsafe fn stream_first_ns(stream: *mut pw_sys::pw_stream, stream_rate: u32) -> u64 {
    let mut t: pw_sys::pw_time = unsafe { std::mem::zeroed() };
    let r = unsafe {
        pw_sys::pw_stream_get_time_n(stream, &mut t, std::mem::size_of::<pw_sys::pw_time>())
    };
    if r < 0 {
        return 0;
    }
    first_sample_ns(&t, stream_rate)
}

/// The `CLOCK_MONOTONIC` time of the first frame of the buffer about to be dequeued from a
/// capture or record stream: `now − delay − (buffered + queued)`, each term converted from
/// its own unit (`delay` in `rate` ticks; `buffered` and `queued` in stream frames). 0 when the
/// stream has no timing yet.
pub fn first_sample_ns(t: &pw_sys::pw_time, stream_rate: u32) -> u64 {
    if t.now <= 0 || t.rate.denom == 0 || stream_rate == 0 {
        return 0;
    }
    let delay_ns = t.delay as i128 * 1_000_000_000 * t.rate.num as i128 / t.rate.denom as i128;
    let buf_ns = (t.buffered as i128 + t.queued as i128) * 1_000_000_000 / stream_rate as i128;
    let first = t.now as i128 - delay_ns - buf_ns;
    if first <= 0 { 0 } else { first as u64 }
}

/// `pw_time`, for [`first_sample_ns`]'s callers outside this crate (tests).
pub type PwTime = pw_sys::pw_time;

/// Test doubles for the realtime paths, shared with `tests/no_alloc.rs`.
#[doc(hidden)]
pub mod fake {
    use super::*;

    /// A fake `pw_buffer` with one data plane of `samples` f32 samples.
    pub struct FakeBuf {
        pub pw: Box<pw_sys::pw_buffer>,
        pub sb: Box<spa_sys::spa_buffer>,
        pub d: Box<spa_sys::spa_data>,
        pub chunk: Box<spa_sys::spa_chunk>,
        pub mem: Vec<f32>,
    }

    impl FakeBuf {
        pub fn new(samples: usize) -> Self {
            let mut mem = vec![0.0f32; samples];
            let mut chunk: Box<spa_sys::spa_chunk> = Box::new(unsafe { std::mem::zeroed() });
            let mut d: Box<spa_sys::spa_data> = Box::new(unsafe { std::mem::zeroed() });
            d.data = mem.as_mut_ptr().cast();
            d.maxsize = (samples * 4) as u32;
            d.chunk = &mut *chunk;
            let mut sb: Box<spa_sys::spa_buffer> = Box::new(unsafe { std::mem::zeroed() });
            sb.n_datas = 1;
            sb.datas = &mut *d;
            let mut pw: Box<pw_sys::pw_buffer> = Box::new(unsafe { std::mem::zeroed() });
            pw.buffer = &mut *sb;
            Self {
                pw,
                sb,
                d,
                chunk,
                mem,
            }
        }
        pub fn ptr(&mut self) -> *mut pw_sys::pw_buffer {
            &mut *self.pw
        }
        /// Marks `frames` frames of `channels` interleaved channels as captured.
        pub fn set_chunk(&mut self, frames: usize, channels: usize) {
            self.chunk.offset = 0;
            self.chunk.size = (frames * channels * 4) as u32;
            self.chunk.stride = (channels * 4) as i32;
        }
        /// The first `n` samples, as last written.
        pub fn samples(&self, n: usize) -> &[f32] {
            &self.mem[..n]
        }
        /// Writes interleaved samples into the plane.
        pub fn write(&mut self, at: usize, v: f32, n: usize) {
            self.mem[at..at + n].fill(v);
        }
    }

    /// A source callback state with its command producer and drop consumer.
    #[allow(clippy::type_complexity)]
    pub fn source(
        engine: Option<Arc<Shared>>,
    ) -> (
        SourceRt,
        Producer<SourceCmd>,
        Consumer<Box<OutputStage>>,
        Arc<SourceShared>,
    ) {
        let sh = Arc::new(SourceShared::default());
        let (ctx, crx) = rtrb::RingBuffer::new(RING);
        let (dtx, drx) = rtrb::RingBuffer::new(RING);
        (SourceRt::new(sh.clone(), engine, crx, dtx), ctx, drx, sh)
    }
}

#[cfg(test)]
mod tests {
    use super::fake::*;
    use super::*;
    use crate::Levels;
    use crate::pipeline::{RING_CAPACITY, target_fill};

    fn engine() -> Arc<Shared> {
        Arc::new(Shared::new(Arc::new(Levels::default()), None))
    }

    fn stages(engine: &Arc<Shared>) -> (CaptureStage, Box<OutputStage>) {
        let (p, c) = rtrb::RingBuffer::new(RING_CAPACITY);
        let mut chain = oto_dsp::Chain::with_model(oto_dsp::Model::Oto1LiteClean).unwrap();
        chain.set_enabled(false);
        let cap = CaptureStage::new(48_000.0, chain, p, engine.clone()).unwrap();
        let out = OutputStage::new(
            c,
            48_000.0,
            target_fill(512, 48e3, 512, 48e3),
            engine.clone(),
        )
        .unwrap();
        (cap, Box::new(out))
    }

    #[test]
    fn time_formula_converts_each_term_in_its_own_unit() {
        let mut t: pw_sys::pw_time = unsafe { std::mem::zeroed() };
        assert_eq!(first_sample_ns(&t, RATE), 0, "no timing yet");
        t.now = 10_000_000_000;
        t.rate.num = 1;
        t.rate.denom = 48_000;
        // 480 ticks of delay at 1/48000 = 10 ms; 240 + 240 frames at 48 kHz = 10 ms.
        t.delay = 480;
        t.buffered = 240;
        t.queued = 240;
        assert_eq!(first_sample_ns(&t, RATE), 10_000_000_000 - 20_000_000);
        // Delay ticks at another graph rate convert with that rate, buffers with the stream's.
        t.rate.denom = 96_000;
        assert_eq!(
            first_sample_ns(&t, RATE),
            10_000_000_000 - 5_000_000 - 10_000_000
        );
        // Negative delay (a filter ahead of the device) adds.
        t.delay = -96;
        t.buffered = 0;
        t.queued = 0;
        assert_eq!(first_sample_ns(&t, RATE), 10_000_000_000 + 1_000_000);
        // Never wraps below zero.
        t.now = 1;
        t.delay = 96_000;
        assert_eq!(first_sample_ns(&t, RATE), 0);
    }

    #[test]
    fn chunk_validation() {
        let mut b = FakeBuf::new(4096 * 2);
        b.set_chunk(100, 2);
        let (s, frames) = unsafe { validate_chunk(&b.d, 2) }.unwrap();
        assert_eq!((s.len(), frames), (200, 100));
        // Wrong stride for the negotiated channels.
        assert!(unsafe { validate_chunk(&b.d, 1) }.is_none());
        // Channel count bounds.
        assert!(unsafe { validate_chunk(&b.d, 0) }.is_none());
        assert!(unsafe { validate_chunk(&b.d, MAX_CHANNELS + 1) }.is_none());
        // Size past the mapping.
        b.chunk.size = b.d.maxsize + 8;
        assert!(unsafe { validate_chunk(&b.d, 2) }.is_none());
        // Size not a whole number of frames.
        b.chunk.size = 12;
        assert!(unsafe { validate_chunk(&b.d, 2) }.is_none());
        // Offset wraps modulo maxsize and must still fit.
        b.chunk.size = 16;
        b.chunk.offset = b.d.maxsize + 8;
        let (_, frames) = unsafe { validate_chunk(&b.d, 2) }.unwrap();
        assert_eq!(frames, 2);
        // Misaligned offset.
        b.chunk.offset = 2;
        assert!(unsafe { validate_chunk(&b.d, 2) }.is_none());
        // Stride 0 (unset) is taken as one frame.
        b.chunk.offset = 0;
        b.chunk.stride = 0;
        assert!(unsafe { validate_chunk(&b.d, 2) }.is_some());
    }

    #[test]
    fn capture_is_gated_and_splits_large_buffers() {
        let e = engine();
        let (cap_stage, _) = stages(&e);
        let src = Arc::new(SourceShared::default());
        let cap = Arc::new(CaptureShared::default());
        let mut rt = CaptureRt {
            generation: 1,
            stage: cap_stage,
            source: src.clone(),
            cap: cap.clone(),
            engine: e.clone(),
            stream: std::ptr::null_mut(),
        };
        let frames = MAX_BLOCK * 2 + 100;
        let mut b = FakeBuf::new(frames * 2);
        b.set_chunk(frames, 2);
        // Not verified yet, no channels, stale generation: gated.
        assert_eq!(unsafe { rt.consume(b.ptr(), 0) }, Err(Skip::Gated));
        cap.channels.store(2, Release);
        cap.peer_verified.store(true, Release);
        assert_eq!(unsafe { rt.consume(b.ptr(), 0) }, Err(Skip::Gated));
        src.active_capture_gen.store(1, Release);
        assert_eq!(unsafe { rt.consume(b.ptr(), 0) }, Ok(frames));
        // Malformed: the stride says mono.
        b.set_chunk(frames, 1);
        assert_eq!(unsafe { rt.consume(b.ptr(), 0) }, Err(Skip::Invalid));
        // Invalidated: retired generation.
        b.set_chunk(frames, 2);
        src.active_capture_gen.store(2, Release);
        assert_eq!(unsafe { rt.consume(b.ptr(), 0) }, Err(Skip::Gated));
        // Muted source.
        src.active_capture_gen.store(1, Release);
        src.source_mute.store(true, Release);
        assert_eq!(unsafe { rt.consume(b.ptr(), 0) }, Err(Skip::Gated));
    }

    #[test]
    fn source_commands_and_generation_retirement() {
        let e = engine();
        let (mut cap, out) = stages(&e);
        let (mut rt, mut tx, mut drops, sh) = source(None);
        let mut b = FakeBuf::new(4096);
        b.pw.requested = 512;
        // Nothing installed: silence, size in frames.
        unsafe { rt.process(b.ptr(), 0) };
        assert_eq!(b.pw.size, 512);
        assert_eq!(b.chunk.size, 512 * 4);
        assert!(b.samples(512).iter().all(|s| *s == 0.0));
        assert!(rt.tid.load(Acquire) > 0);
        // Install generation 1 and feed it a loud tone.
        sh.active_capture_gen.store(1, Release);
        assert!(
            tx.push(SourceCmd::Install {
                generation: 1,
                stage: out
            })
            .is_ok()
        );
        let mut played = false;
        for _ in 0..40 {
            cap.mono_mut()[..512].fill(0.5);
            cap.process(512, 0);
            unsafe { rt.process(b.ptr(), 0) };
            played |= b.samples(512).iter().any(|s| s.abs() > 0.01);
        }
        assert!(played, "the active generation plays");
        assert_eq!(sh.last_applied_gen.load(Acquire), 1);
        // Invalidate: bump the active generation. The very next callback is silent and acks,
        // although the old stage's ring is still full of audio.
        sh.active_capture_gen.store(2, Release);
        for _ in 0..10 {
            cap.mono_mut()[..512].fill(0.5);
            cap.process(512, 0);
            unsafe { rt.process(b.ptr(), 0) };
            assert!(
                b.samples(512).iter().all(|s| *s == 0.0),
                "retired generation plays nothing"
            );
        }
        assert_eq!(sh.ack_invalidated_gen.load(Acquire), 1);
        // Uninstall: the stage comes back on the drop ring, to be freed off the RT thread.
        assert!(tx.push(SourceCmd::Uninstall { generation: 2 }).is_ok());
        unsafe { rt.process(b.ptr(), 0) };
        assert!(!rt.has_stage());
        assert_eq!(sh.last_applied_gen.load(Acquire), 2);
        assert!(drops.pop().is_ok());
    }

    #[test]
    fn quiesce_requires_the_stream_thread() {
        let e = engine();
        let (_, out) = stages(&e);
        let (mut rt, mut tx, mut drops, sh) = source(None);
        assert!(
            tx.push(SourceCmd::Install {
                generation: 1,
                stage: out
            })
            .is_ok()
        );
        assert!(tx.push(SourceCmd::Uninstall { generation: 1 }).is_ok());
        let tid = rt.tid.clone();
        let mut h = unsafe { SourceQuiesce::new(&mut rt, -1) };
        let p = (&mut h as *mut SourceQuiesce).cast();
        let q =
            |p| unsafe { quiesce_source(std::ptr::null_mut(), true, 0, std::ptr::null(), 0, p) };
        // No process ever ran (tid 0): unverified, nothing touched.
        q(p);
        assert!(sh.quiesce_unverified.swap(false, Acquire));
        assert_eq!(sh.quiesce_done_gen.load(Acquire), 0);
        assert!(drops.pop().is_err());
        // Another thread's tid: still refused, and the commands stay queued (untouched).
        tid.store(ffi::gettid() + 1, Release);
        q(p);
        assert!(sh.quiesce_unverified.swap(false, Acquire));
        assert_eq!(sh.last_applied_gen.load(Acquire), 0);
        // This thread runs process: verified, detached and acknowledged.
        tid.store(ffi::gettid(), Release);
        q(p);
        assert!(!sh.quiesce_unverified.load(Acquire));
        assert_eq!(sh.quiesce_done_gen.load(Acquire), 1);
        assert!(drops.pop().is_ok());
        assert!(!rt.has_stage());
    }

    #[test]
    fn quiesce_owns_its_wake_fd() {
        let (mut rt, _tx, _drops, _sh) = source(None);
        let efd = ffi::EventFd::new().unwrap();
        let mut h = unsafe { SourceQuiesce::new(&mut rt, efd.raw()) };
        let own = h.wake_fd.as_ref().map(|f| f.as_raw_fd()).unwrap();
        assert_ne!(own, efd.raw());
        // The original eventfd closes (oto-pw exits); the handle's copy stays valid.
        drop(efd);
        assert_ne!(unsafe { libc::fcntl(own, libc::F_GETFD) }, -1);
        unsafe {
            quiesce_source(
                std::ptr::null_mut(),
                true,
                0,
                std::ptr::null(),
                0,
                (&mut h as *mut SourceQuiesce).cast(),
            )
        };
        let mut n = 0u64;
        let r = unsafe { libc::read(own, (&mut n as *mut u64).cast(), 8) };
        assert_eq!((r, n), (8, 1), "the wake reaches the duplicated eventfd");
    }

    #[test]
    fn recreated_source_starts_with_no_stream_thread() {
        let (mut old, _tx, _drops, sh) = source(None);
        let mut b = FakeBuf::new(4096);
        unsafe { old.process(b.ptr(), 0) };
        assert!(old.tid.load(Acquire) > 0);
        // A new stream on the same shared state (reconnect) must re-prove its thread.
        let (_, crx) = rtrb::RingBuffer::new(RING);
        let (dtx, _) = rtrb::RingBuffer::new(RING);
        let mut fresh = SourceRt::new(sh.clone(), None, crx, dtx);
        assert_eq!(fresh.tid.load(Acquire), 0);
        let mut h = unsafe { SourceQuiesce::new(&mut fresh, -1) };
        unsafe {
            quiesce_source(
                std::ptr::null_mut(),
                true,
                0,
                std::ptr::null(),
                0,
                (&mut h as *mut SourceQuiesce).cast(),
            )
        };
        assert!(sh.quiesce_unverified.load(Acquire));
    }
}
