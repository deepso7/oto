//! The realtime contract of plan 0001, decision 3, checked on the engine's real capture path:
//! once a stream is running, the audio callbacks never touch the heap.
//!
//! All Oto-1 models run inline: `CaptureStage::process` (resampling, chain, bypass, strength
//! and voice preset changes through `Shared`) and `OutputStage::render` allocate nothing from
//! the second callback on. The first callback is the one documented exception: it primes the
//! model on the audio thread.
//!
//! A counting global allocator counts only on the thread that opted in (the "audio thread"
//! here), so the test harness does not count. Set `OTO_ALLOC_TRACE=N` to print a backtrace for
//! each of the first N counted heap calls.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use oto_engine::dsp::{Chain, Model, signal};
use oto_engine::pipeline::{
    CaptureStage, OutputStage, RING_CAPACITY, STOP_FADE_REQUESTED, Shared, target_fill,
};
use oto_engine::{Levels, Probe, Stimulus, VoicePreset};
use rtrb::RingBuffer;

struct Counting;

static CALLS: AtomicUsize = AtomicUsize::new(0);
static BYTES: AtomicUsize = AtomicUsize::new(0);
static TRACE_LEFT: AtomicUsize = AtomicUsize::new(0);
thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

fn note(bytes: usize) {
    if !COUNTING.with(Cell::get) {
        return;
    }
    CALLS.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(bytes, Ordering::Relaxed);
    if TRACE_LEFT
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
        .is_ok()
    {
        COUNTING.with(|c| c.set(false));
        eprintln!(
            "--- heap call ({bytes} bytes)\n{}",
            std::backtrace::Backtrace::force_capture()
        );
        COUNTING.with(|c| c.set(true));
    }
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note(0);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The counters are global, so tests that count take turns.
static SERIAL: Mutex<()> = Mutex::new(());

/// Heap calls (allocations, reallocations and frees) and bytes requested on this thread by `f`.
fn count<R>(f: impl FnOnce() -> R) -> (usize, usize, R) {
    let trace = std::env::var("OTO_ALLOC_TRACE")
        .ok()
        .map_or(0, |v| v.parse().unwrap_or(1));
    TRACE_LEFT.store(trace, Ordering::Relaxed);
    CALLS.store(0, Ordering::Relaxed);
    BYTES.store(0, Ordering::Relaxed);
    COUNTING.with(|c| c.set(true));
    let r = f();
    COUNTING.with(|c| c.set(false));
    (
        CALLS.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
        r,
    )
}

/// One mic and one sink, wired like the macOS backend (minus the devices).
struct Path {
    shared: Arc<Shared>,
    cap: CaptureStage,
    out: OutputStage,
    block: usize,
    audio: Vec<f32>,
    at: usize,
    sink: Vec<f32>,
    rate: f64,
    /// 48 kHz frames captured but not yet rendered by the sink.
    owed: f64,
}

impl Path {
    fn new(rate: f64, block: usize, chain: Chain) -> Self {
        Self::with_probe(rate, block, chain, None)
    }

    fn with_probe(rate: f64, block: usize, chain: Chain, probe: Option<Arc<Probe>>) -> Self {
        let shared = Arc::new(Shared::new(Arc::new(Levels::default()), probe));
        let (prod, cons) = RingBuffer::new(RING_CAPACITY);
        let cap = CaptureStage::new(rate, chain, prod, shared.clone()).unwrap();
        let target = target_fill(block, rate, 128, 48_000.0);
        let out = OutputStage::new(cons, 48_000.0, target, shared.clone()).unwrap();
        // Noisy speech with a stretch of digital silence (the chain's skip path).
        let mut audio = signal::noisy_speech(rate as usize * 2, 1);
        audio.extend(std::iter::repeat_n(0.0, rate as usize / 2));
        audio.extend(signal::noisy_speech(rate as usize, 2));
        Self {
            shared,
            cap,
            out,
            block,
            audio,
            at: 0,
            sink: vec![0.0; 128],
            rate,
            owed: 0.0,
        }
    }

    /// One capture callback and the sink callbacks that fall in its period.
    fn callback(&mut self, i: usize) {
        let s = &self.shared;
        // The setters the control thread uses, at arbitrary callbacks.
        let preset = |p: VoicePreset| s.voice_preset.store(p.to_u8(), Relaxed);
        match i % 50 {
            5 => preset(VoicePreset::Broadcast),
            15 => preset(VoicePreset::Natural),
            38 => preset(VoicePreset::Warm),
            48 => preset(VoicePreset::Off),
            10 => s.denoise.store(false, Relaxed),
            20 => s.denoise.store(true, Relaxed),
            25 => s.max_atten_bits.store(12f32.to_bits(), Relaxed),
            30 => s.max_atten_bits.store(f32::INFINITY.to_bits(), Relaxed),
            35 => s.max_atten_bits.store(24f32.to_bits(), Relaxed),
            // Voice Isolation's preload mute, on and off.
            40 => s.mute_output.store(true, Relaxed),
            45 => s.mute_output.store(false, Relaxed),
            // Live monitoring's Cleaned -> Original -> Cleaned toggle (triggers chain.reset()).
            12 => s.raw_monitor.store(true, Relaxed),
            18 => s.raw_monitor.store(false, Relaxed),
            _ => {}
        }
        let n = self.block;
        for x in &mut self.cap.mono_mut()[..n] {
            *x = self.audio[self.at];
            self.at = (self.at + 1) % self.audio.len();
        }
        // A nonzero capture time, so a probe stamps its bursts.
        self.cap.process(n, 1_000_000 + i as u64 * 1_000_000);
        // The sink consumes at 48 kHz what the mic delivered at its rate.
        self.owed += n as f64 * 48_000.0 / self.rate;
        while self.owed >= 128.0 {
            self.out.render(&mut self.sink);
            self.owed -= 128.0;
        }
    }
}

/// Oto-1 Clean runs inline in the capture callback: zero heap calls per frame.
#[test]
fn oto1_clean_runs_inline_and_never_allocates() {
    inline_path_never_allocates(Model::Oto1Clean);
}

/// Oto-1 Isolate (Voice Isolation, fail-closed) runs inline too: zero heap calls per frame.
#[test]
fn oto1_isolate_runs_inline_and_never_allocates() {
    assert!(
        Chain::with_model(Model::Oto1Isolate)
            .unwrap()
            .is_fail_closed()
    );
    inline_path_never_allocates(Model::Oto1Isolate);
}

/// Oto-1 Lite Clean and Isolate run inline with zero heap calls per frame.
#[test]
fn oto1_lite_runs_inline_and_never_allocates() {
    inline_path_never_allocates(Model::Oto1LiteClean);
    assert!(
        Chain::with_model(Model::Oto1LiteIsolate)
            .unwrap()
            .is_fail_closed()
    );
    inline_path_never_allocates(Model::Oto1LiteIsolate);
}

fn inline_path_never_allocates(model: Model) {
    let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for (rate, block) in [(48_000.0, 256), (44_100.0, 441), (16_000.0, 85)] {
        let chain = Chain::with_model(model).unwrap();
        let mut p = Path::new(rate, block, chain);
        // The first callback primes the model on this thread: the documented exception.
        p.callback(0);
        let (calls, bytes, ()) = count(|| {
            for i in 1..1500 {
                p.callback(i);
            }
            // A stop fade-out on the way out.
            p.shared.stop_fade.store(STOP_FADE_REQUESTED, Relaxed);
            for i in 1500..1510 {
                p.callback(i);
            }
        });
        assert_eq!(
            calls,
            0,
            "{} at {rate} Hz: the capture path made {calls} heap calls ({bytes} bytes)",
            model.name()
        );
        assert_eq!(p.shared.overflows.load(Relaxed), 0, "{rate} Hz");
    }
}

/// `oto latency`'s probe replaces the mic signal inside the capture callback; its bursts are
/// rendered when the stage is built, so injecting them allocates nothing.
#[test]
fn latency_probes_never_allocate_in_the_callback() {
    let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for stimulus in [Stimulus::Tone, Stimulus::Speech] {
        let probe = Arc::new(Probe::with_stimulus(stimulus));
        let chain = Chain::with_model(Model::Oto1LiteClean).unwrap();
        let mut p = Path::with_probe(44_100.0, 441, chain, Some(probe.clone()));
        p.callback(0);
        let (calls, bytes, ()) = count(|| {
            for i in 1..500 {
                p.callback(i);
            }
        });
        assert_eq!(
            calls, 0,
            "{stimulus:?}: the probe made {calls} heap calls ({bytes} bytes)"
        );
        // 5 s of capture: one burst per period.
        let want = (5.0 / stimulus.period_s()).floor() as u64;
        let got = probe.injections.load(Relaxed);
        assert!(got >= want && got <= want + 1, "{stimulus:?}: {got} bursts");
    }
}

#[test]
fn the_counter_works() {
    let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (calls, bytes, v) = count(|| vec![1u8; 16]);
    assert!(calls >= 1 && bytes >= 16);
    drop(v);
}

/// The PipeWire backend's realtime callbacks (Linux), driven with fake `pw_buffer`s through the
/// exact code `process` runs: a stereo capture buffer through validation, downmix, `MAX_BLOCK`
/// splitting and the inline chain; the source callback's command handling, generation check
/// and render into a `pw_buffer` (with `size` in frames); then fail-closed invalidation, the
/// uninstall handoff onto the drop ring and the data-loop quiesce. Zero heap calls.
#[cfg(target_os = "linux")]
#[test]
fn pipewire_process_callbacks_never_allocate() {
    use oto_engine::pipewire_rt::fake::{FakeBuf, source};
    use oto_engine::pipewire_rt::{CaptureRt, CaptureShared, SourceCmd, first_sample_ns};
    use std::sync::atomic::Ordering::Release;

    let _turn = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for model in [Model::Oto1Clean, Model::Oto1LiteIsolate] {
        let shared = Arc::new(Shared::new(Arc::new(Levels::default()), None));
        let (prod, cons) = RingBuffer::new(RING_CAPACITY);
        let stage = CaptureStage::new(
            48_000.0,
            Chain::with_model(model).unwrap(),
            prod,
            shared.clone(),
        )
        .unwrap();
        let out = OutputStage::new(cons, 48_000.0, 640, shared.clone())
            .unwrap()
            .trim_on_prime();
        let (mut src, mut cmds, mut drops, sh) = source(Some(shared.clone()));
        let cap_sh = Arc::new(CaptureShared::default());
        cap_sh.channels.store(2, Release);
        cap_sh.peer_verified.store(true, Release);
        let mut cap = CaptureRt {
            generation: 1,
            stage,
            source: sh.clone(),
            cap: cap_sh.clone(),
            engine: shared.clone(),
            stream: std::ptr::null_mut(),
        };
        sh.active_capture_gen.store(1, Release);
        assert!(
            cmds.push(SourceCmd::Install {
                generation: 1,
                stage: Box::new(out)
            })
            .is_ok()
        );
        let speech = signal::noisy_speech(48_000 * 2, 3);
        let mut inb = FakeBuf::new(4096 * 2 * 2 + 512);
        let mut outb = FakeBuf::new(4096);
        outb.pw.requested = 512;
        let mut at = 0;
        let mut feed = |b: &mut FakeBuf, frames: usize| {
            for f in 0..frames {
                let x = speech[at];
                at = (at + 1) % speech.len();
                b.mem[2 * f] = x;
                b.mem[2 * f + 1] = -x;
            }
            b.set_chunk(frames, 2);
        };
        // The first capture callback primes the model: the documented exception.
        feed(&mut inb, 512);
        unsafe { cap.consume(inb.ptr(), 1) }.unwrap();
        unsafe { src.process(outb.ptr(), 0) };
        let mut t: oto_engine::pipewire_rt::PwTime = unsafe { std::mem::zeroed() };
        t.now = 1_000_000_000;
        t.rate.num = 1;
        t.rate.denom = 48_000;
        let (calls, bytes, ()) = count(|| {
            for i in 1..1000 {
                // Every 100th buffer is oversized and split into MAX_BLOCK chunks.
                let frames = if i % 100 == 0 { 4096 * 2 + 256 } else { 512 };
                feed(&mut inb, frames);
                t.delay = i % 7;
                let first = first_sample_ns(&t, 48_000);
                unsafe { cap.consume(inb.ptr(), first) }.unwrap();
                unsafe { src.process(outb.ptr(), 0) };
                assert_eq!(outb.pw.size, 512);
            }
            // A stop fade-out, then invalidation (retired generation): silence from then on.
            shared.stop_fade.store(STOP_FADE_REQUESTED, Relaxed);
            unsafe { src.process(outb.ptr(), 0) };
            sh.active_capture_gen.store(2, Release);
            feed(&mut inb, 512);
            assert!(unsafe { cap.consume(inb.ptr(), 0) }.is_err());
            unsafe { src.process(outb.ptr(), 0) };
            assert!(outb.samples(512).iter().all(|s| *s == 0.0));
            // Uninstall hands the stage back on the drop ring (freed later, off this thread).
            assert!(cmds.push(SourceCmd::Uninstall { generation: 2 }).is_ok());
            unsafe { src.process(outb.ptr(), 0) };
            assert!(!src.has_stage());
        });
        assert_eq!(
            calls,
            0,
            "{}: the PipeWire callbacks made {calls} heap calls ({bytes} bytes)",
            model.name()
        );
        assert_eq!(shared.overflows.load(Relaxed), 0);
        assert_eq!(sh.ack_invalidated_gen.load(Relaxed), 1);
        assert!(drops.pop().is_ok());
    }
}
