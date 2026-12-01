//! Oto-1 for a browser `AudioWorkletProcessor`.
//!
//! A plain `cdylib` for `wasm32-unknown-unknown`: no `wasm-bindgen` (its glue needs
//! `TextDecoder`, which `AudioWorkletGlobalScope` lacks), no imports at all, `panic = "abort"`
//! (from the workspace release profile), and a flat `extern "C"` ABI over one static model:
//!
//! 1. `oto_alloc(len)` → copy the `.otow` bytes there → `oto_init(ptr, len)` → `oto_free(ptr, len)`.
//!    Or `oto_init_random(arch_id, seed)` for the benchmark models. Non-zero return = error;
//!    read `oto_error_ptr()` / `oto_error_len()` (UTF-8).
//! 2. Make `Float32Array` views on `oto_input_ptr()` / `oto_output_ptr()` (512 floats each)
//!    *after* init: init grows memory, processing never does.
//! 3. Per hop: write 512 samples to the input, `oto_process_hop()`, read 512 samples of output.
//! 4. Optional: `oto_set_voice_preset(code)` (0 = Off … 3 = Broadcast, see [`VoicePreset`]) runs
//!    the presence-gated [`VoiceEnhancer`] and a −1 dBFS safety [`Limiter`] on the model output.
//!    Any time, from any state; the preset survives `oto_init*`, `oto_reset` and `oto_unload`.
//!    `Off` (the default) skips both entirely, so the output is the raw model's, bit for bit.
//!
//! The model itself delays by 512 samples; buffering 128-sample quanta into 512-sample hops adds
//! another 512 (1024 total, 21.33 ms), the same as `FrameAdapter` natively.
//!
//! Build: `crates/oto-wasm/build-wasm.sh` (SIMD and scalar binaries into `web/public/demo/wasm/`).

use oto_dsp::filters::Limiter;
use oto_dsp::oto1::{Arch, HOP, Oto1, random_otow};
use oto_dsp::{Denoiser, LIMITER_CEILING_DB, SAMPLE_RATE, VoiceEnhancer, VoicePreset};

/// Release of the post-enhancer safety limiter.
const LIMITER_RELEASE_MS: f32 = 50.0;

/// Voice shaping after the model. Built on first use: neither constructor is `const`, and
/// [`AbiState::new`] must stay `const` for the wasm `static`.
struct Post {
    enhancer: VoiceEnhancer,
    limiter: Limiter,
}

impl Post {
    fn new() -> Self {
        Self {
            enhancer: VoiceEnhancer::new(SAMPLE_RATE as f32),
            limiter: Limiter::new(SAMPLE_RATE as f32, LIMITER_CEILING_DB, LIMITER_RELEASE_MS),
        }
    }

    fn reset(&mut self) {
        self.enhancer.reset();
        self.limiter.reset();
    }
}

/// Self-contained state backing the single-threaded WASM C ABI (and isolated native tests).
pub struct AbiState {
    model: Option<Oto1>,
    /// The requested preset; `post` follows it once built.
    preset: VoicePreset,
    post: Option<Post>,
    input: [f32; HOP],
    output: [f32; HOP],
    error: [u8; 256],
    error_len: usize,
}

impl AbiState {
    pub const fn new() -> Self {
        Self {
            model: None,
            preset: VoicePreset::Off,
            post: None,
            input: [0.0; HOP],
            output: [0.0; HOP],
            error: [0; 256],
            error_len: 0,
        }
    }

    fn set_error(&mut self, msg: &str) {
        let n = msg.len().min(self.error.len());
        self.error[..n].copy_from_slice(&msg.as_bytes()[..n]);
        self.error_len = n;
    }

    fn install(&mut self, r: Result<Oto1, String>) -> i32 {
        match r {
            Ok(m) => {
                self.model = Some(m);
                self.input.fill(0.0);
                self.output.fill(0.0);
                // A new model starts a new stream: clean enhancer state, same preset (no fade).
                if let Some(p) = &mut self.post {
                    p.enhancer.set_preset(self.preset);
                    p.reset();
                }
                self.error_len = 0;
                0
            }
            Err(e) => {
                self.model = None;
                self.set_error(&e);
                1
            }
        }
    }

    pub fn init(&mut self, bytes: &[u8]) -> i32 {
        self.install(Oto1::from_otow(bytes))
    }

    pub fn init_random(&mut self, arch_id: u32, seed: u32) -> i32 {
        match Arch::from_id(arch_id) {
            Some(a) => self.install(Oto1::from_otow(&random_otow(a, seed as u64))),
            None => self.install(Err(format!("unknown arch_id {arch_id}"))),
        }
    }

    pub fn input_ptr(&mut self) -> *mut f32 {
        self.input.as_mut_ptr()
    }

    pub fn output_ptr(&mut self) -> *mut f32 {
        self.output.as_mut_ptr()
    }

    pub fn process_hop(&mut self) -> i32 {
        match &mut self.model {
            Some(m) => {
                oto_dsp::sanitize(&mut self.input);
                m.process_frame(&self.input, &mut self.output);
                // Off (once any fade-out is done) touches nothing: raw model output, bit-exact.
                if let Some(p) = &mut self.post
                    && p.enhancer.is_active()
                {
                    p.enhancer.process(&mut self.output, Some(m.presence()));
                    p.limiter.process(&mut self.output);
                }
                0
            }
            None => {
                self.output.fill(0.0);
                1
            }
        }
    }

    pub fn reset(&mut self) {
        if let Some(m) = &mut self.model {
            m.reset();
        }
        if let Some(p) = &mut self.post {
            p.reset();
        }
        self.output.fill(0.0);
    }

    /// Select the voice preset by [`VoicePreset::to_u8`] code; unknown codes mean `Off`.
    /// Realtime-safe and click-free (the enhancer glides or crossfades); takes effect on the
    /// next hop.
    pub fn set_voice_preset(&mut self, code: u32) {
        let preset = u8::try_from(code).map_or(VoicePreset::Off, VoicePreset::from_u8);
        self.preset = preset;
        if self.post.is_none() {
            if preset == VoicePreset::Off {
                return;
            }
            self.post = Some(Post::new());
        }
        let p = self.post.as_mut().expect("built above");
        if !p.enhancer.is_active() {
            // Coming back from a fully faded Off: the limiter's envelope is stale.
            p.limiter.reset();
        }
        p.enhancer.set_preset(preset);
    }

    /// The current preset's [`VoicePreset::to_u8`] code.
    pub fn voice_preset(&self) -> u32 {
        self.preset.to_u8() as u32
    }

    pub fn unload(&mut self) {
        self.model = None;
    }

    pub fn latency(&self) -> u32 {
        self.model.as_ref().map_or(0, |m| m.latency() as u32)
    }

    pub fn p_target(&self) -> f32 {
        self.model.as_ref().map_or(0.0, |m| m.p_target())
    }

    pub fn params(&self) -> u32 {
        self.model.as_ref().map_or(0, |m| m.params() as u32)
    }

    pub fn macs_per_hop(&self) -> u32 {
        self.model.as_ref().map_or(0, |m| m.macs_per_frame() as u32)
    }

    pub fn is_isolating(&self) -> u32 {
        self.model.as_ref().is_some_and(|m| m.is_isolating()) as u32
    }

    pub fn error_bytes(&self) -> &[u8] {
        &self.error[..self.error_len]
    }
}

impl Default for AbiState {
    fn default() -> Self {
        Self::new()
    }
}

/// Unsynchronized single-threaded global ABI, compiled only on non-atomic `wasm32`.
/// On native targets `AbiState` is used directly without global mutable aliasing.
#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
mod wasm_abi {
    use super::*;
    use core::cell::UnsafeCell;
    use oto_dsp::oto1::Backend;

    struct Global(UnsafeCell<AbiState>);
    unsafe impl Sync for Global {}

    static STATE: Global = Global(UnsafeCell::new(AbiState::new()));

    #[allow(clippy::mut_from_ref)]
    fn state() -> &'static mut AbiState {
        // SAFETY: non-atomic wasm32 is single-threaded, and no export re-enters another.
        unsafe { &mut *STATE.0.get() }
    }

    /// Allocate `len` bytes (for the weights upload). Free with [`oto_free`].
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_alloc(len: usize) -> *mut u8 {
        let mut v = Vec::<u8>::with_capacity(len.max(1));
        let p = v.as_mut_ptr();
        core::mem::forget(v);
        p
    }

    /// Free a block from [`oto_alloc`].
    ///
    /// # Safety
    /// `ptr` and `len` must come from one `oto_alloc` call, freed once.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn oto_free(ptr: *mut u8, len: usize) {
        drop(unsafe { Vec::from_raw_parts(ptr, 0, len.max(1)) });
    }

    /// Load a `.otow` file from linear memory. 0 = ok.
    ///
    /// # Safety
    /// `ptr..ptr+len` must be readable linear memory.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn oto_init(ptr: *const u8, len: usize) -> i32 {
        let bytes = unsafe { core::slice::from_raw_parts(ptr, len) };
        state().init(bytes)
    }

    /// Build a seeded random-weight model (`arch_id` 1 = Candidate A, 2 = B). 0 = ok.
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_init_random(arch_id: u32, seed: u32) -> i32 {
        state().init_random(arch_id, seed)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn oto_input_ptr() -> *mut f32 {
        state().input_ptr()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn oto_output_ptr() -> *mut f32 {
        state().output_ptr()
    }

    /// Run one 512-sample hop from the input buffer into the output buffer. 0 = ok; 1 = no model
    /// loaded (output is zeroed; callers bypass with their own delay line).
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_process_hop() -> i32 {
        state().process_hop()
    }

    /// Clear the model's streaming state (no allocation).
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_reset() {
        state().reset();
    }

    /// Drop the model and its memory (linear memory itself never shrinks).
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_unload() {
        state().unload();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn oto_hop_size() -> u32 {
        HOP as u32
    }

    /// The model's own delay in samples (the 128 → 512 ring adds another hop).
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_latency() -> u32 {
        state().latency()
    }

    /// Target-presence logit of the last hop.
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_p_target() -> f32 {
        state().p_target()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn oto_params() -> u32 {
        state().params()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn oto_macs_per_hop() -> u32 {
        state().macs_per_hop()
    }

    /// 1 if this binary was built with `simd128` kernels, else 0.
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_simd() -> u32 {
        (Backend::detect() != Backend::Scalar) as u32
    }

    /// 1 if the loaded model is an Isolate model (run it fail-closed).
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_is_isolating() -> u32 {
        state().is_isolating()
    }

    /// Voice preset after the model: 0 = Off (default, bit-exact raw output), 1 = Natural,
    /// 2 = Warm, 3 = Broadcast; unknown codes are Off. Works with or without a model loaded and
    /// persists across `oto_init*`, `oto_reset` and `oto_unload`. Never allocates after the
    /// first non-Off call.
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_set_voice_preset(preset: u32) {
        state().set_voice_preset(preset);
    }

    /// The current voice preset code (see [`oto_set_voice_preset`]).
    #[unsafe(no_mangle)]
    pub extern "C" fn oto_voice_preset() -> u32 {
        state().voice_preset()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn oto_error_ptr() -> *const u8 {
        state().error.as_ptr()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn oto_error_len() -> u32 {
        state().error_len as u32
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
pub use wasm_abi::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_round_trip() {
        let mut st = AbiState::new();
        assert_eq!(st.process_hop(), 1);
        assert_ne!(st.init_random(9, 1), 0);
        assert!(
            core::str::from_utf8(st.error_bytes())
                .unwrap()
                .contains("arch_id")
        );

        let bytes = random_otow(Arch::B, 4);
        assert_eq!(st.init(&bytes), 0);
        assert_eq!(st.latency(), 512);
        let (inp, out) = (st.input_ptr(), st.output_ptr());
        let mut energy = 0.0;
        for h in 0..20 {
            for i in 0..HOP {
                unsafe { *inp.add(i) = ((h * HOP + i) as f32 * 0.05).sin() * 0.3 };
            }
            assert_eq!(st.process_hop(), 0);
            energy += (0..HOP)
                .map(|i| unsafe { *out.add(i) }.powi(2))
                .sum::<f32>();
        }
        assert!(energy > 0.0 && energy.is_finite());
        assert_eq!(st.init_random(1, 7), 0);
        assert!(st.params() > 500_000);
        assert!(oto_dsp::oto1::Backend::detect().is_supported());
    }

    const CEILING: f32 = 0.891_250_9; // −1 dBFS

    fn trained(name: &str) -> Vec<u8> {
        let path = format!("{}/../oto-dsp/models/{name}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    /// Hop `h` of a loud, speech-ish test signal: a voiced 150 Hz tone with harmonics, 0.5 s
    /// syllables, and a little noise, peaking near 0 dBFS so the limiter has work to do.
    fn hop_input(h: usize) -> [f32; HOP] {
        let mut x = [0.0; HOP];
        let mut seed = 0x9e37_79b9_u32.wrapping_mul(h as u32 + 1);
        for (i, v) in x.iter_mut().enumerate() {
            let t = (h * HOP + i) as f32 / SAMPLE_RATE as f32;
            let env = if (t * 2.0).fract() < 0.7 { 1.0 } else { 0.05 };
            let w = core::f32::consts::TAU * 150.0 * t;
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let n = seed as f32 / u32::MAX as f32 - 0.5;
            *v = env * (0.6 * w.sin() + 0.25 * (2.0 * w).sin() + 0.12 * (3.0 * w).sin()) + 0.05 * n;
        }
        x
    }

    fn run(st: &mut AbiState, hops: core::ops::Range<usize>) -> Vec<f32> {
        let mut out = Vec::new();
        for h in hops {
            st.input.copy_from_slice(&hop_input(h));
            assert_eq!(st.process_hop(), 0);
            out.extend_from_slice(&st.output);
        }
        out
    }

    /// The raw model on the same hops, without the ABI wrapper.
    fn reference(bytes: &[u8], hops: core::ops::Range<usize>) -> Vec<f32> {
        let mut m = Oto1::from_otow(bytes).unwrap();
        let mut out = Vec::new();
        let mut o = [0.0; HOP];
        for h in hops {
            let mut x = hop_input(h);
            oto_dsp::sanitize(&mut x);
            m.process_frame(&x, &mut o);
            out.extend_from_slice(&o);
        }
        out
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn voice_preset_codes() {
        let mut st = AbiState::new();
        assert_eq!(st.voice_preset(), 0);
        assert!(st.post.is_none(), "Off never builds the enhancer");
        st.set_voice_preset(0);
        assert!(st.post.is_none());
        for p in VoicePreset::ALL {
            st.set_voice_preset(p.to_u8() as u32);
            assert_eq!(st.voice_preset(), p.to_u8() as u32);
        }
        for bad in [4, 255, 256, 257, u32::MAX] {
            st.set_voice_preset(2);
            st.set_voice_preset(bad);
            assert_eq!(st.voice_preset(), 0, "code {bad}");
        }
        // No model: still zeroed output and status 1, with or without a preset.
        st.set_voice_preset(3);
        assert_eq!(st.process_hop(), 1);
        assert!(st.output.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn off_is_bit_identical_to_raw_model() {
        let bytes = trained("oto1_clean.otow");
        let want = reference(&bytes, 0..40);
        let mut st = AbiState::new();
        assert_eq!(st.init(&bytes), 0);
        assert_eq!(bits(&run(&mut st, 0..40)), bits(&want));

        // Explicit Off, and Off after an enhanced stretch: once the 20 ms fade (< 2 hops) is
        // over, the output is the raw model's again, bit for bit (the enhancer has no feedback
        // into the model).
        let mut st = AbiState::new();
        st.set_voice_preset(0);
        assert_eq!(st.init(&bytes), 0);
        assert_eq!(bits(&run(&mut st, 0..10)), bits(&want[..10 * HOP]));
        st.set_voice_preset(3);
        let enhanced = run(&mut st, 10..20);
        assert_ne!(bits(&enhanced), bits(&want[10 * HOP..20 * HOP]));
        st.set_voice_preset(0);
        let fading = run(&mut st, 20..23);
        assert_ne!(bits(&fading[..HOP]), bits(&want[20 * HOP..21 * HOP]));
        assert!(!st.post.as_ref().unwrap().enhancer.is_active());
        assert_eq!(bits(&run(&mut st, 23..40)), bits(&want[23 * HOP..]));
    }

    #[test]
    fn presets_are_finite_and_under_minus_1_dbfs() {
        for name in [
            "oto1_clean.otow",
            "oto1_isolate.otow",
            "oto1_lite_clean.otow",
            "oto1_lite_isolate.otow",
        ] {
            let bytes = trained(name);
            let raw = reference(&bytes, 0..60);
            for p in [
                VoicePreset::Natural,
                VoicePreset::Warm,
                VoicePreset::Broadcast,
            ] {
                let mut st = AbiState::new();
                st.set_voice_preset(p.to_u8() as u32);
                assert_eq!(st.init(&bytes), 0);
                let out = run(&mut st, 0..60);
                let peak = out.iter().fold(0.0f32, |a, x| a.max(x.abs()));
                assert!(out.iter().all(|x| x.is_finite()), "{name} {p:?}");
                assert!(peak <= CEILING, "{name} {p:?}: peak {peak} > -1 dBFS");
                assert!(peak > 0.05, "{name} {p:?}: peak {peak}, output went silent");
                assert_ne!(bits(&out), bits(&raw), "{name} {p:?} changed nothing");
            }
        }
    }

    /// A model driven 4–16× hot overshoots full scale by up to ~24×; every preset still ends at
    /// or under −1 dBFS (the limiter clamps exactly) while Off passes the overshoot through.
    #[test]
    fn presets_limit_hot_model_output_to_minus_1_dbfs() {
        let models = [
            ("oto1_clean", trained("oto1_clean.otow")),
            ("random A", random_otow(Arch::A, 1)),
            ("random B", random_otow(Arch::B, 1)),
        ];
        for (name, bytes) in &models {
            for gain in [4.0f32, 16.0] {
                for p in VoicePreset::ALL {
                    let mut st = AbiState::new();
                    st.set_voice_preset(p.to_u8() as u32);
                    assert_eq!(st.init(bytes), 0);
                    let mut peak = 0.0f32;
                    for h in 0..60 {
                        let mut x = hop_input(h);
                        x.iter_mut().for_each(|v| *v *= gain);
                        st.input.copy_from_slice(&x);
                        assert_eq!(st.process_hop(), 0);
                        assert!(
                            st.output.iter().all(|x| x.is_finite()),
                            "{name} x{gain} {p:?}"
                        );
                        peak = st.output.iter().fold(peak, |a, x| a.max(x.abs()));
                    }
                    if p == VoicePreset::Off {
                        assert!(
                            peak > 1.0,
                            "{name} x{gain}: raw peak {peak} never overshoots"
                        );
                    } else {
                        assert!(peak <= CEILING, "{name} x{gain} {p:?}: peak {peak}");
                        assert!(peak > 0.25, "{name} x{gain} {p:?}: peak {peak}");
                    }
                }
            }
        }
    }

    #[test]
    fn reset_restarts_the_enhanced_stream() {
        let bytes = random_otow(Arch::B, 4);
        let mut st = AbiState::new();
        st.set_voice_preset(2);
        assert_eq!(st.init(&bytes), 0);
        let first = run(&mut st, 0..12);
        run(&mut st, 12..30);
        st.reset();
        assert!(st.output.iter().all(|&x| x == 0.0));
        assert_eq!(st.voice_preset(), 2);
        // Same model state, same enhancer state, same input: same output.
        assert_eq!(bits(&run(&mut st, 0..12)), bits(&first));
    }

    #[test]
    fn preset_survives_model_reload() {
        let clean = trained("oto1_clean.otow");
        let mut st = AbiState::new();
        st.set_voice_preset(3);
        assert_eq!(st.init_random(2, 9), 0);
        run(&mut st, 0..20);
        // Reload mid-stream (and through an unload): preset kept, state as fresh as a new
        // instance that was set to Broadcast before its first load.
        st.unload();
        assert_eq!(st.voice_preset(), 3);
        assert_eq!(st.init(&clean), 0);
        assert_eq!(st.voice_preset(), 3);
        let reloaded = run(&mut st, 0..20);

        let mut fresh = AbiState::new();
        fresh.set_voice_preset(3);
        assert_eq!(fresh.init(&clean), 0);
        assert_eq!(bits(&reloaded), bits(&run(&mut fresh, 0..20)));
        assert_ne!(bits(&reloaded), bits(&reference(&clean, 0..20)));

        // Reloading while a fade to Off is in flight lands cleanly on raw output.
        st.set_voice_preset(0);
        assert_eq!(st.init(&clean), 0);
        assert_eq!(st.voice_preset(), 0);
        assert_eq!(bits(&run(&mut st, 0..20)), bits(&reference(&clean, 0..20)));
    }
}
