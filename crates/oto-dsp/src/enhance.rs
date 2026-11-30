//! Voice Enhancer: post-denoise voice shaping (EQ, presence-gated auto-gain, gentle compressor).
//!
//! Runs between the denoiser and the limiter in [`crate::Chain`], and stands alone for
//! `oto-wasm`. Zero latency, no allocation after [`VoiceEnhancer::new`], denormal- and NaN-safe.
//!
//! Signal flow per sample: EQ → auto-gain → compressor, crossfaded against the dry input so
//! switching to or from [`VoicePreset::Off`] never clicks. Preset changes glide every parameter
//! (EQ gains and corners, compressor threshold and ratio) over [`GLIDE_MS`].
//!
//! Gains and filter coefficients are recomputed at a control rate of one update per [`CTRL`]
//! samples, counted across calls, so the output does not depend on how the caller blocks the
//! audio (as long as the presence it passes is a function of sample position, as the chain's
//! is).

use crate::MAX_INPUT;
use crate::filters::Biquad;

/// Samples per control-rate update (0.67 ms at 48 kHz). Gains ramp linearly in between.
const CTRL: usize = 32;
/// Dry ↔ processed crossfade when turning the enhancer on or off.
pub const XFADE_MS: f32 = 20.0;
/// How long a preset change takes to glide to the new settings.
pub const GLIDE_MS: f32 = 50.0;

/// Auto-gain target loudness for `Natural`, dBFS RMS (`Warm` and `Broadcast` sit slightly higher).
pub const AGC_TARGET_DB: f32 = -14.0;
/// Auto-gain range, dB.
pub const AGC_MIN_DB: f32 = -6.0;
pub const AGC_MAX_DB: f32 = 16.0;
/// Speech gate without a model presence estimate: short-term level above this, dBFS RMS.
pub const GATE_LEVEL_DB: f32 = -45.0;
/// Speech gate with a presence estimate: presence ≥ 0.5 and short-term level above this.
pub const GATE_LEVEL_WITH_PRESENCE_DB: f32 = -55.0;
const GATE_PRESENCE: f32 = 0.5;

/// Short-term level detector for the gate (time constant).
const GATE_DETECT_MS: f32 = 30.0;
/// Fast level detector used to close the fallback (no-presence) gate promptly at pause onset.
const GATE_FAST_MS: f32 = 5.0;
/// Loudness tracker the auto-gain steers by; only moves while the gate is open.
const LOUDNESS_MS: f32 = 250.0;
/// Auto-gain slew: reducing gain (attack) and raising it (release).
const AGC_ATTACK_MS: f32 = 250.0;
const AGC_RELEASE_MS: f32 = 350.0;
/// Compressor level detector.
const COMP_ATTACK_MS: f32 = 5.0;
const COMP_RELEASE_MS: f32 = 80.0;
const COMP_KNEE_DB: f32 = 6.0;

/// Fixed EQ band shapes; the presets set their gains (and the low shelf's corner).
const MUD_HZ: f64 = 350.0;
const MUD_Q: f64 = 1.0;
const PRESENCE_HZ: f64 = 3500.0;
const PRESENCE_Q: f64 = 0.9;
const AIR_HZ: f64 = 9000.0;
const SHELF_SLOPE: f64 = 1.0;

/// Mean-square states below this (−200 dBFS) are flushed to zero.
const FLOOR_MS: f32 = 1e-20;

/// A voice-shaping preset. `Off` is a bit-identical pass-through that costs nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum VoicePreset {
    #[default]
    Off,
    /// Flat EQ, auto-gain and a light 2:1 compressor: consistent level, untouched tone.
    Natural,
    /// Low-shelf body and a little presence, 2.5:1.
    Warm,
    /// Radio voice: body, less mud, more presence and air, 3:1.
    Broadcast,
}

impl VoicePreset {
    pub const ALL: [VoicePreset; 4] = [
        VoicePreset::Off,
        VoicePreset::Natural,
        VoicePreset::Warm,
        VoicePreset::Broadcast,
    ];

    /// Display name.
    pub fn name(self) -> &'static str {
        match self {
            VoicePreset::Off => "Off",
            VoicePreset::Natural => "Natural",
            VoicePreset::Warm => "Warm",
            VoicePreset::Broadcast => "Broadcast",
        }
    }

    /// Lower-case identifier for CLIs, config files and the wasm ABI ([`parse`](Self::parse)
    /// reads it back).
    pub fn as_str(self) -> &'static str {
        match self {
            VoicePreset::Off => "off",
            VoicePreset::Natural => "natural",
            VoicePreset::Warm => "warm",
            VoicePreset::Broadcast => "broadcast",
        }
    }

    /// Parses [`as_str`](Self::as_str) or [`name`](Self::name), case-insensitively.
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        Self::ALL
            .into_iter()
            .find(|p| p.as_str().eq_ignore_ascii_case(s))
    }

    /// Stable numeric code (0 = Off … 3 = Broadcast) for FFI and atomics.
    pub fn to_u8(self) -> u8 {
        match self {
            VoicePreset::Off => 0,
            VoicePreset::Natural => 1,
            VoicePreset::Warm => 2,
            VoicePreset::Broadcast => 3,
        }
    }

    /// Inverse of [`to_u8`](Self::to_u8); unknown codes are `Off`.
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => VoicePreset::Natural,
            2 => VoicePreset::Warm,
            3 => VoicePreset::Broadcast,
            _ => VoicePreset::Off,
        }
    }

    fn params(self) -> Params {
        let flat = Params {
            low_shelf_hz: 150.0,
            low_shelf_db: 0.0,
            mud_db: 0.0,
            presence_db: 0.0,
            air_db: 0.0,
            target_db: AGC_TARGET_DB,
            threshold_db: -12.0,
            ratio: 2.0,
        };
        match self {
            VoicePreset::Off | VoicePreset::Natural => flat,
            VoicePreset::Warm => Params {
                low_shelf_db: 3.0,
                presence_db: 1.5,
                target_db: -13.5,
                threshold_db: -11.0,
                ratio: 2.5,
                ..flat
            },
            VoicePreset::Broadcast => Params {
                low_shelf_hz: 140.0,
                low_shelf_db: 3.5,
                mud_db: -1.5,
                presence_db: 2.5,
                air_db: 2.0,
                target_db: -13.0,
                threshold_db: -10.0,
                ratio: 3.0,
            },
        }
    }
}

/// Everything a preset sets; interpolated linearly while gliding.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Params {
    low_shelf_hz: f32,
    low_shelf_db: f32,
    mud_db: f32,
    presence_db: f32,
    air_db: f32,
    target_db: f32,
    threshold_db: f32,
    ratio: f32,
}

impl Params {
    fn lerp(a: Params, b: Params, t: f32) -> Params {
        let l = |x: f32, y: f32| x + (y - x) * t;
        Params {
            low_shelf_hz: l(a.low_shelf_hz, b.low_shelf_hz),
            low_shelf_db: l(a.low_shelf_db, b.low_shelf_db),
            mud_db: l(a.mud_db, b.mud_db),
            presence_db: l(a.presence_db, b.presence_db),
            air_db: l(a.air_db, b.air_db),
            target_db: l(a.target_db, b.target_db),
            threshold_db: l(a.threshold_db, b.threshold_db),
            ratio: l(a.ratio, b.ratio),
        }
    }
}

/// One-pole coefficient for time constant `ms` updated every `every` samples.
fn coeff(sample_rate: f32, ms: f32, every: usize) -> f32 {
    1.0 - (-(every as f32) / (ms * 0.001 * sample_rate)).exp()
}

fn to_db_ms(ms: f32) -> f32 {
    10.0 * (ms + FLOOR_MS).log10()
}

fn from_db(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// Soft-knee compressor gain computer: gain change in dB (≤ 0) for a detector level in dB.
fn compressor_gain_db(level_db: f32, threshold_db: f32, ratio: f32) -> f32 {
    let over = level_db - threshold_db;
    let slope = 1.0 / ratio.max(1.0) - 1.0;
    let half = COMP_KNEE_DB / 2.0;
    if over <= -half {
        0.0
    } else if over < half {
        slope * (over + half) * (over + half) / (2.0 * COMP_KNEE_DB)
    } else {
        slope * over
    }
}

/// Presence-gated voice shaping. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct VoiceEnhancer {
    sample_rate: f32,
    preset: VoicePreset,
    /// Share of the processed signal in the output (0 = dry); ramps to 1 when on, 0 when Off.
    mix: f32,
    mix_step: f32,

    /// Glide from `from` to `to`; `glide_left` control ticks remain of `glide_ticks`.
    from: Params,
    to: Params,
    now: Params,
    glide_left: usize,
    glide_ticks: usize,
    /// Low shelf, mud cut, presence peak, air shelf.
    eq: [Biquad; 4],

    ctrl_left: usize,
    gate_ms: f32,
    fast_ms: f32,
    loudness_ms: f32,
    agc_db: f32,
    agc_gain: f32,
    agc_step: f32,
    comp_env: f32,
    comp_gain: f32,
    comp_step: f32,

    a_gate: f32,
    a_fast: f32,
    a_loudness: f32,
    a_agc_attack: f32,
    a_agc_release: f32,
    a_comp_attack: f32,
    a_comp_release: f32,
}

impl VoiceEnhancer {
    /// An enhancer at `sample_rate` Hz, preset [`VoicePreset::Off`]. The only allocation-free
    /// constructor there is; nothing here touches the heap at all.
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate.is_finite() && sample_rate > 1000.0 {
            sample_rate
        } else {
            crate::SAMPLE_RATE as f32
        };
        let p = VoicePreset::Off.params();
        let mut e = Self {
            sample_rate: sr,
            preset: VoicePreset::Off,
            mix: 0.0,
            mix_step: 1.0 / (XFADE_MS * 0.001 * sr),
            from: p,
            to: p,
            now: p,
            glide_left: 0,
            glide_ticks: ((GLIDE_MS * 0.001 * sr) as usize / CTRL).max(1),
            eq: [
                Biquad::low_shelf(sr as f64, 150.0, 0.0, SHELF_SLOPE),
                Biquad::peaking_eq(sr as f64, MUD_HZ, 0.0, MUD_Q),
                Biquad::peaking_eq(sr as f64, PRESENCE_HZ, 0.0, PRESENCE_Q),
                Biquad::high_shelf(sr as f64, AIR_HZ, 0.0, SHELF_SLOPE),
            ],
            ctrl_left: 0,
            gate_ms: 0.0,
            fast_ms: 0.0,
            loudness_ms: 0.0,
            agc_db: 0.0,
            agc_gain: 1.0,
            agc_step: 0.0,
            comp_env: 0.0,
            comp_gain: 1.0,
            comp_step: 0.0,
            a_gate: coeff(sr, GATE_DETECT_MS, 1),
            a_fast: coeff(sr, GATE_FAST_MS, 1),
            a_loudness: coeff(sr, LOUDNESS_MS, CTRL),
            a_agc_attack: coeff(sr, AGC_ATTACK_MS, CTRL),
            a_agc_release: coeff(sr, AGC_RELEASE_MS, CTRL),
            a_comp_attack: coeff(sr, COMP_ATTACK_MS, 1),
            a_comp_release: coeff(sr, COMP_RELEASE_MS, 1),
        };
        e.reset_dynamics();
        e
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn preset(&self) -> VoicePreset {
        self.preset
    }

    /// Whether `process` does any work: false once `Off` has fully faded out.
    pub fn is_active(&self) -> bool {
        self.preset != VoicePreset::Off || self.mix > 0.0
    }

    /// Switch presets. Realtime-safe (no allocation) and click-free: between two presets every
    /// parameter glides over [`GLIDE_MS`]; to and from `Off` the processed signal crossfades
    /// with the dry one over [`XFADE_MS`].
    pub fn set_preset(&mut self, preset: VoicePreset) {
        if preset == self.preset {
            return;
        }
        if !self.is_active() {
            // Fully off: start the new preset from a clean, unity-gain state; the crossfade
            // from dry hides nothing because there is nothing to hide.
            self.jump_to(preset.params());
            self.reset_dynamics();
        } else if preset != VoicePreset::Off {
            // Glide from wherever we are now (even mid-glide).
            self.from = self.now;
            self.to = preset.params();
            self.glide_left = self.glide_ticks;
        }
        // To Off: keep the current settings while the mix fades to dry.
        self.preset = preset;
    }

    /// Process `buf` in place. `target_presence` is the model's probability (0..1) that the
    /// target voice is in this block, if it has one; it gates the auto-gain's loudness tracker.
    /// `None` falls back to a level gate.
    pub fn process(&mut self, buf: &mut [f32], target_presence: Option<f32>) {
        if !self.is_active() {
            return;
        }
        let presence = target_presence.filter(|p| p.is_finite());
        let mix_target = if self.preset == VoicePreset::Off {
            0.0
        } else {
            1.0
        };
        for s in buf.iter_mut() {
            if self.ctrl_left == 0 {
                self.control_tick(presence);
                self.ctrl_left = CTRL;
            }
            self.ctrl_left -= 1;

            let dry = if s.is_finite() {
                s.clamp(-MAX_INPUT, MAX_INPUT)
            } else {
                0.0
            };
            let mut x = dry as f64;
            for band in &mut self.eq {
                if !band.is_transparent() {
                    x = band.tick(x);
                }
            }
            let x = x as f32;
            let x2 = x * x;
            self.gate_ms += (x2 - self.gate_ms) * self.a_gate;
            self.fast_ms += (x2 - self.fast_ms) * self.a_fast;

            self.agc_gain += self.agc_step;
            let y = x * self.agc_gain;
            let e = y * y;
            let a = if e > self.comp_env {
                self.a_comp_attack
            } else {
                self.a_comp_release
            };
            self.comp_env += (e - self.comp_env) * a;
            self.comp_gain += self.comp_step;
            let wet = y * self.comp_gain;

            if self.mix != mix_target {
                self.mix = if mix_target > self.mix {
                    (self.mix + self.mix_step).min(1.0)
                } else {
                    (self.mix - self.mix_step).max(0.0)
                };
            }
            let out = dry + (wet - dry) * self.mix;
            *s = if out.is_finite() { out } else { 0.0 };
        }
        if !self.is_active() {
            // Faded out: leave a clean slate for the next preset.
            self.reset_dynamics();
        }
    }

    /// Clear all state (filters, detectors, gains) and finish any crossfade or glide. Keeps the
    /// preset. Allocation-free.
    pub fn reset(&mut self) {
        self.jump_to(self.preset.params());
        self.reset_dynamics();
        self.mix = if self.preset == VoicePreset::Off {
            0.0
        } else {
            1.0
        };
    }

    fn reset_dynamics(&mut self) {
        self.eq.iter_mut().for_each(Biquad::reset);
        self.ctrl_left = 0;
        self.gate_ms = 0.0;
        self.fast_ms = 0.0;
        // Start as if the voice were already at the target: unity gain until speech says
        // otherwise.
        self.loudness_ms = from_db(self.now.target_db).powi(2);
        self.agc_db = 0.0;
        self.agc_gain = 1.0;
        self.agc_step = 0.0;
        self.comp_env = 0.0;
        self.comp_gain = 1.0;
        self.comp_step = 0.0;
    }

    fn jump_to(&mut self, p: Params) {
        self.from = p;
        self.to = p;
        self.glide_left = 0;
        self.apply(p);
    }

    /// Retune the EQ to `p` (keeping filter state, so small steps are seamless).
    /// Any band at or above 45% of the sample rate is forced to 0 dB (identity) so standalone
    /// callers at lower sample rates (e.g. 16 kHz) never build an unstable above-Nyquist biquad.
    fn apply(&mut self, p: Params) {
        let sr = self.sample_rate as f64;
        let max_hz = 0.45 * sr;
        let bands = [
            Biquad::low_shelf(
                sr,
                (p.low_shelf_hz as f64).min(max_hz),
                if (p.low_shelf_hz as f64) < max_hz {
                    p.low_shelf_db as f64
                } else {
                    0.0
                },
                SHELF_SLOPE,
            ),
            Biquad::peaking_eq(
                sr,
                MUD_HZ.min(max_hz),
                if MUD_HZ < max_hz {
                    p.mud_db as f64
                } else {
                    0.0
                },
                MUD_Q,
            ),
            Biquad::peaking_eq(
                sr,
                PRESENCE_HZ.min(max_hz),
                if PRESENCE_HZ < max_hz {
                    p.presence_db as f64
                } else {
                    0.0
                },
                PRESENCE_Q,
            ),
            Biquad::high_shelf(
                sr,
                AIR_HZ.min(max_hz),
                if AIR_HZ < max_hz {
                    p.air_db as f64
                } else {
                    0.0
                },
                SHELF_SLOPE,
            ),
        ];
        for (band, new) in self.eq.iter_mut().zip(&bands) {
            band.retune(new);
        }
        self.now = p;
    }

    fn control_tick(&mut self, presence: Option<f32>) {
        if self.glide_left > 0 {
            self.glide_left -= 1;
            let t = 1.0 - self.glide_left as f32 / self.glide_ticks as f32;
            self.apply(Params::lerp(self.from, self.to, t));
        }

        // Self-heal: nothing non-finite may survive in the detectors.
        if !(self.gate_ms.is_finite()
            && self.fast_ms.is_finite()
            && self.loudness_ms.is_finite()
            && self.comp_env.is_finite()
            && self.agc_gain.is_finite()
            && self.comp_gain.is_finite())
        {
            self.reset_dynamics();
            self.ctrl_left = 0;
        }
        if self.gate_ms < FLOOR_MS {
            self.gate_ms = 0.0;
        }
        if self.fast_ms < FLOOR_MS {
            self.fast_ms = 0.0;
        }
        if self.comp_env < FLOOR_MS {
            self.comp_env = 0.0;
        }

        // Auto-gain: follow the loudness only while the target voice is talking, so pauses,
        // breaths and background noise never pull the gain up (no pumping).
        let level_db = to_db_ms(self.gate_ms);
        let speech = presence.map_or(level_db > GATE_LEVEL_DB, |p| {
            p >= GATE_PRESENCE && level_db > GATE_LEVEL_WITH_PRESENCE_DB
        });
        if speech {
            // In the level-only fallback (no presence head), the 30 ms gate takes ~100 ms to
            // decay into a pause; require the fast detector to still be above threshold before
            // pulling loudness down or raising gain, so pause onset does not pump noise.
            let allow_boost = presence.is_some() || to_db_ms(self.fast_ms) > GATE_LEVEL_DB;
            if allow_boost || self.gate_ms > self.loudness_ms {
                self.loudness_ms += (self.gate_ms - self.loudness_ms) * self.a_loudness;
            }
            let want =
                (self.now.target_db - to_db_ms(self.loudness_ms)).clamp(AGC_MIN_DB, AGC_MAX_DB);
            if want < self.agc_db {
                self.agc_db += (want - self.agc_db) * self.a_agc_attack;
            } else if allow_boost {
                self.agc_db += (want - self.agc_db) * self.a_agc_release;
            }
        }
        self.agc_step = (from_db(self.agc_db) - self.agc_gain) / CTRL as f32;

        // Compressor on the auto-gained signal.
        let gr = compressor_gain_db(
            to_db_ms(self.comp_env),
            self.now.threshold_db,
            self.now.ratio,
        );
        self.comp_step = (from_db(gr) - self.comp_gain) / CTRL as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::{db, pink_noise, rms, sine, speech_like};

    const SR: usize = crate::SAMPLE_RATE as usize;

    fn scaled(x: &[f32], rms_db: f32) -> Vec<f32> {
        let k = from_db(rms_db) / rms(x);
        x.iter().map(|s| s * k).collect()
    }

    fn run(e: &mut VoiceEnhancer, x: &[f32], block: usize, p: Option<f32>) -> Vec<f32> {
        let mut y = x.to_vec();
        for b in y.chunks_mut(block) {
            e.process(b, p);
        }
        y
    }

    #[test]
    fn preset_names_round_trip() {
        for p in VoicePreset::ALL {
            assert_eq!(VoicePreset::parse(p.as_str()), Some(p));
            assert_eq!(VoicePreset::parse(p.name()), Some(p));
            assert_eq!(VoicePreset::from_u8(p.to_u8()), p);
        }
        assert_eq!(
            VoicePreset::parse(" BROADCAST "),
            Some(VoicePreset::Broadcast)
        );
        assert_eq!(VoicePreset::parse("loud"), None);
        assert_eq!(VoicePreset::from_u8(200), VoicePreset::Off);
        assert_eq!(VoicePreset::default(), VoicePreset::Off);
    }

    #[test]
    fn off_is_bit_identical() {
        let mut e = VoiceEnhancer::new(SR as f32);
        let mut x = speech_like(SR, 3);
        x[100] = f32::NAN; // even garbage passes through untouched: Off does nothing at all
        let y = run(&mut e, &x, 333, Some(0.9));
        assert_eq!(x[..100], y[..100]);
        assert!(y[100].is_nan());
        assert_eq!(x[101..], y[101..]);

        // And after fading out from a preset, it is bit-identical again.
        e.set_preset(VoicePreset::Broadcast);
        run(&mut e, &speech_like(SR, 4), 256, None);
        e.set_preset(VoicePreset::Off);
        run(&mut e, &speech_like(SR / 10, 5), 256, None);
        assert!(!e.is_active());
        let x = speech_like(SR, 6);
        assert_eq!(run(&mut e, &x, 100, None), x);
    }

    /// Natural with the gate held shut and the signal below the compressor: transparent.
    #[test]
    fn natural_below_threshold_with_gate_closed_is_transparent() {
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(VoicePreset::Natural);
        let x = sine(1000.0, 0.03, SR);
        let y = run(&mut e, &x, 480, Some(0.0));
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn agc_boosts_quiet_speech_within_bounds() {
        let speech = speech_like(SR * 8, 7);
        for (presence, level) in [(None, -32.0), (Some(0.95), -32.0), (None, -40.0)] {
            let mut e = VoiceEnhancer::new(SR as f32);
            e.set_preset(VoicePreset::Natural);
            let x = scaled(&speech, level);
            let y = run(&mut e, &x, 480, presence);
            let tail = 6 * SR..;
            let gain = db(rms(&y[tail.clone()]) / rms(&x[tail]));
            let want = (AGC_TARGET_DB - level).min(AGC_MAX_DB);
            assert!(
                gain > want - 2.5 && gain <= AGC_MAX_DB + 0.1,
                "{presence:?} {level} dB: gain {gain:.1} dB, want ~{want}"
            );
        }
    }

    #[test]
    fn agc_tames_loud_speech_but_never_below_the_floor() {
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(VoicePreset::Natural);
        let x = scaled(&speech_like(SR * 6, 8), -6.0);
        let y = run(&mut e, &x, 256, Some(1.0));
        let tail = 4 * SR..;
        let gain = db(rms(&y[tail.clone()]) / rms(&x[tail]));
        assert!(gain < -4.0, "loud speech only {gain:.1} dB");
        // −6 dB auto-gain floor plus what the 2:1 compressor takes at -12 dBFS RMS.
        assert!(gain > -12.0, "{gain:.1} dB");
    }

    /// The gain earned on quiet speech holds through a pause full of noise: the noise is not
    /// pulled up over time, with or without a presence estimate.
    #[test]
    fn agc_holds_through_pauses_without_pumping_noise() {
        let speech = scaled(&speech_like(SR * 5, 9), -32.0);
        let noise = scaled(&pink_noise(1.0, SR * 6, 3), -50.0);
        for presence in [(Some(0.9), Some(0.05)), (None, None)] {
            let mut e = VoiceEnhancer::new(SR as f32);
            e.set_preset(VoicePreset::Natural);
            run(&mut e, &speech, 480, presence.0);
            let boosted = e.agc_db;
            assert!(boosted > 9.0, "{presence:?}: {boosted:.1} dB");
            let y = run(&mut e, &noise, 480, presence.1);
            let early = db(rms(&y[SR / 2..SR]) / rms(&noise[SR / 2..SR]));
            let late = db(rms(&y[5 * SR..]) / rms(&noise[5 * SR..]));
            assert!(
                (late - early).abs() < 0.5,
                "{presence:?}: noise gain drifted {early:.2} → {late:.2} dB"
            );
            assert!((e.agc_db - boosted).abs() < 0.5, "gain moved in the pause");
        }
    }

    /// Noise alone never earns gain: no speech, no auto-gain.
    #[test]
    fn noise_alone_is_not_boosted() {
        for (presence, level) in [(None, -50.0), (Some(0.1), -30.0), (Some(0.9), -60.0)] {
            let mut e = VoiceEnhancer::new(SR as f32);
            e.set_preset(VoicePreset::Natural);
            let noise = scaled(&pink_noise(1.0, SR * 4, 5), level);
            let y = run(&mut e, &noise, 480, presence);
            let g = db(rms(&y[SR..]) / rms(&noise[SR..]));
            assert!(
                g.abs() < 0.2,
                "{presence:?} {level} dB: noise gain {g:.2} dB"
            );
        }
    }

    #[test]
    fn compressor_tames_loud_peaks() {
        for (preset, max_gr) in [
            (VoicePreset::Natural, -4.0),
            (VoicePreset::Warm, -4.0),
            (VoicePreset::Broadcast, -4.0),
        ] {
            let mut e = VoiceEnhancer::new(SR as f32);
            e.set_preset(preset);
            // Gate shut (presence 0): auto-gain stays at 0 dB, only the compressor acts.
            let x = sine(1000.0, 0.7, SR);
            let y = run(&mut e, &x, 480, Some(0.0));
            let g = db(rms(&y[SR / 2..]) / rms(&x[SR / 2..]));
            assert!(g < max_gr && g > -12.0, "{preset:?}: {g:.1} dB");
        }
        // Analytically: Natural, a -3 dBFS RMS sine is 13 dB over a -16 dB threshold at 2:1.
        assert!((compressor_gain_db(-3.0, -16.0, 2.0) + 6.5).abs() < 1e-5);
        assert_eq!(compressor_gain_db(-30.0, -16.0, 2.0), 0.0);
        // The knee is continuous at both edges.
        let at = |l| compressor_gain_db(l, -16.0, 3.0);
        assert!((at(-19.0) - 0.0).abs() < 1e-6 && (at(-13.0) - (-2.0)).abs() < 1e-5);
    }

    fn band_gain(preset: VoicePreset, freq: f32) -> f32 {
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(preset);
        let x = sine(freq, 0.01, SR);
        let y = run(&mut e, &x, 512, Some(0.0));
        db(rms(&y[SR / 2..]) / rms(&x[SR / 2..]))
    }

    #[test]
    fn preset_eq_curves() {
        // Quiet tone, gate shut: pure EQ.
        assert!(band_gain(VoicePreset::Natural, 100.0).abs() < 0.01);
        assert!(band_gain(VoicePreset::Natural, 9000.0).abs() < 0.01);
        let warm_lo = band_gain(VoicePreset::Warm, 40.0);
        assert!((warm_lo - 3.0).abs() < 0.3, "Warm 40 Hz {warm_lo:.2}");
        let warm_p = band_gain(VoicePreset::Warm, 3500.0);
        assert!((warm_p - 1.5).abs() < 0.2, "Warm 3.5 kHz {warm_p:.2}");
        let bc_lo = band_gain(VoicePreset::Broadcast, 40.0);
        assert!((bc_lo - 3.5).abs() < 0.4, "Broadcast 40 Hz {bc_lo:.2}");
        let bc_air = band_gain(VoicePreset::Broadcast, 18000.0);
        assert!((bc_air - 2.0).abs() < 0.4, "Broadcast 18 kHz {bc_air:.2}");
        let bc_p = band_gain(VoicePreset::Broadcast, 3500.0);
        assert!(bc_p > 2.0, "Broadcast 3.5 kHz {bc_p:.2}");
        assert!(band_gain(VoicePreset::Broadcast, 350.0) < 0.5);
    }

    #[test]
    fn survives_nan_and_inf() {
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(VoicePreset::Broadcast);
        let mut x = scaled(&speech_like(SR * 3, 10), -30.0);
        x[SR] = f32::NAN;
        x[SR + 10] = f32::INFINITY;
        x[SR + 20] = f32::NEG_INFINITY;
        x[SR + 30] = f32::MAX;
        let y = run(&mut e, &x, 128, Some(f32::NAN));
        assert!(y.iter().all(|s| s.is_finite()));
        assert!(rms(&y[2 * SR..]) > 1e-3, "recovers to audible output");
        // Garbage presence values are ignored rather than trusted.
        let y = run(&mut e, &x[..SR], 128, Some(f32::INFINITY));
        assert!(y.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn block_size_does_not_change_output() {
        let x = scaled(&speech_like(SR * 2, 11), -28.0);
        let mut a = VoiceEnhancer::new(SR as f32);
        a.set_preset(VoicePreset::Broadcast);
        let want = run(&mut a, &x, x.len(), Some(0.8));
        let mut b = VoiceEnhancer::new(SR as f32);
        b.set_preset(VoicePreset::Broadcast);
        let mut y = x.clone();
        let mut at = 0;
        for n in [1usize, 7, 32, 33, 480, 1024].iter().cycle() {
            if at == y.len() {
                break;
            }
            let end = (at + n).min(y.len());
            b.process(&mut y[at..end], Some(0.8));
            at = end;
        }
        assert_eq!(want, y);
    }

    #[test]
    fn preset_switches_are_click_free() {
        let x = sine(220.0, 0.1, SR * 3);
        let mut e = VoiceEnhancer::new(SR as f32);
        let mut y = x.clone();
        let order = [
            VoicePreset::Broadcast,
            VoicePreset::Warm,
            VoicePreset::Off,
            VoicePreset::Natural,
            VoicePreset::Broadcast,
            VoicePreset::Off,
        ];
        for (i, b) in y.chunks_mut(240).enumerate() {
            if i % 25 == 5 {
                e.set_preset(order[(i / 25) % order.len()]);
            }
            e.process(b, None);
        }
        // A 220 Hz sine at 0.1 steps ≤ 0.003 per sample; even with +12 dB of auto-gain (×4)
        // and EQ, a click would be far larger.
        let step = y.windows(2).fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()));
        assert!(step < 0.02, "largest step {step}");
    }

    #[test]
    fn reset_restores_the_start_state() {
        let x = scaled(&speech_like(SR, 12), -30.0);
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(VoicePreset::Warm);
        e.reset();
        let first = run(&mut e, &x, 256, None);
        e.reset();
        assert_eq!(first, run(&mut e, &x, 256, None));
    }

    #[test]
    fn digital_silence_stays_digital_silence() {
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(VoicePreset::Broadcast);
        run(&mut e, &scaled(&speech_like(SR, 13), -30.0), 480, None);
        let y = run(&mut e, &vec![0.0; SR], 480, None);
        assert!(y[SR / 2..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn agc_freezes_gain_during_pause_after_short_quiet_utterance() {
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(VoicePreset::Natural);
        // Short (0.25 s) quiet utterance: loudness_ms drops well below target, but agc_db has
        // not yet caught up.
        let short = scaled(&speech_like(SR / 4, 14), -34.0);
        run(&mut e, &short, 512, Some(0.95));
        let agc_at_pause_start = e.agc_db;
        // 2 s pause with low-level background noise and presence below gate: agc_db must stay
        // frozen rather than continuing to climb during the pause.
        let noise = pink_noise(from_db(-48.0), 2 * SR, 15);
        let y = run(&mut e, &noise, 512, Some(0.05));
        assert!(
            (e.agc_db - agc_at_pause_start).abs() < 1e-4,
            "agc_db drifted during pause: {agc_at_pause_start} -> {}",
            e.agc_db
        );
        // Output noise floor must not rise from the first half of the pause to the second half.
        let first_half = db(rms(&y[SR / 4..SR]));
        let second_half = db(rms(&y[SR..2 * SR]));
        assert!(
            (second_half - first_half).abs() < 0.5,
            "noise rose during pause: {first_half:.2} -> {second_half:.2} dBFS"
        );
    }

    #[test]
    fn low_sample_rate_broadcast_stays_stable() {
        let sr16 = 16_000usize;
        let mut e = VoiceEnhancer::new(sr16 as f32);
        e.set_preset(VoicePreset::Broadcast);
        let x: Vec<f32> = (0..2 * sr16)
            .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr16 as f32).sin())
            .collect();
        let y = run(&mut e, &x, 320, Some(0.95));
        assert!(
            y.iter().all(|s| s.is_finite()),
            "non-finite output at 16 kHz"
        );
        let peak = y.iter().fold(0.0f32, |m, &s| m.max(s.abs()));
        assert!(peak < 2.0, "unstable filter growth at 16 kHz: peak={peak}");
    }

    #[test]
    fn preset_targets_step_up_and_lock_on_quickly() {
        // Fast lock-on: a -30 dBFS voice is already boosted substantially by 1.0–2.0 s.
        let quiet = scaled(&speech_like(SR * 3, 16), -30.0);
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(VoicePreset::Natural);
        let y = run(&mut e, &quiet, 480, Some(0.95));
        let early = db(rms(&y[SR..2 * SR]));
        assert!(early > -20.0, "slow lock-on: 1..2 s at {early:.1} dBFS");

        // Use a -22 dBFS flat sine so AGC stays well below AGC_MAX_DB and EQ tilt does not mask
        // the per-preset AGC targets (-14.0 < -13.5 < -13.0 dBFS).
        let tone = scaled(&sine(1000.0, 0.1, SR * 5), -22.0);
        let agc_for = |preset: VoicePreset| {
            let mut e = VoiceEnhancer::new(SR as f32);
            e.set_preset(preset);
            run(&mut e, &tone, 480, Some(0.95));
            e.agc_db
        };
        let nat = agc_for(VoicePreset::Natural);
        let warm = agc_for(VoicePreset::Warm);
        let bc = agc_for(VoicePreset::Broadcast);
        assert!(
            (nat - 8.0).abs() < 0.3 && warm > nat + 0.3 && bc > warm + 0.3,
            "expected Natural(~8.0) < Warm < Broadcast, got nat={nat:.2} warm={warm:.2} bc={bc:.2}"
        );
    }

    #[test]
    fn fallback_gate_freezes_promptly_at_pause_onset() {
        let mut e = VoiceEnhancer::new(SR as f32);
        e.set_preset(VoicePreset::Natural);
        // 750 ms of -30 dBFS speech (AGC still rising) followed by 200 ms of -50 dBFS noise with
        // no presence estimate: gain must stop climbing after the first ~20 ms of the pause.
        let speech = scaled(&speech_like(SR * 3 / 4, 17), -30.0);
        let noise = scaled(&pink_noise(1.0, SR / 5, 18), -50.0);
        run(&mut e, &speech, 480, None);
        let y = run(&mut e, &noise, 480, None);
        let ms20 = SR / 50;
        let ms60 = SR * 3 / 50;
        let ms160 = SR * 4 / 25;
        let early = db(rms(&y[ms20..ms60]) / rms(&noise[ms20..ms60]));
        let late = db(rms(&y[ms160..]) / rms(&noise[ms160..]));
        assert!(
            late - early < 0.5,
            "fallback pause pumped noise after 20 ms: {early:.2} -> {late:.2} dB"
        );
    }
}
