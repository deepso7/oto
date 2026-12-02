//! "Hear yourself": live microphone monitoring through the real DSP chain directly to the
//! system's default output device, like Discord's mic test.
//!
//! The UI should not offer this while an app is recording from Oto Microphone (an active
//! call): it opens the physical mic and the speakers.
//!
//! - [`LiveMonitor::start`] opens the physical mic Oto would use and keeps capture open through
//!   Bluetooth HFP negotiation, then builds both [`crate::pipeline::CaptureStage`] and
//!   [`crate::pipeline::OutputStage`] from the settled sample rates and hardware buffer sizes.
//! - [`LiveMonitor::set_cleaned`], [`LiveMonitor::set_strength`] and
//!   [`LiveMonitor::set_voice_preset`] apply live via atomics without restarting streams.
//!   In Original mode (`cleaned == false`), `CaptureStage` forwards the untouched pre-DSP signal.
//! - Dropping [`LiveMonitor`] fades the output to silence before stopping hardware IO.

use std::sync::Arc;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::time::{Duration, Instant};

use crate::pipeline::{
    CaptureStage, OutputStage, RING_CAPACITY, STOP_FADE_DONE, STOP_FADE_REQUESTED, Shared,
    target_fill,
};
use crate::{EngineOptions, Levels, Strength, VoicePreset, dsp, platform};

/// Mic rates at or below this, on a Bluetooth device, mean the hands-free (HFP) profile.
pub const HFP_MAX_RATE: f64 = 24_000.0;
/// Maximum time to wait for the output callback to fade to silence before stopping streams.
const STOP_FADE_WAIT: Duration = Duration::from_millis(40);
/// Maximum time to wait for a Bluetooth mic's first callback so HFP sample-rate negotiation
/// settles before reading the settled rate and opening the output stream.
const BT_SETTLE_WAIT: Duration = Duration::from_millis(350);

/// Whether a mic is a Bluetooth headset in the hands-free profile.
pub fn is_bluetooth_hfp(bluetooth: bool, rate: f64) -> bool {
    bluetooth && rate > 0.0 && rate <= HFP_MAX_RATE
}

/// Lightweight, `Send + Sync` health handle for watching a running [`LiveMonitor`] without
/// holding the monitor's mutex: tracks rate changes and input/output callback progress.
#[derive(Clone)]
pub struct MonitorHealth {
    rate_changed: Arc<AtomicBool>,
    shared: Arc<Shared>,
}

impl MonitorHealth {
    /// True if either the input or output device's sample rate changed mid-session.
    pub fn rate_changed(&self) -> bool {
        self.rate_changed.load(Acquire)
    }

    /// Cumulative `(input, output)` audio callback counts since monitoring started.
    pub fn cycles(&self) -> (u64, u64) {
        (
            self.shared.in_cycles.load(Relaxed),
            self.shared.out_cycles.load(Relaxed),
        )
    }
}

/// Live mic-to-speakers monitoring session. Starts muted until [`Self::unmute`] is called after
/// publication, and stops cleanly with a short fade-out when dropped.
pub struct LiveMonitor {
    // Field order is drop order: stop mic (producer) before output (consumer).
    _recorder: platform::sys::MonoRecorder,
    _player: platform::sys::Player,
    shared: Arc<Shared>,
    levels: Arc<Levels>,
    rate_changed: Arc<AtomicBool>,
    is_bluetooth_hfp: bool,
}

impl LiveMonitor {
    /// Starts live monitoring from `device_uid` (or the physical mic Oto would use) to the
    /// system's default output device. Blocks briefly while loading the model and opening
    /// streams; call off the UI thread.
    pub fn start(
        device_uid: Option<&str>,
        model: dsp::Model,
        cleaned: bool,
        strength: Strength,
        voice_preset: VoicePreset,
        cancel: &AtomicBool,
    ) -> Result<Self, String> {
        if cancel.load(Relaxed) {
            return Err("cancelled".into());
        }
        let uids = EngineOptions::default().uids();
        // With Oto Microphone as the default input, the engine captures from the physical default
        // it will restore; so does live monitoring.
        let last = crate::state::default_dir().and_then(|d| crate::state::remembered_input(&d));
        let uid = platform::sys::resolve_physical_input(&uids, device_uid, last.as_deref())
            .ok_or("no microphone found")?;
        if cancel.load(Relaxed) {
            return Err("cancelled".into());
        }

        // Load the DSP chain off the audio thread before opening hardware.
        let chain = dsp::Chain::with_model(model)?;
        if cancel.load(Relaxed) {
            return Err("cancelled".into());
        }

        let levels = Arc::new(Levels::default());
        levels.set(-120.0, -120.0);
        let shared = Arc::new(Shared::new(levels.clone(), None));
        shared.denoise.store(true, Relaxed);
        shared.raw_monitor.store(!cleaned, Relaxed);
        // Stay silent until the caller publishes the session and calls `unmute()`.
        shared.mute_output.store(true, Relaxed);
        shared
            .max_atten_bits
            .store(strength.max_attenuation_db().to_bits(), Relaxed);
        shared.voice_preset.store(voice_preset.to_u8(), Relaxed);

        // Open capture first and keep it continuously open through negotiation: closing and
        // reopening a Bluetooth mic can bounce the headset between A2DP and HFP after output opens.
        let (mut stage_tx, mut stage_rx) = rtrb::RingBuffer::<CaptureStage>::new(1);
        let seen = Arc::new(AtomicUsize::new(0));
        let seen_cb = seen.clone();
        let sh_in = shared.clone();
        let mut live_stage: Option<CaptureStage> = None;
        let callback = Box::new(move |mono: &[f32]| {
            if live_stage.is_none()
                && let Ok(stage) = stage_rx.pop()
            {
                live_stage = Some(stage);
            }
            if let Some(stage) = &mut live_stage {
                let mut at = 0;
                while at < mono.len() {
                    let n = (mono.len() - at).min(crate::pipeline::MAX_BLOCK);
                    stage.mono_mut()[..n].copy_from_slice(&mono[at..at + n]);
                    stage.process(n, 0);
                    at += n;
                }
                sh_in.in_cycles.fetch_add(1, Relaxed);
            }
            seen_cb.fetch_add(mono.len(), Release);
        });
        let mut recorder = platform::sys::MonoRecorder::start(&uid, cancel, callback)?;

        let bluetooth = platform::sys::is_bluetooth(&uid);
        if bluetooth {
            let deadline = Instant::now() + BT_SETTLE_WAIT;
            while seen.load(Acquire) == 0 && !cancel.load(Relaxed) && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            if cancel.load(Relaxed) {
                return Err("cancelled".into());
            }
        }

        // Read settled input rate and hardware buffer size while capture stays open.
        let in_rate =
            platform::sys::nominal_rate(&uid).ok_or("cannot read the microphone's rate")?;
        let in_frames = platform::sys::buffer_frames(&uid);
        let rate_changed = Arc::new(AtomicBool::new(false));
        recorder.watch_rate(rate_changed.clone())?;

        let (prod, cons) = rtrb::RingBuffer::<f32>::new(RING_CAPACITY);
        let cap_stage = CaptureStage::new(in_rate, chain, prod, shared.clone())?;

        if cancel.load(Acquire) {
            return Err("cancelled".into());
        }

        let sh_out = shared.clone();
        let sh_out_cb = shared.clone();
        let player =
            platform::sys::Player::start(rate_changed.clone(), move |out_rate, out_frames| {
                let target = target_fill(in_frames, in_rate, out_frames, out_rate);
                let mut stage = OutputStage::new(cons, out_rate, target, sh_out)?;
                Ok(Box::new(move |out: &mut [f32]| {
                    stage.render(out);
                    sh_out_cb.out_cycles.fetch_add(1, Relaxed);
                }))
            })?;

        // Check cancellation and verify the input device's rate didn't shift before handing off.
        if cancel.load(Acquire) {
            return Err("cancelled".into());
        }
        let now_in = platform::sys::nominal_rate(&uid)
            .ok_or("the microphone was disconnected; try again")?;
        if (now_in - in_rate).abs() > 1.0 || rate_changed.load(Acquire) {
            return Err("the microphone's sample rate changed; try again".into());
        }

        // Hand CaptureStage to the running capture callback (lock-free).
        let _ = stage_tx.push(cap_stage);

        let hfp = is_bluetooth_hfp(bluetooth, in_rate);
        Ok(Self {
            _recorder: recorder,
            _player: player,
            shared,
            levels,
            rate_changed,
            is_bluetooth_hfp: hfp,
        })
    }

    /// Fades output in once the session has been published (canceled startups stay silent).
    pub fn unmute(&self) {
        self.shared.mute_output.store(false, Release);
    }

    /// Live-toggle between cleaned (full DSP chain) and raw pre-DSP mic input, lock-free.
    pub fn set_cleaned(&self, cleaned: bool) {
        self.shared.raw_monitor.store(!cleaned, Release);
    }

    /// Live-update noise-cancellation strength, lock-free.
    pub fn set_strength(&self, strength: Strength) {
        self.shared
            .max_atten_bits
            .store(strength.max_attenuation_db().to_bits(), Release);
    }

    /// Live-update the Voice Enhancer preset, lock-free.
    pub fn set_voice_preset(&self, preset: VoicePreset) {
        self.shared.voice_preset.store(preset.to_u8(), Release);
    }

    /// Live peak levels (raw input and output) updated on the capture callback.
    pub fn levels(&self) -> Arc<Levels> {
        self.levels.clone()
    }

    /// Handle for monitoring device sample-rate changes and callback stalls.
    pub fn health(&self) -> MonitorHealth {
        MonitorHealth {
            rate_changed: self.rate_changed.clone(),
            shared: self.shared.clone(),
        }
    }

    /// Whether the monitored microphone is running in Bluetooth hands-free (narrowband) mode.
    pub fn is_bluetooth_hfp(&self) -> bool {
        self.is_bluetooth_hfp
    }
}

impl Drop for LiveMonitor {
    fn drop(&mut self) {
        // Ask the output callback to fade to silence so stopping hardware IO doesn't click.
        self.shared.stop_fade.store(STOP_FADE_REQUESTED, Release);
        let deadline = Instant::now() + STOP_FADE_WAIT;
        while self.shared.stop_fade.load(Acquire) != STOP_FADE_DONE && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::signal::rms;

    #[test]
    fn hfp_is_bluetooth_at_a_narrowband_rate() {
        assert!(is_bluetooth_hfp(true, 16_000.0));
        assert!(is_bluetooth_hfp(true, 8_000.0));
        assert!(is_bluetooth_hfp(true, 24_000.0));
        assert!(
            !is_bluetooth_hfp(true, 48_000.0),
            "AirPods in A2DP-only use"
        );
        assert!(
            !is_bluetooth_hfp(false, 16_000.0),
            "a USB headset at 16 kHz"
        );
        assert!(!is_bluetooth_hfp(true, 0.0));
    }

    #[test]
    fn live_monitor_pipeline_original_is_pre_dsp_and_cleaned_runs_chain() {
        let levels = Arc::new(Levels::default());
        let shared = Arc::new(Shared::new(levels.clone(), None));
        shared.denoise.store(true, Relaxed);
        // Original mode: raw_monitor bypasses HPF, denoiser, Voice Enhancer and limiter.
        shared.raw_monitor.store(true, Relaxed);
        let (prod, cons) = rtrb::RingBuffer::<f32>::new(RING_CAPACITY);
        let chain = dsp::Chain::with_model(dsp::Model::Oto1LiteClean).unwrap();
        let mut cap = CaptureStage::new(48_000.0, chain, prod, shared.clone()).unwrap();
        // Use a large 512-frame output buffer to exercise real target_fill sizing too.
        let target = target_fill(256, 48_000.0, 512, 48_000.0);
        let mut out = OutputStage::new(cons, 48_000.0, target, shared.clone()).unwrap();

        // A 40 Hz rumble sits well below the chain's 80 Hz high-pass filter: Original passes
        // it through at full level; Cleaned removes it.
        let mut sample_idx = 0usize;
        let next_rumble = |idx: &mut usize, n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    let s = 0.25 * (std::f32::consts::TAU * 40.0 * *idx as f32 / 48_000.0).sin();
                    *idx += 1;
                    s
                })
                .collect()
        };
        let mut rendered = vec![0.0f32; 512];
        let mut raw_rms = 0.0f32;
        for _ in 0..25 {
            let chunk = next_rumble(&mut sample_idx, 512);
            cap.mono_mut()[..512].copy_from_slice(&chunk);
            cap.process(512, 0);
            out.render(&mut rendered);
            raw_rms = rms(&rendered);
        }
        assert!(
            raw_rms > 0.14,
            "Original mode must pass pre-DSP 40 Hz signal without HPF (got rms {raw_rms})"
        );
        assert_eq!(levels.raw(), levels.clean());

        // Switch live to Cleaned + Strong + Warm; 40 Hz rumble is removed by the chain.
        shared.raw_monitor.store(false, Release);
        shared
            .max_atten_bits
            .store(Strength::Strong.max_attenuation_db().to_bits(), Release);
        shared
            .voice_preset
            .store(VoicePreset::Warm.to_u8(), Release);
        let mut clean_rms = raw_rms;
        for _ in 0..30 {
            let chunk = next_rumble(&mut sample_idx, 512);
            cap.mono_mut()[..512].copy_from_slice(&chunk);
            cap.process(512, 0);
            out.render(&mut rendered);
            clean_rms = rms(&rendered);
        }
        assert!(
            clean_rms < raw_rms * 0.25,
            "Cleaned mode should remove 40 Hz rumble (raw {raw_rms}, clean {clean_rms})"
        );
        assert_eq!(shared.underruns.load(Relaxed), 0);

        // Switching Cleaned -> Original -> Cleaned resets the chain's buffered audio so a loud
        // tone buffered before Original never replays when resuming Cleaned with silence.
        let loud_tone: Vec<f32> = (0..512)
            .map(|i| 0.5 * (std::f32::consts::TAU * 600.0 * i as f32 / 48_000.0).sin())
            .collect();
        for _ in 0..8 {
            cap.mono_mut()[..512].copy_from_slice(&loud_tone);
            cap.process(512, 0);
            out.render(&mut rendered);
        }
        shared.raw_monitor.store(true, Release);
        let silence = [0.0f32; 512];
        for _ in 0..6 {
            cap.mono_mut()[..512].copy_from_slice(&silence);
            cap.process(512, 0);
            out.render(&mut rendered);
        }
        // Resume Cleaned with silence: buffered pre-Original tone must not replay.
        shared.raw_monitor.store(false, Release);
        let mut peak_after_resume = 0.0f32;
        for _ in 0..6 {
            cap.mono_mut()[..512].copy_from_slice(&silence);
            cap.process(512, 0);
            out.render(&mut rendered);
            peak_after_resume = rendered
                .iter()
                .fold(peak_after_resume, |m, v| m.max(v.abs()));
        }
        assert!(
            peak_after_resume < 1e-4,
            "stale pre-Original audio replayed after resuming Cleaned: peak {peak_after_resume}"
        );

        // Graceful stop fade reaches STOP_FADE_DONE.
        shared.stop_fade.store(STOP_FADE_REQUESTED, Release);
        for _ in 0..10 {
            out.render(&mut rendered);
            if shared.stop_fade.load(Acquire) == STOP_FADE_DONE {
                break;
            }
        }
        assert_eq!(shared.stop_fade.load(Acquire), STOP_FADE_DONE);
    }
}
