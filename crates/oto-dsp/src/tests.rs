use super::*;
use crate::signal::{db, noisy_speech, pink_noise, rms, sine, speech_like, white_noise};

const SR: usize = SAMPLE_RATE as usize;

#[test]
fn odd_block_sizes_come_out_delayed_by_exactly_one_frame() {
    let mut a = FrameAdapter::new(Passthrough::new(480));
    let input: Vec<f32> = (0..5000).map(|i| i as f32).collect();
    let mut output = vec![0.0; input.len()];
    let mut at = 0;
    for block in [1, 7, 128, 479, 480, 481, 1024, 2300].iter().cycle() {
        if at == input.len() {
            break;
        }
        let end = (at + block).min(input.len());
        a.process(&input[at..end], &mut output[at..end]);
        at = end;
    }
    assert_eq!(a.latency(), 480);
    assert!(output[..480].iter().all(|&s| s == 0.0));
    assert_eq!(&output[480..], &input[..input.len() - 480]);
}

#[test]
fn reset_clears_the_tail() {
    let mut a = FrameAdapter::new(Passthrough::new(4));
    let mut out = [0.0; 6];
    a.process(&[1.0; 6], &mut out);
    a.reset();
    a.process(&[0.0; 6], &mut out);
    assert_eq!(out, [0.0; 6]);
}

#[test]
fn in_place_matches_out_of_place() {
    let input: Vec<f32> = (0..3000).map(|i| (i as f32 * 0.37).sin()).collect();
    let mut a = FrameAdapter::new(Passthrough::new(480));
    let mut b = FrameAdapter::new(Passthrough::new(480));
    let mut out = vec![0.0; input.len()];
    a.process(&input, &mut out);
    let mut buf = input.clone();
    b.process_in_place(&mut buf);
    assert_eq!(out, buf);
}

/// Steady-state gain of the high-pass at `freq`, in dB.
fn hp_gain_db(freq: f32) -> f32 {
    let mut hp = HighPass::new(SR as f64, HIGH_PASS_HZ as f64);
    let mut x = sine(freq, 0.5, SR * 2);
    let reference = rms(&x[SR..]);
    hp.process(&mut x);
    db(rms(&x[SR..]) / reference)
}

#[test]
fn high_pass_kills_20_hz_and_passes_1_khz() {
    let g20 = hp_gain_db(20.0);
    let g80 = hp_gain_db(80.0);
    let g1k = hp_gain_db(1000.0);
    assert!(g20 < -40.0, "20 Hz: {g20:.1} dB");
    assert!((g80 + 3.0).abs() < 0.3, "80 Hz corner: {g80:.2} dB");
    assert!(g1k.abs() < 0.05, "1 kHz: {g1k:.3} dB");
}

#[test]
fn high_pass_removes_dc_and_settles_to_exact_zero() {
    let mut hp = HighPass::new(SR as f64, 80.0);
    let mut x = vec![0.3; SR];
    hp.process(&mut x);
    assert!(x[SR - 1].abs() < 1e-6);
    let mut z = vec![0.0; SR];
    hp.process(&mut z);
    assert_eq!(
        z[SR - 1],
        0.0,
        "state must flush so digital silence stays digital silence"
    );
}

#[test]
fn limiter_never_exceeds_ceiling_on_hot_signal() {
    let mut lim = Limiter::new(SR as f32, -1.0, 50.0);
    let ceiling = lim.ceiling();
    // +12 dBFS sine plus noise bursts and a few non-finite samples.
    let mut x: Vec<f32> = sine(440.0, 4.0, SR)
        .iter()
        .zip(white_noise(3.0, SR, 9))
        .map(|(s, n)| s + n)
        .collect();
    x[100] = f32::NAN;
    x[200] = f32::INFINITY;
    lim.process(&mut x);
    let peak = x.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    assert!(x.iter().all(|s| s.is_finite()));
    assert!(peak <= ceiling, "peak {peak} over ceiling {ceiling}");
    assert!(
        peak > ceiling * 0.99,
        "hot signal should be pushed to the ceiling"
    );
}

#[test]
fn limiter_leaves_quiet_signal_alone() {
    let mut lim = Limiter::new(SR as f32, -1.0, 50.0);
    let x = sine(1000.0, 0.5, SR / 10);
    let mut y = x.clone();
    lim.process(&mut y);
    assert_eq!(x, y);
}

#[test]
fn chain_output_never_exceeds_ceiling() {
    let ceiling = 10f32.powf(LIMITER_CEILING_DB / 20.0);
    for enabled in [true, false] {
        let mut chain = Chain::new();
        chain.set_enabled(enabled);
        let mut x: Vec<f32> = speech_like(SR * 2, 3).iter().map(|s| s * 8.0).collect();
        for block in x.chunks_mut(256) {
            chain.process(block);
        }
        let peak = x.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak <= ceiling, "enabled={enabled}: peak {peak}");
    }
}

/// `x` through the chain's high-pass alone: the reference for "how much did denoising remove".
fn high_passed(x: &[f32]) -> Vec<f32> {
    let mut y = x.to_vec();
    HighPass::new(SR as f64, HIGH_PASS_HZ as f64).process(&mut y);
    y
}

fn run_chain(chain: &mut Chain, input: &[f32], block: usize) -> Vec<f32> {
    let mut x = input.to_vec();
    for b in x.chunks_mut(block) {
        chain.process(b);
    }
    x
}

#[test]
fn rnnoise_chain_removes_room_noise() {
    // A -50 dBFS pink noise floor, typical of a laptop mic in a quiet room. RNNoise on noise
    // *alone* is uneven (its VAD sometimes latches onto it), so judge it over several takes.
    let reductions: Vec<f32> = [3, 11, 12, 99]
        .into_iter()
        .map(|seed| {
            let mut chain = Chain::with_model(Model::RNNoise).unwrap();
            chain.set_max_attenuation_db(f32::INFINITY);
            let noise = pink_noise(0.003, SR * 4, seed);
            let out = run_chain(&mut chain, &noise, 480);
            // Skip two seconds while the model converges.
            db(rms(&out[2 * SR..]) / rms(&high_passed(&noise)[2 * SR..]))
        })
        .collect();
    let mean = reductions.iter().sum::<f32>() / reductions.len() as f32;
    assert!(mean < -20.0, "pink noise reduced by {reductions:?} dB");
    assert!(reductions.iter().all(|&r| r < -5.0), "{reductions:?}");
}

/// RNNoise is erratic on flat full-band white noise *alone* (anywhere from 1 to 40 dB of
/// reduction depending on level: it looks like a sustained fricative). With speech present it
/// tracks it properly, which is the case that matters.
#[test]
fn rnnoise_chain_removes_white_noise_and_keeps_speech_like_signal() {
    let mut chain = Chain::with_model(Model::RNNoise).unwrap();
    chain.set_max_attenuation_db(f32::INFINITY);
    let speech = speech_like(SR * 4, 5);
    let noise = white_noise(0.05, SR * 4, 6);
    let noisy: Vec<f32> = speech.iter().zip(&noise).map(|(s, n)| s + n).collect();

    let clean_out = run_chain(&mut chain, &speech, 480);
    chain.reset();
    let noisy_out = run_chain(&mut chain, &noisy, 480);

    let lat = chain.latency();
    let kept = db(rms(&clean_out[SR + lat..]) / rms(&speech[SR..speech.len() - lat]));
    assert!(kept > -4.0, "speech-like signal lost {kept:.1} dB");

    // SNR improvement: residual against the (identically processed) clean signal.
    let in_snr = db(rms(&speech[SR..]) / rms(&noise[SR..]));
    let resid: Vec<f32> = noisy_out[SR..]
        .iter()
        .zip(&clean_out[SR..])
        .map(|(a, b)| a - b)
        .collect();
    let out_snr = db(rms(&clean_out[SR..]) / rms(&resid));
    assert!(
        out_snr > in_snr + 8.0,
        "SNR {in_snr:.1} dB -> {out_snr:.1} dB"
    );
}

#[test]
fn strength_limits_attenuation() {
    let noise = pink_noise(0.003, SR * 4, 12);
    let reference = high_passed(&noise);
    let mut reductions = Vec::new();
    for limit in [12.0, 24.0, f32::INFINITY] {
        let mut chain = Chain::new();
        chain.set_max_attenuation_db(limit);
        let out = run_chain(&mut chain, &noise, 480);
        let r = -db(rms(&out[2 * SR..]) / rms(&reference[2 * SR..]));
        assert!(r <= limit + 0.5, "limit {limit} dB, attenuated {r:.1} dB");
        reductions.push(r);
    }
    assert!(
        reductions[0] > 11.0,
        "Light should still reduce: {reductions:?}"
    );
    assert!(
        reductions[0] < reductions[1] && reductions[1] < reductions[2],
        "{reductions:?}"
    );
}

#[test]
fn disabled_chain_is_transparent_above_the_high_pass_and_runs_no_inference() {
    for model in Model::ALL.into_iter().filter(|m| m.available()) {
        let mut chain = Chain::with_model(model).unwrap();
        chain.set_enabled(false);
        let before = chain.inference_frames();
        for freq in [200.0, 1000.0, 5000.0, 15000.0] {
            let x = sine(freq, 0.25, SR * 2);
            let y = run_chain(&mut chain, &x, 333);
            let g = db(rms(&y[SR..]) / rms(&x[SR..]));
            assert!(g.abs() < 0.1, "{model:?} {freq} Hz: {g:.3} dB");
        }
        assert_eq!(
            chain.inference_frames(),
            before,
            "{model:?} ran inference while disabled"
        );
    }
}

#[test]
fn disabled_chain_is_a_pure_delay_after_the_high_pass() {
    let mut chain = Chain::new();
    chain.set_enabled(false);
    let x = noisy_speech(SR, 4);
    let y = run_chain(&mut chain, &x, 100);
    let mut hp = HighPass::new(SR as f64, HIGH_PASS_HZ as f64);
    let mut want = x.clone();
    hp.process(&mut want);
    let lat = chain.latency();
    assert!(y[..lat].iter().all(|&s| s == 0.0));
    for (a, b) in y[lat..].iter().zip(&want) {
        assert!((a - b).abs() < 1e-6);
    }
}

/// Delay of `y` relative to `x` by brute-force cross-correlation over `0..max_lag`.
fn measured_delay(x: &[f32], y: &[f32], max_lag: usize) -> usize {
    let span = SR / 2..x.len() - max_lag;
    (0..max_lag)
        .max_by(|&a, &b| {
            let c = |lag: usize| {
                span.clone()
                    .map(|i| x[i] as f64 * y[i + lag] as f64)
                    .sum::<f64>()
            };
            c(a).total_cmp(&c(b))
        })
        .unwrap()
}

#[test]
fn reported_latency_matches_measured_delay() {
    for model in Model::ALL.into_iter().filter(|m| m.available()) {
        let mut chain = Chain::with_model(model).unwrap();
        let x = speech_like(SR * 2, 21);
        let y = run_chain(&mut chain, &x, 480);
        let d = measured_delay(&x, &y, 4000);
        let lat = chain.latency();
        assert!(
            d.abs_diff(lat) <= 2,
            "{model:?}: reported {lat}, measured {d}"
        );
        chain.set_enabled(false);
    }
}

#[test]
fn latency_is_the_same_enabled_or_disabled() {
    let mut chain = Chain::with_model(Model::RNNoise).unwrap();
    let on = chain.latency();
    chain.set_enabled(false);
    assert_eq!(chain.latency(), on);
    assert_eq!(on, 960, "RNNoise: 10 ms buffering + 10 ms window overlap");
}

#[test]
fn block_size_does_not_change_output() {
    let x = noisy_speech(SR * 2, 8);
    let mut big = Chain::new();
    let want = run_chain(&mut big, &x, x.len());

    let mut small = Chain::new();
    let mut y = x.clone();
    let mut at = 0;
    for block in [1, 7, 64, 128, 333, 479, 480, 481, 1024, 4096]
        .iter()
        .cycle()
    {
        if at == y.len() {
            break;
        }
        let end = (at + block).min(y.len());
        small.process(&mut y[at..end]);
        at = end;
    }
    assert_eq!(want, y);
}

#[test]
fn digital_silence_skips_inference_and_stays_silent() {
    let mut chain = Chain::new();
    let speech = noisy_speech(SR / 2, 2);
    run_chain(&mut chain, &speech, 480);
    let after_speech = chain.inference_frames();
    // A second of zeros: a few frames to flush the tails, then nothing.
    let out = run_chain(&mut chain, &vec![0.0; SR], 480);
    let used = chain.inference_frames() - after_speech;
    assert!(used < 30, "ran {used} frames on silence");
    assert!(out[SR / 2..].iter().all(|&s| s == 0.0));
    // And it comes back.
    run_chain(&mut chain, &speech, 480);
    assert!(chain.inference_frames() > after_speech + used + 40);
}

#[test]
fn toggling_is_click_free() {
    let mut chain = Chain::new();
    chain.set_max_attenuation_db(f32::INFINITY);
    let x = sine(440.0, 0.3, SR * 2);
    let mut y = x.clone();
    let mut max_jump = 0.0f32;
    let mut prev = 0.0f32;
    for (i, block) in y.chunks_mut(240).enumerate() {
        if i % 20 == 10 {
            chain.set_enabled(!chain.enabled());
        }
        chain.process(block);
        for &s in block.iter() {
            if i > 100 {
                max_jump = max_jump.max((s - prev).abs());
            }
            prev = s;
        }
    }
    // A 440 Hz sine at 0.3 moves at most 0.3 * 2π * 440 / 48000 ≈ 0.017 per sample.
    assert!(max_jump < 0.05, "max sample-to-sample jump {max_jump}");
}

#[test]
fn unavailable_model_is_an_error_not_a_panic() {
    if !Model::DeepFilterNet3.available() {
        assert!(Chain::with_model(Model::DeepFilterNet3).is_err());
        assert!(try_bench(Model::DeepFilterNet3, 0.1).is_err());
    }
}

#[test]
fn bench_reports_sane_numbers() {
    let r = bench(Model::RNNoise, 0.5);
    assert_eq!(r.frames, 50);
    assert!(r.p50_us > 0.0 && r.p50_us <= r.p99_us && r.p99_us <= r.max_us);
    assert!(r.p99_us <= r.p999_us && r.p999_us <= r.max_us);
    assert!(r.realtime_factor > 1.0, "{r}");
    assert_eq!(r.latency_ms, 20.0);
    assert_eq!(r.latency_samples, 960);
}

/// Regression: DFN3 must load in the default (debug) test profile. tract-core's
/// debug-assertion-only graph check rejected the compiled model ("running pass codegen ...
/// duplicate name /convt3/Conv.bias") until the root Cargo.toml turned tract's debug assertions
/// off. If this fails after a tract bump or a profile change, look there first.
#[cfg(feature = "dfn3")]
#[test]
fn dfn3_loads_and_runs_in_debug_builds() {
    let mut model = DeepFilterNet3::new().unwrap_or_else(|e| panic!("DFN3 failed to load: {e}"));
    let n = model.frame_size();
    assert_eq!(n, 480);
    let input = noisy_speech(n * 20, 3);
    let mut out = vec![0.0; n];
    let mut energy = 0.0;
    for frame in input.chunks_exact(n) {
        model.process_frame(frame, &mut out);
        assert!(out.iter().all(|s| s.is_finite()));
        energy += out.iter().map(|s| s * s).sum::<f32>();
    }
    assert!(energy > 0.0, "DFN3 produced only silence for noisy speech");
}

/// DFN3 outputs digital silence for noise alone and passes clean speech untouched. Its gain on
/// *synthetic* noisy speech is not a fair quality measure (it reshapes the synthetic harmonics
/// it does not recognise as voice), so quality is left to the real-speech harness in tools/eval.
#[cfg(feature = "dfn3")]
#[test]
fn dfn3_removes_noise_keeps_speech_and_limits_natively() {
    let speech = speech_like(SR * 4, 5);
    let mut chain = Chain::with_model(Model::DeepFilterNet3).unwrap();
    chain.set_max_attenuation_db(f32::INFINITY);
    let out = run_chain(&mut chain, &speech, 480);
    let lat = chain.latency();
    let kept = db(rms(&out[SR + lat..]) / rms(&speech[SR..speech.len() - lat]));
    assert!(
        kept > -2.0,
        "DFN3 lost {kept:.1} dB of clean speech-like signal"
    );

    let pink = pink_noise(0.003, SR * 4, 12);
    let reference = high_passed(&pink);
    for limit in [12.0, 24.0, f32::INFINITY] {
        let mut chain = Chain::with_model(Model::DeepFilterNet3).unwrap();
        chain.set_max_attenuation_db(limit);
        let out = run_chain(&mut chain, &pink, 480);
        let r = -db(rms(&out[2 * SR..]) / rms(&reference[2 * SR..]));
        if limit.is_finite() {
            assert!(
                r <= limit + 0.5 && r > limit - 3.0,
                "limit {limit}: attenuated {r:.1} dB"
            );
        } else {
            assert!(r > 40.0, "unlimited: attenuated only {r:.1} dB");
        }
    }
}

/// DPDFNet-2 and FastEnhancer-S on their own: real output (not silence or the dry signal),
/// strong suppression of noise, and `reset` restoring the exact starting state.
#[cfg(feature = "onnx")]
#[test]
fn onnx_models_denoise_and_reset_to_the_same_output() {
    let mut models: Vec<Box<dyn Denoiser>> = vec![Box::new(DpdfNet::new().unwrap())];
    #[cfg(feature = "fastenhancer")]
    models.push(Box::new(FastEnhancer::new().unwrap()));
    let run = |m: &mut Box<dyn Denoiser>, x: &[f32]| {
        let n = m.frame_size();
        let mut out = vec![0.0; x.len() / n * n];
        for (i, o) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            m.process_frame(i, o);
        }
        out
    };
    let noise = pink_noise(0.02, SR * 3, 7);
    let speech = noisy_speech(SR * 3, 3);
    for (i, m) in models.iter_mut().enumerate() {
        // The dry signal would be 0 dB; both models do far better on this steady noise.
        let out = run(m, &noise);
        let r = -db(rms(&out[SR..]) / rms(&noise[SR..out.len()]));
        eprintln!("model {i}: pink noise attenuated {r:.1} dB");
        assert!(r > 6.0, "model {i}: noise attenuated only {r:.1} dB");
        m.reset();
        let first = run(m, &speech);
        assert!(rms(&first[SR..]) > 1e-3, "no output on noisy speech");
        assert!(first.iter().all(|v| v.is_finite()));
        m.reset();
        assert_eq!(
            first,
            run(m, &speech),
            "reset does not restore the start state"
        );
    }
}

/// Prints the bake-off numbers. `cargo test -p oto-dsp --release [--features dfn3] -- --ignored --nocapture bench_all`
#[test]
#[ignore]
fn bench_all() {
    for model in Model::ALL.into_iter().filter(|m| m.available()) {
        println!("{}", bench(model, 20.0));
    }
}

#[test]
fn biquad_recovers_from_non_finite_input() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut f = filters::Biquad::high_pass(SR as f64, 80.0, 0.707);
        let mut clean = f.clone();
        for i in 0..100 {
            f.tick((i as f64 * 0.1).sin());
        }
        assert_eq!(f.tick(bad), 0.0);
        // From here it behaves like a freshly reset filter.
        for i in 0..1000 {
            let x = (i as f64 * 0.1).sin();
            assert_eq!(f.tick(x), clean.tick(x));
        }
    }
}

#[test]
fn sanitize_zeroes_non_finite_and_clamps() {
    let mut x = [0.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e30, 1e30];
    sanitize(&mut x);
    assert_eq!(x, [0.5, 0.0, 0.0, 0.0, -MAX_INPUT, MAX_INPUT]);
}

/// One NaN or infinity from a glitching device must not silence the chain for good.
#[test]
fn full_chain_recovers_after_nan_and_inf() {
    for enabled in [true, false] {
        let input = noisy_speech(SR * 4, 5);
        let mut reference = Chain::with_model(Model::RNNoise).unwrap();
        reference.set_enabled(enabled);
        let want = run_chain(&mut reference, &input, 256);

        let mut bad = input.clone();
        bad[SR] = f32::NAN;
        bad[SR + SR / 2] = f32::INFINITY;
        bad[SR + SR / 2 + 1] = f32::NEG_INFINITY;
        bad[SR + SR / 2 + 2] = f32::MAX;
        let mut chain = Chain::with_model(Model::RNNoise).unwrap();
        chain.set_enabled(enabled);
        let got = run_chain(&mut chain, &bad, 256);

        assert!(got.iter().all(|s| s.is_finite()), "output stays finite");
        let c = chain.limiter.ceiling();
        assert!(
            got.iter().all(|s| s.abs() <= c),
            "output stays under the ceiling"
        );
        // Half a second after the last bad sample the chain is back to normal audio.
        let tail = 2 * SR + SR / 2..;
        let (g, w) = (rms(&got[tail.clone()]), rms(&want[tail]));
        assert!(w > 1e-3, "reference has signal ({w})");
        assert!(
            db(g / w).abs() < 1.0,
            "enabled={enabled}: level after recovery {g} vs reference {w}"
        );
    }
}

/// A "perfect" isolating model: its output is exact silence. Anything audible coming out of a
/// fail-closed chain around it can only be the raw input leaking.
struct Silencer {
    frame: usize,
    latency: usize,
}

impl Denoiser for Silencer {
    fn frame_size(&self) -> usize {
        self.frame
    }
    fn latency(&self) -> usize {
        self.latency
    }
    fn process_frame(&mut self, _input: &[f32], output: &mut [f32]) {
        output.fill(0.0);
    }
}

fn silencer_chain(model: Model) -> Chain {
    Chain::with_denoiser(
        model,
        Box::new(Silencer {
            frame: 384,
            latency: 2014,
        }),
    )
}

/// Voice Isolation fails closed in the chain: no strength floor, no dry signal during warm-up
/// or the enable ramp. Only an explicit bypass plays the input.
#[test]
fn isolating_chain_never_mixes_in_the_dry_signal_while_enabled() {
    assert!(
        Model::Nearfield.is_isolating()
            && Model::Oto1Isolate.is_isolating()
            && Model::Oto1LiteIsolate.is_isolating()
    );
    let isolating: Vec<Model> = Model::ALL
        .into_iter()
        .filter(|m| m.is_isolating())
        .collect();
    assert_eq!(
        isolating,
        [Model::Nearfield, Model::Oto1Isolate, Model::Oto1LiteIsolate]
    );
    let loud: Vec<f32> = speech_like(SR * 3, 11).iter().map(|s| s * 0.5).collect();
    for (model, db) in isolating
        .iter()
        .flat_map(|&m| [12.0, 24.0, f32::INFINITY].map(|db| (m, db)))
    {
        let mut chain = silencer_chain(model);
        assert!(chain.is_fail_closed());
        chain.set_max_attenuation_db(db);
        // Fresh start, then bypass → enable (warm-up) twice, at odd block sizes.
        let mut out = run_chain(&mut chain, &loud[..SR], 333);
        assert!(
            out.iter().all(|&s| s == 0.0),
            "{model:?} {db} dB: leak at start-up"
        );
        chain.set_enabled(false);
        let bypassed = run_chain(&mut chain, &loud[SR..2 * SR], 333);
        assert!(rms(&bypassed[SR / 2..]) > 0.01, "bypass plays the input");
        chain.set_enabled(true);
        out = run_chain(&mut chain, &loud[2 * SR..], 333);
        assert!(
            out.iter().all(|&s| s == 0.0),
            "{model:?} {db} dB: dry signal in the enable ramp or warm-up"
        );
    }
    // The same model reported as non-isolating leaks at Light (its 12 dB dry floor): the check
    // above would catch a regression.
    let mut chain = silencer_chain(Model::DeepFilterNet3);
    assert!(!chain.is_fail_closed());
    chain.set_max_attenuation_db(12.0);
    let out = run_chain(&mut chain, &loud, 480);
    assert!(rms(&out[SR..]) > 0.01);
}

/// Real Nearfield in the chain: an injected inference error is exact silence downstream too.
#[cfg(feature = "nearfield")]
#[test]
fn nearfield_chain_fails_closed_on_inference_errors() {
    let mut chain = Chain::with_model(Model::Nearfield).unwrap();
    assert!(chain.is_fail_closed());
    assert_eq!(chain.latency(), 384 + Nearfield::LATENCY);
    let x: Vec<f32> = speech_like(SR * 3, 4).iter().map(|s| s * 0.5).collect();
    let mut y = x.clone();
    let lat = chain.latency();
    for (k, b) in y.chunks_mut(384).enumerate() {
        if k == 120 {
            assert!(chain.inject_inference_error(20));
        }
        chain.process(b);
    }
    assert!(
        rms(&y[lat + SR..]) > 1e-3,
        "Nearfield passes the lone voice"
    );
    // Frames 120..140 failed; the adapter emits each frame's output during the next block.
    let (from, to) = (121 * 384, 141 * 384);
    assert!(
        y[from..to].iter().all(|&s| s == 0.0),
        "audio during failed inference"
    );
}

/// DPDFNet-2 matches Ceva's streaming reference where it can be checked without their code:
/// the delay is exactly `HOP * 5` (upstream `ATTN_LIMIT_NOISY_FRAME_OFFSET`), `reset` restores
/// bit-identical output, and moving the strength mid-stream ramps without clicks.
#[cfg(feature = "onnx")]
#[test]
fn dpdfnet_delay_reset_and_strength_ramps() {
    let mut m = DpdfNet::new().unwrap();
    assert_eq!(m.latency(), 2400);
    // Delay by cross-correlation on speech-like audio (the model keeps it).
    let x = speech_like(SR * 2, 21);
    let mut y = vec![0.0; x.len()];
    for (i, o) in x
        .as_chunks::<480>()
        .0
        .iter()
        .zip(y.as_chunks_mut::<480>().0.iter_mut())
    {
        m.process_frame(i, o);
    }
    let d = measured_delay(&x, &y, 4000);
    assert!(d.abs_diff(2400) <= 2, "DPDFNet-2 delay {d}");
    m.reset();
    let mut again = vec![0.0; x.len()];
    for (i, o) in x
        .as_chunks::<480>()
        .0
        .iter()
        .zip(again.as_chunks_mut::<480>().0.iter_mut())
    {
        m.process_frame(i, o);
    }
    assert_eq!(y, again, "reset does not restore the start state");

    // Light → Balanced → Strong, a second each, on noise alone: once settled, each stricter
    // strength is several dB quieter (a chain that ignored strength changes would not be).
    let set = |c: &mut Chain, k: usize| match k {
        0 => c.set_max_attenuation_db(12.0),
        100 => c.set_max_attenuation_db(24.0),
        200 => c.set_max_attenuation_db(f32::INFINITY),
        _ => {}
    };
    let noise = pink_noise(0.05, SR * 3, 5);
    let mut chain = Chain::with_model(Model::DpdfNet).unwrap();
    let mut out = noise.clone();
    for (k, b) in out.chunks_mut(480).enumerate() {
        set(&mut chain, k);
        chain.process(b);
    }
    // The last half of each second (past the chain's 50 ms delay and the ramp).
    let settled = |sec: usize| db(rms(&out[sec * SR + SR / 2..(sec + 1) * SR]));
    let (light, balanced, strong) = (settled(0), settled(1), settled(2));
    assert!(
        balanced < light - 4.0 && strong < balanced - 4.0,
        "noise level by strength: light {light:.1}, balanced {balanced:.1}, strong {strong:.1} dB"
    );

    // The same switches on a steady tone plus noise: around each one, the largest sample step
    // stays at what the signal itself does at a fixed strength.
    let tone = sine(300.0, 0.2, SR * 3);
    let noise = pink_noise(0.01, SR * 3, 3);
    let x: Vec<f32> = tone.iter().zip(&noise).map(|(a, b)| a + b).collect();
    let mut reference = Chain::with_model(Model::DpdfNet).unwrap();
    let want = run_chain(&mut reference, &x, 480);
    let mut chain = Chain::with_model(Model::DpdfNet).unwrap();
    let mut out = x.clone();
    for (k, b) in out.chunks_mut(480).enumerate() {
        set(&mut chain, k);
        chain.process(b);
    }
    let step = |v: &[f32]| v.windows(2).fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()));
    let lat = chain.latency();
    for k in [100usize, 200] {
        // From the switch's block until well after it reaches the output.
        let w = k * 480..(k * 480 + lat + 3 * 480).min(x.len());
        let (got, base) = (step(&out[w.clone()]), step(&want[w]));
        assert!(
            got < base * 1.5 + 0.005,
            "strength switch at block {k} clicks: {got} vs {base}"
        );
    }
}

#[test]
fn default_model_follows_features() {
    let want = if cfg!(oto1_embedded) {
        Model::Oto1Clean
    } else if cfg!(feature = "dfn3") {
        Model::DeepFilterNet3
    } else {
        Model::RNNoise
    };
    assert_eq!(Model::default(), want);
    assert!(Model::default().available());
    assert_eq!(Chain::new().model(), want);
    assert_eq!(Model::Oto1Clean.available(), cfg!(oto1_embedded));
    assert_eq!(Model::Oto1Isolate.available(), cfg!(oto1_embedded));
    assert_eq!(Model::Oto1LiteClean.available(), cfg!(oto1_embedded));
    assert_eq!(Model::Oto1LiteIsolate.available(), cfg!(oto1_embedded));
    assert_eq!(Model::Oto1Clean.name(), "Oto-1 Clean");
    assert_eq!(Model::Oto1Isolate.name(), "Oto-1 Isolate");
    assert_eq!(Model::Oto1LiteClean.name(), "Oto-1 Lite Clean");
    assert_eq!(Model::Oto1LiteIsolate.name(), "Oto-1 Lite Isolate");
    assert!(!Model::Oto1Clean.is_isolating());
    assert!(!Model::Oto1LiteClean.is_isolating());
    if !cfg!(oto1_embedded) {
        assert!(Chain::with_model(Model::Oto1Clean).is_err());
        assert!(Chain::with_model(Model::Oto1Isolate).is_err());
        assert!(Chain::with_model(Model::Oto1LiteClean).is_err());
        assert!(Chain::with_model(Model::Oto1LiteIsolate).is_err());
    }
}

/// The embedded weights are the files MODELS.toml pins, with the headers each model needs.
#[cfg(oto1_embedded)]
#[test]
fn oto1_embedded_weights_match_the_manifest() {
    use crate::oto1::{
        Arch, EMBEDDED_CLEAN, EMBEDDED_ISOLATE, EMBEDDED_LITE_CLEAN, EMBEDDED_LITE_ISOLATE, sha256,
    };
    let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
    let manifest = include_str!("../../../MODELS.toml");
    for (key, bytes) in [
        ("oto1_clean", EMBEDDED_CLEAN),
        ("oto1_isolate", EMBEDDED_ISOLATE),
        ("oto1_lite_clean", EMBEDDED_LITE_CLEAN),
        ("oto1_lite_isolate", EMBEDDED_LITE_ISOLATE),
    ] {
        let table = manifest
            .split(&format!("[models.{key}]"))
            .nth(1)
            .unwrap_or_else(|| panic!("MODELS.toml has no [models.{key}]"));
        let line = table.lines().find(|l| l.starts_with("sha256")).unwrap();
        assert!(line.contains(&hex(&sha256(bytes))), "{key}: {line}");
        assert!(table.contains(&format!("path = \"crates/oto-dsp/models/{key}.otow\"")));
    }
    let clean = Oto1::embedded_clean().unwrap();
    let isolate = Oto1::embedded_isolate().unwrap();
    let lite_clean = Oto1::embedded_lite_clean().unwrap();
    let lite_isolate = Oto1::embedded_lite_isolate().unwrap();
    assert_eq!(
        (
            clean.arch(),
            isolate.arch(),
            lite_clean.arch(),
            lite_isolate.arch()
        ),
        (Arch::B, Arch::B, Arch::B, Arch::B)
    );
    assert!(!clean.is_isolating() && isolate.is_isolating());
    assert!(!lite_clean.is_isolating() && lite_isolate.is_isolating());
    // The constructors refuse weights with the wrong role.
    assert!(Oto1::from_otow(EMBEDDED_ISOLATE).unwrap().is_isolating());
    assert!(!Oto1::from_otow(EMBEDDED_CLEAN).unwrap().is_isolating());
}

/// Oto-1 Clean and Isolate in the chain: 512-sample frames, 1024 samples (21.3 ms) of chain
/// delay, real (finite, non-silent) output, and a presence estimate in 0..1 while running.
#[cfg(oto1_embedded)]
#[test]
fn oto1_chains_run_and_report_presence() {
    for model in [
        Model::Oto1Clean,
        Model::Oto1Isolate,
        Model::Oto1LiteClean,
        Model::Oto1LiteIsolate,
    ] {
        let mut chain = Chain::with_model(model).unwrap();
        assert_eq!(chain.latency(), 1024, "{model:?}");
        assert_eq!(chain.is_fail_closed(), model.is_isolating());
        assert_eq!(chain.target_presence(), None, "{model:?}: no frame yet");
        let x = noisy_speech(SR * 2, 5);
        let y = run_chain(&mut chain, &x, 480);
        assert!(y.iter().all(|s| s.is_finite()));
        assert!(rms(&y[SR..]) > 1e-4, "{model:?}: silent output");
        let p = chain.target_presence().expect("Oto-1 reports presence");
        assert!((0.0..=1.0).contains(&p), "{model:?}: {p}");
        // Matches the model's own logit.
        let stage = chain.denoise.denoiser();
        let logit = stage.model.target_presence().unwrap();
        assert_eq!(p, logit);

        // Bypassed: no inference, so no presence.
        chain.set_enabled(false);
        run_chain(&mut chain, &x[..SR / 10], 480);
        assert_eq!(chain.target_presence(), None, "{model:?} bypassed");
        chain.set_enabled(true);
        run_chain(&mut chain, &x[..SR / 2], 480);
        assert!(chain.target_presence().is_some());
        chain.reset();
        assert_eq!(chain.target_presence(), None, "{model:?} after reset");
    }
    // Models without an estimate report none.
    let mut chain = Chain::with_model(Model::RNNoise).unwrap();
    run_chain(&mut chain, &noisy_speech(SR / 2, 1), 480);
    assert_eq!(chain.target_presence(), None);
}

#[cfg(oto1_embedded)]
#[test]
fn oto1_presence_is_the_sigmoid_of_the_logit() {
    let mut m = Oto1::embedded_clean().unwrap();
    let x = noisy_speech(512 * 40, 2);
    let mut out = [0.0; 512];
    for f in x.as_chunks::<512>().0 {
        m.process_frame(f, &mut out);
    }
    let want = 1.0 / (1.0 + (-m.p_target()).exp());
    assert_eq!(Denoiser::target_presence(&m), Some(want));
    let boxed: Box<dyn Denoiser> = Box::new(m);
    assert_eq!(boxed.target_presence(), Some(want), "forwarded through Box");
}

/// Oto-1 Clean takes noise down; Oto-1 Isolate never plays the dry signal at any strength (it
/// fails closed: no strength floor), and an all-zero input stays exactly zero.
#[cfg(oto1_embedded)]
#[test]
fn oto1_clean_denoises_and_isolate_fails_closed() {
    let noise = pink_noise(0.02, SR * 3, 4);
    let reference = high_passed(&noise);
    let mut chain = Chain::with_model(Model::Oto1Clean).unwrap();
    chain.set_max_attenuation_db(f32::INFINITY);
    let out = run_chain(&mut chain, &noise, 480);
    let r = -db(rms(&out[SR..]) / rms(&reference[SR..]));
    eprintln!("Oto-1 Clean: pink noise attenuated {r:.1} dB");
    assert!(
        r > 6.0,
        "Oto-1 Clean attenuated pink noise by only {r:.1} dB"
    );

    for db in [12.0, 24.0, f32::INFINITY] {
        let mut chain = Chain::with_model(Model::Oto1Isolate).unwrap();
        chain.set_max_attenuation_db(db);
        let stage = chain.denoise.denoiser();
        assert!(
            stage.fail_closed && stage.floor == 0.0,
            "{db} dB: dry floor"
        );
    }
    let mut chain = Chain::with_model(Model::Oto1Isolate).unwrap();
    let out = run_chain(&mut chain, &vec![0.0; SR], 480);
    assert!(out.iter().all(|&s| s == 0.0));
}

/// The enhancer after the denoiser: block size still never changes the output (presence is
/// handed over per model frame), latency is unchanged and the limiter still holds.
#[test]
fn chain_with_voice_enhancer_is_block_size_invariant_and_limited() {
    let ceiling = 10f32.powf(LIMITER_CEILING_DB / 20.0);
    let x: Vec<f32> = noisy_speech(SR * 2, 9).iter().map(|s| s * 0.2).collect();
    for preset in [
        VoicePreset::Natural,
        VoicePreset::Warm,
        VoicePreset::Broadcast,
    ] {
        let mut big = Chain::new();
        let lat = big.latency();
        big.set_voice_preset(preset);
        assert_eq!(big.voice_preset(), preset);
        assert_eq!(big.latency(), lat);
        let want = run_chain(&mut big, &x, x.len());

        let mut small = Chain::new();
        small.set_voice_preset(preset);
        let mut y = x.clone();
        let mut at = 0;
        for block in [1, 7, 64, 333, 479, 480, 481, 512, 1024].iter().cycle() {
            if at == y.len() {
                break;
            }
            let end = (at + block).min(y.len());
            small.process(&mut y[at..end]);
            at = end;
        }
        assert_eq!(want, y, "{preset:?}");
        assert!(y.iter().all(|s| s.abs() <= ceiling));
    }
}

#[test]
fn chain_voice_preset_off_matches_a_chain_without_one_and_reset_keeps_preset() {
    let x = noisy_speech(SR, 3);
    let mut plain = Chain::new();
    let want = run_chain(&mut plain, &x, 480);
    let mut chain = Chain::new();
    assert_eq!(chain.voice_preset(), VoicePreset::Off);
    chain.set_voice_preset(VoicePreset::Broadcast);
    chain.set_voice_preset(VoicePreset::Off);
    assert_eq!(run_chain(&mut chain, &x, 480), want);

    chain.set_voice_preset(VoicePreset::Warm);
    chain.reset();
    assert_eq!(chain.voice_preset(), VoicePreset::Warm);
    let first = run_chain(&mut chain, &x, 480);
    chain.reset();
    assert_eq!(
        run_chain(&mut chain, &x, 480),
        first,
        "reset clears the enhancer"
    );
}

/// Quiet speech through the chain comes out louder with an enhancer preset on. `noisy_speech`,
/// not `speech_like`: Oto-1's presence head (rightly) does not take the bare synthetic
/// harmonics for a voice, so its gate would keep the auto-gain at 0 dB.
#[test]
fn chain_voice_enhancer_lifts_quiet_speech() {
    let x: Vec<f32> = noisy_speech(SR * 6, 5).iter().map(|s| s * 0.15).collect();
    let mut off = Chain::new();
    let base = run_chain(&mut off, &x, 480);
    let mut on = Chain::new();
    on.set_voice_preset(VoicePreset::Natural);
    let lifted = run_chain(&mut on, &x, 480);
    let g = db(rms(&lifted[4 * SR..]) / rms(&base[4 * SR..]));
    assert!(
        g > 4.0,
        "{:?}: quiet speech lifted only {g:.1} dB",
        on.model()
    );
}

#[test]
fn biquad_eq_sections_hit_their_gains() {
    use filters::Biquad;
    let gain = |mut f: Biquad, freq: f32| {
        let x = sine(freq, 0.1, SR);
        let y: Vec<f32> = x.iter().map(|&s| f.tick(s as f64) as f32).collect();
        db(rms(&y[SR / 2..]) / rms(&x[SR / 2..]))
    };
    let sr = SR as f64;
    let close = |got: f32, want: f32, tol: f32, what: &str| {
        assert!((got - want).abs() < tol, "{what}: {got:.3} dB, want {want}");
    };
    close(
        gain(Biquad::low_shelf(sr, 150.0, 6.0, 1.0), 20.0),
        6.0,
        0.15,
        "low shelf 20 Hz",
    );
    close(
        gain(Biquad::low_shelf(sr, 150.0, 6.0, 1.0), 150.0),
        3.0,
        0.15,
        "low shelf corner",
    );
    close(
        gain(Biquad::low_shelf(sr, 150.0, 6.0, 1.0), 5000.0),
        0.0,
        0.05,
        "low shelf 5 kHz",
    );
    close(
        gain(Biquad::low_shelf(sr, 150.0, -6.0, 1.0), 20.0),
        -6.0,
        0.15,
        "low cut 20 Hz",
    );
    close(
        gain(Biquad::high_shelf(sr, 9000.0, 4.0, 1.0), 20000.0),
        4.0,
        0.3,
        "high shelf 20 kHz",
    );
    close(
        gain(Biquad::high_shelf(sr, 9000.0, 4.0, 1.0), 9000.0),
        2.0,
        0.15,
        "high shelf corner",
    );
    close(
        gain(Biquad::high_shelf(sr, 9000.0, 4.0, 1.0), 200.0),
        0.0,
        0.05,
        "high shelf 200 Hz",
    );
    close(
        gain(Biquad::peaking_eq(sr, 3500.0, 3.0, 0.9), 3500.0),
        3.0,
        0.05,
        "peak center",
    );
    close(
        gain(Biquad::peaking_eq(sr, 3500.0, -3.0, 0.9), 3500.0),
        -3.0,
        0.05,
        "dip center",
    );
    close(
        gain(Biquad::peaking_eq(sr, 3500.0, 3.0, 0.9), 100.0),
        0.0,
        0.05,
        "peak far below",
    );
    close(
        gain(Biquad::peaking_eq(sr, 350.0, 3.0, 1.0), 15000.0),
        0.0,
        0.05,
        "peak far above",
    );

    // 0 dB is an exact identity and reports itself skippable.
    for mut f in [
        Biquad::low_shelf(sr, 150.0, 0.0, 1.0),
        Biquad::high_shelf(sr, 9000.0, 0.0, 1.0),
        Biquad::peaking_eq(sr, 3500.0, 0.0, 0.9),
    ] {
        assert!(f.is_transparent());
        for i in 0..1000 {
            let x = (i as f64 * 0.37).sin() * 0.5;
            assert_eq!(f.tick(x), x);
        }
    }
    assert!(!Biquad::peaking_eq(sr, 3500.0, 1.0, 0.9).is_transparent());
}

#[test]
fn biquad_eq_sections_flush_denormals_and_recover_from_non_finite_input() {
    use filters::Biquad;
    let sr = SR as f64;
    for make in [
        (|| Biquad::low_shelf(SR as f64, 150.0, 3.5, 1.0)) as fn() -> Biquad,
        || Biquad::high_shelf(SR as f64, 9000.0, 2.0, 1.0),
        || Biquad::peaking_eq(SR as f64, 350.0, -1.5, 1.0),
    ] {
        let _ = sr;
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut f = make();
            let mut clean = make();
            for i in 0..100 {
                f.tick((i as f64 * 0.1).sin());
            }
            assert_eq!(f.tick(bad), 0.0);
            for i in 0..1000 {
                let x = (i as f64 * 0.1).sin();
                assert_eq!(f.tick(x), clean.tick(x));
            }
        }
        // Silence after signal decays to exact zero state (no denormal tail).
        let mut f = make();
        for i in 0..1000 {
            f.tick((i as f64 * 0.1).sin());
        }
        let mut last = 1.0;
        for _ in 0..SR {
            last = f.tick(0.0);
        }
        assert_eq!(last, 0.0);
        let sub = |v: f64| v != 0.0 && v.abs() < f64::MIN_POSITIVE;
        assert!(!sub(f.tick(0.0)));
    }
}

#[test]
fn fail_closed_broadcast_emits_no_eq_tail_after_reenable_or_inference_error() {
    struct SilentOrFail {
        fail_left: u32,
        failed: bool,
    }
    impl Denoiser for SilentOrFail {
        fn frame_size(&self) -> usize {
            512
        }
        fn latency(&self) -> usize {
            512
        }
        fn process_frame(&mut self, input: &[f32], output: &mut [f32]) {
            if self.fail_left > 0 {
                self.fail_left -= 1;
                self.failed = true;
                output.fill(0.0);
            } else {
                self.failed = false;
                output.copy_from_slice(input);
            }
        }
        fn inject_fault(&mut self, frames: u32) -> bool {
            self.fail_left = frames;
            true
        }
        fn last_frame_failed(&self) -> bool {
            self.failed
        }
    }

    // 1. Re-enabling fail-closed isolation after bypass with Broadcast must emit exact silence
    //    during warmup (no EQ biquad ringing from the bypassed dry signal).
    let mut chain = Chain::with_denoiser(
        Model::Oto1Isolate,
        Box::new(SilentOrFail {
            fail_left: 0,
            failed: false,
        }),
    );
    chain.set_voice_preset(VoicePreset::Broadcast);
    chain.set_enabled(false);
    let mut loud: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.09).sin() * 0.6).collect();
    chain.process(&mut loud);
    // Leave bypass mid-frame and feed more loud input while model is warming up.
    chain.set_enabled(true);
    let mut check = vec![0.5f32; 512];
    chain.process(&mut check);
    let peak = check.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    assert_eq!(
        peak, 0.0,
        "EQ tail leaked after leaving bypass: peak {peak}"
    );

    // 2. An inference error during active Broadcast must also output exact silence (no EQ tail
    //    from the preceding healthy frame).
    let mut chain = Chain::with_denoiser(
        Model::Oto1Isolate,
        Box::new(SilentOrFail {
            fail_left: 0,
            failed: false,
        }),
    );
    chain.set_voice_preset(VoicePreset::Broadcast);
    let mut warm: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.09).sin() * 0.6).collect();
    chain.process(&mut warm);
    assert!(chain.inject_inference_error(2));
    // Trigger the failed frame boundary, then read the failed frame's output.
    let mut trigger = vec![0.4f32; 512];
    chain.process(&mut trigger);
    let mut failed_out = vec![0.4f32; 512];
    chain.process(&mut failed_out);
    let fail_peak = failed_out.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    assert_eq!(
        fail_peak, 0.0,
        "EQ tail leaked during failed frame: peak {fail_peak}"
    );

    // 3. A failed frame later in the same callback must not reset the limiter before the
    //    preceding healthy segment is limited (output must be invariant to 1024 vs 2×512).
    let run_with_block = |block_len: usize| -> Vec<f32> {
        let mut c = Chain::with_denoiser(
            Model::Oto1Isolate,
            Box::new(SilentOrFail {
                fail_left: 0,
                failed: false,
            }),
        );
        c.set_voice_preset(VoicePreset::Broadcast);
        let mut prime_buf: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.09).sin() * 0.95).collect();
        c.process(&mut prime_buf);
        // Seed active limiter gain reduction right before the probe so a spurious
        // limiter.reset() on the later failed segment changes the preceding healthy segment.
        c.limiter.process(&mut [2.0]);
        assert!(c.inject_inference_error(1));
        let mut probe: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.07).sin() * 0.95).collect();
        for chunk in probe.chunks_mut(block_len) {
            c.process(chunk);
        }
        probe
    };
    let one_1024 = run_with_block(1024);
    let two_512 = run_with_block(512);
    let max_diff = one_1024
        .iter()
        .zip(&two_512)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "failed frame altered preceding segment across block sizes: max_diff={max_diff}"
    );
    assert_eq!(
        one_1024[512..].iter().fold(0.0f32, |m, &x| m.max(x.abs())),
        0.0
    );
}
