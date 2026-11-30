use super::fft::Stft;
use super::format::{DTYPE_F16, DTYPE_F32, DTYPE_Q8, Otow, OtowWriter, Rng};
use super::*;
use crate::{Denoiser, FrameAdapter};

fn noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.uniform() * amp).collect()
}

/// Speech-ish test input: noise bursts with a varying envelope, so features move.
fn input(frames: usize, seed: u64) -> Vec<f32> {
    let mut x = noise(frames * HOP, seed, 0.3);
    for (i, v) in x.iter_mut().enumerate() {
        let t = i as f32 / SAMPLE_RATE as f32;
        *v *= 0.5 + 0.5 * (core::f32::consts::TAU * 3.0 * t).sin();
        *v += 0.2 * (core::f32::consts::TAU * 220.0 * t).sin();
    }
    x
}

fn run(m: &mut Oto1, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0; x.len()];
    for (i, o) in x.chunks(HOP).zip(y.chunks_mut(HOP)) {
        m.process_frame(i, o);
    }
    y
}

fn err_db(a: &[f32], b: &[f32]) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    if num == 0.0 {
        f64::NEG_INFINITY
    } else {
        10.0 * (num / den).log10()
    }
}

#[test]
fn erb_bands_cover_the_spectrum() {
    let e = erb_band_edges(32);
    assert_eq!(e.len(), 33);
    assert_eq!((e[0], e[32]), (0, N_BINS));
    assert!(e.windows(2).all(|w| w[1] >= w[0] + 2), "{e:?}");
    // Pinned so a change here is deliberate (the exporter computes the same list).
    assert_eq!(
        e,
        [
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 33, 39, 45, 53, 62, 73, 85, 99, 116,
            134, 156, 182, 211, 245, 284, 329, 381, 442, 513
        ]
    );
}

#[test]
fn random_models_load_and_report_sizes() {
    for arch in [Arch::A, Arch::B] {
        let bytes = random_otow(arch, 7);
        let m = Oto1::from_otow(&bytes).unwrap();
        assert_eq!(m.arch(), arch);
        println!(
            "{arch:?}: {} params, {} MAC/frame ({:.1} MMAC/s), .otow f16 {} bytes",
            m.params(),
            m.macs_per_frame(),
            m.macs_per_frame() as f64 * SAMPLE_RATE as f64 / HOP as f64 / 1e6,
            bytes.len()
        );
        assert!(bytes.len() < 2 * m.params() + 64 * 1024);
    }
}

#[test]
fn simd_backends_match_scalar_end_to_end() {
    let x = input(300, 11);
    for arch in [Arch::A, Arch::B] {
        let bytes = random_otow(arch, 3);
        let mut reference = Oto1::from_otow_with(&bytes, Backend::Scalar).unwrap();
        let want = run(&mut reference, &x);
        assert!(
            want.iter().map(|v| v * v).sum::<f32>() > 1e-3,
            "{arch:?}: silent output"
        );
        for be in Backend::all() {
            let mut m = Oto1::from_otow_with(&bytes, be).unwrap();
            let got = run(&mut m, &x);
            let db = err_db(&got, &want);
            println!("{arch:?} {be:?} vs Scalar: {db:.1} dB");
            assert!(db <= -90.0, "{arch:?} {be:?}: {db:.1} dB");
        }
    }
}

#[test]
fn reset_reproduces_a_fresh_model() {
    let x = input(40, 5);
    for arch in [Arch::A, Arch::B] {
        let mut m = Oto1::random(arch, 1);
        let a = run(&mut m, &x);
        m.reset();
        let b = run(&mut m, &x);
        assert_eq!(a, b, "{arch:?}");
    }
}

/// The STFT with an identity "model", as a Denoiser: what the chain does around any Oto-1 net.
struct Identity(Stft, Vec<f32>);

impl Denoiser for Identity {
    fn frame_size(&self) -> usize {
        HOP
    }
    fn latency(&self) -> usize {
        HOP
    }
    fn process_frame(&mut self, input: &[f32], output: &mut [f32]) {
        self.0.analyze(input);
        self.1.copy_from_slice(&self.0.spec);
        self.0.synthesize(&self.1, output);
    }
}

#[test]
fn chain_delay_is_exactly_1024_samples() {
    // Reported.
    for arch in [Arch::A, Arch::B] {
        let fa = FrameAdapter::new(Oto1::random(arch, 2));
        assert_eq!(fa.latency(), 1024);
        let ms = fa.latency() as f64 * 1000.0 / SAMPLE_RATE as f64;
        assert!((ms - 21.333).abs() < 0.001, "{ms}");
    }
    // Measured, through the same STFT and FrameAdapter, at odd block sizes.
    let mut fa = FrameAdapter::new(Identity(Stft::new(), vec![0.0; 2 * N_BINS]));
    let n = 8000;
    let at = 3001;
    let mut x = vec![0.0f32; n];
    x[at] = 1.0;
    let mut y = vec![0.0f32; n];
    let mut i = 0;
    for b in [1usize, 128, 333, 512, 7, 1000].iter().cycle() {
        if i >= n {
            break;
        }
        let e = (i + b).min(n);
        fa.process(&x[i..e], &mut y[i..e]);
        i = e;
    }
    let peak = y
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .unwrap();
    assert_eq!(peak.0, at + 1024);
    assert!((peak.1 - 1.0).abs() < 1e-6);
    let leak: f32 = y
        .iter()
        .enumerate()
        .filter(|(k, _)| *k != at + 1024)
        .map(|(_, v)| v.abs())
        .sum();
    assert!(leak < 1e-5, "{leak}");
}

#[test]
fn digital_silence_stays_silent_and_subnormal_free() {
    for arch in [Arch::A, Arch::B] {
        for be in Backend::all() {
            let mut m = Oto1::from_otow_with(&random_otow(arch, 9), be).unwrap();
            let mut out = vec![1.0f32; HOP];
            let zero = vec![0.0f32; HOP];
            // From reset: exact zeros in, exact zeros out (every path multiplies the input).
            for _ in 0..50 {
                m.process_frame(&zero, &mut out);
                assert!(
                    out.iter().all(|&v| v == 0.0),
                    "{arch:?} {be:?}: silence not silent"
                );
            }
            // Signal, then a decaying tail into tiny and subnormal input, then silence.
            let x = input(30, 4);
            for c in x.chunks(HOP) {
                m.process_frame(c, &mut out);
            }
            let mut tiny = vec![0.0f32; HOP];
            for (i, v) in tiny.iter_mut().enumerate() {
                *v = if i % 2 == 0 { 1e-30 } else { -3e-39 };
            }
            for _ in 0..20 {
                m.process_frame(&tiny, &mut out);
            }
            for f in 0..400 {
                m.process_frame(&zero, &mut out);
                assert!(
                    !m.state_has_subnormals(),
                    "{arch:?} {be:?}: subnormal state at silent frame {f}"
                );
                assert!(
                    out.iter()
                        .all(|v| v.is_finite() && (*v == 0.0 || v.abs() >= f32::MIN_POSITIVE))
                );
            }
            assert!(
                out.iter().all(|&v| v == 0.0),
                "{arch:?} {be:?}: silence tail not silent"
            );
        }
    }
}

#[test]
fn loader_rejects_mismatched_files() {
    // Wrong arch id for the tensors.
    let mut b = random_otow(Arch::A, 1);
    b[8] = 2;
    let digest = sha256(&b[64..]);
    b[32..64].copy_from_slice(&digest);
    let err = Oto1::from_otow(&b).err().unwrap();
    assert!(
        err.contains("missing tensor") || err.contains("shape"),
        "{err}"
    );

    // Extra tensor.
    let o = Otow::parse(&random_otow(Arch::B, 1)).unwrap();
    let mut w = OtowWriter::new(2, DTYPE_F32, 0, &o.config);
    for t in &o.tensors {
        w.add(&t.name, &t.shape, t.data.clone());
    }
    w.add("stray", &[1], vec![0.0]);
    let err = Oto1::from_otow(&w.finish()).err().unwrap();
    assert!(err.contains("stray"), "{err}");

    // f32 file with the same weights loads and matches the f16 one exactly (f16 → f32 is exact).
    let mut w = OtowWriter::new(2, DTYPE_F32, 0, &o.config);
    for t in &o.tensors {
        w.add(&t.name, &t.shape, t.data.clone());
    }
    let x = input(10, 1);
    let a = run(&mut Oto1::from_otow(&w.finish()).unwrap(), &x);
    let b = run(&mut Oto1::from_otow(&random_otow(Arch::B, 1)).unwrap(), &x);
    assert_eq!(a, b);

    // Config that contradicts the kernel.
    let mut w = OtowWriter::new(1, DTYPE_F32, 0, r#"{"arch":"oto1-a","n_erb":24}"#);
    w.add("x", &[1], vec![0.0]);
    assert!(
        Oto1::from_otow(&w.finish())
            .err()
            .unwrap()
            .contains("n_erb")
    );
}

#[test]
fn conv_matches_naive_convolution() {
    use super::layers::{Conv, ConvSpec, Source};
    // (ci, co, k, stride, pad, f_in): every conv shape Oto-1 uses, plus edge cases where no
    // row is interior or every row is.
    let specs = [
        (1, 48, 3, 1, 1, 32),
        (2, 32, 8, 4, 2, 256),
        (48, 48, 3, 2, 1, 96),
        (48, 48, 3, 3, 0, 24),
        (64, 64, 3, 1, 1, 16),
        (64, 8, 3, 1, 1, 128),
        (48, 1, 3, 1, 1, 32),
        (48, 6, 1, 1, 0, 96),
        (5, 20, 5, 1, 2, 3),
        (3, 17, 2, 1, 0, 9),
    ];
    for (n, &(ci, co, k, stride, pad, f_in)) in specs.iter().enumerate() {
        let s = ConvSpec {
            ci,
            co,
            k,
            stride,
            pad,
            f_in,
        };
        let mut tensors = Vec::new();
        let conv = Conv::load(
            &mut Source::Random(Rng::new(n as u64), &mut tensors),
            "c",
            s,
        )
        .unwrap();
        let (w, b) = (&tensors[0].2, &tensors[1].2); // [co][ci][k], [co]
        let x = noise(f_in * ci, 100 + n as u64, 1.0);
        // Same summation order as the kernel: bias, then input row t, then channel c.
        let mut want = vec![0.0f32; s.f_out() * co];
        for f in 0..s.f_out() {
            for o in 0..co {
                let mut acc = b[o];
                for t in 0..k {
                    let row = (f * stride + t) as isize - pad as isize;
                    for c in 0..ci {
                        let xv = if row >= 0 && (row as usize) < f_in {
                            x[row as usize * ci + c]
                        } else {
                            0.0
                        };
                        acc += xv * w[(o * ci + c) * k + t];
                    }
                }
                want[f * co + o] = acc;
            }
        }
        for be in Backend::all() {
            let mut patch = vec![0.0; conv.patch_len()];
            let mut y = vec![f32::NAN; conv.out_len()];
            conv.forward(be, &x, &mut patch, &mut y);
            let db = err_db(&y, &want);
            assert!(db <= -90.0, "{be:?} conv {n}: {db:.1} dB");
            if !matches!(format!("{be:?}").as_str(), "Neon" | "Avx2Fma") {
                assert_eq!(y, want, "{be:?} conv {n} should be bit-identical");
            }
        }
    }
}

#[test]
fn candidate_b_v1_omitted_channels_falls_back_to_32() {
    use super::arch_b::{ArchB, ConfigB};
    use super::layers::Source;

    let legacy_cfg = ConfigB {
        channels: 32,
        gru_hidden: 128,
    };
    let mut tensors = Vec::new();
    let mut src = Source::Random(Rng::new(5), &mut tensors);
    let _ = ArchB::build(&mut src, legacy_cfg, Backend::Scalar).unwrap();
    let mut w = OtowWriter::new(2, DTYPE_F32, 0, r#"{"arch":"oto1-b","gru_hidden":128}"#);
    for (name, shape, data) in tensors {
        w.add(&name, &shape, data);
    }
    let m = Oto1::from_otow(&w.finish()).unwrap();
    assert_eq!(m.arch(), Arch::B);
    assert_eq!(m.params(), 460_233);
}

/// A Candidate B `.otow` with seeded random weights at width `(c, h)`, stored as `dtype`.
fn candidate_b_otow(c: usize, h: usize, dtype: u32, seed: u64) -> Vec<u8> {
    use super::arch_b::{ArchB, ConfigB};
    use super::layers::Source;
    let cfg = ConfigB {
        channels: c,
        gru_hidden: h,
    };
    let mut tensors = Vec::new();
    ArchB::build(
        &mut Source::Random(Rng::new(seed), &mut tensors),
        cfg,
        Backend::Scalar,
    )
    .unwrap();
    let mut w = OtowWriter::new(2, dtype, FLAG_ISOLATE, &cfg.json());
    for (name, shape, data) in tensors {
        w.add(&name, &shape, data);
    }
    w.finish()
}

/// The q8 size target: Candidate B at C=40, H=224 (about 1.10M parameters) must fit the 1.5 MB
/// wire budget, and its q8 weights must stay close to the f16 ones end to end. Random weights
/// are uniform, the worst case for per-row int8 (trained rows are peakier, which costs a little
/// more step size but compresses far better).
#[test]
fn candidate_b_c40_h224_q8_is_small_and_close_to_f16() {
    const BUDGET: usize = 1_500_000;
    let f16 = candidate_b_otow(40, 224, DTYPE_F16, 9);
    let q8 = candidate_b_otow(40, 224, DTYPE_Q8, 9);
    let f32_ = candidate_b_otow(40, 224, DTYPE_F32, 9);
    let o = Otow::parse(&q8).unwrap();
    assert_eq!(o.dtype, DTYPE_Q8);
    for t in &o.tensors {
        let want = if t.shape.len() >= 2 {
            DTYPE_Q8
        } else {
            DTYPE_F16
        };
        assert_eq!(t.dtype, want, "{}", t.name);
    }
    let q8_elems: usize = o
        .tensors
        .iter()
        .filter(|t| t.dtype == DTYPE_Q8)
        .map(|t| t.data.len())
        .sum();

    let mut m16 = Oto1::from_otow_with(&f16, Backend::Scalar).unwrap();
    let mut m8 = Oto1::from_otow_with(&q8, Backend::Scalar).unwrap();
    let mut m32 = Oto1::from_otow_with(&f32_, Backend::Scalar).unwrap();
    assert!(m8.is_isolating());
    let params = m8.params();
    let x = input(300, 21);
    let (y16, y8, y32) = (run(&mut m16, &x), run(&mut m8, &x), run(&mut m32, &x));
    let ps: Vec<f32> = [&m16, &m8].iter().map(|m| m.p_target()).collect();
    let db = err_db(&y8, &y16);
    let db16 = err_db(&y16, &y32);
    let db8 = err_db(&y8, &y32);
    let max_diff = y8
        .iter()
        .zip(&y16)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    let peak = y16.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!(
        "Candidate B C=40 H=224: {params} params ({q8_elems} as q8); .otow f32 {} / f16 {} / \
         q8 {} bytes (budget {BUDGET}); q8 vs f16 {db:.1} dB (SNR {:.1} dB), max |diff| \
         {max_diff:.2e} (peak {peak:.3}); vs f32: f16 {db16:.1} dB, q8 {db8:.1} dB; p_target \
         f16 {:.4} q8 {:.4}",
        f32_.len(),
        f16.len(),
        q8.len(),
        -db,
        ps[0],
        ps[1],
    );
    assert!((1_090_000..1_110_000).contains(&params), "{params}");
    assert!(q8.len() < BUDGET, "q8 {} bytes", q8.len());
    assert!(f16.len() > BUDGET, "f16 {} bytes should not fit", f16.len());
    // Raw q8 size: one byte per q8 weight, 4 per row scale, 2 per f16 vector entry, padding.
    assert!(q8.len() < q8_elems + 2 * (params - q8_elems) + 64 * 1024);
    assert!(db <= -40.0, "q8 vs f16 {db:.1} dB"); // measured -48 dB
    assert!(max_diff <= 0.02 * peak, "max |diff| {max_diff}"); // measured 0.6%
    assert!((ps[0] - ps[1]).abs() < 0.01, "{ps:?}");
}
