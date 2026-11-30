"""Path A+ mixer hooks: device high-pass, second interferer, bursty interferer pauses."""

import pytest
import torch

from oto_train.data.mixer import SR, MixConfig, Mixer, highpass_fft
from oto_train.losses import LossWeights, OtoLoss

# Everything off except what each test turns on.
QUIET = {"p_reverb": 0.0, "p_noise": 0.0, "p_eq": 0.0, "p_clip": 0.0, "p_bandlimit": 0.0, "p_self_noise": 0.0,
         "p_interferer_loudspeaker": 0.0, "gain_db": (-30.0, -30.0)}  # fmt: skip


def sine(freq: float, t: int, amp: float = 0.1) -> torch.Tensor:
    return amp * torch.sin(2 * torch.pi * freq * torch.arange(t) / SR)


def band_amp(x: torch.Tensor, freq: float) -> torch.Tensor:
    """Spectral magnitude at ``freq`` (1 Hz bins for 1 s clips)."""
    X = torch.fft.rfft(x.double(), dim=-1).abs()
    return X[..., round(freq * x.shape[-1] / SR)]


def test_highpass_fft_response():
    t = SR  # 1 Hz bins
    x = (sine(40, t) + sine(200, t) + sine(1_000, t))[None].repeat(2, 1)
    y = highpass_fft(x, torch.tensor([200.0, 300.0]))
    ratio = band_amp(y, 1_000) / band_amp(x, 1_000)
    assert torch.allclose(ratio, torch.ones(2, dtype=torch.float64), atol=1e-3)
    assert (band_amp(y, 40) / band_amp(x, 40) < 1e-3).all()
    # Cosine roll-off is centred on the cutoff: half amplitude at 200 Hz for item 0, ~0 for item 1.
    r200 = band_amp(y, 200) / band_amp(x, 200)
    assert abs(float(r200[0]) - 0.5) < 0.02 and float(r200[1]) < 1e-3
    assert torch.isfinite(highpass_fft(torch.zeros(1, 4_096), torch.tensor([150.0]))).all()


def test_p_hpf_applies_to_input_and_target():
    t = SR
    speech = (sine(60, t) + sine(1_000, t))[None].repeat(3, 1)
    fmax = torch.full((3,), 24_000.0)
    out = Mixer(MixConfig(p_hpf=1.0, hpf_hz=(150.0, 350.0), **QUIET), seed=0)(speech, fmax)
    for k in ("mix", "target"):
        assert (band_amp(out[k], 60) < 1e-3 * band_amp(out[k], 1_000)).all(), k
    assert torch.equal(out["f_max"], fmax)  # the loss band is not narrowed by a low-cut
    off = Mixer(MixConfig(p_hpf=0.0, **QUIET), seed=0)(speech, fmax)
    assert (band_amp(off["mix"], 60) > 0.5 * band_amp(off["mix"], 1_000)).all()


@pytest.mark.parametrize("p_second", [0.0, 1.0])
def test_second_interferer_batch(p_second):
    t = SR
    speech = torch.zeros(2, t)
    itf = torch.stack([sine(300, t), sine(700, t)])
    cfg = MixConfig(p_interferer=1.0, p_second_interferer=p_second, **QUIET)
    out = Mixer(cfg, seed=3)(speech, torch.full((2,), 24_000.0), interferer=itf)
    mix = out["mix"]
    own, other = band_amp(mix[0], 300), band_amp(mix[0], 700)  # item 0 borrows item 1's talker
    own1, other1 = band_amp(mix[1], 700), band_amp(mix[1], 300)
    if p_second == 0:
        assert other < 1e-3 * own and other1 < 1e-3 * own1
    else:
        for o, s in ((own, other), (own1, other1)):
            rel_db = 20 * torch.log10(s / o)
            assert -9.01 <= float(rel_db) <= 3.01


def test_second_interferer_single_item_circular_shift():
    t = 2 * SR
    burst = torch.zeros(1, t)
    burst[0, : t // 10] = torch.randn(t // 10, generator=torch.Generator().manual_seed(0)) * 0.1
    speech = torch.zeros(1, t)
    region = slice(t // 10 + 1, int(0.6 * t))  # where a 10-50% circular shift lands
    for p_second in (0.0, 1.0):
        cfg = MixConfig(p_interferer=1.0, p_second_interferer=p_second, **QUIET)
        mix = Mixer(cfg, seed=5)(speech, torch.tensor([24_000.0]), interferer=burst)["mix"][0]
        e = mix[region].square().sum() / mix.square().sum()
        assert (e > 0.2) if p_second else (e < 1e-9)


def test_interferer_pause_silences_span_and_keeps_active_level():
    t = 4 * SR
    fade = int(0.02 * SR)
    gen = torch.Generator().manual_seed(1)
    speech = sine(440, t)[None].repeat(4, 1)
    itf = torch.randn(4, t, generator=gen) * 0.05
    fmax = torch.full((4,), 24_000.0)
    cfg = MixConfig(p_interferer=1.0, p_interferer_pause=1.0, sir_db=(0.0, 0.0), **QUIET)
    out = Mixer(cfg, seed=2)(speech, fmax, interferer=itf)
    resid = out["mix"] - out["target"]  # the interferer alone (no reverb / noise / device sim)
    silent = resid == 0
    frac = silent.float().mean(-1)
    assert (frac >= 0.20 - 2 * fade / t).all() and (frac <= 0.55 + 1e-3).all()
    # The silence is one contiguous span (the 20 ms fades are non-zero).
    for row in silent:
        idx = row.nonzero().squeeze(-1)
        assert idx[-1] - idx[0] + 1 == idx.numel()
    # Gain compensation: the active part sits at the nominal 0 dB SIR, not boosted to fill the gap.
    active = ~silent
    for i in range(4):
        r_itf = resid[i][active[i]].square().mean().sqrt()
        r_tgt = out["target"][i].square().mean().sqrt()
        assert abs(float(20 * torch.log10(r_itf / r_tgt))) < 1.5
    # Pauses only ever apply to clips that have an interferer to pause.
    no_itf = Mixer(MixConfig(p_interferer=0.0, p_interferer_pause=1.0, **QUIET), seed=2)(speech, fmax, interferer=itf)
    assert torch.allclose(no_itf["mix"], no_itf["target"], atol=1e-6)


@pytest.mark.parametrize("b", [1, 3])
def test_path_a_plus_mixer_nan_safe_on_silence(b):
    t = SR
    rir = torch.zeros(b, 4_800)
    rir[:, 100] = 1.0
    d = torch.full((b,), 100)
    z = torch.zeros(b, t)
    cfg = MixConfig(p_hpf=1.0, p_interferer=1.0, sir_db=(-8.0, 15.0), p_second_interferer=1.0, p_interferer_pause=1.0,
                    p_user_far=0.5, p_background_first=1.0, p_mid_pause=1.0, p_background_only=0.5, p_reverb=1.0,
                    p_bandlimit=1.0, p_eq=1.0, p_clip=1.0)  # fmt: skip
    out = Mixer(cfg, seed=0)(z, torch.full((b,), 24_000.0), z, rir, d, rir, d, z)
    assert all(torch.isfinite(v).all() for v in out.values())
    assert out["mix"].abs().max() <= 1.0 and out["target"].abs().max() == 0
    loss, parts = OtoLoss(LossWeights(silent=0.25))(torch.zeros(b, t), out["target"], out["mix"], torch.zeros(b, t // 512),
                                                   out["f_max"])  # fmt: skip
    assert torch.isfinite(loss) and all(torch.isfinite(v) for v in parts.values())


def test_highpass_does_not_wrap_end_speech_into_leading_silence():
    from oto_train.losses import presence_labels

    t = 4 * SR
    x = sine(180, t)[None].clone()
    x[:, :SR] = 0.0  # background-first: 1 s of exact leading silence, loud low speech at end
    y = highpass_fft(x, torch.tensor([200.0]))
    labels = presence_labels(y)
    assert labels[0, 0].item() == 0.0, f"leading hop leaked from clip end: peak={y[0, :512].abs().max():.6f}"
    assert labels[0, :10].sum().item() == 0.0
