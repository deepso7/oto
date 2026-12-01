import math

import pytest
import torch

from oto_train.data.mixer import MixConfig, Mixer
from oto_train.export_otow import read_otow
from oto_train.losses import LossWeights, OtoLoss
from oto_train.models import stft as S
from oto_train.train import cli, loss_weights, main, mix_config, parse_args, run_batch, stage


@pytest.mark.parametrize("arch", ["a", "b"])
def test_smoke_train_and_resume(arch, tmp_path):
    res = main(["--smoke", "--arch", arch, "--ckpt-dir", str(tmp_path)])
    assert res["step"] == 4 and res["loss"] == res["loss"]  # not NaN
    o = read_otow(tmp_path / "best.otow")
    assert o.arch_id == {"a": 1, "b": 2}[arch] and o.config["meta_step"] == 4 and o.config["arch"] == f"oto1-{arch}"
    res2 = main(["--smoke", "--arch", arch, "--ckpt-dir", str(tmp_path), "--steps", "6"])
    assert res2["step"] == 6


def test_init_from_conflicts_with_existing_latest_and_resumes_own_finetune(tmp_path):
    base = tmp_path / "base"
    main(["--smoke", "--arch", "a", "--steps", "2", "--ckpt-dir", str(base)])
    # Reusing the same ckpt_dir with --init-from must fail instead of silently ignoring --init-from.
    with pytest.raises(ValueError, match="conflicts with existing"):
        main(["--smoke", "--arch", "a", "--steps", "3", "--ckpt-dir", str(base), "--init-from", str(base / "best.pt")])
    # In a fresh ckpt_dir, --init-from initializes cleanly and a subsequent restart resumes that fine-tune.
    ft = tmp_path / "ft"
    r1 = main(["--smoke", "--arch", "a", "--steps", "2", "--ckpt-dir", str(ft), "--init-from", str(base / "best.pt")])
    assert r1["step"] == 2
    r2 = main(["--smoke", "--arch", "a", "--steps", "3", "--ckpt-dir", str(ft), "--init-from", str(base / "best.pt")])
    assert r2["step"] == 3


def test_cli_returns_none(tmp_path):
    assert cli(["--smoke", "--arch", "a", "--steps", "1", "--ckpt-dir", str(tmp_path)]) is None


def test_stage_hf_nested_path_cached_matches_first_call(tmp_path, monkeypatch):
    from oto_train.data import pack_shards as P

    calls = []

    def fake_dl(repo, dst, pattern=None):
        calls.append((repo, dst, pattern))
        (tmp_path / "stage" / "shards" / "v1").mkdir(parents=True, exist_ok=True)
        (tmp_path / "stage" / "shards" / "v1" / "old.tar").write_bytes(b"v1")

    monkeypatch.setattr(P, "download_hf", fake_dl)
    url = "hf://user/repo/shards/v1"
    dst = str(tmp_path / "stage")
    first = stage(url, dst)
    second = stage(url, dst)
    assert first == second == str(tmp_path / "stage" / "shards" / "v1")
    assert len(calls) == 1

    # Switching source into the same stage dir must clear stale shards first.
    def fake_dl_v2(repo, dst, pattern=None):
        (tmp_path / "stage" / "shards" / "v2").mkdir(parents=True, exist_ok=True)
        (tmp_path / "stage" / "shards" / "v2" / "new.tar").write_bytes(b"v2")

    monkeypatch.setattr(P, "download_hf", fake_dl_v2)
    third = stage("hf://user/repo/shards/v2", dst)
    assert third == str(tmp_path / "stage" / "shards" / "v2")
    assert not (tmp_path / "stage" / "shards" / "v1" / "old.tar").exists()
    assert (tmp_path / "stage" / "shards" / "v2" / "new.tar").exists()


def test_stage_hf_tar_extracts_and_caches(tmp_path, monkeypatch):
    import tarfile
    from oto_train.data import pack_shards as P

    calls = []

    def fake_dl(repo, dst, pattern=None):
        calls.append((repo, dst, pattern))
        tar_p = tmp_path / "stage_rirs" / "rirs.tar"
        tar_p.parent.mkdir(parents=True, exist_ok=True)
        npz = tmp_path / "000000.npz"
        npz.write_bytes(b"npz")
        with tarfile.open(tar_p, "w") as tf:
            tf.add(npz, arcname="rirs/000000.npz")

    monkeypatch.setattr(P, "download_hf", fake_dl)
    url = "hf://user/repo/rirs.tar"
    dst = str(tmp_path / "stage_rirs")
    first = stage(url, dst)
    second = stage(url, dst)
    assert first == second == str(tmp_path / "stage_rirs" / "rirs")
    assert (tmp_path / "stage_rirs" / "rirs" / "000000.npz").exists()
    assert not (tmp_path / "stage_rirs" / "rirs.tar").exists()
    assert len(calls) == 1 and calls[0][2] == "rirs.tar"


def test_main_stages_local_rir_tar(tmp_path):
    import json
    import tarfile
    from dataclasses import asdict
    import numpy as np
    import soundfile as sf
    from oto_train.data import pack_shards as P
    from oto_train.data.rir_gen import room_split
    from oto_train.data.stream import SR

    # Minimal valid train + dev speech shards and a local rirs.tar containing train + dev rooms.
    wav = tmp_path / "s.wav"
    sf.write(wav, (0.1 * np.random.default_rng(0).standard_normal(SR * 2)).astype(np.float32), SR)
    it = P.Item(key="vctk_s", source="vctk", path=str(wav), kind="speech", speaker="s", session="s", licence="CC-BY-4.0")
    key, flac, meta = P.encode_sample(asdict(it))
    shards_root = tmp_path / "shards"
    for split in ("train", "dev"):
        w = P.ShardWriter(str(shards_root / split / f"speech-{split}-%06d.tar"), max_count=10)
        w.write(key, {"flac": flac, "json": meta})
        w.close()

    rir_tar = tmp_path / "rirs.tar"
    train_id = next(i for i in range(100) if room_split(i) == "train")
    dev_id = next(i for i in range(100) if room_split(i) == "dev")
    with tarfile.open(rir_tar, "w") as tf:
        for rid in (train_id, dev_id):
            p = tmp_path / f"{rid:06d}.npz"
            near = np.zeros(1024, np.float32)
            near[16] = 1.0
            far = np.zeros((1, 1024), np.float32)
            far[0, 32] = 1.0
            np.savez(p, near=near, far=far, meta=json.dumps({"direct_idx": [16, 32], "rt60": 0.4}))
            tf.add(p, arcname=f"rirs/{rid:06d}.npz")

    res = main([
        "--arch", "b", "--data", str(shards_root), "--rir-data", str(rir_tar),
        "--stage-dir", str(tmp_path / "stage"), "--ckpt-dir", str(tmp_path / "ckpt"),
        "--steps", "1", "--batch-size", "1", "--seconds", "1", "--val-every", "1",
        "--val-batches", "1", "--workers", "0", "--warmup", "1", "--log-every", "1",
    ])
    assert res["step"] == 1
    assert (tmp_path / "stage" / "rirs" / "rirs" / f"{train_id:06d}.npz").exists()


def test_run_batch_drops_incomplete_trailing_istft_hop():
    class IdentityStftModel(torch.nn.Module):
        def forward(self, x):
            spec = S.stft(x)
            return {"wav": S.istft(spec), "p_logit": torch.full((x.shape[0], spec.shape[1]), 10.0)}

    t = S.HOP * 10
    tone = 0.2 * torch.sin(2 * torch.pi * 440 * torch.arange(t) / S.SR)[None]
    batch = {
        "speech": tone,
        "speech_fmax": torch.tensor([24_000.0]),
        "noise": torch.zeros_like(tone),
        "interferer": torch.zeros_like(tone),
    }
    mixer = Mixer(MixConfig(p_reverb=0.0, p_noise=0.0, p_interferer=0.0, p_background_only=0.0, p_background_first=0.0,
                            p_bandlimit=0.0, p_eq=0.0, p_self_noise=0.0, p_clip=0.0), seed=0)
    loss, parts = run_batch(IdentityStftModel(), mixer, OtoLoss(LossWeights()), batch, torch.device("cpu"), False)
    assert float(parts["l1"]) < 1e-5 and float(parts["spec"]) < 1e-5 and float(loss) < 1e-3


def test_resume_and_init_from_use_checkpoint_model_cfg(tmp_path):
    run32 = tmp_path / "b32"
    main(["--smoke", "--arch", "b", "--set", "channels=32", "--steps", "2", "--ckpt-dir", str(run32)])
    # Auto-resume without --set must inherit channels=32 from latest.pt instead of default 24.
    r2 = main(["--smoke", "--arch", "b", "--steps", "3", "--ckpt-dir", str(run32)])
    assert r2["step"] == 3
    assert read_otow(run32 / "best.otow").config["channels"] == 32
    # Conflicting explicit override must fail clearly.
    with pytest.raises(ValueError, match="conflicts with checkpoint"):
        main(["--smoke", "--arch", "b", "--set", "channels=24", "--steps", "4", "--ckpt-dir", str(run32)])
    # Fine-tuning via --init-from without --set also inherits channels=32.
    ft = tmp_path / "ft32"
    r3 = main(["--smoke", "--arch", "b", "--steps", "2", "--ckpt-dir", str(ft), "--init-from", str(run32 / "best.pt")])
    assert r3["step"] == 2
    assert read_otow(ft / "best.otow").config["channels"] == 32
    # Weights-only legacy Candidate B checkpoint (no model_cfg) also infers channels=32.
    raw_ck = torch.load(run32 / "best.pt", map_location="cpu", weights_only=True)
    legacy = tmp_path / "legacy_b32.pt"
    torch.save({"model": raw_ck["model"]}, legacy)
    ft_leg = tmp_path / "ft_leg"
    r4 = main(["--smoke", "--arch", "b", "--steps", "2", "--ckpt-dir", str(ft_leg), "--init-from", str(legacy)])
    assert r4["step"] == 2
    assert read_otow(ft_leg / "best.otow").config["channels"] == 32


def test_init_from_remote_hf_and_resume(tmp_path, monkeypatch):
    import sys
    import types

    base = tmp_path / "base"
    main(["--smoke", "--arch", "b", "--steps", "1", "--ckpt-dir", str(base)])
    best_pt = base / "best.pt"

    calls = []
    fake_hf = types.ModuleType("huggingface_hub")

    def fake_dl(repo, filename, repo_type=None):
        calls.append((repo, filename, repo_type))
        return str(best_pt)

    fake_hf.hf_hub_download = fake_dl
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)

    ft = tmp_path / "ft_hf"
    url = "hf://user/repo/runs/clean-b-001/best.pt"
    r1 = main(["--smoke", "--arch", "b", "--steps", "2", "--ckpt-dir", str(ft), "--init-from", url])
    assert r1["step"] == 2
    assert calls == [("user/repo", "runs/clean-b-001/best.pt", "dataset")]

    # Resuming without --init-from preserves the recorded source so a later resume with --init-from succeeds.
    r2 = main(["--smoke", "--arch", "b", "--steps", "3", "--ckpt-dir", str(ft)])
    assert r2["step"] == 3
    r3 = main(["--smoke", "--arch", "b", "--steps", "4", "--ckpt-dir", str(ft), "--init-from", url])
    assert r3["step"] == 4
    assert len(calls) == 1

    # Conflicting remote --init-from in the same ckpt_dir must fail.
    with pytest.raises(ValueError, match="conflicts with existing"):
        main(["--smoke", "--arch", "b", "--steps", "5", "--ckpt-dir", str(ft), "--init-from", "hf://user/repo/runs/other/best.pt"])

    # Malformed remote URLs and unsupported schemes must fail cleanly.
    for bad in ("hf://user/repo", "hf://user/repo/", "r2://bucket", "r2://bucket/", "s3://bucket/best.pt"):
        with pytest.raises(ValueError):
            main(["--smoke", "--arch", "b", "--steps", "1", "--ckpt-dir", str(tmp_path / "bad"), "--init-from", bad])


def test_init_from_remote_r2(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path
    from oto_train.data import pack_shards as P

    base = tmp_path / "base"
    main(["--smoke", "--arch", "b", "--steps", "1", "--ckpt-dir", str(base)])
    best_pt = base / "best.pt"

    seen = []
    temp_paths = []

    class FakeR2:
        def download_file(self, bucket, key, dst):
            seen.append((bucket, key))
            temp_paths.append(Path(dst))
            if key == "corrupt/best.pt":
                Path(dst).write_bytes(b"not a checkpoint")
                return
            shutil.copy2(best_pt, dst)

    monkeypatch.setattr(P, "_r2_client", lambda: FakeR2())

    ft = tmp_path / "ft_r2"
    url = "r2://oto-bucket//runs/clean-b-001/best.pt"
    r1 = main(["--smoke", "--arch", "b", "--steps", "2", "--ckpt-dir", str(ft), "--init-from", url])
    assert r1["step"] == 2
    assert seen == [("oto-bucket", "/runs/clean-b-001/best.pt")]
    assert not temp_paths[0].parent.exists()

    with pytest.raises(Exception):
        main(["--smoke", "--arch", "b", "--steps", "1", "--ckpt-dir", str(tmp_path / "ft_bad"), "--init-from", "r2://oto-bucket/corrupt/best.pt"])
    assert not temp_paths[1].parent.exists()


def test_isolate_and_60s_long_seq_presets():
    clean = parse_args(["--arch", "b"])
    assert mix_config(clean).p_interferer == 0.0 and loss_weights(clean).silent == 0.1
    iso = parse_args(["--arch", "b", "--isolate", "--long-seq", "--seconds", "60", "--batch-size", "4", "--lr", "1e-4"])
    assert iso.seconds == 60.0 and iso.batch_size == 4 and iso.lr == 1e-4
    mc = mix_config(iso)
    assert mc.p_interferer == 0.75 and mc.p_user_far == 0.20 and mc.p_bandlimit == 0.35 and mc.p_mid_pause == 0.50 and mc.p_background_only == 0.05
    assert mc.sir_db == (-5.0, 15.0)
    assert mc.bandlimits == (2_800.0, 3_400.0, 3_500.0, 4_000.0, 7_500.0, 8_000.0, 12_000.0)
    assert loss_weights(iso).silent == 0.25


def test_path_a_plus_presets_and_val_batches():
    clean = parse_args(["--arch", "b"])
    assert clean.val_batches == 64 and clean.export_dtype == "f16" and clean.save_every == 0
    assert parse_args(["--smoke"]).val_batches == 1
    mc_clean = mix_config(clean)
    assert mc_clean.p_hpf == 0.30 and mc_clean.p_interferer == 0.0 and mc_clean.p_second_interferer == 0.0
    mc = mix_config(parse_args(["--arch", "b", "--isolate"]))
    assert mc.p_user_far == 0.20 and mc.p_interferer == 0.75 and mc.p_background_only == 0.05
    assert mc.sir_db == (-8.0, 15.0) and mc.p_hpf == 0.30 and mc.hpf_hz == (100.0, 350.0)
    assert mc.p_second_interferer == 0.20 and mc.p_interferer_pause == 0.30
    assert 2_800.0 in mc.bandlimits and 3_400.0 in mc.bandlimits
    assert parse_args(["--export-dtype", "q8"]).export_dtype == "q8"
    with pytest.raises(SystemExit):
        parse_args(["--export-dtype", "int4"])


def test_smoke_path_a_plus_c40_h224_isolate(tmp_path):
    res = main(["--smoke", "--arch", "b", "--set", "channels=40", "--set", "gru_hidden=224", "--isolate",
                "--steps", "2", "--save-every", "1", "--ckpt-dir", str(tmp_path)])  # fmt: skip
    assert res["step"] == 2 and math.isfinite(res["loss"]) and math.isfinite(res["val"])
    o = read_otow(tmp_path / "best.otow")
    assert o.config["channels"] == 40 and o.config["gru_hidden"] == 224 and o.config["meta_step"] == 2
    latest = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert latest["step"] == 2 and latest["model_cfg"]["channels"] == 40 and latest["ema"]
    assert all(torch.isfinite(v).all() for v in latest["ema"].values() if v.dtype.is_floating_point)
    assert [p.name for p in sorted(tmp_path.glob("step-*.pt"))] == ["step-000001.pt", "step-000002.pt"]


def test_smoke_export_dtype_q8(tmp_path):
    from oto_train.export_otow import DTYPE_Q8

    res = main(["--smoke", "--arch", "b", "--set", "channels=40", "--set", "gru_hidden=224",
                "--steps", "1", "--export-dtype", "q8", "--ckpt-dir", str(tmp_path)])  # fmt: skip
    assert res["step"] == 1 and math.isfinite(res["loss"])
    otow_path = tmp_path / "best.otow"
    o = read_otow(otow_path)
    assert o.dtype == DTYPE_Q8 and o.config["channels"] == 40 and o.config["gru_hidden"] == 224
    assert otow_path.stat().st_size < 1_200_000


def test_non_finite_grad_skips_step_without_poisoning_weights(tmp_path, monkeypatch):
    from oto_train import train as T

    orig_clip = torch.nn.utils.clip_grad_norm_
    calls = {"n": 0}

    def fake_clip(params, max_norm, *a, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            for p in params:
                if p.grad is not None:
                    p.grad.fill_(float("nan"))
            return torch.tensor(float("nan"))
        return orig_clip(params, max_norm, *a, **kw)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", fake_clip)
    res = T.main(["--smoke", "--arch", "b", "--steps", "2", "--ckpt-dir", str(tmp_path)])
    assert calls["n"] == 3 and res["step"] == 2 and math.isfinite(res["loss"])
    ck = torch.load(tmp_path / "latest.pt", map_location="cpu", weights_only=True)
    assert all(torch.isfinite(v).all() for v in ck["model"].values() if v.dtype.is_floating_point)


def test_consecutive_non_finite_grads_abort(tmp_path, monkeypatch):
    from oto_train import train as T

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda *a, **kw: torch.tensor(float("nan")))
    with pytest.raises(RuntimeError, match="consecutive non-finite"):
        T.main(["--smoke", "--arch", "b", "--steps", "2", "--ckpt-dir", str(tmp_path)])
