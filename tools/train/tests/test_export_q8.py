"""``.otow`` q8 (``DTYPE_Q8 = 3``, per-row symmetric int8) in the exporter, against the Rust kernel.

* The exporter writes the kernel's golden q8 file byte for byte (``format.rs``
  ``q8_golden_file_is_pinned`` pins the same SHA-256).
* ``read_otow`` dequantizes exactly as ``Otow::parse`` and rejects the same corruptions.
* A q8 export runs in the Rust kernel (``oto1_bench --eval``) at <= -90 dB from PyTorch on the
  dequantized weights, including the C=40, H=224 Candidate B the format exists for.
"""

from __future__ import annotations

import hashlib
import shutil
import struct

import numpy as np
import pytest
import torch

from conftest import rel_db
from oto_train.export_otow import (
    DTYPE_F16, DTYPE_F32, DTYPE_Q8, OtowError, _randomise_bn, export, main, model_from_otow, quantize_q8,
    read_otow, write_otow,
)
from oto_train.models import build_model

#: ``Q8_GOLDEN_SHA256`` in ``crates/oto-dsp/src/oto1/format.rs``.
GOLDEN_SHA256 = "72933aac4750a6825956cf776f47fdb29290fea5a2756faec429e23b77c580e9"
WIRE_BUDGET = 1_500_000


def _golden_tensors() -> dict[str, np.ndarray]:
    f = np.float32
    return {
        "w": np.array(
            [[127.0, 63.5, -0.5, 1.5], [0.0, -0.0, 0.0, 0.0], [3.0e38, -1.0e-3, 1.0e-45, 2.5],
             [1.0e-44, -1.0e-44, 0.0, 1.0e-45]], dtype=f),  # fmt: skip
        "b": np.array([0.1, -2.0, 1.0e-5], dtype=f),
        "c": np.array([0.3, -0.7, 0.11, -1.0e-3, 5.0e-4, 1.0e-3], dtype=f).reshape(2, 1, 1, 3),
    }


def _golden(tmp_path) -> bytes:
    return write_otow(tmp_path / "golden.otow", _golden_tensors(), {"arch": "oto1-b", "channels": 2}, 2, DTYPE_Q8)


def _entries(blob: bytes) -> list[tuple[str, int, int, tuple[int, ...]]]:
    """``(name, dtype, offset, shape)`` per directory entry."""
    n, table = struct.unpack_from("<2I", blob, 24)
    out = []
    for i in range(n):
        e = table + 96 * i
        ndim, *shape, dt, off = struct.unpack_from("<I4II Q", blob, e + 64)
        out.append((blob[e : e + 64].rstrip(b"\0").decode(), dt, off, tuple(shape[:ndim])))
    return out


def _resign(b: bytearray) -> bytes:
    b[32:64] = hashlib.sha256(bytes(b[64:])).digest()
    return bytes(b)


def test_matches_rust_golden_byte_for_byte(tmp_path):
    blob = _golden(tmp_path)
    assert hashlib.sha256(blob).hexdigest() == GOLDEN_SHA256
    assert struct.unpack_from("<I", blob, 12)[0] == DTYPE_Q8
    assert [(n, dt) for n, dt, _, _ in _entries(blob)] == [("w", DTYPE_Q8), ("b", DTYPE_F16), ("c", DTYPE_Q8)]
    o = read_otow(blob)
    assert o.dtype == DTYPE_Q8
    np.testing.assert_array_equal(o.tensors["w"][0], [127.0, 64.0, 0.0, 2.0])  # ties to even
    np.testing.assert_array_equal(o.tensors["w"][1], 0.0)
    np.testing.assert_array_equal(o.tensors["w"][3], 0.0)  # underflowed scale -> zeros
    np.testing.assert_array_equal(o.tensors["b"], _golden_tensors()["b"].astype(np.float16).astype(np.float32))


def test_layout_is_scales_then_codes(tmp_path):
    blob = _golden(tmp_path)
    name, _, off, shape = _entries(blob)[2]
    assert name == "c" and shape == (2, 1, 1, 3)
    scales, q = quantize_q8(_golden_tensors()["c"])
    assert scales.dtype == np.dtype("<f4") and q.dtype == np.int8 and q.shape == (2, 3)
    assert blob[off : off + 8] == scales.tobytes()
    assert blob[off + 8 : off + 14] == q.tobytes()
    assert blob[off + 14 : off + 64] == bytes(50)  # zero padding
    np.testing.assert_array_equal(scales, np.float32([0.7, 1.0e-3]) / np.float32(127))
    assert q.min() >= -127 and q.max() <= 127 and q[0, 1] == -127 and q[1, 2] == 127


def test_quantization_error_is_half_a_step():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 3, 5)).astype(np.float32) * rng.uniform(1e-3, 10, (64, 1, 1)).astype(np.float32)
    scales, q = quantize_q8(w)
    back = (q.astype(np.float32) * scales[:, None]).reshape(w.shape)
    step = scales[:, None, None]
    assert (np.abs(back - w) <= 0.5 * step * 1.0001).all()


def test_rejects_corrupt_q8(tmp_path):
    good = _golden(tmp_path)
    _, _, off, _ = _entries(good)[0]
    for bad in (np.nan, np.inf, -np.inf, -1.0):
        b = bytearray(good)
        b[off + 4 : off + 8] = struct.pack("<f", bad)
        with pytest.raises(OtowError, match="q8 scale"):
            read_otow(_resign(b))
    b = bytearray(good)
    b[off + 16] = 0x80
    with pytest.raises(OtowError, match="-128"):
        read_otow(_resign(b))
    b = bytearray(good)
    b[off : off + 4] = struct.pack("<f", np.finfo(np.float32).max)
    with pytest.raises(OtowError, match="non-finite"):
        read_otow(_resign(b))
    # A q8 entry in an f16 file.
    b = bytearray(good)
    b[12:16] = struct.pack("<I", DTYPE_F16)
    with pytest.raises(OtowError, match="bad entry"):
        read_otow(_resign(b))
    # Rows grown past the end of the file.
    b = bytearray(good)
    table = struct.unpack_from("<I", good, 28)[0]
    b[table + 68 : table + 72] = struct.pack("<I", 1 << 20)
    with pytest.raises(OtowError, match="out of bounds"):
        read_otow(_resign(b))


def test_writer_rejects_unrepresentable_q8(tmp_path):
    with pytest.raises(ValueError, match="past f32 max"):
        write_otow(tmp_path / "x", {"w": np.full((1, 2), np.finfo(np.float32).max)}, {}, 2, DTYPE_Q8)
    with pytest.raises(ValueError, match="non-finite"):
        write_otow(tmp_path / "x", {"w": np.array([[1.0, np.nan]], dtype=np.float32)}, {}, 2, DTYPE_Q8)
    with pytest.raises(ValueError, match="dtype"):
        write_otow(tmp_path / "x", {"w": np.ones((1, 2))}, {}, 2, 4)


@pytest.mark.parametrize("arch", ["a", "b"])
def test_export_q8_roundtrip(arch, tmp_path):
    m = build_model(arch)
    _randomise_bn(m, 1)
    m.eval()
    blob = export(m, tmp_path / f"{arch}.otow", DTYPE_Q8)
    o = read_otow(blob)
    ref = m.export_tensors()
    assert list(o.tensors) == list(ref)
    for (name, dt, _, shape), (k, v) in zip(_entries(blob), ref.items(), strict=True):
        assert name == k and shape == tuple(v.shape)
        assert dt == (DTYPE_Q8 if v.ndim >= 2 else DTYPE_F16), name
        if v.ndim >= 2:
            s, q = quantize_q8(v.numpy())
            np.testing.assert_array_equal(o.tensors[k], (q.astype(np.float32) * s[:, None]).reshape(v.shape))
    x = 0.1 * torch.randn(1, 512 * 30)
    with torch.no_grad():
        db = rel_db(model_from_otow(blob)(x)["wav"], m(x)["wav"])
    print(f"{arch}: q8 weights vs f32 {db:.1f} dB, {len(blob):,} bytes")
    assert db < -25


def test_cli_dtype_q8(tmp_path, capsys):
    out = tmp_path / "b.otow"
    main(["--arch", "b", "--random", "--seed", "2", "--out", str(out), "--dtype", "q8"])
    assert "wrote" in capsys.readouterr().out
    assert read_otow(out.read_bytes()).dtype == DTYPE_Q8


def test_c40_h224_fits_the_wire_budget(tmp_path):
    torch.manual_seed(4)
    m = build_model("b", channels=40, gru_hidden=224).eval()
    sizes = {name: len(export(m, tmp_path / f"{name}.otow", dt)) for name, dt in
             (("f32", DTYPE_F32), ("f16", DTYPE_F16), ("q8", DTYPE_Q8))}  # fmt: skip
    params = sum(v.numel() for v in m.export_tensors().values())
    try:
        import brotli

        br = len(brotli.compress((tmp_path / "q8.otow").read_bytes(), quality=11))
    except ImportError:
        br = None
    print(f"B C=40 H=224: {params:,} params, .otow {sizes}, q8 brotli-11 {br}")
    assert 1_090_000 < params < 1_110_000
    assert sizes["q8"] < WIRE_BUDGET < sizes["f16"]
    assert br is None or br < WIRE_BUDGET


# -- PyTorch q8 export -> Rust kernel --------------------------------------------------------------


@pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")
@pytest.mark.parametrize(
    "arch,cfg",
    [("a", {}), ("b", {}), ("b", {"channels": 40, "gru_hidden": 224})],
    ids=["a-default", "b-default", "b-c40-h224"],
)
def test_q8_export_in_rust(arch, cfg, tmp_path):
    from test_rust_parity import _check_pytorch_to_rust

    torch.manual_seed(3)
    m = build_model(arch, **cfg)
    _randomise_bn(m, 3)
    m.eval()
    path = tmp_path / f"{arch}-q8.otow"
    export(m, path, DTYPE_Q8)
    # PyTorch runs on the dequantized weights; the kernel must reproduce it to -90 dB.
    _check_pytorch_to_rust(path, tmp_path, f"{arch.upper()} q8 {cfg or 'default'}")


@pytest.mark.skipif(shutil.which("cargo") is None or shutil.which("node") is None, reason="needs cargo and node")
@pytest.mark.parametrize("arch", ["a", "b"])
def test_q8_export_in_wasm(arch, tmp_path):
    from test_rust_parity import WASM, _check_pytorch_to_rust

    if not (WASM / "oto-simd.wasm").exists():
        pytest.skip("needs web/public/demo/wasm builds")
    torch.manual_seed(3)
    m = build_model(arch)
    _randomise_bn(m, 3)
    m.eval()
    path = tmp_path / f"{arch}-q8-wasm.otow"
    export(m, path, DTYPE_Q8)
    _check_pytorch_to_rust(path, tmp_path, f"{arch.upper()} q8", wasm=True)


def test_export_ckpt_uses_checkpoint_own_val_loss(tmp_path):
    from dataclasses import asdict

    from oto_train.export_otow import main as export_main, read_otow

    m = build_model("b")
    base_ck = {"arch": "b", "model_cfg": asdict(m.cfg), "model": m.state_dict(), "step": 20, "best_val": 0.15}
    # Distinct val_loss on latest.pt must not be overwritten with best_val.
    p_latest = tmp_path / "latest.pt"
    torch.save({**base_ck, "val_loss": 0.22}, p_latest)
    out_latest = tmp_path / "latest.otow"
    export_main(["--ckpt", str(p_latest), "--out", str(out_latest), "--dtype", "q8"])
    assert read_otow(out_latest).config["meta_val_loss"] == pytest.approx(0.22)
    # Unvalidated checkpoint (val_loss=None) omits meta_val_loss rather than advertising best_val.
    p_mid = tmp_path / "mid.pt"
    torch.save({**base_ck, "val_loss": None}, p_mid)
    out_mid = tmp_path / "mid.otow"
    export_main(["--ckpt", str(p_mid), "--out", str(out_mid), "--dtype", "q8"])
    assert "meta_val_loss" not in read_otow(out_mid).config


def test_read_otow_rejects_overlapping_payloads(tmp_path):
    import hashlib
    import struct

    from oto_train.export_otow import ENTRY_LEN, NAME_LEN, OtowError, read_otow, write_otow

    p = tmp_path / "two.otow"
    write_otow(p, {"a": np.ones((2, 4), np.float32), "b": np.ones((2, 4), np.float32)}, {"channels": 2}, 2, DTYPE_Q8)
    blob = bytearray(p.read_bytes())
    table_offset = struct.unpack_from("<I", blob, 28)[0]
    off0 = struct.unpack_from("<Q", blob, table_offset + NAME_LEN + 24)[0]
    # Point entry 1 at entry 0's payload and recompute SHA-256.
    struct.pack_into("<Q", blob, table_offset + ENTRY_LEN + NAME_LEN + 24, off0)
    blob[32:64] = hashlib.sha256(blob[64:]).digest()
    p.write_bytes(blob)
    with pytest.raises(OtowError, match="overlapping"):
        read_otow(p)
