"""Fake-quant vs integer agreement (plan 1.9, P17, G13): the integer ONNX path against the
simulation, on small networks and end to end on synthetic SSDD."""
from __future__ import annotations

import copy
import json
import pickle

import numpy as np
import pytest
import torch
from torch import nn

from quant import agreement as A
from quant import integer as I
from quant.affine import fake_quant_weight
from quant.qmodel import QuantModel
from train import run

import fixtures
from test_train import det_cfg, prepare


class Small(nn.Module):
    """Conv-BN-SiLU blocks with stride, 1x1, a concatenation and a residual add."""

    def __init__(self):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(3, 8, 3, 2, 1), nn.BatchNorm2d(8), nn.SiLU())
        self.b = nn.Sequential(nn.Conv2d(8, 8, 3, 1, 1), nn.BatchNorm2d(8), nn.SiLU())
        self.c = nn.Conv2d(16, 4, 1)
        self.d = nn.Conv2d(4, 4, 3, 1, 2, dilation=2)

    def forward(self, x):
        a = self.a(x)
        y = self.c(torch.cat([a, self.b(a)], 1))
        return y + self.d(y)


def _calibrated(model, bits=8, per_channel=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    xs = [torch.randn(2, 3, 32, 32, generator=g) for _ in range(3)]
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):          # non-trivial statistics to fold
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
    qm = QuantModel(model.eval(), bits=bits, per_channel=per_channel, example=xs[0][:1])
    qm.calibrate(xs, "mse")
    return qm, xs


def test_weight_codes_dequantize_to_the_simulation_weights():
    w = torch.randn(6, 3, 3, 3)
    q, s = I.weight_codes(w)
    assert q.dtype == np.int8 and np.abs(q).max() <= 127
    torch.testing.assert_close(torch.from_numpy(q.astype(np.float32) * s.reshape(-1, 1, 1, 1)),
                               fake_quant_weight(w), rtol=0, atol=1e-7)


def test_each_layer_alone_matches_the_simulation(tmp_path):
    torch.manual_seed(0)
    qm, xs = _calibrated(Small())
    res = I.layer_check(qm, xs[0], I.layer_sessions(qm))
    assert set(res) == set(qm.qconvs) and len(res) == 4
    assert all(r["code_flips"] == 0 for r in res.values())
    assert max(r["max_rel_err"] for r in res.values()) < 1e-5


def test_integer_model_runs_on_integer_kernels_and_tracks_the_simulation(tmp_path):
    import onnx
    torch.manual_seed(0)
    qm, xs = _calibrated(Small())
    im = I.IntegerModel(qm, tmp_path, codes=True)
    x = xs[1]
    with torch.no_grad():
        sim = qm(x)
    out = im(x)
    assert out.shape == sim.shape
    assert float((out - sim).abs().max()) <= 0.05 * float(sim.abs().max())
    files = list(tmp_path.glob("*.onnx"))
    assert len(files) == 1                                   # one graph per input size
    ops = [n.op_type for n in onnx.load(str(files[0])).graph.node]
    assert ops.count("ConvInteger") == 4 and "Conv" not in ops
    assert ops.count("QuantizeLinear") == 4
    _, codes = I.torch_codes(qm, x[1:])
    first = qm.execution_order(x[:1])[0]
    np.testing.assert_array_equal(codes[first], im.last_codes[first])   # same input, same codes
    im(torch.randn(1, 3, 64, 64))
    assert len(list(tmp_path.glob("*.onnx"))) == 2


@pytest.mark.parametrize("bits,per_channel", [(4, False), (8, True)])
def test_integer_path_is_int8_per_tensor_only(bits, per_channel):
    qm, _ = _calibrated(Small(), bits=bits, per_channel=per_channel)
    if bits == 4:                       # the Q4 first/last layers keep 8 bits, the rest do not
        assert any(a.bits == 4 for a in qm.quantizers().values())
    with pytest.raises(ValueError, match="INT8 per-tensor"):
        I.check_supported(qm)
    qm8, _ = _calibrated(Small())
    qm8.set_mode("fp32")
    with pytest.raises(ValueError, match="static PTQ"):
        I.check_supported(qm8)


@pytest.mark.parametrize("encoder", ["resnet18", "resnet34"])
def test_every_unet_batchnorm_is_folded_and_fp32_is_unchanged(encoder):
    """The ResNet encoder keeps its BatchNorms as .bn1/.bn2 beside .conv1/.conv2; they are
    folded like the rest, as an integer engine would fold them before quantizing weights."""
    import segmentation_models_pytorch as smp
    torch.manual_seed(0)
    net = smp.Unet(encoder, encoder_weights=None, in_channels=4, classes=2).eval()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5)
            m.bias.data.uniform_(-0.2, 0.2)
    x = torch.randn(2, 4, 64, 64)
    with torch.no_grad():
        ref = net(x)
    n_bn = sum(isinstance(m, nn.BatchNorm2d) for m in net.modules())
    qm = QuantModel(copy.deepcopy(net), bits=8, per_channel=False, example=x[:1])
    assert qm.n_folded == n_bn
    assert not any(isinstance(m, nn.BatchNorm2d) for m in qm.modules())
    qm.set_mode("fp32", weights=False)
    with torch.no_grad():
        torch.testing.assert_close(qm(x), ref, rtol=1e-4, atol=1e-5 * float(ref.abs().max()))


def test_unet_converts_every_convolution(tmp_path):
    import onnx
    import segmentation_models_pytorch as smp
    torch.manual_seed(0)
    net = smp.Unet("resnet18", encoder_weights=None, in_channels=3, classes=2).eval()
    g = torch.Generator().manual_seed(0)
    xs = [torch.randn(1, 3, 64, 64, generator=g) for _ in range(2)]
    qm = QuantModel(net, bits=8, per_channel=False, example=xs[0])
    qm.calibrate(xs, "minmax")
    im = I.IntegerModel(qm, tmp_path)
    out = im(xs[1])
    assert out.shape == (1, 2, 64, 64)
    ops = [n.op_type for n in onnx.load(str(next(tmp_path.glob("*.onnx")))).graph.node]
    assert ops.count("ConvInteger") == len(qm.qconvs) and "Conv" not in ops
    res = I.layer_check(qm, xs[1], I.layer_sessions(qm))
    assert all(r["code_flips"] == 0 and r["max_rel_err"] < 1e-4 for r in res.values())


def test_committed_config():
    cfg = A.load_cfg()
    assert (cfg["dataset"], cfg["seed"], cfg["calibrator"]) == ("hrsid", 0, "mse")
    assert cfg["sample"]["role"] == "val_stream"        # no test tile before the freeze
    assert cfg["tolerance"] == {"layer_rel_err": 1e-4, "metric": 0.005}


def test_agreement_end_to_end_on_ssdd(tmp_path):
    fixtures.make_ssdd(tmp_path / "raw", n_train=48, n_test=20)
    data_cfg = prepare("ssdd", tmp_path / "raw", tmp_path / "data",
                       {"val_stream": {"fraction": 0.4, "seed": 0}})
    run.fit("ssdd", det_cfg(tmp_path, seeds=(0,)), data_cfg, runs_dir=tmp_path / "runs",
            device="cpu")
    cfg = {**A.load_cfg(), "dataset": "ssdd", "sample": {"role": "val_stream", "n_tiles": 6,
                                                         "seed": 0}, "layer_tiles": 2}
    res = A.run("ssdd", cfg, tmp_path / "runs", data_cfg=data_cfg)
    out = res["out_dir"]
    assert out == tmp_path / "runs" / "integer" / "ssdd"
    saved = json.loads((out / "agreement.json").read_text())
    assert saved["n_tiles"] == 6 and saved["n_layers"] == 64 and saved["metric"] == "mAP50"
    assert saved["layer_code_flips"] == 0 and saved["layers_ok"]
    assert saved["agree"] == (saved["layers_ok"] and abs(saved["diff"]) <= 0.005)
    md = (out / "agreement.md").read_text()
    assert md.startswith("# Integer agreement note: ssdd") and "Verdict" in md
    # the sample is validation tiles only, and fixed
    from train import data as tdata
    table = tdata.tile_table("ssdd", data_cfg)
    rows = A.sample_rows(table, cfg)
    assert set(rows["role"]) == {"val_stream"}
    assert rows["tile_id"].tolist() == A.sample_rows(table, copy.deepcopy(cfg))["tile_id"].tolist()
    units = pickle.loads((tmp_path / "runs" / saved["run_id"] / "units.pkl").read_bytes())
    assert units["simulation"]["tile_id"] == units["integer"]["tile_id"] == rows["tile_id"].tolist()
