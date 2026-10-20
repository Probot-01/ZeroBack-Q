"""Quantization library (1.6) and ZeroBack-Q core (1.7): closed forms and synthetic checks."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch import nn

from eval.stats import drift_guard_floor, predicted_t90_moments
from quant.affine import fake_quant, params_from_bounds
from quant.calibrators import HistObserver, brute_force_mse_bounds, mse_bounds
from quant.qmodel import QuantModel, fold_bn
from zbq.attach import attach
from zbq.core import ZBQ, ZBQConfig, calibration_stats
from zbq.kstar import k_star
from zbq.p2 import P2, p2_batched


# ------------------------------------------------------------------------ quantizer
def test_affine_quantizer_eqs_1_to_4():
    s, z = params_from_bounds(torch.tensor([-1.0]), torch.tensor([3.0]), 8)
    assert s.item() == pytest.approx(4 / 255) and z.item() == round(1 / (4 / 255))
    x = torch.tensor([-2.0, -1.0, 0.0, 1.234, 3.0, 9.0])
    y = fake_quant(x, s, z, 8)
    assert y[0] == y[1] and y[-1] == y[-2]               # clipped at the bounds
    assert (y[1:5] - x[1:5]).abs().max() <= s / 2 + 1e-6  # rounding error <= s/2


@pytest.mark.parametrize("unsigned", [True, False])
def test_mse_calibrator_matches_brute_force(unsigned):
    torch.manual_seed(0)
    x = torch.randn(1, 1, 64, 64) * 2
    x = torch.relu(x) if unsigned else x + 0.3 * torch.randn_like(x) ** 3
    obs = HistObserver(per_channel=True)
    obs.observe(x)
    obs.start_hist()
    obs.observe(x)
    a, b = mse_bounds(obs, 4)
    ba, bb, bmse = brute_force_mse_bounds(x, 4, unsigned)
    s, z = params_from_bounds(a, b, 4)
    mse = float(((fake_quant(x.reshape(-1), s, z, 4) - x.reshape(-1)) ** 2).mean())
    assert mse <= bmse * 1.02                             # histogram search is within 2%


def test_bn_folding_is_exact():
    torch.manual_seed(0)
    conv, bn = nn.Conv2d(3, 5, 3, padding=1), nn.BatchNorm2d(5)
    bn.running_mean.uniform_(-1, 1)
    bn.running_var.uniform_(0.5, 2)
    bn.weight.data.uniform_(0.5, 2)
    bn.eval()
    x = torch.randn(2, 3, 8, 8)
    assert torch.allclose(bn(conv(x)), fold_bn(conv, bn)(x), atol=1e-5)


def tiny_net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
                         nn.Conv2d(8, 8, 3, padding=1), nn.BatchNorm2d(8), nn.SiLU(),
                         nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(8, 2, 1)).eval()


def test_placement_first_last_8bit_in_int4():
    qm = QuantModel(tiny_net(), bits=4, per_channel=True, example=torch.randn(1, 3, 16, 16))
    assert qm.n_folded == 2 and len(qm.qconvs) == 4
    bits = {n: q.act.bits for n, q in qm.qconvs.items()}
    order = qm.execution_order(torch.randn(1, 3, 16, 16))
    assert bits[order[0]] == 8 and bits[order[-1]] == 8 and bits[order[1]] == 4


def test_static_ptq_close_to_fp32_at_int8():
    qm = QuantModel(tiny_net(), bits=8, per_channel=True, example=torch.randn(1, 3, 16, 16))
    tiles = [torch.randn(1, 3, 16, 16) for _ in range(8)]
    x = torch.randn(1, 3, 16, 16)
    qm.set_mode("fp32", weights=False)
    ref = qm(x)
    qm.calibrate(tiles, "mse")
    out = qm(x)
    assert torch.nn.functional.cosine_similarity(ref.flatten(), out.flatten(), dim=0) > 0.99


# ---------------------------------------------------------------------------- k*, P2
def test_k_star_eq_33():
    assert k_star(8) == pytest.approx(3.92, abs=0.005)
    assert k_star(4) == pytest.approx(2.52, abs=0.005)


def test_p2_batched_equals_reference_and_converges():
    rng = np.random.default_rng(0)
    x = rng.standard_t(3, size=(5, 2000))
    ref = []
    for row in x:
        e = P2(0.99)
        for v in row:
            e.add(v)
        ref.append(e.value())
    assert np.array_equal(np.array(ref), p2_batched(x, 0.99))
    big = rng.normal(size=(1, 200_000))
    assert p2_batched(big, 0.99)[0] == pytest.approx(2.326, abs=0.05)


# ------------------------------------------------------------------- ZeroBack-Q core
def make(eta=0.1, shape=(4,), unsigned=True, **kw):
    cfg = ZBQConfig(eta=eta, **kw)
    uns = torch.tensor([unsigned] * shape[0])
    torch.manual_seed(1)
    cal = [torch.relu(torch.randn(1, shape[0], 16, 16)) if unsigned
           else torch.randn(1, shape[0], 16, 16) for _ in range(8)]
    z = ZBQ(cfg, uns)
    z.init_from_calibration(calibration_stats(cal, cfg.per_channel, cfg.p, uns))
    return z


def test_eta_zero_keeps_initial_parameters_exactly():
    z = make(eta=0.0)
    s0, z0 = z.scale.clone(), z.zero.clone()
    for _ in range(60):
        z(torch.relu(torch.randn(1, 4, 16, 16)) * 5)
    assert torch.equal(z.scale, s0) and torch.equal(z.zero, z0)


def test_warm_up_is_observe_only():
    z = make(t0=20)
    s0 = z.scale.clone()
    for _ in range(20):
        z(torch.relu(torch.randn(1, 4, 16, 16)) * 5)
    assert torch.equal(z.scale, s0)
    z(torch.relu(torch.randn(1, 4, 16, 16)) * 5)
    assert not torch.equal(z.scale, s0)


def test_next_tile_causality():
    z = make()
    for _ in range(30):
        z(torch.relu(torch.randn(1, 4, 16, 16)) * 3)
    x = torch.relu(torch.randn(1, 4, 16, 16)) * 3
    s, zz = z.scale.clone(), z.zero.clone()
    out = z(x)
    expect = fake_quant(x, s.flatten().float(), zz.flatten().float(), 8)
    assert torch.allclose(out.float(), expect, atol=1e-6)


def test_eq_23_moment_step_response():
    eta = 0.1
    z = make(eta=eta)
    mu0 = z.mu.clone()
    step = torch.full((1, 4, 16, 16), 7.0)
    n = math.ceil(predicted_t90_moments(eta, 0.1))
    for _ in range(n):
        z(step)
    gap = (7.0 - z.mu) / (7.0 - mu0)
    assert torch.all(gap <= 0.1 + 1e-9) and torch.all(gap > 0.1 * (1 - eta) - 1e-9)


def test_eq_39_corridor_and_eq_40_floor():
    delta = 0.05
    z = make(eta=1.0, t0=0, delta=delta)
    s0 = z.scale.clone()
    tiles = 0
    while torch.any(z.scale < 2 * s0):
        z(torch.relu(torch.randn(1, 4, 16, 16)) * 50)
        tiles += 1
        assert torch.all(z.scale <= s0 * (1 + delta) ** tiles * (1 + 1e-9))
    assert tiles >= drift_guard_floor(2.0, delta) == 15


def test_synthetic_scale_shift_tracks_known_optimum():
    """Calibrated on N(0,1) ReLU; the stream is the same distribution scaled x2, so the
    optimal interval doubles; after convergence the scale ratio is ~2."""
    z = make(eta=0.1)
    s0 = z.scale.clone()
    for _ in range(150):
        z(torch.relu(torch.randn(1, 4, 16, 16)) * 2)
    ratio = (z.scale / s0).flatten()
    assert torch.all((ratio > 1.8) & (ratio < 2.2))


def test_heavy_tailed_small_tiles_stay_bounded():
    """Student-t (df=2) on 4x4 tiles: P2 sees 16 values per tile. The loop must stay finite
    and inside the corridor. Finding (G2/G6 note): with 16 values P2 at p = 0.999 has not left
    its start-up markers, so the tracked quantile sits far below the true tail and the clamp
    of Eq. (31) clips ~25% of each tile. Large tiles do not show this."""
    z = make(eta=0.1, unsigned=False)
    s0 = z.scale.clone()
    torch.manual_seed(0)
    for t in range(1, 101):
        x = torch.distributions.StudentT(2.0).sample((1, 4, 4, 4))
        z(x)
        assert torch.isfinite(z.scale).all()
        assert torch.all(z.scale <= s0 * 1.05 ** t * (1 + 1e-9))
    small = np.mean([e["clip_mass"] for e in z.log[-20:]])
    big = make(eta=0.1, unsigned=False)
    for _ in range(100):
        big(torch.distributions.StudentT(2.0).sample((1, 4, 64, 64)))
    large = np.mean([e["clip_mass"] for e in big.log[-20:]])
    assert large < 0.02 < small


def test_stream_parallel_equals_separate_streams():
    torch.manual_seed(3)
    xs = [torch.relu(torch.randn(2, 4, 8, 8)) * (1 + i / 20) for i in range(40)]
    both = make()
    both = ZBQ(both.cfg, both.unsigned, n_streams=2)
    st = calibration_stats([torch.relu(torch.randn(1, 4, 8, 8)) for _ in range(4)], True, 0.999,
                           torch.tensor([True] * 4))
    both.init_from_calibration(st)
    singles = [ZBQ(both.cfg, both.unsigned, 1) for _ in range(2)]
    for s in singles:
        s.init_from_calibration(st)
    for x in xs:
        out = both(x)
        for i, s in enumerate(singles):
            assert torch.allclose(out[i:i + 1], s(x[i:i + 1]))
    assert torch.allclose(both.scale[1], singles[1].scale[0])


def test_attach_to_model_eta_zero_reproduces_rule_static():
    qm = QuantModel(tiny_net(), bits=8, per_channel=True, example=torch.randn(1, 3, 16, 16))
    calib = [torch.randn(1, 3, 16, 16) for _ in range(6)]
    zs = attach(qm, calib, ZBQConfig(eta=0.0, p2_subsample=64))
    params = {n: (z.scale.flatten().float(), z.zero.flatten().float()) for n, z in zs.items()}
    stream = [torch.randn(1, 3, 16, 16) * (1 + t / 10) for t in range(30)]
    zbq_out = [qm(x) for x in stream]
    qm.set_mode("static", weights=True)
    qm.set_params(params)
    static_out = [qm(x) for x in stream]
    assert all(torch.equal(a, b) for a, b in zip(zbq_out, static_out))


def test_yolo_last_layers_are_head_branches_not_dfl():
    from ultralytics.nn.tasks import DetectionModel
    qm = QuantModel(DetectionModel("yolov8n.yaml", verbose=False), bits=4, per_channel=True,
                    example=torch.randn(1, 3, 64, 64))
    assert qm.high_precision == {"model.0.conv"} | {f"model.22.cv{b}.{i}.2"
                                                    for b in (2, 3) for i in range(3)}


def test_batched_mse_calibrator_equals_channel_by_channel():
    """mse_bounds scores channels in batches; the result is the per-channel `_hist_mse` argmin."""
    from quant.calibrators import _hist_mse, candidates
    torch.manual_seed(1)
    x = torch.cat([torch.relu(torch.randn(2, 5, 16, 16)), torch.randn(2, 6, 16, 16) * 3,
                   torch.randn(2, 1, 16, 16) - 9], dim=1)          # unsigned, signed, all < 0
    obs = HistObserver(per_channel=True)
    obs.observe(x)
    obs.start_hist()
    obs.observe(x)
    for budget in (2 ** 24, 1):                                    # one batch, one channel each
        a, b = mse_bounds(obs, 4, budget=budget)
        centers, hist = obs.centers(), obs.hist.cpu()
        for c in range(x.shape[1]):
            ca, cb = candidates(float(obs.lo[c]), float(obs.hi[c]), bool(obs.unsigned[c]))
            k = int(torch.argmin(_hist_mse(centers[c], hist[c], ca, cb, 4)))
            assert (a[c], b[c]) == (ca[k].float(), cb[k].float())
