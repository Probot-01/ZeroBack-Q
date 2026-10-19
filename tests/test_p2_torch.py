"""Torch P^2 (p2_torch) against the scalar reference P2, and the deferred one-call-per-tile
ZeroBack-Q update against the per-quantizer update."""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from torch import nn

from quant.qmodel import QuantModel
from zbq.attach import attach, zbq_forward
from zbq.core import ZBQ, ZBQConfig, calibration_stats, flush, subsample_index, tile_quantiles
from zbq.p2 import P2, p2_batched, p2_batched_numpy, p2_torch


def ref(row, p):
    e = P2(p)
    for v in row:
        e.add(v)
    return e.value()


def streams(rng, n):
    """Random and adversarial rows of length n."""
    out = {
        "normal": rng.normal(size=n),
        "student_t2": rng.standard_t(2, size=n),
        "relu_mostly_zero": np.maximum(rng.normal(-1.5, 1, size=n), 0),
        "constant": np.full(n, 3.0),
        "ascending": np.arange(n, dtype=float),
        "descending": -np.arange(n, dtype=float),
        "few_levels": rng.integers(0, 4, size=n).astype(float),
        "alternating_extremes": np.where(np.arange(n) % 2 == 0, 1e6, -1e6),
        "spike_at_end": np.r_[rng.normal(size=n - 1), 1e9],
        "tiny_scale": rng.normal(size=n) * 1e-30,
        "huge_scale": rng.normal(size=n) * 1e30,
        "first_five_tied": np.r_[np.zeros(5), rng.normal(size=n - 5)],
    }
    return out


@pytest.mark.parametrize("compile", [True, False])
@pytest.mark.parametrize("p", [0.999, 0.001, 0.5, 0.99])
@pytest.mark.parametrize("n", [5, 6, 7, 16, 257, 2000])
def test_p2_torch_equals_reference_exactly(p, n, compile):
    rng = np.random.default_rng(n)
    rows = streams(rng, n)
    x = np.stack(list(rows.values()))
    got = p2_torch(torch.from_numpy(x), p, compile=compile).numpy()
    for (name, row), g in zip(rows.items(), got):
        assert g == ref(row, p), name


def test_p2_torch_short_rows_follow_reference_rule():
    rng = np.random.default_rng(1)
    for n in range(0, 5):
        x = rng.normal(size=(3, n))
        got = p2_torch(torch.from_numpy(x), 0.999).numpy()
        for row, g in zip(x, got):
            r = ref(row, 0.999)
            assert (np.isnan(g) and np.isnan(r)) or g == r


@pytest.mark.parametrize("compile", [True, False])
def test_p2_torch_per_row_p_and_lengths_in_one_call(compile):
    """One call with mixed p and padded rows of different lengths equals each row alone."""
    rng = np.random.default_rng(2)
    lengths = [0, 1, 4, 5, 6, 64, 300, 1000]
    width = max(lengths)
    ps = [0.999, 0.001] * 4
    x = np.full((len(lengths), width), np.nan)       # padding must never be read
    rows = []
    for i, n in enumerate(lengths):
        rows.append(rng.standard_t(3, size=n))
        x[i, :n] = rows[-1]
    got = p2_torch(torch.from_numpy(x), torch.tensor(ps, dtype=torch.float64),
                   torch.tensor(lengths), compile=compile).numpy()
    for row, p, g in zip(rows, ps, got):
        r = ref(row, p)
        assert (np.isnan(g) and np.isnan(r)) or g == r


def test_p2_batched_wrapper_equals_numpy_version():
    rng = np.random.default_rng(3)
    x = rng.standard_t(3, size=(300, 512))
    assert np.array_equal(p2_batched(x, 0.999), p2_batched_numpy(x, 0.999))


def test_p2_torch_float32_close_to_float64():
    """float32 (an option on the GPU) is not bit-exact; on smooth data it stays close."""
    rng = np.random.default_rng(4)
    x = torch.from_numpy(rng.normal(size=(200, 1024)))
    a = p2_torch(x, 0.999)
    b = p2_torch(x.float(), 0.999).double()
    assert torch.allclose(a, b, rtol=1e-3, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU here")
@pytest.mark.parametrize("compile", [True, False])
def test_p2_torch_cuda_equals_reference(compile):
    rng = np.random.default_rng(5)
    rows = streams(rng, 300)
    x = torch.from_numpy(np.stack(list(rows.values())))
    got = p2_torch(x.cuda(), 0.999, compile=compile).cpu().numpy()
    for (name, row), g in zip(rows.items(), got):
        assert g == ref(row, 0.999), name


def test_tile_quantiles_equal_earlier_numpy_path():
    """tile_quantiles now runs p2_torch; compare with the earlier numpy code path."""
    torch.manual_seed(0)
    f = torch.randn(3, 6, 200)
    signed = torch.tensor([True, False, True, True, False, False])
    for m in (None, 64, 500):
        qh, ql = tile_quantiles(f, 0.999, signed, m)
        a = f.double().numpy().reshape(18, 200)
        idx = subsample_index(200, m)
        if idx is not None:
            a = a[:, idx]
        assert np.array_equal(qh.numpy().reshape(-1), p2_batched_numpy(a, 0.999))
        rows = np.tile(signed.numpy(), 3)
        lo = ql.numpy().reshape(-1)
        assert np.isnan(lo[~rows]).all()
        assert np.array_equal(lo[rows], p2_batched_numpy(a[rows], 0.001))


# ------------------------------------------------- deferred update, one P^2 call per tile
def strided_net():
    """Spatial size shrinks 16 -> 8 -> 4 -> 2, so quantizers see 256, 64, 16 and 4 values per
    channel: with p2_subsample=32 the P^2 rows have different lengths, and the last ones go
    through the fewer-than-5-values rule."""
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.SiLU(),
                         nn.Conv2d(8, 8, 3, stride=2, padding=1), nn.ReLU(),
                         nn.Conv2d(8, 4, 1), nn.SiLU(), nn.Conv2d(4, 2, 1)).eval()


@pytest.mark.parametrize("per_channel", [True, False])
@pytest.mark.parametrize("n_streams", [1, 3])
def test_zbq_forward_equals_per_quantizer_update(per_channel, n_streams):
    qm = QuantModel(strided_net(), bits=8, per_channel=per_channel,
                    example=torch.randn(1, 3, 16, 16))
    calib = [torch.randn(1, 3, 16, 16) for _ in range(5)]
    cfg = ZBQConfig(eta=0.2, t0=3, p2_subsample=32)
    attach(qm, calib, cfg, n_streams=n_streams)
    qm2 = copy.deepcopy(qm)
    torch.manual_seed(1)
    for t in range(12):
        x = torch.randn(n_streams, 3, 16, 16) * (1 + t / 4) + t / 6
        assert torch.equal(qm(x), zbq_forward(qm2, x))
    for (n, a), (_, b) in zip(qm.quantizers().items(), qm2.quantizers().items()):
        sa, sb = a.zbq.state_dict(), b.zbq.state_dict()
        for k in sa:
            assert (sa[k] == sb[k]) if k == "t" else torch.equal(sa[k], sb[k]), (n, k)
        assert a.zbq.log == b.zbq.log
        assert b.zbq._pending is None


def test_flush_across_quantizers_and_pending_guard():
    torch.manual_seed(2)
    uns = [torch.tensor([True, False, False]), torch.tensor([False, True])]
    zs, refs = [], []
    for u in uns:
        cal = [torch.randn(1, len(u), 8, 8) for _ in range(4)]
        st = calibration_stats(cal, True, 0.999, u)
        for lst in (zs, refs):
            z = ZBQ(ZBQConfig(eta=0.3, t0=1), u)
            z.init_from_calibration(st)
            lst.append(z)
    for z in zs:
        z.defer = True
    for _ in range(6):
        xs = [torch.randn(1, 3, 8, 8), torch.randn(1, 2, 5, 5)]   # different lengths
        for z, r, x in zip(zs, refs, xs):
            assert torch.equal(z(x), r(x))
        with pytest.raises(RuntimeError):
            zs[0](xs[0])
        flush(zs)
    for z, r in zip(zs, refs):
        assert torch.equal(z.scale, r.scale) and torch.equal(z.q_lo, r.q_lo)
        assert z.log == r.log
