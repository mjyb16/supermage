"""TruncatedExponentialDisk2D: limits, edge definition, fp32 finiteness."""
import math

import torch

from supermage.simulators.intensity_models import (
    ExponentialDisk2D,
    TruncatedExponentialDisk2D,
)

F64 = torch.float64


def _b(R, scale, r_trunc, w_trunc, dtype=F64):
    m = TruncatedExponentialDisk2D()
    return m.brightness(R, torch.tensor([scale, r_trunc, w_trunc], dtype=dtype))


def test_param_order():
    assert [p.name for p in TruncatedExponentialDisk2D().dynamic_params] == [
        "scale", "r_trunc", "w_trunc"]


def test_far_truncation_is_exponential():
    R = torch.linspace(0.0, 600.0, 61, dtype=F64)
    ref = ExponentialDisk2D().brightness(R, torch.tensor([100.0], dtype=F64))
    assert torch.allclose(_b(R, 100.0, 1e6, 10.0), ref, rtol=1e-12, atol=0.0)


def test_half_power_at_r_trunc_and_gaussian_edge():
    R = torch.tensor([300.0, 310.0, 290.0], dtype=F64)
    taper = _b(R, 100.0, 300.0, 10.0) / torch.exp(-R / 100.0)
    expect = torch.tensor([0.5, 0.5 * math.erfc(1 / math.sqrt(2)),
                           0.5 * math.erfc(-1 / math.sqrt(2))], dtype=F64)
    assert torch.allclose(taper, expect, rtol=1e-12)


def test_monotonic_and_finite_fp32():
    R = torch.linspace(0.0, 2000.0, 4001, dtype=torch.float32)
    for scale, rt, w in [(1.0, 1.0, 1.0), (1658.0, 552.7, 1.0), (50.0, 200.0, 165.8)]:
        b = _b(R, scale, rt, w, dtype=torch.float32)
        assert torch.isfinite(b).all()
        assert (b[1:] <= b[:-1]).all()
        assert (b >= 0).all()
