"""Closed-form (erf) channel integration: the opt-in ``velocity_binning`` path."""
import pytest
import torch

from supermage.simulators.analytic_cube import gaussian_quantile_offsets_flex
from supermage.simulators.velocity_scatter import (
    erf_channel_integrate, scatter_quantiles_along_v,
)

DT = torch.float64
N_LO, OV, NV = 8, 4, 30
N = N_LO * OV


def _fields(seed=0):
    g = torch.Generator().manual_seed(seed)
    v = (torch.rand(N, N, dtype=DT, generator=g) - 0.5) * 200.0
    I = torch.rand(N, N, dtype=DT, generator=g)
    return v, I


def _brute_force(v, I, sig, vel0, dv, K=4000, ov_v=20):
    """Quantile scatter pushed to convergence, in the erf path's normalization."""
    dvh = dv / ov_v
    off = gaussian_quantile_offsets_flex(sig, K, device="cpu", dtype=DT)
    yy = torch.arange(N)
    Y, X = torch.meshgrid(yy, yy, indexing="ij")
    cube = scatter_quantiles_along_v(
        torch.zeros(NV * ov_v, N, N, dtype=DT), v.unsqueeze(0) + off, I,
        vel0_hi=vel0 - 0.5 * (dv - dvh), dv_hi=dvh, Nv_hi=NV * ov_v,
        Y_flat=Y.reshape(1, -1), X_flat=X.reshape(1, -1), N_pix_hi=N, hw=N * N)
    return cube.view(NV, ov_v, N_LO, OV, N_LO, OV).mean((1, 3, 5)) * ov_v


@pytest.mark.parametrize("dv", [10.0, -10.0])
def test_erf_matches_converged_quantile_scatter(dv):
    v, I = _fields()
    sig = torch.tensor(4.0, dtype=DT)
    vel0 = torch.tensor(-145.0 if dv > 0 else 145.0, dtype=DT)
    e = erf_channel_integrate(v, I, sig, vel0_lo=vel0, dv_lo=dv, Nv_lo=NV,
                              N_pix_lo=N_LO, oversamp_xy=OV)
    q = _brute_force(v, I, sig, vel0, dv)
    assert e.shape == (NV, N_LO, N_LO)
    assert (e >= 0).all()
    assert ((e - q).abs().max() / q.max()).item() < 1e-3


def test_in_band_flux_is_conserved():
    v, I = _fields()
    v = v * 0.2                      # keep every line well inside the band
    e = erf_channel_integrate(v, I, torch.tensor(3.0, dtype=DT),
                              vel0_lo=torch.tensor(-145.0, dtype=DT), dv_lo=10.0,
                              Nv_lo=NV, N_pix_lo=N_LO, oversamp_xy=OV)
    torch.testing.assert_close(e.sum() * OV * OV, I.sum(), rtol=1e-10, atol=0)


def test_gradient_term_vanishes_on_flat_field_and_broadens_otherwise():
    _, I = _fields()
    kw = dict(vel0_lo=torch.tensor(-145.0, dtype=DT), dv_lo=10.0, Nv_lo=NV,
              N_pix_lo=N_LO, oversamp_xy=OV)
    sig = torch.tensor(1.0, dtype=DT)
    flat = torch.full((N, N), 12.3, dtype=DT)
    torch.testing.assert_close(
        erf_channel_integrate(flat, I, sig, subpixel_gradient=True, **kw),
        erf_channel_integrate(flat, I, sig, **kw))
    ramp = torch.linspace(-60, 60, N, dtype=DT).view(1, -1).expand(N, -1)
    a = erf_channel_integrate(ramp, I, sig, **kw)
    b = erf_channel_integrate(ramp, I, sig, subpixel_gradient=True, **kw)
    assert not torch.allclose(a, b)
    torch.testing.assert_close(a.sum(), b.sum(), rtol=1e-8, atol=0)


def test_vmap_and_autograd():
    v, I = _fields()
    kw = dict(vel0_lo=torch.tensor(-145.0, dtype=DT), dv_lo=10.0, Nv_lo=NV,
              N_pix_lo=N_LO, oversamp_xy=OV, subpixel_gradient=True)
    sigs = torch.tensor([4.0, 2.0], dtype=DT)
    batched = torch.func.vmap(lambda s: erf_channel_integrate(v, I, s, **kw))(sigs)
    for k in range(2):
        torch.testing.assert_close(batched[k], erf_channel_integrate(v, I, sigs[k], **kw))
    s = torch.tensor(3.0, dtype=DT, requires_grad=True)
    erf_channel_integrate(v, I, s, **kw)[NV // 2].sum().backward()
    assert torch.isfinite(s.grad)


def test_renderer_rejects_unknown_mode():
    from supermage.simulators.analytic_cube import AnalyticInverse
    with pytest.raises(ValueError, match="velocity_binning"):
        AnalyticInverse(None, type("V", (), {})(), torch.linspace(230.0, 230.1, 8), 0.1, 9,
                        velocity_binning="nope", device="cpu")
