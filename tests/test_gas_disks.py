"""Thin-disk gas models: GaussianDisk2D/GaussianGasSelfGrav and
SersicDisk2D/SersicGasSelfGrav.

References used here are independent of the implementation:

- ``mpmath`` (40 digits) for the Gaussian-disk Bessel formula and its
  derivatives;
- an Abel-type double integral for the rotation curve of *any* razor-thin
  axisymmetric disk (Binney & Tremaine eq. 2.157 after the substitutions
  ``R' = a cosh u``, ``a = R sin(theta)``), evaluated with ``scipy`` — it
  never touches a Gaussian expansion or a Bessel function;
- ``scipy.special.gammaincinv`` for ``b_n``.

caskade parameter orders (verified in ``test_param_order``):
GaussianGasSelfGrav -> [sigma_gas, m_gas]; SersicGasSelfGrav -> [r_e, n, m_gas].
"""
import math

import mpmath as mp
import numpy as np
import pytest
import scipy.special as sp
import torch
from scipy.integrate import quad
from torch.func import jacfwd, jacrev, jvp, vmap

from conftest import G_PC, requires_cuda
from supermage.simulators.intensity_models import (
    ExponentialDisk2D,
    GaussianDisk2D,
    SersicDisk2D,
    sersic_b_n,
)
from supermage.simulators.velocity_models import (
    GasSelfGrav,
    GaussianGasSelfGrav,
    GaussianSelfGrav,
    QuadratureVelocitySum,
    SersicGasSelfGrav,
    gaussian_disk_vc2_over_R2,
)

mp.mp.dps = 40          # the Bessel difference cancels at large x

F64 = torch.float64
F32 = torch.float32


def t64(x):
    return torch.as_tensor(x, dtype=F64)


# --------------------------------------------------------------------------
# Independent references
# --------------------------------------------------------------------------
def H_gauss_mp(R, sigma):
    """v_c^2 / (G M R^2) of the Gaussian disk, 40-digit arithmetic."""
    # keep mpf inputs at full precision (mp.diff perturbs them)
    R = R if isinstance(R, mp.mpf) else mp.mpf(float(R))
    sigma = sigma if isinstance(sigma, mp.mpf) else mp.mpf(float(sigma))
    x = R * R / (4 * sigma * sigma)
    return (mp.sqrt(2 * mp.pi) / (4 * sigma ** 3)
            * mp.exp(-x) * (mp.besseli(0, x) - mp.besseli(1, x)))


def vc2_thin_sersic_ref(R, n):
    """v_c^2 / (G M) of a razor-thin Sersic disk with r_e = 1 (quadrature)."""
    b = sp.gammaincinv(2 * n, 0.5)
    M = 2 * np.pi * n * sp.gamma(2 * n) / b ** (2 * n)

    def inner(a):
        top = (750.0 / b) ** n / a          # integrand underflows beyond this
        if top <= 1.0:
            return 0.0

        def f(u):
            t = np.exp(np.log(a * np.cosh(u)) / n)
            return (b / n) * t * np.exp(-b * t) / np.cosh(u)

        return quad(f, 0, np.arccosh(top), epsabs=0, epsrel=1e-12, limit=400)[0]

    val = quad(lambda th: np.sin(th) * inner(R * np.sin(th)), 0, np.pi / 2,
               epsabs=0, epsrel=1e-11, limit=400)[0]
    return 4 * R * val / M


def sersic_models(device="cpu", dtype=F64, **kw):
    inten = SersicDisk2D()
    return inten, SersicGasSelfGrav(inten, device, dtype, **kw)


def gauss_models(device="cpu", dtype=F64):
    inten = GaussianDisk2D()
    return inten, GaussianGasSelfGrav(inten, device, dtype)


# --------------------------------------------------------------------------
# Parameter bookkeeping
# --------------------------------------------------------------------------
def test_param_order_and_sharing():
    ig, vg = gauss_models()
    isr, vs = sersic_models()
    assert [p.name for p in ig.dynamic_params] == ["sigma_gas"]
    assert [p.name for p in vg.dynamic_params] == ["sigma_gas", "m_gas"]
    assert [p.name for p in isr.dynamic_params] == ["r_e", "n"]
    assert [p.name for p in vs.dynamic_params] == ["r_e", "n", "m_gas"]
    # shape parameters are the *same* Param objects
    assert vg.sig_gas is ig.sig_gas
    # class name used on the Hengyue_Gaussian-gas branch
    assert GaussianSelfGrav is GaussianGasSelfGrav
    assert vs.r_e is isr.r_e and vs.n is isr.n


# --------------------------------------------------------------------------
# Light profiles
# --------------------------------------------------------------------------
def test_gaussian_brightness():
    ig, _ = gauss_models()
    R = t64([0.0, 1.0, 30.0, 200.0])
    out = ig.brightness(R, t64([30.0]))
    assert torch.allclose(out, torch.exp(-R ** 2 / (2 * 30.0 ** 2)), rtol=1e-14)
    assert out[0] == 1.0


@pytest.mark.parametrize("n", [0.5, 1.0, 2.5, 4.0])
def test_sersic_brightness(n):
    isr, _ = sersic_models()
    R = t64(np.geomspace(1e-3, 1e4, 50))
    out = isr.brightness(R, t64([80.0, n])).numpy()
    b = sp.gammaincinv(2 * n, 0.5)
    np.testing.assert_allclose(out, np.exp(-b * (R.numpy() / 80.0) ** (1 / n)),
                               rtol=1e-12, atol=1e-300)
    # half-light radius: I(r_e) = exp(-b_n)
    assert isr.brightness(t64([80.0]), t64([80.0, n])).item() == pytest.approx(
        math.exp(-b), rel=1e-12)


def test_sersic_brightness_special_cases_and_center():
    isr, _ = sersic_models()
    ig, _ = gauss_models()
    ie = ExponentialDisk2D()
    R = t64([0.0, 3.0, 50.0, 400.0])
    r_e = 120.0
    # n = 1/2 is the Gaussian with sigma = r_e / sqrt(2 ln 2)
    g = ig.brightness(R, t64([r_e / math.sqrt(2 * math.log(2))]))
    assert torch.allclose(isr.brightness(R, t64([r_e, 0.5])), g, rtol=1e-12)
    # n = 1 is the exponential with scale = r_e / b_1
    e = ie.brightness(R, t64([r_e / sp.gammaincinv(2.0, 0.5)]))
    assert torch.allclose(isr.brightness(R, t64([r_e, 1.0])), e, rtol=1e-12)
    # R = 0: value 1 and finite parameter derivatives, in float32 too
    for dt in (F32, F64):
        J = jacrev(lambda th: isr.brightness(R.to(dt), th))(
            torch.tensor([r_e, 2.0], dtype=dt))
        assert torch.isfinite(J).all()
        assert torch.all(J[0] == 0)


# --------------------------------------------------------------------------
# b_n
# --------------------------------------------------------------------------
def test_b_n_value_and_gradient():
    n = t64(np.geomspace(0.05, 20.0, 300)).requires_grad_(True)
    b = sersic_b_n(n)
    ref = sp.gammaincinv(2 * n.detach().numpy(), 0.5)
    np.testing.assert_allclose(b.detach().numpy(), ref, rtol=1e-13)
    (g,) = torch.autograd.grad(b.sum(), n)
    h = 1e-5
    nn = n.detach().numpy()
    fd = (sp.gammaincinv(2 * (nn + h), 0.5) - sp.gammaincinv(2 * (nn - h), 0.5)) / (2 * h)
    np.testing.assert_allclose(g.numpy(), fd, rtol=1e-6)
    # closed forms
    assert sersic_b_n(0.5).item() == pytest.approx(math.log(2.0), rel=1e-14)
    assert sersic_b_n(torch.tensor(1.0)).dtype == F32


def test_b_n_forward_mode_and_vmap():
    n = t64([0.7, 1.0, 3.0])
    _, tan = jvp(sersic_b_n, (n,), (torch.ones_like(n),))
    g = jacrev(lambda x: sersic_b_n(x).sum())(n)
    assert torch.allclose(tan, g, rtol=1e-10)
    assert torch.allclose(vmap(sersic_b_n)(n), sersic_b_n(n), rtol=1e-14)


# --------------------------------------------------------------------------
# Gaussian disk kernel: values and gradients on both sides of the switch
# --------------------------------------------------------------------------
X_GRID = np.concatenate([
    np.geomspace(1e-6, 9.99, 25), np.geomspace(10.001, 24.99, 15),
    np.geomspace(25.01, 1e8, 25), [0.0, 10.0, 25.0],
])


@pytest.mark.parametrize("dtype,tol_v,tol_g", [(F64, 1e-13, 5e-12), (F32, 1e-5, 1e-4)])
def test_gaussian_kernel_value_and_gradients(dtype, tol_v, tol_g):
    """Value, d/dR and d/dsigma against mpmath, for x = R^2/(4 sigma^2) from
    0 to 1e8 (covers the Bessel branch, the switch points and the series).

    Gradient errors are measured relative to the natural scale H/R, H/sigma:
    dH/dsigma -> 0 at large x (Keplerian), so a pure relative error would
    only measure that cancellation.
    """
    sigma = 3.7
    Rn = 2 * sigma * np.sqrt(X_GRID)
    R = torch.tensor(Rn, dtype=dtype, requires_grad=True)
    H = gaussian_disk_vc2_over_R2(R, torch.tensor(sigma, dtype=dtype))
    Rn = R.detach().double().numpy()            # the radii actually used
    ref = np.array([float(H_gauss_mp(r, sigma)) for r in Rn])
    np.testing.assert_allclose(H.detach().double().numpy(), ref, rtol=tol_v)

    (dR,) = torch.autograd.grad(H.sum(), R)
    dR_ref = np.array([float(mp.diff(lambda r: H_gauss_mp(r, sigma), float(r)))
                       if r > 0 else 0.0 for r in Rn])
    pos = Rn > 0
    assert np.all(np.abs(dR.double().numpy() - dR_ref)[pos] * Rn[pos] / ref[pos] < tol_g)
    assert dR[~torch.as_tensor(pos)].abs().max() == 0      # dH/dR(0) = 0

    dS = jacrev(lambda s: gaussian_disk_vc2_over_R2(R.detach(), s))(
        torch.tensor(sigma, dtype=dtype))
    dS_ref = np.array([float(mp.diff(lambda s: H_gauss_mp(r, s), sigma)) for r in Rn])
    assert np.all(np.abs(dS.double().numpy() - dS_ref) * sigma / ref < tol_g)


def test_gaussian_kernel_continuous_across_switch():
    for dtype, x0, tol in ((F32, 10.0, 2e-6), (F64, 25.0, 1e-13)):
        x = torch.tensor([x0 * (1 - 1e-6), x0 * (1 + 1e-6)], dtype=F64)
        R = (2.0 * torch.sqrt(x)).to(dtype)
        H = gaussian_disk_vc2_over_R2(R, torch.tensor(1.0, dtype=dtype)).double()
        ref = np.array([float(H_gauss_mp(r, 1.0)) for r in R.double().numpy()])
        np.testing.assert_allclose(H.numpy(), ref, rtol=tol)


def test_gaussian_kernel_matches_independent_disk_integral():
    """The Bessel formula itself, against the generic thin-disk integral."""
    sigma = 1 / math.sqrt(2 * math.log(2))      # Sersic n = 1/2, r_e = 1
    for R in (0.03, 0.7, 3.0, 12.0):
        ref = vc2_thin_sersic_ref(R, 0.5)
        got = (R ** 2 * gaussian_disk_vc2_over_R2(t64(R), t64(sigma))).item()
        assert got == pytest.approx(ref, rel=1e-10)


# --------------------------------------------------------------------------
# GaussianGasSelfGrav
# --------------------------------------------------------------------------
@pytest.mark.parametrize("dtype,tol", [(F64, 1e-12), (F32, 2e-6)])
def test_gaussian_velocity_limits(dtype, tol):
    _, vg = gauss_models(dtype=dtype)
    sigma, m_gas = 40.0, 9.0
    GM = G_PC * 10 ** m_gas
    theta = torch.tensor([sigma, m_gas], dtype=dtype)
    # central limit: v -> R sqrt(sqrt(2 pi) G M / (4 sigma^3))  (x << 1)
    R_in = torch.tensor([1e-6, 1e-4, 1e-2], dtype=dtype)
    v_in = vg.velocity(R_in, theta).double().numpy()
    slope = math.sqrt(math.sqrt(2 * math.pi) * GM / (4 * sigma ** 3))
    np.testing.assert_allclose(v_in, slope * R_in.double().numpy(), rtol=max(tol, 1e-7))
    # Keplerian limit with the quoted corrections
    R_out = torch.tensor([2e3, 1e4, 1e6], dtype=dtype)
    v_out = vg.velocity(R_out, theta).double().numpy()
    Rn = R_out.double().numpy()
    kep = GM / Rn
    u = sigma ** 2 / Rn ** 2
    np.testing.assert_allclose(v_out ** 2, kep * (1 + 1.5 * u + 45 / 8 * u ** 2),
                               rtol=max(4 * tol, 250 * u.max() ** 3))
    np.testing.assert_allclose(v_out[-1] ** 2, kep[-1], rtol=1e-5)
    # full curve against mpmath
    R = torch.tensor(np.geomspace(1e-3, 1e6, 60), dtype=dtype)
    v = vg.velocity(R, theta).double().numpy()
    ref = np.array([float(mp.sqrt(GM * H_gauss_mp(r, sigma)) * r)
                    for r in R.double().numpy()])
    np.testing.assert_allclose(v, ref, rtol=5 * tol)


@pytest.mark.parametrize("dtype", [F32, F64])
def test_gaussian_velocity_center_is_analytic(dtype):
    _, vg = gauss_models(dtype=dtype)
    theta = torch.tensor([40.0, 9.0], dtype=dtype)
    R = torch.tensor([0.0, 5.0], dtype=dtype)
    assert vg.velocity(R, theta)[0] == 0
    J = jacrev(lambda th: vg.velocity(R, th))(theta)
    assert torch.isfinite(J).all() and torch.all(J[0] == 0)
    H = torch.autograd.functional.hessian(lambda th: vg.velocity(R, th).sum(), theta)
    assert torch.isfinite(H).all()
    dR = jacrev(lambda r: vg.velocity(r, theta).sum())(R)
    slope = math.sqrt(math.sqrt(2 * math.pi) * G_PC * 1e9 / (4 * 40.0 ** 3))
    assert dR[0].item() == pytest.approx(slope, rel=1e-5)


def test_gaussian_velocity_gradients_vs_finite_differences():
    _, vg = gauss_models()
    R = t64(np.geomspace(1e-2, 1e5, 40))
    theta = t64([40.0, 9.0])
    J = jacrev(lambda th: vg.velocity(R, th))(theta)
    for k, h in ((0, 1e-4), (1, 1e-6)):
        d = torch.zeros(2, dtype=F64)
        d[k] = h
        fd = (vg.velocity(R, theta + d) - vg.velocity(R, theta - d)) / (2 * h)
        scale = vg.velocity(R, theta) / theta[k].abs()
        assert ((J[:, k] - fd).abs() / scale).max() < 1e-7
    # exact scalings: v ∝ 10^(m/2);  v(lambda R; lambda sigma) = v / sqrt(lambda)
    assert torch.allclose(J[:, 1], 0.5 * math.log(10) * vg.velocity(R, theta), rtol=1e-12)
    assert torch.allclose(vg.velocity(3 * R, t64([120.0, 9.0])),
                          vg.velocity(R, theta) / math.sqrt(3), rtol=1e-12)


# --------------------------------------------------------------------------
# SersicGasSelfGrav: special cases
# --------------------------------------------------------------------------
R_E = 150.0
M_GAS = 8.7
S_VALID = np.geomspace(1e-2, 1e2, 41)

# default = 4096-point lookup table; radius_res=None = integral at every radius
MODES = [({}, 1e-7), ({"radius_res": None}, 1e-10)]


@pytest.mark.parametrize("kw,tol", MODES)
def test_sersic_n_half_matches_gaussian_model(kw, tol):
    _, vs = sersic_models(**kw)
    _, vg = gauss_models()
    R = t64(S_VALID * R_E)
    v_s = vs.velocity(R, t64([R_E, 0.5, M_GAS]))
    v_g = vg.velocity(R, t64([R_E / math.sqrt(2 * math.log(2)), M_GAS]))
    assert ((v_s / v_g - 1).abs().max()) < tol


@pytest.mark.parametrize("kw,tol", MODES)
def test_sersic_n_one_matches_exponential_disk(kw, tol):
    _, vs = sersic_models(**kw)
    ie = ExponentialDisk2D()
    ve = GasSelfGrav(ie, "cpu", F64)
    assert [p.name for p in ve.dynamic_params] == ["scale", "m_gas"]
    R = t64(S_VALID * R_E)
    v_s = vs.velocity(R, t64([R_E, 1.0, M_GAS]))
    v_e = ve.velocity(R, t64([R_E / sp.gammaincinv(2.0, 0.5), M_GAS]))
    assert ((v_s / v_e - 1).abs().max()) < tol


# --------------------------------------------------------------------------
# SersicGasSelfGrav: accuracy against the exact thin Sersic disk
# --------------------------------------------------------------------------
def _sersic_vc2_rel_err(vs, n, s):
    v = vs.velocity(t64(s * R_E), t64([R_E, n, M_GAS])).numpy()
    ref = np.array([vc2_thin_sersic_ref(x, n) for x in s]) * G_PC * 10 ** M_GAS / R_E
    return np.abs(v ** 2 / ref - 1)


@pytest.mark.parametrize("n", [0.2, 0.3, 0.56, 1.0, 2.0, 4.0, 6.0, 10.0])
@pytest.mark.parametrize("kw", [{}, {"radius_res": None}])
def test_sersic_rotation_curve_vs_exact(n, kw):
    _, vs = sersic_models(**kw)
    s = np.array([0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 100.0])
    assert _sersic_vc2_rel_err(vs, n, s).max() < 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("n", [0.2, 0.25, 0.35, 0.45, 0.5, 0.56, 0.7, 1.0, 1.5,
                               2.5, 4.0, 6.0, 8.0, 10.0])
def test_sersic_rotation_curve_vs_exact_dense(n):
    """Documented accuracy: far below 1e-5 for 0.2 <= n <= 10 (float64)."""
    _, vs = sersic_models()
    assert _sersic_vc2_rel_err(vs, n, np.geomspace(1e-3, 1e3, 25)).max() < 1e-6


def test_sersic_small_n_needs_finer_panels():
    """n = 0.1 has a profile edge narrower than the default panels resolve
    well; finer panels converge."""
    s = np.array([0.1, 0.5, 1.0, 3.0, 10.0])
    _, default = sersic_models(radius_res=None)
    _, fine = sersic_models(radius_res=None, n_inner=48, panel=0.1)
    e_default = _sersic_vc2_rel_err(default, 0.1, s).max()
    e_fine = _sersic_vc2_rel_err(fine, 0.1, s).max()
    assert e_default < 1e-4
    assert e_fine < 1e-6 and e_fine < e_default


def test_sersic_quadrature_convergence():
    s = np.array([0.01, 0.3, 1.0, 5.0, 100.0])
    errs = []
    for kw in ({"n_inner": 16, "panel": 1.0, "n_panel": 4},
               {"n_inner": 24, "panel": 1.0, "n_panel": 6},
               {}):
        _, vs = sersic_models(radius_res=None, **kw)
        errs.append(_sersic_vc2_rel_err(vs, 0.3, s).max())
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1e-8


@pytest.mark.parametrize("n", [0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 10.0])
@pytest.mark.parametrize("kw", [{}, {"radius_res": None}])
def test_sersic_velocity_positive_and_keplerian(n, kw):
    _, vs = sersic_models(**kw)
    # 1e5 r_e is the edge of the lookup table; the direct integral reaches
    # inward only to R e^-t_max, so far beyond this it starts to miss the
    # innermost mass of very cuspy (large n) profiles
    R = t64(np.geomspace(1e-4, 1e5, 200) * R_E)
    v = vs.velocity(R, t64([R_E, n, M_GAS]))
    assert torch.isfinite(v).all() and torch.all(v > 0)
    kep = math.sqrt(G_PC * 10 ** M_GAS / R[-1].item())
    assert v[-1].item() == pytest.approx(kep, rel=1e-6)


@pytest.mark.parametrize("kw", [{}, {"radius_res": None}])
def test_sersic_scaling_is_exact(kw):
    _, vs = sersic_models(**kw)
    R = t64(S_VALID * R_E)
    v = vs.velocity(R, t64([R_E, 1.7, M_GAS]))
    assert torch.allclose(vs.velocity(4 * R, t64([4 * R_E, 1.7, M_GAS])), v / 2, rtol=1e-11)
    assert torch.allclose(vs.velocity(R, t64([R_E, 1.7, M_GAS + 2])), 10 * v, rtol=1e-11)


# --------------------------------------------------------------------------
# SersicGasSelfGrav: derivatives
# --------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [F32, F64])
@pytest.mark.parametrize("kw", [{}, {"radius_res": None}])
def test_sersic_center_is_analytic(dtype, kw):
    _, vs = sersic_models(dtype=dtype, **kw)
    theta = torch.tensor([R_E, 1.7, M_GAS], dtype=dtype)
    R = torch.tensor([0.0, 20.0], dtype=dtype)
    assert vs.velocity(R, theta)[0] == 0
    J = jacrev(lambda th: vs.velocity(R, th))(theta)
    assert torch.isfinite(J).all() and torch.all(J[0] == 0)
    dR = jacrev(lambda r: vs.velocity(r, theta).sum())(R)
    assert torch.isfinite(dR).all() and dR[0] >= 0


@pytest.mark.parametrize("kw", [{}, {"radius_res": None}])
def test_sersic_gradients_vs_finite_differences(kw):
    _, vs = sersic_models(**kw)
    R = t64(S_VALID * R_E)
    theta = t64([R_E, 1.7, M_GAS])
    f = lambda th: vs.velocity(R, th)
    J = jacrev(f)(theta)
    v = f(theta)
    for k, h in ((0, 1e-3), (1, 1e-5), (2, 1e-6)):
        d = torch.zeros(3, dtype=F64)
        d[k] = h
        fd = (f(theta + d) - f(theta - d)) / (2 * h)
        assert ((J[:, k] - fd).abs() / (v / theta[k])).max() < 1e-7
    assert torch.allclose(J, jacfwd(f)(theta), rtol=1e-9, atol=1e-14)
    _, tan = jvp(f, (theta,), (t64([1.0, 0.0, 0.0]),))
    assert torch.allclose(tan, J[:, 0], rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("n", [0.3, 0.6, 1.0, 2.0, 4.0])
def test_sersic_log_derivatives_match_exact_disk(n):
    """d ln v / dn and d ln v / d ln r_e of the model vs finite differences
    of the *exact* disk (v = sqrt(G M / r_e) f(R / r_e, n))."""
    _, vs = sersic_models()
    s = np.array([0.1, 1.0, 10.0])
    h = 2e-3 * min(1.0, n)
    lnv = lambda ss, nn: 0.5 * np.log([vc2_thin_sersic_ref(x, nn) for x in ss])
    d4 = lambda f: (-f(2 * h) + 8 * f(h) - 8 * f(-h) + f(-2 * h)) / (12 * h)
    dn_ref = d4(lambda d: lnv(s, n + d))
    dlns_ref = d4(lambda d: lnv(s * np.exp(d), n))
    theta = t64([R_E, n, M_GAS])
    J = jacrev(lambda th: torch.log(vs.velocity(t64(s * R_E), th)))(theta)
    assert np.abs(J[:, 1].numpy() - dn_ref).max() < 1e-5
    assert np.abs(J[:, 0].numpy() * R_E - (-0.5 - dlns_ref)).max() < 1e-4


@pytest.mark.parametrize("n", [0.1, 0.2, 0.3])
@pytest.mark.parametrize("kw", [{}, {"radius_res": None}])
def test_sersic_small_n_float32_does_not_overflow(n, kw):
    """exp(t / n) and s^(1/n) overflow float32 for small n; the exponents are
    built in log space so values and gradients stay finite."""
    _, vs = sersic_models(dtype=F32, **kw)
    R = torch.tensor(np.concatenate([[0.0], np.geomspace(1e-5, 1e6, 60) * R_E]), dtype=F32)
    theta = torch.tensor([R_E, n, M_GAS], dtype=F32)
    assert torch.isfinite(vs.velocity(R, theta)).all()
    assert torch.isfinite(jacrev(lambda th: vs.velocity(R, th))(theta)).all()
    assert torch.isfinite(jacfwd(lambda th: vs.velocity(R, th))(theta)).all()


# --------------------------------------------------------------------------
# vmap / float32 / GPU / lookup table / composition
# --------------------------------------------------------------------------
def test_vmap_over_parameters():
    _, vg = gauss_models()
    _, vs = sersic_models()
    R = t64(np.geomspace(1e-1, 1e4, 30)).reshape(5, 6)
    for model, thetas in (
        (vg, t64([[40.0, 9.0], [55.0, 8.5], [10.0, 10.0]])),
        (vs, t64([[R_E, 0.7, 9.0], [90.0, 1.0, 8.5], [300.0, 3.5, 10.0]])),
    ):
        batched = vmap(lambda th: model.velocity(R, th))(thetas)
        assert batched.shape == (3, 5, 6)
        for i in range(3):
            assert torch.allclose(batched[i], model.velocity(R, thetas[i]), rtol=1e-12)
        Jb = vmap(jacfwd(lambda th: model.velocity(R, th)))(thetas)
        assert torch.isfinite(Jb).all()


def test_float32_matches_float64():
    R64 = t64(np.concatenate([[0.0], np.geomspace(1e-3, 1e6, 80)]))
    _, vg = gauss_models(dtype=F32)
    _, vs = sersic_models(dtype=F32)
    for model, th in ((vg, [40.0, 9.0]), (vs, [R_E, 0.6, 9.0]), (vs, [R_E, 4.0, 9.0])):
        v32 = model.velocity(R64.float(), torch.tensor(th, dtype=F32))
        assert v32.dtype == F32
        v64 = model.velocity(R64.float().double(), t64(th))
        assert torch.allclose(v32.double(), v64, rtol=5e-6, atol=0)


@requires_cuda()
@pytest.mark.cuda
def test_cuda_matches_cpu():
    R = torch.tensor(np.concatenate([[0.0], np.geomspace(1e-2, 1e5, 50)]), dtype=F32)
    for make, th in ((gauss_models, [40.0, 9.0]), (sersic_models, [R_E, 2.0, 9.0])):
        _, cpu = make(dtype=F32)
        _, gpu = make(device="cuda", dtype=F32)
        theta = torch.tensor(th, dtype=F32)
        v_gpu = gpu.velocity(R.cuda(), theta.cuda())
        assert v_gpu.is_cuda
        assert torch.allclose(v_gpu.cpu(), cpu.velocity(R, theta), rtol=2e-5)
        J = jacrev(lambda t: gpu.velocity(R.cuda(), t))(theta.cuda())
        assert torch.isfinite(J).all()


@pytest.mark.parametrize("n", [0.3, 0.5, 1.0, 4.0, 6.0])
def test_sersic_lookup_table_matches_direct_integral(n):
    inten = SersicDisk2D()
    table = SersicGasSelfGrav(inten, "cpu", F64)
    assert table.radius_res == 4096                       # the default
    direct = SersicGasSelfGrav(inten, "cpu", F64, radius_res=None)
    theta = t64([R_E, n, M_GAS])
    # up to the edge of the table (see test_sersic_velocity_positive_and_keplerian)
    R = t64(np.concatenate([[0.0], np.geomspace(1e-4, 9e4, 300) * R_E]))
    v_d, v_t = direct.velocity(R, theta), table.velocity(R, theta)
    assert v_t[0] == 0 and v_d[0] == 0
    assert (v_t[1:] / v_d[1:] - 1).abs().max() < 1e-7
    J_t = jacrev(lambda th: table.velocity(R, th))(theta)
    J_d = jacrev(lambda th: direct.velocity(R, th))(theta)
    assert torch.isfinite(J_t).all()
    assert ((J_t - J_d).abs().max(0).values / J_d.abs().max(0).values).max() < 1e-4
    thetas = torch.stack([theta, theta * t64([1.3, 1.0, 1.0])])
    vb = vmap(lambda th: table.velocity(R, th))(thetas)
    assert torch.allclose(vb[1], table.velocity(R, thetas[1]), rtol=1e-12)
    assert torch.allclose(J_t, jacfwd(lambda th: table.velocity(R, th))(theta),
                          rtol=1e-8, atol=1e-13)


def test_quadrature_sum_composition():
    ig, vg = gauss_models()
    isr, vs = sersic_models()
    total = QuadratureVelocitySum((vg, vs))
    names = [p.name for p in total.dynamic_params]
    assert names == ["sigma_gas", "m_gas", "r_e", "n", "m_gas"]
    R = t64(np.geomspace(1e-1, 1e4, 30))
    theta = t64([40.0, 9.0, R_E, 2.0, 8.5])
    v = total.velocity(R, theta)
    v_g = vg.velocity(R, theta[:2])
    v_s = vs.velocity(R, theta[2:])
    assert torch.allclose(v, torch.sqrt(v_g ** 2 + v_s ** 2), rtol=1e-12)
