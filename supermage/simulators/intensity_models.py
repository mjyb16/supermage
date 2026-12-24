"""Analytic surface-brightness models for the gas disk.

Intensity models expose ``brightness(R_map) -> Tensor`` where ``R_map``
contains intrinsic (deprojected, midplane) radii in parsec; the returned
map is in *relative* units — the cube simulators normalize total flux
separately (see the ``flux`` Param of the visibility simulators), so only
the profile *shape* matters here.
"""
import math

import torch
from caskade import Module, forward, Param

class ExponentialDisk2D(Module):
    """Purely radial exponential surface-brightness profile of a thin disk.

    ``I(R) = exp(-R / scale)`` — the normalization is intentionally left to
    the downstream flux calibration.

    caskade Params: ``scale`` — the exponential scale length [pc].
    """
    def __init__(self):
        super().__init__()
        self.scale = Param("scale", None)              # pc

    @forward
    def brightness(self, R_map, scale=None):
        """Evaluate ``I(R) = exp(-R / scale)``.

        Parameters
        ----------
        R_map : Tensor
            Intrinsic radii [pc]; any shape (typically ``(H, W)``).
        scale : optional
            The scale-length Param [pc], filled by caskade.

        Returns
        -------
        Tensor
            Relative brightness, same shape as ``R_map``.
        """
        return torch.exp(-R_map / scale)               # (H,W)


class GaussianDisk2D(Module):
    """Purely radial Gaussian surface-brightness profile of a thin disk.

    ``I(R) = exp(-R^2 / (2 sigma^2))`` — the normalization is left to the
    downstream flux calibration.

    caskade Params: ``sigma_gas`` (attribute ``sig_gas``) — the Gaussian
    width [pc].
    """
    def __init__(self):
        super().__init__()
        self.sig_gas = Param("sigma_gas", None)        # pc

    @forward
    def brightness(self, R_map, sig_gas=None):
        """Evaluate ``I(R) = exp(-R^2 / (2 sigma^2))``.

        Parameters
        ----------
        R_map : Tensor
            Intrinsic radii [pc]; any shape (typically ``(H, W)``).
        sig_gas : optional
            The width Param [pc], filled by caskade.

        Returns
        -------
        Tensor
            Relative brightness, same shape as ``R_map``.
        """
        return torch.exp(-0.5 * (R_map / sig_gas) ** 2)


def sersic_b_n(n, n_terms: int = 100, n_newton: int = 8):
    """Sersic ``b_n``, the root of ``gamma(2n, b_n) = Gamma(2n) / 2``.

    Solved exactly by Newton iteration on a series for the incomplete gamma
    function, so the result is differentiable in ``n`` (which
    ``torch.special.gammainc`` is not) and valid for any ``n > 0``.

    Parameters
    ----------
    n : Tensor or float
        Sersic index; any shape.
    n_terms : int, optional
        Length of the incomplete-gamma series.
    n_newton : int, optional
        Number of Newton iterations.

    Returns
    -------
    Tensor
        ``b_n``, same shape as ``n``.
    """
    n_t = n if torch.is_tensor(n) else torch.as_tensor(n, dtype=torch.float64)
    out_dtype = n_t.dtype if n_t.is_floating_point() else torch.float64
    a = 2.0 * n_t.to(torch.float64)
    n64 = 0.5 * a
    ln2 = math.log(2.0)
    k = torch.arange(1, n_terms + 1, dtype=torch.float64, device=a.device)

    # Initial guess: Ciotti & Bertin (1999) for n > 0.36, small-a limit
    # P(a,b) ~ b^a / Gamma(a+1) otherwise.  ln P is concave in u = ln b, so
    # Newton lands left of the root after one step and then converges
    # monotonically and quadratically from any of these starts.
    cb = a - 1.0 / 3.0 + 4.0 / (405.0 * n64) + 46.0 / (25515.0 * n64 * n64)
    u_cb = torch.log(torch.clamp(cb, min=1e-300))
    u_small = (torch.lgamma(a + 1.0) - ln2) / a
    u = torch.where(n64 > 0.36, u_cb, u_small)

    lg = torch.lgamma(a + 1.0)
    for _ in range(n_newton):
        b = torch.exp(u)
        S = 1.0 + torch.cumprod(b[..., None] / (a[..., None] + k), dim=-1).sum(-1)
        lnP = a * u - b - lg + torch.log(S)
        u = u - (lnP + ln2) * S / a          # d lnP / du = a / S
    return torch.exp(u).to(out_dtype)


class SersicDisk2D(Module):
    """Purely radial Sersic surface-brightness profile of a thin disk.

    ``I(R) = exp(-b_n (R / r_e)^(1/n))`` — the normalization is left to the
    downstream flux calibration.  ``n = 1/2`` is a Gaussian and ``n = 1`` an
    exponential.

    caskade Params: ``r_e`` — the half-light radius [pc] (note: pc, unlike
    the stellar ``SersicMGE.r_e`` in arcsec); ``n`` — the Sersic index.
    """
    def __init__(self):
        super().__init__()
        self.r_e = Param("r_e", None)                  # pc
        self.n = Param("n", None)

    @forward
    def brightness(self, R_map, r_e=None, n=None):
        """Evaluate ``I(R) = exp(-b_n (R / r_e)^(1/n))``.

        Parameters
        ----------
        R_map : Tensor
            Intrinsic radii [pc]; any shape (typically ``(H, W)``).
        r_e, n : optional
            The shape Params, filled by caskade.

        Returns
        -------
        Tensor
            Relative brightness, same shape as ``R_map``.
        """
        b_n = sersic_b_n(n).to(R_map.dtype)
        s = R_map / r_e
        pos = s > 0
        log_s = torch.log(torch.where(pos, s, torch.ones_like(s)))
        prof = torch.exp(-b_n * torch.exp(log_s / n))
        return torch.where(pos, prof, torch.ones_like(prof))


class TruncatedExponentialDisk2D(Module):
    """Exponential thin-disk profile with a smooth outer truncation.

    ``I(R) = exp(-R / scale) * 0.5 * erfc((R - r_trunc) / (sqrt(2) * w_trunc))``

    i.e. an exponential multiplied by a step at ``r_trunc`` that has been
    smoothed by a Gaussian of width ``w_trunc``.  The normalization is left to
    the downstream flux calibration.  Limits: ``r_trunc`` far outside the
    field gives the plain :class:`ExponentialDisk2D`; ``scale >> r_trunc``
    gives a flat-topped disk with a soft edge; ``w_trunc -> 0`` is a hard
    cut-off (keep ``w_trunc`` at or above the sub-pixel spacing of the cube,
    otherwise the edge is undersampled).

    caskade Params: ``scale`` — exponential scale length [pc]; ``r_trunc`` —
    truncation radius, where the taper equals 1/2 [pc]; ``w_trunc`` — Gaussian
    width of the truncation edge [pc].
    """
    def __init__(self):
        super().__init__()
        self.scale = Param("scale", None)              # pc
        self.r_trunc = Param("r_trunc", None)          # pc
        self.w_trunc = Param("w_trunc", None)          # pc

    @forward
    def brightness(self, R_map, scale=None, r_trunc=None, w_trunc=None):
        """Evaluate the truncated exponential.

        Parameters
        ----------
        R_map : Tensor
            Intrinsic radii [pc]; any shape (typically ``(H, W)``).
        scale, r_trunc, w_trunc : optional
            The shape Params [pc], filled by caskade.

        Returns
        -------
        Tensor
            Relative brightness, same shape as ``R_map``.
        """
        taper = 0.5 * torch.special.erfc((R_map - r_trunc) / (math.sqrt(2.0) * w_trunc))
        return torch.exp(-R_map / scale) * taper


def cutoff(r, start, end, device = "cuda"):
    """Boolean mask that zeroes a surface-brightness profile inside an annulus.

    PyTorch port of ``KinMS.sb_profs.cutoff`` (Davis et al. 2013): returns
    ``False`` (i.e. "cut") where ``start <= r < end`` and ``True`` elsewhere,
    so multiplying a brightness profile by the result removes the annulus.

    Parameters
    ----------
    r : Tensor or array-like
        Radii (any units, consistent with ``start``/``end``).
    start, end : float
        Inner and outer edge of the annulus to cut.
    device : str, optional
        Device used if ``r`` needs to be converted to a tensor.

    Returns
    -------
    Tensor of bool
        ``~((r >= start) & (r < end))``, same shape as ``r``.
    """

    # Convert all entries to PyTorch tensors
    if type(r) is not torch.tensor:
        r=torch.tensor(r, device = device)

    return ~((r>=start)&(r<end))
