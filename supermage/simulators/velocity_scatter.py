"""Velocity-axis scatter kernel shared by the analytic renderers.

Deposits per-pixel quantile sub-channels into a position-position-velocity
cube with linear two-bin weighting, dropping (not folding) out-of-band flux.
Used by :class:`supermage.simulators.analytic_cube.AnalyticInverse` and
:class:`supermage.simulators.lensed_cube.AnalyticLens`.

:func:`erf_channel_integrate` is the closed-form alternative (opt-in via
``velocity_binning="erf"`` / ``"erf_grad"`` on the renderers): the channel
integral of each sub-pixel's Gaussian line is the difference of its CDF at the
two channel edges, so no velocity oversampling and no quantile points are
needed and no hi-res (V*oversamp_v, H, W) cube is ever allocated.
"""
import math

import torch

VELOCITY_BINNING_MODES = ("quantile", "erf", "erf_grad")


def scatter_quantiles_along_v(cube_hi, v_sub, I_map, *, vel0_hi, dv_hi, Nv_hi,
                              Y_flat, X_flat, N_pix_hi, hw):
    """
    Linear two-bin scatter of K equal-flux velocity subsamples per pixel into
    the (high-res) velocity axis, DROPPING out-of-band flux.

    The legacy implementation clamped the bin indices into [0, Nv_hi-1], which
    folded any out-of-band line-of-sight velocity into the first/last channel —
    near a black hole this deposits a spurious, mass-dependent point source in
    the edge channels. Here the indices are still clamped (scatter_add requires
    in-range indices) but the weights of out-of-range target bins are zeroed,
    so each subsample contributes exactly its in-band fraction (a subsample
    straddling the band edge keeps its in-band half; fully out-of-band flux is
    dropped, not folded). The validity masks are autograd constants — gradients
    flow through the fractional weights as before — and the op stays
    torch.func.vmap-compatible.

    Parameters
    ----------
    cube_hi : (V*H*W-viewable) tensor, pre-zeroed output cube (V, H, W)
    v_sub   : (K, H, W) subsample velocities (v_los + quantile offsets)
    I_map   : (H, W) per-pixel intensity, split equally across the K subsamples
    vel0_hi, dv_hi, Nv_hi : velocity-axis origin/step/length (high-res)
    Y_flat, X_flat : (1, H*W) precomputed spatial indices
    N_pix_hi, hw   : spatial side and H*W stride
    """
    K = v_sub.shape[0]
    iv_f = (v_sub - vel0_hi) / dv_hi
    iv0f = torch.floor(iv_f)
    fv   = iv_f - iv0f                             # in [0, 1) by construction
    iv0  = iv0f.to(torch.long)

    val0 = (iv0 >= 0) & (iv0 <= Nv_hi - 1)         # target bin iv0   in range
    val1 = (iv0 >= -1) & (iv0 <= Nv_hi - 2)        # target bin iv0+1 in range

    iv0c = iv0.clamp(0, Nv_hi - 1)                 # scatter-safe indices ...
    iv1c = (iv0 + 1).clamp(0, Nv_hi - 1)
    w0 = (1 - fv) * val0.to(fv.dtype)              # ... with zeroed weights,
    w1 = fv * val1.to(fv.dtype)                    #     not clamped flux

    fsub = (I_map / float(K)).view(1, -1)          # (1, H*W)
    iv0c = iv0c.view(K, -1)
    iv1c = iv1c.view(K, -1)
    w0 = w0.view(K, -1)
    w1 = w1.view(K, -1)

    baseY = Y_flat.expand(K, -1)                   # (K, H*W)
    baseX = X_flat.expand(K, -1)
    idx0 = iv0c * hw + baseY * N_pix_hi + baseX
    idx1 = iv1c * hw + baseY * N_pix_hi + baseX

    flat = cube_hi.view(-1)
    flat = flat.scatter_add(0, idx0.reshape(-1), (fsub * w0).reshape(-1))
    flat = flat.scatter_add(0, idx1.reshape(-1), (fsub * w1).reshape(-1))
    return flat.view(cube_hi.shape)


def erf_channel_integrate(v_los, I_map, sigma, *, vel0_lo, dv_lo, Nv_lo,
                          N_pix_lo, oversamp_xy, subpixel_gradient=False):
    """
    Exact channel integration of per-pixel Gaussian lines, box-filtered in xy.

    For every hi-res pixel the flux falling in channel ``c`` is
    ``I * [Phi((e_{c+1} - v_los)/sigma) - Phi((e_c - v_los)/sigma)]`` with the
    channel edges ``e_c = vel0_lo + (c - 1/2) dv_lo`` (``c = 0..Nv_lo``), i.e.
    one ``erf`` per channel edge. Flux outside the band is dropped (same
    convention as :func:`scatter_quantiles_along_v`). Each channel plane is
    box-averaged to the low-res grid immediately, so peak memory is a few
    (H, W) maps plus the (Nv_lo, N_lo, N_lo) output. vmap/compile friendly
    (no in-place writes, no scatter).

    Parameters
    ----------
    v_los, I_map : (H, W) hi-res line-of-sight velocity [km/s] and intensity
    sigma        : scalar or (H, W) line dispersion [km/s]
    vel0_lo, dv_lo, Nv_lo : low-res channel centre origin / signed step / count
    N_pix_lo, oversamp_xy : low-res side and spatial oversampling (H = N_pix_lo*oversamp_xy)
    subpixel_gradient : bool
        If True, add the variance of the velocity spread ACROSS each hi-res
        pixel, ``(dv/dx)^2/12 + (dv/dy)^2/12`` (pixel units, finite
        differences of ``v_los``), to ``sigma^2``. This is the leading-order
        correction to the midpoint rule in xy: it keeps the cube smooth in the
        parameters when ``sigma`` is smaller than the velocity step between
        neighbouring sub-pixels (otherwise the result degenerates to counting
        sub-pixels per channel).

    Returns
    -------
    Tensor, shape (Nv_lo, N_pix_lo, N_pix_lo): mean over the oversamp_xy^2
    sub-pixels of ``I * channel fraction`` (relative flux units; differs from
    the quantile path by the constant factor ``oversamp_v``, which the
    downstream total-flux normalization removes).
    """
    var = sigma.abs().square() + 1e-24
    if subpixel_gradient:
        # central differences (one-sided at the borders); slicing + cat keeps
        # this torch.func.vmap-compatible
        gx = torch.cat([v_los[..., :, 1:2] - v_los[..., :, 0:1],
                        0.5 * (v_los[..., :, 2:] - v_los[..., :, :-2]),
                        v_los[..., :, -1:] - v_los[..., :, -2:-1]], dim=-1)
        gy = torch.cat([v_los[..., 1:2, :] - v_los[..., 0:1, :],
                        0.5 * (v_los[..., 2:, :] - v_los[..., :-2, :]),
                        v_los[..., -1:, :] - v_los[..., -2:-1, :]], dim=-2)
        var = var + (gx.square() + gy.square()) / 12.0
    inv = torch.rsqrt(2.0 * var)
    sgn = 1.0 if dv_lo > 0 else -1.0
    e0 = vel0_lo - 0.5 * dv_lo
    n, o = int(N_pix_lo), int(oversamp_xy)
    shape = (*v_los.shape[:-2], n, o, n, o)
    prev = torch.erf((e0 - v_los) * inv)
    planes = []
    for c in range(int(Nv_lo)):
        cur = torch.erf((e0 + (c + 1) * dv_lo - v_los) * inv)
        planes.append(((cur - prev) * I_map).reshape(shape).sum((-3, -1)))
        prev = cur
    return torch.stack(planes, dim=-3) * (0.5 * sgn / (o * o))
