"""Fit of emission lines in one velocity window of a spectrum.

The model of a window is a linear continuum plus 0, 1 or 2 Gaussians for each
emission component in the window. Every combination of Gaussian counts is
fitted, and the combinations are compared with

    BIC = chi2 + k ln(n)

where chi2 uses the errors of the spectrum, k is the number of free parameters
and n is the number of valid pixels in the window.

Rules of the model:

* Two Gaussians on one component have the same centre: a narrow core and a
  broad base at one redshift. Each component has its own free centre.
* The two lines of a doublet with a fixed intensity ratio (``TIED_MULTIPLETS``)
  are one component: one velocity, one width, and the amplitude of the weak
  line is the amplitude of the strong line divided by the ratio.
* The window goes from 5000 km/s below the bluest line of its components to
  5000 km/s above the reddest line.
* Amplitudes are not negative.

Invalid pixels (ivar <= 0 or a flux that is not finite) are not used. A window
with too few valid pixels, or with valid pixels on one side of the line only,
is not fitted.
"""

from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

C_KMS = 299792.458

FIT_HALF_WIDTH = 5000.0             # km/s fitted on each side of a line
MAX_GAUSS = 2                       # Gaussians per component
SIG_MIN, SIG_MAX = 40.0, 3000.0     # bounds of the Gaussian sigma, km/s
CENTER_WANDER = 800.0               # largest shift of a component centre, km/s
MIN_GOOD_PIX = 25                   # valid pixels needed for a fit
MIN_SIDE_PIX = 5                    # valid pixels needed on each side of the line
MAX_SPAN_ITER = 5                   # passes of the search for the components of a window

# Doublets with a fixed intensity ratio: (strong line, weak line, strong / weak).
TIED_MULTIPLETS = (
    ('[O III] 5008', '[O III] 4960', 2.98),
    ('[N II] 6585', '[N II] 6549', 2.96),
    ('[Ne V] 3426', '[Ne V] 3346', 2.73),
    ('[O I] 6302', '[O I] 6366', 3.03),
)
TIE_OF = {}
for _s, _w, _r in TIED_MULTIPLETS:
    TIE_OF[_s] = TIE_OF[_w] = (_s, _w, _r)

# status of a window fit
OK, FEW_PIXELS, ONE_SIDED, FAILED = 0, 2, 3, 4


class Component(NamedTuple):
    """One emission component of a window.

    Attributes:
        name: the line that names the component (for a doublet: the target of
            the window if it is one of the two lines, else the strong line).
        offset: velocity offset from the target line of the window, km/s.
        sats: ((offset, relative amplitude), ...) of every line of the
            component. A single line has one entry with amplitude 1. A doublet
            has the strong line with 1 and the weak line with 1 / ratio.
    """
    name: str
    offset: float
    sats: tuple


def fit_span(offsets, half_width=FIT_HALF_WIDTH):
    """Velocity range of a window that holds lines at ``offsets`` (km/s)."""
    return float(min(offsets) - half_width), float(max(offsets) + half_width)


def components_in_window(target, all_lines, half_width=FIT_HALF_WIDTH):
    """The components of the window of a target line.

    Args:
        target: (name, rest wavelength) of the target line.
        all_lines: ((name, rest wavelength), ...) of every known line.

    Returns:
        List of :class:`Component`, the target first and the others in order
        of velocity offset. The partner of a doublet line always comes with
        it. Any other line is a component if its centre is inside the window,
        and the window grows with each new component.
    """
    t_name, t_rest = target
    rest_of = dict(all_lines)
    rest_of.setdefault(t_name, t_rest)

    def voff(name):
        return C_KMS * (rest_of[name] / t_rest - 1.0)

    def build(anchor):
        tie = TIE_OF.get(anchor)
        if tie and tie[0] in rest_of and tie[1] in rest_of:
            strong, weak, ratio = tie
            sats = ((voff(strong), 1.0), (voff(weak), 1.0 / ratio))
            name = t_name if t_name in (strong, weak) else strong
            return Component(name, voff(strong), sats)
        return Component(anchor, voff(anchor), ((voff(anchor), 1.0),))

    out, claimed = [], set()

    def admit(anchor):
        out.append(build(anchor))
        tie = TIE_OF.get(anchor)
        claimed.update(tie[:2] if tie else (anchor,))

    admit(t_name)
    for _ in range(MAX_SPAN_ITER):
        lo, hi = fit_span([o for c in out for o, _ in c.sats], half_width)
        grew = False
        for name in rest_of:
            if name not in claimed and lo <= voff(name) <= hi:
                admit(name)
                grew = True
        if not grew:
            break
    return [out[0]] + sorted(out[1:], key=lambda c: c.offset)


def _center_bounds(comps):
    """Largest velocity shift of each component: at most 0.45 times the distance
    to the nearest line of another component, so that components cannot swap."""
    out = []
    for i, c in enumerate(comps):
        others = [abs(o1 - o2)
                  for j, c2 in enumerate(comps) if j != i
                  for o1, _ in c.sats for o2, _ in c2.sats]
        cap = 0.45 * min(others) if others else CENTER_WANDER
        out.append(float(min(CENTER_WANDER, cap)))
    return out


def _unpack(theta, config):
    """Parameters -> (a, b, [(component index, dv, [(amp, sigma), ...]), ...]).

    ``theta`` is [a, b], then for each component with Gaussians, in order:
    [dv, amp_1, sigma_1, (amp_2, sigma_2)].
    """
    a, b = theta[0], theta[1]
    p = 2
    comps = []
    for i, k in enumerate(config):
        if k == 0:
            continue
        dv = theta[p]
        p += 1
        gs = []
        for _ in range(k):
            gs.append((theta[p], theta[p + 1]))
            p += 2
        comps.append((i, dv, gs))
    return a, b, comps


def _evaluate(v, theta, config, comps):
    """Model flux at velocities ``v``: a + b v/1000 + the Gaussians."""
    a, b, fitted = _unpack(theta, config)
    y = a + b * (v / 1000.0)
    for i, dv, gs in fitted:
        for soff, ramp in comps[i].sats:
            c = soff + dv
            for amp, sig in gs:
                y = y + ramp * amp * np.exp(-0.5 * ((v - c) / sig) ** 2)
    return y


def _initial(v, y, config, comps, cbounds):
    """Start values and bounds of the parameters of one configuration."""
    # continuum pixels: far from every line of every component
    sat_v = np.asarray([o for c in comps for o, _ in c.sats])
    edge = np.abs(v[:, None] - sat_v[None, :]).min(axis=1) > 0.6 * FIT_HALF_WIDTH
    base = float(np.median(y[edge])) if edge.sum() >= 4 else float(np.median(y))
    left, right = v < 0, v > 0
    if (left & edge).sum() >= 3 and (right & edge).sum() >= 3:
        yl, yr = np.median(y[left & edge]), np.median(y[right & edge])
        vl, vr = np.median(v[left & edge]), np.median(v[right & edge])
        slope = float((yr - yl) / max(vr - vl, 1e-6)) * 1000.0
    else:
        slope = 0.0
    span = float(np.nanmax(y) - np.nanmin(y)) if y.size else 1.0
    span = max(span, 1e-3)
    amp_hi = 20.0 * max(abs(float(np.nanmax(y))), span)

    theta0 = [base, slope]
    lo = [-np.inf, -np.inf]
    hi = [np.inf, np.inf]
    for i, k in enumerate(config):
        if k == 0:
            continue
        lead = max(comps[i].sats, key=lambda sa: sa[1])[0]
        near = np.abs(v - lead) < 800.0
        peak = float(np.nanmax(y[near])) - base if near.sum() else span
        peak = max(peak, 0.05 * span)
        theta0.append(0.0)
        lo.append(-cbounds[i])
        hi.append(cbounds[i])
        if k == 1:
            starts = [(peak, 350.0)]
        else:
            starts = [(0.7 * peak, 250.0), (0.3 * peak, 1200.0)]
        for amp, sig in starts:
            theta0 += [min(max(amp, 1e-6), amp_hi), sig]
            lo += [0.0, SIG_MIN]
            hi += [amp_hi, SIG_MAX]
    return np.asarray(theta0, dtype=float), np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)


def fit_window(vel, flux, ivar, comps, half_width=FIT_HALF_WIDTH, max_gauss=MAX_GAUSS):
    """Fit every configuration of Gaussian counts in one window.

    Args:
        vel: velocity of every pixel of the spectrum relative to the target
            line, km/s.
        flux, ivar: the spectrum; ``ivar <= 0`` marks an invalid pixel.
        comps: the components of the window (:func:`components_in_window`).

    Returns:
        dict with ``status`` (OK, FEW_PIXELS, ONE_SIDED or FAILED) and
        ``n_pix``. With status OK also ``results``: one dict per configuration
        (``config``, ``theta``, ``cov``, ``k``, ``chi2``, ``bic``), in order of
        increasing BIC. ``config`` is the tuple of Gaussian counts of the
        components; ``cov`` is the covariance of ``theta`` (None for the
        continuum alone).
    """
    win_lo, win_hi = fit_span([o for c in comps for o, _ in c.sats], half_width)
    good = (np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
            & (vel >= win_lo) & (vel <= win_hi))
    n = int(good.sum())
    if n < MIN_GOOD_PIX:
        return {'status': FEW_PIXELS, 'n_pix': n}
    v, y = vel[good], flux[good]
    sig = 1.0 / np.sqrt(ivar[good])
    if (v < 0).sum() < MIN_SIDE_PIX or (v > 0).sum() < MIN_SIDE_PIX:
        return {'status': ONE_SIDED, 'n_pix': n}

    cbounds = _center_bounds(comps)
    logn = float(np.log(n))
    results = []
    for config in product(range(max_gauss + 1), repeat=len(comps)):
        theta0, lo, hi = _initial(v, y, config, comps, cbounds)
        try:
            if len(theta0) > 2:
                sol = least_squares(
                    lambda t: (_evaluate(v, t, config, comps) - y) / sig,
                    theta0, bounds=(lo, hi), method='trf', x_scale='jac',
                    ftol=1e-8, xtol=1e-8, max_nfev=200 * len(theta0))
                theta, chi2 = sol.x, float(2.0 * sol.cost)
                # The residuals are divided by the errors, so (J^T J)^-1 is the
                # covariance of the parameters.
                try:
                    cov = np.linalg.inv(sol.jac.T @ sol.jac)
                except np.linalg.LinAlgError:
                    cov = None
            else:
                # continuum alone: linear least squares
                A = np.vstack([np.ones_like(v), v / 1000.0]).T / sig[:, None]
                theta, *_ = np.linalg.lstsq(A, y / sig, rcond=None)
                chi2 = float(np.sum(((_evaluate(v, theta, config, comps) - y) / sig) ** 2))
                cov = None
        except Exception:
            continue
        k = len(theta)
        results.append({'config': config, 'theta': theta, 'k': k, 'cov': cov,
                        'chi2': chi2, 'bic': chi2 + k * logn})

    if not results:
        return {'status': FAILED, 'n_pix': n}
    results.sort(key=lambda r: r['bic'])
    return {'status': OK, 'n_pix': n, 'results': results}
