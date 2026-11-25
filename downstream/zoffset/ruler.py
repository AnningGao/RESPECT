#!/usr/bin/env python
"""Step 2: an independent redshift from C III] and Mg II, and the final anchor set (CPU).

The strict anchors hold no BAL, absorber, DLA or junk pixel. To let such
"contaminated" spectra set the zero point too, their catalog redshift is
confirmed with a template fit of two broad lines that absorption rarely
touches: the C III] complex (rest 1820-2000 A) and Mg II (rest 2650-2950 A).

Template: for each window, the median of 30,000 strict anchors in the rest
frame of their catalog redshift, each divided by its median flux in the window.

Fit: the data in the window at the catalog redshift are fitted with
a T(v) + b + c x (T = template shifted by v, x = position in the window) by
weighted least squares, at every whole-pixel shift v within +/- 12,000 km/s.
A parabola through the chi2 minimum gives the offset. The chi2 curves of the
two windows are added when both are in the spectrum.

Anchors = strict anchors, plus the spectra with SNR >= 5 and agreeing catalog,
Redrock and QuasarNET redshifts whose template-fit offset is within 500 km/s
of the median offset of the strict anchors (line detected with a chi2
improvement >= 25, minimum not at the edge of the search range).

Usage:
    python downstream/zoffset/ruler.py --spectra spectra.fits \\
        --population population.fits --out anchors.npz [--nproc 32]

Output npz, one entry per row of the population:
    targetid
    v, v_err   template-fit offset in km/s (positive: the catalog redshift is too low), NaN = no fit
    dchi2      chi2 without the template minus the minimum chi2
    edge       the chi2 minimum is at the edge of the search range
    validated  the fit confirms the catalog redshift
    anchor     the final anchor set
    weight     redshift weight of the anchors (0 for other spectra)
  and the two templates (template_<window>, template_<window>_wave).

Time: about 2 min with 32 processes for 581,890 spectra. Set OMP_NUM_THREADS=1.
"""

import argparse
from multiprocessing import Pool

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import lib
from respect.downstream import C_KMS, read_rows, read_wavelength

V_MAX = 12000.0                # search range of the shift, km/s
WINDOWS = {'ciii': (1820.0, 2000.0), 'mgii': (2650.0, 2950.0)}     # rest-frame Angstrom
N_TEMPLATE = 30000
MIN_VALID = 0.8                # minimum fraction of valid pixels in a window
TOLERANCE_KMS = 500.0
DCHI2_MIN = 25.0
CHUNK = 2048

_G = {}                        # per-process data


def build_templates(spectra, pop, junk, wave, rng):
    """Median stack of strict anchors for each window: {window: (rest wavelength grid, template)}."""
    dln = np.log(wave[1] / wave[0])
    anchors = np.flatnonzero(pop['ANCHOR'])
    pick = np.sort(rng.choice(anchors, min(N_TEMPLATE, len(anchors)), replace=False))
    out = {}
    for name, (lo, hi) in WINDOWS.items():
        pad = V_MAX / C_KMS + 4 * dln
        grid = np.exp(np.arange(np.log(lo) - pad, np.log(hi) + pad, dln))
        in_window = (grid >= lo) & (grid <= hi)
        z = pop['Z'][pick]
        sel = pick[(grid[0] * (1 + z) > wave[0]) & (grid[-1] * (1 + z) < wave[-1])]
        stack = np.full((len(sel), len(grid)), np.nan, np.float32)
        for s in range(0, len(sel), CHUNK):
            pos = sel[s:s + CHUNK]
            x = lib.mask_junk(read_rows(spectra, pop['ROW'][pos]), pos, *junk)
            for j, i in enumerate(pos):
                f = np.where(x[j, 1] > 0, x[j, 0], np.nan)
                v = np.interp(grid * (1 + pop['Z'][i]), wave, f, left=np.nan, right=np.nan)
                med = np.nanmedian(v[in_window])
                if np.isfinite(med) and med > 0:
                    stack[s + j] = v / med
        out[name] = (grid, np.nanmedian(stack, 0))
        print(f'  template {name}: {len(sel):,} anchors', flush=True)
    return out


def fit_window(lnw, y, ivar, z, grid, template, lo, hi, n_shift):
    """chi2 at the whole-pixel shifts -n_shift..n_shift and chi2 without the template; None if the window is not covered."""
    sel = (lnw >= np.log(lo * (1 + z))) & (lnw <= np.log(hi * (1 + z)))
    if sel.sum() < 50 or np.flatnonzero(sel)[0] == 0 or np.flatnonzero(sel)[-1] == len(lnw) - 1:
        return None
    w = ivar[sel]
    if (w > 0).mean() < MIN_VALID:
        return None
    yy = np.where(w > 0, y[sel], 0.0)
    lam = lnw[sel]
    dln = lnw[1] - lnw[0]
    n = len(lam)
    # Template on the data pixels, extended by n_shift pixels on each side.
    lam_ext = np.r_[lam[0] - dln * np.arange(n_shift, 0, -1), lam, lam[-1] + dln * np.arange(1, n_shift + 1)]
    t_ext = np.interp(lam_ext - np.log1p(z), np.log(grid), template)
    x = np.linspace(-1.0, 1.0, n)
    t_shift = sliding_window_view(t_ext, n)[::-1]          # row j is the template at shift j - n_shift
    # Weighted normal equations for [template, 1, x] at every shift.
    s_tt, s_t1, s_tx, s_ty = (t_shift * t_shift) @ w, t_shift @ w, t_shift @ (w * x), t_shift @ (w * yy)
    s11, s1x, sxx = w.sum(), (w * x).sum(), (w * x * x).sum()
    s1y, sxy, syy = (w * yy).sum(), (w * x * yy).sum(), (w * yy * yy).sum()
    A = np.empty((len(t_shift), 3, 3))
    A[:, 0, 0], A[:, 0, 1], A[:, 0, 2] = s_tt, s_t1, s_tx
    A[:, 1, 0], A[:, 1, 1], A[:, 1, 2] = s_t1, s11, s1x
    A[:, 2, 0], A[:, 2, 1], A[:, 2, 2] = s_tx, s1x, sxx
    b = np.stack([s_ty, np.full(len(t_shift), s1y), np.full(len(t_shift), sxy)], 1)
    try:
        coef = np.linalg.solve(A, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return None
    chi2 = syy - (coef * b).sum(1)
    b0 = np.array([s1y, sxy])                              # continuum only
    chi2_0 = syy - b0 @ np.linalg.solve(np.array([[s11, s1x], [s1x, sxx]]), b0)
    return chi2, chi2_0


def chi2_minimum(chi2, chi2_0, dv_px, n_shift):
    """(offset, 1-sigma error, chi2 improvement, minimum at the edge) from a chi2 curve."""
    j = int(np.argmin(chi2))
    edge = j == 0 or j == len(chi2) - 1
    off, curv = 0.0, np.nan
    if not edge:
        y0, y1, y2 = chi2[j - 1], chi2[j], chi2[j + 1]
        curv = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / curv if curv > 0 else 0.0
    err = dv_px * np.sqrt(2.0 / curv) if np.isfinite(curv) and curv > 0 else np.nan
    return (j - n_shift + off) * dv_px, err, float(chi2_0 - chi2[j]), edge


def _init(spectra, pop, junk, templates, wave):
    _G.update(spectra=spectra, pop=pop, junk=junk, templates=templates, lnw=np.log(wave))


def fit_chunk(pos):
    """Template fit of the population rows ``pos``: (pos, v, v_err, dchi2, edge)."""
    pop, lnw = _G['pop'], _G['lnw']
    dv_px = (lnw[1] - lnw[0]) * C_KMS
    n_shift = int(np.ceil(V_MAX / dv_px))
    x = lib.mask_junk(read_rows(_G['spectra'], pop['ROW'][pos]), pos, *_G['junk'])
    v, v_err, dchi2 = (np.full(len(pos), np.nan) for _ in range(3))
    edge = np.zeros(len(pos), bool)
    for j, i in enumerate(pos):
        err = x[j, 1]
        ivar = np.zeros_like(err)
        ivar[err > 0] = 1.0 / err[err > 0] ** 2
        total, total_0 = None, 0.0
        for name, (lo, hi) in WINDOWS.items():
            grid, template = _G['templates'][name]
            r = fit_window(lnw, x[j, 0].astype(np.float64), ivar, float(pop['Z'][i]), grid, template, lo, hi, n_shift)
            if r is not None:
                total = r[0] if total is None else total + r[0]
                total_0 += r[1]
        if total is not None:
            v[j], v_err[j], dchi2[j], edge[j] = chi2_minimum(total, total_0, dv_px, n_shift)
    return pos, v, v_err, dchi2, edge


def select_anchors(pop, v, dchi2, edge):
    """(validated, anchor, weight, zero point) from the template-fit offsets."""
    strict = pop['ANCHOR']
    good = np.isfinite(v) & ~edge & (dchi2 >= DCHI2_MIN)
    zero_point = float(np.median(v[strict & good]))
    validated = good & (np.abs(v - zero_point) < TOLERANCE_KMS)
    agree = ((pop['SNR'] >= 5) & (np.abs(lib.velocity(pop['Z'], pop['Z_RR'])) < 1000)
             & (np.abs(lib.velocity(pop['Z'], pop['Z_QN'])) < 2000) & ~pop['EXCLUDED'])
    anchor = strict | (agree & validated)
    return validated, anchor, lib.redshift_weights(pop['Z'], anchor), zero_point


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--spectra', required=True, help='spectra FITS file')
    ap.add_argument('--population', required=True, help='output of build_population.py')
    ap.add_argument('--out', required=True, help='output npz file')
    ap.add_argument('--nproc', type=int, default=4)
    args = ap.parse_args()

    pop, junk_row, junk_pix = lib.read_population(args.population)
    junk = (junk_row, junk_pix)
    n = len(pop['Z'])
    wave = read_wavelength(args.spectra)
    templates = build_templates(args.spectra, pop, junk, wave, np.random.default_rng(lib.SEED + 20))

    v, v_err, dchi2 = (np.full(n, np.nan) for _ in range(3))
    edge = np.zeros(n, bool)
    chunks = [np.arange(s, min(s + CHUNK, n)) for s in range(0, n, CHUNK)]
    with Pool(args.nproc, initializer=_init, initargs=(args.spectra, pop, junk, templates, wave)) as pool:
        for k, (pos, v_, e_, d_, edge_) in enumerate(pool.imap_unordered(fit_chunk, chunks)):
            v[pos], v_err[pos], dchi2[pos], edge[pos] = v_, e_, d_, edge_
            if k % 20 == 0:
                print(f'  chunk {k + 1}/{len(chunks)}', flush=True)

    validated, anchor, weight, zero_point = select_anchors(pop, v, dchi2, edge)
    np.savez(args.out, targetid=pop['TARGETID'], v=v, v_err=v_err, dchi2=dchi2, edge=edge,
             validated=validated, anchor=anchor, weight=weight,
             **{f'template_{k}_wave': g for k, (g, _) in templates.items()},
             **{f'template_{k}': t for k, (_, t) in templates.items()})
    strict = pop['ANCHOR']
    print(f'template fit: {np.isfinite(v).mean():.1%} of the spectra; strict anchors: median {zero_point:+.1f}, '
          f'NMAD {lib.nmad(v[strict]):.1f} km/s')
    print(f'anchors: {anchor.sum():,} = {strict.sum():,} strict + {(anchor & ~strict).sum():,} contaminated')
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
