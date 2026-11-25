#!/usr/bin/env python
"""Controlled test: does the predicted offset follow the narrow [O III] lines? (GPU)

Sample: strict anchors at 0.3 <= Z < 0.9 with SNR >= 5 and a strong, narrow
[O III] doublet. From a random pool of 6000, the spectra with a good fit of
[O III] 4960, 5008 are kept (two Gaussians per line, a core and a wing, with
the same kinematics for the two lines, on a linear continuum; line S/N >= 20,
core FWHM < 1000 km/s, reduced chi2 < 3), and 2000 of them are used.

Two tests, for delta = 0, +/-150, +/-300 and +/-600 km/s:

  A  only [O III] moves: the fitted [O III] model is subtracted from the
     spectrum and added back shifted by delta. The redshift given to the
     encoder stays at the catalog redshift.
  B  the whole spectrum moves relative to the redshift: the spectrum is
     unchanged and the encoder gets the redshift 1 + z' = (1 + Z) exp(delta / c).

The spectra are changed on the native (linear) wavelength grid of the survey
and then resampled to the wavelength grid of the model, as the spectra file
was made. Each spectrum is scored by the estimator of the fold that did not
train on it. Result: the fraction of delta that the prediction follows (least
squares slope through the origin of the change of the prediction against
delta), with the sign chosen so that 1 = follows the shift completely.

Usage:
    python downstream/zoffset/probe_oiii.py --checkpoint respect_weights.pt --config config.yaml \\
        --spectra spectra.fits --native-spectra spectra_native.fits \\
        --population population.fits --models estimator_models.pt --out probe.json --out-data probe.npz

``--spectra`` is used only for its wavelength grid. ``--native-spectra``: HDU 2
wavelength, HDU 3 flux, HDU 4 inverse variance, same row order as ``--spectra``.

Outputs:
    probe.json   follows_oiii_only (test A), follows_whole_spectrum (test B), sample sizes
    probe.npz    per spectrum: targetid, z, the fit parameters, and the predictions
                 d (N, 2, 7) in km/s for the tests A, B and the 7 values of delta

Time: about 5 min on one A100 GPU.
"""

import argparse
import json

import numpy as np
import torch
from astropy.io import fits
from scipy.optimize import curve_fit

import lib
from respect.downstream import (C_KMS, JUNK_RATIO, embed, line_windows, load_model, neighbour_ratio,
                                read_wavelength)
from train_estimator import Estimator, predict

DELTAS = np.array([0.0, -600.0, -300.0, -150.0, 150.0, 300.0, 600.0])
O5008, O4960 = 5008.24, 4960.30
U4960 = C_KMS * np.log(O4960 / O5008)             # velocity of 4960 from 5008, km/s
R4960 = O5008 / O4960 / 2.98                       # amplitude of 4960 relative to 5008
N_POOL, N_SAMPLE = 6000, 2000
CHUNK = 256


def oiii(u, A1, m1, s1, A2, m2, s2):
    """[O III] 5008 + 4960, each a core and a wing Gaussian; u = velocity from 5008 at the catalog redshift."""
    g = 0.0
    for A, m, s in ((A1, m1, s1), (A2, m2, s2)):
        g = g + A * (np.exp(-0.5 * ((u - m) / s) ** 2) + R4960 * np.exp(-0.5 * ((u - U4960 - m) / s) ** 2))
    return g


def fit_oiii(wave, f, ivar, z):
    """Fit of the [O III] doublet: dict with the parameters ``p`` (core first), line S/N, reduced chi2, core FWHM; or None."""
    u = C_KMS * np.log(wave / (O5008 * (1 + z)))
    region = (u > U4960 - 2500) & (u < 3000)
    m = region & (ivar > 0)
    if region.sum() < 100 or m.sum() < 0.9 * region.sum():
        return None
    uu, ff, ss = u[m], f[m], 1.0 / np.sqrt(ivar[m])
    core = np.abs(uu) < 1000
    c0 = np.median(ff)
    peak = ff[core].max() - c0
    if peak <= 0:
        return None
    m0 = uu[core][np.argmax(ff[core])]

    def model(x, c0, c1, A1, m1, s1, A2, m2, s2):
        return c0 + c1 * x / 1e4 + oiii(x, A1, m1, s1, A2, m2, s2)
    try:
        p, _ = curve_fit(model, uu, ff, sigma=ss, absolute_sigma=True,
                         p0=(c0, 0.0, peak, m0, 150.0, 0.2 * peak, m0 - 200.0, 600.0),
                         bounds=([-np.inf, -np.inf, 0, -1000, 40, 0, -2500, 150],
                                 [np.inf, np.inf, np.inf, 1000, 600, np.inf, 1000, 1200]), maxfev=6000)
    except (RuntimeError, ValueError):
        return None
    q = p[2:]
    if q[5] < q[2]:                                # the core is the narrower component
        q = np.r_[q[3:], q[:3]]
    line = oiii(uu, *q)
    return dict(p=q, snr=float(np.sqrt(np.sum((line / ss) ** 2))),
                chi2=float(np.mean(((ff - model(uu, *p)) / ss) ** 2)), fwhm=2.3548 * q[2])


def regrid_plan(wave_in, wave_out):
    """Linear-interpolation plan from the grid ``wave_in`` to ``wave_out``: (lower index, upper index, weight)."""
    hi = np.clip(np.searchsorted(wave_in, wave_out), 1, wave_in.size - 1)
    lo = hi - 1
    w = (wave_out - wave_in[lo]) / (wave_in[hi] - wave_in[lo])
    return lo, hi, np.clip(w, 0.0, 1.0)


def regrid(flux, ivar, plan):
    """Resample (n, L_in) flux and inverse variance: (n, 2, L_out) float32 [flux, error].

    The variance is propagated as for independent pixels. An output pixel is
    invalid (flux = error = 0) if an input pixel that contributes to it is invalid.
    Junk pixels (extreme uncertainties) of the result are set to 0 too.
    """
    lo, hi, w = plan
    flux, ivar = flux.astype(np.float32), ivar.astype(np.float32)
    bad = ~np.isfinite(ivar) | (ivar <= 0)
    with np.errstate(divide='ignore'):
        var = 1.0 / ivar.astype(np.float64)
    var[bad] = 0.0
    f = (1.0 - w) * flux[:, lo].astype(np.float64) + w * flux[:, hi].astype(np.float64)
    v = (1.0 - w) ** 2 * var[:, lo] + w ** 2 * var[:, hi]
    invalid = ((w > 1e-9) & bad[:, hi]) | ((w < 1.0 - 1e-9) & bad[:, lo])
    with np.errstate(divide='ignore'):
        err = np.sqrt(1.0 / np.where(v > 0, 1.0 / v, 0.0).astype(np.float32))
    err[~np.isfinite(err)] = 0.0
    f[invalid], err[invalid] = 0.0, 0.0
    x = np.stack([f, err], 1).astype(np.float32)
    junk = neighbour_ratio(x[:, 1]) > JUNK_RATIO
    x[:, 0][junk], x[:, 1][junk] = 0.0, 0.0
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', required=True, help='YAML config of the model')
    ap.add_argument('--spectra', required=True, help='spectra FITS file of the other steps (wavelength grid only)')
    ap.add_argument('--native-spectra', required=True, help='spectra FITS file on the native wavelength grid')
    ap.add_argument('--population', required=True, help='output of build_population.py')
    ap.add_argument('--models', required=True, help='fold models of train_estimator.py')
    ap.add_argument('--out', required=True, help='output JSON file')
    ap.add_argument('--out-data', required=True, help='output npz file')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    dev = args.device

    pop, _, _ = lib.read_population(args.population)
    z_all = pop['Z']
    candidates = np.flatnonzero(pop['ANCHOR'] & (z_all >= 0.3) & (z_all < 0.9) & (pop['SNR'] >= 5))
    rng = np.random.default_rng(lib.SEED + 77)
    pool = np.sort(rng.choice(candidates, min(N_POOL, len(candidates)), replace=False))

    model = load_model(args.checkpoint, args.config, dev, projection_head=False)
    estimators = []
    for state in torch.load(args.models, map_location=dev):
        est = Estimator(model.d_model + 1).to(dev)
        est.load_state_dict(state)
        estimators.append(est.eval())

    def estimate(x, z, fold):
        """Out-of-fold prediction (km/s) for spectra ``x`` at the redshifts ``z``."""
        e = embed(model, torch.from_numpy(x).to(dev), torch.from_numpy(z.astype(np.float32)).to(dev),
                  windows=line_windows(), normalize=True)
        lz = torch.from_numpy(np.log1p(z).astype(np.float32)).to(dev)
        p = np.stack([predict(est, e, lz) for est in estimators], 1)
        return p[np.arange(len(z)), fold]

    with fits.open(args.native_spectra, memmap=True) as h:
        wave = np.asarray(h[2].data, np.float64)
        flux, ivar = h[3].data, h[4].data
        plan = regrid_plan(wave, read_wavelength(args.spectra))

        # Sample: spectra of the pool with a strong, narrow [O III].
        passed = []
        for i in pool:
            r = fit_oiii(wave, np.asarray(flux[pop['ROW'][i]], np.float64),
                         np.asarray(ivar[pop['ROW'][i]], np.float64), float(z_all[i]))
            if r is not None and r['snr'] >= 20 and r['fwhm'] < 1000 and r['chi2'] < 3:
                passed.append((i, r['p']))
        pick = sorted(rng.choice(len(passed), min(N_SAMPLE, len(passed)), replace=False))
        pos = np.array([passed[i][0] for i in pick])
        par = np.array([passed[i][1] for i in pick])
        n = len(pos)
        z, fold = z_all[pos], pop['FOLD'][pos]
        print(f'{len(candidates):,} candidates; {len(passed):,} of a pool of {len(pool):,} pass the [O III] cuts; '
              f'using {n:,}', flush=True)

        d = np.empty((n, 2, len(DELTAS)), np.float32)        # predictions: (spectrum, test A / B, delta)
        for s in range(0, n, CHUNK):
            b = np.arange(s, min(s + CHUNK, n))
            rows = pop['ROW'][pos[b]]
            order = np.argsort(rows)
            f0, v0 = np.empty((len(b), len(wave))), np.empty((len(b), len(wave)))
            f0[order] = np.asarray(flux[rows[order]], np.float64)
            v0[order] = np.asarray(ivar[rows[order]], np.float64)
            u = C_KMS * np.log(wave[None, :] / (O5008 * (1 + z[b]))[:, None])
            line = oiii(u, *[par[b, i][:, None] for i in range(6)])
            x_b = regrid(f0, v0, plan)
            for k, delta in enumerate(DELTAS):
                q = par[b].copy()
                q[:, 1] += delta
                q[:, 4] += delta
                x_a = regrid(f0 - line + oiii(u, *[q[:, i][:, None] for i in range(6)]), v0, plan)
                d[b, 0, k] = estimate(x_a, z[b], fold[b])
                d[b, 1, k] = estimate(x_b, lib.shift_z(z[b], delta), fold[b])
            print(f'  {b[-1] + 1:,} / {n:,}', flush=True)

    change = d - d[:, :, DELTAS == 0]
    slope = (change * DELTAS).sum((0, 2)) / (n * np.sum(DELTAS ** 2))
    res = dict(n_candidates=len(candidates), n_pool=len(pool), n_pass=len(passed), n=n,
               follows_oiii_only=float(-slope[0]), follows_whole_spectrum=float(slope[1]))
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)
    np.savez(args.out_data, targetid=pop['TARGETID'][pos], z=z, par=par, deltas=DELTAS, d=d)
    print(f'only [O III] shifted: the prediction follows {res["follows_oiii_only"]:+.3f} of the shift')
    print(f'whole spectrum shifted: the prediction follows {res["follows_whole_spectrum"]:+.3f} of the shift')
    print(f'-> {args.out}, {args.out_data}')


if __name__ == '__main__':
    main()
