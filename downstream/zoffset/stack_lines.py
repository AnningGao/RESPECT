#!/usr/bin/env python
"""Stacked line profiles of spectra grouped by their predicted offset (CPU).

Question: when the estimator predicts an offset, does a line really sit at
that offset from the catalog redshift? Spectra are grouped by the predicted
offset DV (+/- 300-700, 700-1500 and 1500-3000 km/s) in several redshift
ranges. Each group is stacked in the frame of the CATALOG redshift: every
spectrum is put on a velocity grid (25 km/s steps) around the line, divided
by a linear continuum fitted to the side bands, and the group is
median-combined. A Gaussian fit gives the center of the stacked line. The
measured offset of a group is its center minus the center of a reference
group, the strict anchors with |DV| < 150 km/s in the same redshift range.

    Mg II 2799     broad: grid +/- 12,000 km/s, side bands 7000-12,000, fit over +/- 4000
    [O II] 3728    narrow: grid +/- 4000 km/s, side bands 2000-4000, fit over +/- 1500
    [O III] 5008   narrow: the same

A group holds at most 4000 random members and is stacked only if at least 50
of them cover the line. The errors are from 50 bootstrap resamples.

The spectra are read from the file on the native (linear) wavelength grid of
the survey: HDU 2 wavelength, HDU 3 flux, HDU 4 inverse variance, with the
same row order as the spectra file of the other steps.

Usage:
    python downstream/zoffset/stack_lines.py --population population.fits --offsets offsets.fits \\
        --native-spectra spectra_native.fits --out stacks.json --out-stacks stacks.npz

Outputs:
    stacks.json   per line and redshift range, per group: n, center, center_err,
                  predicted (median DV of the group), measured, ratio = measured / predicted
    stacks.npz    the stacked profiles, key '<line> z <lo>-<hi>|<group>'

Time: about 4 min on 4 cores.
"""

import argparse
import json

import numpy as np
from astropy.io import fits
from scipy.optimize import curve_fit

import lib
from respect.downstream import C_KMS

# rest wavelength; half-width of the velocity grid; side bands; half-width of the fit range;
# bounds of the Gaussian sigma (all km/s); redshift ranges
LINES = {
    'MgII': dict(rest=2798.75, umax=12000.0, side=(7000.0, 12000.0), core=4000.0, sigma=(500.0, 3500.0),
                 z_ranges=((0.4, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.45))),
    'OII3728': dict(rest=3728.48, umax=4000.0, side=(2000.0, 4000.0), core=1500.0, sigma=(60.0, 900.0),
                    z_ranges=((0.0, 0.8), (0.8, 1.6))),
    'OIII5008': dict(rest=5008.24, umax=4000.0, side=(2000.0, 4000.0), core=1500.0, sigma=(60.0, 900.0),
                     z_ranges=((0.0, 0.5), (0.5, 0.93))),
}
GROUPS = ((1500, 3000), (700, 1500), (300, 700), (-700, -300), (-1500, -700), (-3000, -1500))   # DV ranges
NULL_KMS = 150.0
CAP, N_BOOT, MIN_MEMBERS = 4000, 50, 50


def normalized_windows(wave, flux, ivar, z, cfg):
    """Spectra on the velocity grid of a line, divided by a linear continuum from the side bands.

    Returns (U, fn, ok): the velocity grid, the normalized flux (n, len(U)) with NaN at
    invalid pixels, and which spectra cover the line well enough.
    """
    U = np.arange(-cfg['umax'], cfg['umax'] + 0.1, 25.0)
    side = (np.abs(U) >= cfg['side'][0]) & (np.abs(U) <= cfg['side'][1])
    core = np.abs(U) <= cfg['core']
    lam = cfg['rest'] * (1 + z)[:, None] * np.exp(U[None, :] / C_KMS)
    f, w = np.empty(lam.shape), np.empty(lam.shape)
    for i in range(len(z)):
        f[i] = np.interp(lam[i], wave, flux[i], left=np.nan, right=np.nan)
        w[i] = np.interp(lam[i], wave, ivar[i], left=0.0, right=0.0)
    w[~np.isfinite(f)] = 0.0
    f = np.nan_to_num(f)
    x = U[side] / cfg['umax']
    ws, fs = w[:, side], f[:, side]
    S0, S1, S2 = ws.sum(1), (ws * x).sum(1), (ws * x * x).sum(1)
    T0, T1 = (ws * fs).sum(1), (ws * fs * x).sum(1)
    det = S0 * S2 - S1 ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        a = (T0 * S2 - T1 * S1) / det
        b = (S0 * T1 - S1 * T0) / det
        cont = a[:, None] + b[:, None] * (U / cfg['umax'])[None, :]
        ok = (det > 0) & (cont.min(1) > 0) & ((w[:, core] > 0).mean(1) > 0.8) & ((ws > 0).mean(1) > 0.6)
        fn = f / cont
    fn[w <= 0] = np.nan
    return U, fn, ok


def gauss(u, c, a, mu, s):
    return c + a * np.exp(-0.5 * ((u - mu) / s) ** 2)


def line_center(U, stack, cfg):
    """Center (km/s) of a Gaussian fitted to the core of a stacked profile."""
    m = (np.abs(U) <= cfg['core']) & np.isfinite(stack)
    try:
        p, _ = curve_fit(gauss, U[m], stack[m],
                         p0=(1.0, 0.3 if cfg['umax'] > 5000 else 0.05, 0.0, np.mean(cfg['sigma'])),
                         bounds=([0.5, 0.0, -cfg['core'], cfg['sigma'][0]], [1.5, 5.0, cfg['core'], cfg['sigma'][1]]),
                         maxfev=8000)
        return p[2]
    except RuntimeError:
        return np.nan


def stack_groups(pop, dv, wave, flux, ivar, cfg, z_lo, z_hi, rng):
    """Stack the groups of one line and one redshift range: (results per group, stacked profiles per group)."""
    z = pop['Z']
    in_z = (z >= z_lo) & (z < z_hi) & ~pop['EXCLUDED']
    groups = {'null': rng.permutation(np.flatnonzero(in_z & pop['ANCHOR'] & (np.abs(dv) < NULL_KMS)))[:CAP]}
    for lo, hi in GROUPS:
        groups[f'{lo:+d}..{hi:+d}'] = rng.permutation(np.flatnonzero(in_z & (dv >= lo) & (dv < hi)))[:CAP]
    need = np.unique(np.concatenate(list(groups.values())))
    need = need[np.argsort(pop['ROW'][need])]
    fn_all, ok_all = None, np.zeros(len(need), bool)
    for s in range(0, len(need), 2000):
        idx = need[s:s + 2000]
        r = pop['ROW'][idx]
        U, fn, ok = normalized_windows(wave, np.asarray(flux[r], np.float64), np.asarray(ivar[r], np.float64),
                                       z[idx], cfg)
        if fn_all is None:
            fn_all = np.full((len(need), len(U)), np.nan)
        fn_all[s:s + len(idx)], ok_all[s:s + len(idx)] = fn, ok
    pos = {v: k for k, v in enumerate(need)}
    res, stacks = {}, {}
    for g, idx in groups.items():
        k = np.array([pos[i] for i in idx], dtype=int)
        k = k[ok_all[k]]
        if len(k) < MIN_MEMBERS:
            continue
        stacks[g] = np.nanmedian(fn_all[k], axis=0)
        boots = [line_center(U, np.nanmedian(fn_all[rng.choice(k, len(k))], axis=0), cfg) for _ in range(N_BOOT)]
        res[g] = dict(n=int(len(k)), center=float(line_center(U, stacks[g], cfg)), center_err=float(np.nanstd(boots)),
                      predicted=float(np.median(dv[need[k]])))
    for g, r in res.items():
        r['measured'] = r['center'] - res['null']['center']
        if g != 'null':
            r['ratio'] = r['measured'] / r['predicted']
    return res, stacks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--population', required=True, help='output of build_population.py')
    ap.add_argument('--offsets', required=True, help='output of calibrate.py')
    ap.add_argument('--native-spectra', required=True, help='spectra FITS file on the native wavelength grid')
    ap.add_argument('--out', required=True, help='output JSON file')
    ap.add_argument('--out-stacks', required=True, help='output npz file with the stacked profiles')
    args = ap.parse_args()

    pop, _, _ = lib.read_population(args.population)
    with fits.open(args.offsets) as h:
        assert np.array_equal(h['OFFSETS'].data['TARGETID'], pop['TARGETID']), 'the offsets do not match the population'
        dv = lib.delta_v(h['OFFSETS'].data['Z_PRED'], pop['Z'])
    rng = np.random.default_rng(lib.SEED + 5)
    results, profiles = {}, {}
    with fits.open(args.native_spectra, memmap=True) as h:
        wave = np.asarray(h[2].data, np.float64)
        for line, cfg in LINES.items():
            for z_lo, z_hi in cfg['z_ranges']:
                key = f'{line} z {z_lo:g}-{z_hi:g}'
                results[key], stacks = stack_groups(pop, dv, wave, h[3].data, h[4].data, cfg, z_lo, z_hi, rng)
                profiles.update({f'{key}|{g}': st for g, st in stacks.items()})
                for g, r in results[key].items():
                    if g != 'null':
                        print(f'{key}  DV {g}: n {r["n"]:,}, predicted {r["predicted"]:+.0f}, '
                              f'measured {r["measured"]:+.0f} +/- {r["center_err"]:.0f} km/s, ratio {r["ratio"]:.2f}',
                              flush=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=1)
    np.savez(args.out_stacks, **profiles)
    print(f'-> {args.out}, {args.out_stacks}')


if __name__ == '__main__':
    main()
