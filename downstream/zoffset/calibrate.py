#!/usr/bin/env python
"""Step 5: calibrate the predictions in 24 cells, flag large offsets, write the table (CPU, seconds).

The out-of-fold prediction d of each spectrum at its catalog redshift is
compared with the predictions for the anchors of its cell (8 redshift bins x
3 S/N bins). The reference spectra of a cell are its strict anchors; in the
cells with 3 <= SNR < 5, where there are no strict anchors, they are the
S/N-relaxed anchors. Per cell: m = median and sigma = NMAD of d over the
reference spectra. Then, per spectrum:

    1 + Z_PRED = (1 + Z) exp(-(d - m) / c)
    DV_PRED    = c (Z_PRED - Z) / (1 + (Z_PRED + Z) / 2)      (Equation 1 of the paper)
    DV_ERR     = sigma of the cell
    DV_FLAG    = |d - m| >= 1000 km/s and |d - m| >= 3 sigma

Usage:
    python downstream/zoffset/calibrate.py --population population.fits \\
        --predictions predictions.npz --out offsets.fits --out-stats offsets_stats.json

Outputs:
    offsets.fits         table OFFSETS: TARGETID, Z, SNR, Z_PRED, Z_PRED_ERR, DV_PRED, DV_ERR,
                         DV_SIG (= |d - m| / sigma), DV_FLAG
    offsets_stats.json   the cell table and the statistics that the script prints
"""

import argparse
import json

import numpy as np
from astropy.io import fits
from scipy.optimize import brentq
from scipy.special import erf

import lib
from respect.downstream import C_KMS

FLAG_KMS, FLAG_SIGMA = 1000.0, 3.0
MIN_REFERENCE = 30             # a cell with fewer reference spectra uses its whole S/N bin
# Redshift bins of the scatter of the strict anchors.
SCATTER_Z_EDGES = np.array([0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0])
# Redshift differences of repeat observations (Chaussidon et al. 2023): three
# Gaussians (sigma in km/s, weight). The error of one observation is sigma / sqrt(2).
REPEAT_GAUSSIANS = ((95.0, 0.53), (400.0, 0.44), (1500.0, 0.03))


def calibrate(d, reference, zb, sb):
    """Median and NMAD of ``d`` over the reference spectra of each cell: two (n_z, n_snr) tables."""
    m = np.zeros((len(lib.Z_EDGES) - 1, len(lib.SNR_EDGES) - 1))
    s = np.ones_like(m)
    for zi in range(m.shape[0]):
        for si in range(m.shape[1]):
            sel = reference & (zb == zi) & (sb == si)
            if sel.sum() < MIN_REFERENCE:
                sel = reference & (sb == si)
            m[zi, si], s[zi, si] = np.median(d[sel]), lib.nmad(d[sel])
    return m, s


def repeat_nmad():
    """NMAD of the single-observation error distribution implied by the repeat observations."""
    def cdf_minus_half(t):
        return sum(w * erf(t / (sigma / np.sqrt(2)) / np.sqrt(2)) for sigma, w in REPEAT_GAUSSIANS) - 0.5
    return 1.4826 * brentq(cdf_minus_half, 1.0, 5000.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--population', required=True, help='output of build_population.py')
    ap.add_argument('--predictions', required=True, help='output of train_estimator.py')
    ap.add_argument('--out', required=True, help='output FITS table')
    ap.add_argument('--out-stats', required=True, help='output JSON file')
    args = ap.parse_args()

    pop, _, _ = lib.read_population(args.population)
    X = np.load(args.predictions)
    assert np.array_equal(X['targetid'], pop['TARGETID']), 'the predictions do not match the population'
    d = X['P'][:, 0].astype(np.float64)
    z, strict, excluded = pop['Z'], pop['ANCHOR'], pop['EXCLUDED']
    zb, sb = lib.cells(z, pop['SNR'])
    m_cell, s_cell = calibrate(d, (strict & (sb >= 1)) | (pop['SNR_RELAXED'] & (sb == 0)), zb, sb)
    m, s = m_cell[zb, sb], s_cell[zb, sb]
    dc = d - m
    sig = np.abs(dc) / s
    flag = (np.abs(dc) >= FLAG_KMS) & (sig >= FLAG_SIGMA)
    z_pred = lib.shift_z(z, -dc)
    dv = lib.delta_v(z_pred, z)

    hdu = fits.BinTableHDU.from_columns([
        fits.Column('TARGETID', 'K', array=pop['TARGETID']),
        fits.Column('Z', 'D', array=z),
        fits.Column('SNR', 'E', array=pop['SNR']),
        fits.Column('Z_PRED', 'D', array=z_pred),
        fits.Column('Z_PRED_ERR', 'D', array=(1.0 + z_pred) * s / C_KMS),
        fits.Column('DV_PRED', 'E', unit='km/s', array=dv),
        fits.Column('DV_ERR', 'E', unit='km/s', array=s),
        fits.Column('DV_SIG', 'E', array=sig),
        fits.Column('DV_FLAG', 'I', array=flag.astype(np.int16)),
    ], name='OFFSETS')
    hdu.header['DVCONV'] = ('c(zp-Z)/(1+(zp+Z)/2)', 'DV_PRED: + = catalog Z too low')
    hdu.header['FLAGRULE'] = ('|DV|>=1000 & SIG>=3', 'DV_FLAG')
    hdu.header['ZEDGES'] = (','.join(f'{e:g}' for e in lib.Z_EDGES), 'redshift edges of the cells')
    hdu.header['SNREDGES'] = (','.join(f'{e:g}' for e in lib.SNR_EDGES), 'S/N edges of the cells')
    hdu.writeto(args.out, overwrite=True)

    # Scatter of the strict anchors (each predicted by a model that did not train on it) against redshift.
    rng = np.random.default_rng(0)
    scatter_z = []
    for lo, hi in zip(SCATTER_Z_EDGES[:-1], SCATTER_Z_EDGES[1:]):
        x = dv[strict & (z >= lo) & (z < hi)]
        if len(x) >= 200:
            boot = [lib.nmad(rng.choice(x, len(x))) for _ in range(100)]
            scatter_z.append(dict(z_lo=float(lo), z_hi=float(hi), n=len(x), nmad=lib.nmad(x), nmad_err=float(np.std(boot))))
    keep = ~excluded
    stats = dict(
        n_spectra=len(z), n_excluded=int(excluded.sum()),
        cell_median=m_cell.round(1).tolist(), cell_sigma=s_cell.round(1).tolist(),
        nmad_strict_anchors=lib.nmad(d[strict]), nmad_strict_anchors_calibrated=lib.nmad(dv[strict]),
        nmad_strict_anchors_by_z=scatter_z,
        flag_rate_strict_anchors=float(flag[strict].mean()),
        n_flag=int(flag.sum()), n_flag_not_excluded=int(flag[keep].sum()),
        flag_rate_not_excluded=float(flag[keep].mean()),
        n_flag_z_ge_1p5=int(flag[keep & (z >= 1.5)].sum()), n_flag_z_lt_1p5=int(flag[keep & (z < 1.5)].sum()),
        nmad_all=lib.nmad(dv), nmad_repeat_observations=repeat_nmad())
    with open(args.out_stats, 'w') as f:
        json.dump(stats, f, indent=1)

    print('cells (rows: redshift bins, columns: S/N bins): median m | scatter sigma, km/s')
    for zi in range(m_cell.shape[0]):
        print(f'  z {lib.Z_EDGES[zi]:g}-{lib.Z_EDGES[zi + 1]:g}:  '
              + '  '.join(f'{v:+7.1f}' for v in m_cell[zi]) + '  |  ' + '  '.join(f'{v:6.1f}' for v in s_cell[zi]))
    print(f'sigma of the cells: {s_cell.min():.0f} to {s_cell.max():.0f} km/s')
    print(f'strict anchors: NMAD {stats["nmad_strict_anchors"]:.1f} km/s (calibrated offsets: '
          f'{stats["nmad_strict_anchors_calibrated"]:.1f}); flagged {stats["flag_rate_strict_anchors"]:.2%}')
    for r in scatter_z:
        print(f'  z {r["z_lo"]:g}-{r["z_hi"]:g}: NMAD {r["nmad"]:.0f} +/- {r["nmad_err"]:.0f} km/s ({r["n"]:,} anchors)')
    print(f'flagged: {stats["n_flag"]:,} of {len(z):,}; without the excluded spectra {stats["n_flag_not_excluded"]:,} '
          f'({stats["flag_rate_not_excluded"]:.1%}): {stats["n_flag_z_ge_1p5"]:,} at z >= 1.5, '
          f'{stats["n_flag_z_lt_1p5"]:,} below')
    print(f'all predicted offsets: NMAD {stats["nmad_all"]:.1f} km/s; repeat observations '
          f'(Chaussidon et al. 2023, widths / sqrt 2): NMAD {stats["nmad_repeat_observations"]:.1f} km/s')
    print(f'-> {args.out}, {args.out_stats}')


if __name__ == '__main__':
    main()
