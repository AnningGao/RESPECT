#!/usr/bin/env python
"""Step 1: the sample, the strict anchors, the folds and the random shifts (CPU).

Sample: every spectrum with ZWARN == 0, SNR >= 3 and Z >= 0.

A strict anchor is a spectrum whose catalog redshift is trusted:

  - SNR >= 5;
  - catalog, Redrock and QuasarNET redshifts agree: |Z - Z_RR| < 1000 km/s and
    |Z - Z_QN| < 2000 km/s;
  - no BAL: AI_CIV <= 0 and BI_CIV <= 0;
  - no DLA close to the quasar redshift: no DLA or sub-DLA of the DLA catalog
    (CNN confidence >= 0.5 or GP confidence >= 0.9) within 5000 km/s of Z;
  - no narrow absorber within 5000 km/s of N V, Si IV, C IV or Mg II. An
    absorber is 3 adjacent pixels that are each more than 30 % below a smooth
    continuum (25-pixel running median, then 15-pixel running mean) and
    together at least 4 sigma deep;
  - no junk pixel (a pixel with an extreme uncertainty) within 3000 km/s of
    Lya, N V, Si IV, C IV, C III] or Mg II.

Spectra that pass every cut except SNR >= 5 are the "S/N-relaxed" anchors. They
calibrate the cells with 3 <= SNR < 5.

Usage:
    python downstream/zoffset/build_population.py --spectra spectra.fits \\
        --dla-catalog dla.fits --out population.fits [--exclude-ids ids.txt] [--nproc 32]

Output FITS file:
  HDU POPULATION  one row per spectrum: TARGETID, Z, Z_RR, Z_QN, SNR, AI_CIV,
                  BI_CIV, ROW (row in the spectra file), EXCLUDED, ABS_ANY,
                  DLA_NEAR, JUNK_NEAR, ANCHOR, SNR_RELAXED, FOLD (0-4),
                  WEIGHT (redshift weight of the strict anchors),
                  SHIFT (4 shifts in km/s; the first one is 0)
  HDU JUNK        ROW (population row) and PIXEL of every junk pixel

Time: about 3 min with 32 processes for 581,890 spectra. Set OMP_NUM_THREADS=1.
"""

import argparse
from multiprocessing import Pool

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter, uniform_filter1d

import lib
from respect.downstream import C_KMS, JUNK_RATIO, neighbour_ratio, read_catalog, read_rows, read_wavelength

CATALOG_COLUMNS = ['TARGETID', 'Z', 'Z_RR', 'Z_QN', 'ZWARN', 'SNR', 'AI_CIV', 'BI_CIV']
# Lines for the absorber and junk-pixel cuts (vacuum wavelengths, Angstrom).
UV_LINES = {'Lya': 1215.67, 'NV': 1240.81, 'SiIV': 1397.61, 'CIV': 1549.06, 'CIII]': 1908.73, 'MgII': 2798.75}
ABSORBER_LINES = ('NV', 'SiIV', 'CIV', 'MgII')    # not Lya: the forest is there
ABSORBER_WINDOW_KMS = 5000.0
ABSORBER_DEPTH = 0.7                              # flux / continuum below this ...
ABSORBER_SIGMA = 4.0                              # ... over 3 pixels, together this many sigma
CONTINUUM_MEDIAN_PX, CONTINUUM_MEAN_PX = 25, 15
JUNK_WINDOW_KMS = 3000.0
DLA_WINDOW_KMS = 5000.0
CUTS = ('SNR', 'Redrock', 'QuasarNET', 'BAL', 'DLA', 'absorber', 'junk')
CHUNK = 2048

_G = {}                                           # per-process: spectra file and wavelength grid


def continuum(flux, valid):
    """25-pixel running median, then 15-pixel running mean of the flux; invalid pixels are interpolated first."""
    f = np.asarray(flux, np.float64).copy()
    idx = np.arange(f.shape[1])
    for b in range(len(f)):
        v = valid[b]
        if v.sum() < 2:
            f[b] = 0.0
            continue
        f[b, ~v] = np.interp(idx[~v], idx[v], f[b, v])
    f = median_filter(f, size=(1, CONTINUUM_MEDIAN_PX), mode='nearest')
    return uniform_filter1d(f, CONTINUUM_MEAN_PX, axis=1, mode='nearest')


def absorber_pixels(flux, err, cont):
    """(n, L) bool: centers of 3-pixel runs that are >= 30 % below the continuum and together >= 4 sigma deep."""
    valid = err > 0
    pos = cont > 0
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(pos, flux / np.where(pos, cont, 1.0), np.nan)
    low = valid & pos & (ratio < ABSORBER_DEPTH)
    run = uniform_filter1d(low.astype(np.float32), 3, axis=1, mode='constant') > 0.999
    num = 3.0 * uniform_filter1d(np.where(valid, cont - flux, 0.0), 3, axis=1, mode='constant')
    den = np.sqrt(np.clip(3.0 * uniform_filter1d(np.where(valid, err ** 2, 0.0), 3, axis=1, mode='constant'),
                          0.0, None))
    with np.errstate(divide='ignore', invalid='ignore'):
        sig = np.where(den > 0, num / den, 0.0)
    return run & (sig >= ABSORBER_SIGMA)


def pixel_window(wave, lam_obs, half_kms):
    """[lo, hi) pixel range within +/- half_kms of the observed wavelength lam_obs."""
    f = np.exp(half_kms / C_KMS)
    return int(np.searchsorted(wave, lam_obs / f)), int(np.searchsorted(wave, lam_obs * f))


def _init(spectra):
    _G['spectra'] = spectra
    _G['wave'] = read_wavelength(spectra)


def scan_chunk(args):
    """Junk pixels and narrow absorbers near the lines, for one chunk of the sample."""
    pos, rows, z = args
    wave = _G['wave']
    x = read_rows(_G['spectra'], rows)
    flux, err = x[:, 0].astype(np.float64), x[:, 1].astype(np.float64)
    junk = neighbour_ratio(err) > JUNK_RATIO
    flux[junk], err[junk] = 0.0, 0.0
    detected = absorber_pixels(flux, err, continuum(flux, err > 0))
    abs_any, junk_near = np.zeros(len(pos), bool), np.zeros(len(pos), bool)
    for b in range(len(pos)):
        for name in ABSORBER_LINES:
            lo, hi = pixel_window(wave, UV_LINES[name] * (1 + z[b]), ABSORBER_WINDOW_KMS)
            abs_any[b] |= detected[b, lo:hi].any()
        jp = np.flatnonzero(junk[b])
        for lam in UV_LINES.values():
            lo, hi = pixel_window(wave, lam * (1 + z[b]), JUNK_WINDOW_KMS)
            junk_near[b] |= ((jp >= lo) & (jp < hi)).any()
    jb, jpix = np.nonzero(junk)
    return pos, abs_any, junk_near, pos[jb], jpix


def dla_near(dla_catalog, targetid, z):
    """True where the DLA catalog has a confident DLA or sub-DLA within 5000 km/s of Z."""
    with fits.open(dla_catalog) as h:
        d = h[1].data
        kind = np.char.strip(np.asarray(d['ABSORBER_TYPE'], str))
        ok = np.isin(kind, ['DLA', 'SUBDLA']) & ((d['CNN_DLA_CONFIDENCE'] >= 0.5) | (d['GP_DLA_CONFIDENCE'] >= 0.9))
        d_tid, d_z = np.asarray(d['TARGETID'][ok], np.int64), np.asarray(d['Z_DLA'][ok], np.float64)
    order = np.argsort(targetid)
    i = np.clip(np.searchsorted(targetid[order], d_tid), 0, len(targetid) - 1)
    hit = targetid[order][i] == d_tid
    pos = order[i[hit]]
    near = np.abs(lib.velocity(d_z[hit], z[pos])) < DLA_WINDOW_KMS
    out = np.zeros(len(targetid), bool)
    out[pos[near]] = True
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--spectra', required=True, help='spectra FITS file; its catalog must hold ' +
                    ', '.join(CATALOG_COLUMNS))
    ap.add_argument('--dla-catalog', required=True, help='DLA catalog (TARGETID, Z_DLA, ABSORBER_TYPE, '
                    'CNN_DLA_CONFIDENCE, GP_DLA_CONFIDENCE)')
    ap.add_argument('--out', required=True, help='output population FITS file')
    ap.add_argument('--exclude-ids', default=None, help='optional text file of TARGETIDs that must not be '
                    'anchors and must not enter the training of the estimator')
    ap.add_argument('--nproc', type=int, default=4)
    args = ap.parse_args()

    cat = read_catalog(args.spectra, CATALOG_COLUMNS)
    rows = np.flatnonzero((cat['ZWARN'] == 0) & (cat['SNR'] >= 3) & (cat['Z'] >= 0))
    n = len(rows)
    pop = {k: cat[k][rows].astype(np.int64 if k == 'TARGETID' else np.float64)
           for k in CATALOG_COLUMNS if k != 'ZWARN'}
    pop['ROW'] = rows
    pop['EXCLUDED'] = np.isin(pop['TARGETID'], lib.read_ids(args.exclude_ids))
    print(f'sample: {n:,} spectra ({pop["EXCLUDED"].sum()} excluded from the anchors and the training)', flush=True)

    # One pass over the spectra: junk pixels and narrow absorbers.
    jobs = [(np.arange(s, min(s + CHUNK, n)), rows[s:s + CHUNK], pop['Z'][s:s + CHUNK]) for s in range(0, n, CHUNK)]
    pop['ABS_ANY'], pop['JUNK_NEAR'] = np.zeros(n, bool), np.zeros(n, bool)
    junk_row, junk_pix = [], []
    with Pool(args.nproc, initializer=_init, initargs=(args.spectra,)) as pool:
        for k, (pos, abs_any, junk_near, jr, jp) in enumerate(pool.imap_unordered(scan_chunk, jobs)):
            pop['ABS_ANY'][pos], pop['JUNK_NEAR'][pos] = abs_any, junk_near
            junk_row.append(jr)
            junk_pix.append(jp)
            if k % 20 == 0:
                print(f'  chunk {k + 1}/{len(jobs)}', flush=True)
    junk_row, junk_pix = np.concatenate(junk_row), np.concatenate(junk_pix)
    order = np.lexsort((junk_pix, junk_row))
    pop['DLA_NEAR'] = dla_near(args.dla_catalog, pop['TARGETID'], pop['Z'])

    # Anchor cuts, applied in the order of CUTS.
    cut = {'SNR': pop['SNR'] >= 5,
           'Redrock': np.abs(lib.velocity(pop['Z'], pop['Z_RR'])) < 1000,
           'QuasarNET': np.abs(lib.velocity(pop['Z'], pop['Z_QN'])) < 2000,
           'BAL': (pop['AI_CIV'] <= 0) & (pop['BI_CIV'] <= 0),
           'DLA': ~pop['DLA_NEAR'], 'absorber': ~pop['ABS_ANY'], 'junk': ~pop['JUNK_NEAR']}
    all_but_snr = np.logical_and.reduce([cut[k] for k in CUTS if k != 'SNR'])
    pop['ANCHOR'] = all_but_snr & cut['SNR'] & ~pop['EXCLUDED']
    pop['SNR_RELAXED'] = all_but_snr & ~cut['SNR'] & ~pop['EXCLUDED']
    pop['FOLD'] = lib.fold_of(pop['TARGETID'])
    pop['WEIGHT'] = lib.redshift_weights(pop['Z'], pop['ANCHOR'])

    # Random shifts: column 0 is the catalog redshift.
    rng = np.random.default_rng(lib.SEED)
    pop['SHIFT'] = np.zeros((n, lib.N_SHIFTS))
    pop['SHIFT'][:, 1:] = lib.draw_shifts(rng, (n, lib.N_SHIFTS - 1))

    lib.write_population(args.out, pop, junk_row[order], junk_pix[order])
    keep = np.ones(n, bool)
    for k in CUTS:
        keep &= cut[k]
        print(f'  after the {k} cut: {keep.sum():,}')
    print(f'strict anchors: {pop["ANCHOR"].sum():,}; S/N-relaxed anchors: {pop["SNR_RELAXED"].sum():,}; '
          f'junk pixels: {len(junk_row):,}')
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
