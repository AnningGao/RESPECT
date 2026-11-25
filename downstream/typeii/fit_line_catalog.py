#!/usr/bin/env python
"""Emission-line fits of the low-redshift spectra of a spectra file.

Each line window is fitted with a linear continuum plus 0, 1 or 2 Gaussians per
emission component, and the models are compared with the BIC (see
``linefit.py``). The 1-Gaussian and the 2-Gaussian parameters of every component
are stored, whichever model the BIC prefers, together with the BIC differences
that say if the line is detected and if it needs a broad component.

Usage:
    OMP_NUM_THREADS=1 python downstream/typeii/fit_line_catalog.py \\
        --spectra spectra_linear.fits --out linefit.fits --nprocs 48

Input: a spectra file (HDU 1 catalog with TARGETID, Z, SNR; HDU 2 wavelength;
HDU 3 flux; HDU 4 ivar). The fits of the paper used the spectra on their
original linear wavelength grid (3600-9824 A, step 0.8 A).

Output: a FITS table with one row per spectrum of the spectra file, in the same
order. Spectra at z >= ``--zmax`` are not fitted (FITTED = False, NaN in every
fit column). Columns (W = window, C = component; see WINDOWS and COMP_KEY):

    TARGETID, Z, SNR    from the catalog
    FITTED              the spectrum was fitted
    NWIN_FIT            number of fitted windows
    W_STATUS            0 fitted, 1 line outside the wavelength grid, 2 too few
                        valid pixels, 3 valid pixels on one side only, 4 no fit
    W_NPIX              valid pixels in the window
    W_BEST              index of the configuration with the lowest BIC
    W_BIC               BIC of every configuration (Gaussian counts of the
                        components, in the order of itertools.product)
    C_NG_BEST           Gaussians of the component in the best configuration
    C_DBIC_DET          BIC(best model without the component)
                        - BIC(best model with it); > 10 = detected
    C_DBIC_BROAD        BIC(best model with 1 Gaussian) - BIC(best with 2)
    C_1G_*              1-Gaussian model: FWHM, AMP, SIG, FLUX, FLUXERR, DV, CONT
    C_2G_*_N, C_2G_*_B  2-Gaussian model: the same for the narrow and the broad
                        Gaussian; C_2G_DV, C_2G_CONT

FWHM, SIG and DV are in km/s; fluxes are in 1e-17 erg/s/cm2 (AMP and CONT per A).
For a doublet with a fixed ratio the values are those of the strong line.

Time: 0.1 to 0.25 s per spectrum and core (about 25 min on 48 cores for
431,491 spectra). Memory: 4 bytes x 364 values for each row of the spectra file.
"""

import argparse
import multiprocessing as mp
import os
from itertools import product

import numpy as np
from astropy.io import fits

import linefit as lf
from respect.downstream import read_catalog, read_wavelength

C_KMS = 299792.458
GRID_LO, GRID_HI = 3600.0, 9824.0   # wavelength range of the spectra, A
GRID_PAD = 40.0                     # a target line must be this far inside the grid, A
SQRT_2PI = float(np.sqrt(2.0 * np.pi))

# Fit the spectra below the redshift at which C IV enters the grid.
DEFAULT_ZMAX = (GRID_LO + GRID_PAD) / 1549.48 - 1.0

# Vacuum wavelengths, A.
LINES = (
    ('C III]', 1908.73), ('Mg II', 2798.75), ('[Ne V] 3346', 3346.79), ('[Ne V] 3426', 3426.85),
    ('[O II] 3728', 3728.48), ('[Ne III] 3869', 3869.86), ('He II 4687', 4686.99),
    ('H-beta', 4862.68), ('[O III] 4960', 4960.30), ('[O III] 5008', 5008.24),
    ('[O I] 6302', 6302.05), ('[O I] 6366', 6365.54), ('[N II] 6549', 6549.86),
    ('H-alpha', 6564.61), ('[N II] 6585', 6585.27), ('[S II] 6718', 6718.29),
    ('[S II] 6732', 6732.68),
)
REST_OF = dict(LINES)

# One fit per window: (column prefix, target line).
WINDOWS = (
    ('NEV', '[Ne V] 3426'), ('OII', '[O II] 3728'), ('NEIII', '[Ne III] 3869'),
    ('HB', 'H-beta'), ('OIII', '[O III] 5008'), ('OI', '[O I] 6302'), ('HA', 'H-alpha'),
    ('SII', '[S II] 6718'), ('MGII', 'Mg II'), ('CIII', 'C III]'), ('HEII4687', 'He II 4687'),
)

# Column prefix of each component.
COMP_KEY = {
    '[Ne V] 3426': 'NEV', '[O II] 3728': 'OII', '[Ne III] 3869': 'NEIII', 'H-beta': 'HB',
    '[O III] 5008': 'OIII', '[O I] 6302': 'OI', 'H-alpha': 'HA', '[N II] 6585': 'NII',
    '[S II] 6718': 'SII6718', '[S II] 6732': 'SII6732', 'Mg II': 'MGII', 'C III]': 'CIII',
    'He II 4687': 'HEII4687',
}

OUT_OF_BAND = 1                     # window status; the other values are in linefit.py
FLUX_UNIT = '1e-17 erg/s/cm2'


def build_schema():
    """The components and the configurations of every window (they do not depend on redshift)."""
    out = []
    for key, target in WINDOWS:
        comps = lf.components_in_window((target, REST_OF[target]), LINES)
        configs = list(product(range(lf.MAX_GAUSS + 1), repeat=len(comps)))
        out.append({'key': key, 'rest': REST_OF[target], 'comps': comps,
                    'cfg_index': {c: i for i, c in enumerate(configs)}})
    return out


def build_columns(schema):
    """(name, size, unit) of every fit column, in the order of the output table."""
    cols = []
    for w in schema:
        k = w['key']
        cols += [(f'{k}_STATUS', 1, ''), (f'{k}_NPIX', 1, ''), (f'{k}_BEST', 1, ''),
                 (f'{k}_BIC', len(w['cfg_index']), '')]
    for w in schema:
        for c in w['comps']:
            ck = COMP_KEY[c.name]
            cols += [(f'{ck}_NG_BEST', 1, ''), (f'{ck}_DBIC_DET', 1, ''), (f'{ck}_DBIC_BROAD', 1, '')]
            for tag, parts in (('1G', ('',)), ('2G', ('_N', '_B'))):
                for g in parts:
                    cols += [(f'{ck}_{tag}_FWHM{g}', 1, 'km/s'), (f'{ck}_{tag}_AMP{g}', 1, FLUX_UNIT + '/A'),
                             (f'{ck}_{tag}_SIG{g}', 1, 'km/s'), (f'{ck}_{tag}_FLUX{g}', 1, FLUX_UNIT),
                             (f'{ck}_{tag}_FLUXERR{g}', 1, FLUX_UNIT)]
                cols += [(f'{ck}_{tag}_DV', 1, 'km/s'), (f'{ck}_{tag}_CONT', 1, FLUX_UNIT + '/A')]
    return cols


SCHEMA = build_schema()
COLS = build_columns(SCHEMA)
OFFSET = dict(zip([c[0] for c in COLS], np.cumsum([0] + [c[1] for c in COLS])))
NFLOAT = sum(c[1] for c in COLS)


def _flux_and_err(amp, sigma, lam_obs, cov, i_amp, i_sig):
    """Flux of a Gaussian and its 1-sigma error.

    A Gaussian of peak ``amp`` and width ``sigma`` (km/s) at the observed
    wavelength ``lam_obs`` has the flux amp * sqrt(2 pi) * sigma * lam_obs / c.
    The error comes from the covariance ``cov`` of the fit parameters.
    """
    scale = SQRT_2PI * lam_obs / C_KMS
    flux = amp * sigma * scale
    err = np.nan
    if cov is not None and i_amp < cov.shape[0] and i_sig < cov.shape[0]:
        var = (scale ** 2) * (sigma * sigma * cov[i_amp, i_amp] + amp * amp * cov[i_sig, i_sig]
                              + 2.0 * amp * sigma * cov[i_amp, i_sig])
        if np.isfinite(var) and var > 0:
            err = float(np.sqrt(var))
    return float(flux), err


def _param_slots(config, comp_index):
    """(index of dv, [(index of amp, index of sigma), ...]) of one component in ``theta``."""
    p = 2
    for i, k in enumerate(config):
        if k == 0:
            continue
        if i == comp_index:
            return p, [(p + 1 + 2 * j, p + 2 + 2 * j) for j in range(k)]
        p += 1 + 2 * k
    return None, []


def fit_object(z, flux, ivar, wave, out):
    """Fit every window of one spectrum and write the results into ``out``.

    Args:
        z: redshift of the spectrum.
        flux, ivar, wave: (L,) float64 arrays.
        out: (NFLOAT,) array, filled with NaN; the value of column ``name``
            goes to ``out[OFFSET[name]]``.

    Returns:
        The number of fitted windows.
    """
    n_fit = 0
    for w in SCHEMA:
        k = w['key']
        out[OFFSET[f'{k}_STATUS']] = OUT_OF_BAND
        obs = w['rest'] * (1.0 + z)
        if not (GRID_LO + GRID_PAD <= obs <= GRID_HI - GRID_PAD):
            continue

        vel = C_KMS * (wave / obs - 1.0)
        fit = lf.fit_window(vel, flux, ivar, w['comps'])
        out[OFFSET[f'{k}_STATUS']] = fit['status']
        out[OFFSET[f'{k}_NPIX']] = fit['n_pix']
        if fit['status'] != lf.OK:
            continue

        n_fit += 1
        results = fit['results']                      # in order of increasing BIC
        o = OFFSET[f'{k}_BIC']
        for r in results:
            out[o + w['cfg_index'][r['config']]] = r['bic']
        out[OFFSET[f'{k}_BEST']] = w['cfg_index'][results[0]['config']]

        # the lowest-BIC result for each (component, number of Gaussians)
        best_for = {}
        for r in results:
            for i, ki in enumerate(r['config']):
                best_for.setdefault((i, ki), r)

        for ci, comp in enumerate(w['comps']):
            ck = COMP_KEY[comp.name]
            out[OFFSET[f'{ck}_NG_BEST']] = results[0]['config'][ci]
            b0, b1, b2 = (best_for.get((ci, g)) for g in (0, 1, 2))
            with_line = min([b['bic'] for b in (b1, b2) if b is not None], default=np.nan)
            if b0 is not None and np.isfinite(with_line):
                out[OFFSET[f'{ck}_DBIC_DET']] = b0['bic'] - with_line
            if b1 is not None and b2 is not None:
                out[OFFSET[f'{ck}_DBIC_BROAD']] = b1['bic'] - b2['bic']

            for tag, res in (('1G', b1), ('2G', b2)):
                if res is None:
                    continue
                dv_slot, g_slots = _param_slots(res['config'], ci)
                th, cov = res['theta'], res['cov']
                dv = float(th[dv_slot])
                lam_c = obs * (1.0 + (comp.offset + dv) / C_KMS)
                out[OFFSET[f'{ck}_{tag}_DV']] = dv
                out[OFFSET[f'{ck}_{tag}_CONT']] = float(th[0] + th[1] * (comp.offset + dv) / 1000.0)
                gs = sorted(g_slots, key=lambda s: th[s[1]])          # the narrow Gaussian first
                for g, (ia, isg) in zip(('',) if tag == '1G' else ('_N', '_B'), gs):
                    amp, sig = float(th[ia]), float(th[isg])
                    fl, er = _flux_and_err(amp, sig, lam_c, cov, ia, isg)
                    out[OFFSET[f'{ck}_{tag}_FWHM{g}']] = 2.35482004 * sig
                    out[OFFSET[f'{ck}_{tag}_AMP{g}']] = amp
                    out[OFFSET[f'{ck}_{tag}_SIG{g}']] = sig
                    out[OFFSET[f'{ck}_{tag}_FLUX{g}']] = fl
                    out[OFFSET[f'{ck}_{tag}_FLUXERR{g}']] = er
    return n_fit


_G = {}


def _init_worker(spectra, rows, zs):
    h = fits.open(spectra, memmap=True)
    _G.update(h=h, flux=h[3].data, ivar=h[4].data,
              wave=np.asarray(h[2].data, dtype=np.float64), rows=rows, zs=zs)


def _fit_range(bounds):
    i0, i1 = bounds
    r = _G['rows'][i0:i1]
    fl = np.asarray(_G['flux'][r], dtype=np.float64)
    iv = np.asarray(_G['ivar'][r], dtype=np.float64)
    block = np.full((i1 - i0, NFLOAT), np.nan, dtype=np.float32)
    nwin = np.zeros(i1 - i0, dtype=np.int16)
    for j in range(i1 - i0):
        buf = np.full(NFLOAT, np.nan)
        nwin[j] = fit_object(float(_G['zs'][i0 + j]), fl[j], iv[j], _G['wave'], buf)
        block[j] = buf
    return i0, i1, block, nwin


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--spectra', required=True, help='spectra FITS file')
    ap.add_argument('--out', required=True, help='output FITS table')
    ap.add_argument('--zmax', type=float, default=DEFAULT_ZMAX,
                    help='fit the spectra below this redshift (default: %(default).4f)')
    ap.add_argument('--nprocs', type=int, default=os.cpu_count())
    ap.add_argument('--chunk', type=int, default=2000, help='spectra per task of a worker')
    ap.add_argument('--limit', type=int, default=None,
                    help='fit only the first LIMIT low-redshift spectra (dry run)')
    args = ap.parse_args()

    cat = read_catalog(args.spectra, ['TARGETID', 'Z', 'SNR'])
    z = cat['Z'].astype(np.float64)
    wave = read_wavelength(args.spectra)
    rows = np.flatnonzero(z < args.zmax)[:args.limit]
    print(f'{len(z):,} spectra, {len(wave)} pixels ({wave.min():.1f}-{wave.max():.1f} A); '
          f'fitting {len(rows):,} at z < {args.zmax:.4f} with {args.nprocs} processes', flush=True)

    data = np.full((len(z), NFLOAT), np.nan, dtype=np.float32)
    nwin = np.zeros(len(z), dtype=np.int16)
    fitted = np.zeros(len(z), dtype=bool)
    fitted[rows] = True
    bounds = [(s, min(s + args.chunk, len(rows))) for s in range(0, len(rows), args.chunk)]
    done = 0
    with mp.get_context('fork').Pool(args.nprocs, initializer=_init_worker,
                                     initargs=(args.spectra, rows, z[rows])) as pool:
        for i0, i1, block, nw in pool.imap_unordered(_fit_range, bounds):
            data[rows[i0:i1]] = block
            nwin[rows[i0:i1]] = nw
            done += i1 - i0
            print(f'  {done:,} / {len(rows):,}', flush=True)

    cols = [fits.Column('TARGETID', 'K', array=cat['TARGETID']),
            fits.Column('Z', 'E', array=z.astype(np.float32)),
            fits.Column('SNR', 'E', array=cat['SNR']),
            fits.Column('FITTED', 'L', array=fitted),
            fits.Column('NWIN_FIT', 'I', array=nwin)]
    for name, size, unit in COLS:
        o = OFFSET[name]
        cols.append(fits.Column(name, 'E' if size == 1 else f'{size}E', unit=unit or None,
                                array=data[:, o] if size == 1 else data[:, o:o + size]))
    hdu = fits.BinTableHDU.from_columns(cols, name='LINEFIT')
    hdu.header['ZMAX'] = (args.zmax, 'spectra below this redshift were fitted')
    hdu.header['NFIT'] = (len(rows), 'number of fitted spectra')
    for strong, weak, ratio in lf.TIED_MULTIPLETS:
        hdu.header.add_comment(f'{weak} = {strong} / {ratio:.2f}')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    hdu.writeto(args.out, overwrite=True)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
