#!/usr/bin/env python
"""Selection of Type II quasar candidates from the emission-line fits.

An object passes if it meets three criteria:

  1. Evidence for an AGN: any of a detected [Ne V] 3426 line; [O III] 5008 with
     FWHM > 400 km/s; log([O III]/H-beta) > 0.3; the [N II] or [S II]
     diagnostic-diagram test (see :func:`select`); log([Ne III]/[O II]) > -0.4.
  2. Luminosity: L([O III]) > 10^8.3 L_sun if [O III] is detected (Planck 2018
     cosmology). An object without detected [O III] passes this criterion.
  3. No broad permitted line: no significant component broader than 2000 km/s
     in H-beta, H-alpha or C III], or broader than 3000 km/s in Mg II if
     H-beta is in the spectrum (2000 km/s if it is not).

A line is detected if it lowers the BIC by more than 10.

Usage:
    python downstream/typeii/select_typeii.py --linefit linefit.fits --out selection.fits

Input: the table of ``fit_line_catalog.py``.
Output: a FITS table with one row per fitted object: TARGETID, Z, SNR, PASS, the
three criteria (AGN, LUM, BROAD; PASS = AGN and LUM and not BROAD), one column
for each test inside a criterion, and the line ratios and the [O III]
luminosity. The script prints the number of objects after each criterion and
the number of seeds that pass.

Time: about 1 minute (it reads about 100 columns of the line-fit table).
"""

import argparse
import os

import astropy.units as u
import numpy as np
from astropy.cosmology import Planck18 as cosmo
from astropy.io import fits

LSUN = 3.828e33                     # erg/s

CONFIG = {
    'dbic_detect': 10.0,            # a line is detected if DBIC_DET > this
    # a broad component counts if all of these hold
    'dbic_broad': 30.0,             # the 2-Gaussian model is better than the 1-Gaussian model by this
    'broad_flux_snr': 3.0,          # flux / error of the wide Gaussian
    # width limits, km/s
    'fwhm_hb': 2000.0,              # H-beta and H-alpha
    'fwhm_mgii_with_hb': 3000.0,    # Mg II if H-beta is in the spectrum
    'fwhm_mgii_no_hb': 2000.0,      # Mg II if H-beta is not in the spectrum
    'fwhm_ciii': 2000.0,
    'mgii_doublet_kms': 768.0,      # a Mg II width below the doublet separation is not used
    # evidence for an AGN
    'oiii_fwhm_agn': 400.0,
    'log_o3hb_min': 0.3,
    'log_ne3o2_min': -0.4,
    # luminosity
    'log_loiii_lsun_min': 8.3,
}

KEYS = ('HB', 'HA', 'MGII', 'CIII', 'OIII', 'NEV', 'OII', 'NEIII', 'NII', 'SII6718', 'SII6732')
FIT_COLUMNS = ('DBIC_DET', 'DBIC_BROAD', '1G_FWHM', '1G_FLUX', '1G_FLUXERR',
               '2G_FWHM_B', '2G_FLUX_N', '2G_FLUX_B', '2G_FLUXERR_B')


def read_linefit(path):
    """The columns that the selection needs, for the fitted rows of a line-fit table."""
    names = ['TARGETID', 'Z', 'SNR'] + [f'{k}_{c}' for k in KEYS for c in FIT_COLUMNS]
    with fits.open(path, memmap=True) as h:
        d = h[1].data
        fitted = np.asarray(d['FITTED'], dtype=bool)
        T = {}
        for n in names:
            col = np.asarray(d[n])[fitted]
            T[n] = col.astype(col.dtype.newbyteorder('='))
    return T


def kewley_n2(x):
    """Maximum-starburst line of the [N II] diagram: log([O III]/H-beta) at x = log([N II]/H-alpha)."""
    return 0.61 / (x - 0.47) + 1.19


def kewley_s2(x):
    """Maximum-starburst line of the [S II] diagram: log([O III]/H-beta) at x = log([S II]/H-alpha)."""
    return 0.72 / (x - 0.32) + 1.30


def select(T, cfg=CONFIG):
    """Apply the three criteria.

    Args:
        T: dict of arrays, one entry per column of :func:`read_linefit`.
        cfg: the thresholds.

    Returns:
        dict of arrays: bool ``PASS``, ``AGN``, ``LUM``, ``BROAD``, one bool
        for each test (``AGN_*``, ``LUM_*``, ``BROAD_*``,
        ``MGII_WIDTH_UNKNOWN``), and float ``LOG_O3HB``, ``LOG_NE3O2``,
        ``LOG_N2HA``, ``LOG_S2HA``, ``LOG_LOIII_LSUN``.
    """
    def det(k):
        v = T[f'{k}_DBIC_DET']
        return np.isfinite(v) & (v > cfg['dbic_detect'])

    def narrow_flux(k):
        """Flux of the narrow Gaussian if the line needs two Gaussians, else of the single Gaussian."""
        two = T[f'{k}_DBIC_BROAD'] > cfg['dbic_broad']
        return np.where(two, T[f'{k}_2G_FLUX_N'], T[f'{k}_1G_FLUX'])

    def wide_component(k, fwhm_min):
        """A detected line with a significant Gaussian wider than ``fwhm_min``: the
        broad Gaussian of the 2-Gaussian model, or the single Gaussian."""
        two = ((T[f'{k}_DBIC_BROAD'] > cfg['dbic_broad'])
               & (T[f'{k}_2G_FWHM_B'] > fwhm_min)
               & (T[f'{k}_2G_FLUX_B'] / T[f'{k}_2G_FLUXERR_B'] > cfg['broad_flux_snr']))
        one = ((T[f'{k}_1G_FWHM'] > fwhm_min)
               & (T[f'{k}_1G_FLUX'] / T[f'{k}_1G_FLUXERR'] > cfg['broad_flux_snr']))
        return det(k) & (two | one)

    out = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        # ---- 1. evidence for an AGN ------------------------------------
        o3, hb = narrow_flux('OIII'), narrow_flux('HB')
        ne3, o2 = narrow_flux('NEIII'), narrow_flux('OII')
        n2, ha = narrow_flux('NII'), narrow_flux('HA')
        s2 = narrow_flux('SII6718') + narrow_flux('SII6732')
        log_o3hb = np.log10(o3 / hb)
        log_ne3o2 = np.log10(ne3 / o2)
        log_n2ha = np.log10(n2 / ha)
        log_s2ha = np.log10(s2 / ha)

        out['AGN_NEV'] = det('NEV')
        out['AGN_OIII_WIDE'] = det('OIII') & (T['OIII_1G_FWHM'] > cfg['oiii_fwhm_agn'])
        out['AGN_O3HB'] = det('OIII') & det('HB') & (log_o3hb > cfg['log_o3hb_min'])
        # Note the operator precedence in the [N II] branch: "&" binds before
        # "|". The branch is true if ([N II] is detected and log([N II]/H-alpha)
        # > 0.47) or if the object is above the maximum-starburst line. The
        # second test does not need a detected [N II] line.
        out['AGN_BPT'] = (det('OIII') & det('HB') & det('HA')
                          & ((det('NII') & (log_n2ha > 0.47) | (log_o3hb > kewley_n2(log_n2ha)))
                             | (det('SII6718') & det('SII6732')
                                & ((log_s2ha > 0.32) | (log_o3hb > kewley_s2(log_s2ha))))))
        out['AGN_NE3O2'] = det('NEIII') & det('OII') & (log_ne3o2 > cfg['log_ne3o2_min'])
        agn = (out['AGN_NEV'] | out['AGN_OIII_WIDE'] | out['AGN_O3HB'] | out['AGN_BPT']
               | out['AGN_NE3O2'])

        # ---- 2. luminosity ---------------------------------------------
        dl = cosmo.luminosity_distance(np.clip(T['Z'], 1e-3, None)).to(u.cm).value
        log_l = np.log10(4 * np.pi * dl ** 2 * o3 * 1e-17 / LSUN)
        out['LUM_OK'] = det('OIII') & (log_l > cfg['log_loiii_lsun_min'])
        out['LUM_UNMEASURED'] = ~det('OIII')
        lum = out['LUM_OK'] | out['LUM_UNMEASURED']

        # ---- 3. broad permitted lines ----------------------------------
        hb_in = np.isfinite(T['HB_DBIC_DET'])            # H-beta is in the spectrum
        out['BROAD_HB'] = wide_component('HB', cfg['fwhm_hb'])
        out['BROAD_HA'] = wide_component('HA', cfg['fwhm_hb'])
        mg_unknown = det('MGII') & (T['MGII_1G_FWHM'] < cfg['mgii_doublet_kms'])
        out['BROAD_MGII'] = (((hb_in & wide_component('MGII', cfg['fwhm_mgii_with_hb']))
                              | (~hb_in & wide_component('MGII', cfg['fwhm_mgii_no_hb'])))
                             & ~mg_unknown)
        out['BROAD_CIII'] = wide_component('CIII', cfg['fwhm_ciii'])
        out['MGII_WIDTH_UNKNOWN'] = mg_unknown
        broad = out['BROAD_HB'] | out['BROAD_HA'] | out['BROAD_MGII'] | out['BROAD_CIII']

    out.update(AGN=agn, LUM=lum, BROAD=broad, PASS=agn & lum & ~broad,
               LOG_O3HB=log_o3hb, LOG_NE3O2=log_ne3o2, LOG_N2HA=log_n2ha, LOG_S2HA=log_s2ha,
               LOG_LOIII_LSUN=np.where(det('OIII'), log_l, np.nan))
    return out


def read_seeds(path):
    """TARGETIDs of a seed list (CSV with the columns TARGETID, Z)."""
    return np.loadtxt(path, delimiter=',', skiprows=1, usecols=0, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--linefit', required=True, help='table of fit_line_catalog.py')
    ap.add_argument('--out', required=True, help='output FITS table')
    ap.add_argument('--seeds', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    'seeds.csv'), help='CSV list of the seeds')
    args = ap.parse_args()

    T = read_linefit(args.linefit)
    S = select(T)
    is_seed = np.isin(T['TARGETID'], read_seeds(args.seeds))
    print(f"{'objects with line fits':45s} {len(is_seed):>9,}   seeds {int(is_seed.sum())}")
    for name, m in (('1. evidence for an AGN', S['AGN']),
                    ('2. and luminosity', S['AGN'] & S['LUM']),
                    ('3. and no broad permitted line', S['PASS'])):
        print(f'{name:45s} {int(m.sum()):>9,}   seeds {int(m[is_seed].sum())}')

    cols = [fits.Column('TARGETID', 'K', array=T['TARGETID']),
            fits.Column('Z', 'E', array=T['Z']), fits.Column('SNR', 'E', array=T['SNR'])]
    first = ['PASS', 'AGN', 'LUM', 'BROAD']
    for name in first + [n for n in S if n not in first]:
        cols.append(fits.Column(name, 'L' if S[name].dtype == bool else 'E', array=S[name]))
    hdu = fits.BinTableHDU.from_columns(cols, name='SELECTION')
    for k, v in CONFIG.items():
        hdu.header[f'HIERARCH {k}'] = v
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    hdu.writeto(args.out, overwrite=True)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
