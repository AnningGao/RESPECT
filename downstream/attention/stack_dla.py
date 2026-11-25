#!/usr/bin/env python
"""CLS attention and mean spectrum stacked in the rest frame of DLAs.

A damped Lyman-alpha system (DLA) is an absorber in front of a quasar, at a
redshift that the model is never told. The tokens sit on a fixed observed
wavelength grid, so the attention of a spectrum can be expressed in the rest
frame of its absorber: divide the observed wavelength of each token by
(1 + z_DLA). The script stacks, in that frame,

- the attention rollout from the CLS token to the spectral tokens;
- the same attention at control redshifts (see :func:`control_redshifts`),
  which shows what the broad emission lines of the quasars alone give;
- the mean normalized spectrum of the quasars.

A quasar with several DLAs enters once per DLA.

Usage:
    python downstream/attention/stack_dla.py --checkpoint respect_weights.pt \\
        --config config.yaml --spectra spectra.fits --dla-catalog dla_catalog.fits \\
        --out attention_dla.npz

Output (.npz):

    edges, centres             grid of the attention stack, Angstrom (DLA rest frame)
    attention, attention_count mean CLS attention (1 = uniform) and token entries per bin
    control, control_count     the same at the control redshifts
    flux_edges, flux_centres   grid of the mean spectrum
    flux, flux_count           mean normalized flux and pixels per bin
    dla_row, dla_targetid, dla_z, dla_z_qso, dla_z_control, dla_nhi, dla_confidence
                               the selected DLAs (row = row of the quasar in the spectra file)

Time: about 1 minute on one A100 GPU for 30,000 quasars.
"""

import argparse

import numpy as np
import torch
from astropy.io import fits

from respect.downstream import (
    load_model, read_catalog, read_rows, read_wavelength, token_rest_wavelength,
)
from rollout import add_to_bins, cls_attention, log_grid, rollout_of_spectra

LYA = 1215.67
OBS_RANGE = (3600.0, 9824.0)       # observed wavelength range of the spectra, Angstrom
NHI_MIN = 20.3                     # log10 of the H I column density
CONFIDENCE_MIN = 0.9
SEED = 0
BATCH = 64                         # quasars per forward pass

LAM_LO, LAM_HI = 950.0, 3100.0     # stacks cover this range of the DLA rest frame
ATT_DEX = 1.5e-3                   # bin of the attention stack, about one token
MIN_TOKENS = 200                   # attention bins with fewer token entries are NaN
FLUX_DEX = 2.5e-4                  # bin of the mean spectrum
NORM_WINDOWS = ((1300.0, 1383.0), (1408.0, 1500.0))   # quasar rest frame, Angstrom
MIN_NORM_PIXELS = 50
CLIP = (-2.0, 5.0)                 # normalized flux outside this range is left out


def select_dlas(dla_catalog, cat_targetid, cat_z):
    """DLAs of the catalogue with a quasar in the spectra file.

    Cuts: ABSORBER_TYPE == 'DLA', NHI >= 20.3, max(CNN, GP confidence) > 0.9,
    Lyman-alpha of the absorber inside the observed range, z_DLA < z_QSO.
    The quasar redshift is the one of the spectra file.

    Returns:
        dict of arrays, one entry per DLA, in the order of the catalogue.
    """
    with fits.open(dla_catalog) as h:
        d = h[1].data
        kind = np.char.strip(np.asarray(d['ABSORBER_TYPE']).astype(str))
        tid = np.asarray(d['TARGETID']).astype(np.int64)
        z_dla = np.asarray(d['Z_DLA'], dtype=float)
        nhi = np.asarray(d['NHI'], dtype=float)
        conf = np.maximum(np.asarray(d['CNN_DLA_CONFIDENCE'], dtype=float),
                          np.asarray(d['GP_DLA_CONFIDENCE'], dtype=float))
    keep = (kind == 'DLA') & (nhi >= NHI_MIN) & (conf > CONFIDENCE_MIN)
    print(f'DLA catalogue: {len(tid):,} absorbers, {keep.sum():,} DLAs with '
          f'NHI >= {NHI_MIN} and confidence > {CONFIDENCE_MIN}')

    order = np.argsort(cat_targetid)
    pos = np.searchsorted(cat_targetid[order], tid[keep]).clip(0, len(order) - 1)
    row = order[pos]
    found = cat_targetid[row] == tid[keep]
    sel = {'row': row[found], 'targetid': tid[keep][found], 'z': z_dla[keep][found],
           'nhi': nhi[keep][found], 'confidence': conf[keep][found]}
    sel['z_qso'] = cat_z[sel['row']]
    lya = LYA * (1.0 + sel['z'])
    inband = (lya > OBS_RANGE[0]) & (lya < OBS_RANGE[1]) & (sel['z'] < sel['z_qso'])
    return {k: v[inband] for k, v in sel.items()}


def control_redshifts(z_dla, z_qso, rng):
    """Control redshift of each DLA: its association with the spectrum is destroyed.

    The broad emission lines of the quasar are in every spectrum. A quasar
    feature at rest wavelength lam lands in the DLA frame at lam / rho, with
    rho = (1 + z_DLA) / (1 + z_QSO), so the distribution of rho sets how the
    quasar lines smear across the stack. Each entry therefore keeps its own
    z_QSO and takes the rho of a random other entry. The donor is drawn from
    the entries on the same side of the median rho. A draw is accepted when
    the control redshift obeys the cuts of the real one (0 < z < z_QSO,
    Lyman-alpha inside the observed range) and differs from the real one;
    else it is drawn again, up to 40 times.

    Returns:
        (n,) control redshifts; NaN where no draw was accepted.
    """
    rho = (1.0 + z_dla) / (1.0 + z_qso)
    half = (rho >= np.median(rho)).astype(int)
    pool = {g: rho[half == g] for g in (0, 1)}
    out = np.full(len(rho), np.nan)
    for _ in range(40):
        todo = np.flatnonzero(~np.isfinite(out))
        if todo.size == 0:
            break
        cand = np.empty(todo.size)
        for g in (0, 1):
            sub = half[todo] == g
            if sub.any():
                cand[sub] = rng.choice(pool[g], size=int(sub.sum()))
        cand = cand * (1.0 + z_qso[todo]) - 1.0
        lya = LYA * (1.0 + cand)
        good = ((cand < z_qso[todo]) & (cand > 0)
                & (lya > OBS_RANGE[0]) & (lya < OBS_RANGE[1])
                & (np.abs(cand - z_dla[todo]) > 1e-6))
        out[todo[good]] = cand[good]
    return out


def normalized_flux(spectrum, wave, z_qso):
    """Flux of one spectrum (2, L) divided by its median in the continuum windows.

    The windows are in the rest frame of the quasar. Returns the flux and the
    mask of the pixels to stack (valid, and inside the clipping range), or
    None when the windows hold too few valid pixels or the median is not
    positive.
    """
    flux, valid = spectrum[0].astype(float), spectrum[1] > 0
    rest = wave / (1.0 + z_qso)
    window = np.zeros(len(wave), dtype=bool)
    for lo, hi in NORM_WINDOWS:
        window |= (rest > lo) & (rest < hi)
    window &= valid
    if window.sum() <= MIN_NORM_PIXELS:
        return None
    norm = np.median(flux[window])
    if not norm > 0:
        return None
    flux = flux / norm
    return flux, valid & (flux > CLIP[0]) & (flux < CLIP[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', required=True, help='YAML config of the model')
    ap.add_argument('--spectra', required=True, help='spectra FITS file (see README.md)')
    ap.add_argument('--dla-catalog', required=True, help='DLA catalogue (FITS table in HDU 1)')
    ap.add_argument('--out', required=True, help='output .npz file')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    cat = read_catalog(args.spectra, ['TARGETID', 'Z'])
    cat_z = cat['Z'].astype(float)
    sel = select_dlas(args.dla_catalog, cat['TARGETID'].astype(np.int64), cat_z)
    sel['z_control'] = control_redshifts(sel['z'], sel['z_qso'], np.random.default_rng(SEED))
    hosts, host_of = np.unique(sel['row'], return_inverse=True)
    entries = [[] for _ in hosts]              # the DLAs of each quasar
    for i, h in enumerate(host_of):
        entries[h].append(i)
    print(f'{len(host_of):,} DLAs in {len(hosts):,} quasars with Lyman-alpha in the observed '
          f'range and z_DLA < z_QSO; {np.isfinite(sel["z_control"]).sum():,} have a control redshift')

    model = load_model(args.checkpoint, args.config, args.device, projection_head=False)
    # Observed wavelength of the central pixel of each token (the same for every spectrum).
    lam_token = token_rest_wavelength(model, torch.zeros(1, device=args.device))[0]
    lam_token = lam_token.double().cpu().numpy()
    wave = read_wavelength(args.spectra)

    edges, centres = log_grid(LAM_LO, LAM_HI, ATT_DEX)
    flux_edges, flux_centres = log_grid(LAM_LO, LAM_HI, FLUX_DEX)
    att_sum, att_cnt, ctl_sum, ctl_cnt = np.zeros((4, len(centres)))
    flux_sum, flux_cnt = np.zeros((2, len(flux_centres)))
    n_no_norm = 0
    for s in range(0, len(hosts), BATCH):
        rows = hosts[s:s + BATCH]
        spectra = read_rows(args.spectra, rows)
        x = torch.from_numpy(spectra).to(args.device)
        zq = torch.from_numpy(cat_z[rows].astype(np.float32)).to(args.device)
        cls = cls_attention(*rollout_of_spectra(model, x, zq)).cpu().numpy()
        for j, row in enumerate(rows):
            entered = np.isfinite(cls[j])
            flux = normalized_flux(spectra[j], wave, cat_z[row])
            for i in entries[s + j]:
                add_to_bins(att_sum, att_cnt, lam_token / (1.0 + sel['z'][i]), cls[j],
                            entered, LAM_LO, ATT_DEX)
                if np.isfinite(sel['z_control'][i]):
                    add_to_bins(ctl_sum, ctl_cnt, lam_token / (1.0 + sel['z_control'][i]),
                                cls[j], entered, LAM_LO, ATT_DEX)
                if flux is None:
                    n_no_norm += 1
                else:
                    add_to_bins(flux_sum, flux_cnt, wave / (1.0 + sel['z'][i]), flux[0],
                                flux[1], LAM_LO, FLUX_DEX)
        if s % (BATCH * 40) == 0:
            print(f'  {s + len(rows):,} / {len(hosts):,} quasars', flush=True)

    attention = np.where(att_cnt >= MIN_TOKENS, att_sum / np.maximum(att_cnt, 1), np.nan)
    control = np.where(ctl_cnt >= MIN_TOKENS, ctl_sum / np.maximum(ctl_cnt, 1), np.nan)
    flux = np.where(flux_cnt > 0, flux_sum / np.maximum(flux_cnt, 1), np.nan)
    np.savez_compressed(
        args.out, edges=edges, centres=centres, attention=attention, attention_count=att_cnt,
        control=control, control_count=ctl_cnt, flux_edges=flux_edges,
        flux_centres=flux_centres, flux=flux, flux_count=flux_cnt,
        **{f'dla_{k}': v for k, v in sel.items()})

    b = int(np.argmin(np.abs(centres - LYA)))
    fb = int(np.argmin(np.abs(flux_centres - LYA)))
    print(f'{n_no_norm} DLAs without a flux normalization (not in the mean spectrum)')
    print(f'Lyman-alpha bin of the DLA frame ({centres[b]:.1f} A): CLS attention '
          f'{attention[b]:.3f}, control {control[b]:.3f}, excess {attention[b] - control[b]:+.3f}')
    print(f'mean normalized flux at Lyman-alpha: {flux[fb]:.3f}')
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
