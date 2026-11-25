#!/usr/bin/env python
"""Embeddings of the spectra of a FITS file, for the whole spectrum or for a rest-frame region.

The downstream analyses of the paper use three inputs of the frozen encoder:

  whole   the whole spectrum (similarity search, outlier detection, attention);
  lines   the emission-line embedding: only the pixels within +/- 10,000 km/s of
          20 emission lines (Type II ranking, redshift offsets);
  civ     the C IV region, rest-frame 1400-1600 A (BAL classification).

For ``lines`` and ``civ`` the flux and the error of the pixels outside the
windows are set to zero, so that the model drops their tokens.

Usage:
    python downstream/embed.py --checkpoint respect_weights.pt --config config.yaml \\
        --spectra spectra.fits --out embeddings_lines.fits --region lines

Output: a FITS table with one row per selected spectrum, in the row order of
the spectra file:

    TARGETID, Z, SNR   from the catalog of the spectra file
    ZWARN              from the catalog, if it has this column
    ROW                row of the spectrum in the spectra file
    N_TOKENS           number of tokens that entered attention
    EMBEDDING          (128,) CLS embedding, not normalized

Time: about 16 min on one A100 GPU for 1.44 million spectra.
"""

import argparse
import os

import numpy as np
import torch
from astropy.io import fits

from respect.downstream import (
    CIV_WINDOW, JUNK_RATIO, LINE_WINDOW_KMS, embed, line_windows, load_model,
    native_wavelength, neighbour_ratio, read_catalog, read_rows, token_validity,
    apply_windows,
)

REGIONS = {'whole': None, 'lines': line_windows(), 'civ': list(CIV_WINDOW)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', required=True, help='YAML config of the model')
    ap.add_argument('--spectra', required=True, help='spectra FITS file (see README.md)')
    ap.add_argument('--out', required=True, help='output FITS file')
    ap.add_argument('--region', choices=sorted(REGIONS), default='whole')
    ap.add_argument('--snr-min', type=float, default=None, help='keep spectra with SNR >= this')
    ap.add_argument('--z-min', type=float, default=None, help='keep spectra with Z >= this')
    ap.add_argument('--z-max', type=float, default=None, help='keep spectra with Z < this')
    ap.add_argument('--zwarn0', action='store_true',
                    help='keep spectra with ZWARN == 0 (needs a ZWARN column)')
    ap.add_argument('--mask-junk', action='store_true',
                    help=f'set flux and error to 0 where the error is more than {JUNK_RATIO:g} '
                         f'times the running median of its neighbours')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--chunk', type=int, default=8192, help='spectra read from disk at a time')
    args = ap.parse_args()

    with fits.open(args.spectra, memmap=True) as h:
        has_zwarn = 'ZWARN' in h[1].columns.names
    if args.zwarn0 and not has_zwarn:
        ap.error('--zwarn0 needs a ZWARN column in the catalog of the spectra file')
    cat = read_catalog(args.spectra, ['TARGETID', 'Z', 'SNR'] + (['ZWARN'] if has_zwarn else []))
    keep = np.ones(len(cat['TARGETID']), dtype=bool)
    if args.snr_min is not None: keep &= cat['SNR'] >= args.snr_min
    if args.z_min is not None:   keep &= cat['Z'] >= args.z_min
    if args.z_max is not None:   keep &= cat['Z'] < args.z_max
    if args.zwarn0:              keep &= cat['ZWARN'] == 0
    rows = np.flatnonzero(keep)
    print(f'{len(rows):,} of {len(keep):,} spectra selected; region: {args.region}')

    model = load_model(args.checkpoint, args.config, args.device, projection_head=False)
    wave = native_wavelength(model)
    windows = REGIONS[args.region]
    emb = np.empty((len(rows), model.d_model), dtype=np.float32)
    n_tokens = np.empty(len(rows), dtype=np.int32)
    n_junk = 0
    for s in range(0, len(rows), args.chunk):
        r = rows[s:s + args.chunk]
        x = read_rows(args.spectra, r)
        if args.mask_junk:
            junk = neighbour_ratio(x[:, 1]) > JUNK_RATIO
            n_junk += int(junk.any(axis=1).sum())
            x[:, 0][junk] = 0.0
            x[:, 1][junk] = 0.0
        x = torch.from_numpy(x).to(args.device)
        z = torch.from_numpy(cat['Z'][r].astype(np.float32)).to(args.device)
        if windows is not None:
            x = apply_windows(x, wave, z, windows)
        emb[s:s + len(r)] = embed(model, x, z, batch_size=args.batch_size).cpu().numpy()
        n_tokens[s:s + len(r)] = token_validity(model, x).sum(1).cpu().numpy()
        print(f'  {s + len(r):,} / {len(rows):,}', flush=True)

    columns = [
        fits.Column('TARGETID', 'K', array=cat['TARGETID'][rows]),
        fits.Column('Z', 'D', array=cat['Z'][rows]),
        fits.Column('SNR', 'E', array=cat['SNR'][rows]),
        fits.Column('ROW', 'K', array=rows),
        fits.Column('N_TOKENS', 'J', array=n_tokens),
        fits.Column('EMBEDDING', f'{model.d_model}E', array=emb),
    ]
    if has_zwarn:
        columns.insert(3, fits.Column('ZWARN', 'K', array=cat['ZWARN'][rows].astype(np.int64)))
    hdu = fits.BinTableHDU.from_columns(columns, name='EMBEDDINGS')
    hdu.header['REGION'] = (args.region, 'input region of the encoder')
    hdu.header['CKPT'] = (os.path.basename(args.checkpoint), 'model weights')
    hdu.header['JUNKMASK'] = (args.mask_junk, 'pixels with extreme errors masked')
    if args.mask_junk:
        hdu.header['NJUNK'] = (n_junk, 'spectra with masked pixels')
        print(f'{n_junk:,} spectra have masked pixels')
    if args.region == 'lines':
        hdu.header['VELKMS'] = (LINE_WINDOW_KMS, 'half-width of the line windows')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    hdu.writeto(args.out, overwrite=True)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
