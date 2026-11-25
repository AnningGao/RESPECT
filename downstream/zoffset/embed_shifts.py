#!/usr/bin/env python
"""Step 3: emission-line embeddings at the catalog redshift and at three trial redshifts (GPU).

For each spectrum and each shift delta of the population file, the encoder
gets the spectrum with the redshift 1 + z' = (1 + Z) exp(delta / c). The
emission-line windows are placed at z', so the window edges do not show the
shift. Junk pixels are set to 0 first. The embeddings are unit vectors.

Usage:
    python downstream/zoffset/embed_shifts.py --checkpoint respect_weights.pt --config config.yaml \\
        --spectra spectra.fits --population population.fits --out embeddings.npy

Output: a float32 array (N, 4, 128); index 0 of the second axis is the catalog redshift.

Time: about 25 min on one A100 GPU for 581,890 spectra (2.3 million forward passes).
"""

import argparse

import numpy as np
import torch

import lib
from respect.downstream import embed, line_windows, load_model, read_rows

CHUNK = 4096                   # spectra read from disk at a time


def embed_rows(model, spectra, pop, junk, rows, device):
    """(len(rows), 4, d_model) unit embeddings of the population rows ``rows`` at their shifted redshifts."""
    x = lib.mask_junk(read_rows(spectra, pop['ROW'][rows]), rows, *junk)
    x = torch.from_numpy(x).to(device)
    out = np.empty((len(rows), lib.N_SHIFTS, model.d_model), np.float32)
    for k in range(lib.N_SHIFTS):
        z = lib.shift_z(pop['Z'][rows], pop['SHIFT'][rows, k]).astype(np.float32)
        out[:, k] = embed(model, x, torch.from_numpy(z).to(device), windows=line_windows(),
                          normalize=True).cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', required=True, help='YAML config of the model')
    ap.add_argument('--spectra', required=True, help='spectra FITS file')
    ap.add_argument('--population', required=True, help='output of build_population.py')
    ap.add_argument('--out', required=True, help='output .npy file')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    pop, junk_row, junk_pix = lib.read_population(args.population)
    n = len(pop['Z'])
    model = load_model(args.checkpoint, args.config, args.device, projection_head=False)
    out = np.lib.format.open_memmap(args.out, 'w+', np.float32, (n, lib.N_SHIFTS, model.d_model))
    for s in range(0, n, CHUNK):
        rows = np.arange(s, min(s + CHUNK, n))
        out[rows] = embed_rows(model, args.spectra, pop, (junk_row, junk_pix), rows, args.device)
        print(f'  {rows[-1] + 1:,} / {n:,}', flush=True)
    out.flush()
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
