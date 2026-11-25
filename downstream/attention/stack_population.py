#!/usr/bin/env python
"""Attention rollout stacked against rest wavelength in four redshift intervals.

For a random sample of spectra in each redshift interval the script computes
the attention rollout of the encoder and stacks it on a common rest-frame
wavelength grid:

- the attention from the CLS token to the spectral tokens, per interval;
- the attention among the spectral tokens (query, key), per interval and
  pooled over the intervals.

Attention is normalized per spectrum so that 1 = uniform attention (see
``rollout.py``).

Usage:
    python downstream/attention/stack_population.py --checkpoint respect_weights.pt \\
        --config config.yaml --spectra spectra.fits --out attention_population.npz

The catalog of the spectra file must hold the columns ``Z`` and ``ZWARN``.
With ``--rows`` the script uses a given sample (for example the one saved by
an earlier run) and does not draw one.

Output (.npz), with G = 4 intervals and N = 116 wavelength bins:

    edges, centres     rest-frame grid, Angstrom
    z_intervals        (G, 2) redshift limits, [lo, hi)
    rows, z, interval  the sample: row in the spectra file, redshift, interval index
    n_spectra          (G,) spectra per interval
    cls_attention      (G, N) mean attention from the CLS token
    cls_nspec          (G, N) spectra with at least one valid token in the bin
    pair_mean          (G, N, N) mean attention [query bin, key bin] over token pairs
    pair_count         (G, N, N) token pairs
    pair_nspec         (G, N, N) spectra with a valid token in both bins
    pooled             (N, N) pair_mean pooled over the intervals (see pool_intervals)

Time: about 30 seconds on one A100 GPU for 8,000 spectra; less than 8 GB of memory.
"""

import argparse

import numpy as np
import torch

from respect.downstream import (
    EMISSION_LINES, load_model, read_catalog, read_rows, token_rest_wavelength,
)
from rollout import (
    bin_membership, bin_pairs, bin_profile, cls_attention, log_grid,
    rollout_of_spectra, token_attention,
)

Z_INTERVALS = ((0.3, 0.8), (0.8, 1.5), (1.5, 2.5), (2.5, 4.0))   # [lo, hi)
SEED = 0
GRID = (700.0, 10000.0, 1e-2)      # rest-frame grid: first edge, last edge [A], step [dex]
BATCH = 16                         # spectra per forward pass
MIN_SPECTRA = 200                  # cells of the pooled matrix below this are blank
PRINT_LINES = ('Lya', 'CIV', 'CIII]', 'MgII', '[OII] 3728', 'Hbeta', '[OIII] 5008')


def draw_sample(z, zwarn, n):
    """Draw ``n`` spectra per redshift interval among the rows with ZWARN == 0.

    One random generator serves the intervals in order, without replacement.

    Returns:
        rows (sorted) and the interval index of each row.
    """
    rng = np.random.default_rng(SEED)
    rows, interval = [], []
    for k, (lo, hi) in enumerate(Z_INTERVALS):
        candidates = np.flatnonzero((zwarn == 0) & (z >= lo) & (z < hi))
        rows.append(rng.choice(candidates, size=n, replace=False))
        interval.append(np.full(n, k))
    rows, interval = np.concatenate(rows), np.concatenate(interval)
    order = np.argsort(rows)
    return rows[order], interval[order]


def mask_sparse_bins(profile, nspec, n_spectra):
    """Copy of the CLS profiles (G, N) with NaN in the bins that few spectra cover.

    A bin is kept when at least max(50, 10 % of the spectra of the interval)
    have a valid token in it.
    """
    floor = np.maximum(50, 0.10 * np.asarray(n_spectra))
    return np.where(nspec >= floor[:, None], profile, np.nan)


def pool_intervals(pair_mean, pair_nspec, min_spectra=MIN_SPECTRA):
    """Pool the per-interval pair means (G, N, N) into one (N, N) matrix.

    Each interval enters a cell with a weight equal to its number of spectra
    in that cell. Cells with fewer than ``min_spectra`` spectra in total are
    NaN (blank): few or no spectra cover both wavelengths.
    """
    n = pair_nspec.astype(float)
    total = n.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        pooled = np.nansum(np.where(n > 0, pair_mean * n, 0.0), 0) / total
    pooled[total < min_spectra] = np.nan
    return pooled


def _mean(total, count):
    mean = total / count.clamp(min=1)
    mean[count == 0] = float('nan')
    return mean.cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', required=True, help='YAML config of the model')
    ap.add_argument('--spectra', required=True, help='spectra FITS file (see README.md)')
    ap.add_argument('--out', required=True, help='output .npz file')
    ap.add_argument('--per-interval', type=int, default=2000,
                    help='spectra drawn in each redshift interval')
    ap.add_argument('--rows', default=None,
                    help='.npz file with the arrays "rows" (rows of the spectra file) and '
                         '"interval" (index of the redshift interval of each row); '
                         'use this sample, do not draw one')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    if args.rows:
        sample = np.load(args.rows)
        order = np.argsort(sample['rows'])
        rows, interval = sample['rows'][order], sample['interval'][order]
        z = read_catalog(args.spectra, ['Z'])['Z'][rows]
    else:
        cat = read_catalog(args.spectra, ['Z', 'ZWARN'])
        rows, interval = draw_sample(cat['Z'], cat['ZWARN'], args.per_interval)
        z = cat['Z'][rows]
    n_spectra = np.bincount(interval, minlength=len(Z_INTERVALS))
    print(f'{len(rows):,} spectra; per interval: {n_spectra.tolist()}')

    model = load_model(args.checkpoint, args.config, args.device, projection_head=False)
    edges, centres = log_grid(*GRID)
    ng, nb = len(Z_INTERVALS), len(centres)
    cls_sum, cls_cnt = torch.zeros(2, ng, nb, device=args.device)
    pair_sum, pair_cnt, pair_nspec = torch.zeros(3, ng, nb, nb, device=args.device)

    spectra = read_rows(args.spectra, rows)
    for s in range(0, len(rows), BATCH):
        x = torch.from_numpy(spectra[s:s + BATCH]).to(args.device)
        zb = torch.from_numpy(z[s:s + BATCH].astype(np.float32)).to(args.device)
        roll, valid = rollout_of_spectra(model, x, zb)
        member = bin_membership(token_rest_wavelength(model, zb), valid, edges)
        cls, att = cls_attention(roll, valid), token_attention(roll, valid)
        for g in np.unique(interval[s:s + BATCH]):
            sel = torch.from_numpy(interval[s:s + BATCH] == g).to(args.device)
            total, count = bin_profile(cls[sel], member[sel])
            cls_sum[g] += total
            cls_cnt[g] += count
            total, count, nspec = bin_pairs(att[sel], member[sel])
            pair_sum[g] += total
            pair_cnt[g] += count
            pair_nspec[g] += nspec

    cls_mean = _mean(cls_sum, cls_cnt)
    pair_mean = _mean(pair_sum, pair_cnt)
    pair_nspec = pair_nspec.cpu().numpy()
    cls_nspec = np.stack([np.diag(m) for m in pair_nspec])
    pooled = pool_intervals(pair_mean, pair_nspec)
    np.savez_compressed(
        args.out, edges=edges, centres=centres, z_intervals=np.array(Z_INTERVALS),
        rows=rows, z=z, interval=interval, n_spectra=n_spectra,
        cls_attention=cls_mean, cls_nspec=cls_nspec, pair_mean=pair_mean,
        pair_count=pair_cnt.cpu().numpy(), pair_nspec=pair_nspec, pooled=pooled)

    # Headline numbers: the CLS attention at the emission lines, and how much
    # the pooled matrix varies along the keys compared with along the queries.
    shown = mask_sparse_bins(cls_mean, cls_nspec, n_spectra)
    lines = dict(EMISSION_LINES)
    print('CLS attention (1 = uniform) at the emission lines, per redshift interval:')
    print(f'{"line":14s}' + ''.join(f'{lo:>7.1f}-{hi:<4.1f}' for lo, hi in Z_INTERVALS))
    for name in PRINT_LINES:
        b = np.searchsorted(edges, lines[name], side='right') - 1
        print(f'{name:14s}' + ''.join(f'{v:>12.2f}' if np.isfinite(v) else f'{"-":>12s}'
                                      for v in shown[:, b]))
    key_spread = np.std([np.nanmean(col) for col in pooled.T if np.isfinite(col).any()])
    query_spread = np.std([np.nanmean(row) for row in pooled if np.isfinite(row).any()])
    print(f'pooled token-to-token matrix: spread over keys {key_spread:.3f}, over queries '
          f'{query_spread:.3f} (ratio {key_spread / query_spread:.1f}); '
          f'{np.isfinite(pooled).mean():.0%} of the cells have >= {MIN_SPECTRA} spectra')
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
