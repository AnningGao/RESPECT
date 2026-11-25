#!/usr/bin/env python
"""Sample, labels, split and label subsets of the BAL classification experiments.

1. The BAL sample: the spectra with SNR >= 3, Z >= 1.6 and ZWARN == 0, sorted
   by TARGETID. The label is AI_CIV > 0.
2. The split into training (70 %), validation (15 %) and test (15 %) spectra,
   stratified by the label.
3. For each number of labels N (32 to 131,072 in factors of 2, and the whole
   training set) and each seed 0-4: a stratified subset of N training spectra,
   and the fifth of it that is held out for model selection. The subsets of
   one seed are nested.
4. For the label-flip experiment: a random order of the spectra of the
   training part and of the held-out fifth. A flip rate f inverts the labels
   of the first round(f * n) spectra of each order.
5. For the PCA baseline: the rest-frame 1400-1600 A region of each spectrum
   on 400 log-spaced pixels, divided by its median.

Usage:
    python downstream/bal/prep.py --spectra spectra.fits --out bal_prep

The catalog (HDU 1) of the spectra file must hold the columns TARGETID, Z,
ZWARN, SNR and AI_CIV.

Outputs in the directory ``--out`` (all row indices are positions in the
sample):
    sample.npz      targetid, row (row in the spectra file), z, snr, y (label),
                    split (0 training, 1 validation, 2 test)
    subsets.npz     N{N}_seed{s}             the label subset, in its drawn order
                    N{N}_seed{s}_held        its held-out fifth
                    N{N}_seed{s}_flip_train  flip order of the training part
                    N{N}_seed{s}_flip_held   flip order of the held-out fifth
    civ_window.npz  flux (n, 400) float32, usable (n,) bool

Time: 2 to 10 min on one CPU core (it reads every spectrum of the sample once).
"""

import argparse
import os

import numpy as np

from respect.downstream import read_catalog, read_rows, read_wavelength

SNR_MIN, Z_MIN = 3.0, 1.6
TEST_FRAC = VAL_FRAC = 0.15
HELD_FRAC = 0.2
SEEDS = (0, 1, 2, 3, 4)
CIV_REST = np.geomspace(1400.0, 1600.0, 400)    # pixels of the PCA baseline
MAX_INVALID = 0.30                              # largest invalid fraction of a usable window


def split_sample(y, seed=0):
    """Training, validation and test rows; each class is split separately.

    The rows must be sorted by TARGETID, so that the split depends only on
    the set of spectra.
    """
    train, val, test = [], [], []
    for cls in (0, 1):
        pos = np.flatnonzero(y == cls)
        pos = pos[np.random.default_rng([seed, cls]).permutation(len(pos))]
        n_test = int(round(TEST_FRAC * len(pos)))
        n_val = int(round(VAL_FRAC * len(pos)))
        test.append(pos[:n_test])
        val.append(pos[n_test:n_test + n_val])
        train.append(pos[n_test + n_val:])
    return [np.sort(np.concatenate(p)) for p in (train, val, test)]


def draw_subset(train, y, n, seed):
    """A stratified subset of ``n`` of the sorted training rows, in a random order.

    Each class is permuted with its own generator and the first spectra are
    taken, so the subsets of one seed are nested.
    """
    if n >= len(train):
        return train[np.random.default_rng(seed).permutation(len(train))]
    out = []
    for cls in (0, 1):
        pos = train[y[train] == cls]
        pos = pos[np.random.default_rng([seed, cls]).permutation(len(pos))]
        out.append(pos[:min(max(1, int(round(n * len(pos) / len(train)))), len(pos))])
    out = np.concatenate(out)
    return out[np.random.default_rng([seed, 9_999_999]).permutation(len(out))][:n]


def draw_held_out(sub, y, seed):
    """A stratified fifth of a label subset, with at least one spectrum of each class."""
    n, n_pos = len(sub), int(y[sub].sum())
    n_held = max(2, int(round(HELD_FRAC * n)))
    k_pos = int(np.clip(round(n_held * n_pos / n), 1, n_pos - 1))
    rng = np.random.default_rng([seed, n, 20])
    picks = []
    for cls, k in ((1, k_pos), (0, n_held - k_pos)):
        cand = np.sort(sub[y[sub] == cls])
        picks.append(cand[rng.permutation(len(cand))[:k]])
    return np.sort(np.concatenate(picks))


def civ_window(spectra_file, rows, z, chunk=4096):
    """The rest-frame C IV region of each spectrum on the 400 pixels ``CIV_REST``.

    A pixel of the window is valid if the two observed pixels around it are
    valid. The flux is interpolated linearly between the valid observed
    pixels, then divided by its median over the valid window pixels. A window
    is usable if at most 30 % of its pixels are invalid and its median is
    positive.

    Returns:
        (flux (n, 400) float32, usable (n,) bool)
    """
    wave = read_wavelength(spectra_file)
    L, lw0 = len(wave), np.log10(wave[0])
    dlog = (np.log10(wave[-1]) - lw0) / (L - 1)
    flux = np.zeros((len(rows), len(CIV_REST)), np.float32)
    usable = np.zeros(len(rows), bool)
    order = np.argsort(rows)                       # read the file from front to back
    for s in range(0, len(rows), chunk):
        j = order[s:s + chunk]
        x = read_rows(spectra_file, rows[j])
        for k, f, valid in zip(j, x[:, 0], x[:, 1] > 0):
            pix = (np.log10(CIV_REST * (1 + z[k])) - lw0) / dlog
            lo = np.floor(pix).astype(int)
            hi = np.minimum(lo + 1, L - 1)
            ok = valid[lo] & valid[hi]
            a, b = max(lo[0] - 2, 0), min(hi[-1] + 3, L)
            good = np.flatnonzero(valid[a:b]) + a
            if len(good) < 2:
                continue
            fr = np.interp(pix, good, f[good])
            med = np.median(fr[ok]) if ok.any() else 0.0
            if med > 0:
                flux[k] = fr / med
            usable[k] = np.float32(1.0 - ok.mean()) <= np.float32(MAX_INVALID) and np.float32(med) > 0
        print(f'  C IV window: {s + len(j):,} / {len(rows):,}', flush=True)
    return flux, usable


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--spectra', required=True, help='spectra FITS file (see README.md)')
    ap.add_argument('--out', required=True, help='output directory')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cat = read_catalog(args.spectra, ['TARGETID', 'Z', 'ZWARN', 'SNR', 'AI_CIV'])
    row = np.flatnonzero((cat['SNR'] >= SNR_MIN) & (cat['Z'] >= Z_MIN) & (cat['ZWARN'] == 0))
    row = row[np.argsort(cat['TARGETID'][row])]
    tid = cat['TARGETID'][row].astype(np.int64)
    z = cat['Z'][row].astype(np.float64)
    y = (cat['AI_CIV'][row] > 0).astype(np.int8)
    print(f'BAL sample: {len(tid):,} spectra, AI_CIV > 0 in {y.mean():.1%}, '
          f"median SNR {np.median(cat['SNR'][row]):.2f}")

    train, val, test = split_sample(y)
    split = np.zeros(len(tid), np.int8)
    split[val], split[test] = 1, 2
    np.savez(os.path.join(args.out, 'sample.npz'), targetid=tid, row=row, z=z,
             snr=cat['SNR'][row], y=y, split=split)
    print(f'split: {len(train):,} training / {len(val):,} validation / {len(test):,} test; '
          'AI_CIV > 0 in ' + ' / '.join(f'{y[p].mean():.1%}' for p in (train, val, test)))

    subsets = {}
    sizes = [2 ** k for k in range(5, 18)] + [len(train)]
    for n in sizes:
        for seed in SEEDS:
            sub = draw_subset(train, y, n, seed)
            held = draw_held_out(sub, y, seed)
            subsets[f'N{n}_seed{seed}'] = sub.astype(np.int32)
            subsets[f'N{n}_seed{seed}_held'] = held.astype(np.int32)
            if n == len(train):
                continue                           # no label flips with the whole training set
            parts = {'train': np.sort(sub[~np.isin(sub, held)]), 'held': held}
            for part_id, (part, rows) in enumerate(parts.items()):
                rng = np.random.default_rng([1, n, seed, part_id])
                subsets[f'N{n}_seed{seed}_flip_{part}'] = rows[rng.permutation(len(rows))].astype(np.int32)
    np.savez(os.path.join(args.out, 'subsets.npz'), **subsets)
    print(f'label subsets: {len(sizes)} sizes x {len(SEEDS)} seeds')

    flux, usable = civ_window(args.spectra, row, z)
    np.savez(os.path.join(args.out, 'civ_window.npz'), flux=flux, usable=usable)
    print(f'C IV window: {usable.sum():,} of {len(usable):,} spectra usable; not usable in the '
          f'training / validation / test set: '
          + ' / '.join(str(int((~usable[p]).sum())) for p in (train, val, test)))
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
