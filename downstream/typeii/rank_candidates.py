#!/usr/bin/env python
"""Ranking of the sample by similarity to the Type II seeds, and its test against the line selection.

The score S of an object is the mean cosine similarity of its emission-line
embedding to its five most similar seeds. The script ranks the sample by S and
computes, for the N highest-ranked objects that are not seeds and have line
fits, the fraction that pass the line selection (``select_typeii.py``).

Usage:
    python downstream/typeii/rank_candidates.py --embeddings embeddings_lines.fits \\
        --selection selection.fits --out ranking.npz --top-out top_candidates.csv

Inputs:
    --embeddings  FITS table with TARGETID, N_TOKENS and EMBEDDING, for example
                  the output of ``downstream/embed.py --region lines``.
    --selection   output of ``select_typeii.py`` (objects with line fits).
    --seeds       CSV list of the seeds (default: seeds.csv beside this script).

Outputs:
    --out       .npz: ``targetid``, ``score``, ``rank`` of every object of the
                embedding table (rank 1 = first; the seeds come first), and the
                precision curve (``curve_n``, ``curve_fraction``,
                ``depths``, ``depth_fraction``, ``n_objects``, ``n_pass``,
                ``base_rate``).
    --top-out   .csv: the ``--top`` highest-ranked objects that are not seeds and
                have line fits, with the result of each selection criterion.

Time: about 1 minute; 2 GB of memory for 1.44 million embeddings.
"""

import argparse
import csv
import os

import numpy as np
from astropy.io import fits

from select_typeii import read_seeds

TOP_K = 5                           # S = mean cosine to the TOP_K most similar seeds
MIN_TOKENS = 8                      # objects with fewer tokens get the score -1 (ranked last)
DEPTHS = (10, 100, 1_000, 10_000, 100_000)


def seed_scores(targetid, n_tokens, emb, seeds, k=TOP_K, min_tokens=MIN_TOKENS):
    """Score and rank of every object.

    Args:
        targetid: (N,) int64.
        n_tokens: (N,) number of tokens that entered attention.
        emb: (N, D) float32 embeddings, not normalized.
        seeds: TARGETIDs of the seeds. Seeds that are not in ``targetid`` are
            not used.

    Returns:
        (score, rank, is_seed): score (N,) float32; rank (N,) int, 1 = first,
        with the seeds at the head of the list; is_seed (N,) bool.
    """
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    is_seed = np.isin(targetid, seeds)
    seed_rows = np.flatnonzero(is_seed)
    seed_rows = seed_rows[np.argsort(targetid[seed_rows])]
    s = x[seed_rows]
    k = min(k, len(seed_rows))
    score = np.full(len(targetid), -1.0, np.float32)
    for i in range(0, len(targetid), 200_000):
        score[i:i + 200_000] = np.sort(x[i:i + 200_000] @ s.T, axis=1)[:, -k:].mean(axis=1)
    score[n_tokens < min_tokens] = -1.0
    ordered = score.copy()
    ordered[seed_rows] = 2.0
    order = np.argsort(-ordered)
    rank = np.empty(len(targetid), np.int64)
    rank[order] = np.arange(1, len(targetid) + 1)
    return score, rank, is_seed


def precision_curve(targetid, rank, is_seed, fitted, passing, depths=DEPTHS):
    """Fraction of the N highest-ranked objects that pass the line selection.

    Only the objects that are not seeds and that have line fits are counted.

    Args:
        targetid, rank, is_seed: the ranking (:func:`seed_scores`).
        fitted: TARGETIDs of the objects with line fits.
        passing: TARGETIDs of the objects that pass the line selection.
        depths: values of N for ``depth_fraction``.

    Returns:
        dict with ``curve_n`` and ``curve_fraction`` (400 logarithmic steps of
        N up to all objects), ``depth_fraction`` (at ``depths``),
        ``n_objects``, ``n_pass`` and ``base_rate`` = n_pass / n_objects.
    """
    order = np.argsort(rank)
    tid = targetid[order][~is_seed[order]]
    hit = np.isin(tid[np.isin(tid, fitted)], passing)
    cum = np.cumsum(hit)
    n = np.unique(np.r_[np.geomspace(1, len(hit), 400).astype(np.int64), len(hit)])
    return {'curve_n': n, 'curve_fraction': cum[n - 1] / n,
            'depths': np.array(depths), 'depth_fraction': np.array([cum[d - 1] / d for d in depths]),
            'n_objects': len(hit), 'n_pass': int(hit.sum()), 'base_rate': hit.sum() / len(hit)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--embeddings', required=True, help='emission-line embedding table')
    ap.add_argument('--selection', required=True, help='output of select_typeii.py')
    ap.add_argument('--seeds', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    'seeds.csv'), help='CSV list of the seeds')
    ap.add_argument('--out', required=True, help='output .npz file')
    ap.add_argument('--top-out', required=True, help='output .csv table of the top candidates')
    ap.add_argument('--top', type=int, default=10, help='number of top candidates')
    args = ap.parse_args()

    with fits.open(args.embeddings, memmap=True) as h:
        d = h[1].data
        targetid = np.asarray(d['TARGETID'], dtype=np.int64)
        n_tokens = np.asarray(d['N_TOKENS'], dtype=np.int32)
        emb = np.asarray(d['EMBEDDING'], dtype=np.float32)
    with fits.open(args.selection) as h:
        sel = {n: np.array(h[1].data[n]) for n in h[1].columns.names}
    sel_tid = sel['TARGETID'].astype(np.int64)

    score, rank, is_seed = seed_scores(targetid, n_tokens, emb, read_seeds(args.seeds))
    print(f'{len(targetid):,} objects, {int(is_seed.sum())} seeds')
    curve = precision_curve(targetid, rank, is_seed, sel_tid, sel_tid[sel['PASS']])
    print(f"objects with line fits that are not seeds: {curve['n_objects']:,}; "
          f"{curve['n_pass']:,} pass the line selection ({100 * curve['base_rate']:.1f} %)")
    for n, f in zip(curve['depths'], curve['depth_fraction']):
        print(f'  top {n:>7,}: {100 * f:.1f} % pass')
    np.savez(args.out, targetid=targetid, score=score, rank=rank, **curve)

    # the top candidates: not seeds, with line fits
    order = np.argsort(rank)
    nonseed = order[~is_seed[order]]
    top = nonseed[np.isin(targetid[nonseed], sel_tid)][:args.top]
    print(f'the top {args.top} with line fits are the top {args.top} of the whole sample: '
          f'{np.array_equal(top, nonseed[:args.top])}')
    row = {int(t): i for i, t in enumerate(sel_tid)}
    tests = [n for n in sel if n.startswith(('AGN_', 'LUM_', 'BROAD_'))]
    with open(args.top_out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['RANK', 'TARGETID', 'Z', 'SNR', 'SCORE', 'SAMPLE_RANK', 'PASS'] + tests)
        for j, i in enumerate(top):
            r = row[int(targetid[i])]
            w.writerow([j + 1, targetid[i], f"{sel['Z'][r]:.5f}", f"{sel['SNR'][r]:.3f}",
                        f'{score[i]:.6f}', rank[i], int(sel['PASS'][r])]
                       + [int(sel[n][r]) for n in tests])
            print(f"  #{j + 1} {targetid[i]} z = {sel['Z'][r]:.3f} SNR = {sel['SNR'][r]:.1f} "
                  f"S = {score[i]:.4f} pass = {bool(sel['PASS'][r])}")
    print(f'-> {args.out}, {args.top_out}')


if __name__ == '__main__':
    main()
