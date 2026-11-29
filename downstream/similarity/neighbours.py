#!/usr/bin/env python
"""Nearest neighbours in the embedding space, by cosine similarity.

Sub-commands:

  redshift    How often the nearest neighbour of a spectrum has nearly the same
              redshift, compared with random pairs.
  similarity  The similarity of each spectrum of a pool to its nearest neighbour.
  knn         The k nearest neighbours of given TARGETIDs inside a pool.

The input is a FITS table (first extension) with the columns TARGETID, Z, SNR
and EMBEDDING: the released embedding table, or an output of
``downstream/embed.py --region whole``. The option ``--zwarn0`` also needs a
column ZWARN.

Usage:
    python downstream/similarity/neighbours.py redshift --embeddings table.fits --out redshift.json
    python downstream/similarity/neighbours.py similarity --embeddings table.fits --snr-min 5 \\
        --out nearest.npz
    python downstream/similarity/neighbours.py knn --embeddings table.fits --snr-min 5 \\
        --targetids 39632966833409685 39627636690911985 --out cards.csv

Time: seconds on a GPU. On a CPU the ``similarity`` command needs a few minutes
for a pool of 330,000 spectra.
"""

import argparse
import csv
import json

import numpy as np
import torch
from astropy.io import fits


def read_table(path, zwarn=False):
    """Columns of an embedding table as native arrays. EMBEDDING is not normalized."""
    with fits.open(path, memmap=True) as h:
        d = h[1].data
        tab = {'TARGETID': np.asarray(d['TARGETID'], dtype=np.int64),
               'Z': np.asarray(d['Z'], dtype=np.float64),
               'SNR': np.asarray(d['SNR'], dtype=np.float32),
               'EMBEDDING': np.asarray(d['EMBEDDING'], dtype=np.float32)}
        if zwarn:
            tab['ZWARN'] = np.asarray(d['ZWARN'], dtype=np.int64)
    return tab


def pool_rows(tab, snr_min=None, zwarn0=False):
    """Rows of the pool: SNR > snr_min and, if asked, ZWARN == 0."""
    keep = np.ones(len(tab['TARGETID']), dtype=bool)
    if snr_min is not None:
        keep &= tab['SNR'] > snr_min
    if zwarn0:
        keep &= tab['ZWARN'] == 0
    return np.flatnonzero(keep)


def unit(x):
    """Rows of ``x`` scaled to unit length (float32)."""
    x = np.asarray(x, dtype=np.float32)
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def redshift_statistic(emb, z, device='cpu', n_sample=40_000, seed=0, chunk=2048):
    """Redshift difference between each spectrum and its nearest neighbour.

    Draws ``n_sample`` random rows, finds the cosine nearest neighbour of each
    row inside the sample, and computes |dz| / (1 + min(z_i, z_j)) for these
    pairs and for random pairs of the same sample.

    The random draw depends on the number of rows of ``emb``. The same
    embeddings with some rows added or removed give a different sample.

    Args:
        emb: (N, D) float32 embeddings.
        z: (N,) redshifts.
        device: torch device of the matrix products.
        n_sample, seed: size and seed of the random sample.
        chunk: rows per matrix product.

    Returns:
        (dz_neighbour, dz_random): two (n_sample,) arrays.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(emb), size=min(n_sample, len(emb)), replace=False)
    e = torch.from_numpy(emb[idx]).to(device)
    e = e / e.norm(dim=1, keepdim=True)
    zs = z[idx]
    nn = np.empty(len(idx), dtype=np.int64)
    for s in range(0, len(idx), chunk):
        t = min(s + chunk, len(idx))
        sim = e[s:t] @ e.T
        sim[torch.arange(t - s), torch.arange(s, t)] = -2.0      # not itself
        nn[s:t] = sim.argmax(dim=1).cpu().numpy()
    dz = np.abs(zs - zs[nn]) / (1 + np.minimum(zs, zs[nn]))
    perm = rng.permutation(len(zs))
    dz_random = np.abs(zs - zs[perm]) / (1 + np.minimum(zs, zs[perm]))
    return dz, dz_random


@torch.no_grad()
def nearest_similarity(emb, device='cpu', chunk=2048):
    """Cosine similarity of each row of ``emb`` to its nearest other row (exact).

    Args:
        emb: (N, D) embeddings of the pool, not normalized.
        device: torch device of the matrix products.
        chunk: rows per matrix product; one product holds ``chunk * N`` floats.

    Returns:
        (N,) float32 array.
    """
    x = torch.nn.functional.normalize(torch.from_numpy(np.ascontiguousarray(emb)).to(device), dim=1)
    out = np.empty(len(x), dtype=np.float32)
    for s in range(0, len(x), chunk):
        t = min(s + chunk, len(x))
        sim = x[s:t] @ x.T
        sim[torch.arange(t - s), torch.arange(s, t)] = -2.0      # not itself
        out[s:t] = sim.max(dim=1).values.cpu().numpy()
    return out


def k_nearest(emb, query_rows, pool, k=3):
    """The k rows of ``pool`` with the highest cosine similarity to each query row.

    A query is never its own neighbour. A query does not need to be in the pool.

    Args:
        emb: (N, D) embeddings, not normalized.
        query_rows: (Q,) row indices of the queries.
        pool: (P,) row indices of the pool.
        k: number of neighbours.

    Returns:
        (rows, cos): (Q, k) row indices into ``emb`` and their similarities,
        most similar first.
    """
    query_rows, pool = np.asarray(query_rows), np.asarray(pool)
    sim = unit(emb[query_rows]) @ unit(emb[pool]).T
    sim[pool[None, :] == query_rows[:, None]] = -np.inf           # not itself
    pos = np.argsort(-sim, axis=1)[:, :k]
    return pool[pos], np.take_along_axis(sim, pos, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('command', choices=['redshift', 'similarity', 'knn'])
    ap.add_argument('--embeddings', required=True, help='FITS table with TARGETID, Z, SNR, EMBEDDING')
    ap.add_argument('--out', required=True, help='output file (.json, .npz, .csv for the three commands)')
    ap.add_argument('--snr-min', type=float, default=None, help='pool: keep spectra with SNR > this')
    ap.add_argument('--zwarn0', action='store_true', help='pool: keep spectra with ZWARN == 0')
    ap.add_argument('--threshold', type=float, default=0.96,
                    help='similarity: report the fraction of spectra above this value')
    ap.add_argument('--targetids', type=int, nargs='+', help='knn: the query spectra')
    ap.add_argument('--k', type=int, default=3, help='knn: number of neighbours')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    tab = read_table(args.embeddings, zwarn=args.zwarn0)
    emb = tab['EMBEDDING']

    if args.command == 'redshift':
        dz, dz_random = redshift_statistic(emb, tab['Z'], args.device)
        res = {'n_rows': len(emb), 'n_sample': len(dz),
               'neighbour_fraction': float(np.mean(dz < 0.01)),
               'random_fraction': float(np.mean(dz_random < 0.01))}
        print(f"|dz|/(1+z) < 0.01: {100 * res['neighbour_fraction']:.2f} % of the nearest neighbours, "
              f"{100 * res['random_fraction']:.2f} % of random pairs ({len(dz):,} of {len(emb):,} rows)")
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=1)
        return

    pool = pool_rows(tab, args.snr_min, args.zwarn0)
    print(f'pool: {len(pool):,} of {len(emb):,} spectra')

    if args.command == 'similarity':
        sim = nearest_similarity(emb[pool], args.device)
        print(f'similarity to the nearest neighbour: median {np.median(sim):.4f}, '
              f'{100 * np.mean(sim > args.threshold):.2f} % above {args.threshold}')
        np.savez(args.out, targetid=tab['TARGETID'][pool], similarity=sim)
        return

    row_of = {int(t): i for i, t in enumerate(tab['TARGETID'])}
    query = np.array([row_of[t] for t in args.targetids])
    rows, cos = k_nearest(emb, query, pool, args.k)
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['QUERY_TARGETID', 'RANK', 'TARGETID', 'Z', 'SNR', 'SIMILARITY'])
        for q, rr, cc in zip(query, rows, cos):
            print(f"{tab['TARGETID'][q]} (z = {tab['Z'][q]:.3f}): similarities "
                  + ', '.join(f'{c:.4f}' for c in cc))
            for j, (r, c) in enumerate(zip(rr, cc)):
                w.writerow([tab['TARGETID'][q], j + 1, tab['TARGETID'][r], f"{tab['Z'][r]:.5f}",
                            f"{tab['SNR'][r]:.3f}", f'{c:.6f}'])


if __name__ == '__main__':
    main()
