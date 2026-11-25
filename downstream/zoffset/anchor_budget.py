#!/usr/bin/env python
"""Anchor-budget experiment: how many anchors does the estimator need? (GPU)

Random subsets of the anchors are drawn, and the estimator is trained again
on each subset. The shift-consistency loss still uses every spectrum. One
recipe for every size, the full set included (it differs from
train_estimator.py, because a small set leaves most batches without an anchor
and has too few anchors for early stopping):

  - each step: a batch of 4096 spectra for the consistency loss, plus 1024
    anchors drawn with replacement with a probability proportional to their
    weight, for the anchor loss;
  - 100 epochs, no early stopping, no validation set;
  - redshift weights in bins wide enough to hold about 20 anchors each
    (at least 0.05);
  - five folds; each spectrum is predicted by the model that did not train
    on it, at the catalog redshift only.

Default runs: 100, 300, 1000, 3000, 10,000 and 30,000 anchors with 5 random
draws each, and the full set with 8 seeds. A run whose output file exists is
skipped. The score of a run is the NMAD of the predictions for the strict
anchors (not calibrated).

Usage:
    python downstream/zoffset/anchor_budget.py --population population.fits \\
        --embeddings embeddings.npy --anchors anchors.npz --out-dir budget/ \\
        [--sizes 1000 3000 --draws 2]

Outputs in --out-dir:
    n<size>_d<draw>.npz   P0 (N,): out-of-fold prediction in km/s; anchors: rows of the subset
    budget.json           per size: mean and standard deviation over the draws of the NMAD
                          for the strict anchors (all, z >= 1.5, z < 1.5)

Time: about 2 min per run on one A100 GPU, 1.4 hours for the 38 default runs.
"""

import argparse
import glob
import json
import os

import numpy as np
import torch

import lib
from train_estimator import BATCH, Estimator, consistency_loss, huber, load_tensors, predict

SIZES = (100, 300, 1000, 3000, 10000, 30000, 0)        # 0 = all anchors
N_DRAWS, N_FULL_SEEDS = 5, 8
ANCHOR_BATCH = 1024
EPOCHS = 100
PER_BIN = 20                   # mean number of anchors per redshift-weight bin


def train_fold(T, train, anchors, p_anchor, seed, device):
    torch.manual_seed(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    model = Estimator(T['E'].shape[-1] + 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train = torch.as_tensor(train, device=device)
    anchors = torch.as_tensor(anchors, device=device)
    p_anchor = torch.as_tensor(p_anchor, dtype=torch.float32, device=device)
    for _ in range(EPOCHS):
        model.train()
        order = train[torch.randperm(len(train), generator=g, device=device)]
        for s in range(0, len(order), BATCH):
            b = order[s:s + BATCH]
            cons = consistency_loss(model(T['E'][b], T['lz'][b]), T['delta'][b])
            a = anchors[torch.multinomial(p_anchor, ANCHOR_BATCH, replacement=True, generator=g)]
            loss = huber(model(T['E'][a], T['lz'][a]) - T['delta'][a]).mean() + cons
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def run(T, pop, pool, size, draw, device):
    """Train on ``size`` random anchors (0 = all): (out-of-fold predictions in km/s, rows of the subset)."""
    z, fold, excluded = pop['Z'], pop['FOLD'], pop['EXCLUDED']
    rng = np.random.default_rng(lib.SEED + 7919 * size + draw)
    sub = np.sort(rng.choice(pool, size, replace=False)) if size else pool
    mask = np.zeros(len(z), bool)
    mask[sub] = True
    w = lib.redshift_weights(z, mask, max(0.05, (z.max() - z.min()) * PER_BIN / len(sub)))
    P0 = np.full(len(z), np.nan, np.float32)
    P_excluded = np.zeros(excluded.sum(), np.float32)
    ex = np.flatnonzero(excluded)
    for f in range(lib.N_FOLDS):
        train = np.flatnonzero((fold != f) & ~excluded)
        anchors = sub[fold[sub] != f]
        model = train_fold(T, train, anchors, w[anchors] / w[anchors].sum(),
                           lib.SEED + 10 * f + 100 * draw + size, device)
        test = np.flatnonzero((fold == f) & ~excluded)
        P0[test] = predict(model, T['E'][test, 0], T['lz'][test, 0])
        if len(ex):
            P_excluded += predict(model, T['E'][ex, 0], T['lz'][ex, 0]) / lib.N_FOLDS
    P0[excluded] = P_excluded
    return P0, sub


def summarize(out_dir, pop):
    """Mean and standard deviation over the draws of the scatter of the strict anchors, per size."""
    strict, high = pop['ANCHOR'], pop['Z'] >= 1.5
    rows = {}
    for path in sorted(glob.glob(os.path.join(out_dir, 'n*_d*.npz'))):
        Y = np.load(path)
        P0 = Y['P0'].astype(np.float64)
        rows.setdefault(len(Y['anchors']), []).append(
            (lib.nmad(P0[strict]), lib.nmad(P0[strict & high]), lib.nmad(P0[strict & ~high])))
    res = {}
    print('anchors | NMAD on the strict anchors, km/s: all z | z >= 1.5 | z < 1.5   (mean +/- sd over the draws)')
    for n, v in sorted(rows.items()):
        v = np.array(v)
        mean, sd = v.mean(0), (v.std(0, ddof=1) if len(v) > 1 else np.zeros(3))
        res[n] = dict(n_runs=len(v), nmad_all=[mean[0], sd[0]], nmad_z_ge_1p5=[mean[1], sd[1]],
                      nmad_z_lt_1p5=[mean[2], sd[2]])
        print(f'{n:>7,} | ' + ' | '.join(f'{m:.0f} +/- {s:.0f}' for m, s in zip(mean, sd)) + f'   ({len(v)} runs)')
    with open(os.path.join(out_dir, 'budget.json'), 'w') as f:
        json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--population', required=True, help='output of build_population.py')
    ap.add_argument('--embeddings', required=True, help='output of embed_shifts.py')
    ap.add_argument('--anchors', required=True, help='output of ruler.py')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--sizes', type=int, nargs='+', default=list(SIZES), help='anchor-set sizes; 0 = all anchors')
    ap.add_argument('--draws', type=int, default=None,
                    help=f'runs per size (default: {N_DRAWS}, and {N_FULL_SEEDS} for the full set)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pop, _, _ = lib.read_population(args.population)
    A = np.load(args.anchors)
    assert np.array_equal(A['targetid'], pop['TARGETID']), 'the anchors do not match the population'
    pool = np.flatnonzero(A['anchor'] & ~pop['EXCLUDED'])
    T = load_tensors(pop, args.embeddings, args.device)
    for size in args.sizes:
        for draw in range(args.draws or (N_DRAWS if size else N_FULL_SEEDS)):
            path = os.path.join(args.out_dir, f'n{size or len(pool)}_d{draw}.npz')
            if os.path.exists(path):
                continue
            P0, sub = run(T, pop, pool, size, draw, args.device)
            np.savez(path, P0=P0, anchors=sub.astype(np.int32))
            print(f'  {os.path.basename(path)}: strict-anchor NMAD {lib.nmad(P0[pop["ANCHOR"]]):.0f} km/s', flush=True)
    summarize(args.out_dir, pop)


if __name__ == '__main__':
    main()
