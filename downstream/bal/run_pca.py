#!/usr/bin/env python
"""PCA baseline of the BAL classification: logistic regression on principal components.

Input: the 400 pixels of the rest-frame C IV region from ``prep.py``
(``civ_window.npz``). Spectra with an unusable window are left out of every
set. The 20 principal components are fitted once on all usable training
spectra, without labels. The scores are standardized with the statistics of
the training part. The classifier is an L2-regularized logistic regression
with balanced class weights. Its regularization strength C is chosen from
0.01, 0.1, 1 and 10 by the class-weighted log-loss on the held-out fifth, and
the threshold by the balanced F1 on the held-out fifth, for every number of
labels.

Usage:
    python downstream/bal/run_pca.py --prep bal_prep --out bal_runs

Output: one JSON record per run in ``<out>/pca/civ/``.

Time: about 5 min on a few CPU cores for all sizes and seeds.
"""

import argparse
import os

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

import training as T

N_COMPONENTS = 20
C_GRID = (0.01, 0.1, 1.0, 10.0)


def fit_logistic(S_train, y_train, S_held, y_held):
    """Fit one logistic regression per C; return the one with the lowest held-out loss."""
    weight = np.where(y_held == 1, T.positive_weight(y_train), 1.0)
    best = None
    for c in C_GRID:
        lr = LogisticRegression(C=c, class_weight='balanced', max_iter=5000).fit(S_train, y_train)
        loss = log_loss(y_held, lr.predict_proba(S_held)[:, 1], sample_weight=weight, labels=[0, 1])
        if best is None or loss < best[0]:
            best = (loss, lr)
    return best[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    T.add_run_arguments(ap)
    args = ap.parse_args()

    prep = T.Prep(args.prep)
    civ = np.load(os.path.join(args.prep, 'civ_window.npz'))
    X, usable = civ['flux'], civ['usable']
    keep = lambda rows: rows[usable[rows]]                              # noqa: E731
    test = keep(prep.test)
    pca = PCA(n_components=N_COMPONENTS, svd_solver='full').fit(X[keep(prep.train)])
    print(f'PCA on {usable[prep.train].sum():,} training spectra: explained variance '
          f'{pca.explained_variance_ratio_.sum():.3f}; {len(test):,} test spectra', flush=True)

    for n, seed, rate, path in T.pending_runs(args, prep, 'pca', 'civ'):
        train, held, y = prep.parts(n, seed, rate)
        train, held = keep(train), keep(held)
        scaler = StandardScaler().fit(pca.transform(X[train]))
        scores = lambda rows: scaler.transform(pca.transform(X[rows]))  # noqa: E731
        lr = fit_logistic(scores(train), y[train], scores(held), y[held])
        T.write_record(path, prep.y[test], lr.predict_proba(scores(test))[:, 1],
                       y[held], lr.predict_proba(scores(held))[:, 1], True,
                       method='pca', input='civ', N=n, seed=seed, flip_rate=rate,
                       n_train=len(train), C=float(lr.C))


if __name__ == '__main__':
    main()
