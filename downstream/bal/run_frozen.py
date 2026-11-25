#!/usr/bin/env python
"""BAL classifier on the frozen embedding: an MLP head on stored embeddings.

The embeddings are standardized with the statistics of the training part. The
head is trained with AdamW (learning rate 1e-3, weight decay 1e-4 on all
parameters), batches of up to 2,048 spectra and a class-weighted binary
cross-entropy. If the held-out fifth can select the model (see
``training.selects``), the learning rate is constant, the head is evaluated
after each epoch and the state with the lowest held-out loss is kept. If not,
the head trains for 2,000 steps with a cosine decay of the learning rate and
its last state is kept.

Usage:
    python downstream/embed.py --checkpoint respect_weights.pt --config config.yaml \\
        --spectra spectra.fits --out emb_civ.fits --region civ --snr-min 3 --z-min 1.6 --zwarn0
    python downstream/bal/run_frozen.py --prep bal_prep --embeddings emb_civ.fits \\
        --input civ --out bal_runs

``--embeddings`` is a FITS table with the columns TARGETID and EMBEDDING that
holds every spectrum of the sample. ``--input`` (civ or whole) only names the
records. Output: one JSON record per run in ``<out>/frozen/<input>/``.

Time: about 5 min on one GPU for all sizes and seeds of one input.
"""

import argparse

import numpy as np
import torch
import torch.nn as nn
from astropy.io import fits

import training as T

LR, WEIGHT_DECAY = 1e-3, 1e-4


def run(X, y, train, held, test, seed, dev):
    """Train the head; returns (held-out probabilities, test probabilities, selection, steps)."""
    X_tr = X[train]
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-6
    to_t = lambda A: torch.tensor((A - mu) / sd, dtype=torch.float32, device=dev)  # noqa: E731
    Xtr, Xhe, Xte = to_t(X_tr), to_t(X[held]), to_t(X[test])
    ytr = torch.tensor(y[train], dtype=torch.float32, device=dev)

    select = T.selects(y[held])
    pos_weight = T.positive_weight(y[train])
    torch.manual_seed(seed)
    model = T.MLPHead(X.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=dev))
    evaluate = T.held_out_loss(lambda: model(Xhe), y[held], pos_weight) if select else None
    steps = T.fit(model, opt, len(train), lambda b: lossf(model(Xtr[b]), ytr[b]), evaluate,
                  T.frozen_plan(len(train), select), 'constant' if select else 'cosine', seed)
    with torch.no_grad():
        p_held, p_test = (torch.sigmoid(model(A)).cpu().numpy() for A in (Xhe, Xte))
    return p_held, p_test, select, steps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    T.add_run_arguments(ap)
    ap.add_argument('--embeddings', required=True, help='FITS table with TARGETID and EMBEDDING')
    ap.add_argument('--input', required=True, choices=['civ', 'whole'],
                    help='input region of the embeddings')
    args = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    prep = T.Prep(args.prep)
    with fits.open(args.embeddings, memmap=True) as h:
        rows = T.align(prep.targetid, np.asarray(h[1].data['TARGETID']).astype(np.int64))
        X = np.asarray(h[1].data['EMBEDDING'], dtype=np.float32)[rows]

    for n, seed, rate, path in T.pending_runs(args, prep, 'frozen', args.input):
        train, held, y = prep.parts(n, seed, rate)
        p_held, p_test, select, (selected, done) = run(X, y, train, held, prep.test, seed, dev)
        T.write_record(path, prep.y[prep.test], p_test, y[held], p_held, select,
                       method='frozen', input=args.input, N=n, seed=seed, flip_rate=rate,
                       n_train=len(train), selected_step=selected, total_steps=done)


if __name__ == '__main__':
    main()
