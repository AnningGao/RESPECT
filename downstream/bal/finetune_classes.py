#!/usr/bin/env python
"""Classifier of C IV absorption with three visually defined classes and two flags.

The pretrained encoder is fine-tuned on the rest-frame 1400-1600 A region with
the MLP head widened to five outputs. A softmax over the first three gives the
probabilities of the classes BAL, narrow and none. A sigmoid of the fourth
gives the probability of the at/redward flag, and a sigmoid of the fifth the
probability of the blend flag.

Loss: a class-weighted cross-entropy (the weights balance the three classes
in the training labels), plus a binary cross-entropy for each flag (positive
cases weighted by negatives / positives). The blend term uses only the BAL
spectra with a known blend flag. The three terms have equal weight.

Training: as the fine-tuned model of ``run_encoder.py`` (encoder learning
rate 1e-4, head 1e-3, weight decay 1e-2, batches of 64, warm-up + cosine),
with the forward passes in bfloat16. A fifth of the training labels of each
class is held out. Training stops when the class term of the loss on it has
not improved for 20 evaluations, and the best state is kept.

Fits, for each seed:
    full   trains on all labels and predicts every spectrum of the sample;
    0-4    trains without the labels of one fold and predicts those labels
           (out-of-fold prediction of the training spectra).
The final probabilities are the averages over the seeds.

Usage:
    python downstream/bal/finetune_classes.py --prep bal_prep --spectra spectra.fits \\
        --checkpoint respect_weights.pt --config config.yaml \\
        --labels labels.csv --out bal_classes [--test-labels test_labels.csv]

The label tables are CSV files that you supply (see README.md for the
format). Outputs in the directory ``--out``:
    seed{s}_{fit}.npz   predictions of one fit (the script skips a fit that exists)
    classes.fits        TARGETID, P_BAL, P_NARROW, P_NONE, P_AT_REDWARD, P_BLEND
                        of every spectrum of the sample
    out_of_fold.csv     the same columns for the training spectra with a fold

Memory and time: 18.7 GB of host memory for the spectra of the sample; about
15 min on one A100 GPU for 3 seeds x 6 fits with 1,450 labels.
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from astropy.table import Table

import training as T
from respect.downstream import CIV_WINDOW, load_model

CLASSES = ('BAL', 'narrow', 'none')
COLUMNS = ['P_BAL', 'P_NARROW', 'P_NONE', 'P_AT_REDWARD', 'P_BLEND']
ENCODER_LR = 1e-4
STOP_FRAC = 0.2


def split_labels(cls, fold, fit, seed):
    """Positions in the label table: (training, held out for stopping, left out by the fold)."""
    left_out = fold == fit if fit != 'full' else np.zeros(len(cls), bool)
    rng = np.random.default_rng(1000 * seed + (99 if fit == 'full' else fit))
    stop = np.zeros(len(cls), bool)
    for c in range(len(CLASSES)):
        i = np.flatnonzero(~left_out & (cls == c))
        stop[rng.choice(i, int(round(STOP_FRAC * len(i))), replace=False)] = True
    return np.flatnonzero(~stop & ~left_out), np.flatnonzero(stop), np.flatnonzero(left_out)


def probabilities(out):
    """(n, 5) array [P_BAL, P_NARROW, P_NONE, P_AT_REDWARD, P_BLEND] from the five outputs."""
    return torch.cat([torch.softmax(out[:, :3], 1), torch.sigmoid(out[:, 3:])], 1).cpu().numpy()


def print_agreement(name, p, labels):
    """Agreement of the most probable class with the labels of a table."""
    ok = np.array(CLASSES)[p[:, :3].argmax(1)] == labels['class'].to_numpy()
    top = np.sort(p[:, :3], 1)
    sure = top[:, -1] - top[:, -2] >= 0.5
    text = f'{name}: class agreement {ok.mean():.3f} on {len(ok)} spectra'
    if 'weight' in labels:
        text += f", weighted {np.average(ok, weights=labels['weight']):.3f}"
    print(text + f'; {ok[sure].mean():.3f} for the {sure.mean():.0%} with a margin >= 0.5')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--prep', required=True, help='output directory of prep.py (the sample)')
    ap.add_argument('--spectra', required=True, help='spectra FITS file (see README.md)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', required=True, help='YAML config of the model')
    ap.add_argument('--labels', required=True, help='CSV table of the training labels')
    ap.add_argument('--test-labels', help='CSV table of test labels; prints the agreement')
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--seeds', default='0,1,2', help='comma separated')
    ap.add_argument('--fits', default='full,0,1,2,3,4', help="comma separated: 'full' and folds")
    args = ap.parse_args()
    dev = 'cuda'
    os.makedirs(args.out, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(',')]
    fits = [f if f == 'full' else int(f) for f in args.fits.split(',')]
    amp = torch.autocast('cuda', dtype=torch.bfloat16)

    prep = T.Prep(args.prep)
    labels = pd.read_csv(args.labels)
    rows = T.align(labels['TARGETID'].to_numpy(np.int64), prep.targetid)
    cls = np.array([CLASSES.index(c) for c in labels['class']])
    fold = labels['fold'].to_numpy(float) if 'fold' in labels else np.full(len(labels), np.nan)
    blend_known = (cls == 0) & labels['blend'].notna().to_numpy()
    onehot = torch.eye(3, device=dev)[torch.as_tensor(cls, device=dev)]
    flag = torch.as_tensor(labels['at_redward'].to_numpy(np.float32), device=dev)
    blend = torch.as_tensor(labels['blend'].fillna(0).to_numpy(np.float32), device=dev)
    blend_known = torch.as_tensor(blend_known, device=dev)

    todo = [(s, f) for s in seeds for f in fits
            if not os.path.exists(os.path.join(args.out, f'seed{s}_{f}.npz'))]
    if todo:
        x = T.load_spectra(args.spectra, prep.row)
        z = torch.from_numpy(prep.z.astype(np.float32))
    for seed, fit in todo:
        i_train, i_stop, i_left = split_labels(cls, fold, fit, seed)
        class_weight = len(i_train) / (3 * onehot[i_train].sum(0).clamp(min=1))
        pos = lambda y: ((1 - y).sum() / y.sum().clamp(min=1)).clamp(min=1e-3)  # noqa: E731
        w_flag, w_blend = pos(flag[i_train]), pos(blend[i_train][blend_known[i_train]])

        torch.manual_seed(seed)
        encoder = load_model(args.checkpoint, args.config, projection_head=False)
        model = T.SpectrumClassifier(encoder, n_out=5, windows=list(CIV_WINDOW)).to(dev)
        opt = torch.optim.AdamW(T.param_groups(model, ENCODER_LR))

        def class_loss(out, i):
            return -(class_weight * onehot[i] * F.log_softmax(out[:, :3], 1)).sum(1).mean()

        def batch_loss(b):
            i = i_train[b.numpy()]
            with amp:
                out = model(x[rows[i]].to(dev), z[rows[i]].to(dev))
            out = out.float()
            m = blend_known[i]
            loss = class_loss(out, i) + F.binary_cross_entropy_with_logits(
                out[:, 3], flag[i], pos_weight=w_flag)
            if m.any():
                loss = loss + F.binary_cross_entropy_with_logits(
                    out[m, 4], blend[i][m], pos_weight=w_blend)
            return loss

        def stop_loss():
            with amp:
                out = T.predict(model, x, z, rows[i_stop])
            return float(class_loss(out, i_stop))

        selected, done = T.fit(model, opt, len(i_train), batch_loss, stop_loss,
                               T.encoder_plan(len(i_train), True), 'cosine', seed)
        scored = np.arange(len(prep.targetid)) if fit == 'full' else rows[i_left]
        with amp:
            p = probabilities(T.predict(model, x, z, scored))
        np.savez(os.path.join(args.out, f'seed{seed}_{fit}.npz'), targetid=prep.targetid[scored], p=p)
        print(f'seed {seed}, fit {fit}: {len(i_train)} training labels, {len(i_stop)} for stopping, '
              f'step {selected} of {done}', flush=True)
        del model, opt

    def mean_over_seeds(fits_of_seed, targetid):
        """Average over the seeds of the predictions for ``targetid``."""
        out = []
        for s in seeds:
            parts = [np.load(os.path.join(args.out, f'seed{s}_{f}.npz')) for f in fits_of_seed]
            tid = np.concatenate([d['targetid'] for d in parts])
            out.append(np.concatenate([d['p'] for d in parts])[T.align(targetid, tid)])
        return np.mean(out, 0)

    def write(path, targetid, p):
        t = Table({'TARGETID': targetid, **{c: p[:, k] for k, c in enumerate(COLUMNS)}})
        t.write(path, overwrite=True)
        print(f'-> {path}')

    if 'full' in fits:
        p = mean_over_seeds(['full'], prep.targetid)
        write(os.path.join(args.out, 'classes.fits'), prep.targetid, p)
        best = p[:, :3].argmax(1)
        top = np.sort(p[:, :3], 1)
        print(f'{len(p):,} spectra: ' + ', '.join(f'{(best == k).sum():,} {c}' for k, c in enumerate(CLASSES))
              + f'; {((best == 0) & (top[:, -1] - top[:, -2] < 0.1)).sum():,} BAL within 0.1 of the next class')
        if args.test_labels:
            test = pd.read_csv(args.test_labels)
            print_agreement('test labels', p[T.align(test['TARGETID'].to_numpy(np.int64), prep.targetid)], test)
    folds = [f for f in fits if f != 'full']
    if folds:
        scored = labels[np.isin(fold, folds)]
        p = mean_over_seeds(folds, scored['TARGETID'].to_numpy(np.int64))
        write(os.path.join(args.out, 'out_of_fold.csv'), scored['TARGETID'].to_numpy(np.int64), p)
        print_agreement('training labels, out of fold', p, scored)


if __name__ == '__main__':
    main()
