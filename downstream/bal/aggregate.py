#!/usr/bin/env python
"""Results of the label-efficiency experiment from the run records.

Reads the JSON records of ``run_frozen.py``, ``run_encoder.py`` and
``run_pca.py`` and computes, for each method, input, number of labels and
flip rate, the mean and the standard deviation over the seeds of the test
ROC AUC and of the balanced F1. It then prints the numbers of the paper:

- the number of labels at which each method reaches a test ROC AUC of 0.90
  (C IV input; linear interpolation of the mean curve in log N);
- the number of labels at which training from scratch overtakes the frozen
  embedding;
- the table for 1,024 labels, 8,192 labels and the whole training set, for
  both inputs;
- the test ROC AUC against the fraction of inverted labels.

Usage:
    python downstream/bal/aggregate.py --runs bal_runs

Outputs in the directory ``--runs``: ``aggregate.csv`` (one row per method,
input, N and flip rate) and ``summary.json`` (labels for ROC AUC 0.90, the
crossing).
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

METHODS = ('frozen', 'finetuned', 'scratch', 'pca')
METRICS = ['test_roc_auc', 'test_balanced_f1']
TARGET = 0.90


def load_records(runs_dir):
    files = glob.glob(os.path.join(runs_dir, '*', '*', 'N*_seed*.json'))
    return pd.DataFrame([json.load(open(f)) for f in files])


def aggregate(df):
    """Mean and standard deviation over the seeds for each (method, input, N, flip_rate)."""
    g = df.groupby(['method', 'input', 'N', 'flip_rate'])
    out = g[METRICS].agg(['mean', 'std'])
    out.columns = [f'{m}_{s}' for m, s in out.columns]
    out['n_seeds'] = g.size()
    return out.reset_index()


def first_reach(n, auc, target=TARGET):
    """N at which a mean curve first reaches ``target`` (linear interpolation in log N)."""
    n, auc = np.asarray(n, float), np.asarray(auc, float)
    above = np.flatnonzero(auc >= target)
    if len(above) == 0:
        return None
    i = above[0]
    if i == 0:
        return float(n[0])
    t = (target - auc[i - 1]) / (auc[i] - auc[i - 1])
    return float(10 ** (np.log10(n[i - 1]) + t * (np.log10(n[i]) - np.log10(n[i - 1]))))


def crossing(n, a, b):
    """First N at which curve ``a`` stops being above curve ``b`` (linear interpolation in log N)."""
    n, d = np.asarray(n, float), np.asarray(a, float) - np.asarray(b, float)
    for i in range(len(n) - 1):
        if d[i] > 0 >= d[i + 1]:
            t = d[i] / (d[i] - d[i + 1])
            return float(10 ** (np.log10(n[i]) + t * (np.log10(n[i + 1]) - np.log10(n[i]))))
    return None


def summarize(agg):
    """The numbers of the paper from the aggregate table, as a dict; prints them."""
    clean = agg[agg.flip_rate == 0]
    civ = {m: d.sort_values('N') for m, d in clean[clean.input == 'civ'].groupby('method')}
    out = {'labels_for_roc_auc_0.90': {m: first_reach(d.N, d.test_roc_auc_mean) for m, d in civ.items()}}
    print(f'Labels for a test ROC AUC of {TARGET} (C IV input):')
    for m, n in out['labels_for_roc_auc_0.90'].items():
        print(f'  {m:<10} ' + ('not reached' if n is None else f'{n:,.0f}'))
    if 'frozen' in civ and 'scratch' in civ:
        both = civ['frozen'].merge(civ['scratch'], on='N', suffixes=('_frozen', '_scratch'))
        out['frozen_scratch_crossing'] = crossing(both.N, both.test_roc_auc_mean_frozen,
                                                  both.test_roc_auc_mean_scratch)
        if out['frozen_scratch_crossing']:
            print(f"From scratch overtakes the frozen embedding at {out['frozen_scratch_crossing']:,.0f} labels")

    print('\nTest ROC AUC / balanced F1 (mean over the seeds):')
    table = clean[clean.N.isin([1024, 8192, clean.N.max()])]
    for (inp, n), d in table.groupby(['input', 'N']):
        d = d.set_index('method')
        print(f'  {inp:<5} {n:>7,}  ' + '  '.join(
            f'{m} {d.test_roc_auc_mean[m]:.3f} / {d.test_balanced_f1_mean[m]:.3f}'
            for m in METHODS if m in d.index))

    flips = agg[agg.groupby(['method', 'input', 'N']).flip_rate.transform('max') > 0]
    if len(flips):
        print('\nTest ROC AUC against the fraction of inverted labels:')
        for (m, inp, n), d in flips.groupby(['method', 'input', 'N']):
            print(f'  {m:<10} {inp:<5} {n:>7,}  ' + '  '.join(
                f'{r.flip_rate:g}: {r.test_roc_auc_mean:.3f}' for r in d.sort_values('flip_rate').itertuples()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', required=True, help='directory of the run records')
    args = ap.parse_args()
    agg = aggregate(load_records(args.runs))
    agg.to_csv(os.path.join(args.runs, 'aggregate.csv'), index=False)
    with open(os.path.join(args.runs, 'summary.json'), 'w') as fh:
        json.dump(summarize(agg), fh, indent=1)


if __name__ == '__main__':
    main()
