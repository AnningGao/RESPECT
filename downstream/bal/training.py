"""Shared parts of the BAL classification experiments.

- the output of ``prep.py``: the sample, the label subsets, the label flips
  (:class:`Prep`);
- the rules that are the same for every classifier: when the held-out fifth
  selects the model, the decision threshold, the test metrics;
- the MLP head, the encoder + head model, and the training loop with its
  schedules.

All row indices are positions in the sample of ``prep.py`` (sorted by
TARGETID).
"""

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score

from respect.builder import build_param_groups
from respect.downstream import apply_windows, native_wavelength, read_rows

MIN_PER_CLASS = 10      # spectra of each class that the held-out fifth needs to select a model
HEAD_LR = 1e-3          # learning rate of the head when the encoder trains too
WEIGHT_DECAY = 1e-2     # weight decay when the encoder trains too
EVAL_BATCH = 1024       # spectra per forward pass of the encoder outside training


# --------------------------------------------------------------------------
# Sample, label subsets, label flips
# --------------------------------------------------------------------------

class Prep:
    """The output directory of ``prep.py``."""

    def __init__(self, path):
        s = np.load(os.path.join(path, 'sample.npz'))
        self.targetid, self.row, self.z = s['targetid'], s['row'], s['z']
        self.y = s['y'].astype(np.int64)
        self.train = np.flatnonzero(s['split'] == 0)
        self.test = np.flatnonzero(s['split'] == 2)
        self.subsets = np.load(os.path.join(path, 'subsets.npz'))

    def sizes(self):
        """The numbers of labels: 32 to 131,072 in factors of 2, and the whole training set."""
        return [2 ** k for k in range(5, 18)] + [len(self.train)]

    def parts(self, n, seed, flip_rate=0.0):
        """The labels that a classifier may use for ``n`` labels and one seed.

        Returns ``(train, held, y)``: the rows that train the classifier, the
        held-out fifth, and the labels of the whole sample. With
        ``flip_rate > 0`` that fraction of the labels of each part is
        inverted. The test labels are never inverted.
        """
        sub = self.subsets[f'N{n}_seed{seed}'].astype(np.int64)
        held = self.subsets[f'N{n}_seed{seed}_held'].astype(np.int64)
        y = self.y.copy()
        for part in ('train', 'held') if flip_rate > 0 else ():
            order = self.subsets[f'N{n}_seed{seed}_flip_{part}']
            flipped = order[:int(round(flip_rate * len(order)))]
            y[flipped] = 1 - y[flipped]
        return sub[~np.isin(sub, held)], held, y


def add_run_arguments(ap):
    ap.add_argument('--prep', required=True, help='output directory of prep.py')
    ap.add_argument('--out', required=True, help='directory of the run records')
    ap.add_argument('--sizes', help='numbers of labels, comma separated (default: all 14)')
    ap.add_argument('--seeds', default='0,1,2,3,4', help='comma separated')
    ap.add_argument('--flip-rates',
                    help='label-flip experiment: fractions of inverted labels, comma separated '
                         '(the paper uses 0.01,0.02,0.05,0.1,0.2,0.3); not for the whole training set')


def pending_runs(args, prep, method, inp):
    """(n, seed, flip_rate, record path) of the requested runs that have no record yet."""
    sizes = [int(s) for s in args.sizes.split(',')] if args.sizes else prep.sizes()
    rates = [float(r) for r in args.flip_rates.split(',')] if args.flip_rates else [0.0]
    out = []
    for rate in rates:
        for n in sizes:
            for seed in (int(s) for s in args.seeds.split(',')):
                name = f'N{n}_seed{seed}' + (f'_flip{rate:g}' if rate > 0 else '')
                path = os.path.join(args.out, method, inp, name + '.json')
                if not os.path.exists(path):
                    out.append((n, seed, rate, path))
    return out


def align(targetid, table_targetid):
    """Rows of a table (any order) that hold the TARGETIDs ``targetid``."""
    order = np.argsort(table_targetid)
    pos = np.searchsorted(table_targetid[order], targetid).clip(max=len(order) - 1)
    rows = order[pos]
    if not (table_targetid[rows] == targetid).all():
        raise ValueError('the table does not hold every spectrum of the sample')
    return rows


# --------------------------------------------------------------------------
# Rules that are the same for every classifier
# --------------------------------------------------------------------------

def positive_weight(y_train):
    """Weight of the positive class in the loss: negatives / positives in the training part."""
    n_pos = max(int(y_train.sum()), 1)
    return max(len(y_train) - n_pos, 1) / n_pos


def selects(y_held):
    """True if the held-out fifth is large enough to select the model and the threshold.

    It needs at least 10 spectra of each class. On the grid of the paper this
    is the case for 256 labels or more.
    """
    n_pos = int(np.sum(y_held))
    return n_pos >= MIN_PER_CLASS and len(y_held) - n_pos >= MIN_PER_CLASS


def balanced_weights(y):
    """Weights that give the two classes equal total weight."""
    y = np.asarray(y).astype(int)
    n_pos = max(int(y.sum()), 1)
    n_neg = max(len(y) - n_pos, 1)
    return np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)


def choose_threshold(y_held, p_held, select=True):
    """The threshold with the largest balanced F1 on the held-out fifth; 0.5 without selection."""
    if not select or int(np.sum(y_held)) < 2:
        return 0.5
    prec, rec, thr = precision_recall_curve(y_held, p_held, sample_weight=balanced_weights(y_held))
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return float(thr[int(np.nanargmax(f1[:-1]))])


def test_metrics(y, p, threshold):
    """ROC AUC, and the F1 of the positive class with the two classes at equal total weight."""
    pred = (np.asarray(p) >= threshold).astype(int)
    return dict(test_roc_auc=float(roc_auc_score(y, p)),
                test_balanced_f1=float(f1_score(y, pred, sample_weight=balanced_weights(y),
                                                zero_division=0)))


def write_record(path, y_test, p_test, y_held, p_held, select, **fields):
    """Choose the threshold, compute the test metrics and write the record of one run."""
    thr = choose_threshold(y_held, p_held, select)
    rec = dict(fields, n_held=len(y_held), n_test=len(y_test), selection=bool(select),
               threshold=thr, **test_metrics(y_test, p_test, thr))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(rec, fh, indent=1)
    print(f"{rec['method']} {rec['input']} N={rec['N']} seed={rec['seed']} flip={rec['flip_rate']:g}: "
          f"test ROC AUC {rec['test_roc_auc']:.4f}, balanced F1 {rec['test_balanced_f1']:.4f}",
          flush=True)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

class MLPHead(nn.Module):
    """MLP with hidden layers of 256 and 128 units, batch normalization, ReLU and dropout 0.2.

    The output is (B,) for one output and (B, n_out) for more.
    """

    def __init__(self, d_in, n_out=1):
        super().__init__()
        layers = []
        for h in (256, 128):
            layers += [nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2)]
            d_in = h
        self.net = nn.Sequential(*layers, nn.Linear(d_in, n_out))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SpectrumClassifier(nn.Module):
    """The encoder with an MLP head on its CLS embedding.

    Args:
        encoder: a SpectrumTransformer.
        n_out: number of outputs of the head.
        windows: optional rest-frame (lo, hi) windows; the flux and the error
            outside them are set to 0, so the encoder drops those tokens.
    """

    def __init__(self, encoder, n_out=1, windows=None):
        super().__init__()
        self.encoder = encoder
        self.head = MLPHead(encoder.d_model, n_out)
        self.windows = windows

    def forward(self, x, z):
        if self.windows is not None:
            x = apply_windows(x, native_wavelength(self.encoder), z, self.windows)
        return self.head(self.encoder(x, z)[:, 0])


def param_groups(model, encoder_lr):
    """AdamW groups of a SpectrumClassifier: no weight decay on biases, norms and the CLS token."""
    groups = []
    for part, lr in ((model.encoder, encoder_lr), (model.head, HEAD_LR)):
        for g in build_param_groups(part, WEIGHT_DECAY)[0]:
            groups.append(dict(g, lr=lr))
    return groups


def load_spectra(spectra_file, rows, chunk=8192):
    """The spectra of the file rows ``rows`` as a (n, 2, L) float32 tensor in host memory.

    The whole sample of the paper (300,728 spectra) takes 18.7 GB.
    """
    order = np.argsort(rows)                       # read the file from front to back
    x = None
    for s in range(0, len(rows), chunk):
        j = order[s:s + chunk]
        part = read_rows(spectra_file, rows[j])
        if x is None:
            x = torch.empty((len(rows),) + part.shape[1:], dtype=torch.float32)
        x[j] = torch.from_numpy(part)
        print(f'  read {s + len(j):,} / {len(rows):,} spectra', flush=True)
    return x


@torch.no_grad()
def predict(model, x, z, rows):
    """Outputs of a SpectrumClassifier (eval mode) for the rows ``rows`` of the host arrays x, z."""
    dev = next(model.parameters()).device
    rows = torch.as_tensor(rows)
    return torch.cat([model(x[r].to(dev), z[r].to(dev)).float() for r in rows.split(EVAL_BATCH)])


# --------------------------------------------------------------------------
# Schedules and the training loop
# --------------------------------------------------------------------------

def steps_per_epoch(n, batch):
    """Batches per epoch; a last batch of one spectrum is skipped (batch normalization)."""
    return n // batch + (1 if n % batch >= 2 else 0)


def encoder_plan(n_train, select):
    """Schedule of the fine-tuned and from-scratch models.

    Batches of 64. The horizon H is 200 epochs, clipped to 2,000 - 100,000
    steps. The learning rate rises linearly over the first 5 % of H and then
    follows a cosine to 0. The model is evaluated every epoch or every 20
    steps, whichever is longer, but not in the warm-up. Training stops after
    20 evaluations without improvement. Without selection: 2,000 steps.
    """
    batch = min(64, n_train)
    s = steps_per_epoch(n_train, batch)
    H = int(np.clip(200 * s, 2000, 100000)) if select else 2000
    return dict(batch_size=batch, H=H, warmup=math.ceil(0.05 * H), eval_every=max(s, 20),
                patience=20)


def frozen_plan(n_train, select):
    """Schedule of the head on the frozen embedding.

    Batches of up to 2,048, at most 200 epochs, one evaluation per epoch,
    stop after 20 evaluations without improvement. Without selection: 2,000
    steps.
    """
    batch = min(2048, n_train)
    s = steps_per_epoch(n_train, batch)
    return dict(batch_size=batch, H=200 * s if select else 2000, warmup=0, eval_every=s,
                patience=20)


def lr_factor(plan, schedule):
    """Learning-rate factor per step: 'constant', or 'cosine' after the linear warm-up of the plan."""
    H, w = plan['H'], plan['warmup']
    if schedule == 'constant':
        return lambda t: 1.0

    def f(t):
        if t < w:
            return (t + 1) / w
        return 0.5 * (1.0 + math.cos(math.pi * min(t - w, H - w) / max(H - w, 1)))
    return f


def held_out_loss(logits, y_held, pos_weight):
    """Function that returns the class-weighted loss of ``logits()`` on the held-out fifth."""
    y = torch.as_tensor(np.asarray(y_held), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
    return lambda: float(lossf(logits().float().cpu(), y))


def fit(model, opt, n_train, batch_loss, evaluate, plan, schedule, seed):
    """Train a model with one optimizer step per batch.

    Each epoch is a new random order of the ``n_train`` training rows, cut
    into batches. ``batch_loss(b)`` returns the loss of the batch ``b``
    (positions in the training rows). If ``evaluate`` is given, it returns
    the loss to minimize: the model is evaluated on the schedule of ``plan``
    and the best state is restored at the end. If it is None, training runs
    for H steps and keeps the last state.

    Returns:
        (selected step, steps done). The model is in eval mode.
    """
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor(plan, schedule))
    gen = torch.Generator().manual_seed(seed)
    batch, H = plan['batch_size'], plan['H']
    best = best_state = None
    best_step = bad = step = 0
    stop = False
    while step < H and not stop:
        perm = torch.randperm(n_train, generator=gen)
        for i in range(0, n_train, batch):
            b = perm[i:i + batch]
            if len(b) < 2:
                continue
            model.train()
            opt.zero_grad(set_to_none=True)
            batch_loss(b).backward()
            opt.step()
            sched.step()
            step += 1
            if (evaluate is not None and step >= plan['warmup']
                    and (step % plan['eval_every'] == 0 or step == H)):
                model.eval()
                with torch.no_grad():
                    loss = evaluate()
                if best is None or loss < best:
                    best, best_step, bad = loss, step, 0
                    best_state = {k: v.detach().to('cpu', copy=True)
                                  for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    stop = bad >= plan['patience']
            if step >= H or stop:
                break
    if evaluate is None:
        best_step = step
    else:
        model.load_state_dict(best_state)
    model.eval()
    return best_step, step
