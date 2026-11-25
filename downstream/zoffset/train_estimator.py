#!/usr/bin/env python
"""Step 4: train the offset estimator in five folds (GPU).

The estimator is a small MLP. Its input is a unit embedding made at a redshift
z' and ln(1 + z'). Its output is the error d of z' in units of 1000 km/s
(positive: z' is too high). Two loss terms, both with the Huber function h
(quadratic below 300 km/s):

  shift consistency  mean over all spectra and all pairs k < l of
                     h[(d_k - d_l) - (delta_k - delta_l)]
  anchor             sum_i w_i sum_k h(d_ik - delta_ik) / (4 sum_i w_i),
                     w_i = redshift weight of anchor i, 0 for other spectra

Folds: fold f trains on the spectra of the other four folds. A random 10 % of
them is set aside; its anchors are the validation set for early stopping
(patience 5 epochs, at most 400 epochs). Each spectrum is then predicted by
the model that did not train on it. The spectra of ``EXCLUDED`` (see
build_population.py) are in no training set; they get the mean prediction of
the five models.

Usage:
    python downstream/zoffset/train_estimator.py --population population.fits \\
        --embeddings embeddings.npy --anchors anchors.npz \\
        --out predictions.npz --out-models estimator_models.pt

Outputs:
    predictions.npz       targetid; P (N, 4): out-of-fold prediction of d in km/s at
                          the four redshifts (column 0 = the catalog redshift)
    estimator_models.pt   list of the five state dicts of ``Estimator``

Time: about 2 min on one A100 GPU.
"""

import argparse

import numpy as np
import torch
import torch.nn as nn

import lib

UNIT = 1000.0                  # km/s per unit of the model output
HUBER = 0.3                    # Huber threshold: 300 km/s
BATCH = 4096                   # spectra per step (4 embeddings each)
PATIENCE, MAX_EPOCHS = 5, 400


class Estimator(nn.Module):
    """MLP: (embedding, ln(1 + z')) -> redshift error in units of 1000 km/s."""

    def __init__(self, d_in):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, e, lz):
        return self.net(torch.cat([e, lz[..., None]], -1))[..., 0]


def huber(x):
    return nn.functional.huber_loss(x, torch.zeros_like(x), reduction='none', delta=HUBER)


def consistency_loss(pred, delta):
    """Two predictions for one spectrum must differ by the difference of their shifts."""
    i, j = torch.triu_indices(pred.shape[1], pred.shape[1], 1, device=pred.device)
    return huber((pred[:, i] - pred[:, j]) - (delta[:, i] - delta[:, j])).mean()


def loss_fn(model, b, T):
    """Anchor loss + consistency loss of the population rows ``b``."""
    pred = model(T['E'][b], T['lz'][b])                    # (B, 4)
    delta, w = T['delta'][b], T['w'][b]
    anchor = (w[:, None] * huber(pred - delta)).sum() / (w.sum() * pred.shape[1]).clamp_min(1e-9)
    return anchor + consistency_loss(pred, delta)


@torch.no_grad()
def predict(model, E, lz):
    """Predicted redshift error in km/s."""
    model.eval()
    out = torch.cat([model(E[s:s + 65536], lz[s:s + 65536]) for s in range(0, len(E), 65536)])
    return (out * UNIT).cpu().numpy()


def train_fold(T, train, val, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Estimator(T['E'].shape[-1] + 1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, bad, n_epochs = np.inf, None, 0, 0
    val = torch.as_tensor(val, device=device)
    for _ in range(MAX_EPOCHS):
        model.train()
        order = torch.as_tensor(rng.permutation(train), device=device)
        for s in range(0, len(order), BATCH):
            loss = loss_fn(model, order[s:s + BATCH], T)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([loss_fn(model, val[s:s + BATCH], T).item() for s in range(0, len(val), BATCH)]))
        n_epochs += 1
        if val_loss < best - 1e-5:
            best, bad = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, n_epochs, best


def load_tensors(pop, embeddings, device):
    """Embeddings, ln(1 + z') and shifts (in model units) of the whole population, on the device."""
    def t(x):
        return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32, device=device)
    return dict(E=t(np.load(embeddings)), lz=t(np.log1p(lib.shift_z(pop['Z'][:, None], pop['SHIFT']))),
                delta=t(pop['SHIFT'] / UNIT))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--population', required=True, help='output of build_population.py')
    ap.add_argument('--embeddings', required=True, help='output of embed_shifts.py')
    ap.add_argument('--anchors', required=True, help='output of ruler.py')
    ap.add_argument('--out', required=True, help='output npz file with the predictions')
    ap.add_argument('--out-models', required=True, help='output file with the five fold models')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    pop, _, _ = lib.read_population(args.population)
    A = np.load(args.anchors)
    assert np.array_equal(A['targetid'], pop['TARGETID']), 'the anchors do not match the population'
    fold, excluded = pop['FOLD'], pop['EXCLUDED']
    anchor = A['anchor'] & ~excluded
    T = load_tensors(pop, args.embeddings, args.device)
    T['w'] = torch.as_tensor(np.where(anchor, A['weight'], 0.0), dtype=torch.float32, device=args.device)
    print(f'{len(fold):,} spectra, {anchor.sum():,} anchors', flush=True)

    P = np.full((len(fold), lib.N_SHIFTS), np.nan, np.float32)
    P_excluded = np.zeros((excluded.sum(), lib.N_SHIFTS), np.float32)
    ex = np.flatnonzero(excluded)
    models = []
    for f in range(lib.N_FOLDS):
        rng = np.random.default_rng(lib.SEED + f)
        perm = rng.permutation(np.flatnonzero((fold != f) & ~excluded))
        n_val = len(perm) // 10
        val, train = perm[:n_val], perm[n_val:]
        model, n_epochs, best = train_fold(T, train, val[anchor[val]], lib.SEED + 10 * f, args.device)
        models.append({k: v.cpu() for k, v in model.state_dict().items()})
        test = np.flatnonzero((fold == f) & ~excluded)
        P[test] = predict(model, T['E'][test], T['lz'][test])
        if len(ex):
            P_excluded += predict(model, T['E'][ex], T['lz'][ex]) / lib.N_FOLDS
        print(f'  fold {f}: {n_epochs} epochs, best validation loss {best:.4f}', flush=True)
    P[excluded] = P_excluded

    np.savez(args.out, targetid=pop['TARGETID'], P=P)
    torch.save(models, args.out_models)
    strict = pop['ANCHOR']
    print(f'strict anchors, catalog redshift: median {np.median(P[strict, 0]):+.1f}, '
          f'NMAD {lib.nmad(P[strict, 0]):.1f} km/s')
    print(f'-> {args.out}, {args.out_models}')


if __name__ == '__main__':
    main()
