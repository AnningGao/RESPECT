#!/usr/bin/env python
"""BAL classifiers that train the encoder: fine-tuned, and from scratch.

Both use the encoder of the released model with the MLP head on its CLS
embedding, trained end to end:

    finetuned   the encoder starts from the pretrained weights; its learning
                rate is 1e-4;
    scratch     the encoder starts from random weights (it keeps the
                wavelength grid and the normalization of the positional
                encoding of the checkpoint); its learning rate is 1e-3.

Common settings: AdamW, head learning rate 1e-3, weight decay 1e-2 (not on
biases, normalization parameters and the CLS token), batches of 64, single
precision, class-weighted binary cross-entropy, no augmentation, and the
schedule of ``training.encoder_plan``. If the held-out fifth can select the
model (see ``training.selects``), the state with the lowest held-out loss is
kept. If not, the model trains for 2,000 steps and its last state is kept.

Usage:
    python downstream/bal/run_encoder.py --prep bal_prep --spectra spectra.fits \\
        --checkpoint respect_weights.pt --config config.yaml \\
        --method finetuned --input civ --out bal_runs

Output: one JSON record per run in ``<out>/<method>/<input>/``.

Memory and time: the script keeps the spectra of the sample in host memory
(18.7 GB) and moves each batch to the GPU. One step takes about 0.1 s or less
on an A100 or H100 GPU. For the paper, all sizes and seeds of one method and
one input took 20-27 GPU-hours on an H100 GPU; a run with the whole training
set took about 2 hours. Divide the work with ``--sizes`` and ``--seeds``.
"""

import argparse

import numpy as np
import torch
import torch.nn as nn

import training as T
from respect.downstream import CIV_WINDOW, load_model

ENCODER_LR = {'finetuned': 1e-4, 'scratch': 1e-3}
WINDOWS = {'civ': list(CIV_WINDOW), 'whole': None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    T.add_run_arguments(ap)
    ap.add_argument('--spectra', required=True, help='spectra FITS file (see README.md)')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--config', required=True, help='YAML config of the model')
    ap.add_argument('--method', required=True, choices=sorted(ENCODER_LR))
    ap.add_argument('--input', required=True, choices=sorted(WINDOWS),
                    help='civ: rest-frame 1400-1600 A; whole: the whole spectrum')
    args = ap.parse_args()
    dev = 'cuda'

    prep = T.Prep(args.prep)
    todo = T.pending_runs(args, prep, args.method, args.input)
    if not todo:
        return
    x = T.load_spectra(args.spectra, prep.row)
    z = torch.from_numpy(prep.z.astype(np.float32))

    for n, seed, rate, path in todo:
        train, held, y = prep.parts(n, seed, rate)
        select = T.selects(y[held])
        pos_weight = T.positive_weight(y[train])
        y_t = torch.as_tensor(y, dtype=torch.float32)

        torch.manual_seed(seed)
        encoder = load_model(args.checkpoint, args.config, pretrained=args.method == 'finetuned',
                             projection_head=False)
        model = T.SpectrumClassifier(encoder, windows=WINDOWS[args.input]).to(dev)
        opt = torch.optim.AdamW(T.param_groups(model, ENCODER_LR[args.method]))
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=dev))

        def batch_loss(b):
            r = train[b.numpy()]
            return lossf(model(x[r].to(dev), z[r].to(dev)), y_t[r].to(dev))

        evaluate = (T.held_out_loss(lambda: T.predict(model, x, z, held), y[held], pos_weight)
                    if select else None)
        selected, done = T.fit(model, opt, len(train), batch_loss, evaluate,
                               T.encoder_plan(len(train), select), 'cosine', seed)
        p_held, p_test = (torch.sigmoid(T.predict(model, x, z, r)).cpu().numpy()
                          for r in (held, prep.test))
        T.write_record(path, prep.y[prep.test], p_test, y[held], p_held, select,
                       method=args.method, input=args.input, N=n, seed=seed, flip_rate=rate,
                       n_train=len(train), selected_step=selected, total_steps=done)
        del model, opt


if __name__ == '__main__':
    main()
