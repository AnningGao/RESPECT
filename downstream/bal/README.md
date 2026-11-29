# BAL classification

This directory reproduces Section 5 of the paper, "BAL Classification".

- **Label efficiency (Section 5.1).** Four classifiers learn the catalog label `AI_CIV > 0`
  from 32 to 210,508 labels: an MLP on the frozen embedding, the encoder fine-tuned end to
  end, the same architecture trained from scratch, and a logistic regression on 20 principal
  components (PCA baseline). The scripts give the curves of Figure 5a, the label-flip curves
  of Figure 5b, and Table 1.
- **Visually defined classes (Section 5.2).** The encoder is fine-tuned to predict three
  classes of C IV absorption (BAL, narrow, none) and two flags (at/redward, blend) from
  inspected labels. The script gives the three class probabilities of the data release.

The scripts compute numbers and write them to files. They make no figures.

## Numbers that the scripts reproduce

| Quantity | Paper |
|---|---|
| BAL sample; fraction with `AI_CIV > 0` | 300,728 spectra; 28.1 % |
| Training / validation / test spectra | 210,508 / 45,110 / 45,110 |
| Labels for a test ROC AUC of 0.90: fine-tuned / frozen / from scratch | about 190 / 380 / 1,250 |
| From scratch overtakes the frozen embedding | above about 9,100 labels |
| Test ROC AUC with 1,024 labels (C IV region): frozen / fine-tuned / from scratch / PCA | 0.919 / 0.946 / 0.894 / 0.809 |
| The same with 30 % of the labels inverted: frozen / fine-tuned / from scratch | 0.840 / 0.818 / 0.727 |
| Three-class classifier: agreement with the 300 test labels | 87.0 % |
| Three-class classifier: spectra assigned to BAL | 55,240 (18.4 %) |

The frozen classifier and the PCA baseline reproduce the paper values to better than 0.001.
The fine-tuned and from-scratch models reproduce them within the scatter between seeds (about
0.01 at 1,024 labels). On a GPU, two executions of these models with the same seed do not
give identical results.

## Inputs

- **Spectra file** in the format of the repository README (HDU 1 catalog, HDU 2 wavelength,
  HDU 3 flux, HDU 4 inverse variance). The catalog must also hold these columns of the DESI
  DR1 quasar and BAL catalogs:

  | Column | Use |
  |---|---|
  | `TARGETID`, `Z`, `SNR` | identifier, redshift, S/N of the spectrum |
  | `ZWARN` | redshift warning of the pipeline; the sample keeps `ZWARN == 0` |
  | `AI_CIV` | absorption index of the DESI BAL catalog; the label is `AI_CIV > 0` |

- **Model weights and config**: `respect_weights.pt` and `config.yaml`.
- **Inspected labels** (Section 5.2 only). The repository does not contain them. Supply your
  own tables in the format below.

### Label table for `finetune_classes.py`

A CSV file with one row for each inspected spectrum. Each spectrum must be in the BAL sample.

| Column | Values |
|---|---|
| `TARGETID` | identifier of the spectrum |
| `class` | `BAL`, `narrow` or `none` |
| `at_redward` | 1 if the spectrum has absorption at or redward of the C IV line center, else 0 |
| `blend` | for a `BAL` spectrum: 1 if the trough is a blend of narrow lines, else 0. Leave it empty if you did not record the flag or if the class is not `BAL`. |
| `fold` (optional) | 0 to 4: the fold of the spectrum for the out-of-fold prediction. Leave it empty for a spectrum that is always in the training set. |
| `weight` (optional, test table only) | weight of the spectrum for the weighted agreement |

Example:

```
TARGETID,class,at_redward,blend,fold
39627700000000001,BAL,0,1,3
39627700000000002,narrow,1,,0
39627700000000003,none,0,,
```

The paper uses 1,450 training labels of one inspector. 1,000 of them have a fold. The fold
of a spectrum is `numpy.random.default_rng(0).integers(0, 5, 300728)` at its position in the
BAL sample sorted by `TARGETID`. The 300 test labels are in a second table of the same format.

The data release holds the two tables of the paper in this format:
`respect_desi_dr1_vi_bal_train.csv` and `respect_desi_dr1_vi_bal_test.csv`. They have two more
columns, `Z` and `SNR`, which the script does not use. The training table has no `fold`
column. Run the script with `--fits full` for it: the other fits are for the out-of-fold
prediction, which needs the folds.

## Commands

Run the commands from the root of the repository.

```bash
# 1. Sample, split, label subsets, label flips, input of the PCA baseline (CPU, 2-10 min)
python downstream/bal/prep.py --spectra spectra.fits --out bal_prep

# 2. Embeddings for the frozen classifier (GPU, 4 min each)
for region in civ whole; do
    python downstream/embed.py --checkpoint respect_weights.pt --config config.yaml \
        --spectra spectra.fits --out emb_$region.fits --region $region \
        --snr-min 3 --z-min 1.6 --zwarn0
done

# 3. Frozen classifier (GPU, 5 min each)
python downstream/bal/run_frozen.py --prep bal_prep --embeddings emb_civ.fits --input civ --out bal_runs
python downstream/bal/run_frozen.py --prep bal_prep --embeddings emb_whole.fits --input whole --out bal_runs

# 4. PCA baseline (CPU, 5 min)
python downstream/bal/run_pca.py --prep bal_prep --out bal_runs

# 5. Fine-tuned and from-scratch models (GPU, 20-27 hours for each method and input)
for method in finetuned scratch; do
    for input in civ whole; do
        python downstream/bal/run_encoder.py --prep bal_prep --spectra spectra.fits \
            --checkpoint respect_weights.pt --config config.yaml \
            --method $method --input $input --out bal_runs
    done
done

# 6. Label-flip experiment (C IV input): add --flip-rates to the commands of steps 3 to 5
python downstream/bal/run_frozen.py --prep bal_prep --embeddings emb_civ.fits --input civ \
    --out bal_runs --sizes 1024 --flip-rates 0.01,0.02,0.05,0.1,0.2,0.3
python downstream/bal/run_pca.py --prep bal_prep --out bal_runs \
    --sizes 1024 --flip-rates 0.01,0.02,0.05,0.1,0.2,0.3
python downstream/bal/run_encoder.py --prep bal_prep --spectra spectra.fits \
    --checkpoint respect_weights.pt --config config.yaml --method finetuned --input civ \
    --out bal_runs --sizes 1024 --flip-rates 0.01,0.02,0.05,0.1,0.2,0.3      # also: scratch

# 7. Means over the seeds and the numbers of the paper (CPU, seconds)
python downstream/bal/aggregate.py --runs bal_runs

# 8. Three-class classifier (GPU, 15 min)
python downstream/bal/finetune_classes.py --prep bal_prep --spectra spectra.fits \
    --checkpoint respect_weights.pt --config config.yaml \
    --labels labels.csv --test-labels test_labels.csv --out bal_classes
```

Each run script writes one record for each run and skips a run that has a record. Thus you
can stop a script and start it again, and you can divide the work between jobs with `--sizes`
and `--seeds`. The paper uses seeds 0 to 4 (0 to 2 for the fine-tuned model with the
whole-spectrum input) and, for the label flips of the fine-tuned and from-scratch models,
1,024, 8,192 and 32,768 labels.

## Outputs

| File | Content |
|---|---|
| `bal_prep/sample.npz` | the BAL sample sorted by `TARGETID`: `targetid`, `row` (row in the spectra file), `z`, `snr`, `y` (label), `split` (0 training, 1 validation, 2 test) |
| `bal_prep/subsets.npz` | for each number of labels N and seed s: `N{N}_seed{s}` (label subset), `N{N}_seed{s}_held` (held-out fifth), `N{N}_seed{s}_flip_train` and `N{N}_seed{s}_flip_held` (flip orders). The values are positions in the sample. |
| `bal_prep/civ_window.npz` | input of the PCA baseline: `flux` (n, 400), `usable` (n,) |
| `bal_runs/<method>/<input>/N{N}_seed{s}[_flip{rate}].json` | record of one run: test ROC AUC, balanced F1, threshold, numbers of spectra, selected step. Methods: `frozen`, `finetuned`, `scratch`, `pca`. |
| `bal_runs/aggregate.csv` | mean and standard deviation over the seeds for each method, input, N and flip rate |
| `bal_runs/summary.json` | labels for a ROC AUC of 0.90, and the crossing of the frozen and from-scratch curves |
| `bal_classes/classes.fits` | `TARGETID`, `P_BAL`, `P_NARROW`, `P_NONE`, `P_AT_REDWARD`, `P_BLEND` for every spectrum of the sample (average of the seeds) |
| `bal_classes/out_of_fold.csv` | the same columns for the training spectra that have a fold |

## Method in brief

- **Label subsets.** For each N and seed, `prep.py` draws a stratified subset of the training
  spectra. A stratified fifth of the subset is held out for model selection and never trains
  a classifier. The number of labels N includes this fifth. All classifiers use the same
  subsets.
- **Model selection.** If the held-out fifth has at least 10 spectra of each class, the
  classifier keeps the state with the lowest class-weighted loss on it, and the threshold is
  the one with the largest balanced F1 on it. If not, the classifier trains for 2,000 steps,
  keeps its last state, and uses the threshold 0.5.
- **Metrics.** Test ROC AUC, and balanced F1: the F1 of the positive class with the test
  spectra weighted so that the two classes have equal total weight.
- **Label flips.** A flip rate f inverts the labels of a fraction f of the training part and
  of the held-out fifth. The flipped spectra are the same for every classifier, and a larger
  rate flips a superset. The test labels are never inverted.

## Compute cost

| Step | Cost |
|---|---|
| `prep.py` | 2 to 10 min on one CPU core (it reads all spectra of the sample once) |
| `run_frozen.py`, `run_pca.py` | minutes |
| `run_encoder.py` | 19 GB of host memory. For the paper, all sizes and seeds took about 90 GPU-hours on an H100 GPU for the two methods and the two inputs, and the label flips about 25 GPU-hours more. A run with 1,024 labels takes 1 to 2 min. |
| `finetune_classes.py` | 19 GB of host memory; about 15 min on an A100 GPU for 3 seeds x 6 fits with 1,450 labels (one seed takes 3 to 4 min) |

`run_encoder.py` and `finetune_classes.py` keep the spectra of the sample in host memory and
move each batch to the GPU. A GPU with 40 GB of memory is sufficient.

## Differences from the paper text

The code produced the numbers of the paper. Where the text and the code differ, the code is
the reference.

1. **Redshift range.** The text gives 1.6 <= z < 5 for the BAL sample. The code has no upper
   limit. The largest redshift of the sample is 4.74, so the result is the same.
2. **"With 256 labels or more".** The code uses the rule "at least 10 spectra of each class
   in the held-out fifth". On the grid of the paper the two rules agree.
3. **Frozen classifier with fewer than 256 labels.** The text gives a constant learning rate.
   In this case the head trains for 2,000 steps on the full batch with a cosine decay of the
   learning rate to zero.
4. **PCA baseline.** The baseline does not follow the 256-label rule: it selects the
   regularization strength (lowest class-weighted log-loss) and the threshold on the held-out
   fifth for every N. The text also does not give these details: the window is resampled to
   400 log-spaced pixels with linear interpolation over invalid pixels; the principal
   component scores are standardized; spectra with more than 30 % invalid pixels in the
   window are left out (8 spectra, of which 1 is in the test set, so the test set of the
   baseline has 45,109 spectra).
5. **Validation set.** The split has 45,110 validation spectra, but no reported number uses
   them. Model selection uses only the held-out fifth of each label subset.
6. **Label flips.** The caption of Figure 5b gives the "fraction of inverted training
   labels". The flips are applied to the training part and to the held-out fifth.
7. **"Differ only in how the encoder is treated".** The frozen classifier also has its own
   head recipe (weight decay 1e-4 on all parameters, batches of up to 2,048, constant learning
   rate), and the from-scratch encoder has a larger learning rate (1e-3) than the fine-tuned
   one (1e-4). The appendix of the paper gives these settings.
8. **"Positional tables".** The released model has no trainable positional parameters. The
   weight decay is not applied to biases, normalization parameters and the CLS token.
9. **"Random weights".** The from-scratch model takes the wavelength grid and the
   normalization of the positional encoding from the checkpoint. All trainable weights are
   random.
10. **Nested subsets.** The label subsets of one seed are nested. The held-out fifth is drawn
    again for each N, so the training parts are not nested.
11. **Three-class classifier, blend flag.** The blend term of the loss uses only the BAL
    spectra for which the flag was recorded. The flag was not recorded for 400 of the 1,450
    training spectra.

The released model has a different parameter layout than the model that made the numbers of
the paper (same function, same weights). Thus the fine-tuned and from-scratch results are
statistically equivalent to the paper values, but not identical.
