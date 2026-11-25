# Redshift offsets

This directory reproduces Section 6 of the paper ("Calibrating Quasar Redshifts") and the
appendix "Redshift Offsets at Low Redshift".

A small network, the estimator, predicts the error of the catalog redshift of each spectrum
from the emission-line embedding of the frozen encoder. It uses no labeled redshift errors.
Artificial redshift shifts teach it how the embedding responds to a redshift error. Spectra
with trusted catalog redshifts (anchors) set the zero point.

## What the scripts reproduce

| Result of the paper | Value | Script |
|---|---|---|
| Sample (ZWARN = 0, SNR ≥ 3) | 581,890 spectra | `build_population.py` |
| Strict anchors | 176,309 | `build_population.py` |
| Contaminated anchors confirmed by the C III] + Mg II fit | 112,378 (288,687 anchors in total); the paper: 112,372 (288,681), see the last section | `ruler.py` |
| Scatter (NMAD) of the predictions for the strict anchors | 173 km/s | `train_estimator.py`, `calibrate.py` |
| Its dependence on redshift | about 150 km/s at z = 1–2, about 250 at z ≈ 0.4, near 1,000 below z ≈ 0.25 | `calibrate.py` |
| Calibration cells | 24 cells, σ_c = 150–891 km/s | `calibrate.py` |
| Flagged spectra | 18,457 (3.2 %): 14,234 at z ≥ 1.5 and 4,223 below; 0.5 % of the strict anchors | `calibrate.py` |
| Scatter of all predicted offsets | 226 km/s | `calibrate.py` |
| Scatter of the repeat-observation errors of Chaussidon et al. (2023) | 116.6 km/s | `calibrate.py` |
| Anchor budget at z ≥ 1.5 | 298 ± 12 km/s with 100 anchors, 167 ± 3 with 10,000, 162 ± 2 with all | `anchor_budget.py` |
| Stacked lines: Mg II moves with the predicted offset, [O II] and [O III] do not | Mg II 50–75 % at z = 0.4–1, 27–60 % at z = 1–1.5; narrow lines within about 60 km/s | `stack_lines.py` |
| Controlled test: only [O III] shifted / whole spectrum shifted | the prediction follows −3 % / 89 % of the shift | `probe_oiii.py` |

All random numbers have fixed seeds. With the embeddings and the anchors of the paper, the
training on an A100 GPU gave the predictions of the paper bit for bit. Other hardware or
software, or inputs that differ in the last digits, can give other predictions for a single
spectrum: two trainings with different model seeds differ by 36 km/s (NMAD). The statistics
of the table stay the same to within a few km/s.

## Inputs

All inputs are files that you give on the command line.

1. **Spectra file** on the log-uniform wavelength grid of the model (layout: see the
   `README.md` of the repository). Its catalog (HDU 1) must also hold these columns of the
   DESI DR1 quasar catalog:

   | Column | Content |
   |---|---|
   | `TARGETID`, `Z`, `SNR` | as for the pretraining |
   | `ZWARN` | redshift warning flag of the DESI pipeline |
   | `Z_RR` | Redrock redshift |
   | `Z_QN` | QuasarNET redshift |
   | `AI_CIV`, `BI_CIV` | absorption index and balnicity index of C IV from the DESI BAL catalog (not measured below z = 1.57) |

2. **DLA catalog** (external): the DESI DR1 catalog of damped Lyα systems that combines the
   CNN and Gaussian-process finders (Wang et al. 2022; Ho et al. 2021). Columns used:
   `TARGETID`, `Z_DLA`, `ABSORBER_TYPE`, `CNN_DLA_CONFIDENCE`, `GP_DLA_CONFIDENCE`.

3. **Native-grid spectra file** (for `stack_lines.py` and `probe_oiii.py` only): the same
   spectra on the linear wavelength grid of DESI (0.8 Å), before they were resampled to the
   grid of the model. HDU 2 wavelength, HDU 3 flux, HDU 4 inverse variance. The rows must be
   in the same order as in the spectra file.

4. **Model**: the checkpoint (`respect_weights.pt`) and its config (`config.yaml`).

5. **Optional: a list of excluded spectra** (`--exclude-ids`, a text file with one TARGETID
   per line). These spectra are not anchors, are not in the training of the estimator, and
   are predicted by the mean of the five fold models. The paper used such a list of 18
   spectra, which were selected by visual inspection as examples of wrong redshifts before
   the method was built. The list is not part of this repository. Without it these 18 spectra
   are treated as all others.

## Commands

Run the commands from the root of the repository, in this order.

```bash
D=downstream/zoffset

# 1. Sample, strict anchors, folds, random shifts (CPU, 3 min with 32 processes)
python $D/build_population.py --spectra spectra.fits --dla-catalog dla.fits \
    --out population.fits --nproc 32

# 2. C III] + Mg II template fit and the final anchor set (CPU, 2 min with 32 processes)
python $D/ruler.py --spectra spectra.fits --population population.fits \
    --out anchors.npz --nproc 32

# 3. Emission-line embeddings at the catalog redshift and three trial redshifts (GPU, 25 min)
python $D/embed_shifts.py --checkpoint respect_weights.pt --config config.yaml \
    --spectra spectra.fits --population population.fits --out embeddings.npy

# 4. Estimator, five folds (GPU, 2 min)
python $D/train_estimator.py --population population.fits --embeddings embeddings.npy \
    --anchors anchors.npz --out predictions.npz --out-models estimator_models.pt

# 5. Calibration, flags, table and statistics (CPU, seconds)
python $D/calibrate.py --population population.fits --predictions predictions.npz \
    --out offsets.fits --out-stats offsets_stats.json

# 6. Anchor-budget experiment (GPU, 1.4 hours for all 38 runs)
python $D/anchor_budget.py --population population.fits --embeddings embeddings.npy \
    --anchors anchors.npz --out-dir budget/

# 7. Stacked line profiles in groups of predicted offset (CPU, 4 min)
python $D/stack_lines.py --population population.fits --offsets offsets.fits \
    --native-spectra spectra_native.fits --out stacks.json --out-stacks stacks.npz

# 8. Controlled test with shifted [O III] lines (GPU, 5 min)
python $D/probe_oiii.py --checkpoint respect_weights.pt --config config.yaml \
    --spectra spectra.fits --native-spectra spectra_native.fits \
    --population population.fits --models estimator_models.pt \
    --out probe.json --out-data probe.npz
```

`build_population.py` and `ruler.py` use a pool of processes. Set `OMP_NUM_THREADS=1` for
them, or the processes compete for the cores.

`anchor_budget.py` skips a run whose output file exists, so you can stop and restart it.
`--sizes` and `--draws` select a part of the runs.

## Outputs

| File | Content |
|---|---|
| `population.fits` | Table `POPULATION`: catalog columns, `ROW` (row in the spectra file), the flags `ABS_ANY`, `DLA_NEAR`, `JUNK_NEAR`, `ANCHOR` (strict anchor), `SNR_RELAXED`, `EXCLUDED`, the `FOLD`, the redshift `WEIGHT` of the strict anchors, and the four `SHIFT` values in km/s. Table `JUNK`: the pixels with extreme uncertainties (`ROW` of the population, `PIXEL`). |
| `anchors.npz` | Template-fit offset `v` (km/s), `v_err`, `dchi2`, `edge`, `validated`; the final `anchor` set and its `weight`; the two templates. |
| `embeddings.npy` | `(N, 4, 128)` unit embeddings; index 0 of the second axis is the catalog redshift. |
| `predictions.npz` | `P` `(N, 4)`: out-of-fold prediction of the redshift error `d` in km/s (positive: the redshift given to the encoder is too high). |
| `estimator_models.pt` | The five fold models (state dicts of `train_estimator.Estimator`). |
| `offsets.fits` | Table `OFFSETS`: `TARGETID`, `Z`, `SNR`, `Z_PRED`, `Z_PRED_ERR`, `DV_PRED` (Δv of Equation 1, positive: the catalog redshift is too low), `DV_ERR` (σ_c), `DV_SIG`, `DV_FLAG`. |
| `offsets_stats.json` | Cell medians and scatters, and the statistics of the table above. |
| `budget/` | One file of predictions per run, and `budget.json` with the scatter per anchor-set size. |
| `stacks.json`, `stacks.npz` | Per line, redshift range and group: number of spectra, center of the stacked line, measured and predicted offset; the stacked profiles. |
| `probe.json`, `probe.npz` | The two response slopes; the predictions per spectrum and shift. |

## Compute cost

About 0.5 GPU-hours (one A100) for the released table, 2.1 GPU-hours with the anchor-budget
experiment and the controlled test, and less than one CPU node-hour.

## Differences from the paper text

The code is the reference. The paper text is shorter in these places:

- **Anchor cuts.** "Agreement" of the redshifts means |Z − Z_RR| < 1,000 km/s and
  |Z − Z_QN| < 2,000 km/s. "No DLA" means no DLA or sub-DLA within 5,000 km/s of the quasar
  redshift; the DLA catalog covers quasars at z > 2 only. "No BAL" has no effect below
  z = 1.57, where the BAL indices are not measured. The absorber cut looks only near N V,
  Si IV, C IV and Mg II; the bad-pixel cut looks near Lyα, N V, Si IV, C IV, C III] and Mg II.
- **Contaminated anchors.** They must also have SNR ≥ 5 and agreeing catalog, Redrock and
  QuasarNET redshifts. The confirmation is one template fit of the C III] and Mg II windows
  (one or both, as the spectrum covers them), not a fit of each line. "Within 500 km/s" is
  measured from the median fit offset of the strict anchors (−3.7 km/s).
- **Number of anchors.** This code finds 288,687 anchors (112,378 contaminated); the paper
  quotes 288,681 (112,372). In the run of the paper, a few pixels with extreme uncertainties
  were set to zero in the wrong spectra when the two templates were made. This code sets the
  right pixels to zero. The templates change by 1e-4 of the continuum, the fitted offsets by
  0.15 km/s (median), and 30 spectra near the 500 km/s limit change sides.
- **Cells with 3 ≤ SNR < 5.** They hold no strict anchor (strict anchors have SNR ≥ 5). Their
  median and scatter come from the spectra that pass every anchor cut except the S/N cut.
- **Flag counts.** With the list of 18 excluded spectra, the paper counts the flags over the
  other 581,872 spectra (18,457). The table flags 15 of the 18 too (18,472 in total).
- **Scatter of 173 km/s.** The value is 173.1 km/s for the predictions before the cell
  calibration, and 172.6 km/s for the calibrated offsets.
- **Repeat-observation scatter.** The NMAD of the three-Gaussian mixture of Chaussidon et al.
  (2023), with the widths divided by √2, is 116.6 km/s. The paper quotes 116 km/s.
- **Details that the paper does not state.** Redshift weights are clipped to [0.2, 5]. The
  estimator has two hidden layers of 256 units, GELU activations and dropout 0.1. The Huber
  threshold is 300 km/s. AdamW with learning rate 1e-3 and weight decay 1e-4; batches of
  4,096 spectra; early stopping on the anchors of a 10 % validation split. The other spectra
  of that split are not used in the fold.
- **Anchor budget.** The experiment uses its own training recipe (see `anchor_budget.py`),
  also for the full anchor set. So "162 ± 2 km/s with the full set" is not the scatter of
  the released estimator (167 km/s at z ≥ 1.5). The scatter is not calibrated in cells.
- **Controlled test.** The test also makes copies with added noise in the development
  version. The paper quotes the result for the spectra as observed; only that part is here.
