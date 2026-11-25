# What the encoder attends to

This directory reproduces the analysis of Section 7.1 of the paper ("What the Encoder Attends
To") and the arrays of its figure (panels a, b and c). It computes numbers and arrays only.
It does not draw the figure.

The method is attention rollout (Abnar & Zuidema 2020). It combines the attention maps of the
four encoder layers into one map. The map tells how much of the final content of a token
traces back to each input token. The attention of each spectrum is normalized so that
1 = uniform attention.

| Panel | Content | Script |
|-------|---------|--------|
| a | Attention from the CLS token to the spectral tokens against rest wavelength, for 2,000 spectra in each of four redshift intervals (0.3-0.8, 0.8-1.5, 1.5-2.5, 2.5-4.0). | `stack_population.py` |
| b | Attention among the spectral tokens (query, key) at their rest wavelengths, pooled over the 8,000 spectra of panel a. | `stack_population.py` |
| c | Attention from the CLS token and the mean spectrum, stacked in the rest frame of 42,892 DLAs in 30,444 quasars. | `stack_dla.py` |

`rollout.py` holds the shared functions: the rollout, the two normalizations and the binning.

## Inputs

- `respect_weights.pt` and `config.yaml`: the released model.
- The spectra file (format in the main `README.md`). Its catalog must hold these columns:
  - `Z`: all scripts.
  - `ZWARN`: `stack_population.py` draws only from rows with `ZWARN == 0`.
  - `TARGETID`: `stack_dla.py` matches the DLA catalogue to the spectra with it.
- The DLA catalogue (external, not part of this repository): the DESI DR1 DLA catalogue that
  combines the CNN finder and the GP finder. `stack_dla.py` reads the table in HDU 1 with
  the columns `TARGETID`, `ABSORBER_TYPE`, `Z_DLA`, `NHI`, `CNN_DLA_CONFIDENCE` and
  `GP_DLA_CONFIDENCE`.

## Commands

Run the commands from the root of the repository.

```bash
# Panels a and b
python downstream/attention/stack_population.py --checkpoint respect_weights.pt \
    --config config.yaml --spectra spectra.fits --out attention_population.npz

# Panel c
python downstream/attention/stack_dla.py --checkpoint respect_weights.pt \
    --config config.yaml --spectra spectra.fits --dla-catalog dla_catalog.fits \
    --out attention_dla.npz
```

`stack_population.py` draws its sample with a fixed seed. To use a given sample, add
`--rows FILE`. `FILE` is an `.npz` file with the arrays `rows` (rows of the spectra file) and
`interval` (index 0-3 of the redshift interval of each row). The output of an earlier run has
these two arrays, so it is a valid `FILE`.

## Outputs

`attention_population.npz` (4 intervals, 116 rest-wavelength bins of 0.01 dex from 700 A):

| Array | Content |
|-------|---------|
| `edges`, `centres` | Rest-frame grid in Angstrom. |
| `z_intervals` | Redshift limits `[lo, hi)` of the intervals. |
| `rows`, `z`, `interval`, `n_spectra` | The sample. |
| `cls_attention` | (4, 116) mean attention from the CLS token (panel a). |
| `cls_nspec` | (4, 116) number of spectra with a valid token in the bin. |
| `pair_mean` | (4, 116, 116) mean attention `[query bin, key bin]` over the token pairs. |
| `pair_count`, `pair_nspec` | Number of token pairs, and of spectra with a valid token in both bins. |
| `pooled` | (116, 116) `pair_mean` pooled over the intervals (panel b). |

The figure shows the base-2 logarithm of `pooled`. It shows `cls_attention` only in the bins
with at least 200 spectra (`mask_sparse_bins` in `stack_population.py`).

`attention_dla.npz`:

| Array | Content |
|-------|---------|
| `edges`, `centres` | Grid of the attention stack in the DLA rest frame, 950-3100 A, 0.0015 dex. |
| `attention`, `attention_count` | Mean CLS attention and number of token entries per bin (panel c). |
| `control`, `control_count` | The same stack at the control redshifts. |
| `flux_edges`, `flux_centres` | Grid of the mean spectrum, 950-3100 A, 0.00025 dex. |
| `flux`, `flux_count` | Mean normalized flux and number of pixels per bin (panel c). |
| `dla_*` | The selected DLAs: `row` (row of the quasar in the spectra file), `targetid`, `z`, `z_qso`, `z_control`, `nhi`, `confidence`. |

Both scripts print their headline numbers: the CLS attention at the emission lines in each
interval, the spread of the pooled matrix over keys and over queries, the number of DLAs and
quasars, and the attention, the control and their difference in the Lyman-alpha bin of the
DLA frame.

## The control of panel c

The conclusions of the paper state that the damped Lyman-alpha trough receives a small
excess of attention. The broad emission lines of the quasars are in every spectrum, and they
do not vanish in the DLA frame. The control separates the two. Each DLA keeps its quasar
and takes the ratio `(1 + z_DLA) / (1 + z_QSO)` of a random other DLA. The quasar lines then
smear across the stack by the same amount, but the absorber is not at the control redshift.
The excess is `attention - control`.

## Compute cost

One A100 GPU and less than 8 GB of memory. `stack_population.py`: about 30 seconds for
8,000 spectra. `stack_dla.py`: about 1 minute for 30,444 quasars.

## Differences from the paper text

The code is the code that made the figure. Where the paper text is shorter than the code,
the code is correct:

1. **Sample of panels a and b.** The paper says "2,000 randomly chosen spectra" per interval.
   The code draws them from the spectra with `ZWARN == 0`, with the redshift `Z` of the
   spectra file, with seed 0.
2. **The sample of the paper is not the sample of this script.** The draw of the paper also
   left 32 Type II quasar candidates from a private list out of the candidates. This script
   does not. The candidates differ by these 32 spectra, so the random sample is a different
   one, and the arrays agree with the arrays of the paper only within the sample noise (the
   CLS profiles differ by 0.002 in the median and by 0.03 at most). With the 8,000 rows of
   the paper passed through `--rows`, the script reproduces the arrays of the paper.
3. **Normalization of panel b.** The caption says "uniform attention over the valid tokens".
   For the token-to-token rows, the code normalizes over the other valid tokens: the token
   itself and the CLS token are left out. Panels a and c normalize over all valid tokens.
4. **Average of panel b.** Each cell of an interval is a mean over token pairs. The pair of a
   token with itself has no value but is counted, so the cells on the diagonal are about 8 %
   too low. Across the intervals, a cell is the mean of the interval values with the number of
   spectra as weights. Cells with fewer than 200 spectra are blank.
5. **Display floor of panel a.** The figure shows a bin of an interval only if at least
   max(50, 10 % of the spectra) = 200 spectra have a valid token there.
6. **DLA cuts.** The paper states `log N_HI >= 20.3` and a confidence above 0.9. The code
   also requires `ABSORBER_TYPE == 'DLA'`, takes the confidence as the larger of the CNN and
   the GP confidence, requires the Lyman-alpha line of the absorber inside 3600-9824 A, and
   requires `z_DLA < z_QSO` with the quasar redshift of the spectra file.
7. **Bin floor of panel c.** An attention bin needs 200 token entries (not 200 spectra).
8. **Mean spectrum of panel c.** The axis label says "normalized at quasar 1300-1500 A". The
   code divides each spectrum by its median flux in 1300-1383 A and 1408-1500 A (quasar rest
   frame, more than 50 valid pixels needed). It leaves out pixels with a normalized flux
   outside (-2, 5) and averages the pixels without weights. A quasar with several DLAs enters
   once per DLA.
9. **Control.** The figure does not show the control stack. The conclusions rest on it.
