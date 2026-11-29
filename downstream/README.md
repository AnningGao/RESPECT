# Downstream analyses

This directory holds the analysis code of the paper: the scripts that compute its downstream
results from the trained model. They compute numbers and arrays. They do not draw figures.

| Directory | Paper | Content |
|-----------|-------|---------|
| [`similarity/`](similarity/) | Section 4, appendix on the UMAP projection | Redshift of the nearest neighbours, similarity to the nearest neighbour, neighbours of example spectra, UMAP projection. |
| [`typeii/`](typeii/) | Section 4, appendices on Type II quasars | Emission-line fits, line selection of Type II candidates, ranking by similarity to 31 seeds, precision of the ranking. |
| [`outliers/`](outliers/) | Section 4, appendix on outlier detection | Redshift-conditioned Mahalanobis distance in the embedding space. |
| [`bal/`](bal/) | Section 5, appendices on the BAL classifiers | Label efficiency of the frozen, fine-tuned and from-scratch classifiers and of the PCA baseline; label-flip experiment; the classifier with three visually defined classes. |
| [`zoffset/`](zoffset/) | Section 6, appendix on low redshift | Redshift-offset estimator: anchors, embeddings at trial redshifts, estimator, calibration and flags, anchor budget, stacked line profiles, test with shifted [O III] lines. |
| [`attention/`](attention/) | Section 7.1 | Attention rollout stacked against rest wavelength, and in the rest frame of DLAs. |

Each directory has a `README.md` with the numbers that it reproduces, its inputs, its
commands in order, its outputs, its compute cost, and the points where the code differs from
the text of the paper.

The visual inspections of the paper are not part of this code. Their results are in the data
release, as CSV files. For the three-class BAL classifier of Section 5 the training code is
included, and the data release holds its labels.

## Setup

```bash
pip install -e ".[downstream]"      # adds scipy, pandas, scikit-learn, umap-learn
```

Run every script from the root of the repository, for example
`python downstream/outliers/detect.py --help`.

## Inputs that all analyses share

- **Model**: the released weights `respect_weights.pt` and `config.yaml` of this repository.
- **Spectra file**: the FITS file described in the main [README](../README.md) (log-uniform
  wavelength grid). Some analyses read more catalog columns from its HDU 1, for example
  `ZWARN`, `Z_RR`, `Z_QN`, `AI_CIV`, `BI_CIV`. The README of each directory lists them.
  They are columns of the DESI DR1 quasar catalogs.
- **Other catalogs** (DLA catalog, spectra on the native linear grid): only where the README
  of a directory names them.

## Embeddings: `embed.py`

Several analyses start from a table of embeddings. `embed.py` makes it, for one of three
inputs of the frozen encoder:

| `--region` | The encoder reads | Used by |
|------------|-------------------|---------|
| `whole` | the whole spectrum | `similarity/`, `outliers/`, `bal/` |
| `lines` | the pixels within ±10,000 km/s of 20 emission lines (the emission-line embedding) | `typeii/` |
| `civ` | rest-frame 1400–1600 Å (the C IV region) | `bal/` |

```bash
python downstream/embed.py --checkpoint respect_weights.pt --config config.yaml \
    --spectra spectra.fits --out embeddings_lines.fits --region lines
```

Options select the spectra (`--snr-min`, `--z-min`, `--z-max`, `--zwarn0`), and `--mask-junk`
removes pixels with extreme uncertainties before the encoder reads them. For the whole
spectrum without cuts, the released embedding table
(`respect_desi_dr1_embeddings.fits`) holds the same embeddings.

The functions that the scripts share (model loading, row reading, wavelength windows, the
embedding call) are in `respect.downstream`.
