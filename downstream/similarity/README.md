# Spectral similarity

This directory reproduces the similarity results of Section 4 ("Spectral Similarity and
Outlier Detection") and of the appendix "Structure of the Embedding Beyond Redshift".
The outlier detector of Section 4 is in `downstream/outliers/`.

All results use the whole-spectrum embedding (the `EMBEDDING` column of the released data
table, or the output of `downstream/embed.py --region whole`). Similarity is the cosine
similarity of two embeddings.

## What it reproduces

| Result | Paper | This code | Script |
|---|---|---|---|
| Nearest neighbours with nearly the same redshift, `\|dz\|/(1+z) < 0.01`; the same for random pairs | 66 %; 2 % | 66.03 %; 2.11 % | `neighbours.py redshift` |
| Similarity of a spectrum to its nearest neighbour, pool with SNR > 5: median; share above 0.96 | 0.985; 99 % | 0.9844; 99.15 % | `neighbours.py similarity` |
| Three nearest neighbours of the two ordinary quasars (cards of the UMAP figure) | 0.997-0.998; 0.977-0.980 | 0.9976, 0.9976, 0.9968; 0.9802, 0.9781, 0.9768 | `neighbours.py knn` |
| Nearest neighbour of the three outliers | 0.848, 0.936, 0.963 | 0.8475, 0.9357, 0.9627 | `neighbours.py knn` |
| UMAP projection | `n_neighbors = 100`, `min_dist = 0.99`, Euclidean metric | the same | `umap_projection.py` |
| Maps of a quantity over the projection, before and after the removal of its trends | appendix figure | functions only, no figure | `umap_projection.py` |

The values of "This code" are for the embeddings of the paper (see "Differences from the
paper text" for the tables and the pools).

## Inputs

A FITS table (first extension) with the columns `TARGETID`, `Z`, `SNR` and `EMBEDDING`.
Two tables have this format:

- the released embedding table `respect_desi_dr1_embeddings.fits` (1,443,974 spectra);
- an output of `downstream/embed.py --region whole`.

The option `--zwarn0` also needs a column `ZWARN` (the redshift warning of the DESI
pipeline). The released table does not have this column. An output of `downstream/embed.py`
has it when the catalog of the spectra file has it.

## Commands

```bash
# 1. Redshift of the nearest neighbours (66 % and 2 %)
python downstream/similarity/neighbours.py redshift \
    --embeddings respect_desi_dr1_embeddings.fits --out redshift.json

# 2. Similarity to the nearest neighbour in the pool with SNR > 5
python downstream/similarity/neighbours.py similarity \
    --embeddings respect_desi_dr1_embeddings.fits --snr-min 5 --out nearest.npz

# 3. The three nearest neighbours of the five example spectra of the figure
python downstream/similarity/neighbours.py knn \
    --embeddings respect_desi_dr1_embeddings.fits --snr-min 5 --k 3 --out cards.csv \
    --targetids 39632966833409685 39627636690911985 \
                39627873136411345 39628526592197857 39628286845784563

# 4. UMAP projection
python downstream/similarity/umap_projection.py \
    --embeddings respect_desi_dr1_embeddings.fits --out umap.npz
```

The first two TARGETIDs of command 3 are the ordinary quasars at z = 2.22 and z = 0.33.
The other three are the outliers. For the neighbours of a Type II seed, use the whole
sample as the pool (no `--snr-min`), because the seeds have a median SNR of 2.

## Outputs

| File | Content |
|---|---|
| `redshift.json` | `n_rows`, `n_sample`, `neighbour_fraction`, `random_fraction`. |
| `nearest.npz` | `targetid` and `similarity` (to the nearest neighbour) of each spectrum of the pool. |
| `cards.csv` | One line per neighbour: `QUERY_TARGETID`, `RANK`, `TARGETID`, `Z`, `SNR`, `SIMILARITY`. |
| `umap.npz` | `coords` (N, 2), `targetid`, and the UMAP parameters. |

## Maps of a quantity over the projection

`umap_projection.py` has four functions for the property maps of the appendix:

```python
import numpy as np
from umap_projection import (cell_edges, cell_statistic, remove_redshift_trend,
                             remove_redshift_snr_trend)

xy = np.load('umap.npz')['coords'].astype(float)
xe, ye = cell_edges(xy)                      # 100 square cells along x
sel = snr > 0                                # the objects to use
y = np.log10(np.clip(snr, 1e-3, None))       # the quantity, here log SNR

row1 = cell_statistic(xy, y, sel, xe, ye, np.median)           # median in each cell
res = remove_redshift_trend(y, z, sel)                         # minus the trend with z
row2 = cell_statistic(xy, res, sel & np.isfinite(res), xe, ye, np.median)
res2 = remove_redshift_snr_trend(y, z, snr, sel)               # minus the trends with z and SNR
row3 = cell_statistic(xy, res2, sel & np.isfinite(res2), xe, ye, np.median)
```

The paper shows these maps for four quantities:

- log SNR (median);
- the BAL fraction: the mean of `AI_CIV > 0` over the spectra with z >= 1.6, `ZWARN == 0`
  and SNR >= 3 (`centre=np.mean`, `stat=np.mean`); `AI_CIV` is a column of the DESI BAL
  catalog;
- the C IV blueshift relative to Mg II, from an external SDSS catalog (not in this
  repository);
- the color g - r = -2.5 log10(`FLUX_G` / `FLUX_R`) from the DESI Legacy Surveys
  photometry, for both fluxes > 0 and |g - r| < 3.

A cell needs at least 20 objects. The redshift trend uses bins of width 0.05 with at least
50 objects. The SNR trend uses 20 x 12 quantile cells of (z, log SNR) with at least 30
objects.

## Compute cost

| Step | Hardware | Time |
|---|---|---|
| `neighbours.py redshift` | GPU or CPU | less than 1 min |
| `neighbours.py similarity` (332,000 spectra) | GPU; CPU is possible | seconds on a GPU, a few minutes on a CPU |
| `neighbours.py knn` | CPU | less than 1 min |
| `umap_projection.py` (1.44 million spectra) | 16 CPU cores, about 30 GB of memory | about 1 hour |

## Differences from the paper text

- **Sample of the redshift statistic.** The paper says "a random subsample of 40,000
  spectra with SNR >= 3". The code draws the 40,000 spectra from all rows of the table,
  with no cut on SNR. The 66 % and 2 % of the paper come from this code.
- **Normalization of the redshift difference.** The code divides `|dz|` by
  `1 + min(z_i, z_j)` of the pair, not by `1 + z` of the query.
- **Dependence on the number of rows.** The random draw depends on the number of rows of
  the table. The released table (1,443,974 rows) gives 0.6603 and 0.0211. A table with
  other rows gives a different sample and slightly different fractions. For example, the
  table of the 1,443,977 spectra with SNR >= 0 gives 0.6636 and 0.0220.
- **Pool of the neighbour searches.** The paper says "SNR > 5". The pool of the paper
  (332,009 spectra) also requires `ZWARN == 0`. Without this cut the pool has 332,264
  spectra. The neighbours of the five example spectra are the same in the two pools.
- **Similarity to the nearest neighbour.** The paper gives a median of 0.985. This code
  gives 0.9844 for the pool of 332,009 spectra, and the same value for the pool of 332,264
  spectra. The share above 0.96 is 99.15 % (paper: 99 %). If the neighbours come from the
  whole sample and not only from the pool, the values are 0.9848 and 99.41 %.
- **Neighbours of the Type II seed card.** The figure caption says that the card uses the
  full sample. The neighbours of the paper are from the spectra with `ZWARN == 0`.
- **UMAP seed.** The paper does not give the random seed. The code uses
  `random_state = 42`. The projection of the paper was computed from 1,443,977 embeddings
  (all spectra with SNR >= 0: `downstream/embed.py --region whole --snr-min 0`) with
  umap-learn 0.5.12, pynndescent 0.5.13 and numba 0.65. UMAP coordinates depend on the set
  and the order of the rows and on the software versions. Two runs with the same input and
  the same software give identical coordinates.
