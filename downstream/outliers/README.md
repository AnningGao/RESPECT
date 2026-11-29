# Outlier detection

This directory reproduces the outlier detector of the paper (Section 4, "Outlier detection",
and the appendix "Outlier Detection"). The detector needs no labels. It scores each spectrum by
its distance, in the embedding space, from the spectra at the same redshift.

## What it reproduces

| Quantity | Value in the paper |
|---|---|
| Pool of candidate spectra | 332,009 |
| PCA components that hold 99 % of the variance | 36 |
| Redshift bins (equal numbers of spectra) | 40, about 8,300 spectra each |
| Outliers (top 0.1 % of the score) | 333 |
| Outliers shared with the 40-bin set, for 20 and 80 bins | 285 and 294 |
| Outliers among the 1 % highest-SNR spectra of their bin | 80, about 24 times chance |
| Ten largest scores | D2 from 953 to 556, z from 0.10 to 4.69 |

The visual inspection of the outliers (the fractions judged unusual, the classes, the matched
control spectra) is not part of this code. Its results are in the data release
(`respect_desi_dr1_vi_outliers.csv`).

## Method

1. **Pool.** Spectra with `SNR > 5` and `ZWARN == 0`.
2. **Mask.** Before the model reads a spectrum, pixels with extreme uncertainties are masked
   (flux and error set to zero, so the model drops their tokens). A pixel is masked when its
   error is more than 1,000 times the running median of the valid errors in a 51-pixel window
   (`respect.downstream.neighbour_ratio`). `embed.py --mask-junk` does this step.
3. **Whitening.** The whole-spectrum embeddings are normalized to unit length. A PCA of the pool
   keeps the smallest number of components that holds 99 % of the variance, and scales each
   component to unit variance.
4. **Score.** The pool is split into 40 redshift bins with equal numbers of spectra. In each
   bin the mean and the Ledoit-Wolf shrinkage covariance of the whitened vectors are fitted.
   The score of a spectrum is its squared Mahalanobis distance `D2` to the mean of its bin.
5. **Outliers.** All bins share one ranking. The top 0.1 % of the pool are the outliers.

`detect.py` also runs two tests of the outlier set:

- the same detector with 20 and with 80 redshift bins, and the number of outliers each set
  shares with the 40-bin set;
- the number of outliers among the 1 % highest-SNR spectra of their redshift bin, and the
  ratio of this number to the number expected by chance (1 % of the outliers).

## Inputs

- The spectra file (format in the top-level `README.md`). Its catalog must also hold the
  column `ZWARN` (the redshift warning flag of the DESI catalog).
- The model weights and `config.yaml`.

No external catalog is necessary.

## Commands

Run the commands from the root of the repository.

```bash
# 1. Whole-spectrum embeddings of the candidate pool, with the extreme-uncertainty pixels masked
python downstream/embed.py --checkpoint respect_weights.pt --config config.yaml \
    --spectra spectra.fits --out embeddings_pool.fits \
    --region whole --mask-junk --zwarn0 --snr-min 5 --batch-size 512

# 2. Scores, outliers and the two tests
python downstream/outliers/detect.py --embeddings embeddings_pool.fits --out outlier_scores.fits
```

`embed.py` applies the `ZWARN == 0` cut (`--zwarn0`). Its embedding file has no `ZWARN` column,
so `detect.py` cannot apply this cut. `embed.py --snr-min 5` keeps `SNR >= 5`; `detect.py` then
applies the cut of the paper, `SNR > 5`, on the `SNR` column of the embedding file.

## Outputs

`outlier_scores.fits`, table `SCORES`, one row per spectrum of the pool, in the order of the
embedding file:

| Column | Content |
|---|---|
| `TARGETID`, `Z`, `SNR` | From the embedding file. |
| `BIN` | Redshift bin, 0 to 39. |
| `D2` | Squared Mahalanobis distance to the spectra of the same bin. |
| `RANK` | Percentile rank of `D2` in the pool, in (0, 1]. 1 is the largest `D2`. |
| `OUTLIER` | True for the top 0.1 %. |

Header keywords: `NPCA` (PCA components), `NBINS`, `NOUT` (number of outliers), `SHARE20` and
`SHARE80` (outliers shared with the 20-bin and 80-bin sets), `NHISNR` (outliers among the 1 %
highest-SNR spectra of their bin) and `XCHANCE` (`NHISNR` over the number expected by chance).

`detect.py` prints the same numbers and a table of the ten largest scores.

## Compute cost

| Step | Cost for the pool of the paper (332,009 spectra) |
|---|---|
| `embed.py` | About 18 min on one A100 GPU with 8 CPU cores, 24 GB of memory. Most of the time is the read of the spectra and the running median of the mask. |
| `detect.py` | Less than 10 s on a CPU. |

## Differences from the paper text

- **Pool.** The paper gives the pool as "SNR > 5". The code also requires `ZWARN == 0`. The
  cut `SNR > 5` alone gives 332,264 spectra. With `ZWARN == 0` it gives the 332,009 spectra of
  the paper.
- **Masked pixels.** The paper compares the uncertainty of a pixel with "the median uncertainty
  of the surrounding 51 pixels". In the code the 51-pixel window is centered on the pixel and
  includes the pixel itself. The median uses only the valid pixels of the window. The window is
  shorter at the two ends of the spectrum.
- **SNR test.** The paper says that about one third of the outliers in the highest-SNR 1 % look
  normal, and that 85 % of the other 253 outliers are unusual. These two numbers come from the
  visual inspection. The code gives only the count (80) and the factor over chance (24).
- **Heavy tails.** The paper says that the distribution of `D2` in a bin has heavier tails than
  a chi-squared distribution with 36 degrees of freedom. The code does not compute this
  comparison.
