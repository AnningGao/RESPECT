# Type II quasar candidates

This directory reproduces the Type II search of Section 4 and of the appendices "The
Type II Reference Sample" and "Selection of Type II Candidates".

The search has two independent parts:

1. A **line selection**: emission-line fits of all spectra at z < 1.35, and three
   criteria on the fitted lines. It does not use the embeddings.
2. A **ranking**: the score S of an object is the mean cosine similarity of its
   emission-line embedding to its five most similar seeds. It does not use the line fits.

The test of the paper is the fraction of the N highest-ranked objects that pass the line
selection.

## What it reproduces

| Result | Paper | Script |
|---|---|---|
| Objects with line fits (z < 1.35) | 431,491 | `fit_line_catalog.py` |
| Objects left after criteria 1, 2, 3 | 178,407 / 121,922 / 31,187 | `select_typeii.py` |
| Seeds that pass the selection | 29 of 31 | `select_typeii.py` |
| Objects with line fits that are not seeds; share that passes | 431,459; 7.2 % | `rank_candidates.py` |
| Share that passes in the top 10 / 100 / 1,000 / 10,000 | 100 % / 76 % / 61 % / 41 % | `rank_candidates.py` |
| The ten highest-ranked candidates | S = 0.966-0.958, z = 0.56-0.93, all pass | `rank_candidates.py` |

## Files

| File | Content |
|---|---|
| `seeds.csv` | The 31 seeds (`TARGETID`, `Z`), ordered by redshift as in the table of the paper. |
| `linefit.py` | The fit of one line window: linear continuum plus 0, 1 or 2 Gaussians per component, compared with the BIC. |
| `fit_line_catalog.py` | The line windows, the fit of every window of every spectrum, and the output table. |
| `select_typeii.py` | The three criteria. |
| `rank_candidates.py` | The score S, the ranking, the precision curve and the table of the top candidates. |

## Inputs

- **Spectra file for the line fits.** The format is that of the main README (HDU 1
  catalog with `TARGETID`, `Z`, `SNR`; HDU 2 wavelength; HDU 3 flux; HDU 4 inverse
  variance). The fits of the paper used the DESI spectra on their original linear grid
  (3600-9824 A, step 0.8 A), not the log-uniform grid of the encoder. The grid limits are
  constants of `fit_line_catalog.py`.
- **Emission-line embeddings.** A FITS table with `TARGETID`, `N_TOKENS` and `EMBEDDING`:
  the output of `downstream/embed.py --region lines` (encoder input: only the pixels
  within 10,000 km/s of 20 emission lines).
- **Seeds.** `seeds.csv`. The seeds are objects of a DESI secondary target program that
  the team of the program classified as Type II quasars by visual inspection. The 31
  seeds are those in the DESI DR1 quasar sample with a confident classification and
  z < 1.35.

## Commands

```bash
# 1. Emission-line fits (CPU; one thread per process)
OMP_NUM_THREADS=1 python downstream/typeii/fit_line_catalog.py \
    --spectra spectra_linear.fits --out linefit.fits --nprocs 48

# 2. Line selection
python downstream/typeii/select_typeii.py --linefit linefit.fits --out selection.fits

# 3. Emission-line embeddings (GPU)
python downstream/embed.py --checkpoint respect_weights.pt --config config.yaml \
    --spectra spectra_loglam.fits --out embeddings_lines.fits --region lines --snr-min 0

# 4. Ranking, precision curve, top candidates
python downstream/typeii/rank_candidates.py --embeddings embeddings_lines.fits \
    --selection selection.fits --out ranking.npz --top-out top_candidates.csv
```

`fit_line_catalog.py --limit 100` fits only the first 100 low-redshift spectra (dry run).
The cut `--snr-min 0` of step 3 gives the 1,443,977 spectra of the embedding table of the
paper (see "Differences from the paper text").

## The line fits

Each window holds a target line and every other known line inside the window. The window
goes from 5000 km/s below its bluest line to 5000 km/s above its reddest line. The model
is a linear continuum plus 0, 1 or 2 Gaussians per component. All combinations of
Gaussian counts are fitted (`scipy.optimize.least_squares`, method `trf`) and compared
with `BIC = chi2 + k ln(n)`, with `n` the number of valid pixels.

- Two Gaussians of one component have the same centre.
- Amplitudes are >= 0, sigma is between 40 and 3000 km/s, and a centre moves at most
  800 km/s.
- The doublets [O III] 5008/4960, [N II] 6585/6549, [Ne V] 3426/3346 and [O I] 6302/6366
  are one component each, with one width, one velocity and a fixed ratio (2.98, 2.96,
  2.73, 3.03).
- A window needs at least 25 valid pixels, and at least 5 on each side of the line.
- A target line is fitted only if it is at least 40 A inside the wavelength grid.
- Only spectra at z < (3600 + 40)/1549.48 - 1 = 1.3492 are fitted.

| Window | Components |
|---|---|
| `NEV` | [Ne V] 3426 + 3346 |
| `OII` | [O II] 3728 |
| `NEIII` | [Ne III] 3869 |
| `HB` | H-beta |
| `OIII` | [O III] 5008 + 4960 |
| `OI` | [O I] 6302 + 6366 |
| `HA` | H-alpha (`HA`), [N II] 6585 + 6549 (`NII`) |
| `SII` | [S II] 6718 (`SII6718`), [S II] 6732 (`SII6732`) |
| `MGII` | Mg II |
| `CIII` | C III] |
| `HEII4687` | He II 4687 |

For each component the table has the 1-Gaussian and the 2-Gaussian parameters and two
BIC differences:

- `C_DBIC_DET` = BIC(best model without the component) - BIC(best model with it). The
  line is detected if this is > 10.
- `C_DBIC_BROAD` = BIC(best model with 1 Gaussian) - BIC(best model with 2 Gaussians).

The docstring of `fit_line_catalog.py` lists all columns.

**Repeatability.** On one machine a second run gives identical values. On a different
machine the BIC values agree within 0.01 for 99.7 % of the values, and the 1-Gaussian
parameters agree within 0.1 % for 99.8 %. The parameters of a second Gaussian that the
data do not constrain, and the flux errors (from the inverse of an almost singular
matrix), can differ. In a test of 301 objects the result of each of the three criteria
was the same for every object.

## The three criteria (`select_typeii.py`)

The narrow flux of a line is the flux of the narrow Gaussian if `DBIC_BROAD > 30`, else
the flux of the single Gaussian.

1. **Evidence for an AGN**, any of:
   - [Ne V] 3426 detected;
   - [O III] detected and its single-Gaussian FWHM > 400 km/s;
   - [O III] and H-beta detected and log([O III]/H-beta) > 0.3;
   - the diagnostic-diagram test (below);
   - [Ne III] and [O II] detected and log([Ne III]/[O II]) > -0.4.
2. **Luminosity**: [O III] detected and L([O III]) > 10^8.3 L_sun, or [O III] not detected.
3. **No broad permitted line**: no wide component in H-beta, H-alpha (2000 km/s), C III]
   (2000 km/s) or Mg II (3000 km/s if H-beta is in the spectrum, else 2000 km/s).

`PASS = AGN and LUM and not BROAD`.

**The diagnostic-diagram test, as coded.** With x_N = log([N II]/H-alpha),
x_S = log([S II]/H-alpha), y = log([O III]/H-beta), and the maximum-starburst lines
k_N(x) = 0.61/(x - 0.47) + 1.19 and k_S(x) = 0.72/(x - 0.32) + 1.30:

```python
AGN_BPT = det(OIII) & det(HB) & det(HA) & (
    (det(NII) & (x_N > 0.47) | (y > k_N(x_N)))
    | (det(SII6718) & det(SII6732) & ((x_S > 0.32) | (y > k_S(x_S)))))
```

In Python `&` binds before `|`. The [N II] branch is therefore
`(det(NII) and x_N > 0.47) or (y > k_N(x_N))`: the test against the maximum-starburst line
does not require a detected [N II] line. The [S II] branch requires both [S II] lines for
both of its tests. The code keeps this expression because it produced the numbers of the
paper.

## The ranking (`rank_candidates.py`)

- Embeddings are scaled to unit length. S = mean of the 5 highest cosine similarities to
  the seeds.
- An object with fewer than 8 tokens gets S = -1.
- The seeds are put at the head of the list. Rank 1 is the first object.
- Precision curve: the code takes the objects that are not seeds and that have line fits,
  in rank order, and computes the fraction that pass the line selection among the first N.

## Outputs

| File | Content |
|---|---|
| `linefit.fits` | One row per spectrum of the spectra file, in the same order; `FITTED` marks the fitted spectra. |
| `selection.fits` | One row per fitted object: `TARGETID`, `Z`, `SNR`, `PASS`, `AGN`, `LUM`, `BROAD`, one column per test (`AGN_NEV`, `AGN_OIII_WIDE`, `AGN_O3HB`, `AGN_BPT`, `AGN_NE3O2`, `LUM_OK`, `LUM_UNMEASURED`, `BROAD_HB`, `BROAD_HA`, `BROAD_MGII`, `BROAD_CIII`, `MGII_WIDTH_UNKNOWN`), and `LOG_O3HB`, `LOG_NE3O2`, `LOG_N2HA`, `LOG_S2HA`, `LOG_LOIII_LSUN`. |
| `ranking.npz` | `targetid`, `score`, `rank` of every object; `curve_n`, `curve_fraction` (the precision curve); `depths`, `depth_fraction`; `n_objects`, `n_pass`, `base_rate`. |
| `top_candidates.csv` | The top candidates: `RANK`, `TARGETID`, `Z`, `SNR`, `SCORE`, `SAMPLE_RANK` (rank in the whole sample, seeds included), `PASS`, and the tests of the selection. |

The line measurements in the seed table of the paper are `NEV_DBIC_DET` and `HB_1G_FWHM`
of `linefit.fits`, and `LOG_O3HB`, `LOG_LOIII_LSUN` and `LOG_NE3O2` of `selection.fits`.

## Compute cost

| Step | Hardware | Time |
|---|---|---|
| Line fits, 431,491 spectra | 48 CPU cores, 16 GB | about 25 min (0.11 s per spectrum and core) |
| Selection | 1 CPU core | about 1 min |
| Emission-line embeddings, 1.44 million spectra | 1 GPU (A100) | about 16 min |
| Ranking | 1 CPU core, 2 GB | about 1 min |

## Differences from the paper text

- **Diagnostic-diagram test.** The paper says "a position above the maximum-starburst
  line in the [N II] or [S II] diagram". See the expression above: the [N II] branch does
  not require a detected [N II] line for the test against the line, and both branches
  also accept objects to the right of the asymptote of the line (x_N > 0.47, x_S > 0.32).
- **Criterion 3.** The code has three details that the paper does not state. A wide
  component counts only if the line is detected (`DBIC_DET > 10`). A single wide Gaussian
  with flux / error > 3 also counts, without a BIC condition. A Mg II line with a
  single-Gaussian FWHM below 768 km/s (the separation of the doublet) is not used.
- **Objects with fewer than eight tokens.** The paper says that these objects are excluded
  from the ranking. The code gives them S = -1, so they are at the end of the list and
  stay in the counts. No object of the paper has fewer than eight tokens.
- **Number of ranked objects with line fits.** 431,459 = 431,491 fitted objects - 31 seeds
  - 1 fitted object that is not in the embedding table of the paper. That table holds the
  1,443,977 spectra with SNR >= 0 (`embed.py --snr-min 0`); all seeds are in it. The one
  object has SNR < 0 and does not pass the selection. An embedding table of all spectra
  gives 431,460 objects and the same number of passing objects.
- **Line table.** The output of `fit_line_catalog.py` has no columns for the raw parameter
  vectors of every configuration and for lines that are never fitted (C IV, Si IV, He II
  1640, N V, Ly-alpha). These columns are not used by the selection.
