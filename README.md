# RESPECT

**RE**stframe **SPEC**tral **T**ransformer: a self-supervised embedding model for quasar spectra.

**Interactive explorer: <https://anninggao.github.io/RESPECT-explorer/>** (a 3D map of the
embeddings; see [below](#interactive-explorer))

<p align="center">
  <img src="docs/overview.png" alt="Overview of RESPECT: pretraining and downstream applications" width="85%">
</p>

*Overview of RESPECT. **(a)** Pretraining. Each observed spectrum is perturbed into several
augmented views. A shared Transformer encoder reads overlapping spectral segments, each with a
rest-frame wavelength encoding, and summarizes every view as a 128-dimensional embedding.
Contrastive learning brings views of the same spectrum closer together than views of other
spectra. **(b)** Downstream applications. The trained encoder, with its weights held fixed or
fine-tuned, reads the whole spectrum or selected rest-frame windows. Its embedding is used for
similarity search and outlier detection, for BAL classification, and for redshift-offset
prediction.*

## Scientific motivation

Quasar spectra carry information about accretion onto supermassive black holes and about the
material along their lines of sight. Their continua and emission lines constrain the accretion
flow, the broad-line region and the black hole mass. Their absorption features trace quasar
outflows, foreground gas and the intergalactic medium.

Spectroscopic surveys now give very large samples. Data Release 1 (DR1) of the Dark Energy
Spectroscopic Instrument (DESI) has more than one million quasar spectra. Samples of this
size need methods that organize spectra by their spectral properties. Such methods must
support retrieval, population studies and the identification of unusual objects.

Supervised machine learning works well for tasks with clear labels, for example redshift
estimation and the classification of broad absorption line (BAL) quasars. But each supervised
model is tied to its labels. Its performance must be assessed again when the target
population, the signal-to-noise ratio or the wavelength coverage changes. A representation
that is learned without labels can be used again for many tasks.

A useful representation must keep the spectral information in spite of different noise levels,
incomplete wavelength coverage and bad pixels. Contrastive learning asks for agreement between
perturbed views of the same spectrum and does not reconstruct each pixel. The perturbations
decide which variations the model learns to ignore.

RESPECT follows this approach. The central question of the paper is whether one pretrained
encoder can support tasks with different label requirements. The paper tests this in three
settings:

- **No labels, or only a few examples.** The embedding retrieves Type II quasars from 31
  known examples and finds outliers at fixed redshift.
- **Few labels.** A classifier on the embedding identifies BAL quasars, first with the catalog
  label and then with visually defined classes.
- **No labeled errors.** The response of the embedding to known redshift shifts gives a
  prediction of the error of each catalog redshift.

## The model

RESPECT is a transformer encoder that maps a quasar spectrum to a 128-dimensional embedding.
It is trained with contrastive learning (NT-Xent loss) on augmented views of each spectrum,
with no labels. The released model was trained on 1,443,974 quasar spectra of DESI DR1.

Main properties:

- **Flux-only input.** Only the flux enters the tokens. The error array is used to add noise
  in the augmentation and to mark invalid pixels.
- **Rest-frame positions.** The positional encoding of a token is its rest-frame wavelength,
  `lambda_obs / (1 + z)`. The flux array is not resampled.
- **Invalid pixels are dropped, not filled.** A token that covers an invalid pixel
  (`error == 0`) is excluded from attention.
- **Augmentations that reduce redshift shortcuts.** Random phase padding and random edge
  trimming stop the model from reading the redshift from the token lattice and from the
  edges of the wavelength coverage.

## Interactive explorer

<p align="center">
  <a href="https://anninggao.github.io/RESPECT-explorer/">
    <img src="docs/explorer.jpg" alt="RESPECT explorer: a 3D map of 1.44 million DESI DR1 quasar spectra" width="70%">
  </a>
</p>

The [RESPECT explorer](https://anninggao.github.io/RESPECT-explorer/) is a web page with an
interactive 3D map of the embeddings of the DESI DR1 quasar spectra. Each point is one
spectrum, and a click on a point shows the spectrum. The page has a mode for each result of
the paper: nearest neighbors, Type II candidates, BAL class probabilities and predicted
redshift offsets. The source of the page is at
<https://github.com/AnningGao/RESPECT-explorer>.

## Released data

<!-- TODO: put the URL of the data release here -->
**Download: _link to be added_.**

| File | Content |
|------|---------|
| `respect_weights.pt` | Weights of the released model. Use it as `--inference.checkpoint` (see [Embeddings from a trained model](#embeddings-from-a-trained-model)). |
| `respect_desi_dr1_embeddings.fits` | Embeddings of the 1,443,974 DESI DR1 quasar spectra. |
| `respect_desi_dr1_bal.fits` | C IV absorption class probabilities (*BAL*, *narrow*, *none*) of 300,728 spectra. |
| `respect_desi_dr1_zoffset.fits` | Predicted redshift offsets, their uncertainties and flags, for 581,890 spectra. |

The data release has its own README with the definition of each column.

## Installation

```bash
git clone https://github.com/AnningGao/RESPECT.git
cd RESPECT
pip install -e .
```

Requirements: Python >= 3.9 and PyTorch >= 2.0. Experiment tracking with
[SwanLab](https://swanlab.cn) is optional: `pip install -e ".[tracking]"`.

## Data format

The input is one FITS file. All spectra share one wavelength grid, and the grid must be
**log-uniform** (constant step in `log10(lambda)`).

| HDU | Content |
|-----|---------|
| 1 | Catalog table with the columns `TARGETID`, `TARGET_RA`, `TARGET_DEC`, `Z`, `SNR` (other columns are ignored). |
| 2 | Wavelength grid in Angstrom, shape `(L,)`. |
| 3 | Flux, shape `(N, L)`. |
| 4 | Inverse variance, shape `(N, L)`. A pixel with `ivar == 0` is an invalid pixel. |

`Z` is the redshift that defines the rest frame. `SNR` is the S/N of the spectrum; the noise
augmentation uses it.

## Usage

All settings are in one YAML file. `config.yaml` holds the configuration of the released
model. Set `data.file` and `training.save_path` there, or override them on the command line.

```bash
# One GPU
python main.py --config config.yaml

# Several GPUs (DDP)
torchrun --nproc_per_node=4 main.py --config config.yaml

# Override config values with dot notation
python main.py --config config.yaml --data.file /path/to/spectra.fits --training.n_epochs 100
```

`mode` in the config selects what `main.py` does:

| `mode` | Action |
|--------|--------|
| `train` | Train the model. |
| `embed` | Load a checkpoint and write the embeddings of `inference.data_file` (default: `data.file`). |
| `train+embed` | Train, then write the embeddings with the final checkpoint. |

Outputs in `training.save_path`:

| File | Content |
|------|---------|
| `config.yaml` | The configuration of the run, after the command-line overrides. |
| `training_log.txt` | The log of the run. |
| `checkpoint_epochNNNN.pt` | Checkpoints. Training resumes from the newest one when `training.resume` is true. |
| `loss_curve.png` | The loss curve. |
| `embeddings.fits` | Table with `TARGETID`, `TARGET_RA`, `TARGET_DEC`, `Z`, `SNR` and `EMBEDDING` (N x 128, float32). |

The released model was trained for 50 epochs on 1.44 million spectra with 4 GPUs and a batch
size of 192 spectra per GPU.

### Embeddings from a trained model

```bash
python main.py --config config.yaml --mode embed \
    --inference.checkpoint /path/to/checkpoint.pt \
    --inference.data_file /path/to/spectra.fits \
    --inference.output_file /path/to/embeddings.fits
```

The spectra must be on the wavelength grid of the training data. The model settings in the
config must be those of the training run.

In Python, the embedding is the output of the model at index 0:

```python
embedding = model(spectrum, z)[:, 0]   # spectrum: (B, 2, L) [flux, error]; z: (B,)
```

## Downstream analyses

The analysis code of the paper is in [`downstream/`](downstream/): spectral similarity and
Type II candidates, outlier detection, BAL classification, redshift offsets, and the attention
of the encoder. See [`downstream/README.md`](downstream/README.md). It needs more packages:
`pip install -e ".[downstream]"`.

## Code layout

```
main.py                     entry point: training and embedding extraction
config.yaml                 configuration of the released model
src/respect/
    dataset.py              SpectrumDataset: reads the FITS file
    augmentation.py         Augmentation: makes the views of each spectrum
    tokenizer.py            OverlappedPatchTokenizer: flux patches -> tokens
    pos_encoder.py          SinusoidalPositionalEncoding: rest-frame wavelength
    transformer.py          TransformerEncoder
    model.py                SpectrumTransformer: the full encoder
    loss.py                 NTXentLoss
    trainer.py              ContrastiveTrainer: training loop, checkpoints, embeddings
    builder.py              builds the model and the training components from a config
    config.py               YAML loading and command-line overrides
    utils.py                log-grid helpers, median filter
    downstream.py           shared tools of the downstream analyses
downstream/                 analysis code of the paper (see downstream/README.md)
```

## License

MIT. See [LICENSE](LICENSE).
