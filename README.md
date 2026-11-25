# RESPECT

**RE**stframe **SPEC**tral **T**ransformer: a self-supervised embedding model for quasar spectra.

RESPECT is a transformer encoder that maps a quasar spectrum to a 128-dimensional embedding.
It is trained with contrastive learning (NT-Xent loss) on augmented views of each spectrum,
with no labels. The embeddings can then be used for downstream tasks, for example
classification, similarity search and outlier detection.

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
