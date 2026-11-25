"""Shared tools of the downstream analyses (the scripts in ``downstream/``).

- load a trained model for inference or fine-tuning (:func:`load_model`);
- read spectra rows and catalog columns from a spectra FITS file
  (:func:`read_rows`, :func:`read_catalog`, :func:`read_wavelength`);
- restricted-wavelength inputs: rest-frame windows and their pixel masks
  (:func:`line_windows`, :func:`window_mask`, :func:`apply_windows`);
- embeddings (:func:`embed`) and token bookkeeping (:func:`token_validity`);
- the rule for pixels with extreme uncertainties (:func:`neighbour_ratio`).

Conventions: a spectrum is a ``(2, L)`` array [flux, error] on the native
wavelength grid of the training data; ``error == 0`` marks an invalid pixel,
and the model drops every token that holds an invalid pixel. To hide a
wavelength range from the model, set flux AND error to zero there.
"""

import numpy as np
import torch
import torch.nn.functional as F
from astropy.io import fits

from .config import load_config
from .model import SpectrumTransformer
from .utils import log_grid_step, pad_pixels_from_dex

C_KMS = 299792.458

# The 20 lines of the emission-line embedding (vacuum wavelengths, Angstrom).
EMISSION_LINES = (
    ('Lya', 1215.67), ('NV', 1240.81), ('SiIV', 1397.61), ('CIV', 1549.48),
    ('HeII 1640', 1640.42), ('CIII]', 1908.73), ('MgII', 2798.75),
    ('[NeV] 3346', 3346.79), ('[NeV] 3426', 3426.85), ('[OII] 3728', 3728.48),
    ('[NeIII] 3869', 3869.86), ('HeII 4687', 4686.99), ('Hbeta', 4862.68),
    ('[OIII] 4960', 4960.30), ('[OIII] 5008', 5008.24),
    ('[NII] 6549', 6549.86), ('Halpha', 6564.61), ('[NII] 6585', 6585.27),
    ('[SII] 6718', 6718.29), ('[SII] 6732', 6732.68),
)
LINE_WINDOW_KMS = 10000.0          # half-width of each emission-line window
CIV_WINDOW = ((1400.0, 1600.0),)   # the C IV region of the BAL classification

JUNK_WINDOW_PX = 51                # running-median window of neighbour_ratio
JUNK_RATIO = 1e3                   # a pixel is "junk" above this ratio


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def load_model(checkpoint, config, device='cpu', pretrained=True, projection_head=True):
    """Build a SpectrumTransformer from a checkpoint and a config.

    The wavelength grid and the normalization of the positional encoding are
    taken from the checkpoint, so no data file is needed.

    Args:
        checkpoint: path of a RESPECT checkpoint (key ``model_state_dict``).
        config: path of the YAML config of the model, or the parsed dict.
        device: torch device of the returned model.
        pretrained: if False, keep the random initial weights and take only
            the wavelength grid and the positional-encoding normalization
            from the checkpoint (training from scratch).
        projection_head: if False, build the model without the projection
            head (it is not used after pretraining).

    Returns:
        The model in eval mode.
    """
    cfg = load_config(config) if isinstance(config, str) else config
    state = torch.load(checkpoint, map_location='cpu')['model_state_dict']
    model_cfg = dict(cfg['model'])
    pad_dex = float(model_cfg.pop('pad_max_dex', 0.0) or 0.0)
    wave = state['wavelength']
    pad_pixels = pad_pixels_from_dex(pad_dex, log_grid_step(wave)) if pad_dex > 0 else 0
    if not projection_head:
        model_cfg['use_projection_head'] = False
        state = {k: v for k, v in state.items() if not k.startswith('projection_head.')}
    model = SpectrumTransformer(wave, pad_pixels=pad_pixels, **model_cfg)
    if pretrained:
        model.load_state_dict(state)
    else:
        model.pos_encoder.log_wavelength_base.copy_(state['pos_encoder.log_wavelength_base'])
        model.pos_encoder.diff.copy_(state['pos_encoder.diff'])
    return model.to(device).eval()


def native_wavelength(model):
    """The native observed-frame grid of the model (without the phase padding)."""
    return model.wavelength[model.pad_pixels:]


def token_validity(model, x):
    """(B, sequence_len) bool: which tokens of native-length inputs ``x`` enter attention."""
    if x.size(-1) == model.wavelength.size(0) - model.pad_pixels:
        x = F.pad(x, (model.pad_pixels, 0))
    return model.tokenizer.token_validity(x, model.token_drop_threshold)


def token_rest_wavelength(model, z):
    """(B, sequence_len) rest-frame wavelength of the central pixel of each token."""
    centers = model.wavelength[model.tokenizer.patch_centers]
    return centers.unsqueeze(0) / (1.0 + z).unsqueeze(1)


# --------------------------------------------------------------------------
# Spectra file
# --------------------------------------------------------------------------

def read_wavelength(spectra_file):
    """The wavelength grid (HDU 2) of a spectra file, float64."""
    with fits.open(spectra_file, memmap=True) as h:
        return np.asarray(h[2].data, dtype=np.float64)


def read_catalog(spectra_file, columns):
    """Catalog columns (HDU 1) of a spectra file as a dict of native-endian arrays."""
    out = {}
    with fits.open(spectra_file, memmap=True) as h:
        cat = h[1].data
        for name in columns:
            col = np.array(cat[name])
            out[name] = col.astype(col.dtype.newbyteorder('=')) if col.dtype.kind in 'iuf' else col
    return out


def read_rows(spectra_file, rows):
    """Spectra of the catalog ``rows`` (any order): (n, 2, L) float32 [flux, error].

    error = 1 / sqrt(ivar), and 0 where ivar is 0 (invalid pixel).
    """
    rows = np.asarray(rows, dtype=np.int64)
    order = np.argsort(rows)              # sorted reads are the fastest
    with fits.open(spectra_file, memmap=True) as h:
        flux = np.asarray(h[3].data[rows[order]], dtype=np.float32)
        ivar = np.asarray(h[4].data[rows[order]], dtype=np.float32)
    with np.errstate(divide='ignore', invalid='ignore'):
        err = np.sqrt(1.0 / ivar)
    err[~np.isfinite(err)] = 0.0
    x = np.stack([flux, err], axis=1)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return x[inverse]


# --------------------------------------------------------------------------
# Restricted-wavelength inputs
# --------------------------------------------------------------------------

def line_windows(vel_kms=LINE_WINDOW_KMS, lines=EMISSION_LINES):
    """Rest-frame (lo, hi) windows of +/- vel_kms around each line, merged where they overlap.

    The default gives the 9 windows of the emission-line embedding.
    """
    b = vel_kms / C_KMS
    raw = sorted((lam * (1.0 - b), lam * (1.0 + b)) for _, lam in lines)
    merged = [list(raw[0])]
    for lo, hi in raw[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(lo, hi) for lo, hi in merged]


def window_mask(wave, z, windows):
    """(B, L) bool, True where an observed pixel lies in a rest-frame window at the redshift of its row.

    Args:
        wave: (L,) observed-frame wavelength tensor.
        z: (B,) redshift tensor.
        windows: list of rest-frame (lo, hi).
    """
    opz = (1.0 + z).unsqueeze(1)
    keep = torch.zeros((len(z), wave.numel()), dtype=torch.bool, device=wave.device)
    for lo, hi in windows:
        keep |= (wave.unsqueeze(0) >= lo * opz) & (wave.unsqueeze(0) <= hi * opz)
    return keep


def apply_windows(x, wave, z, windows):
    """Copy of ``x`` (B, 2, L) with flux and error set to 0 outside the rest-frame windows."""
    return x.masked_fill(~window_mask(wave, z, windows).unsqueeze(1), 0.0)


# --------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------

@torch.no_grad()
def embed(model, x, z, windows=None, batch_size=512, normalize=False):
    """CLS embeddings of spectra.

    Args:
        model: a SpectrumTransformer in eval mode.
        x: (N, 2, L) tensor [flux, error] on the native grid, on the device
            of the model.
        z: (N,) redshift tensor on the same device. The embedding depends on
            it: it sets the rest-frame wavelength of each token, and the
            position of the windows.
        windows: optional rest-frame (lo, hi) windows; flux and error outside
            them are set to 0 (restricted-wavelength embedding).
        batch_size: spectra per forward pass.
        normalize: return unit vectors.

    Returns:
        (N, d_model) tensor on the device of the model.
    """
    wave = native_wavelength(model)
    out = []
    for s in range(0, len(x), batch_size):
        xb, zb = x[s:s + batch_size], z[s:s + batch_size]
        if windows is not None:
            xb = apply_windows(xb, wave, zb, windows)
        out.append(model(xb, zb)[:, 0, :])
    out = torch.cat(out)
    return F.normalize(out, dim=1) if normalize else out


# --------------------------------------------------------------------------
# Pixels with extreme uncertainties
# --------------------------------------------------------------------------

def neighbour_ratio(err, window=JUNK_WINDOW_PX):
    """Ratio of each error to the running median of the valid errors around it.

    Args:
        err: (n, L) error array; 0 = invalid pixel.
        window: width in pixels of the centred running median. The window
            includes the pixel itself and is cut at the ends of the array.

    Returns:
        (n, L) float64 array; NaN where err == 0. A pixel with a ratio above
        ``JUNK_RATIO`` carries no information but can hold an extreme flux
        value; set its flux and error to 0 before the model reads it.
    """
    import pandas as pd
    e = np.where(err > 0, err, np.nan).astype(np.float64)
    med = pd.DataFrame(e.T).rolling(window, center=True, min_periods=1).median().to_numpy().T
    return e / med
