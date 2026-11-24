"""Build the model and the training components from a config dict."""

import torch

from .augmentation import Augmentation
from .loss import NTXentLoss
from .model import SpectrumTransformer
from .utils import extend_log_grid, log_grid_step, pad_pixels_from_dex


def resolve_padding(cfg, wavelength):
    """Resolve the random phase padding for a native wavelength grid.

    Reads ``model.pad_max_dex`` (0.0 / absent = off). Returns
    ``(wavelength_ext, pad_pixels, log_step)``: the grid extended bluewards by
    ``pad_pixels = round(pad_max_dex / log_step)`` log-steps, and the dex per
    pixel of the grid. The model takes ``wavelength_ext`` and ``pad_pixels``;
    the augmentation takes the native grid, ``pad_pixels`` and ``log_step``.

    ``log_step`` is None when neither the padding nor the edge trimming
    (``augmentation.edge_trim_max_dex``) is on. Both need a log-uniform grid;
    ``log_grid_step`` raises an error for another grid.
    """
    pad_dex = float(cfg['model'].get('pad_max_dex', 0.0) or 0.0)
    trim_dex = float(cfg.get('augmentation', {}).get('edge_trim_max_dex', 0.0) or 0.0)
    if pad_dex < 0.0 or trim_dex < 0.0:
        raise ValueError('model.pad_max_dex and augmentation.edge_trim_max_dex '
                         'must be >= 0.')
    if pad_dex == 0.0 and trim_dex == 0.0:
        return wavelength, 0, None
    step = log_grid_step(wavelength)
    pad_pixels = pad_pixels_from_dex(pad_dex, step)
    if pad_dex > 0.0 and pad_pixels < 1:
        raise ValueError(
            f'model.pad_max_dex={pad_dex} rounds to 0 pixels at grid step '
            f'{step:.3e} dex')
    return extend_log_grid(wavelength, pad_pixels, step), pad_pixels, step


def restframe_wave_range(dataset, wavelength):
    """Rest-frame wavelength span of a data set on a grid:
    ``(obs_min / (1 + z_max), obs_max / (1 + z_min))``."""
    z_lo, z_hi = float(dataset.z.min()), float(dataset.z.max())
    w_lo, w_hi = float(wavelength.min()), float(wavelength.max())
    return w_lo / (1.0 + z_hi), w_hi / (1.0 + z_lo)


def build_model(cfg, wavelength, restframe_range, pad_pixels=0):
    """Build a SpectrumTransformer from the ``model`` section of the config.

    Args:
        cfg: config dict.
        wavelength: the model grid, i.e. the extended grid from
            :func:`resolve_padding`.
        restframe_range: (rest_min, rest_max) from :func:`restframe_wave_range`;
            sets the normalization of the positional encoding. A checkpoint
            that is loaded afterwards replaces it with its stored values.
        pad_pixels: from :func:`resolve_padding`.
    """
    model_cfg = dict(cfg['model'])
    model_cfg.pop('pad_max_dex', None)
    model = SpectrumTransformer(wavelength, pad_pixels=pad_pixels, **model_cfg)
    model.pos_encoder.set_range(*restframe_range, model.tokenizer.sequence_len)
    return model


def build_param_groups(model, weight_decay):
    """Split the parameters into a weight-decay and a no-decay group.

    Weight decay applies to the weight matrices only. All 1-D parameters
    (biases, LayerNorm and BatchNorm weights) and the CLS token are excluded.

    Returns:
        (param_groups, n_decay, n_no_decay)
    """
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or 'cls_token' in name:
            no_decay.append(param)
        else:
            decay.append(param)

    param_groups = []
    if decay:
        param_groups.append({'params': decay, 'weight_decay': weight_decay})
    if no_decay:
        param_groups.append({'params': no_decay, 'weight_decay': 0.0})
    return param_groups, len(decay), len(no_decay)


def build_training_components(cfg, model, wavelength, pad_pixels, grid_log_step,
                              device, verbose=True):
    """Build the augmentation, loss, optimizer and scheduler.

    Args:
        cfg: config dict.
        model: the model from :func:`build_model`.
        wavelength: the NATIVE grid (the augmentation works on the rows of the
            data set and applies the phase padding as its last step).
        pad_pixels, grid_log_step: from :func:`resolve_padding`.
        device: torch device of the training.

    Returns:
        (augmentation, loss_fn, optimizer, scheduler); scheduler is None when
        the config has no ``scheduler`` section.
    """
    aug_cfg = dict(cfg['augmentation'])
    augmentation = Augmentation(
        seq_len=wavelength.size(0), wavelength=wavelength,
        pad_pixels=pad_pixels, grid_log_step=grid_log_step, **aug_cfg).to(device)
    if verbose and augmentation.edge_trim_pixels > 0:
        print(f'Edge trimming: up to {augmentation.edge_trim_pixels} px per edge per view.')

    n_views = aug_cfg['N_replicas'] + int(bool(aug_cfg.get('include_original', False)))
    loss_fn = NTXentLoss(n_views, **cfg['loss'])

    opt_cfg = dict(cfg['optimizer'])
    opt_cls = getattr(torch.optim, opt_cfg.pop('name'))
    weight_decay = opt_cfg.pop('weight_decay', 0.0)
    param_groups, n_decay, n_no_decay = build_param_groups(model, weight_decay)
    if verbose:
        print(f'Optimizer param groups: {n_decay} weight tensors decayed '
              f'(weight_decay={weight_decay}), {n_no_decay} excluded '
              f'(biases / norms / cls_token).')
    optimizer = opt_cls(param_groups, **opt_cfg)

    scheduler = None
    if cfg.get('scheduler') is not None:
        sch_cfg = dict(cfg['scheduler'])
        sch_cls = getattr(torch.optim.lr_scheduler, sch_cfg.pop('name'))
        scheduler = sch_cls(optimizer, **sch_cfg)

    return augmentation, loss_fn, optimizer, scheduler
