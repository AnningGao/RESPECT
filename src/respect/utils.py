import torch
import torch.nn.functional as F


def fillna(arr, value=0.0):
    """Replace NaN and Inf entries in place."""
    arr[torch.isnan(arr) | torch.isinf(arr)] = value
    return arr


def log_grid_step(wavelength, rtol=0.01):
    """Return the log10 step (dex/pixel) of a log-uniform wavelength grid.

    The step is estimated from the endpoints,
    ``(log10 w[-1] - log10 w[0]) / (L - 1)``, which averages out the float32
    quantization of per-step differences. Raises ValueError if any per-step
    difference deviates from it by more than ``rtol``: the model requires a
    log-uniform grid.
    """
    w = wavelength.detach().to(torch.float64)
    if w.dim() != 1 or w.numel() < 2:
        raise ValueError(f'log_grid_step expects a 1-D grid, got shape {tuple(wavelength.shape)}')
    logw = torch.log10(w)
    step = ((logw[-1] - logw[0]) / (w.numel() - 1)).item()
    if step <= 0:
        raise ValueError('wavelength grid must be increasing')
    dev = (logw.diff() - step).abs().max().item()
    if dev > rtol * step:
        raise ValueError(
            f'wavelength grid is not log-uniform (max step deviation {dev:.3e} dex vs '
            f'step {step:.3e} dex, rtol {rtol})')
    return step


def extend_log_grid(wavelength, pad_pixels, log_step):
    """Extend a log-uniform grid bluewards by ``pad_pixels`` log-steps.

    The native pixels are kept bit-identical (the head is prepended, nothing
    is rebuilt), so content placed at offset ``pad_pixels`` carries exactly
    its native wavelength labels.
    """
    if pad_pixels <= 0:
        return wavelength
    head = (wavelength[0].to(torch.float64)
            * 10.0 ** (log_step * torch.arange(-pad_pixels, 0, dtype=torch.float64,
                                               device=wavelength.device)))
    return torch.cat([head.to(wavelength.dtype), wavelength])


def pad_pixels_from_dex(dex, log_step):
    """Convert a span in dex to whole grid pixels."""
    return int(round(dex / log_step))


def median_filter_1d(x, kernel_size=3, padding_mode='reflect'):
    """Median filter along the last dimension of a (batch, channels, length) tensor.

    ``kernel_size`` must be odd. The output has the same shape as the input.
    """
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
    if kernel_size == 1:
        return x

    padding = kernel_size // 2
    x_padded = F.pad(x, (padding, padding), mode=padding_mode)
    windows = x_padded.unfold(2, kernel_size, 1)  # (batch, channels, length, kernel_size)
    return torch.median(windows, dim=-1)[0]
