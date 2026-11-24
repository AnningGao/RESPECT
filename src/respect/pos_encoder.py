import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding of the rest-frame log wavelength.

    The position of a token is the natural log of its rest-frame wavelength,
    ``log(lambda_obs / (1 + z))``, shifted and scaled by a fixed normalization
    (:meth:`set_range`) so that the positions of one spectrum advance by about
    one unit per token. The position then enters the sine/cosine scheme of
    Vaswani et al. (2017).

    The normalization is stored in the state dict (``log_wavelength_base``,
    ``diff``), so a checkpoint carries the values of its training run.

    Args:
        d_model (int): dimension of the encoding (even).
    """

    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.register_buffer('log_wavelength_base', torch.tensor(0.0))
        self.register_buffer('diff', torch.tensor(0.0))
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        self.register_buffer('div_term', div_term, persistent=False)

    @torch.no_grad()
    def set_range(self, rest_wave_min, rest_wave_max, n_tokens):
        """Set the normalization from the rest-frame span of the data set.

        Args:
            rest_wave_min (float): smallest rest-frame wavelength,
                ``lambda_obs_min / (1 + z_max)``.
            rest_wave_max (float): largest rest-frame wavelength,
                ``lambda_obs_max / (1 + z_min)``.
            n_tokens (int): number of tokens of one spectrum.
        """
        log_min = math.log(rest_wave_min)
        diff = (math.log(rest_wave_max) - log_min) / n_tokens
        self.diff.fill_(diff)
        self.log_wavelength_base.fill_(log_min - diff)

    def forward(self, wavelength, z):
        """
        Args:
            wavelength (torch.Tensor): observed-frame wavelength of the token
                centers, shape (S,).
            z (torch.Tensor): redshift of each spectrum, shape (B,).

        Returns:
            torch.Tensor: positional encodings of shape (B, S, d_model).
        """
        rest = wavelength.unsqueeze(0) / (1.0 + z).unsqueeze(1)  # (B, S)
        position = (torch.log(rest.clamp(min=1e-10)) - self.log_wavelength_base) \
            / (self.diff + 1e-10)
        angle = position.unsqueeze(-1) * self.div_term           # (B, S, d_model / 2)
        pos_encoding = torch.zeros(*rest.shape, self.d_model, device=rest.device)
        pos_encoding[:, :, 0::2] = torch.sin(angle)
        pos_encoding[:, :, 1::2] = torch.cos(angle)
        return pos_encoding
