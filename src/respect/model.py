import torch
import torch.nn as nn
import torch.nn.functional as F

from .pos_encoder import SinusoidalPositionalEncoding
from .tokenizer import OverlappedPatchTokenizer
from .transformer import TransformerEncoder


class ProjectionHead(nn.Module):
    """SimCLR-style MLP projection head applied to the CLS embedding.

    The contrastive loss is computed on ``g(h)`` while downstream tasks use
    the pre-projection representation ``h``. Layout:
    ``Linear -> BatchNorm1d -> ReLU -> Linear`` (the loss L2-normalizes the
    output). Used for training only.
    """

    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        return self.net(x)


class SpectrumTransformer(nn.Module):
    """REstframe SPECtral Transformer: the encoder of a quasar spectrum.

    Pipeline of one forward pass:

    1. :class:`OverlappedPatchTokenizer` turns the flux into tokens.
    2. :class:`SinusoidalPositionalEncoding` adds the rest-frame wavelength of
       each token.
    3. A learned CLS token is prepended.
    4. :class:`TransformerEncoder` processes the sequence. Tokens that cover
       invalid pixels (error == 0) are excluded from attention.

    The output at index 0 (the CLS token) is the embedding of the spectrum.

    Args:
        wavelength (torch.Tensor): observed-frame wavelength grid of the model,
            shape (L,), log-uniform. When ``pad_pixels > 0`` this is the
            extended grid (see ``pad_pixels``).
        d_model (int): embedding dimension.
        sequence_len (int): number of spectral tokens.
        overlap_size (int): patch overlap parameter of the tokenizer.
        nhead, num_layers, dim_feedforward, dropout: transformer encoder
            settings.
        token_drop_threshold (float): a token is excluded from attention when
            the invalid fraction of its patch is >= this value, in (0, 1].
        pad_pixels (int): random phase padding. ``wavelength`` holds
            ``pad_pixels`` extra pixels on the blue side of the native grid.
            During training the augmentation places each view at a random
            offset in the extended grid, so that the position of a spectral
            feature in the token lattice does not reveal the redshift. An
            input of the native length is placed at offset ``pad_pixels``,
            where its wavelength labels are the native ones. 0 = off.
        use_projection_head (bool): attach a :class:`ProjectionHead` for the
            contrastive loss (see :meth:`project`).
    """

    def __init__(self, wavelength, d_model=128, sequence_len=512, overlap_size=4,
                 nhead=8, num_layers=4, dim_feedforward=512, dropout=0.1,
                 token_drop_threshold=0.01, pad_pixels=0,
                 use_projection_head=True):
        super().__init__()
        if not (0.0 < float(token_drop_threshold) <= 1.0):
            raise ValueError(
                f"token_drop_threshold must be in (0, 1] (got {token_drop_threshold}).")
        if not (isinstance(pad_pixels, int) and pad_pixels >= 0):
            raise ValueError(
                f'pad_pixels must be a non-negative int (got {pad_pixels!r})')
        self.d_model = d_model
        self.token_drop_threshold = float(token_drop_threshold)
        self.pad_pixels = pad_pixels

        self.register_buffer('wavelength', wavelength)
        self.tokenizer = OverlappedPatchTokenizer(
            d_model, sequence_len, wavelength.size(0), overlap_size)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model)
        self.encoder = TransformerEncoder(
            d_model, nhead, num_layers, dim_feedforward, dropout)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.projection_head = ProjectionHead(d_model) if use_projection_head else None

    def forward(self, spectrum, z, return_attention=False):
        """
        Args:
            spectrum (torch.Tensor): shape (B, 2, L), channels [flux, error],
                on the model grid or on the native grid (see ``pad_pixels``).
                error == 0 marks an invalid pixel.
            z (torch.Tensor): redshift of each spectrum, shape (B,).
            return_attention (bool): also return the attention weights of each
                layer.

        Returns:
            torch.Tensor: shape (B, sequence_len + 1, d_model). Index 0 is the
            CLS embedding. With ``return_attention`` a tuple
            ``(output, attn_weights_list)``.
        """
        K = self.pad_pixels
        L = self.wavelength.size(0)
        if spectrum.size(-1) != L:
            if K > 0 and spectrum.size(-1) == L - K:
                # Native-length input: pad with invalid pixels (flux = error = 0).
                spectrum = F.pad(spectrum, (K, 0))
            else:
                raise ValueError(
                    f"input length {spectrum.size(-1)} matches neither the grid "
                    f"length {L} nor the native length {L - K}")

        tokens = self.tokenizer(spectrum)                        # (B, S, d_model)
        valid = self.tokenizer.token_validity(spectrum, self.token_drop_threshold)
        tokens = tokens + self.pos_encoder(
            self.wavelength[self.tokenizer.patch_centers], z)

        batch_size = tokens.size(0)
        tokens = torch.cat([self.cls_token.expand(batch_size, -1, -1), tokens], dim=1)
        # The CLS token is always a valid attention key, so no attention row
        # is ever fully masked.
        key_padding_mask = torch.cat(
            [valid.new_zeros(batch_size, 1), ~valid], dim=1)

        output, attn_weights_list = self.encoder(
            tokens, key_padding_mask=key_padding_mask,
            return_attention=return_attention)
        if return_attention:
            return output, attn_weights_list
        return output

    def project(self, x):
        """Apply the projection head; identity when the model has none."""
        if self.projection_head is None:
            return x
        return self.projection_head(x)
