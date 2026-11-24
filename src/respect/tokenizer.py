import torch
import torch.nn as nn
import torch.nn.functional as F


class OverlappedPatchTokenizer(nn.Module):
    """Split a spectrum into overlapping, evenly spaced flux patches.

    The ``sequence_len`` patches together cover every pixel of the grid.
    Patch starts are spread uniformly over ``[0, spectrum_len - patch_size]``
    (stride ``(L - patch_size) / (N - 1)``, which is fractional in general),
    so every patch has exactly ``patch_size = L // N + 2 * overlap_size``
    pixels and adjacent patches share about ``2 * overlap_size`` pixels. One
    shared linear layer maps each flux patch to a token.

    Only the flux channel enters the token. The error channel decides which
    tokens are valid (see :meth:`token_validity`).

    Args:
        d_model (int): token dimension.
        sequence_len (int): number of tokens N.
        spectrum_len (int): number of pixels L of the input grid.
        overlap_size (int): overlap parameter A in the patch size above.
    """

    def __init__(self, d_model, sequence_len, spectrum_len, overlap_size):
        super().__init__()
        self.d_model = d_model
        self.sequence_len = sequence_len
        self.spectrum_len = spectrum_len
        self.overlap_size = overlap_size
        self.patch_size = spectrum_len // sequence_len + 2 * overlap_size
        if self.patch_size > spectrum_len:
            raise ValueError(
                f"patch_size {self.patch_size} exceeds spectrum_len {spectrum_len} "
                f"(sequence_len={sequence_len}, overlap_size={overlap_size}); "
                f"reduce overlap_size or sequence_len.")

        self.patch_to_embedding = nn.Linear(self.patch_size, d_model)

        # Static patch geometry. Not persistent: these buffers are derived
        # from the constructor arguments and stay out of the state dict.
        step = (spectrum_len - self.patch_size) / max(sequence_len - 1, 1)
        starts = torch.tensor([round(i * step) for i in range(sequence_len)],
                              dtype=torch.long)
        ends = starts + self.patch_size
        self.register_buffer('patch_starts', starts, persistent=False)
        self.register_buffer('patch_ends', ends, persistent=False)
        self.register_buffer('patch_centers', starts + self.patch_size // 2,
                             persistent=False)
        self.register_buffer(
            'patch_index', starts.unsqueeze(1) + torch.arange(self.patch_size),
            persistent=False)                                    # (N, patch_size)

        # The patches must cover [0, L) without a gap.
        if (ends[-1].item() != spectrum_len
                or (starts[1:] < starts[:-1]).any()
                or (starts[1:] > ends[:-1]).any()):
            raise ValueError(
                f"patch grid cannot cover the full spectrum "
                f"(spectrum_len={spectrum_len}, sequence_len={sequence_len}, "
                f"overlap_size={overlap_size}); increase overlap_size or "
                f"sequence_len.")

    def forward(self, spectrum):
        """
        Args:
            spectrum (torch.Tensor): shape (B, 2, spectrum_len), channels
                [flux, error].

        Returns:
            torch.Tensor: tokens of shape (B, sequence_len, d_model).
        """
        patches = spectrum[:, 0][:, self.patch_index]            # (B, N, patch_size)
        return self.patch_to_embedding(patches)

    def token_validity(self, spectrum, threshold):
        """Per-token validity mask.

        A pixel is invalid if and only if its error is 0. This marks missing
        data, pixels that an augmentation masked, and padding. A token is
        invalid when the fraction of invalid pixels in its patch is
        >= ``threshold``. Any threshold <= 1 / patch_size (e.g. 0.01) gives the
        strict rule "one invalid pixel drops the token".

        Args:
            spectrum (torch.Tensor): shape (B, 2, spectrum_len), channels
                [flux, error].
            threshold (float): invalid fraction in (0, 1].

        Returns:
            torch.Tensor: bool mask of shape (B, sequence_len); True = valid.
        """
        invalid = spectrum[:, 1, :] == 0                         # (B, L)
        cum = F.pad(invalid.cumsum(dim=1), (1, 0))               # (B, L+1)
        counts = cum[:, self.patch_ends] - cum[:, self.patch_starts]
        # -1e-6 shields non-dyadic threshold * patch_size boundaries from float
        # round-up; counts are integers, so an exact boundary never flips.
        return counts.float() < threshold * self.patch_size - 1e-6
