import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """NT-Xent contrastive loss over several views per spectrum.

    The input rows are view-major, as :class:`~respect.augmentation.Augmentation`
    returns them: ``n_views`` groups of ``batch_size`` rows, and row
    ``v * batch_size + i`` is view ``v`` of spectrum ``i``. For each row the
    positives are the other views of the same spectrum and the negatives are
    all rows of other spectra:

        loss_i = -log( sum_{p in positives} exp(s_ip / T)
                       / sum_{k != i} exp(s_ik / T) )

    with ``s`` the cosine similarity and ``T`` the temperature.

    Args:
        n_views (int): views per spectrum (>= 2).
        temperature (float): temperature T.
    """

    def __init__(self, n_views, temperature=0.1):
        super().__init__()
        if n_views < 2:
            raise ValueError(f"NTXentLoss needs at least 2 views per spectrum; got {n_views}.")
        self.n_views = n_views
        self.temperature = temperature
        self._masks = None

    def _get_masks(self, batch_size, device):
        """(self_mask, pos_mask), each (n_views * B, n_views * B); cached."""
        if self._masks is None or self._masks[0] != (batch_size, device):
            n = self.n_views * batch_size
            self_mask = torch.eye(n, dtype=torch.bool, device=device)
            other_view = ~torch.eye(self.n_views, dtype=torch.bool)
            pos_mask = torch.kron(other_view.float(),
                                  torch.eye(batch_size)).bool().to(device)
            self._masks = ((batch_size, device), self_mask, pos_mask)
        return self._masks[1:]

    def forward(self, z):
        """
        Args:
            z: embeddings of shape (n_views * batch_size, dim), view-major.
        """
        self_mask, pos_mask = self._get_masks(z.size(0) // self.n_views, z.device)
        z = F.normalize(z, dim=1)
        sim = torch.matmul(z, z.T) / self.temperature
        # loss = -logsumexp(positives) + logsumexp(all rows except self)
        log_pos = torch.logsumexp(sim.masked_fill(~pos_mask, float('-inf')), dim=1)
        log_all = torch.logsumexp(sim.masked_fill(self_mask, float('-inf')), dim=1)
        return -(log_pos - log_all).mean()
