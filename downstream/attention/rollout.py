"""Attention rollout of the encoder and the tools to stack it against wavelength.

Attention rollout (Abnar & Zuidema 2020) combines the attention maps of all
layers into one map: entry ``[i, j]`` tells how much of the final content of
token ``i`` traces back to input token ``j``. Index 0 is the CLS token.

Two normalized views of the map are used, both with "1 = uniform attention":

- :func:`cls_attention`: the row of the CLS token, over the valid tokens;
- :func:`token_attention`: the rows of the spectral tokens, over the OTHER
  valid tokens (the token itself and the CLS token are left out).

The helpers at the end place tokens on a common wavelength grid and sum the
attention per bin.
"""

import numpy as np
import torch

from respect.downstream import token_validity

RESIDUAL = 0.5     # weight of the identity (the residual connection) in each layer


def rollout(layers):
    """Attention rollout of a batch of spectra.

    Args:
        layers: list of (B, heads, S, S) attention weights, first layer first,
            as returned by ``model(x, z, return_attention=True)``.

    Returns:
        (B, S, S) tensor. Each layer contributes the matrix
        ``0.5 * A + 0.5 * I`` (A = mean over the heads, rows normalized to
        sum 1); the result is the product of these matrices, last layer on
        the left.
    """
    mats = [a.mean(1) for a in layers]
    eye = torch.eye(mats[0].size(-1), device=mats[0].device, dtype=mats[0].dtype).unsqueeze(0)
    out = eye.expand_as(mats[0]).clone()
    for a in mats:
        a = (1.0 - RESIDUAL) * a + RESIDUAL * eye
        a = a / a.sum(dim=-1, keepdim=True)
        out = torch.bmm(a, out)
    return out


@torch.no_grad()
def rollout_of_spectra(model, x, z):
    """Rollout map and token validity of spectra ``x`` (B, 2, L) at redshifts ``z`` (B,).

    Returns:
        (B, S + 1, S + 1) rollout map (index 0 = CLS) and the (B, S) bool mask
        of the tokens that entered attention.
    """
    _, layers = model(x, z, return_attention=True)
    return rollout(layers), token_validity(model, x)


def cls_attention(roll, valid, eps=1e-12):
    """Attention from the CLS token to the spectral tokens, 1 = uniform.

    The CLS row of the rollout map (without the CLS column) is divided by its
    sum over the valid tokens and multiplied by the number of valid tokens.

    Returns:
        (B, S) tensor; NaN on the tokens that did not enter attention.
    """
    v = valid.to(roll.dtype)
    row = roll[:, 0, 1:] * v
    row = row / row.sum(-1, keepdim=True).clamp(min=eps) * v.sum(1, keepdim=True)
    return torch.where(valid, row, torch.full_like(row, float('nan')))


def token_attention(roll, valid, eps=1e-12):
    """Attention among the spectral tokens, 1 = uniform over the other valid tokens.

    Row i (the query) of the token block of the rollout map is divided by its
    sum over the valid keys j != i and multiplied by (number of valid
    tokens - 1). The diagonal is left out because the rollout starts from the
    identity, so a token always keeps a large share of itself.

    Returns:
        (B, S, S) tensor ``E[query, key]``; NaN on the diagonal and where the
        query or the key did not enter attention.
    """
    v = valid.to(roll.dtype)
    n = roll.size(-1) - 1
    eye = torch.eye(n, dtype=torch.bool, device=roll.device)
    tok = (roll[:, 1:, 1:] * v.unsqueeze(1)).masked_fill(eye, 0.0)
    n_keys = (v.sum(1) - 1).clamp(min=1)
    rowsum = tok.sum(-1, keepdim=True)
    out = tok / rowsum.clamp(min=eps) * n_keys.view(-1, 1, 1)
    keep = valid.unsqueeze(2) & valid.unsqueeze(1) & ~eye & (rowsum > eps)
    return torch.where(keep, out, torch.full_like(out, float('nan')))


# --------------------------------------------------------------------------
# Wavelength grid and binning
# --------------------------------------------------------------------------

def log_grid(lo, hi, dex):
    """Edges and centres (Angstrom) of a log-uniform grid with a step of ``dex``.

    The last edge is the first one at or above ``hi``.
    """
    edges = 10.0 ** np.arange(np.log10(lo), np.log10(hi) + dex, dex)
    return edges, np.sqrt(edges[1:] * edges[:-1])


def add_to_bins(total, count, lam, values, keep, lo, dex):
    """Add ``values`` at wavelengths ``lam`` to the running sums of a :func:`log_grid`.

    Args:
        total, count: (n_bins,) float arrays, updated in place.
        lam, values: 1-D arrays of the same length.
        keep: bool array; only these entries (and those inside the grid) are added.
        lo, dex: first edge and step of the grid.
    """
    b = np.floor((np.log10(lam) - np.log10(lo)) / dex).astype(int)
    good = keep & (b >= 0) & (b < len(total))
    total += np.bincount(b[good], weights=values[good], minlength=len(total))
    count += np.bincount(b[good], minlength=len(total))


def bin_membership(lam, valid, edges):
    """One-hot membership of tokens in wavelength bins.

    Args:
        lam: (B, S) wavelength of each token.
        valid: (B, S) bool; other tokens belong to no bin.
        edges: (n_bins + 1,) bin edges; a bin is [edge, next edge).

    Returns:
        (B, n_bins, S) tensor of 0 and 1.
    """
    edges = torch.as_tensor(np.asarray(edges), dtype=lam.dtype, device=lam.device)
    nb = edges.numel() - 1
    idx = torch.bucketize(lam, edges, right=True) - 1
    ok = valid & (idx >= 0) & (idx < nb)
    member = torch.zeros(lam.size(0), nb, lam.size(1), dtype=lam.dtype, device=lam.device)
    member.scatter_(1, idx.clamp(0, nb - 1).unsqueeze(1), ok.to(lam.dtype).unsqueeze(1))
    return member


def bin_profile(values, member):
    """Sum per bin of per-token values (B, S), NaN = no value.

    Returns:
        (n_bins,) sum and (n_bins,) number of token entries.
    """
    finite = torch.isfinite(values).to(values.dtype)
    return (torch.einsum('bkn,bn->k', member, torch.nan_to_num(values, nan=0.0)),
            torch.einsum('bkn,bn->k', member, finite))


def bin_pairs(att, member):
    """Sum per pair of bins of a token-to-token matrix (B, S, S).

    Returns three (n_bins, n_bins) tensors, [query bin, key bin]:
        the sum of the matrix entries (NaN entries count as 0),
        the number of token pairs (it includes the pairs with a NaN entry,
        that is, the pair of a token with itself),
        the number of spectra with at least one token in both bins.
    """
    total = torch.einsum('bik,bkl,bjl->bij', member, torch.nan_to_num(att, nan=0.0), member).sum(0)
    n_tok = member.sum(-1)                                   # (B, n_bins)
    present = (n_tok > 0).to(att.dtype)
    return (total, torch.einsum('bi,bj->ij', n_tok, n_tok),
            torch.einsum('bi,bj->ij', present, present))
