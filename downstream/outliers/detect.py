#!/usr/bin/env python
"""Outlier detection: how far a spectrum lies from the spectra at the same redshift.

The score of a spectrum is its squared Mahalanobis distance, in the embedding
space, from the spectra of its redshift bin:

  1. pool: the spectra with SNR > 5 of the input file;
  2. normalize the embeddings to unit length;
  3. whiten them with a PCA of the pool, and keep the smallest number of
     components that holds 99 % of the variance;
  4. split the pool into 40 redshift bins with equal numbers of spectra;
  5. in each bin, fit the mean and the Ledoit-Wolf shrinkage covariance, and
     compute D2 = (u - mean)^T covariance^-1 (u - mean) for each spectrum;
  6. rank all spectra of the pool together by D2; the top 0.1 % are the outliers.

Two tests of the outlier set follow: the number of outliers that stay outliers
with 20 or 80 redshift bins, and the number of outliers among the 1 %
highest-SNR spectra of their redshift bin.

Input: whole-spectrum embeddings with the pixels of extreme uncertainty masked,
for the spectra with ZWARN == 0:

    python downstream/embed.py --checkpoint respect_weights.pt --config config.yaml \\
        --spectra spectra.fits --out embeddings_pool.fits \\
        --region whole --mask-junk --zwarn0 --snr-min 5 --batch-size 512

    python downstream/outliers/detect.py --embeddings embeddings_pool.fits \\
        --out outlier_scores.fits

The ZWARN == 0 cut is applied by ``embed.py --zwarn0``; the embedding file has
no ZWARN column, so this script cannot apply it.

Output: a FITS table with one row per spectrum of the pool:

    TARGETID, Z, SNR   from the embedding file
    BIN                redshift bin, 0 to 39
    D2                 squared Mahalanobis distance to the spectra of the bin
    RANK               percentile rank of D2 in the pool, in (0, 1]; 1 = largest D2
    OUTLIER            True for the top 0.1 %

The header holds the summary numbers that the script prints.

Time: less than 10 s on a CPU for 332,009 spectra.
"""

import argparse
import os

import numpy as np
from astropy.io import fits
from sklearn.covariance import LedoitWolf

SNR_MIN = 5.0              # the pool is SNR > SNR_MIN
PCA_VARIANCE = 0.99        # fraction of the variance that the PCA keeps
N_BINS = 40                # redshift bins with equal numbers of spectra
OTHER_BINS = (20, 80)      # numbers of bins of the stability test
TOP_FRACTION = 0.001       # fraction of the pool taken as outliers
HIGH_SNR_FRACTION = 0.01   # "highest-SNR spectra of a bin" in the SNR test


def l2_normalize(emb, eps=1e-12):
    """Rows of ``emb`` scaled to unit length (float32)."""
    emb = np.asarray(emb, dtype=np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), eps)


def pca_whiten(x):
    """Project ``x`` (N, D) on its leading principal components, each scaled to unit variance.

    Returns:
        (N, k) float32 array and k, the smallest number of components that
        holds ``PCA_VARIANCE`` of the variance.
    """
    mean = x.mean(0)
    _, s, vt = np.linalg.svd(np.cov((x - mean).T))
    k = int(np.searchsorted(np.cumsum(s) / s.sum(), PCA_VARIANCE) + 1)
    w = vt[:k].T / np.sqrt(s[:k])
    return ((x - mean) @ w).astype(np.float32), k


def redshift_bins(z, n_bins=N_BINS):
    """Index (0 .. n_bins - 1) of the equal-count redshift bin of each spectrum."""
    edges = np.quantile(z, np.linspace(0, 1, n_bins + 1))
    return np.clip(np.searchsorted(edges, z, side='right') - 1, 0, n_bins - 1)


def bin_mahalanobis(u, bins, n_bins=N_BINS):
    """Squared Mahalanobis distance of each row of ``u`` to the rows of its bin.

    The mean and the covariance of each bin come from the Ledoit-Wolf
    shrinkage estimator.
    """
    d2 = np.empty(len(u), dtype=np.float64)
    for b in range(n_bins):
        m = bins == b
        fit = LedoitWolf().fit(u[m])
        d = u[m] - fit.location_
        d2[m] = np.einsum('ij,jk,ik->i', d, fit.precision_, d)
    return d2


def percentile_rank(score):
    """Percentile rank in (0, 1]; 1 = the largest score."""
    rank = np.empty(len(score), dtype=np.float64)
    rank[np.argsort(score, kind='stable')] = np.arange(1, len(score) + 1) / len(score)
    return rank


def top_fraction(score):
    """True for the ``TOP_FRACTION`` of the spectra with the largest scores."""
    return percentile_rank(score) >= 1 - TOP_FRACTION


def shared_with_other_bins(u, z, outlier, n_bins):
    """Number of outliers that are also outliers when the pool is split into ``n_bins`` bins."""
    other = top_fraction(bin_mahalanobis(u, redshift_bins(z, n_bins), n_bins))
    return int((other & outlier).sum())


def high_snr_outliers(snr, bins, outlier, n_bins=N_BINS):
    """Outliers among the ``HIGH_SNR_FRACTION`` highest-SNR spectra of their redshift bin.

    Returns:
        the number of such outliers, and its ratio to the number expected if
        the outliers did not depend on the SNR.
    """
    high = np.zeros(len(snr), dtype=bool)
    for b in range(n_bins):
        m = np.flatnonzero(bins == b)
        n_high = max(1, int(round(HIGH_SNR_FRACTION * len(m))))
        high[m[np.argsort(snr[m])[-n_high:]]] = True
    n = int(high[outlier].sum())
    return n, n / (HIGH_SNR_FRACTION * outlier.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--embeddings', required=True,
                    help='output of downstream/embed.py --region whole --mask-junk --zwarn0')
    ap.add_argument('--out', required=True, help='output FITS table with the scores of the pool')
    args = ap.parse_args()

    with fits.open(args.embeddings, memmap=True) as h:
        t = h['EMBEDDINGS'].data
        pool = np.asarray(t['SNR']) > SNR_MIN
        targetid = np.asarray(t['TARGETID'][pool], dtype=np.int64)
        z = np.asarray(t['Z'][pool], dtype=np.float64)
        snr = np.asarray(t['SNR'][pool], dtype=np.float32)
        emb = np.asarray(t['EMBEDDING'][pool], dtype=np.float32)
    print(f'pool: {len(z):,} spectra with SNR > {SNR_MIN:g} (of {len(pool):,} in the file)')

    u, n_pca = pca_whiten(l2_normalize(emb))
    print(f'PCA: {n_pca} components hold {PCA_VARIANCE:.0%} of the variance')
    bins = redshift_bins(z)
    d2 = bin_mahalanobis(u, bins)
    rank = percentile_rank(d2)
    outlier = rank >= 1 - TOP_FRACTION
    n_out = int(outlier.sum())
    print(f'outliers: {n_out} spectra (top {TOP_FRACTION:.1%} of D2 over {N_BINS} redshift bins, '
          f'D2 >= {d2[outlier].min():.1f})')

    print('the 10 largest scores:\n   #            TARGETID       Z     SNR      D2')
    for i, p in enumerate(np.argsort(-d2, kind='stable')[:10]):
        print(f'  {i + 1:2d}  {targetid[p]:18d}  {z[p]:6.3f}  {snr[p]:6.1f}  {d2[p]:6.0f}')

    shared = {n: shared_with_other_bins(u, z, outlier, n) for n in OTHER_BINS}
    for n, k in shared.items():
        print(f'with {n} redshift bins: {k} of the {n_out} outliers are shared with the {N_BINS}-bin set')
    n_high, factor = high_snr_outliers(snr, bins, outlier)
    print(f'SNR bias: {n_high} of the {n_out} outliers are among the {HIGH_SNR_FRACTION:.0%} '
          f'highest-SNR spectra of their redshift bin, {factor:.1f} times the number expected by chance')

    hdu = fits.BinTableHDU.from_columns([
        fits.Column('TARGETID', 'K', array=targetid),
        fits.Column('Z', 'D', array=z),
        fits.Column('SNR', 'E', array=snr),
        fits.Column('BIN', 'I', array=bins),
        fits.Column('D2', 'D', array=d2),
        fits.Column('RANK', 'D', array=rank),
        fits.Column('OUTLIER', 'L', array=outlier),
    ], name='SCORES')
    hdu.header['NPCA'] = (n_pca, 'PCA components kept')
    hdu.header['NBINS'] = (N_BINS, 'redshift bins')
    hdu.header['NOUT'] = (n_out, 'outliers (top fraction of D2)')
    for n, k in shared.items():
        hdu.header[f'SHARE{n}'] = (k, f'outliers shared with the {n}-bin set')
    hdu.header['NHISNR'] = (n_high, 'outliers among the highest-SNR 1% of their bin')
    hdu.header['XCHANCE'] = (round(factor, 1), 'NHISNR over the number expected by chance')
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    hdu.writeto(args.out, overwrite=True)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
