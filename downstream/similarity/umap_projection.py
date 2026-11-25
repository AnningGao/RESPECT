#!/usr/bin/env python
"""UMAP projection of the whole-spectrum embeddings, and helpers for maps of a quantity.

The script computes the two-dimensional projection of the paper (n_neighbors =
100, min_dist = 0.99, Euclidean metric, fixed random seed) from the embeddings
as they are (not normalized).

Usage:
    python downstream/similarity/umap_projection.py --embeddings table.fits --out umap.npz

Input: a FITS table (first extension) with TARGETID and EMBEDDING.
Output (.npz): ``coords`` (N, 2) float32 and ``targetid`` (N,), in the row order
of the input, plus the UMAP parameters.

Time: about 1 hour on 16 CPU cores for 1.44 million spectra (about 30 GB of
memory). The projection depends on the set and the order of the input rows and
on the versions of umap-learn and its dependencies.

The functions :func:`cell_edges`, :func:`cell_statistic`,
:func:`remove_redshift_trend` and :func:`remove_redshift_snr_trend` make a map
of any quantity over the projection (for example the median SNR in each cell),
before and after the removal of its trend with redshift and SNR.
"""

import argparse

import numpy as np
from astropy.io import fits

N_NEIGHBORS = 100
MIN_DIST = 0.99
SPREAD = 1.0
METRIC = 'euclidean'
RANDOM_STATE = 42


def umap_projection(emb, n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST, spread=SPREAD,
                    metric=METRIC, random_state=RANDOM_STATE):
    """(N, 2) float32 UMAP coordinates of the (N, D) embeddings."""
    from umap import UMAP
    reducer = UMAP(n_neighbors=n_neighbors, min_dist=min_dist, spread=spread,
                   n_components=2, metric=metric, random_state=random_state)
    return reducer.fit_transform(emb).astype(np.float32)


def cell_edges(xy, n_cells_x=100):
    """Edges of square cells that cover the 0.02-99.98 percentile range of the map.

    Returns:
        (xe, ye): the cell edges along the two axes; ``n_cells_x`` cells along x.
    """
    x0, x1 = np.percentile(xy[:, 0], [0.02, 99.98])
    y0, y1 = np.percentile(xy[:, 1], [0.02, 99.98])
    width = (x1 - x0) / n_cells_x
    return np.arange(x0, x1 + width, width), np.arange(y0, y1 + width, width)


def cell_statistic(xy, y, sel, xe, ye, stat=np.median, min_count=20):
    """A statistic of ``y`` in each cell of the map.

    Args:
        xy: (N, 2) map coordinates.
        y: (N,) quantity.
        sel: (N,) bool, the objects to use.
        xe, ye: cell edges (see :func:`cell_edges`).
        stat: function of a 1-D array (``np.median``; ``np.mean`` for a 0/1 quantity).
        min_count: a cell with fewer objects is NaN.

    Returns:
        (len(ye) - 1, len(xe) - 1) array.
    """
    ix = np.digitize(xy[sel, 0], xe) - 1
    iy = np.digitize(xy[sel, 1], ye) - 1
    nx, ny = len(xe) - 1, len(ye) - 1
    good = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    flat = (iy * nx + ix)[good]
    vals = y[sel][good]
    out = np.full(nx * ny, np.nan)
    order = np.argsort(flat)
    flat, vals = flat[order], vals[order]
    starts = np.flatnonzero(np.r_[True, np.diff(flat) > 0])
    ends = np.r_[starts[1:], len(flat)]
    for s, e in zip(starts, ends):
        if e - s >= min_count:
            out[flat[s]] = stat(vals[s:e])
    return out.reshape(ny, nx)


def remove_redshift_trend(y, z, sel, centre=np.median, dz=0.05, min_count=50):
    """``y`` minus its trend with redshift.

    The trend is the ``centre`` of ``y`` over the objects of ``sel`` in redshift
    bins of width ``dz`` (bins with at least ``min_count`` objects), interpolated
    linearly between the bin centres.
    """
    edges = np.arange(z[sel].min(), z[sel].max() + dz, dz)
    k = np.clip(np.digitize(z, edges) - 1, 0, len(edges) - 2)
    trend = np.full(len(edges) - 1, np.nan)
    for b in np.unique(k[sel]):
        m = sel & (k == b)
        if m.sum() >= min_count:
            trend[b] = centre(y[m])
    centres = 0.5 * (edges[1:] + edges[:-1])
    ok = np.isfinite(trend)
    return y - np.interp(z, centres[ok], trend[ok])


def remove_redshift_snr_trend(y, z, snr, sel, centre=np.median, nz=20, ns=12, min_count=30):
    """``y`` minus its trend with redshift, then minus the remaining trend with SNR.

    The second step subtracts the ``centre`` of the residual in cells of
    (z, log10 SNR). The cells are ``nz`` x ``ns`` quantile bins of the objects
    of ``sel``; a cell with fewer than ``min_count`` objects gives NaN.
    """
    r = remove_redshift_trend(y, z, sel, centre=centre)
    ls = np.log10(np.clip(snr, 1e-3, None))
    s = sel & np.isfinite(r)
    ze = np.unique(np.quantile(z[s], np.linspace(0, 1, nz + 1)))
    se = np.unique(np.quantile(ls[s], np.linspace(0, 1, ns + 1)))
    iz = np.clip(np.digitize(z, ze) - 1, 0, len(ze) - 2)
    js = np.clip(np.digitize(ls, se) - 1, 0, len(se) - 2)
    key = iz * (len(se) - 1) + js
    cen = np.full((len(ze) - 1) * (len(se) - 1), np.nan)
    for c in np.unique(key[s]):
        m = s & (key == c)
        if m.sum() >= min_count:
            cen[c] = centre(r[m])
    return r - cen[key]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--embeddings', required=True, help='FITS table with TARGETID and EMBEDDING')
    ap.add_argument('--out', required=True, help='output .npz file')
    args = ap.parse_args()

    with fits.open(args.embeddings, memmap=True) as h:
        targetid = np.asarray(h[1].data['TARGETID'], dtype=np.int64)
        emb = np.asarray(h[1].data['EMBEDDING'], dtype=np.float32)
    print(f'UMAP of {len(emb):,} embeddings (n_neighbors = {N_NEIGHBORS}, min_dist = {MIN_DIST}, '
          f'metric = {METRIC}, seed = {RANDOM_STATE})', flush=True)
    coords = umap_projection(emb)
    np.savez(args.out, coords=coords, targetid=targetid, n_neighbors=N_NEIGHBORS,
             min_dist=MIN_DIST, spread=SPREAD, metric=METRIC, random_state=RANDOM_STATE)
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
