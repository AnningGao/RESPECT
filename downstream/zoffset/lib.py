"""Shared definitions of the redshift-offset analysis.

Velocities are in km/s. Two sign conventions are used:

- the estimator predicts ``d``, the error of the redshift it is given:
  positive when that redshift is too high;
- the released offset ``delta_v`` (Equation 1 of the paper) is positive when
  the catalog redshift is too low, so ``delta_v`` is close to ``-d``.
"""

import numpy as np
from astropy.io import fits

from respect.downstream import C_KMS

SEED = 20261015
N_FOLDS = 5
N_SHIFTS = 4                   # embeddings per spectrum: the catalog redshift + 3 trial redshifts

# Calibration cells: 8 redshift bins x 3 S/N bins = 24 cells.
Z_EDGES = np.array([0.0, 0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 9.0])
SNR_EDGES = np.array([3.0, 5.0, 10.0, np.inf])


# --------------------------------------------------------------------------
# Velocities
# --------------------------------------------------------------------------

def shift_z(z, dv):
    """Redshift offset from ``z`` by ``dv`` km/s: 1 + z' = (1 + z) exp(dv / c)."""
    return (1.0 + np.asarray(z, np.float64)) * np.exp(np.asarray(dv, np.float64) / C_KMS) - 1.0


def velocity(z1, z2):
    """Offset of ``z1`` from ``z2`` in km/s: c ln[(1 + z1) / (1 + z2)]."""
    return C_KMS * np.log((1.0 + np.asarray(z1, np.float64)) / (1.0 + np.asarray(z2, np.float64)))


def delta_v(z, z_cat):
    """Equation 1 of the paper: c (z - Z) / (1 + (z + Z) / 2); positive = catalog redshift too low."""
    z, z_cat = np.asarray(z, np.float64), np.asarray(z_cat, np.float64)
    return C_KMS * (z - z_cat) / (1.0 + 0.5 * (z + z_cat))


def nmad(x):
    """Normalized median absolute deviation of the finite values of ``x``."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


# --------------------------------------------------------------------------
# Folds, shifts, weights, cells
# --------------------------------------------------------------------------

def fold_of(targetid):
    """Fold 0..N_FOLDS-1 of each spectrum, from a hash (splitmix64) of its TARGETID."""
    x = np.asarray(targetid).astype(np.uint64)
    with np.errstate(over='ignore'):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(N_FOLDS)).astype(np.int16)


def draw_shifts(rng, shape):
    """Random shifts in km/s: each one is uniform in +/-5000 or Gaussian with sigma 1000, with equal chance."""
    uniform = rng.random(shape) < 0.5
    return np.where(uniform, rng.uniform(-5000.0, 5000.0, shape), rng.normal(0.0, 1000.0, shape))


def redshift_weights(z, anchor, width=0.05):
    """Weights that give the anchors the redshift distribution of the whole sample.

    weight = (share of the sample) / (share of the anchors) in redshift bins of
    ``width``, clipped to [0.2, 5], 0 for spectra that are not anchors, and
    normalized to a mean of 1 over the anchors.
    """
    edges = np.arange(z.min(), z.max() + width, width)
    p_all = np.histogram(z, edges)[0] / len(z)
    p_anchor = np.histogram(z[anchor], edges)[0] / max(anchor.sum(), 1)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(p_anchor > 0, p_all / p_anchor, 1.0)
    w = np.clip(ratio[np.clip(np.digitize(z, edges) - 1, 0, len(ratio) - 1)], 0.2, 5.0)
    w = np.where(anchor, w, 0.0)
    return (w / w[anchor].mean()).astype(np.float32)


def cells(z, snr):
    """Indices (redshift bin, S/N bin) of the calibration cell of each spectrum."""
    zb = np.clip(np.digitize(z, Z_EDGES) - 1, 0, len(Z_EDGES) - 2)
    sb = np.clip(np.digitize(snr, SNR_EDGES) - 1, 0, len(SNR_EDGES) - 2)
    return zb, sb


# --------------------------------------------------------------------------
# Population file
# --------------------------------------------------------------------------

def write_population(path, pop, junk_row, junk_pix):
    """Write the population table (HDU ``POPULATION``) and the list of junk pixels (HDU ``JUNK``).

    Args:
        pop: dict of column name -> array with one row per spectrum.
        junk_row, junk_pix: population row and pixel index of every pixel
            with an extreme uncertainty (see ``respect.downstream.neighbour_ratio``).
    """
    table = fits.BinTableHDU.from_columns(
        [fits.Column(k, _fits_format(v), array=v) for k, v in pop.items()], name='POPULATION')
    junk = fits.BinTableHDU.from_columns([
        fits.Column('ROW', 'J', array=junk_row), fits.Column('PIXEL', 'I', array=junk_pix)], name='JUNK')
    fits.HDUList([fits.PrimaryHDU(), table, junk]).writeto(path, overwrite=True)


def _fits_format(v):
    code = {'b': 'L', 'i': 'K' if v.dtype.itemsize == 8 else 'I', 'f': 'D' if v.dtype.itemsize == 8 else 'E'}
    return (str(v.shape[1]) if v.ndim == 2 else '') + code[v.dtype.kind]


def read_population(path):
    """Read a population file: (dict of columns, junk rows, junk pixels)."""
    with fits.open(path) as h:
        pop = {}
        for name in h['POPULATION'].columns.names:
            col = np.array(h['POPULATION'].data[name])
            pop[name] = col.astype(col.dtype.newbyteorder('='))
        junk_row = h['JUNK'].data['ROW'].astype(np.int64)
        junk_pix = h['JUNK'].data['PIXEL'].astype(np.int64)
    return pop, junk_row, junk_pix


def mask_junk(x, rows, junk_row, junk_pix):
    """Set flux and error of the junk pixels to 0, in place.

    Args:
        x: (n, 2, L) spectra [flux, error].
        rows: (n,) population row of each spectrum of ``x`` (any order).
    """
    rows = np.asarray(rows)
    sel = np.isin(junk_row, rows)
    order = np.argsort(rows)
    b = order[np.searchsorted(rows[order], junk_row[sel])]
    x[b, :, junk_pix[sel]] = 0.0
    return x


def read_ids(path):
    """TARGETIDs of a text file (one per line); an empty array when ``path`` is None."""
    if path is None:
        return np.zeros(0, np.int64)
    return np.loadtxt(path, dtype=np.int64, ndmin=1)
