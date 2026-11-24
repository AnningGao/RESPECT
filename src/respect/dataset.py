import numpy as np
import torch
from astropy.io import fits

from .utils import fillna


class SpectrumDataset(torch.utils.data.Dataset):
    """Spectra from one FITS file on a common wavelength grid.

    File layout:

    ===  ==========================================================
    HDU  Content
    ===  ==========================================================
    1    Catalog table with the columns ``TARGETID``, ``TARGET_RA``,
         ``TARGET_DEC``, ``Z`` and ``SNR``.
    2    Wavelength grid, shape ``(L,)``.
    3    Flux, shape ``(N, L)``.
    4    Inverse variance, shape ``(N, L)``.
    ===  ==========================================================

    Each item is ``(spectrum, snr, z)`` where ``spectrum`` has shape ``(2, L)``
    with the channels [flux, error]. ``error = 1 / sqrt(ivar)``, and a pixel
    with ``ivar == 0`` gets ``error = 0``: this is the marker of an invalid
    pixel in the whole package.

    The catalog is read at construction. Flux and inverse variance are read
    per row from the FITS memory map on demand.

    Args:
        file: path of the FITS file.
        z_min, z_max, snr_min, snr_max: optional inclusive cuts on the catalog.
    """

    def __init__(self, file, z_min=None, z_max=None, snr_min=None, snr_max=None):
        super().__init__()
        self._fits_path = file
        # The FITS handle is opened lazily on the first __getitem__ of each
        # process, so that every DataLoader worker opens its own handle and
        # the OS page cache shares the mapped pages between processes.
        self._hdul = None
        self._flux = None
        self._ivar = None
        self._load_catalog(z_min, z_max, snr_min, snr_max)

    @staticmethod
    def _to_native(arr):
        arr = arr.astype(arr.dtype.newbyteorder('='))
        if arr.dtype.kind == 'f':
            arr = arr.astype(np.float32)
        return arr

    def _load_catalog(self, z_min, z_max, snr_min, snr_max):
        print(f'Loading {self._fits_path}')
        with fits.open(self._fits_path, memmap=True) as data:
            cat = data[1].data
            self.ra = torch.from_numpy(self._to_native(np.array(cat['TARGET_RA'])))
            self.dec = torch.from_numpy(self._to_native(np.array(cat['TARGET_DEC'])))
            self.target_id = torch.from_numpy(self._to_native(np.array(cat['TARGETID'])))
            self.z = torch.from_numpy(self._to_native(np.array(cat['Z'])))
            self.snr = torch.from_numpy(self._to_native(np.array(cat['SNR'])))
            del cat

            self.wave = torch.from_numpy(self._to_native(data[2].data))
            n_total, self._spectrum_len = data[3].data.shape

        keep = torch.ones(n_total, dtype=torch.bool)
        if z_min is not None:   keep &= self.z >= z_min
        if z_max is not None:   keep &= self.z <= z_max
        if snr_min is not None: keep &= self.snr >= snr_min
        if snr_max is not None: keep &= self.snr <= snr_max

        if keep.all():
            self._row_idx = None  # 1:1 indexing into the FITS file
        else:
            print(f'  Cuts (z=[{z_min}, {z_max}], snr=[{snr_min}, {snr_max}]): '
                  f'kept {int(keep.sum())}/{n_total}')
            self.target_id = self.target_id[keep]
            self.ra = self.ra[keep]
            self.dec = self.dec[keep]
            self.z = self.z[keep]
            self.snr = self.snr[keep]
            self._row_idx = torch.nonzero(keep, as_tuple=False).flatten()

        print(f'  n_spectra={self.target_id.numel()}, spectrum_len={self._spectrum_len}')

    def _ensure_open(self):
        if self._hdul is None:
            self._hdul = fits.open(self._fits_path, memmap=True)
            self._flux = self._hdul[3].data
            self._ivar = self._hdul[4].data

    def __getstate__(self):
        # Drop the open file handle so the dataset can be pickled (spawn-based
        # DataLoader workers); each worker opens the file again lazily.
        state = self.__dict__.copy()
        state['_hdul'] = None
        state['_flux'] = None
        state['_ivar'] = None
        return state

    def __len__(self):
        return self.target_id.numel()

    def __getitem__(self, idx):
        self._ensure_open()
        row = int(self._row_idx[idx]) if self._row_idx is not None else int(idx)
        flux = torch.from_numpy(np.asarray(self._flux[row], dtype=np.float32))
        ivar = torch.from_numpy(np.asarray(self._ivar[row], dtype=np.float32))
        error = fillna(torch.sqrt(1. / ivar), value=0.)
        return torch.stack([flux, error], dim=0), self.snr[idx], self.z[idx]
