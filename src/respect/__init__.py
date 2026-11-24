"""RESPECT: REstframe SPECtral Transformer for quasar spectra."""

from .augmentation import Augmentation
from .dataset import SpectrumDataset
from .loss import NTXentLoss
from .model import SpectrumTransformer
from .trainer import ContrastiveTrainer

__version__ = "1.0.0"
