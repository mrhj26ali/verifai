"""Random seed management."""

from __future__ import annotations

import logging
import random

import numpy as np

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Sets seeds for Python's random module and NumPy.
    PyTorch seeding will be added in Phase 4 (CFG-06).
    
    Args:
        seed: Random seed value
    """
    logger.info(f"Setting random seed: {seed}")
    random.seed(seed)
    np.random.seed(seed)