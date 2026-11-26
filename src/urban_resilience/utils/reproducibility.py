"""Reproducibility utilities for deterministic random number generation."""

from __future__ import annotations

import logging
import os
import random

import numpy as np

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    """Initialize random seeds across Python, NumPy, and PyTorch (when installed).

    Parameters
    ----------
    seed:
        Non-negative integer seed value.

    Raises
    ------
    ValueError
        If ``seed`` is negative or not an integer.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Random seed must be a non-negative integer, got {seed!r}.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        logger.debug("PyTorch is not installed; seeded Python and NumPy with seed=%d.", seed)
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.debug("Seeded Python, NumPy, and PyTorch with seed=%d.", seed)
