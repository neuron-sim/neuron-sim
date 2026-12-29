"""The input records of pbd_zip_front (ZipHistory): plain data, no step."""

from typing import NamedTuple

import numpy as np


class ZipHistory(NamedTuple):
    reverse: bool
    endpoints: np.ndarray
    weights: np.ndarray
    closure: np.ndarray
    multiplier: np.ndarray
