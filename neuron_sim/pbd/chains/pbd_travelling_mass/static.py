"""The input records of pbd_travelling_mass (LoadHistory): plain data, no step."""

from typing import NamedTuple

import numpy as np


class LoadHistory(NamedTuple):
    nodes: np.ndarray
    shares: np.ndarray
