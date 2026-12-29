"""The input records of pbd_dynamic_topology (EdgeHistory): plain data, no step."""

from typing import NamedTuple

import numpy as np


class EdgeHistory(NamedTuple):
    edge_id: np.ndarray
    endpoints: np.ndarray
    multiplier: np.ndarray
