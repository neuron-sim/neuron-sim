"""The input records of pbd_axial_creep (AxialCreepHistory): plain data, no step."""

from typing import NamedTuple

import numpy as np


class AxialCreepHistory(NamedTuple):
    material_id: np.ndarray
    endpoints: np.ndarray
    original_length: np.ndarray
    rest_length: np.ndarray
    accumulated_creep: np.ndarray
