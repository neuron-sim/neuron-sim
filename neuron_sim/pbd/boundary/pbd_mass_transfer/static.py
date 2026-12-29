"""The input records of pbd_mass_transfer (TransferHistory): plain data, no step."""

from typing import NamedTuple

import numpy as np


class TransferHistory(NamedTuple):
    timestep: np.floating
    endpoints: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray
    inv_mass: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray
