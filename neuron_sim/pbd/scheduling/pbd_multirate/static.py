"""The input records of pbd_multirate (RateGroup): plain data, no step."""

from typing import NamedTuple

import numpy as np


class RateGroup(NamedTuple):
    endpoints: np.ndarray
    rest: np.ndarray
    compliance: np.ndarray
    constraint_id: np.ndarray
    valid: np.ndarray
    period: int = 1
    phase: int = 0
    enabled: bool = True
    reset: bool = False
