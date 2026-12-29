"""The input records of pbd_frame_history (FrameHistory): plain data, no step."""

from typing import NamedTuple

import numpy as np


class FrameHistory(NamedTuple):
    timestep: np.floating
    constraint_id: np.ndarray
    endpoints: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray
    valid: np.ndarray
    multiplier: np.ndarray
