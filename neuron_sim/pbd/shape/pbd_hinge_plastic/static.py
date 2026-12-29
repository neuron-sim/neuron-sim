"""The input records of pbd_hinge_plastic (HingeHistory): plain data, no step."""

from typing import NamedTuple

import numpy as np


class HingeHistory(NamedTuple):
    hinge_id: np.ndarray
    hinges: np.ndarray
    active: np.ndarray
    angle: np.ndarray
    rest_angle: np.ndarray
