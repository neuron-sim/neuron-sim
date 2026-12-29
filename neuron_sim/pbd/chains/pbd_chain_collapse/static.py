"""The input records of pbd_chain_collapse (ChainState): plain data, no step."""

from typing import NamedTuple

import numpy as np


class ChainState(NamedTuple):
    node_id: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    mass: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray
    multiplier: np.ndarray
