"""The input records of pbd_edge_refine (Chain, Refinement): plain data, no step."""

from typing import NamedTuple

import numpy as np


class Chain(NamedTuple):
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    inv_mass: np.ndarray
    valid: np.ndarray
    endpoints: np.ndarray
    edge_id: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray
    constraint_valid: np.ndarray


class Refinement(NamedTuple):
    parent_slot: np.ndarray
    ratio: np.ndarray
    mass_share: np.ndarray
    child_id: np.ndarray
    enabled: np.ndarray
