"""The shared binding and the batch state of standalone PBD batches: plain data, no step."""

from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True, eq=False)
class Binding:
    """Shared initial data. Endpoints index node_id, not the previous binding."""

    node_id: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    inv_mass: np.ndarray
    constraint_id: np.ndarray
    endpoints: np.ndarray
    rest_length: np.ndarray
    compliance: np.ndarray

    def __post_init__(self):
        for field in fields(self):
            value = np.array(getattr(self, field.name), copy=True)
            value.flags.writeable = False
            object.__setattr__(self, field.name, value)
        for ids in (self.node_id, self.constraint_id):
            if ids.ndim != 1 or ids.dtype.kind != 'i' or np.any(ids < 0) or len(np.unique(ids)) != len(ids):
                raise ValueError('expected unique nonnegative signed integer IDs')
        nodes, edges = len(self.node_id), len(self.constraint_id)
        if (self.endpoints.shape != (edges, 2) or self.endpoints.dtype.kind not in 'iu'
                or np.any(self.endpoints < 0) or np.any(self.endpoints >= nodes)
                or np.any(self.endpoints[:, 0] == self.endpoints[:, 1])):
            raise ValueError('expected distinct in-range node slots')
        dtype = self.position.dtype
        if dtype not in (np.float32, np.float64):
            raise TypeError('expected float32 or float64')
        for value, shape in ((self.position, (nodes, 3)), (self.velocity, (nodes, 3)),
                             (self.inv_mass, (nodes,)), (self.rest_length, (edges,)), (self.compliance, (edges,))):
            if value.shape != shape or value.dtype != dtype or not np.isfinite(value).all():
                raise ValueError('incompatible binding values')
            if value.ndim == 1 and np.any(value < 0):
                raise ValueError('negative mass or constraint parameter')

    def keys(self):
        pairs = np.sort(self.node_id[self.endpoints], axis=1)
        return zip(self.constraint_id, map(tuple, pairs), self.rest_length, self.compliance, strict=True)


class BatchState(NamedTuple):
    binding: Binding
    position: np.ndarray
    velocity: np.ndarray
    multiplier: np.ndarray
    history_valid: np.ndarray
    timestep: np.ndarray
