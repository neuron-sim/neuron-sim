"""Logical result bounds for one resident ray launch, before tile packing."""

from dataclasses import dataclass
from operator import index

import numpy as np

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="ray_launch_extent",
    summary="Logical environment and ray bounds of one resident ray launch before tile packing.",
    reference=(),
    kernel=(),
    static=(),
    host=("RayLaunchExtent", "bind_ray_extent"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, slots=True)
class RayLaunchExtent:
    capacity: tuple[int, int]
    nenv: int
    nray: int

    @property
    def environments(self) -> range:
        return range(self.nenv)

    @property
    def rays(self) -> range:
        return range(self.nray)

    @property
    def commit(self) -> tuple[slice, slice]:
        """Index both ray_dist and ray_geomid in logical (env, ray) order."""
        return slice(0, self.nenv), slice(0, self.nray)


def _count(value):
    if isinstance(value, (bool, np.bool_)) or index(value) < 0:
        raise ValueError("ray dimensions must be nonnegative integers")
    return index(value)


def bind_ray_extent(kernel, data) -> RayLaunchExtent:
    """Bind a shape-specific ray.build result to unpadded Data for this call."""
    if kernel.batch_shape is None:
        raise ValueError("ray build requires explicit nenv and nray capacity")
    max_env, max_ray = map(_count, kernel.batch_shape)
    nenv = _count(data.nenv)
    point, direction = data.ray_pnt, data.ray_vec
    if point.shape != direction.shape or point.ndim != 3 or point.shape[0] != nenv or point.shape[2] != 3:
        raise ValueError("expected matching (nenv,nray,3) ray inputs")
    if data.dtype != np.float32 or point.dtype != np.float32 or direction.dtype != np.float32:
        raise TypeError("resident ray inputs must be float32")
    nray = point.shape[1]
    if nenv > max_env or nray > max_ray:
        raise ValueError("ray request exceeds build capacity")
    return RayLaunchExtent((max_env, max_ray), nenv, nray)
