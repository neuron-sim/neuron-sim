"""Static routing for the dense ray segment. No device transfers or launches.

The module imports without the NKI package; only ``bind_ray_batch``, which builds the ray kernel, needs it.
"""

from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.runtime.layout_render import RAY_LANES
from neuron_sim.runtime.device import _ROWS, DeviceData
from neuron_sim.types import Data

if TYPE_CHECKING:
    from neuron_sim.render.core.ray.kernel import _RayKernel

OPERATOR = Operator(
    name="ray_batch_bindings",
    summary="Static routing of dense ray batches to launch ports and flat output slots.",
    reference=(),
    kernel=(),
    static=(),
    host=("RaySpan", "RayBatchBindings", "bind_ray_batch"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


@dataclass(frozen=True, slots=True)
class RaySpan:
    """Lanes [0, count) read local rays at start and write consecutive flat slots."""

    env: int
    start: int
    count: int
    slot: int

    @property
    def device_row(self):
        """Environment batch and row for all four resident input fields."""
        return divmod(self.env, _ROWS)


@dataclass(frozen=True, slots=True)
class RayBatchBindings:
    data: Data
    kernel: '_RayKernel'

    def groups(self):
        """Yield one tuple per launch, indexed by G; absent tail groups have no destination."""
        nenv, nray = self.kernel.batch_shape
        spans = (RaySpan(env, start, min(RAY_LANES, nray - start), env * nray + start)
                 for env in range(nenv) for start in range(0, nray, RAY_LANES))
        return batched(spans, self.kernel.G)

    def pack(self):
        """Pair the official host input ports with their destination spans."""
        if isinstance(self.data, DeviceData):
            raise TypeError('resident inputs use groups() and device_row, not host packing')
        return zip(self.kernel.batches(self.data), self.groups(), strict=True)

    def unpack(self, outputs):
        """Scatter host port pairs in launch order, including misses, never padded lanes."""
        shape = self.kernel.batch_shape
        distance = np.empty(shape, np.float32)
        geomid = np.empty(shape, np.int32)
        port = (RAY_LANES, self.kernel.G, 1, 1)
        for spans, (values, indices) in zip(self.groups(), outputs, strict=True):
            if values.shape != port or indices.shape != port:
                raise ValueError(f'expected ray output ports of shape {port}')
            if values.dtype != distance.dtype or indices.dtype != geomid.dtype:
                raise TypeError('expected float32 ray_dist and int32 ray_geomid')
            for group, span in enumerate(spans):
                slots = slice(span.slot, span.slot + span.count)
                distance.flat[slots] = values[:span.count, group, 0, 0]
                geomid.flat[slots] = indices[:span.count, group, 0, 0]
        return distance, geomid


def bind_ray_batch(model, data, G=1, *, options=None):
    """Bind current input metadata, not previous outputs or the model's default width.

    The dense segment has no count/mask ports. Only shape padding is static;
    retain the original Data so resident tensors and lazy initializers stay live.
    """
    from neuron_sim.render.core.ray import kernel as ray

    if data.dtype != np.float32:
        raise TypeError('ray kernel requires float32 Data')
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')

    def shape(name):
        if isinstance(data, DeviceData):
            tail, dtype = data.fields[name]
            dimensions = (data.nenv, *tail)
        else:
            array = getattr(data, name)
            dimensions, dtype = array.shape, array.dtype
        if dtype != np.float32:
            raise TypeError(f'{name} must be float32')
        return dimensions

    points = shape('ray_pnt')
    if len(points) != 3 or points[0] != data.nenv or points[2] != 3 or shape('ray_vec') != points:
        raise ValueError('expected matching (nenv,nray,3) ray inputs')
    poses = (data.nenv, model.ngeom, 3)
    if shape('geom_xpos') != poses or shape('geom_xmat') != (*poses, 3):
        raise ValueError('geometry poses do not match model')
    kernel = ray.build(model, G, nenv=data.nenv, nray=points[1], options=options)
    return RayBatchBindings(data, kernel)
