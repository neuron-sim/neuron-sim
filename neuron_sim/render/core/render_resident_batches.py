"""Resident launch routing. Subranges keep full-request port and output addresses."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.render.core import raster_camera_bindings
from neuron_sim.runtime.layout_render import RAY_LANES
from neuron_sim.render.core.raster_camera_bindings import Frame
from neuron_sim.render.core.ray_batch_bindings import RaySpan, bind_ray_batch
from neuron_sim.types import Model

OPERATOR = Operator(
    name="render_resident_batches",
    summary="Route ray and raster frame batches to resident launches for an environment subrange.",
    reference=(),
    kernel=(),
    static=(),
    host=("RayBatch", "ray_batches", "FrameBatch", "RasterSchedule", "raster_batches"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


def _bounds(nenv, start, stop):
    if stop is None:
        stop = nenv
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in (nenv, start, stop)):
        raise ValueError('expected integer environment bounds')
    if not 0 <= start <= stop <= nenv:
        raise ValueError('invalid environment range')
    return int(start), int(stop)


@dataclass(frozen=True, slots=True)
class RayBatch:
    """Group first+i reads (env, start:start+count) and writes [slot, slot+count)."""

    launch: int
    first: int
    groups: int
    spans: tuple[RaySpan, ...]

    @property
    def valid(self):
        """Physical (lane, group) mask for both result ports."""
        counts = np.zeros(self.groups, np.intp)
        counts[self.first:self.first + len(self.spans)] = [span.count for span in self.spans]
        return np.arange(RAY_LANES)[:, None] < counts


def ray_batches(model, data, G=1, *, start=0, stop=None, options=None):
    """Bind this call's host or resident inputs, never the previous result fields."""
    start, stop = _bounds(data.nenv, start, stop)
    binding = bind_ray_batch(model, data, G, options=options)
    _, width = binding.kernel.batch_shape
    tiles = (width + RAY_LANES - 1) // RAY_LANES
    cursor, end = start * tiles, stop * tiles
    batches = []
    while cursor < end:
        launch, first = divmod(cursor, G)
        limit = min(end, (launch + 1) * G)
        spans = []
        for index in range(cursor, limit):
            env, tile = divmod(index, tiles)
            offset = tile * RAY_LANES
            spans.append(RaySpan(env, offset, min(RAY_LANES, width - offset), env * width + offset))
        batches.append(RayBatch(launch, first, G, tuple(spans)))
        cursor = limit
    return tuple(batches)


@dataclass(frozen=True, slots=True)
class FrameBatch:
    """Live members start at first; setup flattens (partition, group) in C order.

    Frame.pose selects inputs. Image members additionally use camera.valid[tile,lane]
    and write Frame.field_range(name); disabled members have no frame or destination.
    """

    source: int
    launch: int
    first: int
    capacity: int
    frames: tuple[Frame, ...]

    @property
    def valid(self):
        return tuple(self.first <= member < self.first + len(self.frames) for member in range(self.capacity))


@dataclass(frozen=True, slots=True)
class RasterSchedule:
    setup: tuple[FrameBatch, ...]
    image: tuple[FrameBatch, ...]
    compose: tuple[Frame, ...]


def _launches(frames, *, setup):
    batches = {}
    for frame in frames:
        launch = frame.setup_address[0] if setup else frame.image_address[0]
        batches.setdefault((frame.camera.source, launch), []).append(frame)
    for (source, launch), members in sorted(batches.items()):
        head = members[0]
        if setup:
            _, row, group = head.setup_address
            rows, groups = head.camera.setup.outputs[0].shape[:2]
            first, capacity = row * groups + group, rows * groups
        else:
            first = head.image_address[1]
            capacity = head.camera.image.outputs[0].shape[1]
        yield FrameBatch(source, launch, first, capacity, tuple(members))


def raster_batches(models, nenv, *, start=0, stop=None):
    """One model or ordered native models (separate sources for unlike resolutions).

    Setup and fused image are independent leaf schedules, not a bucket copy.
    Compose in (env, source, cam) order, regardless of native launch order.
    """
    start, stop = _bounds(nenv, start, stop)
    models = (models,) if isinstance(models, Model) else tuple(models)
    if start == stop or not models or not any(model.ncam for model in models):
        return RasterSchedule((), (), ())
    layout = raster_camera_bindings.build(models, 1)
    stride = layout.size
    frames = tuple(Frame(frame.camera, env, env * stride + frame.start)
                   for env in range(start, stop) for frame in layout.frames)
    return RasterSchedule(tuple(_launches(frames, setup=True)), tuple(_launches(frames, setup=False)), frames)
