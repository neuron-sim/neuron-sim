"""Static raster ports and env-major, per-field dense pixel intervals.

Each source model keeps its native launch order. Use separate source models for
different resolutions. The setup return is tile-local; raster consumes its own
camera-space coefficients before localization, not an extra HBM input.

The tables are host code with no kernel of their own, but ``build`` needs the
nki package (the simulator toolchain): it builds the raster_setup and raster
kernels and traces their ports with the NKI compiler frontend. Without nki it
raises ModuleNotFoundError.
"""

from bisect import bisect_right
from dataclasses import dataclass, replace
from inspect import signature

import numpy as np

from neuron_sim.ops.operator import Operator
from neuron_sim.types import Model

OPERATOR = Operator(
    name="raster_camera_bindings",
    summary="Static raster ports and env-major dense pixel intervals for every camera frame.",
    reference=(),
    kernel=(),
    static=(),
    host=("Port", "Leaf", "Camera", "Primitive", "Coefficients", "Frame", "Plan", "build"),
    device_entry=None,
    status="reference",
    internal=False,
    standalone=True,
)


def _index(value, limit):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value < limit:
        raise ValueError(f'index {value} outside [0, {limit})')
    return int(value)


@dataclass(frozen=True)
class Port:
    name: str
    shape: tuple
    dtype: np.dtype


@dataclass(frozen=True)
class Leaf:
    sources: tuple[str, ...]
    inputs: tuple[Port, ...]
    outputs: tuple[Port, ...]
    sbuf_peak: int


def _ports(kernel, poses):
    """Trace declarations only, without running a simulator or compiling a NEFF."""
    from nki.compiler.driver import nki_ir_context
    from nki.compiler.frontend import TracerFrontend

    names = signature(kernel.function).parameters
    args = {name: np.empty(shape, dtype)
            for name, shape, dtype in zip(names, kernel.shapes, kernel.dtypes, strict=True)}
    if kernel.reads[:len(poses)] != poses:
        raise ValueError('inconsistent raster pose bindings')
    static = tuple(names)[len(poses):len(poses) + len(names) - len(kernel.reads)]
    sources = (*poses, *static, *kernel.reads[len(poses):])
    types = {'f32': np.dtype(np.float32), 'i32': np.dtype(np.int32)}

    def ports(labels, tensors):
        return tuple(Port(name, tuple(spec.shape), types[str(spec.element_type)])
                     for name, spec in zip(labels, tensors, strict=True))

    with nki_ir_context() as context:
        graph = TracerFrontend().compile(context, kernel.function, inputs=args)
        function, = (op for op in graph.module.body.operations if 'function_type' in op.attributes)
        abi = function.attributes['function_type'].value
        return Leaf(sources, ports(names, abi.inputs), ports(kernel.writes, abi.results), kernel.sbuf_peak)


@dataclass(frozen=True, eq=False)
class Camera:
    source: int
    model: Model
    cam: int
    width: int
    height: int
    setup: Leaf
    image: Leaf
    spans: tuple
    batch_size: int
    counter: int
    coordinates: np.ndarray
    directions: np.ndarray
    indices: np.ndarray
    valid: np.ndarray
    inverse: np.ndarray
    tri_geom: np.ndarray
    plane_geom: np.ndarray

    @property
    def capacity(self):
        return self.setup.outputs[0].shape[-1]


@dataclass(frozen=True)
class Primitive:
    frame: 'Frame'
    local: int


@dataclass(frozen=True)
class Coefficients:
    frame: 'Frame'
    tile: int
    slot: int

    @property
    def address(self):
        """Setup launch, partition, group, tile, slot; last axis is the packet."""
        return (*self.frame.setup_address, self.tile, self.slot)


@dataclass(frozen=True, eq=False)
class Frame:
    camera: Camera
    env: int
    start: int

    @property
    def stop(self):
        return self.start + self.camera.width * self.camera.height

    @property
    def pose(self):
        return self.camera.source, self.env, self.camera.cam

    @property
    def setup_address(self):
        camera = self.camera
        rows, groups = camera.setup.outputs[0].shape[:2]
        batch, lane = divmod(self.env * camera.model.ncam + camera.cam, rows * groups)
        return batch, *divmod(lane, groups)

    @property
    def image_address(self):
        camera = self.camera
        batch, member = divmod(self.env, camera.image.outputs[0].shape[1])
        return batch * camera.model.ncam + camera.cam, member

    def target(self, tile, lane):
        """Dense pixel offset, shared by scalar and vector image fields."""
        tiles, lanes = self.camera.indices.shape
        key = _index(tile, tiles), _index(lane, lanes)
        if not self.camera.valid[key]:
            raise ValueError('invalid edge lane')
        return self.start + int(self.camera.indices[key])

    def image_index(self, tile, lane):
        """Image launch followed by physical output axes, excluding channels."""
        self.target(tile, lane)
        launch, member = self.image_address
        return launch, lane, member, tile

    def field_range(self, name):
        """Half-open element interval in a flat output field, including channels."""
        for port in self.camera.image.outputs[:4]:
            if port.name == name:
                channels = port.shape[-1]
                return range(self.start * channels, self.stop * channels)
        raise ValueError(f'not an image field: {name}')

    def primitive(self, local):
        count = len(self.camera.tri_geom) + len(self.camera.plane_geom)
        return Primitive(self, _index(local, count))

    def coefficients(self, tile, slot):
        return Coefficients(self, _index(tile, len(self.camera.indices)), _index(slot, self.camera.capacity))

    def resolve(self, tile, slot, primitive, coefficients):
        """Resolve an occupied bucket reference, never infer occupancy from geometry."""
        if coefficients != self.coefficients(tile, slot):
            raise ValueError('foreign coefficient packet')
        if not isinstance(primitive, Primitive) or primitive.frame is not self:
            raise ValueError('foreign primitive')
        local = self.primitive(primitive.local).local
        triangles = self.camera.tri_geom
        if local < len(triangles):
            return int(triangles[local])
        return int(self.camera.plane_geom[local - len(triangles)])


@dataclass(frozen=True)
class Plan:
    cameras: tuple[Camera, ...]
    nenv: int
    frames: tuple[Frame, ...]

    def __post_init__(self):
        if not self.cameras or self.nenv < 1 or len(self.frames) != len(self.cameras) * self.nenv:
            raise ValueError('incomplete frame plan')
        cursor = 0
        for number, frame in enumerate(self.frames):
            env, cam = divmod(number, len(self.cameras))
            if frame.start != cursor or frame.env != env or frame.camera is not self.cameras[cam]:
                raise ValueError('overlap, gap or wrong frame owner')
            cursor = frame.stop

    @property
    def size(self):
        return self.frames[-1].stop

    def locate(self, address):
        address = _index(address, self.size)
        frame = self.frames[bisect_right(self.frames, address, key=lambda item: item.start) - 1]
        tile, lane = frame.camera.inverse[address - frame.start]
        return frame, int(tile), int(lane)


def _layout(model):
    from neuron_sim.render.core.raster_setup import kernel as _raster_setup
    from neuron_sim.render.core.raster import kernel as raster
    from neuron_sim.render.core.render_mesh import make_render_mesh

    front, image = _raster_setup.build(model), raster.build(model)
    setup, output = _ports(front, front.reads), _ports(image, front.reads)
    tiles = image.tiles
    ntile, lanes = tiles.indices.shape
    ids, coefficients, overflow, lengths = setup.outputs
    if (ids.shape[2] != ntile or coefficients.shape[:-1] != ids.shape or
            overflow.shape != lengths.shape or lengths.shape != ids.shape[:3] or
            any(port.shape[:3] != (lanes, image.frames, ntile) for port in output.outputs[:4])):
        raise ValueError('inconsistent raster tile ports')
    indices = tiles.indices[tiles.valid]
    width, height = map(int, model.cam_resolution[0])
    if not np.array_equal(np.sort(indices), np.arange(width * height)):
        raise ValueError('invalid tile coverage')
    inverse = np.empty((width * height, 2), np.intp)
    inverse[indices] = np.argwhere(tiles.valid)
    inverse.setflags(write=False)
    mesh = make_render_mesh(model)
    return tuple(Camera(0, model, cam, width, height, setup, output, front.spans, front.batch_size, image.counter,
                        front.coordinates[cam], image.directions[cam], tiles.indices, tiles.valid, inverse,
                        mesh.tri_geom, mesh.plane_geom) for cam in range(model.ncam))


def build(models, nenv):
    """Plan one Model or an ordered sequence of independently launchable Models.

    Needs the nki package: the raster_setup and raster kernels are built and their ports traced.
    """
    if type(nenv) is not int or nenv < 1:
        raise ValueError('nenv must be a positive integer')
    cameras = []
    for source, model in enumerate((models,) if isinstance(models, Model) else models):
        if not model.ncam:
            raise ValueError('expected a camera')
        model = model.cast(np.float32)
        layouts = model.cache(__name__, lambda model=model: _layout(model))
        cameras.extend(replace(camera, source=source) for camera in layouts)
    frames = []
    cursor = 0
    for env in range(nenv):
        for camera in cameras:
            frame = Frame(camera, env, cursor)
            frames.append(frame)
            cursor = frame.stop
    return Plan(tuple(cameras), nenv, tuple(frames))
