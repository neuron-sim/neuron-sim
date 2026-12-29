"""The wavefront stages of the resident path tracer as NKI kernels (devices "simulator" and "trainium").

The kernels compute the formulas of the reference role (see ``reference.py``) in float32, one ray per lane, in the
lane layout of ``pathtrace_device.static.Lanes``: a launch holds ``G`` groups of 128 lanes, every group holds rays
of one environment, and a per-lane port ``name`` of width ``w`` is a ``(128, G, 1, w)`` tensor (``Lanes.pack``).
Flags are 0/1 floats and geom ids floats (-1 for none). Per-environment tables are ``(1, G, rows, cols)`` tensors
(``Lanes.tables(values, lanes=1)``) that the kernel broadcasts to the 128 lanes of each group by DMA, as the
primitive hit and light kernels do:

- ``camera``: ``cam_xpos (ncam, 3)`` and ``cam_xmat (ncam, 9)`` of the environment.
- ``intersect``: ``prim_xpos (P, 3)``, ``prim_xmat (P, 9)`` of the visible primitives in ``Scene.primitives``
  order and ``mesh_xpos (M, 3)``, ``mesh_xmat (M, 9)`` of ``Scene.mesh_geoms`` (``P``, ``M`` at least 1, zero rows
  when the scene has none); ``pose_tables`` builds them from ``geom_xpos`` and ``geom_xmat``.

Kernels (``build(kind, scene_or_model, G)``), with ports in the order of their binding in ``static.py``:

- ``'camera'`` (``CAMERA``): camera rays with the pinhole and fisheye formulas of
  ``render.core.camera_lens.kernel``, one pass per camera, kept where a one-hot of the lane's camera index
  selects it. Build constants: the cameras (from the model and ``lenses``) and ``jitter``.
- ``'intersect'`` (``INTERSECT``, plus a seventh output port ``face``, the global mesh face as a float, -1 for
  none): one fused kernel. ``pathtrace_primitive_hit.kernel.emit`` finds the nearest primitive. Then, for every
  chunk of at most 64 instance tiles, ``pathtrace_mesh_bounds.kernel.emit`` gives the lane mask of the chunk's
  tiles (its limit is the nearest hit so far), and for every tile of the chunk
  ``pathtrace_triangle_hit.kernel.emit_table`` and ``emit`` test the tile's faces with the lane limit
  ``select(mask, min(t_max, best), 0)``. A face hit is always nearer than the best hit, so it replaces it; equal
  distances keep the earlier tile or the primitive. The winning face's attributes (face normal, corner normals,
  corner texture coordinates, face tangent and texture handedness in the mesh frame, and its global index) come
  from a constant table per tile, gathered by a one-hot of the winning slot on the tensor engine (op
  ``'wavefront_face'``). At the end the barycentric weights interpolate them and the mesh pose (picked by geom id
  from ``mesh_xmat``) turns them to world space; plane tangents come from the primitive pose table; tangents are
  made perpendicular to the shading normal. The tangent port has four columns: the unit tangent, then the
  handedness ``w`` of the texture coordinates (the winning face's on mesh hits, +1 on other hits, 0 on misses),
  as ``pathtrace_intersect.static.Hit``. The tile tables are compile-time constants, so the kernel sweeps every
  tile of the scene for every lane: scenes with more than ``RESIDENT_TILES`` instance tiles are refused.
- ``'hit'``, ``'shadow'``, ``'visible'``, ``'cutout'`` (build constant ``epsilon``), ``'merge'``: elementwise.

Every kernel gives finite outputs (``MISS`` included) on lanes whose inputs are all zero, and applies lane masks
with selects, never with multiplies.

Ops. Besides the ops of ``pathtrace_math.kernel.execute_ops`` the emitters append ``'wavefront_const'`` (a
constant table copied into every lane and group) and ``'wavefront_face'`` (the face attribute gather), and the
triangle emitters ``'tile_table'``, ``'tile_intersect'``, ``'below'`` and ``'repeat_group'``. This module's
``execute_ops`` runs the first two and routes the triangle names to ``pathtrace_triangle_hit.kernel.execute_ops``
and every other op to ``pathtrace_math.kernel.execute_ops``; a kernel that calls ``emit_intersect`` must use it.
The intersection uses the primitive hit unit's context class (exact reciprocals).

What runs where: the formulas run in the kernel, in the NKI simulator for "simulator" or on a NeuronCore for
"trainium". The resident loop launches the built kernels through ``pathtrace_device.kernel.Residency``. The
standalone entries ``camera``, ``intersect``, ``hit``, ``shadow``, ``visible``, ``cutout_step`` and ``merge`` take
the arguments of the reference functions, pack them with ``Lanes``, launch every batch through
``Kernel.simulate_batch`` and unpack the results on the host (for tests and single calls). Inputs must be float32.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.core.camera_lens.host import cameras
from neuron_sim.render.core.camera_lens.kernel import _rays
from neuron_sim.render.pathtrace.pathtrace_device.static import LANES, Lanes
from neuron_sim.render.pathtrace.pathtrace_intersect.host import _inputs as _ray_inputs
from neuron_sim.render.pathtrace.pathtrace_intersect.static import Hit
from neuron_sim.render.pathtrace.pathtrace_math import kernel as _math
from neuron_sim.render.pathtrace.pathtrace_mesh_bounds import kernel as _mesh_bounds
from neuron_sim.render.pathtrace.pathtrace_primitive_hit import kernel as _primitive_hit
from neuron_sim.render.pathtrace.pathtrace_scene.static import MISS, Scene
from neuron_sim.render.pathtrace.pathtrace_triangle_hit import kernel as _triangle_hit
from neuron_sim.render.pathtrace.pathtrace_wavefront import reference as _reference
from neuron_sim.render.pathtrace.pathtrace_wavefront.static import (
    CAMERA, CUTOUT, HIT, INTERSECT, MERGE, RESIDENT_TILES, SHADOW, VISIBLE,
)
from neuron_sim.runtime import conv
from neuron_sim.types import GeomType

_LARGEST_G = 8
# Instance tiles per mesh bounds pass of the fused intersection.
_TILE_CHUNK = 64
_CONSTANT = 'wavefront_const'
_FACE = 'wavefront_face'
_TRIANGLE_OPS = frozenset(('tile_table', 'tile_intersect', 'below', 'repeat_group'))
# Columns of the face attribute table: face normal, corner normals, corner uv, face tangent, texture handedness,
# global face index.
_GEOMETRIC, _NORMALS, _UVS, _TANGENT, _HANDEDNESS, _INDEX = 0, 3, 12, 18, 21, 22
_FACE_WIDTH = 23
_KINDS = {'camera': CAMERA, 'intersect': INTERSECT, 'hit': HIT, 'shadow': SHADOW, 'visible': VISIBLE,
          'cutout': CUTOUT, 'merge': MERGE}
_WIDTHS = {'pixel': 3, 'valid': 1, 'u': 4, 'origin': 3, 'direction': 3, 'alive': 1, 'throughput': 3, 'radiance': 3,
           'pdf': 1, 'delta': 1, 'forward': 3, 't_max': 1, 't': 1, 'geomid': 1, 'normal': 3, 'shading': 3, 'uv': 2,
           'tangent': 4, 'face': 1, 'position': 3, 'found': 1, 'wo': 3, 'depth': 1, 'castshadow': 1, 'shadow': 1,
           'distance': 1, 'unoccluded': 1, 'travelled': 1, 'cut': 1, 'origin_out': 3, 't_max_out': 1,
           'travelled_out': 1, 't_new': 1, 'geomid_new': 1, 'normal_new': 3, 'shading_new': 3, 'uv_new': 2,
           'tangent_new': 4, 't_out': 1, 'geomid_out': 1, 'normal_out': 3, 'shading_out': 3, 'uv_out': 2,
           'tangent_out': 4}
_BUILT = {}


# Building


def build(kind, scene_or_model, G=1, **constants):
    """Build the ``kind`` kernel for ``G`` groups of 128 lanes per launch.

    kind            one of ``'camera'``, ``'intersect'``, ``'hit'``, ``'shadow'``, ``'visible'``, ``'cutout'``,
                    ``'merge'``.
    scene_or_model  ``'intersect'``: the ``Scene``. ``'camera'``: a ``Scene`` (its model, lenses and jitter) or a
                    model. ``'cutout'``: a ``Scene`` gives the default ``epsilon``. The other kinds ignore it
                    (None is fine).
    constants       ``'camera'``: ``lenses`` (``{camera id: Lens}``) and ``jitter`` (bool), overriding the scene's;
                    ``'cutout'``: ``epsilon`` (the step past a cut surface, default ``scene.epsilon``).

    Builds are cached: on the model for ``'camera'`` (per cameras and jitter) and ``'intersect'`` (per scene
    settings), in this module for the others. Raises ValueError for an unknown kind, a bad ``G``, an intersection
    scene with more than ``RESIDENT_TILES`` instance tiles or a cutout without ``epsilon``; TypeError for unknown
    constants; ``conv.CapacityError`` when the kernel does not fit in SBUF with ``G``. Host only.
    """
    if kind not in _KINDS:
        raise ValueError(f'pathtrace_wavefront: kind must be one of {tuple(_KINDS)}, got {kind!r}')
    _check_group(G)
    if kind == 'camera':
        m, lenses, jitter = _reference._camera_setup(scene_or_model, constants.pop('lenses', None),
                                                     constants.pop('jitter', None))
        _no_constants(kind, constants)
        optics = cameras(m, lenses)
        return m.cache((__name__, 'camera', G, optics, jitter),
                       lambda: _build('camera', G, optics=optics, jitter=jitter))
    if kind == 'intersect':
        _no_constants(kind, constants)
        scene = _scene(scene_or_model)
        _resident_tiles(scene)
        return scene.model.cache((__name__, 'intersect', scene.key, G), lambda: _build('intersect', G, scene=scene))
    epsilon = None
    if kind == 'cutout':
        epsilon = constants.pop('epsilon', None)
        if epsilon is None:
            if not isinstance(scene_or_model, Scene):
                raise ValueError('pathtrace_wavefront: the cutout kernel needs epsilon (or a Scene to take it from)')
            epsilon = scene_or_model.epsilon
        epsilon = _reference._epsilon(epsilon)
    _no_constants(kind, constants)
    key = (kind, G, epsilon)
    if key not in _BUILT:
        _BUILT[key] = _build(kind, G, epsilon=epsilon)
    return _BUILT[key]


def _check_group(G):
    if type(G) is not int or G < 1:
        raise ValueError('pathtrace_wavefront: G must be a positive integer')


def _no_constants(kind, constants):
    if constants:
        raise TypeError(f'pathtrace_wavefront: the {kind} kernel takes no constants {tuple(sorted(constants))}')


def _scene(value):
    if not isinstance(value, Scene):
        raise TypeError(f'pathtrace_wavefront: expected a pathtrace Scene, got {type(value).__name__}')
    return value


def _resident_tiles(scene):
    """The instance tile count of ``scene``; ValueError when it exceeds ``RESIDENT_TILES``."""
    count = len(scene.tile_instance)
    if count > RESIDENT_TILES:
        raise ValueError(f'pathtrace_wavefront: the scene has {count} mesh instance tiles; the resident '
                         f'intersection sweeps at most {RESIDENT_TILES}. Render it with PathTrace(resident=False)')
    return count


def _counts(scene):
    """``(primitive rows, mesh rows)`` of the pose tables: at least 1 each."""
    primitives = sum(len(ids) for _, ids in scene.primitives)
    return max(primitives, 1), max(len(scene.mesh_geoms), 1)


def _tables(kind, scene=None, optics=None):
    """``{port: (rows, cols)}`` of the per-environment table ports of ``kind``."""
    if kind == 'camera':
        return {'cam_xpos': (len(optics), 3), 'cam_xmat': (len(optics), 9)}
    if kind == 'intersect':
        primitives, meshes = _counts(scene)
        return {'prim_xpos': (primitives, 3), 'prim_xmat': (primitives, 9), 'mesh_xpos': (meshes, 3),
                'mesh_xmat': (meshes, 9)}
    return {}


def _outputs(kind):
    """Output ports of ``kind``: the binding's writes, and ``face`` for the intersection."""
    writes = _KINDS[kind].writes
    return (*writes, 'face') if kind == 'intersect' else writes


def _build(kind, G, *, scene=None, optics=None, jitter=None, epsilon=None):
    binding = _KINDS[kind]
    tables = _tables(kind, scene, optics)
    outputs = _outputs(kind)
    cx = _primitive_hit._Context(G) if kind == 'intersect' else conv.Context(G)
    try:
        for name in binding.reads:
            cx.fields[name] = cx.temp(*tables[name]) if name in tables else cx.temp(1, _WIDTHS[name])
        for name in outputs:
            cx.fields[name] = cx.temp(1, _WIDTHS[name])
        if kind == 'camera':
            _emit_camera(cx, optics, jitter)
        elif kind == 'intersect':
            emit_intersect(cx, scene)
        elif kind == 'cutout':
            emit_cutout(cx, epsilon)
        else:
            _EMITTERS[kind](cx)
        if cx.slot_bytes > conv.CAPACITY:
            raise conv.CapacityError(f'{cx.slot_bytes} bytes/partition exceeds {conv.CAPACITY}')
    except conv.CapacityError as error:
        detail = ''
        if kind == 'intersect':
            detail = f' ({len(scene.tile_instance)} mesh instance tiles, {_counts(scene)[0]} primitive rows)'
        raise conv.CapacityError(f'pathtrace_wavefront: the {kind} kernel{detail} does not fit in SBUF with G={G}: '
                                 f'{error}') from error
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    reads = tuple(cx.fields[name].slot for name in binding.reads)
    writes = tuple(cx.fields[name].slot for name in outputs)
    broadcast = tuple(name in tables for name in binding.reads)
    cx.instructions['DMA'] += len(reads) + len(writes)
    inputs = tuple((1, *shapes[slot][1:]) if table else shapes[slot]
                   for slot, table in zip(reads, broadcast, strict=True))
    function = _FUNCTIONS[kind](shapes, dtypes, ops, reads, broadcast, writes)
    return conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.peak, function, inputs,
                       (np.float32,) * len(inputs), input_names=binding.reads, output_names=outputs)


# Kernel bodies


def _run(shapes, dtypes, ops, reads, broadcast, writes, arguments):
    """Kernel body: DMA the inputs into their SBUF slots (tables broadcast to every lane), run the ops, DMA the
    outputs to HBM."""
    slots = [nl.ndarray(shape, dtype=dtype, buffer=nl.sbuf) for shape, dtype in zip(shapes, dtypes, strict=True)]
    for slot, table, argument in zip(reads, broadcast, arguments, strict=False):
        nisa.dma_copy(dst=slots[slot], src=argument.broadcast(0, LANES) if table else argument)
    execute_ops(slots, ops)
    results = []
    for slot in writes:
        result = nl.ndarray(shapes[slot], dtype=nl.float32, buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[slot])
        results.append(result)
    return tuple(results)


def _camera_function(*layout):
    @nki.jit
    def camera_kernel(pixel, valid, u, cam_xpos, cam_xmat):
        return _run(*layout, (pixel, valid, u, cam_xpos, cam_xmat))

    return camera_kernel


def _intersect_function(*layout):
    @nki.jit
    def intersect_kernel(prim_xpos, prim_xmat, mesh_xpos, mesh_xmat, origin, direction, t_max, valid):
        return _run(*layout, (prim_xpos, prim_xmat, mesh_xpos, mesh_xmat, origin, direction, t_max, valid))

    return intersect_kernel


def _hit_function(*layout):
    @nki.jit
    def hit_kernel(origin, direction, t, geomid, alive, forward):
        return _run(*layout, (origin, direction, t, geomid, alive, forward))

    return hit_kernel


def _shadow_function(*layout):
    @nki.jit
    def shadow_kernel(found, castshadow, pdf):
        return _run(*layout, (found, castshadow, pdf))

    return shadow_kernel


def _visible_function(*layout):
    @nki.jit
    def visible_kernel(t, distance, castshadow):
        return _run(*layout, (t, distance, castshadow))

    return visible_kernel


def _cutout_function(*layout):
    @nki.jit
    def cutout_kernel(origin, direction, t, t_max, travelled, cut):
        return _run(*layout, (origin, direction, t, t_max, travelled, cut))

    return cutout_kernel


def _merge_function(*layout):
    @nki.jit
    def merge_kernel(cut, t, geomid, normal, shading, uv, tangent, travelled, t_new, geomid_new, normal_new,
                     shading_new, uv_new, tangent_new):
        return _run(*layout, (cut, t, geomid, normal, shading, uv, tangent, travelled, t_new, geomid_new, normal_new,
                              shading_new, uv_new, tangent_new))

    return merge_kernel


_FUNCTIONS = {'camera': _camera_function, 'intersect': _intersect_function, 'hit': _hit_function,
              'shadow': _shadow_function, 'visible': _visible_function, 'cutout': _cutout_function,
              'merge': _merge_function}


def execute_ops(slots, ops):
    """Run the ops of the wavefront kernels on SBUF slots.

    ``'wavefront_const'`` copies a constant ``(rows, cols)`` table into every lane and group of a whole slot (one
    DMA per group). ``'wavefront_face'`` gathers one row of a ``(rows, width)`` face table per lane: per group the
    lane's ``(1, rows)`` one-hot is transposed on the tensor engine and multiplied with the table, which the
    ``'table'`` op put into partitions ``0 .. rows - 1`` of group 0. The triangle ops (``'tile_table'``,
    ``'tile_intersect'``, ``'below'``, ``'repeat_group'``) go to ``pathtrace_triangle_hit.kernel.execute_ops``,
    everything else to ``pathtrace_math.kernel.execute_ops``.
    """
    for operation in ops:
        name, dst, left, right = operation
        if name == _CONSTANT:
            source = conv.shared_constant(np.ascontiguousarray(np.broadcast_to(right, (LANES, *right.shape))))
            for group in range(slots[dst].shape[1]):
                nisa.dma_copy(dst=slots[dst][:, group, :, :], src=source)
        elif name == _FACE:
            onehot, scratch, rows = left
            width = slots[dst].shape[-1]
            for group in range(slots[dst].shape[1]):
                transposed = nl.ndarray((rows, LANES), nl.float32, buffer=nl.psum)
                nisa.nc_transpose(dst=transposed, data=slots[onehot][:, group, 0, :])
                nisa.tensor_copy(dst=slots[scratch][:rows, group, 0, :], src=transposed)
                result = nl.ndarray((LANES, width), nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=result, stationary=slots[scratch][:rows, group, 0, :],
                               moving=slots[right][:rows, 0, 0, :], accumulate=False)
                nisa.tensor_copy(dst=slots[dst][:, group, 0, :], src=result)
        elif name in _TRIANGLE_OPS:
            _triangle_hit.execute_ops(slots, (operation,))
        else:
            _math.execute_ops(slots, (operation,))


# Emission helpers


def _fields(cx, kind, tables=None):
    """The read and write tiles of ``kind`` from ``cx.fields``, checked against their shapes."""
    tables = tables or {}
    tiles = []
    for name in (*_KINDS[kind].reads, *_KINDS[kind].writes):
        tile = cx.fields.get(name)
        # Not tables.get(name, default): the default would look the table names up in _WIDTHS.
        shape = tables[name] if name in tables else (1, _WIDTHS[name])
        if not isinstance(tile, conv.Tile) or tile.shape != shape:
            raise ValueError(f'pathtrace_wavefront: cx.fields[{name!r}] must be a tile of shape {shape}')
        tiles.append(tile)
    return tiles


def _constant(cx, tile, values):
    """Fill the whole ``tile`` of every lane and group with the constant ``values`` (its shape), by DMA."""
    values = np.ascontiguousarray(values, np.float32)
    if values.shape != tile.shape:
        raise ValueError(f'pathtrace_wavefront: constant of shape {values.shape} for a tile of shape {tile.shape}')
    values.flags.writeable = False
    cx.ops.append((_CONSTANT, tile.slot, None, values))
    cx.instructions['DMA'] += cx.G


def _flag(work, value):
    """A clean 0/1 mask from a 0/1 float input."""
    return work.op('ge', value, 0.5)


def _not(work, mask):
    return work.op('lt', mask, 0.5)


def _columns(tile):
    return tuple(tile.cols(column) for column in range(tile.shape[1]))


def _choose(cx, dst, src, mask):
    """``dst = src`` where the ``(1, 1)`` ``mask`` holds, per column (``src`` a tile or a tuple of columns)."""
    parts = _columns(src) if isinstance(src, conv.Tile) else tuple(src)
    for column, part in enumerate(parts):
        cx.issue('copy_if', dst.cols(column), part, mask)


def _store(cx, dst, src, mask, other):
    """``dst = src`` where ``mask`` holds, ``other`` (a tile of the same shape, or a number) elsewhere."""
    if isinstance(other, conv.Tile):
        cx.issue('copy', dst, other)
    else:
        cx.issue('fill', dst, dst, float(other))
    _choose(cx, dst, src, mask)


def _spread(work, mask, width):
    """A ``(1, width)`` tile with the ``(1, 1)`` ``mask`` in every column (copies that double the filled part)."""
    cx = work.cx
    out = work.keep(cx.temp(1, width))
    cx.issue('copy', out.cols(0), mask)
    filled = 1
    while filled < width:
        step = min(filled, width - filled)
        cx.issue('copy', out.cols(filled, step), out.cols(0, step))
        filled += step
    return out


def _rotate(work, matrix, vector):
    """``R v`` for the row-major ``(1, 9)`` rotation ``matrix`` and a 3-tuple ``vector``."""
    return tuple(work.dot([matrix.cols(3 * axis + index) for index in range(3)], list(vector)) for axis in range(3))


# Camera


def emit_camera(cx, scene_or_model, lenses=None, jitter=None):
    """Emit the camera rays of ``CAMERA`` over the fields of ``cx``, one ray per lane.

    ``scene_or_model``, ``lenses`` and ``jitter`` as ``reference.camera``. Reads ``pixel (1, 3)``, ``valid``,
    ``u (1, 4)``, the tables ``cam_xpos (ncam, 3)``, ``cam_xmat (ncam, 9)``; writes the ``CAMERA`` outputs. Every
    intermediate is released.
    """
    m, lenses, jitter = _reference._camera_setup(scene_or_model, lenses, jitter)
    _emit_camera(cx, cameras(m, lenses), jitter)


def _emit_camera(cx, optics, jitter):
    tables = _tables('camera', optics=optics)
    pixel, valid, u, positions, rotations, *outputs = _fields(cx, 'camera', tables)
    origin, direction, alive, throughput, radiance, pdf, delta, forward = outputs
    for tile in outputs:
        cx.issue('fill', tile, tile, 0.)
    work = _math.PathWork(cx)
    ok = _flag(work, valid)
    one = work.const(ok, 1.)
    sample = work.keep(cx.temp(1, 2))
    for axis in range(2):
        if jitter:
            cx.issue('add', sample.cols(axis), pixel.cols(axis), work.op('offset', u.cols(axis), -0.5))
        else:
            cx.issue('copy', sample.cols(axis), pixel.cols(axis))
    index = pixel.cols(2)
    for number, lens in enumerate(optics):
        step = _math.PathWork(cx)
        chosen = step.all(ok, step.op('ge', index, number - 0.5), step.op('le', index, number + 0.5))
        position = [positions.rows(number, 1).cols(axis) for axis in range(3)]
        matrix = rotations.rows(number, 1)
        exists, (_, world) = _rays(step, lens, (lens.width, lens.height), sample, position, matrix)
        lane = step.op('mul', chosen, exists)
        _choose(cx, origin, position, lane)
        _choose(cx, direction, world, lane)
        _choose(cx, forward, [step.op('neg', matrix.cols(3 * axis + 2)) for axis in range(3)], lane)
        cx.issue('copy_if', alive, one, lane)
        step.finish()
    for axis in range(3):
        cx.issue('copy', throughput.cols(axis), alive)
    cx.issue('copy', delta, alive)
    work.finish()


# Intersection


def emit_intersect(cx, scene):
    """Emit the fused nearest-hit search of ``INTERSECT`` over the fields of ``cx``, one ray per lane.

    Reads the tables ``prim_xpos (P, 3)``, ``prim_xmat (P, 9)``, ``mesh_xpos (M, 3)``, ``mesh_xmat (M, 9)`` (see
    the module docstring) and ``origin``, ``direction (1, 3)``, ``t_max``, ``valid (1, 1)``; writes ``t``,
    ``geomid``, ``normal``, ``shading``, ``uv``, ``tangent (1, 4)`` and, when ``cx.fields`` has it,
    ``face (1, 1)``. The tangent's column 3 is the texture handedness: the winning face's ``w`` on mesh hits, +1
    on primitive hits. Misses and invalid lanes get ``t = MISS``, ``geomid = -1``, ``face = -1`` and zero vectors
    (the tangent's column 3 included). ``cx`` should be a
    ``pathtrace_primitive_hit.kernel._Context`` and the ops need this module's ``execute_ops``. Raises ValueError
    for more than ``RESIDENT_TILES`` instance tiles or fields of the wrong shape. The fields of ``cx`` are the
    same after the call; every intermediate is released.
    """
    _resident_tiles(scene)
    saved = dict(cx.fields)
    tiles = _fields(cx, 'intersect', _tables('intersect', scene))
    face = cx.fields.get('face')
    if face is not None and (not isinstance(face, conv.Tile) or face.shape != (1, 1)):
        raise ValueError('pathtrace_wavefront: cx.fields["face"] must be a tile of shape (1, 1)')
    try:
        _emit_intersect(cx, scene, tiles, face)
    finally:
        cx.fields.clear()
        cx.fields.update(saved)


def _emit_intersect(cx, scene, tiles, face):
    prim_xpos, prim_xmat, mesh_xpos, mesh_xmat, origin, direction, t_max, valid = tiles[:8]
    t, geomid, normal, shading, uv, tangent = tiles[8:]
    keep = _math.PathWork(cx)
    ok = _flag(keep, valid)
    point = keep.keep(cx.temp(1, 3))
    vector = keep.keep(cx.temp(1, 3))
    _store(cx, point, origin, ok, 0.)
    _store(cx, vector, direction, ok, 0.)
    limit = keep.select(ok, keep.minimum(t_max, MISS), 0.)
    # Primitives write t, geomid, normal and uv directly.
    cx.fields.update({'geom_xpos': prim_xpos, 'geom_xmat': prim_xmat, 'ray_pnt': point, 'ray_vec': vector,
                      't_max': limit, 't': t, 'geomid': geomid, 'normal': normal, 'uv': uv})
    _primitive_hit.emit(cx, scene)
    cx.issue('copy', shading, normal)
    raw = keep.keep(cx.temp(1, 3))  # world tangent before it is made perpendicular to the shading normal
    cx.issue('fill', raw, raw, 0.)
    sign = keep.keep(cx.temp(1, 1))  # texture handedness of the hit: +1 unless a mirrored mesh face wins
    cx.issue('fill', sign, sign, 1.)
    _plane_tangents(cx, scene, prim_xmat, geomid, raw)
    if face is not None:
        cx.issue('fill', face, face, -1.)
    if len(scene.tile_instance):
        _sweep(cx, scene, keep, (point, vector, limit), (mesh_xpos, mesh_xmat),
               (t, geomid, normal, shading, uv, raw, sign, face))
    step = _math.PathWork(cx)
    along, _ = _math.emit_tangent_frame(step, _columns(shading), _columns(raw))
    for axis, part in enumerate(along):
        cx.issue('copy', tangent.cols(axis), part)
    found = step.op('ge', geomid, 0.)
    cx.issue('copy', tangent.cols(3), step.select(found, sign, 0.))
    step.finish()
    keep.finish()


def _plane_tangents(cx, scene, prim_xmat, geomid, raw):
    """Write the x axis of the plane each lane hit (column 0 of its pose, from the primitive table) into ``raw``."""
    row = 0
    for kind, ids in scene.primitives:
        for geom in ids:
            if GeomType(int(kind)) == GeomType.PLANE:
                work = _math.PathWork(cx)
                chosen = work.all(work.op('ge', geomid, float(geom) - 0.5), work.op('le', geomid, float(geom) + 0.5))
                matrix = prim_xmat.rows(row, 1)
                _choose(cx, raw, [matrix.cols(3 * axis) for axis in range(3)], chosen)
                work.finish()
            row += 1


def _tile_coef(scene, table):
    """The ``(10, 5 * tile)`` coefficient table ``table`` with zero columns in its padding slots."""
    faces = np.asarray(scene.tile_face)[table]
    real = np.repeat(faces >= 0, 5)[None, :]
    return np.where(real, np.asarray(scene.tile_coef)[table], 0.).astype(np.float32)


def _face_table(scene, table):
    """The ``(tile, 23)`` face attributes of the slots of tile table ``table``, in the mesh frame.

    Columns: unit face normal ``normalize(cross(v1 - v0, v2 - v0))`` (0 when degenerate), the three corner normals,
    the three corner texture coordinates, the face tangent (three columns), its texture handedness ``w`` (+1 or -1;
    a ``face_tangent`` table of width 3 reads as +1) and the global face index; padding slots hold zeros and face
    -1. Computed in float64, stored as float32.
    """
    faces = np.asarray(scene.tile_face)[table].astype(np.int64)
    real = faces >= 0
    index = np.where(real, faces, 0)
    corners = np.asarray(scene.corner_vertex, np.float64)[index]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis=-1, keepdims=True)
    geometric = np.where(length > 0, cross / np.where(length > 0, length, 1.), 0.)
    normals = np.asarray(scene.corner_normal, np.float64)[index].reshape(-1, 9)
    coords = np.asarray(scene.corner_uv, np.float64)[index].reshape(-1, 6)
    along = getattr(scene, 'face_tangent', None)
    along = (np.zeros((len(index), 3)) if along is None or not np.size(along)
             else np.asarray(along, np.float64)[index])
    handedness = np.where(along[:, 3] < 0, -1., 1.) if along.shape[1] > 3 else np.ones(len(index))
    values = np.concatenate((geometric, normals, coords, along[:, :3], handedness[:, None],
                             faces[:, None].astype(np.float64)), axis=1)
    values[~real] = 0.
    values[~real, _INDEX] = -1.
    return values.astype(np.float32)


def _gather_face(work, onehot, values):
    """The ``(1, width)`` row of ``values (rows, width)`` that the lane's ``(1, rows)`` one-hot selects."""
    cx = work.cx
    rows, width = values.shape
    if rows > LANES:
        raise ValueError(f'pathtrace_wavefront: a tile of {rows} faces does not fit in {LANES} partitions')
    table = work.keep(cx.temp(1, width))
    cx.ops.append(('table', table.slot, rows, np.ascontiguousarray(values, np.float32)))
    cx.instructions['DMA'] += 1
    scratch = work.keep(cx.temp(1, LANES))
    out = work.keep(cx.temp(1, width))
    cx.ops.append((_FACE, out.slot, (onehot.slot, scratch.slot, rows), table.slot))
    cx.instructions['Tensor'] += 2 * cx.G
    cx.instructions['Vector'] += 2 * cx.G
    return out


def _sweep(cx, scene, keep, ray, poses, best):
    """Test every instance tile of the scene against every lane, keeping the nearest triangle (module docstring).

    ``ray = (point, vector, limit)``, ``poses = (mesh_xpos, mesh_xmat)``, ``best = (t, geomid, normal, shading, uv,
    raw tangent, sign, face or None)``: the primitive result, overwritten on lanes whose nearest hit is a triangle
    (``sign (1, 1)`` takes the winning face's texture handedness there).
    """
    point, vector, limit = ray
    mesh_xpos, mesh_xmat = poses
    t, geomid, normal, shading, uv, raw, sign, face = best
    nmg, ninst = len(scene.mesh_geoms), len(scene.tile_instance)
    tile = np.asarray(scene.tile_coef).shape[2] // 5
    instance = np.asarray(scene.tile_instance).astype(np.int64)
    table_of = np.asarray(scene.tile_table).astype(np.int64)
    mesh_geoms = np.asarray(scene.mesh_geoms).astype(np.int64)
    mesh_box = keep.keep(cx.temp(6, nmg))
    _constant(cx, mesh_box, _mesh_bounds._boxes(scene.mesh_aabb, nmg))
    slots = keep.keep(cx.temp(1, tile))
    cx.ops.append(('iota', slots.slot, tile, None))
    cx.instructions['GpSimd'] += 1
    attributes = keep.keep(cx.temp(1, _FACE_WIDTH))
    edges = keep.keep(cx.temp(1, 3))
    meshy = keep.keep(cx.temp(1, 1))
    for value in (attributes, edges, meshy):
        cx.issue('fill', value, value, 0.)
    one = keep.const(meshy, 1.)
    coefficients, faces = {}, {}
    for first in range(0, ninst, _TILE_CHUNK):
        stop = min(first + _TILE_CHUNK, ninst)
        count = stop - first
        chunk = _math.PathWork(cx)
        bound = chunk.minimum(limit, t)
        local_pnt, local_vec = chunk.keep(cx.temp(3, nmg)), chunk.keep(cx.temp(3, nmg))
        tile_mask, tile_entry = chunk.keep(cx.temp(1, count)), chunk.keep(cx.temp(1, count))
        tile_box = chunk.keep(cx.temp(6, count))
        _constant(cx, tile_box, _mesh_bounds._boxes(np.asarray(scene.tile_aabb)[first:stop], count))
        cx.fields.update({'geom_xpos': mesh_xpos, 'geom_xmat': mesh_xmat, 'ray_pnt': point, 'ray_vec': vector,
                          't_max': bound, 'local_pnt': local_pnt, 'local_vec': local_vec, 'tile_mask': tile_mask,
                          'tile_entry': tile_entry, 'mesh_box': mesh_box, 'tile_box': tile_box})
        _mesh_bounds.emit(cx, scene, (first, stop))
        rays = {}
        for column in sorted(set(instance[first:stop].tolist())):
            local = (chunk.keep(cx.temp(1, 3)), chunk.keep(cx.temp(1, 3)))
            for source, target in zip((local_pnt, local_vec), local, strict=True):
                for axis in range(3):
                    cx.issue('copy', target.cols(axis), source.rows(axis, 1).cols(column))
            rays[column] = local
        for index in range(first, stop):
            table = int(table_of[index])
            if table not in coefficients:
                coefficients[table] = _tile_coef(scene, table)
                faces[table] = _face_table(scene, table)
            _test_tile(cx, rays[int(instance[index])], tile_mask.cols(index - first), limit,
                       (coefficients[table], faces[table], tile, int(mesh_geoms[instance[index]])),
                       (slots, one), (t, geomid, meshy, attributes, edges))
        chunk.finish()
    _finish_meshes(cx, mesh_geoms, mesh_xmat, (attributes, edges, meshy),
                   (geomid, normal, shading, uv, raw, sign, face))


def _test_tile(cx, local, mask, limit, constants, shared, best):
    """Test one instance tile: the nearest face of the tile under the lane limit replaces the best hit."""
    pnt, vec = local
    coef, values, tile, geom = constants
    slots, one = shared
    t, geomid, meshy, attributes, edges = best
    work = _math.PathWork(cx)
    reach = work.select(mask, work.minimum(limit, t), 0.)
    table = _triangle_hit.emit_table(cx, coef)
    result = work.keep(_triangle_hit.emit(cx, pnt, vec, reach, tile, source=table.slot))
    cx.release(table)
    distance = result.cols(0)
    choose = work.op('lt', distance, MISS)
    cx.issue('copy_if', t, distance, choose)
    cx.issue('copy_if', geomid, work.const(choose, float(geom)), choose)
    cx.issue('copy_if', meshy, one, choose)
    onehot = work.keep(cx.temp(1, tile))
    cx.ops.append(('onehot', onehot.slot, slots.slot, result.cols(1).ref()))
    cx.instructions['Vector'] += cx.G
    row = _gather_face(work, onehot, values)
    wide = _spread(work, choose, _FACE_WIDTH)
    cx.issue('copy_if', attributes, row, wide)
    cx.issue('copy_if', edges, result.cols(2, 3), wide.cols(0, 3))
    work.finish()


def _finish_meshes(cx, mesh_geoms, mesh_xmat, kept, best):
    """Interpolate the winning face's attributes and turn them to world space on lanes whose hit is a triangle.

    The face's texture handedness is copied into ``sign`` there unchanged (mesh poses are rotations).
    """
    attributes, edges, meshy = kept
    geomid, normal, shading, uv, raw, sign, face = best
    work = _math.PathWork(cx)
    rotation = work.keep(cx.temp(1, 9))
    cx.issue('fill', rotation, rotation, 0.)
    for row, geom in enumerate(mesh_geoms):
        chosen = work.all(work.op('ge', geomid, float(geom) - 0.5), work.op('le', geomid, float(geom) + 0.5))
        _choose(cx, rotation, _columns(mesh_xmat.rows(row, 1)), chosen)
    e01, e12, e20 = _columns(edges)
    total = work.op('add', work.op('add', e01, e12), e20)
    nonzero = _not(work, work.op('le', work.op('abs', total), 0.))
    safe = work.select(nonzero, total, 1.)
    b1 = work.select(nonzero, work.div(e20, safe), 0.)
    b2 = work.select(nonzero, work.div(e01, safe), 0.)
    b0 = work.op('offset', work.op('neg', work.op('add', b1, b2)), 1.)
    attr = _columns(attributes)

    def blend(start, width):
        return tuple(work.op('add', work.op('add', work.op('mul', b0, attr[start + axis]),
                                            work.op('mul', b1, attr[start + width + axis])),
                             work.op('mul', b2, attr[start + 2 * width + axis])) for axis in range(width))

    smooth = _rotate(work, rotation, _math.emit_normalize(work, blend(_NORMALS, 3)))
    geometric = _rotate(work, rotation, attr[_GEOMETRIC:_GEOMETRIC + 3])
    coords = blend(_UVS, 2)
    along = _rotate(work, rotation, attr[_TANGENT:_TANGENT + 3])
    flat = work.op('le', _math.emit_dot(work, geometric, geometric), 0.)
    geometric = tuple(work.select(flat, a, b) for a, b in zip(smooth, geometric, strict=True))
    bare = work.op('le', _math.emit_dot(work, smooth, smooth), 0.)
    smooth = tuple(work.select(bare, a, b) for a, b in zip(geometric, smooth, strict=True))
    flip = work.op('lt', _math.emit_dot(work, smooth, geometric), 0.)
    smooth = tuple(work.select(flip, work.op('neg', part), part) for part in smooth)
    mesh = _flag(work, meshy)
    _choose(cx, normal, geometric, mesh)
    _choose(cx, shading, smooth, mesh)
    _choose(cx, uv, coords, mesh)
    _choose(cx, raw, along, mesh)
    cx.issue('copy_if', sign, attr[_HANDEDNESS], mesh)
    if face is not None:
        cx.issue('copy_if', face, attr[_INDEX], mesh)
    work.finish()


# Elementwise stages


def emit_hit(cx):
    """Emit ``HIT`` over the fields of ``cx``: ``found = alive & geomid >= 0``, ``position = origin + t direction``
    where found, ``wo = -direction`` where alive, ``depth = t dot(direction, forward)`` where found (-1 elsewhere);
    zeros elsewhere."""
    origin, direction, t, geomid, alive, forward, position, found, wo, depth = _fields(cx, 'hit')
    work = _math.PathWork(cx)
    live = _flag(work, alive)
    hit = work.op('mul', live, work.op('ge', geomid, 0.))
    distance = work.select(hit, t, 0.)
    cx.issue('copy', found, hit)
    points = [work.at(part, step, distance) for part, step in zip(_columns(origin), _columns(direction), strict=False)]
    _store(cx, position, points, hit, 0.)
    _store(cx, wo, [work.op('neg', part) for part in _columns(direction)], live, 0.)
    axial = work.op('mul', distance, _math.emit_dot(work, _columns(direction), _columns(forward)))
    _store(cx, depth, (axial,), hit, -1.)
    work.finish()


def emit_shadow(cx):
    """Emit ``SHADOW`` over the fields of ``cx``: ``shadow = found & castshadow & pdf > 0`` as 0/1."""
    found, castshadow, pdf, shadow = _fields(cx, 'shadow')
    work = _math.PathWork(cx)
    positive = work.op('greater', pdf, work.const(pdf, 0.))
    cx.issue('copy', shadow, work.all(_flag(work, found), _flag(work, castshadow), positive))
    work.finish()


def emit_visible(cx):
    """Emit ``VISIBLE`` over the fields of ``cx``: ``unoccluded = !castshadow | t >= distance`` as 0/1."""
    t, distance, castshadow, unoccluded = _fields(cx, 'visible')
    work = _math.PathWork(cx)
    reached = work.alu('gte', t, distance)
    cx.issue('copy', unoccluded, work.maximum(_not(work, _flag(work, castshadow)), reached))
    work.finish()


def emit_cutout(cx, epsilon):
    """Emit ``CUTOUT`` over the fields of ``cx`` with the step ``t + epsilon`` past the cut surface (a number):
    cut lanes move their origin, lower ``t_max`` and add to ``travelled``; other lanes copy their inputs."""
    epsilon = _reference._epsilon(epsilon)
    origin, direction, t, t_max, travelled, cut, origin_out, t_max_out, travelled_out = _fields(cx, 'cutout')
    work = _math.PathWork(cx)
    chosen = _flag(work, cut)
    step = work.op('offset', work.select(chosen, t, 0.), epsilon)
    moved = [work.at(part, along, step) for part, along in zip(_columns(origin), _columns(direction), strict=False)]
    _store(cx, origin_out, moved, chosen, origin)
    _store(cx, t_max_out, (work.op('sub', t_max, step),), chosen, t_max)
    _store(cx, travelled_out, (work.op('add', travelled, step),), chosen, travelled)
    work.finish()


def emit_merge(cx):
    """Emit ``MERGE`` over the fields of ``cx``: cut lanes take the new hit with ``t = travelled + t_new``
    (``MISS`` stays ``MISS``); other lanes copy the old hit."""
    tiles = _fields(cx, 'merge')
    cut, t, geomid, normal, shading, uv, tangent, travelled, t_new = tiles[:9]
    geomid_new, normal_new, shading_new, uv_new, tangent_new = tiles[9:14]
    t_out, geomid_out, normal_out, shading_out, uv_out, tangent_out = tiles[14:]
    work = _math.PathWork(cx)
    chosen = _flag(work, cut)
    found = work.op('lt', t_new, MISS)
    moved = work.op('add', travelled, work.select(found, t_new, 0.))
    merged = work.select(found, moved, MISS)
    _store(cx, t_out, (merged,), chosen, t)
    for target, new, old in ((geomid_out, geomid_new, geomid), (normal_out, normal_new, normal),
                             (shading_out, shading_new, shading), (uv_out, uv_new, uv),
                             (tangent_out, tangent_new, tangent)):
        _store(cx, target, new, chosen, old)
    work.finish()


_EMITTERS = {'hit': emit_hit, 'shadow': emit_shadow, 'visible': emit_visible, 'merge': emit_merge}


# Host tables and launches


def pose_tables(scene, geom_xpos, geom_xmat):
    """The per-environment pose tables of the intersection kernel, ``{port: (nenv, rows, cols)}``.

    ``prim_xpos (nenv, P, 3)``, ``prim_xmat (nenv, P, 9)`` hold the visible primitives in ``Scene.primitives``
    order and ``mesh_xpos (nenv, M, 3)``, ``mesh_xmat (nenv, M, 9)`` the geoms of ``Scene.mesh_geoms``; ``P`` and
    ``M`` are at least 1 (zero rows when the scene has none). ``geom_xpos (nenv, ngeom, 3)``, ``geom_xmat (nenv,
    ngeom, 3, 3)`` or ``(nenv, ngeom, 9)``; the result keeps their dtype. Lay them out with ``Lanes.tables(table,
    lanes=1)``. Host only.
    """
    geom_xpos, geom_xmat = np.asarray(geom_xpos), np.asarray(geom_xmat)
    ngeom = len(scene.geom_type)
    if geom_xpos.ndim != 3 or geom_xpos.shape[1:] != (ngeom, 3):
        raise ValueError(f'pathtrace_wavefront: geom_xpos must have shape (nenv, {ngeom}, 3), got {geom_xpos.shape}')
    nenv = geom_xpos.shape[0]
    if geom_xmat.shape not in ((nenv, ngeom, 3, 3), (nenv, ngeom, 9)):
        raise ValueError(f'pathtrace_wavefront: geom_xmat must have shape ({nenv}, {ngeom}, 3, 3), '
                         f'got {geom_xmat.shape}')
    geom_xmat = geom_xmat.reshape(nenv, ngeom, 9)
    dtype = np.result_type(geom_xpos, geom_xmat)
    primitives = np.asarray([int(geom) for _, ids in scene.primitives for geom in ids], np.int64)
    meshes = np.asarray(scene.mesh_geoms, np.int64)

    def pick(rows, source, width):
        table = np.zeros((nenv, max(len(rows), 1), width), dtype)
        table[:, :len(rows)] = source[:, rows]
        return table

    return {'prim_xpos': pick(primitives, geom_xpos, 3), 'prim_xmat': pick(primitives, geom_xmat, 9),
            'mesh_xpos': pick(meshes, geom_xpos, 3), 'mesh_xmat': pick(meshes, geom_xmat, 9)}


def _fit(builder, tiles):
    """The kernel for the smallest power of two ``G >= tiles`` (at most ``_LARGEST_G``), halved until it fits."""
    G = 1
    while G < tiles and G < _LARGEST_G:
        G *= 2
    while True:
        try:
            return builder(G)
        except conv.CapacityError:
            if G == 1:
                raise
            G //= 2


def _float32(function, **arrays):
    for name, array in arrays.items():
        if np.asarray(array).dtype != np.float32:
            raise TypeError(f'pathtrace_wavefront.{function}: the kernel takes float32 only; {name} is '
                            f'{np.asarray(array).dtype}')


def _launch(builder, shape, lanes_values, tables=None):
    """Pack, launch and unpack one kernel over a ``(nenv, count)`` batch; returns ``{output: (nenv, count, w)}``.

    ``lanes_values`` maps every per-lane input port to a ``(nenv, count)`` or ``(nenv, count, w)`` array,
    ``tables`` every table port to a ``(nenv, rows, cols)`` array. Every launch goes through
    ``Kernel.simulate_batch``.
    """
    tables = tables or {}
    nenv, count = shape
    kernel = _fit(builder, nenv * -(-count // LANES))
    lanes = Lanes(nenv, count, kernel.G)
    names = kernel.output_names
    if not lanes.batches:
        return {name: np.zeros((nenv, count, _WIDTHS[name]), np.float32) for name in names}
    arguments = [lanes.tables(tables[port], 1) if port in tables else lanes.pack(lanes_values[port])
                 for port in kernel.input_names]
    parts = {name: [] for name in names}
    for batch in range(lanes.batches):
        values = kernel.simulate_batch(*(argument[batch] for argument in arguments))
        if not isinstance(values, (tuple, list)):
            values = (values,)
        for name, value in zip(names, values, strict=True):
            parts[name].append(np.asarray(value, np.float32).reshape(LANES, kernel.G, 1, -1))
    return {name: lanes.unpack(np.stack(parts[name]), _WIDTHS[name]) for name in names}


def _as_float(flags):
    return np.asarray(flags, np.float32)


# Device entries


def camera(scene, pixel, valid, u, cam_xpos, cam_xmat, *, lenses=None, jitter=None):
    """Camera rays and the start of the path state with the kernel; same arguments, checks and result as
    ``reference.camera``. ``u``, ``cam_xpos``, ``cam_xmat`` and a float ``pixel`` must be float32 (TypeError
    otherwise). Packed with ``Lanes``, one launch per batch through ``simulate_batch``; lanes that are not alive
    are zeroed on the host. Returns float32 arrays and bool flags.
    """
    m, lenses, jitter = _reference._camera_setup(scene, lenses, jitter)
    pixel, valid, u, cam_xpos, cam_xmat = _reference._camera_inputs(m, pixel, valid, u, cam_xpos, cam_xmat)
    _float32('camera', u=u, cam_xpos=cam_xpos, cam_xmat=cam_xmat)
    if pixel.dtype.kind == 'f':
        _float32('camera', pixel=pixel)
    nenv, nray = valid.shape
    ncam = cam_xpos.shape[1]
    data = {'pixel': np.where(valid[..., None], pixel, 0).astype(np.float32), 'valid': _as_float(valid), 'u': u}
    tables = {'cam_xpos': cam_xpos, 'cam_xmat': cam_xmat.reshape(nenv, ncam, 9)}
    out = _launch(lambda G: build('camera', m, G, lenses=lenses, jitter=jitter), (nenv, nray), data, tables)
    alive = valid & (out['alive'][..., 0] > 0.5)
    lanes = alive[..., None]
    zero = np.float32(0)
    return {
        'origin': np.where(lanes, out['origin'], zero),
        'direction': np.where(lanes, out['direction'], zero),
        'alive': alive,
        'throughput': np.where(lanes, out['throughput'], zero),
        'radiance': np.where(lanes, out['radiance'], zero),
        'pdf': np.where(alive, out['pdf'][..., 0], zero),
        'delta': alive & (out['delta'][..., 0] > 0.5),
        'forward': np.where(lanes, out['forward'], zero),
    }


def intersect(scene, geom_xpos, geom_xmat, ray_pnt, ray_vec, t_max, valid):
    """The nearest hit of every ray with the fused intersection kernel, as a float32 ``Hit``.

    Same arguments, rules and result as ``reference.intersect`` (``face`` comes from the kernel's ``face``
    port). ``geom_xpos``, ``geom_xmat``, ``ray_pnt`` and ``ray_vec`` must be float32 (TypeError otherwise);
    ``t_max`` is cast to float32 and clipped to ``MISS``. Raises ValueError for scenes with more than
    ``RESIDENT_TILES`` instance tiles. Packed with ``Lanes`` and ``pose_tables``, one launch per batch through
    ``simulate_batch``; misses and invalid lanes are set on the host.
    """
    _float32('intersect', geom_xpos=geom_xpos, geom_xmat=geom_xmat, ray_pnt=ray_pnt, ray_vec=ray_vec)
    scene = _scene(scene)
    _resident_tiles(scene)
    ray_pnt, ray_vec, t_max, valid, _ = _ray_inputs(ray_pnt, ray_vec, t_max, valid)
    nenv, nray = valid.shape
    tables = pose_tables(scene, geom_xpos, geom_xmat)
    lanes = valid[..., None]
    zero = np.float32(0)
    data = {'origin': np.where(lanes, ray_pnt, zero), 'direction': np.where(lanes, ray_vec, zero),
            't_max': np.where(valid, t_max, zero), 'valid': _as_float(valid)}
    out = _launch(lambda G: build('intersect', scene, G), (nenv, nray), data, tables)
    geomid = np.rint(out['geomid'][..., 0]).astype(np.int32)
    found = valid & (geomid >= 0)
    face = np.rint(out['face'][..., 0]).astype(np.int32)
    vectors = found[..., None]
    return Hit(
        t=np.where(found, out['t'][..., 0], np.float32(MISS)).astype(np.float32),
        geomid=np.where(found, geomid, -1).astype(np.int32),
        normal=np.where(vectors, out['normal'], zero),
        shading=np.where(vectors, out['shading'], zero),
        uv=np.where(vectors, out['uv'], zero),
        face=np.where(found, face, -1).astype(np.int32),
        tangent=np.where(vectors, out['tangent'], zero),
    )


def hit(origin, direction, t, geomid, alive, forward):
    """Position, found flag, outgoing direction and depth with the kernel; same arguments, checks and result as
    ``reference.hit``. Float inputs must be float32. Returns float32 arrays and a bool ``found``."""
    shape = _reference._lanes('origin', origin)
    origin = _reference._float('origin', origin, (*shape, 3))
    direction = _reference._float('direction', direction, (*shape, 3))
    t = _reference._float('t', t, shape)
    geomid = _reference._ids('geomid', geomid, shape)
    alive = _reference._flag('alive', alive, shape)
    forward = _reference._float('forward', forward, (*shape, 3))
    _float32('hit', origin=origin, direction=direction, t=t, forward=forward)
    data = {'origin': origin, 'direction': direction, 't': t, 'geomid': geomid.astype(np.float32),
            'alive': _as_float(alive), 'forward': forward}
    out = _launch(lambda G: build('hit', None, G), shape, data)
    found = alive & (geomid >= 0)
    return {'position': np.where(found[..., None], out['position'], np.float32(0)),
            'found': found,
            'wo': np.where(alive[..., None], out['wo'], np.float32(0)),
            'depth': np.where(found, out['depth'][..., 0], np.float32(-1))}


def shadow(found, castshadow, pdf):
    """Which lanes trace a shadow ray, with the kernel; same arguments, checks and result as ``reference.shadow``.
    ``pdf`` must be float32."""
    shape = _reference._lanes('found', found)
    found = _reference._flag('found', found, shape)
    castshadow = _reference._flag('castshadow', castshadow, shape)
    pdf = _reference._float('pdf', pdf, shape)
    _float32('shadow', pdf=pdf)
    data = {'found': _as_float(found), 'castshadow': _as_float(castshadow), 'pdf': pdf}
    return _launch(lambda G: build('shadow', None, G), shape, data)['shadow'][..., 0] > 0.5


def visible(t, distance, castshadow):
    """Which shadow rays reach their light, with the kernel; same arguments, checks and result as
    ``reference.visible``. ``t`` and ``distance`` must be float32."""
    shape = _reference._lanes('t', t)
    t = _reference._float('t', t, shape)
    distance = _reference._float('distance', distance, shape)
    castshadow = _reference._flag('castshadow', castshadow, shape)
    _float32('visible', t=t, distance=distance)
    data = {'t': t, 'distance': distance, 'castshadow': _as_float(castshadow)}
    return _launch(lambda G: build('visible', None, G), shape, data)['unoccluded'][..., 0] > 0.5


def cutout_step(origin, direction, t, t_max, travelled, cut, *, epsilon):
    """Move cut lanes past their hit, with the kernel; same arguments, checks and result as
    ``reference.cutout_step``. Float inputs must be float32; lanes that are not cut are copied on the host."""
    shape = _reference._lanes('origin', origin)
    origin = _reference._float('origin', origin, (*shape, 3))
    direction = _reference._float('direction', direction, (*shape, 3))
    t = _reference._float('t', t, shape)
    t_max = _reference._float('t_max', t_max, shape)
    travelled = _reference._float('travelled', travelled, shape)
    cut = _reference._flag('cut', cut, shape)
    epsilon = _reference._epsilon(epsilon)
    _float32('cutout_step', origin=origin, direction=direction, t=t, t_max=t_max, travelled=travelled)
    data = {'origin': origin, 'direction': direction, 't': np.where(cut, t, np.float32(0)), 't_max': t_max,
            'travelled': travelled, 'cut': _as_float(cut)}
    out = _launch(lambda G: build('cutout', None, G, epsilon=epsilon), shape, data)
    return {'origin_out': np.where(cut[..., None], out['origin_out'], origin),
            't_max_out': np.where(cut, out['t_max_out'][..., 0], t_max),
            'travelled_out': np.where(cut, out['travelled_out'][..., 0], travelled)}


def merge(cut, t, geomid, normal, shading, uv, tangent, travelled, t_new, geomid_new, normal_new, shading_new,
          uv_new, tangent_new):
    """Merge re-traced hits into cut lanes, with the kernel; same arguments, checks and result as
    ``reference.merge``. Float inputs must be float32. Returns float32 arrays and int32 geom ids."""
    shape = _reference._lanes('t', t)
    data = {'cut': _as_float(_reference._flag('cut', cut, shape))}
    for name, value, width in (('t', t, 0), ('normal', normal, 3), ('shading', shading, 3), ('uv', uv, 2),
                               ('tangent', tangent, 4), ('travelled', travelled, 0), ('t_new', t_new, 0),
                               ('normal_new', normal_new, 3), ('shading_new', shading_new, 3),
                               ('uv_new', uv_new, 2), ('tangent_new', tangent_new, 4)):
        data[name] = _reference._float(name, value, (*shape, width) if width else shape)
    _float32('merge', **data)
    for name, value in (('geomid', geomid), ('geomid_new', geomid_new)):
        data[name] = _reference._ids(name, value, shape).astype(np.float32)
    out = _launch(lambda G: build('merge', None, G), shape, data)
    result = {name: out[name] if _WIDTHS[name] > 1 else out[name][..., 0] for name in MERGE.writes}
    result['geomid_out'] = np.rint(result['geomid_out']).astype(np.int32)
    return result
