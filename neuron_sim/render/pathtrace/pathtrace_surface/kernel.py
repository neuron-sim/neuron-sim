"""The surface stage of the path tracer as NKI kernels (devices "simulator" and "trainium").

The kernels compute the formulas of the reference role (see ``reference.py``) in float32, one ray per lane.

Per-geom constants. The rows a lane needs from its geom (the material, emission, light index and normal scale for
``surface``; the alpha, the cutoff and the cutout flag for ``cutout``; texture repeat and plane stretch for the
texture coordinates; and per texture slot in use a presence flag, the image width, height and its offset in the
packed texture table) form a compile-time table with one column per visible geom. The kernel gathers the lane's
column with a one-hot: for every chunk of 64 visible geoms a ``(1, 64)`` one-hot row compares the lane's geom id
with the geom ids of the chunk, and each block of 16 constant rows is multiplied by it and summed over the
columns. The constant blocks are copied from the kernel's constants into every group (op ``'surface_const'``).
A lane whose geom id is -1, or names a geom that is not visible, gathers zeros: no hit.

Textures. ``textures(scene)`` packs the scene's ``(H, W, 3)`` images into one float32 row. It is a kernel input
``(128, G, 1, size)``: the host copies the row into every lane. A lane computes the texel address of each slot in
use (nearest texel, clamp to edge, as ``texture.texture_sample``) and one ``nisa.nc_n_gather`` per group reads all
slots at once from the lane's own copy (op ``'surface_lookup'``, the ``'lookup'`` pattern of
``texture.texture_sample``). A table that does not fit in SBUF raises ``conv.CapacityError`` naming the texture
bytes.

Kernel ports, in order: ``geomid (1, 1)`` (the geom id as a float, -1 for none), ``uv (1, 2)``, ``normal (1, 3)``,
``shading (1, 3)``, ``tangent (1, 4)`` (the unit tangent, then the texture handedness ``w``), ``wo (1, 3)``,
``textures (1, size)`` for ``surface`` (``geomid``, ``uv``, ``textures`` for ``cutout``); outputs in
``BINDING.writes`` order (``CUTOUT.writes`` for ``cutout``): ``material (1, 9)``, ``emitted (1, 3)``, ``light
(1, 1)`` (as a float, -1 for none), ``shading_out (1, 3)``, ``albedo (1, 3)``; ``cut (1, 1)`` as 0/1. Lanes whose
inputs are all zero give finite outputs.

Ops. Besides the ops of ``pathtrace_math.kernel.execute_ops`` the emitters append ``'surface_const'`` and
``'surface_lookup'``, which this module's ``execute_ops`` runs, so a kernel that calls ``emit`` or ``emit_cutout``
must use it as its executor.

What runs where: the formulas run in the kernel, in the NKI simulator for "simulator" or on a NeuronCore for
"trainium". The standalone entries ``surface`` and ``cutout`` pack one ray per lane, 128 by ``G`` lanes per launch,
and launch through ``Kernel.simulate_batch``; the host checks the arguments, packs the lanes and zeros the lanes
that are not valid. Inputs must be float32.
"""

from types import SimpleNamespace
from typing import NamedTuple

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

from neuron_sim.render.pathtrace.pathtrace_math import kernel as _math
from neuron_sim.render.pathtrace.pathtrace_scene.static import MATERIAL
from neuron_sim.render.pathtrace.pathtrace_surface import reference as _reference
from neuron_sim.render.pathtrace.pathtrace_surface.static import BINDING, CUTOUT, Surface
from neuron_sim.runtime import conv
from neuron_sim.types import GeomType

_LANES = 128
_LARGEST_G = 8
_CHUNK = 64        # visible geoms per one-hot
_BLOCK = 16        # constant rows gathered per pass
_LARGE = 3e38      # magnitudes above this (and NaN) count as not finite
_EXACT = 8388608.  # 2^23: float32 values of at least this magnitude have no fraction
_MATERIAL = len(MATERIAL)
_WIDTHS = {'geomid': 1, 'uv': 2, 'normal': 3, 'shading': 3, 'tangent': 4, 'wo': 3,
           'material': _MATERIAL, 'emitted': 3, 'light': 1, 'shading_out': 3, 'albedo': 3, 'cut': 1}
_KINDS = {'surface': BINDING, 'cutout': CUTOUT}
_PORTS = {'surface': (*BINDING.reads, 'textures'), 'cutout': (*CUTOUT.reads, 'textures')}
# Texture slots each kernel reads, and the ``Scene`` field of each slot.
_SLOTS = {'surface': ('base_color', 'emission', 'roughness', 'metallic', 'normal'), 'cutout': ('alpha',)}
_SLOT_FIELD = {'base_color': 'texture', 'emission': 'emission_texture', 'roughness': 'roughness_texture',
               'metallic': 'metallic_texture', 'normal': 'normal_texture', 'alpha': 'alpha_texture'}
_RED, _GREEN, _BLUE = 0, 1, 2


def build(scene, G=1):
    """The ``surface`` kernel of ``scene`` for ``G`` groups of 128 rays per launch, cached on the model.

    The per-geom constants and the texture layout are compile-time constants, so the kernel is kept per scene
    settings (``scene.key``) and ``G``. Raises ValueError for a ``G`` that is not a positive integer and
    ``conv.CapacityError`` naming the texture bytes when the textures do not fit in SBUF with ``G``.
    """
    _check_group(G)
    return scene.model.cache((__name__, 'surface', scene.key, G), lambda: _build(scene, 'surface', G))


def build_cutout(scene, G=1):
    """The ``cutout`` kernel of ``scene`` for ``G`` groups of 128 rays per launch, cached on the model.

    Raises as ``build``.
    """
    _check_group(G)
    return scene.model.cache((__name__, 'cutout', scene.key, G), lambda: _build(scene, 'cutout', G))


# Host tables


class _Table(NamedTuple):
    """The per-geom constants of one kernel kind.

    ids     (nvisible,) float32 geom ids of the visible geoms, ascending: the one-hot columns.
    values  (K, nvisible) float32 constant rows.
    rows    name -> (first row, row count) in ``values``; a texture slot's row is ``_slot_row(slot)``.
    slots   the texture slots in use, in ``_SLOTS`` order.
    size    float32 values in the packed texture row.
    """

    ids: np.ndarray
    values: np.ndarray
    rows: dict
    slots: tuple
    size: int


def _layout(scene):
    """``(width, height, offset)`` of every scene texture in the packed row, and the row's length."""
    layout, offset = [], 0
    for image in scene.textures:
        height, width = int(image.shape[0]), int(image.shape[1])
        layout.append((width, height, offset))
        offset += height * width * 3
    return np.asarray(layout, np.float64).reshape(-1, 3), offset


def _slot_row(slot):
    """The ``_Table.rows`` name of a texture slot's ``(present, width, height, offset)`` row."""
    return f'texture:{slot}'


def _capacity_error(texture_bytes, detail):
    return conv.CapacityError(f'pathtrace_surface: the textures take {texture_bytes} bytes per lane and group and '
                              f'do not fit in SBUF ({detail}); use smaller texture images or the reference device')


def _table(scene, kind):
    """The constant rows of ``kind`` for the visible geoms of ``scene``."""
    visible = np.flatnonzero(np.asarray(scene.visible, dtype=bool))
    names, parts = [], []

    def add(name, values):
        values = np.asarray(values, np.float64).reshape(visible.size, -1)
        names.append((name, values.shape[1]))
        parts.append(values.T)

    add('known', np.ones(visible.size))
    if kind == 'surface':
        add('material', np.asarray(scene.material)[visible])
        add('emission', np.asarray(scene.emission)[visible])
        add('light', np.asarray(scene.lights.geom_light)[visible] + 1)
        add('normal_scale', np.asarray(scene.normal_scale)[visible])
    else:
        add('alpha', np.asarray(scene.alpha)[visible])
        add('cutoff', np.asarray(scene.alpha_cutoff)[visible])
        add('cutout', np.asarray(scene.cutout, dtype=bool)[visible])
    layout, size = _layout(scene)
    slots = ()
    if scene.textures:
        slots = tuple(slot for slot in _SLOTS[kind]
                      if (np.asarray(getattr(scene, _SLOT_FIELD[slot]))[visible] >= 0).any())
    if slots:
        size_xy = np.asarray(scene.geom_size, np.float64)[visible, :2]
        plane = np.asarray(scene.geom_type)[visible] == GeomType.PLANE
        finite = (size_xy[:, 0] > 0) & (size_xy[:, 1] > 0)
        stretch = plane & finite & ~np.asarray(scene.texuniform, dtype=bool)[visible]
        half = np.where(stretch[:, None], size_xy, 1.)
        add('repeat', np.asarray(scene.texrepeat, np.float64)[visible])
        add('stretch', stretch)
        add('half', half)
        add('inverse', 1. / (2. * half))
        for slot in slots:
            texid = np.asarray(getattr(scene, _SLOT_FIELD[slot])).astype(np.int64)[visible]
            present = (texid >= 0) & (texid < len(scene.textures))
            entry = np.where(present[:, None], layout[np.where(present, texid, 0)], 0.)
            # Keyed apart from the value rows: 'emission' and 'alpha' name both a value row and a texture slot.
            add(_slot_row(slot), np.column_stack((present, entry)))
    rows, first = {}, 0
    for name, count in names:
        rows[name] = (first, count)
        first += count
    values = np.concatenate(parts, axis=0) if parts else np.zeros((0, visible.size))
    return _Table(visible.astype(np.float32), np.ascontiguousarray(values, np.float32), rows, slots, max(size, 1))


# Emission helpers


def _positive(work, value):
    """1 where ``value > 0``, else 0 (also 0 for NaN, as the reference's ``value > 0``)."""
    return work.op('gt', value, 0.)


def _mask(work, value):
    """A clean 0/1 mask from a gathered 0/1 value."""
    return work.op('ge', value, 0.5)


def _one_minus(work, value):
    return work.op('offset', work.op('neg', value), 1.)


def _columns(tile):
    return tuple(tile.cols(column) for column in range(tile.shape[1]))


def _constant(cx, tile, values):
    """Fill the whole-slot ``tile`` of every group with the constant ``values`` (its shape), by DMA."""
    cx.ops.append(('surface_const', tile.slot, None, np.ascontiguousarray(values, np.float32)))
    cx.instructions['DMA'] += cx.G


def _gather(work, geomid, table):
    """Per-lane constants of the lane's geom: ``{name: tuple of (1, 1) row views}``, zeros for no geom.

    ``geomid`` is the ``(1, 1)`` geom id tile. The gathered ``(K, 1)`` tile is kept by ``work``.
    """
    cx = work.cx
    count, nvisible = table.values.shape
    gathered = work.keep(cx.temp(max(count, 1), 1))
    if not nvisible:
        cx.issue('fill', gathered, gathered, 0.)
    for start in range(0, nvisible, _CHUNK):
        stop = min(start + _CHUNK, nvisible)
        width = stop - start
        ids = cx.temp(1, width)
        _constant(cx, ids, table.ids[None, start:stop])
        onehot = cx.temp(1, width)
        cx.ops.append(('onehot', onehot.slot, ids.slot, geomid.ref()))
        cx.instructions['Vector'] += cx.G
        cx.release(ids)
        for first in range(0, count, _BLOCK):
            rows = min(_BLOCK, count - first)
            block = cx.temp(rows, width)
            _constant(cx, block, table.values[first:first + rows, start:stop])
            cx.issue('mul_rows', block, block, onehot)
            target = gathered.rows(first, rows)
            if start == 0:
                cx.issue('sum_cols', target, block)
            else:
                part = cx.temp(rows, 1)
                cx.issue('sum_cols', part, block)
                cx.issue('add', target, target, part)
                cx.release(part)
            cx.release(block)
        cx.release(onehot)
    return {name: tuple(gathered.rows(first + index, 1) for index in range(rows))
            for name, (first, rows) in table.rows.items()}


def _floor(work, value):
    """``floor(value)`` of a tile whose magnitude fits in int32, as float32."""
    cx = work.cx
    rounded = work.keep(cx.temp(*value.shape, nl.int32))
    cx.issue('copy', rounded, value)
    over = work.op('greater', rounded, value)
    result = work.keep(cx.temp(*value.shape))
    cx.issue('sub', result, rounded, over)
    return result


def _wrap(work, value):
    """``value - floor(value)`` of a finite tile; 0 for magnitudes of at least 2^23 (no fraction in float32)."""
    fraction = work.op('lt', work.op('abs', value), _EXACT)
    small = work.select(fraction, value, 0.)
    return work.select(fraction, work.op('sub', small, _floor(work, small)), 0.)


def _texel(work, coord, size):
    """``floor(clip(coord size, 0, size - 1))``: the nearest texel index along one axis of ``size`` texels."""
    scaled = work.maximum(work.op('mul', coord, size), 0.)
    return _floor(work, work.minimum(scaled, work.op('offset', size, -1.)))


def _finite(work, value):
    """1 where ``|value| <= 3e38``; 0 for infinities and NaN."""
    return work.op('mul', work.op('ge', value, -_LARGE), work.op('le', value, _LARGE))


def _texels(work, uv, packed, k, slots):
    """Texels of every slot in use: ``{slot: (rgb 3-tuple, sampled mask)}``, as ``reference._lookup``.

    Texture coordinates as ``reference.texture_coordinates`` (the stretch of finite planes multiplies by the
    gathered ``1 / (2 half)``); the addresses of all slots go into one uint32 index tile and one lookup.
    """
    cx = work.cx
    stretch = _mask(work, k['stretch'][0])
    raw = []
    for axis in range(2):
        value = uv.cols(axis)
        stretched = work.op('mul', work.op('add', value, k['half'][axis]), k['inverse'][axis])
        raw.append(work.op('mul', work.select(stretch, stretched, value), k['repeat'][axis]))
    finite = work.op('mul', _finite(work, raw[0]), _finite(work, raw[1]))
    u = _wrap(work, work.select(finite, raw[0], 0.))
    v = _one_minus(work, _wrap(work, work.select(finite, raw[1], 0.)))
    ok = work.op('mul', _mask(work, k['known'][0]), finite)
    indices = work.keep(cx.temp(1, 3 * len(slots), nl.uint32))
    sampled = []
    for index, slot in enumerate(slots):
        present, width, height, offset = k[_slot_row(slot)]
        use = work.op('mul', _mask(work, present), ok)
        column, row = _texel(work, u, width), _texel(work, v, height)
        address = work.op('add', offset, work.op('scale', work.op('add', work.op('mul', row, width), column), 3.))
        address = work.select(use, address, 0.)
        for channel in range(3):
            cx.issue('offset', indices.cols(3 * index + channel), address, float(channel))
        sampled.append(use)
    colours = work.keep(cx.temp(1, 3 * len(slots)))
    cx.ops.append(('surface_lookup', colours.ref(), packed.ref(), indices.ref()))
    cx.instructions['GpSimd'] += cx.G
    return {slot: (tuple(colours.cols(3 * index + channel) for channel in range(3)), sampled[index])
            for index, slot in enumerate(slots)}


def _tint(work, value, texel, channel):
    """``value`` times the texel channel where the slot was sampled, else ``value``."""
    rgb, use = texel
    return work.select(use, work.op('mul', value, rgb[channel]), value)


def _normal_map(work, k, texel, normal, shading, tangent, wo):
    """The shading normal with the normal map applied, as ``reference._normal_map``.

    ``tangent`` is the 4-tuple of tangent columns; the map's y component is multiplied by
    ``select(w < 0, -1, 1)`` of the handedness ``w`` (column 3) before the frame is applied.
    """
    rgb, use = texel
    scale = k['normal_scale'][0]
    direction, handedness = tangent[:3], tangent[3]
    sign = work.select(work.op('lt', handedness, 0.), work.const(handedness, -1.), 1.)
    signed = tuple(work.op('offset', work.op('scale', part, 2.), -1.) for part in rgb)
    local = (work.op('mul', signed[0], scale), work.op('mul', work.op('mul', signed[1], scale), sign), signed[2])
    mapped = _math.emit_perturb_normal(work, shading, direction, local)
    same_side = _positive(work, work.op('mul', _math.emit_dot(work, mapped, normal),
                                        _math.emit_dot(work, shading, normal)))
    faces_wo = _positive(work, work.op('mul', _math.emit_dot(work, wo, mapped), _math.emit_dot(work, wo, shading)))
    use = work.all(use, same_side, faces_wo)
    return tuple(work.select(use, a, b) for a, b in zip(mapped, shading, strict=True))


def _store(cx, field, tiles):
    for column, tile in enumerate(tiles):
        cx.issue('copy', field.cols(column), tile)


def _check_fields(cx, kind, table):
    """The fields ``emit`` reads and writes, with their widths; ValueError otherwise."""
    widths = {**_WIDTHS, 'textures': table.size}
    for name in (*_PORTS[kind], *_KINDS[kind].writes):
        tile = cx.fields.get(name)
        if not isinstance(tile, conv.Tile) or tile.shape != (1, widths[name]):
            raise ValueError(f'pathtrace_surface: cx.fields[{name!r}] must be a tile of shape (1, {widths[name]})')


def _emit_surface(cx, scene):
    table = _table(scene, 'surface')
    _check_fields(cx, 'surface', table)
    fields = cx.fields
    work = _math.PathWork(cx)
    k = _gather(work, fields['geomid'], table)
    texels = _texels(work, fields['uv'], fields['textures'], k, table.slots) if table.slots else {}
    known = _mask(work, k['known'][0])
    base = list(k['material'][:3])
    metallic, roughness = k['material'][3], k['material'][4]
    emitted = k['emission']
    if 'base_color' in texels:
        base = [_tint(work, value, texels['base_color'], channel) for channel, value in enumerate(base)]
    if 'roughness' in texels:
        roughness = _tint(work, roughness, texels['roughness'], _GREEN)
    if 'metallic' in texels:
        metallic = _tint(work, metallic, texels['metallic'], _BLUE)
    if 'emission' in texels:
        emitted = tuple(_tint(work, value, texels['emission'], channel) for channel, value in enumerate(emitted))
    normal, shading = _columns(fields['normal']), _columns(fields['shading'])
    if 'normal' in texels:
        shading = _normal_map(work, k, texels['normal'], normal, shading, _columns(fields['tangent']),
                              _columns(fields['wo']))
    flip = work.op('lt', _math.emit_dot(work, shading, normal), 0.)
    shading = tuple(work.select(known, work.select(flip, work.op('neg', part), part), 0.) for part in shading)
    _store(cx, fields['material'], (*base, metallic, roughness, *k['material'][5:]))
    _store(cx, fields['emitted'], emitted)
    _store(cx, fields['light'], (work.op('offset', k['light'][0], -1.),))
    _store(cx, fields['shading_out'], shading)
    _store(cx, fields['albedo'], base)
    work.finish()


def _emit_cutout(cx, scene):
    table = _table(scene, 'cutout')
    _check_fields(cx, 'cutout', table)
    fields = cx.fields
    work = _math.PathWork(cx)
    k = _gather(work, fields['geomid'], table)
    alpha = k['alpha'][0]
    if table.slots:
        texels = _texels(work, fields['uv'], fields['textures'], k, table.slots)
        alpha = _tint(work, alpha, texels['alpha'], _RED)
    below = work.op('greater', k['cutoff'][0], alpha)
    cut = work.all(_mask(work, k['known'][0]), _mask(work, k['cutout'][0]), below)
    _store(cx, fields['cut'], (cut,))
    work.finish()


def _run(shapes, dtypes, ops, reads, writes, arguments):
    """Kernel body: DMA the inputs into their SBUF slots, run the ops, DMA the outputs to HBM."""
    slots = [nl.ndarray(shape, dtype=dtypes[index], buffer=nl.sbuf) for index, shape in enumerate(shapes)]
    for slot, argument in zip(reads, arguments, strict=True):
        nisa.dma_copy(dst=slots[slot], src=argument)
    execute_ops(slots, ops)
    results = []
    for slot in writes:
        result = nl.ndarray(shapes[slot], dtype=dtypes[slot], buffer=nl.shared_hbm)
        nisa.dma_copy(dst=result, src=slots[slot])
        results.append(result)
    return tuple(results)


def _function(kind, shapes, dtypes, ops, reads, writes):
    if kind == 'surface':
        @nki.jit
        def surface_kernel(geomid, uv, normal, shading, tangent, wo, textures):
            return _run(shapes, dtypes, ops, reads, writes, (geomid, uv, normal, shading, tangent, wo, textures))

        return surface_kernel

    @nki.jit
    def cutout_kernel(geomid, uv, textures):
        return _run(shapes, dtypes, ops, reads, writes, (geomid, uv, textures))

    return cutout_kernel


def _build(scene, kind, G):
    binding, ports = _KINDS[kind], _PORTS[kind]
    size = textures(scene).shape[1]
    cx = conv.Context(G)
    try:
        for name in ports:
            cx.fields[name] = cx.temp(1, size if name == 'textures' else _WIDTHS[name])
        for name in binding.writes:
            cx.fields[name] = cx.temp(1, _WIDTHS[name])
        (emit if kind == 'surface' else emit_cutout)(cx, scene)
    except conv.CapacityError as error:
        raise _capacity_error(4 * size, f'G={G}: {error}') from error
    shapes, dtypes, ops = tuple(cx.shapes), tuple(cx.dtypes), tuple(cx.ops)
    reads = tuple(cx.fields[name].slot for name in ports)
    writes = tuple(cx.fields[name].slot for name in binding.writes)
    cx.instructions['DMA'] += len(reads) + len(writes)
    return conv.Kernel(binding.segment, binding.reads, binding.writes, G, cx.instructions, cx.peak,
                       _function(kind, shapes, dtypes, ops, reads, writes), tuple(shapes[slot] for slot in reads),
                       (np.float32,) * len(reads), input_names=ports, output_names=binding.writes)


# Emitters


def emit(cx, scene):
    """Emit ``surface`` over the per-lane fields of ``cx``, one ray per lane.

    Reads ``geomid (1, 1)``, ``uv (1, 2)``, ``normal``, ``shading``, ``wo`` (``(1, 3)`` each), ``tangent (1, 4)``
    (the unit tangent and the texture handedness ``w``) and ``textures (1, size)`` (the row of
    ``textures(scene)``, filled by the caller); writes ``material (1, 9)``, ``emitted (1, 3)``, ``light (1, 1)``
    (-1 for none), ``shading_out (1, 3)`` and ``albedo (1, 3)``. Every
    intermediate is released before returning. The ops need this module's ``execute_ops``. Raises ValueError when
    a field is missing or has the wrong shape.
    """
    _emit_surface(cx, scene)


def emit_cutout(cx, scene):
    """Emit ``cutout`` over the per-lane fields of ``cx``: reads ``geomid``, ``uv`` and ``textures`` as ``emit``,
    writes ``cut (1, 1)`` as 0/1. The ops need this module's ``execute_ops``.
    """
    _emit_cutout(cx, scene)


def execute_ops(slots, ops):
    """Run emitted ops: ``'surface_const'`` and ``'surface_lookup'`` here, everything else as ``pathtrace_math``.

    ``'surface_const'`` copies a constant ``(rows, cols)`` table into every partition and group of a whole slot
    (one DMA per group); ``'surface_lookup'`` gathers per group with ``nisa.nc_n_gather`` from the lane's own copy
    of the packed texture row by uint32 indices (GpSimd engine).
    """
    for instruction in ops:
        op, dst, left, right = instruction
        if op == 'surface_const':
            source = conv.shared_constant(np.ascontiguousarray(np.broadcast_to(right, (_LANES, *right.shape))))
            for group in range(slots[dst].shape[1]):
                nisa.dma_copy(dst=slots[dst][:, group, :, :], src=source)
        elif op == 'surface_lookup':
            out, data, index = conv._view(slots, dst), conv._view(slots, left), conv._view(slots, right)
            for group in range(out.shape[1]):
                nisa.nc_n_gather(dst=out[:, group, :, :], data=data[:, group, 0, :], indices=index[:, group, :, :])
        else:
            _math.execute_ops(slots, (instruction,))


def textures(scene):
    """The scene's textures packed into one float32 row ``(1, size)``: every ``(H, W, 3)`` image row-major, in
    ``scene.textures`` order (``(1, 1)`` zeros without textures).

    This is the ``textures`` input of the kernels, copied into every lane by the caller. Raises
    ``conv.CapacityError`` naming the texture bytes when the row alone does not fit in SBUF. Host only.
    """
    _, size = _layout(scene)
    if 4 * size > conv.CAPACITY:
        raise _capacity_error(4 * size, f'at most {conv.CAPACITY} bytes per partition')
    if not scene.textures:
        return np.zeros((1, 1), np.float32)
    packed = np.concatenate([np.asarray(image, np.float32).reshape(-1) for image in scene.textures])
    return np.ascontiguousarray(packed.reshape(1, -1))


# Device entries


def _check_group(G):
    if type(G) is not int or G < 1:
        raise ValueError('G must be a positive integer')


def _group(lanes):
    """The smallest power of two ``G`` with ``128 * G >= lanes``, at most ``_LARGEST_G``."""
    G = 1
    while _LANES * G < lanes and G < _LARGEST_G:
        G *= 2
    return G


def _float32(fields, function):
    for name, array in fields.items():
        if array.dtype != np.float32:
            raise TypeError(f'{function}: the kernel takes float32 only, {name} is {array.dtype}')


def _launch(scene, kind, geomid, valid, fields):
    """Run every lane through the ``kind`` kernel; return ``{output: (nenv, nray, width) float32}``.

    ``geomid`` is the float geom id per lane (-1 where there is no hit); the fields are zeroed where not ``valid``.
    """
    binding = _KINDS[kind]
    shape = valid.shape
    lanes = valid.size
    if not lanes:
        return {name: np.zeros((*shape, _WIDTHS[name]), np.float32) for name in binding.writes}
    packed = textures(scene)
    keep = valid.reshape(lanes, 1)
    data = {'geomid': np.ascontiguousarray(geomid.reshape(lanes, 1), np.float32),
            'textures': np.broadcast_to(packed, (lanes, packed.shape[1]))}
    for name, array in fields.items():
        data[name] = np.ascontiguousarray(np.where(keep, array.reshape(lanes, -1), np.float32(0)), np.float32)
    G = _group(lanes)
    while True:
        try:
            kernel = (build if kind == 'surface' else build_cutout)(scene, G)
            break
        except conv.CapacityError:
            if G == 1:
                raise
            G //= 2
    parts = {name: [] for name in binding.writes}
    for args in kernel.batches(SimpleNamespace(nenv=lanes, **data)):
        outputs = kernel.simulate_batch(*args)
        if not isinstance(outputs, (tuple, list)):
            outputs = (outputs,)
        for name, output in zip(binding.writes, outputs, strict=True):
            parts[name].append(np.asarray(output, np.float32).reshape(-1, _WIDTHS[name]))
    return {name: np.concatenate(chunks)[:lanes].reshape(*shape, _WIDTHS[name]) for name, chunks in parts.items()}


def surface(scene, geomid, uv, normal, shading, tangent, wo, valid):
    """The ``Surface`` of every hit with the kernel; same arguments, checks and result as ``reference.surface``.

    The float arguments must be float32 (TypeError otherwise). One ray per lane, 128 by ``G`` lanes per launch,
    each launch through ``simulate_batch`` (simulator, or a NeuronCore under the trainium device). Lanes that are
    not valid or have no hit on a visible geom are zeroed (``light`` -1) on the host. Returns float32 arrays and
    int32 light indices. A width-3 ``tangent`` is padded with ``w = +1`` on the host, as the reference reads it.
    """
    tangent = _reference._tangent(tangent, _reference._geomid(geomid, 'surface').shape, 'surface')
    geomid, valid, _, fields = _reference._inputs(geomid, valid, 'surface', uv=(uv, 2), normal=(normal, 3),
                                                  shading=(shading, 3), tangent=(tangent, 4), wo=(wo, 3))
    _float32(fields, 'surface')
    found = _reference._found(scene, geomid, valid)
    ids = np.where(found, geomid, -1).astype(np.float32)
    out = _launch(scene, 'surface', ids, valid, fields)
    hit = found[..., None]
    light = np.where(found, np.rint(out['light'][..., 0]), -1).astype(np.int32)
    return Surface(np.where(hit, out['material'], np.float32(0)), np.where(hit, out['emitted'], np.float32(0)),
                   light, np.where(hit, out['shading_out'], np.float32(0)), np.where(hit, out['albedo'], np.float32(0)))


def cutout(scene, geomid, uv, valid):
    """Which hits an alpha cutout lets rays pass through, with the kernel; same arguments, checks and result as
    ``reference.cutout``. ``uv`` must be float32. Packing and launches as ``surface``. Returns ``(nenv, nray)``
    bool.
    """
    geomid, valid, _, fields = _reference._inputs(geomid, valid, 'cutout', uv=(uv, 2))
    _float32(fields, 'cutout')
    found = _reference._found(scene, geomid, valid)
    if not np.asarray(scene.cutout, dtype=bool).any():
        return np.zeros(valid.shape, bool)
    ids = np.where(found, geomid, -1).astype(np.float32)
    out = _launch(scene, 'cutout', ids, valid, fields)
    return found & (out['cut'][..., 0] > 0.5)
